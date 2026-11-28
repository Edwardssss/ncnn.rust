# Safety contracts

Each section states one contract area: what the safe API guarantees, which native behaviour it
relies on, and what remains unsafe.

## API tiers

Every public item belongs to one tier, and the tier decides what the crate promises about it. The
workspace splits raw bindings (`ncnn-rust-sys`) from the safe API (`ncnn-rust`), because that split
has an independent dependency closure; the tiers below stay inside `ncnn-rust`.

| Tier | Contents | Promise |
|---|---|---|
| Core | `Net`, `NetBuilder`, `Extractor`, `OutputGuard`, `Mat`, `MatView`, `ReshapeView`, `TensorInfo`, `ElementKind`, `Options`, `CpuOption`, `OptionFlag`, `DataReader`, `Error`, `BlobId`, `Endpoint`, `version`, `cpu_count` | The full safe contract, covered by the semver check |
| Introspection and host helpers | `Net::layers`, `Net::blobs`, `Net::shared_blobs`, `layer_type_index`, `LayerInfo`, `BlobInfo`, `ShapeInfo`, `image`, `heap`, `cpu` | Safe; no unsafe entry point |
| Advanced adapters | `Layer`, `ModelBin`, `ParamDict`, `alloc::Pool`, `GraphLayer`, custom-layer registration | Unsafe where the native layer contract is the caller's, or permanently disables guard extraction |
| Vulkan | `gpu::Device`, `DeviceInfo`, `Precision`, `Allocator`, `Tensor`, `Command`, `TensorGuard`, `BufferDescriptor`, pipeline cache | The safe subset; every object stays on the thread that created it |
| Vulkan interop | `Allocator::import_buffer`, `TensorGuard::buffer_descriptor` | `unsafe`; the caller owns the lifetime, synchronization and queue proof |
| Raw bindings | `ncnn_rust::sys`, behind the `raw` feature | No independent semver guarantee; it moves with the safe crate's version |

`Device::raw_device_handle` is a safe call that returns a borrowed `u64` handle; what the caller
does with it follows the interop contract.

## Non-goals

These are decided rather than deferred, and bound the surface this crate maintains:

- **Vulkan memory import and device adoption.** `VkDeviceMemory` import, caller-owned `VkDevice`
  adoption and external queue-ownership transfer each need proof the wrapper cannot check. The
  pinned native API has no adoption constructor.
- **Nonblocking submission.** ncnn's `VkCompute::submit_and_wait` performs deferred host transfers
  and conversions after the fence, so a raw queue submit would skip required work. `Command::wait`
  is the only completion form.
- **Vulkan crate types.** The interop boundary speaks `u64` handles and `u32` flag values instead of
  tying this crate's version to `ash` or another Vulkan crate.
- **A crate per tier.** Core, advanced and Vulkan stay in one package; only the raw bindings are
  separate.
- **Downloading ncnn during `cargo build`.** The SDK is supplied through `NCNN_INSTALL_DIR` or
  installed beforehand by `tools/install-sdk.py`.
- **Per-layer GPU placement.** Native fallback stays, so a selected device is not a promise that
  every layer runs on it.

## Networks and extraction

A network, its extractors and its tensors are thread-affine (neither `Send` nor `Sync`). An
extractor borrows its network, and the default options disable `lightmode` so multi-output graphs
can read any output safely.

- **Extractor reuse and sessions.** The native extractor caches produced blobs and recomputes a
  layer only while its output blob is empty, while native `Extractor::clear` empties the blob table
  and leaves the handle unable to accept input. `input` and `input_borrowed` therefore restart the
  native extractor once a request has extracted, re-applying per-extractor overrides (`light_mode`,
  allocators, `kvcache_max_seqlen_hint`). `Extractor::continue_session` opts the next input out of
  that restart for stateful graphs such as KV-cache decoding.
- **Light-mode restriction.** Light mode releases a bottom blob after its first consumer and refills
  it from its producer. A blob feeding more than one layer (including an `Input` consumed twice)
  cannot be refilled, so `Net::shared_blobs` detects such graphs and `set_light_mode(true)` /
  `Net::extractor` return `Error::Invalid` unless an explicit `Split` layer is present.
- **Guards and zero-copy owned outputs.** `Extractor::extract` returns an `OutputGuard` with an
  exclusive `&mut Extractor` borrow and a network-wide reservation (`output_borrowed`) that blocks
  input replacement, re-extraction, new extractors and safe destruction until the guard drops.
  `extract_mat` and `OutputGuard::into_mat` keep the buffer the native extractor detached from its
  local blob pool without a second copy, copying only when the network uses
  `reuse_blob_memory` or when a borrowed input was submitted.
- **Guard eligibility.** Custom-layer registration, `load_model_file_native`, Vulkan device
  selection (for FP32 guards; `TensorWidth::Stored` still serves Vulkan) or calling `as_raw` on
  `Net`, `Extractor` or `Options` permanently disables guard extraction for that object.
- **Model loading.** `ParamSource::File` and `WeightSource::File` pass UTF-8 paths to native stdio
  loaders without buffering in Rust. `Net::load_model_file_native` opts into memory-mapped loading
  and stays `unsafe` because the file contents and length must remain stable while the network lives.

## Borrowed inputs and zero copy

`Mat::from_external` builds a native tensor over caller storage without a refcount and never frees
it. `Extractor::input_borrowed` submits it without copying, and `Input::borrowed` / `Input::view`
bound the borrow to one `Net::infer*` call. Both unsafe entry points require the caller's slice to
remain alive, keep its length and stay free of mutable aliases until the extractor drops.

Borrowed inputs require light mode to be off: native ncnn reads the storage refcount before an
in-place layer writes, and an external tensor carries no refcount
([Tencent/ncnn#1543](https://github.com/Tencent/ncnn/issues/1543)). The wrapper rejects the
combination with `Error::Invalid` instead of reaching that read.

## Tensors and sub views

- **Immutable safe access.** `Mat::as_f32_slice` borrows contiguous unpacked single-batch FP32
  storage; `Mat::channel_f32` skips ncnn's 64-byte per-channel padding. `to_f32_typed` and `to_i8`
  read narrow or quantized storage using an explicit `ElementKind`.
- **Sub views.** `Mat::channel`, `depth`, `column_range`, `row_range`, `batch` and their `*_range`
  counterparts return a `MatView` borrowing the source tensor without a refcount.
- **Writable storage.** `fill`, `normalize_in_place` and `into_normalized` require crate-owned
  storage (`Provenance::Owned`); raw-adopted or external buffers are rejected with `Error::Invalid`
  unless cloned with `deep_clone`.
- **Images and borders.** `PixelImage` validates format, stride and ROI before conversion or
  resizing. `copy_make_border` and `copy_cut_border` (and their `_3d` variants) validate dimensions
  and non-empty crops before calling native border kernels.

## Vulkan and resident resources

Vulkan initialization is process-wide and serialized, cleaning up at process exit. Networks select a
device before loading parameters and retain native per-layer CPU fallback.

- **Resident arena.** `Device::allocator` creates a thread-affine `Allocator` arena. `upload`
  blocks until transfer completion; `download` synchronizes and returns independent CPU storage.
  Device OOM returns `Error::NativeAt("Vulkan upload", -1)` while keeping the allocator and live
  tensors usable; unattributable driver/device-loss errors require re-creating the device and
  allocator.
- **Recorded commands.** `Allocator::command(&net)` borrows `&Net`. `Command::input` and `extract`
  record work; any native recording failure poisons the command so dropping it cancels without
  submission. `Command::wait` submits once and blocks until fence completion before returning
  completed `Tensor` handles.
- **External buffer interop.** `Device::raw_device_handle` borrows `VkDevice`.
  `Allocator::import_buffer` and `TensorGuard::buffer_descriptor` are `unsafe`: the caller must
  provide same-device storage/transfer buffers with valid alignment, keep them alive and externally
  synchronized across all Rust use, and restore access/stage state.
- **Pipeline cache.** `Device::save_pipeline_cache` / `load_pipeline_cache` persist disposable
  driver-validated shader caches using trusted local files; truncated or corrupted caches are
  rejected.

## Advanced resources and raw escape hatches

- `Options::set_*_allocator` and `Extractor::set_*_allocator` store `alloc::Pool` handles without
  taking ownership, so they are `unsafe`: the pool must outlive every network/extractor using it
  and must not be shared concurrently.
- `Layer`, `ModelBin` and custom-layer registration (`Net::register_custom_layer*`) are `unsafe`
  because callers must uphold native parameter, weight-cursor, panic-containment and output
  ownership rules.
- `as_raw` on `Net`, `Extractor` and `Options`, plus `Mat::into_raw` / `Mat::from_raw_owned`,
  transfer or expose raw handles under native lifetime and aliasing contracts. `ncnn_rust::sys`
  (behind the `raw` feature) carries no independent semver guarantee.

## Native adapter decisions

The C++ adapter (`crates/ncnn-sys/native/`) bridges gaps where ncnn's C API is incomplete:

- `ncnn_rs_extractor_lightmode`, `ncnn_rs_extractor_allocator` and `ncnn_rs_extractor_cache_hint`
  call the C++ `Extractor` setters directly because C option assignment on extractors is a no-op.
- `ncnn_rs_net_layer` / `ncnn_rs_borrowed_layer_release` wrap a borrowed `ncnn::Layer*` in a C
  handle without destroying the network's layer on drop.
- `ncnn_rs_net_layer_info`, `ncnn_rs_net_layer_shape`, `ncnn_rs_net_layer_bottom` and
  `ncnn_rs_net_blob_*` expose graph introspection and `shared_blobs` detection.
- `ncnn_rs_mat_normalized` and `ncnn_rs_mat_normalize_in_place` apply per-channel scale and bias in
  one pass instead of instantiating a native `Scale`/`Bias` layer per call.
- `OwnedModelBin`, `ncnn_rs_layer_load_model` and `ncnn_rs_register_layer` fix C-API vector
  lifetime, `pthis` unwrapping and custom-layer failure-output dereferencing issues.
- Two patches in `tools/patches/` fix pinned `20261020` defects:
  `ncnn-20261020-cpu-siblings.patch` preserves Linux sibling strings for CPU IDs above 31, and
  `ncnn-20261020-vulkan-cast-capability.patch` limits Vulkan `Cast` support to FP32/FP16 shaders so
  other conversions fall back to CPU.
