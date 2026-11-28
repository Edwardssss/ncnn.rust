# Troubleshooting

Each section states the symptom, the cause and the fix.

## The loader cannot find the ncnn library

**Symptom:** a binary exits before `main` or fails with `ncnn.dll` / `libncnn.so` not found.

**Cause:** a shared SDK was selected, and its library directory is not on the runtime loader path.

**Fix:** add the directory to the platform loader variable, or use `NCNN_LINK_KIND=static`:

| Platform | Variable |
|---|---|
| Linux | `LD_LIBRARY_PATH=<prefix>/lib` |
| macOS | `DYLD_LIBRARY_PATH=<prefix>/lib` |
| Windows | append `<prefix>\bin` to `PATH` |

## The build stops with "Required ncnn version"

**Symptom:** `build.rs` panics with `Required ncnn version: <pinned> (found <other>)`.

**Cause:** `NCNN_INSTALL_DIR` points to a different ncnn release than `20261020`.

**Fix:** install the pinned release (or use `tools/install-sdk.py`), or set
`NCNN_ALLOW_UNTESTED_VERSION=1` to test another release (see [Platform support](support-matrix.md)).

## The build stops with "Static Vulkan requires explicit NCNN_EXTRA_LIBS"

**Symptom:** a static SDK with `--features vulkan` is rejected at build time.

**Cause:** static ncnn Vulkan builds require explicit glslang and Vulkan loader libraries.

**Fix:** pass the SDK's exported closure, for example:

```sh
NCNN_EXTRA_LIBS=glslang,SPIRV,glslang-default-resource-limits,MachineIndependent,GenericCodeGen,OSDependent
NCNN_EXTRA_LIB_DIRS=<prefix>/lib;/path/to/vulkan/lib
```

## `NCNN_LINK_KIND` contradicts the SDK

**Symptom:** `build.rs` reports a mismatch between `NCNN_LINK_KIND` and the installed library files.

**Fix:** omit `NCNN_LINK_KIND` to auto-detect from the SDK layout, or install the matching SDK.

## A layer case aborts, or the process dies without a message

**Symptom:** `cargo test` reports `layer case failures` with a case name.

**Cause:** a native abort ended the child process for that conformance case.

**Fix:** run the case alone to inspect native stderr:

```sh
NCNN_LAYER_CASE="CopyTo depth" cargo test -p ncnn-rust --test conformance uncovered -- --nocapture
```

## Vulkan is unavailable

**Symptom:** `Device::enumerate` returns empty or `Device::default_device` returns
`Error::Unsupported`.

**Cause:** no Vulkan ICD is visible to the loader.

**Fix:** install a GPU driver ICD or a software ICD such as Mesa lavapipe. Note that
`NCNN_TEST_DEVICE=vulkan` panics instead of skipping when no device is found.

## A resident upload fails with `Vulkan upload returned -1`

**Symptom:** `Allocator::upload`, `import_buffer` or `Command::extract` returns
`Error::NativeAt("Vulkan upload", -1)` while ncnn prints `vkAllocateMemory failed` to stderr.

**Cause:** device heap exhaustion or device loss.

**Fix:** drop unused tensors and retry; the allocator and live tensors remain usable after OOM. If
the failure persists after freeing memory, re-create the `Device` and `Allocator`.

## The Vulkan suite aborts on a physical GPU

**Symptom:** `cargo test --features vulkan` with `NCNN_TEST_DEVICE=vulkan` aborts with an access
violation (`0xC0000005`) on a GPU driver while passing on lavapipe and on rerun.

**Cause:** a driver-side fault outside Rust control.

**Fix:** rerun from a fresh process, or pass `--test-threads=1` to isolate a driver interaction.

## Outputs come back as errors instead of values

**Symptom:** `infer` or `extract_owned` fails with a message about 32-bit storage.

**Cause:** the network outputs quantized (`i8`) or half-precision (`f16`/`bf16`) storage.

**Fix:** use `infer_stored` or `Extractor::extract(..., TensorWidth::Stored)` and read with
`to_i8()` or `to_f32_typed(kind)`.

## Owned-output requests are far slower than the C API

**Symptom:** `infer` or `extract_owned` is much slower than C, while `infer_into` and `extract`
match C.

**Cause:** allocating and freeing an output-sized `Vec` per request triggers glibc `mmap`/page-fault
churn on Linux or system heap overhead on Windows, and the native network also allocates
intermediates per request.

**Fix:** see [Performance](performance.md) for the full options:

- Prefer `Extractor::extract_mat` or `OutputGuard::into_mat` to keep the detached native tensor
  without a vector allocation.
- Or combine `NetBuilder::reuse_blob_memory()` with `Net::infer_into` / `Extractor::extract_into`.
- If you must return fresh `Vec<f32>` values, call `ncnn_rust::heap::retain_pages()` at startup on
  glibc Linux, or use `mimalloc` as `#[global_allocator]` on Windows.

## A reused extractor answers with the previous request

**Symptom:** a second `extract` on raw `ncnn_rust_sys` returns cached values from the first input.

**Cause:** native `ncnn::Extractor` caches blobs and `Extractor::clear()` makes the handle reject
subsequent inputs.

**Fix:** the safe `ncnn_rust::Extractor` automatically restarts the native handle in `input` /
`input_borrowed` (re-applying per-extractor settings). Call `Extractor::continue_session()` before
the next input only when you intentionally want to keep KV-cache state across steps.

## Light mode rejects a graph with shared blobs

**Symptom:** `set_light_mode(true)` or `Net::extractor` returns `Error::Invalid` naming a shared
blob.

**Cause:** light mode releases a bottom blob after its first consumer, so a blob feeding two layers
cannot be refilled (see [Safety contracts](contracts.md#networks-and-extraction)).

**Fix:** keep light mode off (the default) or insert an explicit `Split` layer in the model graph.
