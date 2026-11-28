# Performance

The reference is the native ncnn C API from the same SDK, measured in the same process to isolate
wrapper cost from engine differences. Every timed request includes input preparation, extractor
setup, inference, output materialisation, Vulkan synchronisation when applicable, and cleanup.

## Method

- Release builds; three warmups and seven rotated rounds per mode (synthetic graphs: 30 requests
  per round; trained models: 2).
- One thread, packing off, FP16 and BF16 storage off, GPU device 0 (Windows 10 Ryzen 7 5800H / RTX
  3060 Laptop GPU; Linux figures from Debian WSL2 with 8 logical cores).
- Cross-repetition spread reaches 10%, so differences below 5% are reported as `within spread`.

## Trained models

Median milliseconds per request. `ncnn-rust buffer` resolves endpoints once and fills a reusable
caller vector (no post-warmup allocation); `ncnn-rust final` allocates a fresh vector per request.

| Mode | NanoDet CPU | OCR CPU | NanoDet Vulkan | OCR Vulkan |
|---|---:|---:|---:|---:|
| native | 23.011 | 57.566 | 4.489 | 10.863 |
| ncnn-rust buffer | 23.379 | 58.842 | 4.702 | 10.210 |
| ncnn-rust final | 21.471 | 59.421 | 5.294 | 11.186 |

Buffer deltas vs native: +1.6% (NanoDet CPU), +2.2% (OCR CPU), +4.7% (NanoDet Vulkan), -6.0% (OCR
Vulkan, within spread). `ncnn-rust final` adds one output copy (NanoDet has 235,200 output floats,
causing the +18% on Vulkan).

## Operator overhead

Steady-state medians for a single-layer graph, including the full request path:

| Case | Device | native | ncnn-rust buffer |
|---|---|---:|---:|
| ReLU | CPU | 0.002 ms | 0.002 ms |
| AbsVal | CPU | 0.002 ms | 0.002 ms |
| ReLU | Vulkan | 0.193 ms | 0.197 ms |
| AbsVal | Vulkan | 0.183 ms | 0.221 ms |

## Preprocessing helpers

`cargo run --release -p ncnn-rust --example api_benchmark -- preprocess 200 65536` on Windows,
pinned to one core, minimum of three runs (65,536 FP32 elements):

| Helper | median us | note |
|---|---:|---|
| borrow (`from_external`) | 0.09 | header only |
| `deep_clone` | 18.6 | allocation and one copy |
| `reshape` | 12.0 | detaches because native result aliases |
| `into_reshape` | 0.18 | rewrites the header |
| `normalized` | 18.8 | one pass into fresh storage |
| `normalize_in_place` | 4.8 | same pass, resident storage |
| `flatten` | 0.95 | |
| `with_packing(4)` | 1.01 | |
| `copy_make_border` | 35.3 | 260 KB output |
| `to_pixels` | 38.4 | |
| `warp_affine` | 255.9 | bilinear, full frame |

## Request path against the native C API

Nine runs per mode over one 65,536-element FP32 tensor, one thread, pinned to one core (Windows:
lowest run; Linux WSL2: median):

| Mode | Windows ns | Linux ns | Rust allocations per request |
|---|---:|---:|---:|
| `native-request` (borrowed input, caller buffer) | 25586 | 26569 | none |
| `native-buffer` (owned input, caller buffer) | 18764 | 16555 | none |
| `native-owned` (owned input, read in place) | 12050 | 10335 | none |
| `owned-guard` (owned input, borrowed output) | 12209 | 10614 | 2 small |
| `guard-into` (guard consumed into owned `Mat`) | 12197 | 10704 | 2 small |
| `owned-mat` (owned input, zero-copy owned `Mat`) | 12927 | 10356 | 2 small |
| `resolved-reused` (endpoint tokens, caller buffer) | 20121 | 16812 | 0 |
| `borrowed-reused` (borrowed input, caller buffer) | 26404 | 23387 | 5 x 34 B |
| `owned-view` (fresh 262 KB output `Vec`) | 19573-143391 | 218364 | 1 x 262 KB + 2 small |
| `copy` (cloned input + output) | 386847-471300 | 483315 | 2 x 262 KB + 2 small |

Key takeaways:

- **Zero-copy ownership matches C.** `extract_mat`, `into_mat` and `extract` keep the buffer ncnn
  already detached from its local pool, adding only the wrapper call and endpoint resolution.
- **Consuming inputs enables light-mode reuse.** `Extractor::input` consumes the `Mat`, letting the
  refcount drop to zero; keeping the native input handle alive across extraction costs ~20x more on
  WSL2 (219-251 us vs 10.3 us).
- **Allocator choice dominates `Vec` forms.** Returning a fresh 256 KB `Vec` per request triggers
  glibc `mmap`/page-fault churn on Linux (218 us) and heap commit variance on Windows. Use
  `extract_mat` or `infer_into` to eliminate the output allocation, `ncnn_rust::heap::retain_pages()`
  on glibc Linux (drops `owned-view` from 218 us to 16.3 us), or `mimalloc` on Windows (drops
  `infer` from 321.7 us to 36.7 us).

## Reusing native memory

`NetBuilder::reuse_blob_memory()` attaches pool allocators for intermediate blobs and workspace
(65,536 elements, one core, rotated):

| Form | WSL2 default | WSL2 pooled | Windows default | Windows pooled |
|---|---:|---:|---:|---:|
| `guard` | 22.7-25.5 us | 17.0-17.7 us | 46.3 us | 22.5 us |
| `extract_mat` | 22.5-24.5 us | 22.8-24.7 us | 47.4 us | 44.4 us |
| `extract_owned` | 28.6-30.6 us | 22.7-23.9 us | 99.0 us | 47.1 us |
| `infer_into` | 28.6-30.3 us | 23.3-24.2 us | 55.3 us | 29.2 us |
| `infer_into` (borrowed) | 21.9-22.8 us | 16.6-17.3 us | 29.6 us | 18.5 us |

Pooling and `extract_mat` zero-copy ownership are alternatives: pooled networks skip the native
detach clone, so `extract_mat` copies inside the wrapper to stay independent of the pool.

## Threads and workers

`Net` and `Extractor` are thread-affine; services scale with one pair per worker thread (WSL2,
65,536 elements, ReLU, 1,000 requests/round):

| Configuration | requests/s | us per request |
|---|---:|---:|
| one network, every core | 40.3k | 24.8 |
| one network per worker, 1 worker | 40.6k | 24.6 |
| one network per worker, 2 workers | 76.8k | 26.1 |
| one network per worker, 4 workers | 105.9k | 37.8 |

## Reproducing

```sh
cargo run --release -p ncnn-rust --example api_benchmark
cargo run --release -p ncnn-rust --example api_benchmark -- preprocess 200 65536
cargo run --release -p ncnn-rust --example api_benchmark -- pooled-request 200 65536
cargo run --release -p ncnn-rust --example heap_retention
cargo run --release -p ncnn-rust --example threads
cargo run --release -p ncnn-rust --example fast_allocator
```
