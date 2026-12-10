# Platform support

CPU is the default backend. Vulkan is optional and requires a matching SDK and driver. Every target
consumes an externally installed ncnn `20261020` SDK; `build.rs` rejects other versions unless
`NCNN_ALLOW_UNTESTED_VERSION=1` is set. `tools/install-sdk.py` installs a published shared-library
archive (`linux-x64-cpu`, `linux-x64-vulkan`, `linux-arm64-cpu`, `linux-arm64-vulkan`,
`windows-x64-cpu`, `windows-x64-vulkan`, `macos-x64-cpu`, `macos-arm64-cpu`) and verifies its
checksum and `platform.h` version.

## ncnn version matrix

`ci/ncnn-versions.json` holds the pinned release (`20261020`) and dynamic entries (`latest`,
`previous`) resolved by `.github/workflows/ncnn-matrix.yml`:

| Entry | Resolution | Requirement |
|---|---|---|
| `pinned` | `20261020` | Workspace tests, C API audit, Vulkan conformance (lavapipe) and trained-model comparison must pass |
| `latest` / `previous` | Adjacent upstream tags | Reports C API declaration gaps and Vulkan C++ adapter build diagnostics without failing the run |

## Targets

| Target | Implementation | Validated on |
|---|---|---|
| Linux x86-64 GNU | Static and shared SDKs, simpleomp or system OpenMP | Physical hardware, WSL2 Debian, CI (`ubuntu-latest`) |
| Linux ARM64 GNU | Target compiler/sysroot, ARM feature queries, Linux topology | QEMU user emulation and native CI (`ubuntu-24.04-arm`) |
| Windows x86-64 MSVC | `/MD` and `/MT`, static and shared SDKs, processor groups | Physical hardware, CI (`windows-latest`) |
| macOS x86-64 / ARM64 | `.a` and `.dylib`, libc++, `sysctl` physical-core query, no exact affinity | CI (`macos-15-intel`, `macos-15`) |
| Windows ARM64 MSVC | Accepted with a matching SDK and toolchain | Not validated |

`supports_thread_affinity` reports exact mask support: Linux exposes kernel CPU IDs, Windows
exposes processor group/index pairs, and macOS returns `Error::Unsupported` for exact affinity
while keeping core inference and `physical_core_count` available.

## Vulkan

A Vulkan build (`--features vulkan`) requires an SDK built with `-DNCNN_VULKAN=ON` and a working
driver; both feature/SDK mismatch directions fail during `build.rs`. `NCNN_LINK_KIND=static` with
Vulkan requires an explicit nonempty `NCNN_EXTRA_LIBS` closure (for example
`static=SPIRV,static=glslang` on SIMPLEVK/OpenMP-off builds). `tools/build-ncnn-sdk.py` applies the
patches in `tools/patches/` automatically.

## Cross execution

A Linux ARM64 host build uses `aarch64-linux-gnu-g++`, QEMU user emulation and the GNU ARM64
sysroot:

```sh
export NCNN_INSTALL_DIR=/absolute/path/to/arm64-ncnn-install
export CXX_aarch64_unknown_linux_gnu=aarch64-linux-gnu-g++
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER='qemu-aarch64 -L /usr/aarch64-linux-gnu'
export BINDGEN_EXTRA_CLANG_ARGS='-idirafter /usr/aarch64-linux-gnu/include'
export QEMU_CPU=max
cargo test --workspace --target aarch64-unknown-linux-gnu
```

## Hosted CI coverage

| Workflow / Job | Runner | What it proves |
|---|---|---|
| `ci.yml` (Linux x64) | `ubuntu-latest` | Format, Clippy, workspace suite, CPU examples, `cargo doc -D warnings`, compact model fixtures vs C++, `cargo package`, `install-sdk.py`, fuzz `cargo check` |
| `ci.yml` (Windows / macOS / ARM64) | `windows-latest`, `macos-15*`, `ubuntu-24.04-arm` | Native workspace tests and examples per platform |
| `ci.yml` (Static / Vulkan / Links) | `ubuntu-latest` | `NCNN_LINK_KIND=static`, `NCNN_TEST_DEVICE=vulkan` on Mesa lavapipe (fails if no device answers), `lychee --offline --include-fragments` |
| `msrv.yml` | `ubuntu-latest` | `cargo check --workspace --all-targets` at Rust `1.85.1` on manifest/lockfile changes |
| `coverage.yml` / `fuzz.yml` | `ubuntu-latest` | Weekly `cargo llvm-cov` report and nightly `cargo fuzz` on parser/reader/pixel/tensor targets |
| `docs.yml` / `release.yml` | `ubuntu-latest` | API docs deployed to GitHub Pages on `main`; `v*` tag publishing to crates.io and GitHub Releases |

## Validation and known native quirks

- **Layer and operator conformance.** `crates/ncnn/tests/conformance/` covers every registered
  default ncnn layer type in isolated child processes so native aborts report by layer name.
- **Model regression against C++.** Trained-model parity (NanoDet-m and PP-OCRv5 recognition) and
  generated INT8/operator profiles compare outputs against a standalone C++ binary built from the
  same SDK:

```sh
python3 tools/fetch-models.py
cmake -S crates/ncnn/tests/native -B target/cpu-reference -DCMAKE_BUILD_TYPE=Release
cmake --build target/cpu-reference --config Release --parallel 2
cargo run -p ncnn-rust --example model_regression -- target/model-fixtures ./target/cpu-reference/ncnn_cpu_reference
```

- **Known upstream quirks.** `PriorBox_vulkan::upload_model` divides by zero when `aspect_ratios`
  is omitted in `20261020`
  ([Tencent/ncnn#7259](https://github.com/Tencent/ncnn/issues/7259), fixed upstream by
  [Tencent/ncnn#7265](https://github.com/Tencent/ncnn/pull/7265)); fixtures keep supplying both
  arrays while `20261020` remains pinned. `MultiHeadAttention` returns `NaN` on ARM64 for 3-D
  `[4, 4, 1]` operands, so the conformance case uses the 2-D `(embedding, sequence)` form.

## Upgrading the pinned ncnn release

Crate version migration notes live in [CHANGELOG.md](../CHANGELOG.md). To move the pinned ncnn SDK:

1. Point `NCNN_INSTALL_DIR` at the new SDK and set `NCNN_ALLOW_UNTESTED_VERSION=1`.
2. Rebuild with `--features vulkan` to regenerate `crates/ncnn-sys` bindings, surface any
   C/C++ API changes at compile time, and refresh `crates/ncnn-sys/pregenerated/bindings_docsrs.rs`
   with `python3 tools/update-docsrs-bindings.py`.
3. Run `cargo test --workspace` on host and Vulkan (`NCNN_TEST_DEVICE=vulkan`), plus
   `model_regression` against the C++ reference.
4. Check non-ABI changes: layer parameter keys (`-<23300 + id>`), `type = 0` weight blocks, Vulkan
   layer capability flags (`tools/patches/`), and attention layouts.
5. Update the pinned version in `crates/ncnn-sys/build.rs` and `ci/ncnn-versions.json`, and remove
   `NCNN_ALLOW_UNTESTED_VERSION`.
