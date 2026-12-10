#!/usr/bin/env python3
"""Refresh crates/ncnn-sys/pregenerated/bindings_docsrs.rs from a Vulkan bindgen output.

Usage:
  update-docsrs-bindings.py [--from <bindings.rs>] [--check]
"""
import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
TARGET_FILE = ROOT / "crates/ncnn-sys/pregenerated/bindings_docsrs.rs"


def find_latest_vulkan_bindings() -> pathlib.Path:
    candidates = sorted(
        ROOT.glob("target/debug/build/ncnn-rust-sys-*/out/bindings.rs"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for path in candidates:
        text = path.read_text(encoding="utf-8", errors="replace")
        if "ncnn_rs_gpu_initialize" in text:
            return path
    raise SystemExit(
        "No Vulkan bindings.rs found under target/debug/build/ncnn-rust-sys-*/out/; "
        "build with --features vulkan or pass --from <path>"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="source", type=pathlib.Path, help="Explicit bindings.rs path")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if pregenerated bindings differ from the source",
    )
    args = parser.parse_args()

    source = args.source.resolve() if args.source else find_latest_vulkan_bindings()
    normalized = source.read_text(encoding="utf-8").replace("\r\n", "\n")

    if args.check:
        if not TARGET_FILE.is_file():
            print(f"missing {TARGET_FILE}", file=sys.stderr)
            return 1
        current = TARGET_FILE.read_text(encoding="utf-8")
        if current != normalized:
            print(
                f"{TARGET_FILE} is out of date relative to {source}; "
                "run tools/update-docsrs-bindings.py to refresh it",
                file=sys.stderr,
            )
            return 1
        print(f"{TARGET_FILE.relative_to(ROOT)} is up to date")
        return 0

    TARGET_FILE.parent.mkdir(parents=True, exist_ok=True)
    TARGET_FILE.write_bytes(normalized.encode("utf-8"))
    print(f"updated {TARGET_FILE.relative_to(ROOT)} from {source}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
