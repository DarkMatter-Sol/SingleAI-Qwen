#!/usr/bin/env python3
"""Pack a harness and a GGUF into one file.

Layout: harness, zero pad to 64 KB, GGUF, 16-byte trailer.
The trailer is not at end of file once the exe is signed. singleai-qwen-probe
looks just before the Authenticode certificate in that case.

Streams the GGUF. A 3 GB model is not loaded into memory.
"""

from __future__ import annotations

import argparse
import shutil
import struct
import sys
from pathlib import Path

MAGIC = 0x45584941  # 'AIXE' little-endian
VERSION = 1
ALIGN = 65536
TRAILER = struct.Struct("<IHHQ")
FAT32_MAX = 4294967295
GGUF_MAGIC = b"GGUF"


def pad_len(harness_size: int) -> int:
    return (ALIGN - (harness_size % ALIGN)) % ALIGN


def fused_size(harness_size: int, payload_size: int) -> int:
    return harness_size + pad_len(harness_size) + payload_size + TRAILER.size


def pack_trailer(payload_size: int) -> bytes:
    return TRAILER.pack(MAGIC, VERSION, 0, payload_size)


def fuse(harness: Path, gguf: Path, out: Path, allow_over_4gb: bool = False) -> None:
    hsize = harness.stat().st_size
    gsize = gguf.stat().st_size
    total = fused_size(hsize, gsize)
    if total > FAT32_MAX and not allow_over_4gb:
        raise SystemExit(
            f"fused file would be {total} bytes, over the FAT32 limit {FAT32_MAX}"
        )
    with gguf.open("rb") as src:
        magic = src.read(4)
    if magic != GGUF_MAGIC:
        raise SystemExit(f"{gguf} does not start with GGUF")
    out.parent.mkdir(parents=True, exist_ok=True)
    with harness.open("rb") as src, gguf.open("rb") as model, out.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
        dst.write(b"\0" * pad_len(hsize))
        shutil.copyfileobj(model, dst, length=1024 * 1024)
        dst.write(pack_trailer(gsize))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Append a GGUF to a harness with an AIXE trailer.")
    p.add_argument("harness", type=Path)
    p.add_argument("gguf", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--allow-over-4gb", action="store_true")
    args = p.parse_args(argv)
    fuse(args.harness, args.gguf, args.out, args.allow_over_4gb)
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
