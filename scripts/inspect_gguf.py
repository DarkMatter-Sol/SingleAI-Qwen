#!/usr/bin/env python3
"""Print the shape of a GGUF without reading the weight bytes.

Used before fusion to see whether per-layer embeddings dominate the file.
Byte sizes are exact for the plain types and for Q4_0 / Q4_K. Other quant
types are named and left unsummed.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 = range(13)
FIXED = {U8: 1, I8: 1, U16: 2, I16: 2, U32: 4, I32: 4, F32: 4, BOOL: 1, U64: 8, I64: 8, F64: 8}

# ggml type -> (values per block, bytes per block). Only types we will trust.
BLOCKS = {
    0: (1, 4),     # f32
    1: (1, 2),     # f16
    2: (32, 18),   # q4_0
    3: (32, 20),   # q4_1
    6: (32, 22),   # q5_0
    7: (32, 24),   # q5_1
    8: (32, 34),   # q8_0
    12: (256, 144),  # q4_k
    30: (1, 2),    # bf16
}
TYPE_NAME = {
    0: "f32",
    1: "f16",
    2: "q4_0",
    3: "q4_1",
    6: "q5_0",
    7: "q5_1",
    8: "q8_0",
    12: "q4_k",
    30: "bf16",
}


def _u32(f) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _u64(f) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _skip_value(f, typ: int) -> None:
    if typ == STRING:
        f.seek(_u64(f), 1)
        return
    if typ == ARRAY:
        et = _u32(f)
        n = _u64(f)
        for _ in range(n):
            _skip_value(f, et)
        return
    size = FIXED.get(typ)
    if size is None:
        raise SystemExit(f"unknown gguf value type {typ}")
    f.seek(size, 1)


def _read_string(f) -> str:
    n = _u64(f)
    return f.read(n).decode("utf-8", "replace")


def inspect(path: Path) -> str:
    lines: list[str] = []
    with path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path} is not a GGUF")
        version = _u32(f)
        n_tensors = _u64(f)
        n_kv = _u64(f)
        arch = ""
        name = ""
        align = 32
        ctx = None
        for _ in range(n_kv):
            key = _read_string(f)
            typ = _u32(f)
            if key == "general.architecture" and typ == STRING:
                arch = _read_string(f)
            elif key == "general.name" and typ == STRING:
                name = _read_string(f)
            elif key == "general.alignment" and typ == U32:
                align = _u32(f)
            elif key.endswith(".context_length") and typ == U32:
                ctx = _u32(f)
            else:
                _skip_value(f, typ)
        tensors = []
        known_bytes = 0
        unknown = 0
        for _ in range(n_tensors):
            tname = _read_string(f)
            nd = _u32(f)
            dims = [_u64(f) for _ in range(nd)]
            gtype = _u32(f)
            offset = _u64(f)
            block = BLOCKS.get(gtype)
            elems = 1
            for d in dims:
                elems *= d
            if block is None:
                unknown += 1
                nbytes = None
            else:
                values, nbytes_block = block
                if elems % values != 0:
                    nbytes = None
                    unknown += 1
                else:
                    nbytes = (elems // values) * nbytes_block
                    known_bytes += nbytes
            tensors.append((nbytes or -1, tname, gtype, elems, offset))
        lines.append(f"version {version}")
        lines.append(f"architecture {arch or '?'}")
        if name:
            lines.append(f"name {name}")
        lines.append(f"alignment {align}")
        if ctx is not None:
            lines.append(f"context_length {ctx}")
        lines.append(f"tensors {n_tensors}")
        lines.append(f"known_weight_bytes {known_bytes}")
        if unknown:
            lines.append(f"tensors_without_a_byte_size {unknown}")
        ple = [(n, name_) for n, name_, *_ in tensors if "per_layer" in name_.lower() or name_.endswith(".token_embd.weight")]
        if ple:
            ple_sum = sum(n for n, _ in ple if n >= 0)
            lines.append(f"embedding_like_bytes {ple_sum}")
        lines.append("largest")
        for nbytes, tname, gtype, elems, _off in sorted(tensors, reverse=True)[:12]:
            kind = TYPE_NAME.get(gtype, f"type{gtype}")
            size = str(nbytes) if nbytes >= 0 else "?"
            lines.append(f"  {size}\t{kind}\t{tname}\t{elems}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Summarize a GGUF header.")
    p.add_argument("gguf", type=Path)
    args = p.parse_args(argv)
    print(inspect(args.gguf))
    return 0


if __name__ == "__main__":
    sys.exit(main())
