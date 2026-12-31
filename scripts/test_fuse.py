#!/usr/bin/env python3
"""Build a tiny fake exe, fuse a tiny GGUF, and check the C probe against it."""

from __future__ import annotations

import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import fuse  # noqa: E402
import inspect_gguf  # noqa: E402


def pe32_plus(security_off: int = 0, security_size: int = 0) -> bytes:
    """A PE just large enough to hold a security-directory entry."""
    dos = bytearray(64)
    dos[0:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 64)
    coff = struct.pack("<HHIIIHH", 0x8664, 0, 0, 0, 0, 240, 0x22)
    # Optional header through NumberOfRvaAndSizes, then 16 data directories.
    opt = bytearray(112)
    struct.pack_into("<H", opt, 0, 0x20B)
    struct.pack_into("<I", opt, 108, 16)
    dirs = bytearray(16 * 8)
    if security_off:
        struct.pack_into("<II", dirs, 4 * 8, security_off, security_size)
    # SizeOfOptionalHeader must match. 112 + 128 = 240.
    return bytes(dos) + b"PE\0\0" + coff + bytes(opt) + bytes(dirs)


def tiny_gguf() -> bytes:
    def s(text: str) -> bytes:
        b = text.encode()
        return struct.pack("<Q", len(b)) + b

    # version 3, 1 tensor, 2 kv
    parts = [b"GGUF", struct.pack("<IQQ", 3, 1, 2)]
    parts.append(s("general.architecture"))
    parts.append(struct.pack("<I", 8))  # string
    parts.append(s("gemma4"))
    parts.append(s("gemma4.context_length"))
    parts.append(struct.pack("<II", 4, 4096))  # u32
    parts.append(s("token_embd.weight"))
    parts.append(struct.pack("<I", 2))  # n dims
    parts.append(struct.pack("<QQ", 4, 8))
    parts.append(struct.pack("<I", 0))  # f32
    parts.append(struct.pack("<Q", 0))  # offset
    return b"".join(parts)


class FuseTests(unittest.TestCase):
    def test_pad_and_limit(self) -> None:
        self.assertEqual(fuse.pad_len(100), 65536 - 100)
        self.assertEqual(fuse.pad_len(65536), 0)
        self.assertGreater(fuse.fused_size(1, fuse.FAT32_MAX), fuse.FAT32_MAX)

    def test_roundtrip_and_probe(self) -> None:
        probe = ROOT / "build" / "singleai-qwen-probe"
        if not probe.exists():
            self.skipTest("probe not built")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            harness = tdp / "harness.exe"
            gguf = tdp / "m.gguf"
            out = tdp / "SingleAI.exe"
            harness.write_bytes(pe32_plus())
            gguf.write_bytes(tiny_gguf() + b"WEIGHTS")
            fuse.fuse(harness, gguf, out)
            text = subprocess.check_output([str(probe), str(out)], text=True)
            self.assertIn("payload_off=65536\n", text)
            self.assertIn(f"payload_size={gguf.stat().st_size}\n", text)
            self.assertIn("gguf=yes\n", text)
            blob = out.read_bytes()
            self.assertEqual(blob[65536:65540], b"GGUF")
            self.assertTrue(blob[65536:].startswith(gguf.read_bytes()))

    def test_signed_trailer_is_before_the_certificate(self) -> None:
        probe = ROOT / "build" / "singleai-qwen-probe"
        if not probe.exists():
            self.skipTest("probe not built")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            harness = tdp / "h.exe"
            gguf = tdp / "m.gguf"
            out = tdp / "fused.exe"
            harness.write_bytes(pe32_plus())
            gguf.write_bytes(tiny_gguf())
            fuse.fuse(harness, gguf, out)
            cert = b"CERTDATA"
            data = bytearray(out.read_bytes())
            cert_off = len(data)
            data += cert
            # Patch the security directory. It is inside the harness, before the pad.
            # dos 64 + 4 + coff 20 = 88, optional starts there, directories at +112.
            dd = 88 + 112 + 4 * 8
            struct.pack_into("<II", data, dd, cert_off, len(cert))
            signed = tdp / "signed.exe"
            signed.write_bytes(data)
            text = subprocess.check_output([str(probe), str(signed)], text=True)
            self.assertIn(f"payload_size={gguf.stat().st_size}\n", text)
            self.assertIn("gguf=yes\n", text)

    def test_rejects_non_gguf(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            h = tdp / "h.bin"
            g = tdp / "nope.bin"
            h.write_bytes(b"MZ" + b"\0" * 32)
            g.write_bytes(b"NOPE")
            with self.assertRaises(SystemExit):
                fuse.fuse(h, g, tdp / "out.exe")

    def test_inspect(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "m.gguf"
            p.write_bytes(tiny_gguf())
            text = inspect_gguf.inspect(p)
        self.assertIn("architecture gemma4", text)
        self.assertIn("context_length 4096", text)
        self.assertIn("token_embd.weight", text)
        self.assertIn("known_weight_bytes 128", text)


if __name__ == "__main__":
    unittest.main()
