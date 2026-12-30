#!/usr/bin/env python3
import os
import struct
import tempfile
import unittest
from pathlib import Path

import boot_kernel


def elf(sections, programs=((0x1000, 0x20), (0x1080, 0))):
    """A small ELF file. `sections` holds (kind, flags, offset, size). `programs` holds (offset, size in the file)."""
    data = bytearray(b"\x90" * 0x1200)
    table = len(data)
    data[:64] = struct.pack("<6s10xHHIQQQIHHHHHH", b"\x7fELF\x02\x01", 2, 62, 1, 0x1000, 64, table, 0, 64, 56,
                            len(programs), 64, len(sections), 0)
    for i, (offset, size) in enumerate(programs):
        struct.pack_into("<IIQQQQQQ", data, 64 + 56 * i, 1, 5, offset, offset, offset, size, 0x20, 4096)
    for kind, flags, offset, size in sections:
        data += struct.pack("<IIQQQQIIQQ", 0, kind, flags, offset, offset, size, 0, 0, 1, 0)
    return bytes(data)


CODE, ZEROS, SYMBOLS = (1, 6, 0x1000, 0x20), (8, 3, 0x1080, 0x4000), (2, 0, 0x1080, 0x100)


class BootKernel(unittest.TestCase):
    def test_keeps_the_loaded_bytes_only(self):
        full = elf([CODE, ZEROS, SYMBOLS])
        small = boot_kernel.loaded_part(full)
        # The second part has no bytes. Its place in the file must still exist.
        self.assertEqual(len(small), 0x1080)
        self.assertEqual((small[:40], small[48:60], small[64:]), (full[:40], full[48:60], full[64:0x1080]))
        self.assertEqual((small[40:48], small[60:64]), (bytes(8), bytes(4)))
        self.assertEqual(boot_kernel.loaded_part(small), small)

    def test_refuses_a_file_that_would_lose_a_part(self):
        for bad, text in ((elf([(1, 2, 0x1100, 0x10)]), "no program header"), (elf([CODE])[:0x1010], "ends inside"),
                          (b"MZ" + bytes(100), "no 64-bit ELF"), (b"", "no 64-bit ELF")):
            with self.assertRaisesRegex(ValueError, text):
                boot_kernel.loaded_part(bad)

    def test_an_equal_result_keeps_its_date(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder, "kernel"), Path(folder, "kernel.elf")
            source.write_bytes(elf([CODE, SYMBOLS]))
            boot_kernel.main(source, target)
            os.utime(target, (1, 1))
            boot_kernel.main(source, target)
            self.assertEqual(target.stat().st_mtime, 1)
            source.write_bytes(elf([CODE, SYMBOLS]).replace(b"\x90" * 0x20, b"\x91" * 0x20))
            boot_kernel.main(source, target)
            self.assertNotEqual(target.stat().st_mtime, 1)


if __name__ == "__main__":
    unittest.main()
