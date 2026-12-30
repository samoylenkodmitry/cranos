#!/usr/bin/env python3
"""boot_kernel.py KERNEL OUT: write the kernel without the parts that the boot program does not load.

The symbol table and its names take 13 MB. The firmware reads the whole EFI file before CranOS runs. KERNEL keeps its
symbols for check_kernel_atomics.py and for the address of a fault. OUT keeps its date when nothing changed."""
import struct
import sys
from pathlib import Path

HEADER, PROGRAM, SECTION = 64, 56, 64
NOBITS, ALLOC = 8, 2


def loaded_part(elf):
    """The bytes from the start of the file to the end of the last loaded part, without a table of sections."""
    if len(elf) < HEADER or elf[:6] != b"\x7fELF\x02\x01":
        raise ValueError("this is no 64-bit ELF file")
    programs, sections = struct.unpack_from("<QQ", elf, 32)
    program_size, programs_count, section_size, sections_count = struct.unpack_from("<HHHH", elf, 54)
    if program_size != PROGRAM or not programs_count or (sections_count and section_size != SECTION):
        raise ValueError("the tables of this ELF file have another form")
    end = max(HEADER, programs + PROGRAM * programs_count)
    for at in range(programs, programs + PROGRAM * programs_count, PROGRAM):
        offset, size = struct.unpack_from("<Q", elf, at + 8)[0], struct.unpack_from("<Q", elf, at + 32)[0]
        # A part of empty memory has no bytes, but CranOS refuses a kernel that names a place behind its end.
        end = max(end, offset + size)
    if end > len(elf):
        raise ValueError("the file ends inside a loaded part")
    for at in range(sections, sections + SECTION * sections_count, SECTION):
        kind, flags, _, offset, size = struct.unpack_from("<IQQQQ", elf, at + 4)
        if flags & ALLOC and kind != NOBITS and offset + size > end:
            raise ValueError("a loaded section has no program header")
    out = bytearray(elf[:end])
    struct.pack_into("<Q", out, 40, 0)
    struct.pack_into("<HH", out, 60, 0, 0)
    return bytes(out)


def main(source, target):
    small = loaded_part(Path(source).read_bytes())
    target = Path(target)
    if not target.is_file() or target.read_bytes() != small:
        target.write_bytes(small)
    print(f"{target}: {len(small):,} of {Path(source).stat().st_size:,} bytes")


if __name__ == "__main__":
    main(*sys.argv[1:])
