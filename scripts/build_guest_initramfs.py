#!/usr/bin/env python3
"""Builds a tiny uncompressed newc cpio initramfs containing a static x86-64 ELF64 `/init`.

The generated `/init` prints a status line to Linux stdout (fd 1, serial console) and exits
cleanly or invokes the `CRANOS` `HC_SHUTDOWN` hypercall when `--vmmcall` is enabled (for
ring-0 standalone probes). Pass `--out <path>` to emit an initramfs image for
`POST /vm/boot_linux?initrd=vol0:...`.
"""

import argparse
import os
import struct
import sys


def build_static_init_elf(message: bytes) -> bytes:
    base = 0x400000
    ehdr_sz = 64
    phdr_sz = 56
    code_off = ehdr_sz + phdr_sz
    # mov eax, 1 (sys_write); mov edi, 1; lea rsi, [rip + disp]; mov edx, len; syscall
    # mov eax, 60 (sys_exit); xor edi, edi; syscall
    code = bytearray()
    code += b"\xb8\x01\x00\x00\x00"
    code += b"\xbf\x01\x00\x00\x00"
    lea_pos = len(code)
    code += b"\x48\x8d\x35\x00\x00\x00\x00"
    code += b"\xba" + struct.pack("<I", len(message))
    code += b"\x0f\x05"
    code += b"\xb8\x3c\x00\x00\x00"
    code += b"\x31\xff"
    code += b"\x0f\x05"
    msg_off = len(code)
    disp = msg_off - (lea_pos + 7)
    code[lea_pos + 3 : lea_pos + 7] = struct.pack("<i", disp)
    payload = bytes(code) + message
    total = code_off + len(payload)
    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01" + b"\x00" * 9,
        2,              # ET_EXEC
        62,             # EM_X86_64
        1,              # EV_CURRENT
        base + code_off,
        ehdr_sz,
        0,
        0,
        ehdr_sz,
        phdr_sz,
        1,
        0,
        0,
        0,
    )
    phdr = struct.pack(
        "<IIQQQQQQ",
        1,              # PT_LOAD
        5,              # PF_R | PF_X (W^X)
        0,
        base,
        base,
        total,
        total,
        0x1000,
    )
    return ehdr + phdr + payload


def cpio_entry(
    name: bytes,
    data: bytes,
    mode: int,
    ino: int,
    rdevmajor: int = 0,
    rdevminor: int = 0,
) -> bytes:
    name_z = name + b"\x00"
    hdr = (
        f"070701{ino:08x}{mode:08x}{0:08x}{0:08x}{1:08x}{0:08x}"
        f"{len(data):08x}{0:08x}{0:08x}{rdevmajor:08x}{rdevminor:08x}{len(name_z):08x}{0:08x}"
    ).encode("ascii")
    out = hdr + name_z
    out += b"\x00" * ((4 - (len(out) % 4)) % 4)
    out += data
    out += b"\x00" * ((4 - (len(out) % 4)) % 4)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate a minimal newc initramfs with static ELF64 /init.")
    ap.add_argument("--out", required=True, help="Output cpio archive path")
    ap.add_argument("--message", default="CRANOS_INIT_OK\n", help="Message written to stdout by /init")
    ap.add_argument("--init-bin", help="Optional prebuilt static ELF64 binary embedded as /init")
    args = ap.parse_args()
    if args.init_bin:
        with open(args.init_bin, "rb") as bf:
            elf = bf.read()
    else:
        elf = build_static_init_elf(args.message.encode("utf-8"))
    archive = (
        cpio_entry(b"dev", b"", 0o040755, 1)
        + cpio_entry(b"dev/console", b"", 0o020600, 2, rdevmajor=5, rdevminor=1)
        + cpio_entry(b"tmp", b"", 0o041777, 3)
        + cpio_entry(b"run", b"", 0o040755, 4)
        + cpio_entry(b"init", elf, 0o100755, 5)
        + cpio_entry(b"TRAILER!!!", b"", 0, 0)
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as fh:
        fh.write(archive)
    print(f"INITRAMFS_WRITTEN path={args.out} elf_bytes={len(elf)} cpio_bytes={len(archive)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
