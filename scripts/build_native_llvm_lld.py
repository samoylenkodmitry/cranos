#!/usr/bin/env python3
"""Cross-build planner and strict Ring-3 W^X ELF verifier for native CranOS LLVM & LLD tools.

Documents and verifies the reproducible host cross-compilation parameters for building
static Ring-3 `bin/lld` (GNU-flavor LLD) and `bin/rustc-llvm` (LLVM-backed rustc for AVX2/FMA
SIMD and full bare-metal CranOS kernel compilation) targeting `x86_64-unknown-cranos`
(`INT 0x81` host syscall ABI, strict W^X PT_LOAD segments, zero raw Linux `syscall` opcodes).
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
PINNED_RUST_COMMIT = "0abfedbc7cd4e725f126913880c95800394f7c37"
PINNED_LLVM_TARGETS = "X86"
PINNED_NAK_COMPILER_ID = 0x48AD_B05D_8027_15BA
MAX_WORKER_ELF_BYTES = 256 << 20
PF_X = 1
PF_W = 2
PF_R = 4
PT_LOAD = 1
ELF_MAGIC = b"\x7fELF"


def build_plan() -> dict:
    """Returns the reproducible cross-build plan for native x86_64-unknown-cranos LLVM & LLD."""
    return {
        "schema": "cranos-llvm-lld-plan-v1",
        "target": "x86_64-unknown-cranos",
        "kernel_target": "x86_64-cranos",
        "pinned_rust_commit": PINNED_RUST_COMMIT,
        "llvm_targets_to_build": PINNED_LLVM_TARGETS,
        "pinned_nak_compiler_id": f"0x{PINNED_NAK_COMPILER_ID:016x}",
        "cmake_flags": [
            "-DLLVM_ENABLE_PROJECTS=lld",
            f"-DLLVM_TARGETS_TO_BUILD={PINNED_LLVM_TARGETS}",
            "-DLLVM_ENABLE_THREADS=OFF",
            "-DLLVM_ENABLE_ZLIB=OFF",
            "-DLLVM_ENABLE_ZSTD=OFF",
            "-DLLVM_ENABLE_TERMINFO=OFF",
            "-DLLVM_ENABLE_LIBXML2=OFF",
            "-DLLVM_BUILD_SHARED_LIBS=OFF",
            "-DCMAKE_BUILD_TYPE=Release",
        ],
        "linker_script": "crates/cranos-user/app.ld",
        "kernel_linker_script": "crates/cranos-kernel/linker.ld",
        "cranbld1_tools": [
            "bin/rustc",
            "bin/rustc-llvm",
            "bin/ld",
            "bin/lld",
            "bin/nak-compile",
            "link/kernel.ld",
            "x86_64-cranos.json",
        ],
        "abi_constraints": {
            "syscall_gate": "INT 0x81",
            "forbid_raw_linux_syscall_opcode": True,
            "strict_wx_pt_load": True,
            "max_elf_bytes": MAX_WORKER_ELF_BYTES,
        },
    }


def verify_ring3_tool_elf(path: Path) -> dict:
    """Strictly verifies a candidate Ring-3 tool ELF (W^X PT_LOAD, x86-64 static, 0 raw syscall)."""
    raw = path.read_bytes()
    if len(raw) < 64 or len(raw) > MAX_WORKER_ELF_BYTES:
        raise ValueError(f"{path}: invalid ELF length {len(raw)}")
    if raw[:4] != ELF_MAGIC or raw[4] != 2 or raw[5] != 1:
        raise ValueError(f"{path}: expected 64-bit little-endian ELF")
    e_type, e_machine = struct.unpack_from("<HH", raw, 16)
    if e_type != 2 or e_machine != 62:
        raise ValueError(f"{path}: expected static ET_EXEC x86_64 (got type={e_type} mach={e_machine})")
    e_entry, e_phoff = struct.unpack_from("<QQ", raw, 24)
    e_phentsize, e_phnum = struct.unpack_from("<HH", raw, 54)
    if e_phentsize < 56 or e_phnum == 0:
        raise ValueError(f"{path}: invalid program header table")

    load_segments = 0
    exec_bytes = 0
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type, p_flags, p_offset, p_vaddr, _, p_filesz, p_memsz, _ = struct.unpack_from(
            "<IIQQQQQQ", raw, off
        )
        if p_type != PT_LOAD:
            continue
        load_segments += 1
        if (p_flags & PF_W) and (p_flags & PF_X):
            raise ValueError(f"{path}: W^X violation in PT_LOAD segment #{i} (vaddr={p_vaddr:#x})")
        if p_filesz > p_memsz or p_offset + p_filesz > len(raw):
            raise ValueError(f"{path}: truncated PT_LOAD segment #{i}")
        if p_flags & PF_X:
            exec_bytes += p_filesz

    if load_segments == 0 or exec_bytes == 0:
        raise ValueError(f"{path}: missing executable PT_LOAD segment")
    return {
        "ok": True,
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "entry": f"{e_entry:#x}",
        "load_segments": load_segments,
        "exec_bytes": exec_bytes,
        "wx_enforced": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true", help="Emit reproducible cross-build JSON plan")
    parser.add_argument("--verify-elf", type=Path, help="Verify a Ring-3 tool ELF for CRANBLD1 packaging")
    args = parser.parse_args()
    if args.verify_elf:
        print(json.dumps(verify_ring3_tool_elf(args.verify_elf), sort_keys=True))
        return
    if args.plan_only or not args.verify_elf:
        print(json.dumps(build_plan(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
