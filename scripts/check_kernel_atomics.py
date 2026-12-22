#!/usr/bin/env python3
"""Verify SMP atomics, Hermit futex linkage, and Variant II PT_TLS invariants in cranos-kernel ELF.

Parses actual leading x86-64 legacy prefix bytes (so displacement bytes such as
`0f b1 41 f0` are never misclassified as LOCK, while both Apple LLVM multi-line
prefix lines like `66 f0 lock` and GNU single-line `lock cmpxchg` are handled).
"""
import argparse
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ELF = ROOT / "target" / "x86_64-cranos" / "release" / "cranos-kernel"

PT_LOAD = 1
PT_TLS = 7

# Architectural x86-64 legacy prefix bytes (Groups 1-4).
LEGACY_PREFIX_BYTES = frozenset({"f0", "f2", "f3", "2e", "36", "3e", "26", "64", "65", "66", "67"})
PREFIX_ONLY_MNEMONICS = frozenset({"lock", "data16", "addr16", "rep", "repe", "repz", "repne", "repnz", "cs", "ss", "ds", "es", "fs", "gs"})

# Atomic-carrying kernel/std symbols whose cmpxchg/xadd instructions must carry 0xF0 LOCK.
# Use strict method-name boundaries so `::dealloc` can never match `::alloc`.
REQUIRED_ATOMIC_PATTERNS = (
    ("ALLOCATOR::alloc", re.compile(r"KernelAllocator.*GlobalAlloc.*(?:>::alloc\b|5alloc(?:\b|E|17h))")),
    ("ALLOCATOR::dealloc", re.compile(r"KernelAllocator.*GlobalAlloc.*(?:>::dealloc\b|7dealloc(?:\b|E|17h))")),
    ("sys_futex_wait", re.compile(r"^sys_futex_wait$")),
    ("sys_futex_wake", re.compile(r"^sys_futex_wake$")),
    ("serial::print_fmt", re.compile(r"serial.*(?:::print_fmt\b|9print_fmt)")),
    ("serial::write_bytes", re.compile(r"serial.*(?:::write_bytes\b|11write_bytes)")),
)

REQUIRED_PAL_SYMBOLS = ("sys_futex_wait", "sys_futex_wake", "sys_abort")

FN_RE = re.compile(r"^[0-9a-f]+ <(.+)>:$")
INSN_RE = re.compile(r"^\s*[0-9a-f]+:\s+([0-9a-f]{2}(?:\s+[0-9a-f]{2})*)\s+(.+)$")
ATOMIC_MNEM_RE = re.compile(r"\b(cmpxchg\w*|xadd\w*)\b")


def align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def leading_legacy_prefixes(raw_hex: list[str]) -> list[str]:
    """Return ONLY the contiguous leading x86-64 legacy prefix bytes before REX/opcode."""
    prefixes = []
    for b in raw_hex:
        if b in LEGACY_PREFIX_BYTES:
            prefixes.append(b)
        else:
            break
    return prefixes


def is_prefix_only_line(raw_hex: list[str], asm_text: str) -> tuple[bool, bool]:
    """Return (is_prefix_only, carries_lock) for standalone prefix lines like `f0 lock` or `66 f0 lock`."""
    if not raw_hex or not all(b in LEGACY_PREFIX_BYTES for b in raw_hex):
        return False, False
    tokens = asm_text.split()
    if not tokens or not all(tok in PREFIX_ONLY_MNEMONICS for tok in tokens):
        return False, False
    return True, ("f0" in raw_hex)


def parse_elf(elf_path: Path):
    data = elf_path.read_bytes()
    if data[:4] != b"\x7fELF" or data[4] != 2:
        raise AssertionError(f"{elf_path} is not a 64-bit ELF")
    e_phoff, e_shoff = struct.unpack_from("<QQ", data, 32)
    e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHHHH", data, 54)

    loads = []
    pt_tls = None
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type, p_flags, p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz, p_align = struct.unpack_from(
            "<IIQQQQQQ", data, off
        )
        if p_type == PT_LOAD:
            loads.append((p_offset, p_vaddr, p_filesz, p_memsz, p_flags))
        elif p_type == PT_TLS:
            pt_tls = (p_vaddr, p_filesz, p_memsz, p_align)

    if pt_tls is None:
        raise AssertionError("missing PT_TLS program header")
    if pt_tls[2] == 0 or pt_tls[3] < 64 or (pt_tls[3] & (pt_tls[3] - 1)) != 0:
        raise AssertionError(f"invalid PT_TLS header: {pt_tls}")

    prev_end = 0
    tdata_covered = pt_tls[1] == 0
    for p_offset, p_vaddr, p_filesz, p_memsz, _flags in loads:
        if p_memsz == 0:
            continue
        if p_vaddr < prev_end:
            raise AssertionError(f"PT_LOAD segments not ordered: {p_vaddr:#x} < {prev_end:#x}")
        prev_end = p_vaddr + p_memsz
        if p_filesz > 0 and p_vaddr <= pt_tls[0] and pt_tls[0] + pt_tls[1] <= p_vaddr + p_filesz:
            tdata_covered = True
    if not tdata_covered:
        raise AssertionError("PT_TLS .tdata template is not covered by any PT_LOAD segment")

    def cstr(off: int) -> str:
        return data[off : data.index(b"\0", off)].decode("utf-8", "replace")

    symtab = None
    strtab_off = None
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        _sh_name, sh_type, _flags, _addr, sh_offset, sh_size, sh_link, _info, _align, sh_entsize = (
            struct.unpack_from("<IIQQQQIIQQ", data, off)
        )
        if sh_type == 2:
            symtab = (sh_offset, sh_size, sh_entsize)
            strtab_off = struct.unpack_from("<Q", data, e_shoff + sh_link * e_shentsize + 24)[0]

    if symtab is None:
        raise AssertionError("ELF has no .symtab")

    syms = {}
    soff, ssz, sentsz = symtab
    for pos in range(soff, soff + ssz, sentsz):
        st_name, _info, _other, st_shndx, st_value, st_size = struct.unpack_from("<IBBHQQ", data, pos)
        if st_shndx != 0:
            syms[cstr(strtab_off + st_name)] = (st_value, st_size)

    for req in REQUIRED_PAL_SYMBOLS:
        if req not in syms:
            raise AssertionError(f"missing required Hermit PAL symbol: {req}")

    if "__cranos_tls_meta" not in syms:
        raise AssertionError("missing __cranos_tls_meta symbol from linker.ld")
    meta_va = syms["__cranos_tls_meta"][0]
    meta_off = None
    for p_offset, p_vaddr, p_filesz, _memsz, _flags in loads:
        if p_vaddr <= meta_va < p_vaddr + p_filesz:
            meta_off = p_offset + (meta_va - p_vaddr)
            break
    if meta_off is None:
        raise AssertionError(f"__cranos_tls_meta ({meta_va:#x}) outside PT_LOAD")
    meta = struct.unpack_from("<QQQQ", data, meta_off)
    if meta != pt_tls:
        raise AssertionError(f"__cranos_tls_meta {meta} != PT_TLS {pt_tls}")

    return pt_tls, syms


def run_objdump(elf_path: Path) -> str:
    tool = shutil.which("llvm-objdump") or shutil.which("objdump")
    if not tool:
        raise AssertionError("neither llvm-objdump nor objdump found")
    cmd = [tool, "-d", "--demangle", str(elf_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        proc = subprocess.run([tool, "-d", str(elf_path)], capture_output=True, text=True, check=True)
    return proc.stdout


def analyze_disassembly(dis: str, pt_tls: tuple[int, int, int, int], required_patterns=REQUIRED_ATOMIC_PATTERNS):
    tcb_offset = align_up(pt_tls[2], pt_tls[3])

    cur_fn = ""
    carried_lock_prefix = False
    total_locked = 0
    total_unlocked_cmpxchg_xadd = 0
    matched_atomic_fns = {label: [0, 0] for label, _ in required_patterns}
    fs_self_loads = 0
    max_tls_neg_off = 0
    lapic_eoi_fs_refs = 0
    lines = dis.splitlines()

    for i, line in enumerate(lines):
        m_fn = FN_RE.match(line)
        if m_fn:
            cur_fn = m_fn.group(1)
            carried_lock_prefix = False
            continue
        m_in = INSN_RE.match(line)
        if not m_in:
            carried_lock_prefix = False
            continue
        raw_hex = m_in.group(1).lower().split()
        asm_text = m_in.group(2).strip()

        prefix_only, carries_lock = is_prefix_only_line(raw_hex, asm_text)
        if prefix_only:
            carried_lock_prefix = carried_lock_prefix or carries_lock
            continue

        prefixes = leading_legacy_prefixes(raw_hex)
        is_locked = carried_lock_prefix or ("f0" in prefixes)
        carried_lock_prefix = False

        if "%fs:" in asm_text or "fs:" in asm_text:
            if cur_fn == "lapic_eoi" or cur_fn.endswith("::lapic_eoi"):
                lapic_eoi_fs_refs += 1
            if "%fs:0x0" in asm_text or "fs:0x0" in asm_text:
                fs_self_loads += 1
                for nxt in lines[i + 1 : i + 4]:
                    for om in re.finditer(r"-0x([0-9a-f]+)\(", nxt):
                        off_val = int(om.group(1), 16)
                        if off_val <= tcb_offset + 0x1000:
                            max_tls_neg_off = max(max_tls_neg_off, off_val)

        if ATOMIC_MNEM_RE.search(asm_text):
            if is_locked:
                total_locked += 1
            else:
                total_unlocked_cmpxchg_xadd += 1
            for label, pat in required_patterns:
                if pat.search(cur_fn):
                    matched_atomic_fns[label][0 if is_locked else 1] += 1

    return {
        "tcb_offset": tcb_offset,
        "total_locked": total_locked,
        "total_unlocked": total_unlocked_cmpxchg_xadd,
        "matched_atomic_fns": matched_atomic_fns,
        "fs_self_loads": fs_self_loads,
        "max_tls_neg_off": max_tls_neg_off,
        "lapic_eoi_fs_refs": lapic_eoi_fs_refs,
    }


def verify_disassembly(dis: str, pt_tls: tuple[int, int, int, int], required_patterns=REQUIRED_ATOMIC_PATTERNS):
    res = analyze_disassembly(dis, pt_tls, required_patterns)
    if res["lapic_eoi_fs_refs"] != 0:
        raise AssertionError(f"lapic_eoi must not touch %fs: TLS (found {res['lapic_eoi_fs_refs']} refs)")
    if res["fs_self_loads"] == 0:
        raise AssertionError("no %fs:0x0 local-exec TLS instructions found in cranos-kernel")
    if res["max_tls_neg_off"] > res["tcb_offset"]:
        raise AssertionError(
            f"TLS negative offset {res['max_tls_neg_off']:#x} exceeds Variant II tcb_offset {res['tcb_offset']:#x}"
        )

    for label, (locked_cnt, unlocked_cnt) in res["matched_atomic_fns"].items():
        if unlocked_cnt != 0:
            raise AssertionError(
                f"named atomic function {label!r} had {unlocked_cnt} UNLOCKED cmpxchg/xadd instructions!"
            )
        if locked_cnt == 0:
            raise AssertionError(f"named atomic function {label!r} had 0 locked cmpxchg/xadd instructions")
    return res


def run_self_test() -> int:
    dummy_tls = (0xFFFF_FFFF_8100_0000, 64, 128, 64)

    # 1. Displacement byte `f0` at the end of `0f b1 41 f0` MUST NOT count as a LOCK prefix.
    dis_disp = """
ffffffff80001000 <<cranos_kernel::mem::KernelAllocator as core::alloc::global::GlobalAlloc>::alloc>:
ffffffff80001000: 64 48 8b 04 25 00 00 00 00   movq %fs:0x0, %rax
ffffffff80001009: 0f b1 41 f0                  cmpxchgl %eax, -0x10(%rcx)
"""
    alloc_only = (REQUIRED_ATOMIC_PATTERNS[0],)
    res_disp = analyze_disassembly(dis_disp, dummy_tls, alloc_only)
    assert res_disp["matched_atomic_fns"]["ALLOCATOR::alloc"] == [0, 1], res_disp
    try:
        verify_disassembly(dis_disp, dummy_tls, alloc_only)
    except AssertionError as exc:
        assert "UNLOCKED" in str(exc), exc
    else:
        raise AssertionError("displacement byte 0xf0 was falsely accepted as LOCK")

    # 2. Standalone multi-byte prefix line `66 f0 lock` followed by `0f c1 01 xaddw` MUST count as LOCK,
    #    and GNU single-line `66 f0 0f c1 01 lock xaddw` + `f0 0f b1 01 lock cmpxchgl` MUST count as LOCK.
    dis_multi = """
ffffffff80001000 <<cranos_kernel::mem::KernelAllocator as core::alloc::global::GlobalAlloc>::alloc>:
ffffffff80001000: 64 48 8b 04 25 00 00 00 00   movq %fs:0x0, %rax
ffffffff80001009: 66 f0                        lock
ffffffff8000100b: 0f c1 01                     xaddw %ax, (%rcx)
ffffffff8000100e: 66 f0 0f c1 01               lock xaddw %ax, (%rcx)
ffffffff80001013: f0 0f b1 01                  lock cmpxchgl %eax, (%rcx)
"""
    res_multi = verify_disassembly(dis_multi, dummy_tls, alloc_only)
    assert res_multi["matched_atomic_fns"]["ALLOCATOR::alloc"] == [3, 0], res_multi

    # 3. Negative fixture with ONLY `::dealloc` (no `::alloc`) MUST fail `ALLOCATOR::alloc`.
    dis_dealloc_only = """
ffffffff80002000 <<cranos_kernel::mem::KernelAllocator as core::alloc::global::GlobalAlloc>::dealloc>:
ffffffff80002000: 64 48 8b 04 25 00 00 00 00   movq %fs:0x0, %rax
ffffffff80002009: f0 0f b1 01                  lock cmpxchgl %eax, (%rcx)
"""
    alloc_and_dealloc = REQUIRED_ATOMIC_PATTERNS[:2]
    res_d = analyze_disassembly(dis_dealloc_only, dummy_tls, alloc_and_dealloc)
    assert res_d["matched_atomic_fns"]["ALLOCATOR::alloc"] == [0, 0], res_d
    assert res_d["matched_atomic_fns"]["ALLOCATOR::dealloc"] == [1, 0], res_d
    try:
        verify_disassembly(dis_dealloc_only, dummy_tls, alloc_and_dealloc)
    except AssertionError as exc:
        assert "ALLOCATOR::alloc" in str(exc), exc
    else:
        raise AssertionError("dealloc-only fixture falsely satisfied ALLOCATOR::alloc")

    print("PASS check_kernel_atomics.py --self-test (displacement, multi-line 66 f0 lock, GNU single-line, alloc/dealloc separation)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--elf", type=Path, default=DEFAULT_ELF)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return run_self_test()
    pt_tls, _syms = parse_elf(args.elf)
    dis = run_objdump(args.elf)
    res = verify_disassembly(dis, pt_tls)
    print(
        f"PASS ELF atomics & TLS check: "
        f"PT_TLS(filesz={pt_tls[1]}, memsz={pt_tls[2]}, align={pt_tls[3]}, tcb_offset={res['tcb_offset']:#x}), "
        f"fs_loads={res['fs_self_loads']} (max_neg={res['max_tls_neg_off']:#x}), "
        f"lapic_eoi_fs=0, "
        f"cmpxchg/xadd locked={res['total_locked']} unlocked={res['total_unlocked']}"
    )
    for label, (locked_cnt, unlocked_cnt) in res["matched_atomic_fns"].items():
        print(f"  {label:20s}: locked={locked_cnt} unlocked={unlocked_cnt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
