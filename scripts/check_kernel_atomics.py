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
RING3_WINDOW_SYMBOLS = (
    "__cranos_ring3_enter_user_fs_start",
    "__cranos_ring3_enter_user_fs_end",
    "__cranos_ring3_exit_user_fs_start",
    "__cranos_ring3_exit_user_fs_end",
)

FN_RE = re.compile(r"^[0-9a-f]+ <(.+)>:$")
INSN_RE = re.compile(r"^\s*([0-9a-f]+):\s+([0-9a-f]{2}(?:\s+[0-9a-f]{2})*)\s+(.+)$")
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
        if line.endswith(">:") and (m_fn := FN_RE.match(line)):
            cur_fn = m_fn.group(1)
            carried_lock_prefix = False
            continue
        # Only a LOCK byte, an atomic mnemonic or an FS reference can start a
        # match. After a standalone LOCK, parse every line until it is consumed
        # or cleared. An unrelated instruction must break the prefix chain.
        if (not carried_lock_prefix and "f0" not in line and "cmpxchg" not in line
                and "xadd" not in line and "fs:" not in line):
            continue
        m_in = INSN_RE.match(line)
        if not m_in:
            carried_lock_prefix = False
            continue
        raw_hex = m_in.group(2).lower().split()
        asm_text = m_in.group(3).strip()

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


def _sim_ring3_dispatch(
    insns: dict[int, tuple[bytes, int]],
    start_ip: int,
    *,
    cs: int,
    rip: int,
    r13: int,
    user_fs_ips: set[int],
    kernel_ips: set[int],
) -> str:
    ip = start_ip
    rax = 0
    rcx = 0
    zf = False
    cf = False
    for _ in range(64):
        if ip in user_fs_ips:
            return "user_fs"
        if ip in kernel_ips:
            return "kernel"
        if ip not in insns:
            raise AssertionError(f"ring3 dispatch jumped outside decoded stub: {ip:#x}")
        raw, next_ip = insns[ip]
        if raw == b"\x45\x31\xed":  # xorl %r13d, %r13d
            r13 = 0
            zf = True
            ip = next_ip
        elif raw == b"\x4d\x85\xed":  # testq %r13, %r13
            zf = r13 == 0
            ip = next_ip
        elif len(raw) == 11 and raw[:3] == b"\x48\xf7\x83" and raw[7:] == b"\x03\x00\x00\x00":
            # testq $0x3, disp32(%rbx)
            zf = (cs & 3) == 0
            ip = next_ip
        elif len(raw) == 7 and raw[:3] == b"\x48\x8b\x83":  # movq disp32(%rbx), %rax
            rax = rip
            ip = next_ip
        elif len(raw) == 7 and raw[:3] == b"\x48\x8d\x0d":  # leaq disp32(%rip), %rcx
            disp = struct.unpack_from("<i", raw, 3)[0]
            rcx = (next_ip + disp) & 0xFFFF_FFFF_FFFF_FFFF
            ip = next_ip
        elif raw == b"\x48\x39\xc8":  # cmpq %rcx, %rax
            cf = rax < rcx
            zf = rax == rcx
            ip = next_ip
        elif len(raw) == 2 and raw[0] in (0x72, 0x73, 0x74, 0x75):
            rel = struct.unpack_from("<b", raw, 1)[0]
            cond = {0x72: cf, 0x73: not cf, 0x74: zf, 0x75: not zf}[raw[0]]
            ip = (next_ip + rel) & 0xFFFF_FFFF_FFFF_FFFF if cond else next_ip
        elif len(raw) == 6 and raw[0] == 0x0F and raw[1] in (0x82, 0x83, 0x84, 0x85):
            rel = struct.unpack_from("<i", raw, 2)[0]
            cond = {0x82: cf, 0x83: not cf, 0x84: zf, 0x85: not zf}[raw[1]]
            ip = (next_ip + rel) & 0xFFFF_FFFF_FFFF_FFFF if cond else next_ip
        else:
            raise AssertionError(f"unexpected instruction in ring3 FS dispatch at {ip:#x}: {raw.hex()}")
    raise AssertionError(f"ring3 dispatch did not terminate from {start_ip:#x}")


def verify_ring3_fs_windows(dis: str, syms: dict[str, tuple[int, int]]) -> dict[str, int]:
    """Symbolically execute the emitted entry and exit RIP-window branch code in
    `common_exception_stub` at every endpoint and interior point of both ranges."""
    for name in RING3_WINDOW_SYMBOLS:
        if name not in syms:
            raise AssertionError(f"missing Ring-3 user-FS window symbol: {name}")
    es = syms["__cranos_ring3_enter_user_fs_start"][0]
    ee = syms["__cranos_ring3_enter_user_fs_end"][0]
    xs = syms["__cranos_ring3_exit_user_fs_start"][0]
    xe = syms["__cranos_ring3_exit_user_fs_end"][0]
    if not (es < ee and xs < xe):
        raise AssertionError(f"invalid Ring-3 user-FS windows: enter=[{es:#x},{ee:#x}) exit=[{xs:#x},{xe:#x})")
    if not (ee <= xs or xe <= es):
        raise AssertionError(f"overlapping Ring-3 user-FS windows: enter=[{es:#x},{ee:#x}) exit=[{xs:#x},{xe:#x})")

    stub_insns: dict[int, tuple[bytes, int]] = {}
    in_stub = False
    ordered: list[tuple[int, bytes, int]] = []
    cont_re = re.compile(r"^\s*([0-9a-f]+):\s+([0-9a-f]{2}(?:\s+[0-9a-f]{2})*)\s*$")
    for line in dis.splitlines():
        if not in_stub and "common_exception_stub" not in line:
            continue
        m_fn = FN_RE.match(line)
        if m_fn:
            in_stub = "common_exception_stub" in m_fn.group(1)
            continue
        if not in_stub:
            continue
        m_cont = cont_re.match(line)
        if m_cont and ordered:
            extra = bytes(int(b, 16) for b in m_cont.group(2).split())
            prev_addr, prev_raw, _ = ordered[-1]
            merged = prev_raw + extra
            nxt = prev_addr + len(merged)
            ordered[-1] = (prev_addr, merged, nxt)
            stub_insns[prev_addr] = (merged, nxt)
            continue
        m_in = INSN_RE.match(line)
        if not m_in:
            continue
        addr = int(m_in.group(1), 16)
        raw = bytes(int(b, 16) for b in m_in.group(2).split())
        nxt = addr + len(raw)
        stub_insns[addr] = (raw, nxt)
        ordered.append((addr, raw, nxt))

    if not ordered:
        raise AssertionError("common_exception_stub not found in disassembly")

    # Entry dispatcher starts at `xorl %r13d, %r13d` (`45 31 ed`), terminates at
    # `mov $0xc0000100, %ecx` (`b9 00 01 00 c0`, user-FS save/restore) or `cld` (`fc`, kernel skip).
    entry_start = next((a for a, r, _ in ordered if r == b"\x45\x31\xed"), None)
    entry_user_fs = next((a for a, r, _ in ordered if entry_start and a > entry_start and r == b"\xb9\x00\x01\x00\xc0"), None)
    entry_kernel = next((a for a, r, _ in ordered if entry_start and a > entry_start and r == b"\xfc"), None)
    if None in (entry_start, entry_user_fs, entry_kernel):
        raise AssertionError(f"could not locate entry FS dispatch anchors: {(entry_start, entry_user_fs, entry_kernel)}")

    # Exit dispatcher starts at `testq %r13, %r13` (`4d 85 ed`), terminates at
    # `mov %r12, %rax` (`4c 89 e0`, user-FS epilogue) or `pop %r15` (`41 5f`, kernel epilogue).
    exit_start = next((a for a, r, _ in ordered if r == b"\x4d\x85\xed"), None)
    exit_kernel = next((a for a, r, _ in ordered if exit_start and a > exit_start and r == b"\x41\x5f"), None)
    exit_user_fs = next((a for a, r, _ in ordered if exit_start and a > exit_start and r == b"\x4c\x89\xe0"), None)
    if None in (exit_start, exit_kernel, exit_user_fs):
        raise AssertionError(f"could not locate exit FS dispatch anchors: {(exit_start, exit_kernel, exit_user_fs)}")

    # The ordinary kernel/AP epilogue (`12:`) must lie strictly outside `[xs, xe)`.
    if xs <= exit_kernel < xe:
        raise AssertionError(f"kernel epilogue {exit_kernel:#x} overlaps user-FS exit window [{xs:#x}, {xe:#x})")

    test_rips = [
        (es - 1, "kernel", "enter_start-1"),
        (es, "user_fs", "enter_start"),
        (es + 1 if es + 1 < ee else es, "user_fs", "enter_interior"),
        (ee - 1, "user_fs", "enter_end-1"),
        (ee, "kernel", "enter_end"),
        (xs - 1, "kernel", "exit_start-1"),
        (xs, "user_fs", "exit_start"),
        (xs + 1 if xs + 1 < xe else xs, "user_fs", "exit_interior"),
        (xe - 1, "user_fs", "exit_end-1"),
        (xe, "kernel", "exit_end"),
    ]

    # Entry checks: Ring 3 always switches; Ring 0 switches iff inside either window.
    got = _sim_ring3_dispatch(
        stub_insns, entry_start, cs=0x23, rip=es - 0x100, r13=0,
        user_fs_ips={entry_user_fs}, kernel_ips={entry_kernel},
    )
    if got != "user_fs":
        raise AssertionError(f"entry Ring-3 CS failed: got {got}")
    for rip, want, label in test_rips:
        got = _sim_ring3_dispatch(
            stub_insns, entry_start, cs=0x08, rip=rip, r13=0,
            user_fs_ips={entry_user_fs}, kernel_ips={entry_kernel},
        )
        if got != want:
            raise AssertionError(f"entry dispatch mismatch at {label} ({rip:#x}): got {got}, want {want}")

    # Exit checks: r13=0 always stays kernel; r13=1 + Ring 3 restores user FS;
    # r13=1 + Ring 0 restores user FS iff inside either window.
    for rip in (es, xs, es - 0x100):
        got = _sim_ring3_dispatch(
            stub_insns, exit_start, cs=0x08, rip=rip, r13=0,
            user_fs_ips={exit_user_fs}, kernel_ips={exit_kernel},
        )
        if got != "kernel":
            raise AssertionError(f"exit dispatch with r13=0 mismatch at {rip:#x}: got {got}")
    got = _sim_ring3_dispatch(
        stub_insns, exit_start, cs=0x23, rip=es - 0x100, r13=1,
        user_fs_ips={exit_user_fs}, kernel_ips={exit_kernel},
    )
    if got != "user_fs":
        raise AssertionError(f"exit Ring-3 CS with r13=1 failed: got {got}")
    for rip, want, label in test_rips:
        got = _sim_ring3_dispatch(
            stub_insns, exit_start, cs=0x08, rip=rip, r13=1,
            user_fs_ips={exit_user_fs}, kernel_ips={exit_kernel},
        )
        if got != want:
            raise AssertionError(f"exit dispatch mismatch at {label} ({rip:#x}): got {got}, want {want}")

    return {"enter_len": ee - es, "exit_len": xe - xs, "cases": len(test_rips) * 2}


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

    # A standalone LOCK can cross another prefix, but never a normal instruction,
    # a symbol boundary or a blank line. The unlocked instructions have no f0 byte.
    split_lock = """1000: f0  lock
1001: 66  data16
1002: 0f c1 01  xaddw %ax, (%rcx)
1005: f0  lock
1006: 90  nop
1007: 0f b1 01  cmpxchgl %eax, (%rcx)
100a: f0  lock
100b <lapic_eoi>:
100b: 0f c1 01  xaddl %eax, (%rcx)
100e: 64 48 8b 00  movq %fs:(%rax), %rax
1012: f0  lock

1013: 0f b1 01  cmpxchgl %eax, (%rcx)
"""
    split = analyze_disassembly(split_lock, dummy_tls)
    assert (split["total_locked"], split["total_unlocked"]) == (1, 3), split
    assert split["lapic_eoi_fs_refs"] == 1, split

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

    # 4. Negative Ring-3 exit-window fixture reproducing `73 00` (`jae 12f` falling through to `12:`)
    #    MUST fail at `exit_start`, whereas fixing `73 00` -> `72 1d` (`jb 14f`) MUST pass every endpoint.
    buggy_stub = """
ffffffff800165ec <cranos_kernel::idt::common_exception_stub>:
ffffffff80016606: 45 31 ed                      xorl %r13d, %r13d
ffffffff80016609: 48 f7 83 90 00 00 00 03 00 00 00 testq $0x3, 0x90(%rbx)
ffffffff80016614: 75 37                         jne 0xffffffff8001664d
ffffffff80016616: 48 8b 83 88 00 00 00          movq 0x88(%rbx), %rax
ffffffff8001661d: 48 8d 0d 28 02 00 00          leaq 0x228(%rip), %rcx
ffffffff80016624: 48 39 c8                      cmpq %rcx, %rax
ffffffff80016627: 72 0c                         jb 0xffffffff80016635
ffffffff80016629: 48 8d 0d 59 02 00 00          leaq 0x259(%rip), %rcx
ffffffff80016630: 48 39 c8                      cmpq %rcx, %rax
ffffffff80016633: 72 18                         jb 0xffffffff8001664d
ffffffff80016635: 48 8d 0d 1b 01 00 00          leaq 0x11b(%rip), %rcx
ffffffff8001663c: 48 39 c8                      cmpq %rcx, %rax
ffffffff8001663f: 72 38                         jb 0xffffffff80016679
ffffffff80016641: 48 8d 0d 2c 01 00 00          leaq 0x12c(%rip), %rcx
ffffffff80016648: 48 39 c8                      cmpq %rcx, %rax
ffffffff8001664b: 73 2c                         jae 0xffffffff80016679
ffffffff8001664d: b9 00 01 00 c0                movl $0xc0000100, %ecx
ffffffff80016679: fc                            cld
ffffffff800166e0: 4d 85 ed                      testq %r13, %r13
ffffffff800166e3: 74 44                         je 0xffffffff80016729
ffffffff800166e5: 48 f7 83 90 00 00 00 03 00 00 00 testq $0x3, 0x90(%rbx)
ffffffff800166f0: 75 54                         jne 0xffffffff80016746
ffffffff800166f2: 48 8b 83 88 00 00 00          movq 0x88(%rbx), %rax
ffffffff800166f9: 48 8d 0d 4c 01 00 00          leaq 0x14c(%rip), %rcx
ffffffff80016700: 48 39 c8                      cmpq %rcx, %rax
ffffffff80016703: 72 0c                         jb 0xffffffff80016711
ffffffff80016705: 48 8d 0d 7d 01 00 00          leaq 0x17d(%rip), %rcx
ffffffff8001670c: 48 39 c8                      cmpq %rcx, %rax
ffffffff8001670f: 72 35                         jb 0xffffffff80016746
ffffffff80016711: 48 8d 0d 3f 00 00 00          leaq 0x3f(%rip), %rcx
ffffffff80016718: 48 39 c8                      cmpq %rcx, %rax
ffffffff8001671b: 72 0c                         jb 0xffffffff80016729
ffffffff8001671d: 48 8d 0d 50 00 00 00          leaq 0x50(%rip), %rcx
ffffffff80016724: 48 39 c8                      cmpq %rcx, %rax
ffffffff80016727: 73 00                         jae 0xffffffff80016729
ffffffff80016729: 41 5f                         popq %r15
ffffffff80016746: 4c 89 e0                      movq %r12, %rax
"""
    stub_syms = {
        "__cranos_ring3_enter_user_fs_start": (0xFFFFFFFF8001684C, 0),
        "__cranos_ring3_enter_user_fs_end": (0xFFFFFFFF80016889, 0),
        "__cranos_ring3_exit_user_fs_start": (0xFFFFFFFF80016757, 0),
        "__cranos_ring3_exit_user_fs_end": (0xFFFFFFFF80016774, 0),
    }
    try:
        verify_ring3_fs_windows(buggy_stub, stub_syms)
    except AssertionError as exc:
        assert "exit_start" in str(exc), exc
    else:
        raise AssertionError("buggy `73 00` exit-window fallthrough was falsely accepted")
    fixed_stub = buggy_stub.replace("73 00                         jae 0xffffffff80016729", "72 1d                         jb 0xffffffff80016746")
    verify_ring3_fs_windows(fixed_stub, stub_syms)

    print("PASS check_kernel_atomics.py --self-test (displacement, multi-line 66 f0 lock, GNU single-line, alloc/dealloc separation, ring3 FS-window dispatch)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--elf", type=Path, default=DEFAULT_ELF)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return run_self_test()
    pt_tls, syms = parse_elf(args.elf)
    dis = run_objdump(args.elf)
    res = verify_disassembly(dis, pt_tls)
    win = verify_ring3_fs_windows(dis, syms)
    print(
        f"PASS ELF atomics & TLS check: "
        f"PT_TLS(filesz={pt_tls[1]}, memsz={pt_tls[2]}, align={pt_tls[3]}, tcb_offset={res['tcb_offset']:#x}), "
        f"fs_loads={res['fs_self_loads']} (max_neg={res['max_tls_neg_off']:#x}), "
        f"lapic_eoi_fs=0, "
        f"cmpxchg/xadd locked={res['total_locked']} unlocked={res['total_unlocked']}, "
        f"ring3_fs_windows(enter={win['enter_len']}B, exit={win['exit_len']}B, checked={win['cases']} cases)"
    )
    for label, (locked_cnt, unlocked_cnt) in res["matched_atomic_fns"].items():
        print(f"  {label:20s}: locked={locked_cnt} unlocked={unlocked_cnt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
