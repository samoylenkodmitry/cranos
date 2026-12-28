#!/usr/bin/env python3
"""Offline static scoreboard, barrier, and structural auditor for embedded sm_75 Turing SASS blobs."""

from __future__ import annotations

import pathlib
import re
import struct
import sys

EXIT_OPCODE = 0x94D
NOP_OPCODE = 0x918
BRA_OPCODE = 0x947

BLOB_RE = re.compile(
    r"pub static (K_[A-Z0-9_]+): NvKernelBlob = NvKernelBlob \{\s*"
    r'name: "([^"]+)",\s*'
    r"nregs: (\d+),\s*"
    r"nbar: (\d+),\s*"
    r"shmem: (\d+),\s*"
    r"cbuf0_size: (\d+),\s*"
    r"param_off: (\d+),\s*"
    r"param_sz: (\d+),\s*"
    r"code: &\[(.*?)\],",
    re.DOTALL,
)


def parse_blobs(path: pathlib.Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    blobs = []
    for m in BLOB_RE.finditer(text):
        sym, name, nregs, nbar, shmem, cbuf0, poff, psz, code_str = m.groups()
        raw = bytes(int(tok, 0) for tok in re.findall(r"0x[0-9a-fA-F]+|\d+", code_str))
        blobs.append(
            {
                "file": path.name,
                "sym": sym,
                "name": name,
                "code": raw,
                "num_regs": int(nregs),
                "num_barriers": int(nbar),
                "shared_mem": int(shmem),
                "cbuf0_size": int(cbuf0),
                "param_off": int(poff),
                "param_sz": int(psz),
            }
        )
    return blobs


def audit_blob(blob: dict) -> list[str]:
    errs: list[str] = []
    code = blob["code"]
    name = blob["name"]
    if len(code) == 0 or len(code) % 16 != 0:
        return [f"{name}: length {len(code)} is not a positive multiple of 16B"]
    if len(code) % 128 != 0:
        errs.append(f"{name}: length {len(code)} is not 128B cache-line aligned")
    if blob["num_regs"] == 0 or blob["num_regs"] > 255:
        errs.append(f"{name}: invalid num_regs={blob['num_regs']}")
    if blob["shared_mem"] > 65536:
        errs.append(f"{name}: shared_mem={blob['shared_mem']} exceeds 64 KiB Turing limit")
    if blob["cbuf0_size"] < 0x160:
        errs.append(f"{name}: cbuf0_size={blob['cbuf0_size']} below param base 0x160")
    if blob["param_off"] + blob["param_sz"] > blob["cbuf0_size"]:
        errs.append(
            f"{name}: param range {blob['param_off']}+{blob['param_sz']} exceeds cbuf0_size={blob['cbuf0_size']}"
        )

    n_insns = len(code) // 16
    exits = 0
    zero_insns = 0
    bar_set = 0
    bar_wait = 0
    bad_bar = 0
    yield_cnt = 0
    stall_sum = 0

    for i in range(n_insns):
        lo, hi = struct.unpack_from("<QQ", code, i * 16)
        if lo == 0 and hi == 0:
            zero_insns += 1
            continue
        opcode = lo & 0xFFF
        if opcode == EXIT_OPCODE:
            exits += 1
        stall = (hi >> 41) & 0xF
        yld = (hi >> 45) & 0x1
        wr_bar = (hi >> 46) & 0x7
        rd_bar = (hi >> 49) & 0x7
        wt_mask = (hi >> 52) & 0x3F
        stall_sum += stall
        yield_cnt += yld
        if wr_bar == 6 or rd_bar == 6:
            bad_bar += 1
        if wr_bar < 6:
            bar_set |= 1 << wr_bar
        if rd_bar < 6:
            bar_set |= 1 << rd_bar
        bar_wait |= wt_mask

    if exits == 0:
        errs.append(f"{name}: no EXIT (0x94d) instruction found")
    if bad_bar:
        errs.append(f"{name}: {bad_bar} instructions use reserved Turing barrier slot 6")
    unwaited = bar_set & ~bar_wait
    if unwaited:
        errs.append(f"{name}: scoreboard barrier(s) set but never waited: mask=0x{unwaited:02x}")
    unset_waits = bar_wait & ~bar_set
    if unset_waits:
        errs.append(f"{name}: scoreboard barrier(s) waited but never set: mask=0x{unset_waits:02x}")
    if zero_insns == n_insns:
        errs.append(f"{name}: entire payload is zeroed")

    blob["insns"] = n_insns
    blob["exits"] = exits
    blob["bar_mask"] = bar_set
    blob["avg_stall"] = stall_sum / max(1, n_insns - zero_insns)
    blob["yield_pct"] = 100.0 * yield_cnt / max(1, n_insns - zero_insns)
    return errs


def main() -> int:
    repo = pathlib.Path(__file__).resolve().parent.parent
    src_dir = repo / "crates" / "cranos-nv" / "src"
    files = sorted(src_dir.glob("*kernels.rs"))
    if not files:
        print("No *kernels.rs files found in crates/cranos-nv/src", file=sys.stderr)
        return 1

    total_blobs = 0
    total_bytes = 0
    total_insns = 0
    failures: list[str] = []
    verbose = "--verbose" in sys.argv or "-v" in sys.argv

    for path in files:
        blobs = parse_blobs(path)
        for b in blobs:
            total_blobs += 1
            total_bytes += len(b["code"])
            errs = audit_blob(b)
            total_insns += b.get("insns", 0)
            failures.extend(errs)
            if verbose:
                print(
                    f"  {b['file']:28s} {b['name']:30s} {len(b['code']):6d}B "
                    f"insns={b.get('insns',0):4d} regs={b['num_regs']:2d} "
                    f"shm={b['shared_mem']:4d}B bars=0x{b.get('bar_mask',0):02x} "
                    f"stall={b.get('avg_stall',0):.2f} yld={b.get('yield_pct',0):4.1f}%"
                )

    print(
        f"[audit_sass] files={len(files)} kernels={total_blobs} "
        f"bytes={total_bytes} insns={total_insns} errors={len(failures)}"
    )
    for err in failures:
        print(f"  ERROR: {err}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
