#!/usr/bin/env python3
"""Compare Rust programs compiled on CranOS with the pinned x86-64 Linux rustc.

Covers the Track F Section 9 acceptance gate (#173):
  1. 1,000 distinct deterministic Rust programs across 20 language families
     (arithmetic, checked/saturating ops, bitwise counts, shifts, u128, byte
     sorting, GCD/labeled loops, slices/binary_search, recursion, closures,
     generic + dyn trait dispatch, Vec/BTreeMap alloc, UTF-8 strings, f64,
     formatting, Result/Option ? propagation, and const-eval lookup tables).
  2. Compile-fail diagnostic code parity (E0308, E0382, E0502, E0597, E0277).
  3. 3x clean deterministic artifact SHA-256 verification across clock ticks.
  4. Paired ABAB native-vs-Linux clean-build timing ratio measurement on
     identical hardware and compiler flags (target <= 1.5x).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tempfile
import time

from build_native_rustc import PINNED_COMMIT, PINNED_TOOLCHAIN
from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_native_compiler_boot import ROOT, call_tool, wait_scan
from test_task_boot import probe
from test_worker_boot import NETWORK, post_json

# 20 distinct language families x 10 input transforms x 5 output transforms = 1,000 programs.
# All overflow is explicit. The common code observes no host services.
FAMILIES = (
    # 0. Wrapping multiply/add + bit reversal
    "x.wrapping_mul(x >> 7).wrapping_add(x.reverse_bits())",
    # 1. Signed i32 arithmetic shift
    "{ let n = (x as i32).wrapping_mul(-7919); (n >> (x % 32)) as u64 }",
    # 2. 128-bit wide multiplication
    """{ let wide = (x as u128) * 0xd4c53ab412345679u128;
        (wide >> 64) as u64 ^ wide as u64 }""",
    # 3. Byte array rotate + unstable sort
    """{ let mut a = x.to_be_bytes();
        a.rotate_left((x & 7) as usize);
        a.sort_unstable();
        u64::from_le_bytes(a) }""",
    # 4. While-loop Euclidean GCD
    """{ let mut a = x; let mut b = x.rotate_left(17);
        while b != 0 { (a, b) = (b, a % b); }
        x.wrapping_div(a | 1) }""",
    # 5. Vec insert + iterator fold
    """{ let mut v = alloc::vec![x, !x, x.swap_bytes()];
        v.insert(1, x.reverse_bits());
        v.into_iter().enumerate().fold(0, |a, (i, b)| a ^ b.rotate_left(i as u32)) }""",
    # 6. Tagged enum construction and pattern match
    """{ enum Word { Small(u8), Large(u64), Zero }
        let w = match x & 3 { 0 => Word::Zero, 1 => Word::Small(x as u8), _ => Word::Large(x) };
        match w { Word::Small(n) => n as u64, Word::Large(n) => n / 13, Word::Zero => 0 } }""",
    # 7. Const-generic array reduction
    """{ fn sum<const N: usize>(v: [u16; N]) -> u64 {
            v.iter().map(|&n| n.wrapping_mul(n) as u64).sum()
        }
        sum([x as u16, (x >> 16) as u16]) ^ sum([(x >> 32) as u16; 3]) }""",
    # 8. IEEE-754 f64 arithmetic bit pattern
    """{ let n = (x as i32) as f64;
        (n * 0.625 + 1.25).to_bits() }""",
    # 9. alloc::format! hex and signed decimal hashing
    """{ let s = alloc::format!("{:x}/{}", x, x as i64);
        s.bytes().fold(1u64, |a, b| a.wrapping_mul(257) ^ b as u64) }""",
    # 10. Checked, saturating, and overflowing arithmetic
    """{ let a = x as i64;
        let b = (x.rotate_left(29) as i64) | 1;
        let (ov, fl) = a.overflowing_mul(b);
        let d = a.checked_div(if (x & 7) == 0 { 0 } else { b }).unwrap_or(-1);
        (a.saturating_sub(b) as u64) ^ (ov as u64) ^ (d as u64) ^ (fl as u64) }""",
    # 11. Bit counts and signed/unsigned wrapping shifts
    """{ let sh = (x & 63) as u32;
        let c = (x.count_ones() as u64) | ((x.leading_zeros() as u64) << 8)
            | ((x.trailing_zeros() as u64) << 16);
        x.wrapping_shl(sh) ^ ((x as i64).wrapping_shr(sh) as u64) ^ c }""",
    # 12. Nested labeled loops with break/continue
    """{ let mut n = (x % 97) + 3;
        let mut acc = 0u64;
        'outer: for r in 0u64..12 {
            for k in 0u64..6 {
                acc = acc.wrapping_add(n.wrapping_mul(r + 1) ^ k);
                if n <= 1 { break 'outer; }
                if n % 2 == 0 { n /= 2; continue; }
                n = n.wrapping_mul(3).wrapping_add(1);
            }
        }
        acc ^ n }""",
    # 13. Slice split_at, binary_search, and bounds-checked get()
    """{ let mut a = [0u16; 8];
        for i in 0..8 { a[i] = (x.rotate_left((i * 7) as u32) & 0x0fff) as u16; }
        a.sort_unstable();
        let (l, r) = a.split_at((x as usize) & 7);
        let key = a[(x.rotate_right(5) as usize) & 7];
        let found = a.binary_search(&key).is_ok() as u64;
        let oob = a.get(8 + ((x as usize) & 3)).is_none() as u64;
        l.iter().chain(r.iter()).fold(found | (oob << 1), |acc, &v| acc.wrapping_mul(31).wrapping_add(v as u64)) }""",
    # 14. Bounded recursion
    """{ fn rec(depth: u32, v: u64) -> u64 {
            if depth == 0 { v ^ 0x55aa_55aa } else {
                let next = v.rotate_left(5).wrapping_add(depth as u64 * 17);
                rec(depth - 1, next) ^ (v >> 3)
            }
        }
        rec((x & 7) as u32 + 2, x) }""",
    # 15. Capturing FnMut closure and iterator combinators
    """{ let mut state = x ^ 0x9e37_79b9_7f4a_7c15;
        let mut step = |v: u64| {
            state = state.rotate_left(11).wrapping_add(v | 1);
            state ^ (v >> 2)
        };
        [x, x >> 16, x >> 32, x >> 48, !x, x.swap_bytes()]
            .into_iter()
            .filter(|v| (v & 3) != 2)
            .map(|v| step(v))
            .fold(0u64, |a, b| a.wrapping_add(b)) ^ state }""",
    # 16. Generic monomorphization + dynamic trait object (&dyn) dispatch
    """{ trait Mix { fn mix(&self, acc: u64, v: u64) -> u64; }
        struct AddM(u64);
        struct XorM(u64);
        impl Mix for AddM { fn mix(&self, acc: u64, v: u64) -> u64 { acc.wrapping_add(v ^ self.0) } }
        impl Mix for XorM { fn mix(&self, acc: u64, v: u64) -> u64 { acc.rotate_left(9) ^ v.wrapping_add(self.0) } }
        fn run_gen<M: Mix>(m: &M, v: u64) -> u64 { m.mix(v, v.rotate_right(3)) }
        let a = AddM(x & 0xffff);
        let b = XorM(x.rotate_right(16));
        let ops: [&dyn Mix; 2] = [&a, &b];
        ops.iter().fold(run_gen(&a, x), |acc, op| op.mix(acc, x)) }""",
    # 17. alloc::collections::BTreeMap insert, overwrite, remove, ordered fold
    """{ let mut map = alloc::collections::BTreeMap::new();
        for i in 0u64..8 {
            let k = (x.rotate_left((i * 5) as u32) ^ i) % 13;
            map.insert(k, x.wrapping_add(i * 19));
        }
        if let Some(&first_k) = map.keys().next() { map.remove(&first_k); }
        map.into_iter().fold(0u64, |acc, (k, v)| acc.rotate_left(3) ^ k.wrapping_mul(257).wrapping_add(v)) }""",
    # 18. Multi-byte UTF-8 String and &str operations
    r"""{ let base = match x & 3 {
            0 => "cranos-\u{03bb}-rust",
            1 => "kernel:\u{2713}:ok",
            2 => "utf8-\u{1f980}-diff",
            _ => "slice-\u{00e9}-gate",
        };
        let mut s = alloc::string::String::from(base);
        s.push(':');
        s.push((b'a' + ((x as u8) % 26)) as char);
        let replaced = s.replace('-', "_");
        let cnt = (replaced.chars().count() as u64) ^ ((replaced.len() as u64) << 16);
        replaced.bytes().fold(cnt, |a, b| a.wrapping_mul(131).wrapping_add(b as u64)) }""",
    # 19. Result/Option ? error propagation + const fn compile-time lookup table
    """{ const fn make_lut() -> [u64; 16] {
            let mut t = [0u64; 16];
            let mut i = 0usize;
            while i < 16 {
                t[i] = ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)).rotate_left((i as u32) * 3);
                i += 1;
            }
            t
        }
        const LUT: [u64; 16] = make_lut();
        fn checked_step(v: u64) -> Result<u64, u32> {
            let slot = LUT.get((v as usize) & 15).copied().ok_or(1u32)?;
            if (v & 7) == 5 { return Err(5); }
            v.checked_add(slot).ok_or(9u32)
        }
        match checked_step(x) { Ok(v) => v ^ 1, Err(e) => (e as u64) ^ LUT[(x as usize) & 15] } }""",
)

TRANSFORMS = (
    "x", "!x", "x.reverse_bits()", "x.swap_bytes()", "x.rotate_left(23)",
    "x.wrapping_mul(73)", "x.wrapping_neg()", "x ^ (x >> 19)",
    "x.wrapping_add(0x7fffffff)", "x.wrapping_sub(x.rotate_right(5))",
)
OUTPUT_TRANSFORMS = (
    "x", "!x", "x.reverse_bits()", "x.rotate_left(13)", "x ^ (x >> 19)",
)
COUNT = len(FAMILIES) * len(TRANSFORMS) * len(OUTPUT_TRANSFORMS)

# Canonical compile-fail snippets exercising rustc diagnostic code parity.
COMPILE_FAIL_CASES = (
    ("E0308", """#![no_std]
pub fn bad_type() -> u64 { "not_a_u64" }
"""),
    ("E0382", """#![no_std]
extern crate alloc;
pub fn use_after_move() -> usize {
    let s = alloc::string::String::from("moved");
    let _t = s;
    s.len()
}
"""),
    ("E0502", """#![no_std]
extern crate alloc;
pub fn borrow_conflict() -> usize {
    let mut v = alloc::vec![1u32, 2, 3];
    let r = &v[0];
    v.push(4);
    *r as usize
}
"""),
    ("E0597", """#![no_std]
pub fn dangling_borrow() -> u32 {
    let r: &u32;
    {
        let local = 42u32;
        r = &local;
    }
    *r
}
"""),
    ("E0277", """#![no_std]
struct NoOrd(u32);
fn need_ord<T: core::cmp::Ord>(v: T) -> T { v }
pub fn missing_trait_bound() { let _ = need_ord(NoOrd(1)); }
"""),
)

NATIVE = """#![no_std]
#![no_main]
extern crate cranos_hosted;
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(version: u64) -> ! {
    unsafe { cranos_hosted::run(version, app_main) }
}
fn app_main() -> i32 {
    let s = alloc::format!("{:016x}", test());
    let _ = cranos_hosted::sys::write(1, s.as_bytes());
    0
}
"""
REFERENCE = 'fn main() { print!("{:016x}", test()); }\n'


def benchmark_source():
    """Return a substantial multi-feature program for determinism and ABAB build-time parity."""
    body_blocks = []
    for fam_idx, expr in enumerate(FAMILIES):
        delta = ((fam_idx + 1) * 0x9E37_79B9_7F4A_7C15) & ((1 << 64) - 1)
        body_blocks.append(
            f"    {{\n"
            f"        let x = core::hint::black_box(out.wrapping_add(0x{delta:016x}u64));\n"
            f"        let r = {expr};\n"
            f"        out = out.rotate_left(7).wrapping_add(r);\n"
            f"    }}"
        )
    joined = "\n".join(body_blocks)
    return (
        "extern crate alloc;\n"
        "fn test() -> u64 {\n"
        "    let mut out = 0x1234_5678_9abc_def0u64;\n"
        f"{joined}\n"
        "    out\n"
        "}\n"
    )


def program(index):
    if not 0 <= index < COUNT:
        raise ValueError("program index out of range")
    pair, family = divmod(index, len(FAMILIES))
    before, after = divmod(pair, len(OUTPUT_TRANSFORMS))
    seed = int.from_bytes(hashlib.sha256(str(index).encode()).digest()[:8], "little")
    return f"""extern crate alloc;
fn test() -> u64 {{
    let mut out = {seed}u64;
    for x in [0u64, 1, u64::MAX, 1 << 63, out, !out, out.reverse_bits()] {{
        let x = core::hint::black_box(x);
        let x = {TRANSFORMS[before]};
        let x = {FAMILIES[family]};
        let x = {OUTPUT_TRANSFORMS[after]};
        out = out.rotate_left(7).wrapping_add(x);
    }}
    out
}}
"""


def reference(tmp, source, *, tag="reference"):
    exe = tmp / tag
    # Match Plan::single and its standalone invocation on the native backend.
    subprocess.run(["rustc", "+" + PINNED_TOOLCHAIN, "--edition=2024",
                    "-Cpanic=abort", "-Copt-level=2", "-o", exe, "-"],
                   input=REFERENCE + source, text=True, check=True, timeout=60)
    return subprocess.check_output([exe], text=True, timeout=5)


def reference_compile_only_timed(tmp, source, *, tag="bench_ref"):
    exe = tmp / tag
    if exe.exists():
        exe.unlink()
    t0 = time.monotonic()
    subprocess.run(["rustc", "+" + PINNED_TOOLCHAIN, "--edition=2024",
                    "-Cpanic=abort", "-Copt-level=2", "-o", exe, "-"],
                   input=REFERENCE + source, text=True, check=True, timeout=120)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    out = subprocess.check_output([exe], text=True, timeout=5)
    exe.unlink(missing_ok=True)
    return elapsed_ms, out


def reference_compile_fail(tmp, source, expected_code):
    exe = tmp / f"cf_{expected_code}"
    proc = subprocess.run(
        ["rustc", "+" + PINNED_TOOLCHAIN, "--edition=2024",
         "--crate-type=lib", "-Cpanic=abort", "-Copt-level=2", "-o", exe, "-"],
        input=source, text=True, capture_output=True, timeout=60,
    )
    if proc.returncode == 0 or f"error[{expected_code}]" not in proc.stderr:
        raise AssertionError(
            f"reference compiler did not emit error[{expected_code}]: rc={proc.returncode} stderr={proc.stderr}"
        )


def verify(report, expected):
    lines = report.splitlines()
    hashes = re.findall(r"^  app\.elf \([0-9]+ bytes, kind=elf\) sha256=([0-9a-f]{64})$", report, re.M)
    if (not lines or not re.fullmatch("[0-9a-f]{16}", expected) or
            not re.match(r"build_id=\d+ exit_status=0 backend=native ", lines[0]) or
            not lines[0].endswith(" worker_allocated_after=0 arena_bytes_after=0") or
            len(hashes) != 1 or report.count("CRANOS_LD_EXEC") != 1 or
            lines[-1] != f"CRANOS_LD_EXEC rc=0 fault=0 stdout={expected} stderr="):
        raise AssertionError(f"expected {expected!r}, got {report}")
    return hashes[0]


def verify_compile_only(report):
    lines = report.splitlines()
    hashes = re.findall(r"^  app\.elf \([0-9]+ bytes, kind=elf\) sha256=([0-9a-f]{64})$", report, re.M)
    if (not lines or
            not re.match(r"build_id=\d+ exit_status=0 backend=native ", lines[0]) or
            not lines[0].endswith(" worker_allocated_after=0 arena_bytes_after=0") or
            len(hashes) != 1 or "CRANOS_LD_OK" not in report):
        raise AssertionError(f"invalid compile-only native report: {report}")
    return hashes[0]


def verify_compile_fail(report, expected_code):
    if (not report.startswith("error:") or
            f"error[{expected_code}]" not in report or
            "worker_allocated_after=0 arena_bytes_after=0" not in report or
            "CRANOS_LD_OK" in report):
        raise AssertionError(f"native compile-fail mismatch for {expected_code}: {report}")


def compile_case(client, source, expected, repeat):
    app = NATIVE + source
    wrote = call_tool(client, "write_file", path="/ram/src/app.rs", content=app)
    if not wrote.startswith(f"wrote {len(app.encode())} bytes"):
        raise AssertionError(wrote)
    hashes = set()
    for _ in range(repeat):
        report = call_tool(client, "vm_exec", action="run", backend="native_process",
                           inputs="src/app.rs", cmd="build --exec")
        hashes.add(verify(report, expected))
    if len(hashes) != 1:
        raise AssertionError(f"ELF hashes differ: {sorted(hashes)}")
    return hashes.pop()


def run_compile_fail_parity(tmp, client):
    verified = []
    for expected_code, source in COMPILE_FAIL_CASES:
        reference_compile_fail(tmp, source, expected_code)
        wrote = call_tool(client, "write_file", path="/ram/src/app.rs", content=source)
        if not wrote.startswith(f"wrote {len(source.encode())} bytes"):
            raise AssertionError(wrote)
        report = call_tool(client, "vm_exec", action="run", backend="native_process",
                           inputs="src/app.rs", cmd="build")
        verify_compile_fail(report, expected_code)
        verified.append(expected_code)
    return verified


def run_determinism_check(tmp, client, runs, sleep_s):
    source = benchmark_source()
    expected = reference(tmp, source, tag="det_ref")
    app = NATIVE + source
    wrote = call_tool(client, "write_file", path="/ram/src/app.rs", content=app)
    if not wrote.startswith(f"wrote {len(app.encode())} bytes"):
        raise AssertionError(wrote)
    hashes = []
    for i in range(runs):
        if i > 0 and sleep_s > 0:
            time.sleep(sleep_s)
        report = call_tool(client, "vm_exec", action="run", backend="native_process",
                           inputs="src/app.rs", cmd="build --exec")
        hashes.append(verify(report, expected))
    if len(set(hashes)) != 1:
        raise AssertionError(f"clean build hashes drifted across {runs} runs: {hashes}")
    return hashes[0], expected


def run_abab_benchmark(tmp, client, pairs, max_ratio, enforce_max_ratio):
    source = benchmark_source()
    app = NATIVE + source
    wrote = call_tool(client, "write_file", path="/ram/src/app.rs", content=app)
    if not wrote.startswith(f"wrote {len(app.encode())} bytes"):
        raise AssertionError(wrote)
    # One warm-up per side before timed pairs so host/guest caches are symmetric.
    _, ref_expected = reference_compile_only_timed(tmp, source, tag="bench_warm")
    warm_rep = call_tool(client, "vm_exec", action="run", backend="native_process",
                         inputs="src/app.rs", cmd="build --exec")
    warm_hash = verify(warm_rep, ref_expected)

    native_ms = []
    linux_ms = []
    hashes = {warm_hash}
    for pair in range(pairs):
        for side in ("native", "linux", "linux", "native"):
            if side == "native":
                t0 = time.monotonic()
                rep = call_tool(client, "vm_exec", action="run", backend="native_process",
                                inputs="src/app.rs", cmd="build")
                dt_ms = (time.monotonic() - t0) * 1000.0
                hashes.add(verify_compile_only(rep))
                native_ms.append(dt_ms)
            else:
                dt_ms, out = reference_compile_only_timed(tmp, source, tag=f"bench_{pair}_{len(linux_ms)}")
                if out != ref_expected:
                    raise AssertionError(f"reference output drifted: {out!r} != {ref_expected!r}")
                linux_ms.append(dt_ms)
    if len(hashes) != 1:
        raise AssertionError(f"native ELF hash drifted during benchmark: {sorted(hashes)}")
    nat_med = statistics.median(native_ms)
    lin_med = statistics.median(linux_ms)
    ratio = nat_med / lin_med if lin_med > 0 else float("inf")
    ratio_permille = int(round(ratio * 1000.0))
    if enforce_max_ratio and ratio > max_ratio:
        raise AssertionError(
            f"native/linux clean-build ratio {ratio:.3f}x ({nat_med:.1f}ms / {lin_med:.1f}ms) exceeds {max_ratio:.2f}x"
        )
    return {
        "pairs": pairs,
        "native_runs_ms": [round(v, 2) for v in native_ms],
        "linux_runs_ms": [round(v, 2) for v in linux_ms],
        "native_median_ms": round(nat_med, 2),
        "linux_median_ms": round(lin_med, 2),
        "ratio": round(ratio, 4),
        "ratio_permille": ratio_permille,
        "within_target": ratio <= max_ratio,
        "artifact_sha256": warm_hash,
    }


def run(tmp, args):
    version = subprocess.check_output(["rustc", "+" + PINNED_TOOLCHAIN, "-vV"], text=True).splitlines()
    if "commit-hash: " + PINNED_COMMIT not in version or "host: x86_64-unknown-linux-gnu" not in version:
        raise ValueError("wrong reference compiler or host")
    esp, disk = tmp / "esp.img", tmp / "compiler.img"
    shutil.copyfile(args.volume, disk)
    build_image(str(args.efi), str(esp), None, net_cfg=NETWORK)

    def check(port):
        client = CranosClient("127.0.0.1", port)
        scan = post_json(client, ROOT + "/verify", {"sha256": args.pin, "commit": PINNED_COMMIT})
        status = wait_scan(client, scan["id"])
        if status["state"] != "verified":
            raise AssertionError(status)
        results = hashlib.sha256()
        artifacts = hashlib.sha256()

        indices = list(range(args.first, args.first + args.count))
        with ThreadPoolExecutor(max_workers=args.ref_jobs) as pool:
            ref_futures = {
                idx: pool.submit(reference, tmp, program(idx), tag=f"ref_{idx}")
                for idx in indices[:args.ref_jobs * 2]
            }
            next_submit = args.ref_jobs * 2
            for pos, index in enumerate(indices):
                while next_submit < len(indices) and next_submit < pos + args.ref_jobs * 2:
                    ni = indices[next_submit]
                    ref_futures[ni] = pool.submit(reference, tmp, program(ni), tag=f"ref_{ni}")
                    next_submit += 1
                source = program(index)
                try:
                    expected = ref_futures.pop(index).result()
                    (tmp / f"ref_{index}").unlink(missing_ok=True)
                    digest = compile_case(client, source, expected, args.repeat)
                except Exception as error:
                    raise RuntimeError(f"reproduce with --first {index} --count 1 --repeat {args.repeat}") from error
                results.update(source.encode() + expected.encode())
                artifacts.update(bytes.fromhex(digest))
                if (index + 1) % 25 == 0:
                    print(f"matched through {index}", flush=True)

        compile_fail_codes = []
        if args.compile_fail:
            compile_fail_codes = run_compile_fail_parity(tmp, client)
            print(f"PASS compile-fail parity ({len(compile_fail_codes)} codes): {compile_fail_codes}", flush=True)

        det_sha = None
        if args.determinism_runs > 0:
            det_sha, det_out = run_determinism_check(tmp, client, args.determinism_runs, args.determinism_sleep)
            print(
                f"PASS determinism runs={args.determinism_runs} sha256={det_sha} stdout={det_out}",
                flush=True,
            )

        bench = None
        if args.benchmark_pairs > 0:
            bench = run_abab_benchmark(
                tmp, client, args.benchmark_pairs, args.max_ratio, args.enforce_max_ratio
            )
            print(
                f"PASS ABAB benchmark pairs={bench['pairs']} native_median_ms={bench['native_median_ms']} "
                f"linux_median_ms={bench['linux_median_ms']} ratio={bench['ratio']:.3f}x "
                f"(target<={args.max_ratio:.2f}x within={bench['within_target']})",
                flush=True,
            )

        summary = {
            "passed": True,
            "first": args.first,
            "count": args.count,
            "repeat": args.repeat,
            "families": len(FAMILIES),
            "programs_matched": args.count,
            "compile_fail_verified": len(compile_fail_codes),
            "compile_fail_codes": compile_fail_codes,
            "determinism_runs": args.determinism_runs,
            "determinism_sha256": det_sha,
            "benchmark": bench,
            "cases_digest": results.hexdigest(),
            "elfs_digest": artifacts.hexdigest(),
        }
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"PASS first={args.first} count={args.count} repeat={args.repeat} "
              f"cases={results.hexdigest()} elfs={artifacts.hexdigest()}", flush=True)

    probe(tmp, esp, volumes=(disk,), virtual_clock=True, memory_mib=4096, exercise=check)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--volume", required=True, type=Path)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, default=COUNT)
    parser.add_argument("--repeat", type=int, default=1, help="compare ELF hashes across clean native builds")
    parser.add_argument("--ref-jobs", type=int, default=4, help="host reference rustc worker threads")
    parser.add_argument("--compile-fail", action="store_true",
                        help="verify compile-fail diagnostic code parity (E0308/E0382/E0502/E0597/E0277)")
    parser.add_argument("--determinism-runs", type=int, default=0,
                        help="run N consecutive clean builds of the multi-feature program and require identical SHA-256")
    parser.add_argument("--determinism-sleep", type=float, default=1.05,
                        help="seconds to sleep between determinism runs so RTC timestamps advance")
    parser.add_argument("--benchmark-pairs", type=int, default=0,
                        help="run N paired ABAB (native/linux/linux/native) clean-build timing cycles")
    parser.add_argument("--max-ratio", type=float, default=1.5,
                        help="target native/linux clean-build time ratio (default: 1.5)")
    parser.add_argument("--enforce-max-ratio", action="store_true",
                        help="fail closed when measured native/linux ratio exceeds --max-ratio")
    parser.add_argument("--json-out", type=Path, help="optional path to write structured JSON verdict")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.ref_jobs < 1:
        parser.error("--ref-jobs must be positive")
    if args.determinism_runs < 0 or args.benchmark_pairs < 0:
        parser.error("--determinism-runs and --benchmark-pairs must be non-negative")
    if not re.fullmatch("[0-9a-f]{64}", args.pin):
        parser.error("expected a SHA-256 compiler manifest pin")
    if args.first < 0 or args.count < 1 or args.first + args.count > COUNT:
        parser.error(f"choose a nonempty range within 0..{COUNT-1}")
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp), args)


if __name__ == "__main__":
    main()
