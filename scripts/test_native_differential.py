#!/usr/bin/env python3
"""Compare Rust programs compiled on CranOS with the pinned x86-64 Linux rustc."""
import argparse
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from build_native_rustc import PINNED_COMMIT, PINNED_TOOLCHAIN
from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_native_compiler_boot import ROOT, call_tool, wait_scan
from test_task_boot import probe
from test_worker_boot import NETWORK, post_json

# Each family has 100 combinations of input and output transformations.
# All overflow is explicit. The common code observes no host services.
FAMILIES = (
    "x.wrapping_mul(x >> 7).wrapping_add(x.reverse_bits())",
    "{ let n = (x as i32).wrapping_mul(-7919); (n >> (x % 32)) as u64 }",
    """{ let wide = (x as u128) * 0xd4c53ab412345679u128;
        (wide >> 64) as u64 ^ wide as u64 }""",
    """{ let mut a = x.to_be_bytes();
        a.rotate_left((x & 7) as usize);
        a.sort_unstable();
        u64::from_le_bytes(a) }""",
    """{ let mut a = x; let mut b = x.rotate_left(17);
        while b != 0 { (a, b) = (b, a % b); }
        x.wrapping_div(a | 1) }""",
    """{ let mut v = alloc::vec![x, !x, x.swap_bytes()];
        v.insert(1, x.reverse_bits());
        v.into_iter().enumerate().fold(0, |a, (i, b)| a ^ b.rotate_left(i as u32)) }""",
    """{ enum Word { Small(u8), Large(u64), Zero }
        let w = match x & 3 { 0 => Word::Zero, 1 => Word::Small(x as u8), _ => Word::Large(x) };
        match w { Word::Small(n) => n as u64, Word::Large(n) => n / 13, Word::Zero => 0 } }""",
    """{ fn sum<const N: usize>(v: [u16; N]) -> u64 {
            v.iter().map(|&n| n.wrapping_mul(n) as u64).sum()
        }
        sum([x as u16, (x >> 16) as u16]) ^ sum([(x >> 32) as u16; 3]) }""",
    """{ let n = (x as i32) as f64;
        (n * 0.625 + 1.25).to_bits() }""",
    """{ let s = alloc::format!("{:x}/{}", x, x as i64);
        s.bytes().fold(1u64, |a, b| a.wrapping_mul(257) ^ b as u64) }""",
)
TRANSFORMS = (
    "x", "!x", "x.reverse_bits()", "x.swap_bytes()", "x.rotate_left(23)",
    "x.wrapping_mul(73)", "x.wrapping_neg()", "x ^ (x >> 19)",
    "x.wrapping_add(0x7fffffff)", "x.wrapping_sub(x.rotate_right(5))",
)
COUNT = len(FAMILIES) * len(TRANSFORMS) ** 2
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


def program(index):
    if not 0 <= index < COUNT:
        raise ValueError("program index out of range")
    pair, family = divmod(index, len(FAMILIES))
    before, after = divmod(pair, len(TRANSFORMS))
    seed = int.from_bytes(hashlib.sha256(str(index).encode()).digest()[:8], "little")
    return f"""extern crate alloc;
fn test() -> u64 {{
    let mut out = {seed}u64;
    for x in [0u64, 1, u64::MAX, 1 << 63, out, !out, out.reverse_bits()] {{
        let x = core::hint::black_box(x);
        let x = {TRANSFORMS[before]};
        let x = {FAMILIES[family]};
        let x = {TRANSFORMS[after]};
        out = out.rotate_left(7).wrapping_add(x);
    }}
    out
}}
"""


def reference(tmp, source):
    exe = tmp / "reference"
    # Match Plan::single and its standalone invocation on the native backend.
    subprocess.run(["rustc", "+" + PINNED_TOOLCHAIN, "--edition=2024",
                    "-Cpanic=abort", "-Copt-level=2", "-o", exe, "-"],
                   input=REFERENCE + source, text=True, check=True, timeout=60)
    return subprocess.check_output([exe], text=True, timeout=5)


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
        for index in range(args.first, args.first + args.count):
            source = program(index)
            try:
                expected = reference(tmp, source)
                digest = compile_case(client, source, expected, args.repeat)
            except Exception as error:
                raise RuntimeError(f"reproduce with --first {index} --count 1 --repeat {args.repeat}") from error
            results.update(source.encode() + expected.encode())
            artifacts.update(bytes.fromhex(digest))
            if (index + 1) % 25 == 0:
                print(f"matched through {index}", flush=True)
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
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if not re.fullmatch("[0-9a-f]{64}", args.pin):
        parser.error("expected a SHA-256 compiler manifest pin")
    if args.first < 0 or args.count < 1 or args.first + args.count > COUNT:
        parser.error(f"choose a nonempty range within 0..{COUNT-1}")
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp), args)


if __name__ == "__main__":
    main()
