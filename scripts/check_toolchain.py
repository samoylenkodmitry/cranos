#!/usr/bin/env python3
"""Build a hosted worker with a pinned volume and an offline host compiler."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

from pack_toolchain import ROOT, TARGET


def check(volume, pin, output, toolchain):
    rustc = ["rustc", f"+{toolchain}"]
    version = subprocess.check_output([*rustc, "-vV"], cwd=ROOT, text=True)
    info = dict(line.split(": ", 1) for line in version.splitlines() if ": " in line)
    host = subprocess.check_output([*rustc, "--print", "sysroot"], cwd=ROOT, text=True).strip()
    linker = Path(host) / "lib/rustlib" / info["host"] / "bin/rust-lld"
    output = output.absolute()
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        root = Path(folder) / "sysroot"
        # Build the one-shot unpacker without opt-level/debuginfo overhead; sha2 keeps its Cargo.toml override.
        unpack_env = dict(os.environ)
        unpack_env.setdefault("CARGO_PROFILE_DEV_OPT_LEVEL", "0")
        unpack_env.setdefault("CARGO_PROFILE_DEV_DEBUG", "0")
        subprocess.run(["cargo", f"+{toolchain}", "run", "--offline", "-p", "cranos-runtime",
                        "--example", "unpack_toolchain", "--", volume.absolute(), pin,
                        info["commit-hash"], root], cwd=ROOT, env=unpack_env, check=True)
        worker = Path(folder) / "worker.elf"
        subprocess.run([*rustc, "--edition", "2024", "--target", root / f"{TARGET}.json",
                        "-Zunstable-options", "--sysroot", root, "-Cpanic=abort", "-Copt-level=2",
                        f"-Clinker={linker}", f"-Clink-arg=-T{root}/link/app.ld",
                        "--extern", "cranos_hosted", "-L", root / "lib/rustlib" / TARGET / "lib",
                        ROOT / "scripts/toolchain_probe.rs", "-o", worker], cwd=ROOT, check=True)
        os.link(worker, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("volume", type=Path)
    parser.add_argument("pin")
    parser.add_argument("output", type=Path)
    parser.add_argument("--toolchain", default="nightly")
    args = parser.parse_args()
    check(args.volume, args.pin, args.output, args.toolchain)
