#!/usr/bin/env python3
"""Package just the target artifacts from one Cargo invocation, in canonical path order."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TARGET = "x86_64-unknown-cranos"
PAGE = 4096
LIMIT = 128 * 1024


def build(channel):
    spec = ROOT / f"{TARGET}.json"
    cmd = ["cargo", f"+{channel}", "build", "-p", "cranos-hosted", "--release",
           "--target", str(spec), "-Z", "json-target-spec", "-Z", "build-std=std,panic_abort",
           "-Z", "build-std-features=compiler-builtins-mem", "--message-format=json-render-diagnostics"]
    env = dict(os.environ, CARGO_PROFILE_RELEASE_LTO="off",
               RUSTFLAGS='--cfg getrandom_backend="custom"')
    env.pop("CARGO_ENCODED_RUSTFLAGS", None)
    output = subprocess.check_output(cmd, env=env, cwd=ROOT)
    version = subprocess.check_output(["rustc", f"+{channel}", "-vV"], text=True, cwd=ROOT)
    details = dict(line.split(": ", 1) for line in version.splitlines() if ": " in line)
    files = {spec.name: spec, "link/app.ld": ROOT / "crates/cranos-user/app.ld",
             "link/sandbox.ld": ROOT / "scripts/sandbox.ld"}
    # Cargo's build cache may contain several incompatible revisions. Never
    # glob the output directory. Some compilers emit metadata separately.
    libs = f"lib/rustlib/{TARGET}/lib"
    for line in output.splitlines():
        event = json.loads(line)
        if event["reason"] != "compiler-artifact":
            continue
        paths = [Path(f) for f in event["filenames"]]
        for path in paths:
            if TARGET not in path.parts or path.suffix not in (".rlib", ".rmeta"):
                continue
            name = path.name
            if name == "libcranos_hosted.rlib":
                meta = next(p for p in paths if p.suffix == ".rmeta")
                name = meta.with_suffix(".rlib").name
            key = f"{libs}/{name}"
            if key in files and path != files[key]:
                raise ValueError(f"ambiguous target artifact {name}")
            files[key] = path
    for lib in ["core", "std", "alloc", "compiler_builtins", "panic_abort", "cranos_hosted"]:
        if sum(n.startswith(f"{libs}/lib{lib}-") and n.endswith(".rlib") for n in files) != 1:
            raise ValueError(f"missing or ambiguous target library {lib}")
    archives = {key.removesuffix(".rlib") for key in files if key.endswith(".rlib")}
    metadata = {key.removesuffix(".rmeta") for key in files if key.endswith(".rmeta")}
    if archives != metadata:
        raise ValueError("target archives and metadata must have matching names")
    abi_source = (ROOT / "crates/cranos-runtime/src/worker.rs").read_text()
    abi = int(re.search(r"pub const WORKER_ABI_VERSION: u64 = (0x[0-9A-Fa-f_]+);", abi_source)[1], 16)
    return files, details["release"], details["commit-hash"], abi


def copy_and_hash(path, dest=None):
    h = hashlib.sha256()
    length = 0
    with path.open("rb") as source:
        while data := source.read(1024 * 1024):
            length += len(data)
            h.update(data)
            if dest is not None:
                dest.write(data)
    if not length:
        raise ValueError(f"empty input {path.name}")
    return h.hexdigest(), length


def pack(dest, files, release, commit, abi):
    records = {name: copy_and_hash(files[name]) for name in sorted(files)}
    index = f"rustc={release}\ncommit={commit}\ntarget={TARGET}\nabi={abi:016x}\n"
    index += "".join(f"{sha} {length} {name}\n" for name, (sha, length) in records.items())
    index = index.encode("ascii")
    if len(index) > LIMIT or len(records) > 1024:
        raise ValueError("manifest exceeds volume limits")
    pin = hashlib.sha256(index).digest()
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Publish only complete builds. A pre-existing volume must survive even
    # if one of the inputs changes between indexing and copying.
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        tmp = Path(folder) / "volume"
        with tmp.open("xb") as out:
            out.write(struct.pack("<8sI32s", b"CRANBLD1", len(index), pin).ljust(PAGE, b"\0"))
            out.write(index)
            out.write(bytes(-len(index) % PAGE))
            for name, expected in records.items():
                if copy_and_hash(files[name], out) != expected:
                    raise ValueError(f"input changed during packaging: {name}")
                out.write(bytes(-expected[1] % PAGE))
            out.flush()
            os.fsync(out.fileno())
        os.link(tmp, dest)
    return pin.hex()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--toolchain", default="nightly")
    parser.add_argument("--compiler", type=Path, help="optional hosted Cranelift rustc executable")
    parser.add_argument("--llvm-compiler", type=Path, help="optional hosted LLVM-backed rustc executable (bin/rustc-llvm)")
    parser.add_argument("--linker", type=Path, help="optional hosted cranos-ld executable (bin/ld)")
    parser.add_argument("--lld", type=Path, help="optional hosted GNU-flavor LLD executable (bin/lld)")
    parser.add_argument("--nak-compiler", type=Path, help="optional pinned Ring-3 Mesa NAK shader compiler (bin/nak-compile)")
    parser.add_argument("--include-kernel-target", action="store_true",
                        help="include verified link/kernel.ld and x86_64-cranos.json for native kernel linking")
    parser.add_argument("--object", type=Path, action="append", default=[],
                        help="target object file for the native linker (repeatable)")
    args = parser.parse_args()
    files, release, commit, abi = build(args.toolchain)
    for name, executable in [
        ("bin/rustc", args.compiler),
        ("bin/rustc-llvm", args.llvm_compiler),
        ("bin/ld", args.linker),
        ("bin/lld", args.lld),
        ("bin/nak-compile", args.nak_compiler),
    ]:
        if executable:
            files[name] = executable
    if args.include_kernel_target:
        files["link/kernel.ld"] = ROOT / "crates/cranos-kernel/linker.ld"
        files["x86_64-cranos.json"] = ROOT / "x86_64-cranos.json"
    for obj in args.object:
        name = f"link/{obj.name}"
        if (len(name) > 240 or name in files
                or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*\.o", obj.name)):
            parser.error(f"invalid or duplicate object name: {obj.name}")
        files[name] = obj
    print(pack(args.output, files, release, commit, abi))
