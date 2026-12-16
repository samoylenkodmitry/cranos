#!/usr/bin/env python3
"""Publish a locked Cargo checkout and its vendored inputs as SHA-256 objects."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
MAX_FILE = 128 << 20
MAX_INDEX = 16 << 20


def publish(objects, data):
    """An existing object must already have the right contents."""
    digest = hashlib.sha256(data).hexdigest()
    dest = objects / digest
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=objects) as scratch:
            tmp = Path(scratch) / "payload"
            with tmp.open("xb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            try:
                os.link(tmp, dest)
            except FileExistsError:
                pass  # A concurrent publisher may have installed this digest.
    if (dest.is_symlink() or not dest.is_file() or dest.stat().st_size != len(data)
            or dest.read_bytes() != data):
        raise ValueError(f"damaged object {digest}")
    return digest


def pack(root, store):
    """Only a completed, sorted index produces a pin. Never replace a prior pin."""
    if store.resolve().is_relative_to(root.resolve()):
        raise ValueError("store must be outside the source tree")
    objects = store / "objects"
    objects.mkdir(parents=True, exist_ok=True)
    if objects.is_symlink():
        raise ValueError("object directory must not be a symlink")
    index = bytearray()
    count = total = 0
    for path in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
        name = path.relative_to(root).as_posix()
        if (path.is_symlink() or "\\" in name or ":" in name or len(name.encode()) > 240
                or any(unicodedata.category(c) == "Cc" for c in name)):
            raise ValueError(f"unsupported path {name!r}")
        if path.is_dir():
            continue
        if not path.is_file() or path.stat().st_size > MAX_FILE:
            raise ValueError(f"unsupported file {name!r}")
        count += 1
        mode = "755" if path.stat().st_mode & 0o111 else "644"
        with path.open("rb") as src:
            data = src.read(MAX_FILE + 1)
        total += len(data)
        if count > 65536 or len(data) > MAX_FILE or total > 4 << 30:
            raise ValueError("source tree exceeds snapshot limits")
        key = publish(objects, data)
        index.extend(f"{key} {mode} {len(data)} {name}\n".encode())
        if len(index) > MAX_INDEX:
            raise ValueError("source index exceeds limit")
    if not index:
        raise ValueError("empty source tree")
    return publish(objects, index)


def git_inputs(vendor, graph):
    """Retain resources shared between packages in a locked Git workspace."""
    vendor = vendor.resolve()
    inputs = (graph["metadata"] or {}).get("cranos", {}).get("git-inputs", {})
    packages = vendor / "crates/packages"
    occupied = set(packages.iterdir())
    for name, paths in inputs.items():
        matches = [p for p in graph["packages"] if p["name"] == name
                   and (p["source"] or "").startswith("git+")]
        if len(matches) != 1 or not isinstance(paths, list):
            raise ValueError(f"expected a single locked Git package for {name}")
        pkg = matches[0]
        commit = pkg["source"].split("#")[-1]
        checkout = Path(pkg["manifest_path"]).parent
        dest = packages / f'{name}-{pkg["version"]}'
        if dest not in occupied or len(commit) != 40 or not all(c in "0123456789abcdef" for c in commit):
            raise ValueError(f"missing vendored package or commit for {name}")
        for path in paths:
            target = (dest / path).resolve()
            if (not path.startswith("../") or not target.is_relative_to(vendor)
                    or any(p in occupied for p in target.parents)
                    or target.name == "Cargo.toml"):
                raise ValueError(f"invalid shared input {name}: {path}")
            # Read from the locked tree, even if the Cargo cache has local edits.
            info = subprocess.check_output(
                ["git", "--literal-pathspecs", "ls-tree", "-lz", commit, "--", path],
                cwd=checkout)
            fields = info.partition(b"\t")[0].split()
            if (info.count(b"\0") != 1 or len(fields) != 4 or fields[0] != b"100644"
                    or fields[1] != b"blob" or int(fields[3]) > MAX_FILE):
                raise ValueError(f"missing or invalid shared input {name}: {path}")
            data = subprocess.check_output(["git", "cat-file", "blob", fields[2]], cwd=checkout)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if not target.is_file() or target.read_bytes() != data:
                    raise ValueError(f"conflicting shared input {name}: {path}")
            else:
                target.write_bytes(data)


def prepare(root, revision, channel, lockfile):
    """Only tracked files at one exact commit enter the workspace snapshot."""
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"],
        cwd=ROOT, text=True).strip()
    repo = root / "cranos"
    repo.mkdir()
    with tempfile.TemporaryFile() as archive:
        subprocess.run(["git", "archive", "--format=tar", commit], stdout=archive,
                       cwd=ROOT, check=True)
        archive.seek(0)
        with tarfile.open(fileobj=archive, mode="r:") as src:
            if any(not (item.isreg() or item.isdir()) for item in src):
                raise ValueError("source commits must contain regular files and directories")
            src.extractall(repo, filter="data")
    lock = repo / "Cargo.lock"
    if lockfile is not None:
        if lock.exists() and lock.read_bytes() != lockfile.read_bytes():
            raise ValueError("lockfile differs from the selected commit")
        shutil.copyfile(lockfile, lock)
    if not lock.is_file():
        raise ValueError("select a committed Cargo.lock or supply --lockfile")
    rustc = ["rustc", f"+{channel}"]
    version = subprocess.check_output([*rustc, "-vV"], text=True, cwd=repo)
    rust = dict(line.split(": ", 1) for line in version.splitlines() if ": " in line)
    sysroot = subprocess.check_output([*rustc, "--print", "sysroot"], text=True, cwd=repo)
    library = Path(sysroot.strip()) / "lib/rustlib/src/rust/library"
    shutil.copyfile(library / "Cargo.lock", root / "rust-src.lock")
    cargo = ["cargo", f"+{channel}"]
    metadata = [*cargo, "metadata", "--all-features", "--format-version", "1"]
    graph = json.loads(subprocess.check_output([*metadata, "--locked"], cwd=repo))
    config = repo / ".cargo/config.toml"
    config.parent.mkdir(exist_ok=True)
    # Both graphs can lock different releases of the same package. Cargo
    # must see the installed rust-src manifest through an absolute path.
    with config.open("xb") as output:
        subprocess.run([*cargo, "vendor", "--versioned-dirs", "--locked", "--sync",
                        library / "Cargo.toml", "../vendor/crates/packages"],
                       cwd=repo, stdout=output, check=True)
    git_inputs(root / "vendor", graph)
    # Never include Cargo caches or build products in the source index.
    with tempfile.TemporaryDirectory() as scratch:
        env = dict(os.environ, CARGO_HOME=scratch, CARGO_NET_OFFLINE="true",
                   CARGO_TARGET_DIR=str(Path(scratch) / "target"))
        subprocess.run([*metadata, "--frozen"], cwd=repo, env=env, stdout=subprocess.DEVNULL, check=True)
    identity = {"format": 1, "commit": commit, "rustc": rust["commit-hash"]}
    (root / "snapshot.json").write_text(json.dumps(identity, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--toolchain", default="nightly")
    parser.add_argument("--lockfile", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        prepare(root, args.revision, args.toolchain, args.lockfile)
        print(pack(root, args.store))
