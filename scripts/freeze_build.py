#!/usr/bin/env python3
"""Resolve a pinned offline Cargo snapshot into a read-only native build volume."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

from pack_source_store import pack

PAGE = 4096
TARGET = "x86_64-unknown-cranos.json"
IDENT = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]{0,63}")


def identifier(s):
    if not IDENT.fullmatch(s) or s == "cranos_hosted":
        raise ValueError(f"unsupported crate name {s!r}")
    return s


def check_pin(value):
    if not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("expected a lowercase SHA-256")
    return value


def project(root, dest, snapshot, toolchain, graph, metadata):
    """Normalize paths and edge indices. Never forward Cargo command lines to a worker."""
    if graph["version"] != 1 or len(graph["roots"]) != 1 or not 1 <= len(graph["units"]) <= 32:
        raise ValueError("expected one root and up to 32 units")
    packages = {p["id"]: Path(p["manifest_path"]).resolve() for p in metadata["packages"]}
    lines = [f"v1 {check_pin(toolchain)} {check_pin(snapshot)}"]
    selected = {root / "cranos/Cargo.lock", root / "cranos/Cargo.toml"}
    active = set()
    built = {}
    spec = root / "cranos" / TARGET

    def visit(i):
        if type(i) is not int or not 0 <= i < len(graph["units"]) or i in active:
            raise ValueError("invalid dependency edge or cycle")
        if i in built:
            return built[i]
        unit = graph["units"][i]
        target = unit["target"]
        top = i == graph["roots"][0]
        if (unit["mode"] != "build" or unit["platform"] != str(spec)
                or target["edition"] not in ("2015", "2018", "2021", "2024")
                or target["kind"] not in ([["bin"], ["example"]] if top else [["lib"], ["rlib"]])
                or target["crate_types"] not in ([["bin"]] if top else [["lib"], ["rlib"]])):
            raise ValueError(f"unsupported host step or crate type: {target['name']} {target['kind']}")
        active.add(i)
        manifest = packages[unit["pkg_id"]]
        entry = Path(target["src_path"]).resolve()
        rel = entry.relative_to(root).as_posix()
        if (not entry.is_relative_to(manifest.parent) or not entry.is_file()
                or not rel.endswith(".rs") or any(c.isspace() for c in rel)):
            raise ValueError("unsupported crate entry")
        manifest.relative_to(root)
        selected.update([manifest, entry])
        # Include modules and embedded data only from this source directory.
        src = manifest.parent / "src"
        selected.update(f for f in src.rglob("*") if f.is_file())
        if top and entry.name == "main.rs" and not entry.is_relative_to(src):
            selected.update(f for f in entry.parent.rglob("*") if f.is_file())
        name = identifier(target["name"].replace("-", "_"))
        fields = [name, target["edition"], rel]
        for feature in sorted(unit["features"]):
            if not re.fullmatch(r"[a-zA-Z_0-9.+-]{1,64}", feature):
                raise ValueError("unsupported feature")
            fields.append("+" + feature)
        seen = set()
        for dep in sorted(unit["dependencies"], key=lambda d: d["extern_crate_name"]):
            alias = identifier(dep["extern_crate_name"])
            if alias in seen or dep.get("noprelude") or dep.get("artifact"):
                raise ValueError("unsupported dependency binding")
            seen.add(alias)
            fields.append(f"{alias}={visit(dep['index'])}")
        if len(fields) > 35:
            raise ValueError("too many frozen compiler arguments")
        active.remove(i)
        built[i] = len(built)
        lines.append(" ".join(fields))
        return built[i]

    visit(graph["roots"][0])
    if len(built) != len(graph["units"]):
        raise ValueError("unreachable compile unit")
    plan = ("\n".join(lines) + "\n").encode()
    if len(plan) > 32768 or len(selected) > 960:
        raise ValueError("native plan too large")
    dest.mkdir()
    (dest / "plan").write_bytes(plan)
    total = len(plan)
    for source in selected:
        rel = source.relative_to(root)
        total += source.stat().st_size
        if (source.is_symlink() or source.resolve() != source or rel.parts[0] not in ("cranos", "vendor")
                or total > 16 << 20):
            raise ValueError("invalid or oversized frozen source selection")
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, out)


def write_volume(folder, dest):
    """Use the regular snapshot index. Equal objects occupy a single aligned extent."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        store = Path(tmp)
        pin = pack(folder, store)
        objects = store / "objects"
        index = (objects / pin).read_bytes()
        if len(index) > 128 << 10:
            raise ValueError("frozen index too large")
        image = store / "image"
        with image.open("xb") as stream:
            stream.write(struct.pack("<8sI32s", b"CRANSRC1", len(index), bytes.fromhex(pin)).ljust(PAGE, b"\0"))
            stream.write(index)
            stream.write(bytes(-len(index) % PAGE))
            for key in dict.fromkeys(row[:64].decode() for row in index.splitlines()):
                data = (objects / key).read_bytes()
                if hashlib.sha256(data).hexdigest() != key:
                    raise ValueError("source changed during packaging")
                stream.write(data)
                stream.write(bytes(-len(data) % PAGE))
            stream.flush()
            os.fsync(stream.fileno())
        os.link(image, dest)
    return pin


def freeze(args):
    with tempfile.TemporaryDirectory() as directory:
        scratch = Path(directory).resolve()
        root = scratch / "tree"
        subprocess.run([args.extractor.resolve(), args.store, check_pin(args.snapshot), root], check=True,
                       stdout=subprocess.DEVNULL)
        cwd = root / "cranos"
        env = dict(os.environ, CARGO_HOME=str(scratch / "cargo"), CARGO_NET_OFFLINE="true",
                   CARGO_TARGET_DIR=str(scratch / "target"))
        for key in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER"):
            env.pop(key, None)

        def cargo(*flags):
            return json.loads(subprocess.check_output(
                ["cargo", "+" + args.toolchain, *flags, "--frozen"], cwd=cwd, env=env))

        metadata = cargo("metadata", "--format-version", "1")
        kind = ["--example", args.example] if args.example else ["--bin", args.bin]
        graph = cargo("build", "-Z", "unstable-options", "-Z", "json-target-spec",
                      "--target", str(cwd / TARGET), "--release", "--unit-graph",
                      "--package", args.package, *kind)
        dest = scratch / "projection"
        project(root, dest, args.snapshot, args.compiler, graph, metadata)
        return write_volume(dest, args.output)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--store", required=True, type=Path)
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--compiler", required=True, help="CRANBLD1 manifest SHA-256")
    ap.add_argument("--extractor", type=Path, required=True, help="trusted unpack_source_store executable")
    ap.add_argument("--toolchain", default="nightly")
    ap.add_argument("--package", required=True)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--bin")
    group.add_argument("--example")
    print(freeze(ap.parse_args()))
