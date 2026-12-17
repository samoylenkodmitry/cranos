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


ALLOWED_ENV_KEYS = frozenset({
    "CARGO_PKG_VERSION",
    "CARGO_PKG_VERSION_MAJOR",
    "CARGO_PKG_VERSION_MINOR",
    "CARGO_PKG_VERSION_PATCH",
    "CARGO_PKG_VERSION_PRE",
    "CARGO_PKG_DESCRIPTION",
    "CARGO_PKG_AUTHORS",
    "CARGO_PKG_REPOSITORY",
    "CARGO_PKG_HOMEPAGE",
    "CARGO_PKG_LICENSE",
    "CARGO_PKG_LICENSE_FILE",
    "STD_ENV_ARCH",
    "RUSTC_INSTALL_BINDIR",
    "REAL_LIBRARY_PATH_VAR",
})
CFG_NAME = re.compile(r"[a-z][a-zA-Z0-9_]{0,63}")
CFG_VALUE = re.compile(r"[a-zA-Z0-9_.\-+]{0,64}")


def _valid_cfg_name(name):
    return bool(CFG_NAME.fullmatch(name)) and name not in ("test", "debug_assertions", "feature", "proc_macro")


def _valid_quoted_cfg_value(raw):
    return len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"' and bool(CFG_VALUE.fullmatch(raw[1:-1]))


def verified_settings(stdout, expected_sha256, package, *, scoped=False):
    """Project one successful worker's exact stdout into v2/v5 compiler records.

    The caller supplies an independent digest and the frozen package directory.
    The runtime checks the settings again when it loads the pinned volume.
    """
    max_settings = 128 if scoped else 32
    if len(stdout) > 32768 or hashlib.sha256(stdout).hexdigest() != check_pin(expected_sha256):
        raise ValueError("unexpected build script output")
    if stdout and not stdout.endswith(b"\n"):
        raise ValueError("incomplete build script line")
    fields = []
    seen = set()
    for line in stdout.decode("ascii").split("\n")[:-1]:
        key, sep, val = line.partition("=")
        if not sep:
            raise ValueError("invalid build script line")
        if key == "cargo:rerun-if-changed":
            if not re.fullmatch(r"[a-zA-Z_0-9][a-zA-Z_0-9.-]{0,127}", val):
                raise ValueError("invalid tracked file name")
            source = package / val
            if source.is_symlink() or not source.is_file():
                raise ValueError("missing tracked file in frozen package")
            continue
        if key == "cargo:rustc-env":
            name, sep, value = val.partition("=")
            if (not sep
                    or not (re.fullmatch(r"CFG_[A-Z0-9_]{1,60}", name) or name in ALLOWED_ENV_KEYS)
                    or not re.fullmatch(r"[ -~]{0,256}", value)):
                raise ValueError("invalid compiler environment")
            dedup = (key, name)
            canonical = line
        elif key == "cargo:rustc-cfg":
            if "=" in val:
                name, _, quoted = val.partition("=")
                if not _valid_cfg_name(name) or not _valid_quoted_cfg_value(quoted):
                    raise ValueError("invalid cfg name or value")
                canonical = f"cargo:rustc-cfg={name}={quoted}"
            else:
                if not _valid_cfg_name(val):
                    raise ValueError("invalid cfg name")
                canonical = line
            dedup = (key, canonical)
        elif key == "cargo:rustc-check-cfg" and val.startswith("cfg(") and val.endswith(")"):
            inner = val[4:-1]
            if "," in inner:
                name_raw, _, rest = inner.partition(",")
                name = name_raw.strip()
                rest = rest.strip()
                if not _valid_cfg_name(name) or not (rest.startswith("values(") and rest.endswith(")")):
                    raise ValueError("unsupported build script output")
                items = [item.strip() for item in rest[7:-1].split(",")]
                if not items or len(items) > 32:
                    raise ValueError("invalid check-cfg values")
                for item in items:
                    if item != "none()" and not _valid_quoted_cfg_value(item):
                        raise ValueError("invalid check-cfg value")
                canonical = f"cargo:rustc-check-cfg=cfg({name}, values({', '.join(items)}))"
            else:
                if not _valid_cfg_name(inner):
                    raise ValueError("invalid cfg name")
                canonical = line
            dedup = (key, canonical)
        else:
            raise ValueError("unsupported build script output")
        if dedup in seen or len(fields) >= max_settings:
            raise ValueError("duplicate or excessive compiler settings")
        seen.add(dedup)
        fields.append(canonical)
    return fields


def write_inputs(dest, selections):
    """Pin one exact set of projected source paths per unit in plan order."""
    if not 1 <= len(selections) <= 256:
        raise ValueError("invalid number of input lists")
    lists = dest / "inputs"
    lists.mkdir()
    for i, paths in enumerate(selections):
        if not 1 <= len(paths) <= 960 or len(set(paths)) != len(paths):
            raise ValueError("invalid unit file count or duplicate")
        total = 0
        for name in paths:
            path = dest / name
            if (not name.startswith(("cranos/", "vendor/")) or ".." in Path(name).parts
                    or Path(name).as_posix() != name or "\n" in name or "\r" in name
                    or path.resolve() != dest.resolve() / name or not path.is_file()):
                raise ValueError("invalid unit input")
            total += path.stat().st_size
        data = ("\n".join(sorted(paths)) + "\n").encode()
        if total > 16 << 20 or len(data) > 256 << 10:
            raise ValueError("oversized unit inputs")
        (lists / str(i)).write_bytes(data)


def package_files(folder, package):
    """A source directory can contain other packages with separate grants."""
    for directory, children, names in os.walk(folder):
        here = Path(directory)
        if here != package and "Cargo.toml" in names:
            children.clear()
            continue
        for name in names:
            yield here / name


def project(root, dest, snapshot, toolchain, graph, metadata, *, scoped=False):
    """Normalize paths and edge indices. Never forward Cargo command lines to a worker."""
    limit = 256 if scoped else 32
    if graph["version"] != 1 or len(graph["roots"]) != 1 or not 1 <= len(graph["units"]) <= limit:
        raise ValueError(f"expected one root and up to {limit} units")
    packages = {p["id"]: Path(p["manifest_path"]).resolve() for p in metadata["packages"]}
    version = "v5" if scoped else "v1"
    lines = [f"{version} {check_pin(toolchain)} {check_pin(snapshot)}"]
    selections = []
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
        files = {manifest, entry}
        # Include modules and embedded data only from this source directory.
        src = manifest.parent / "src"
        folders = {src}
        if top and entry.name == "main.rs" and not entry.is_relative_to(src):
            folders.add(entry.parent)
        if scoped:
            for folder in folders:
                files.update(package_files(folder, manifest.parent))
            readme = manifest.parent / "README.md"
            if readme.is_file():
                files.add(readme)
            if any((p / "Cargo.toml").is_file() for p in entry.parents
                   if p != manifest.parent and p.is_relative_to(manifest.parent)):
                raise ValueError("crate entry belongs to a different package")
        else:
            for folder in folders:
                files.update(f for f in folder.rglob("*") if f.is_file())
        selected.update(files)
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
        if len(fields) > (99 if scoped else 35):
            raise ValueError("too many frozen compiler arguments")
        active.remove(i)
        built[i] = len(built)
        lines.append(" ".join(fields))
        if scoped:
            selections.append([f.relative_to(root).as_posix() for f in files])
        return built[i]

    visit(graph["roots"][0])
    if len(built) != len(graph["units"]):
        raise ValueError("unreachable compile unit")
    plan = ("\n".join(lines) + "\n").encode()
    if len(plan) > (256 << 10 if scoped else 32768) or (not scoped and len(selected) > 960):
        raise ValueError("native plan too large")
    dest.mkdir()
    (dest / "plan").write_bytes(plan)
    total = len(plan)
    for source in selected:
        rel = source.relative_to(root)
        total += source.stat().st_size
        if (source.is_symlink() or source.resolve() != source or rel.parts[0] not in ("cranos", "vendor")
                or total > (256 << 20 if scoped else 16 << 20)):
            raise ValueError("invalid or oversized frozen source selection")
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, out)
    if scoped:
        write_inputs(dest, selections)


def write_volume(folder, dest):
    """Use the regular snapshot index. Equal objects occupy a single aligned extent."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        store = Path(tmp)
        pin = pack(folder, store)
        objects = store / "objects"
        index = (objects / pin).read_bytes()
        if len(index) > (4 << 20 if (folder / "inputs/0").is_file() else 128 << 10):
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
        project(root, dest, args.snapshot, args.compiler, graph, metadata, scoped=args.scoped)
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
    ap.add_argument("--scoped", action="store_true", help="grant sources separately to each compiler unit (v5)")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--bin")
    group.add_argument("--example")
    print(freeze(ap.parse_args()))
