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
SCOPED_UNIT_BYTES = 32 << 20
MAX_MACRO_WORKER_BYTES = 16 << 20
LIVE_MACRO_WORKERS_LIMIT = 32 << 20
SCOPED_MACRO_WORKERS_LIMIT = 24
SCOPED_MACRO_WORKERS_TOTAL = 64 << 20
MAX_BUILD_SCRIPT_BYTES = 16 << 20
SCOPED_BUILD_SCRIPTS_LIMIT = 32
SCOPED_BUILD_SCRIPTS_TOTAL = 64 << 20
SCOPED_UNIT_SETTINGS = 192
SCOPED_UNIT_GENERATED = 64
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
    "CRANPOSE_SOURCE_REF",
})
CFG_NAME = re.compile(r"[a-z][a-zA-Z0-9_]{0,63}")
CHECK_CFG_NAME = re.compile(r"[a-z_][a-zA-Z0-9_]{0,63}")
CFG_VALUE = re.compile(r"[a-zA-Z0-9_.\-+]{0,64}")
ENV_NAME = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]{0,127}")


def _valid_cfg_name(name):
    return bool(CFG_NAME.fullmatch(name)) and name not in ("test", "debug_assertions", "feature", "proc_macro")


def _valid_check_cfg_name(name, *, allow_feature=False):
    return (
        bool(CHECK_CFG_NAME.fullmatch(name))
        and name not in ("test", "debug_assertions", "proc_macro")
        and (allow_feature or name != "feature")
    )


def _valid_quoted_cfg_value(raw):
    return len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"' and bool(CFG_VALUE.fullmatch(raw[1:-1]))


def verified_settings(stdout, expected_sha256, package, *, scoped=False):
    """Project one successful worker's exact stdout into v2/v5 compiler records.

    The caller supplies an independent digest and the frozen package directory.
    The runtime checks the settings again when it loads the pinned volume.
    """
    max_settings = SCOPED_UNIT_SETTINGS if scoped else 32
    if len(stdout) > 32768 or hashlib.sha256(stdout).hexdigest() != check_pin(expected_sha256):
        raise ValueError("unexpected build script output")
    if stdout and not stdout.endswith(b"\n"):
        raise ValueError("incomplete build script line")
    fields = []
    seen = set()
    for raw_line in stdout.decode("ascii").split("\n")[:-1]:
        if raw_line.startswith("cargo::"):
            line = "cargo:" + raw_line[len("cargo::"):]
        else:
            line = raw_line
        key, sep, val = line.partition("=")
        if not sep:
            raise ValueError("invalid build script line")
        if key == "cargo:rerun-if-changed":
            if not re.fullmatch(r"[a-zA-Z_0-9][a-zA-Z_0-9./-]{0,127}", val) or ".." in Path(val).parts:
                raise ValueError("invalid tracked file name")
            source = package / val
            if source.is_symlink() or not (source.is_file() or (scoped and source.is_dir())):
                raise ValueError("missing tracked file in frozen package")
            continue
        if key == "cargo:rerun-if-env-changed":
            if not ENV_NAME.fullmatch(val):
                raise ValueError("invalid tracked env var")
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
                rest = rest.strip()
                if rest.startswith("values(") and rest.endswith(")"):
                    name = name_raw.strip()
                    if not _valid_check_cfg_name(name, allow_feature=True):
                        raise ValueError("unsupported build script output")
                    items = [item.strip() for item in rest[7:-1].split(",")]
                    if not items or len(items) > 32:
                        raise ValueError("invalid check-cfg values")
                    for item in items:
                        if item != "none()" and not _valid_quoted_cfg_value(item):
                            raise ValueError("invalid check-cfg value")
                    canonical = f"cargo:rustc-check-cfg=cfg({name}, values({', '.join(items)}))"
                else:
                    names = [item.strip() for item in inner.split(",")]
                    if not names or len(names) > 64 or len(set(names)) != len(names):
                        raise ValueError("invalid check-cfg name list")
                    if not all(_valid_check_cfg_name(n, allow_feature=False) for n in names):
                        raise ValueError("unsupported build script output")
                    canonical = f"cargo:rustc-check-cfg=cfg({', '.join(names)})"
            else:
                if not _valid_check_cfg_name(inner, allow_feature=False):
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
        if total > SCOPED_UNIT_BYTES or len(data) > 256 << 10:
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


def _is_linkable_lib_target(target):
    kinds = set(target["kind"])
    crate_types = set(target["crate_types"])
    if kinds & {"proc-macro", "custom-build", "bin", "example", "test", "bench"}:
        return False
    return bool(crate_types & {"lib", "rlib"})


def project(root, dest, snapshot, toolchain, graph, metadata, *, scoped=False,
            proc_macros=None, unit_settings=None, unit_generated=None, build_scripts=None):
    """Normalize paths and edge indices. Never forward Cargo command lines to a worker."""
    limit = 256 if scoped else 32
    has_extras = (
        proc_macros is not None
        or unit_settings is not None
        or unit_generated is not None
        or build_scripts is not None
    )
    if has_extras and not scoped:
        raise ValueError("proc-macros, build settings, generated inputs, and build scripts require scoped v5 plans")
    if graph["version"] != 1 or len(graph["roots"]) != 1:
        raise ValueError(f"expected one root and up to {limit} units")
    if not has_extras and not 1 <= len(graph["units"]) <= limit:
        raise ValueError(f"expected one root and up to {limit} units")
    packages = {p["id"]: Path(p["manifest_path"]).resolve() for p in metadata["packages"]}
    version = "v5" if scoped else "v1"
    lines = [f"{version} {check_pin(toolchain)} {check_pin(snapshot)}"]
    selections = []
    selected = {root / "cranos/Cargo.lock", root / "cranos/Cargo.toml"}
    active = set()
    built = {}
    unit_pub_workers = {}
    staged_workers = {}  # dest_rel -> (src_path, size)
    staged_scripts = {}  # dest_rel -> (src_path, size)
    staged_generated = {}  # dest_rel -> (src_path, sha256_hex)
    spec = root / "cranos" / TARGET

    def visit(i):
        if type(i) is not int or not 0 <= i < len(graph["units"]) or i in active:
            raise ValueError("invalid dependency edge or cycle")
        if i in built:
            return built[i]
        unit = graph["units"][i]
        target = unit["target"]
        top = i == graph["roots"][0]
        target_ok = (
            (target["kind"] in (["bin"], ["example"]) and target["crate_types"] == ["bin"])
            if top
            else _is_linkable_lib_target(target)
        )
        if (unit["mode"] != "build" or unit["platform"] != str(spec)
                or target["edition"] not in ("2015", "2018", "2021", "2024")
                or not target_ok):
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
        unit_pm_lines = []
        own_pub_workers = set()
        own_all_workers = set()
        dep_pub_workers = set()
        has_build_script_dep = False
        for dep in sorted(unit["dependencies"], key=lambda d: (d["extern_crate_name"], d["index"])):
            di = dep["index"]
            if type(di) is not int or not 0 <= di < len(graph["units"]):
                raise ValueError("invalid dependency edge or cycle")
            dep_unit = graph["units"][di]
            if dep_unit["mode"] == "run-custom-build":
                if not has_extras:
                    raise ValueError(f"unsupported host step or crate type: {dep_unit['target']['name']} {dep_unit['target']['kind']}")
                if unit_settings is None and unit_generated is None and build_scripts is None:
                    raise ValueError(f"unverified build script for {unit['pkg_id']}")
                has_build_script_dep = True
                continue
            if "proc-macro" in dep_unit["target"]["kind"]:
                if proc_macros is None:
                    raise ValueError(f"unsupported host step or crate type: {dep_unit['target']['name']} {dep_unit['target']['kind']}")
                alias = identifier(dep["extern_crate_name"])
                if alias in seen or dep.get("noprelude") or dep.get("artifact"):
                    raise ValueError("unsupported dependency binding")
                pm_spec = proc_macros.get(dep_unit["pkg_id"])
                if pm_spec is None:
                    raise ValueError(f"missing verified proc-macro worker for {dep_unit['pkg_id']}")
                worker_src = Path(pm_spec["worker"]).resolve()
                if worker_src.is_symlink() or not worker_src.is_file():
                    raise ValueError(f"missing proc-macro worker file: {worker_src}")
                worker_size = worker_src.stat().st_size
                if worker_size == 0 or worker_size > MAX_MACRO_WORKER_BYTES:
                    raise ValueError(f"invalid proc-macro worker size: {worker_src}")
                worker_name = pm_spec.get("name") or worker_src.name
                if not re.fullmatch(r"[a-zA-Z0-9._-]{1,100}\.elf", worker_name):
                    raise ValueError(f"invalid proc-macro worker name: {worker_name!r}")
                worker_rel = f"macros/{worker_name}"
                prev = staged_workers.get(worker_rel)
                if prev is not None and prev[0] != worker_src:
                    raise ValueError(f"conflicting proc-macro worker path: {worker_rel}")
                staged_workers[worker_rel] = (worker_src, worker_size)
                pub_consumers = pm_spec.get("public_consumers", True)
                is_public = (
                    bool(pub_consumers)
                    if isinstance(pub_consumers, bool)
                    else (name in pub_consumers or unit["pkg_id"] in pub_consumers)
                )
                seen.add(alias)
                spec_alias = alias if is_public else f"priv:{alias}"
                unit_pm_lines.append(f"proc-macro:{spec_alias} {worker_rel}")
                own_all_workers.add(worker_rel)
                if is_public:
                    own_pub_workers.add(worker_rel)
                continue
            alias = identifier(dep["extern_crate_name"])
            if alias in seen or dep.get("noprelude") or dep.get("artifact"):
                raise ValueError("unsupported dependency binding")
            seen.add(alias)
            dep_out_idx = visit(di)
            dep_pub_workers.update(unit_pub_workers.get(dep_out_idx, ()))
            fields.append(f"{alias}={dep_out_idx}")
        if len(fields) + len(unit_pm_lines) > (99 if scoped else 35):
            raise ValueError("too many frozen compiler arguments")
        live_workers = dep_pub_workers | own_all_workers
        live_macro_bytes = sum(staged_workers[w][1] for w in live_workers)
        if live_macro_bytes > LIVE_MACRO_WORKERS_LIMIT:
            raise ValueError(
                f"unit {name} live proc-macro workers ({live_macro_bytes} B) exceed {LIVE_MACRO_WORKERS_LIMIT} B"
            )
        active.remove(i)
        out_idx = len(built)
        if out_idx >= limit:
            raise ValueError(f"expected one root and up to {limit} units")
        built[i] = out_idx
        unit_pub_workers[out_idx] = dep_pub_workers | own_pub_workers
        lines.append(" ".join(fields))

        pkg_id = unit["pkg_id"]
        if has_build_script_dep:
            has_setting = unit_settings is not None and pkg_id in unit_settings
            has_gen = unit_generated is not None and pkg_id in unit_generated
            has_bs = build_scripts is not None and pkg_id in build_scripts
            if not (has_setting or has_gen or has_bs):
                raise ValueError(f"missing verified build-script entry for {pkg_id}")
        unit_sel = [f.relative_to(root).as_posix() for f in files]
        if build_scripts is not None and pkg_id in build_scripts:
            bs = build_scripts[pkg_id]
            digest_suffix = f" {check_pin(bs['stdout_sha256'])}" if bs.get("stdout_sha256") else ""
            if "elf" in bs and "src" in bs:
                raise ValueError(f"ambiguous build-script spec for {pkg_id}")
            if "elf" in bs:
                bs_src = Path(bs["elf"]).resolve()
                if bs_src.is_symlink() or not bs_src.is_file():
                    raise ValueError(f"missing build script elf: {bs_src}")
                bs_size = bs_src.stat().st_size
                if bs_size == 0 or bs_size > MAX_BUILD_SCRIPT_BYTES:
                    raise ValueError(f"invalid build script elf size: {bs_src}")
                bs_name = bs.get("name") or bs_src.name
                if not re.fullmatch(r"[a-zA-Z0-9._-]{1,100}\.elf", bs_name):
                    raise ValueError(f"invalid build script name: {bs_name!r}")
                bs_rel = f"scripts/{bs_name}"
                prev = staged_scripts.get(bs_rel)
                if prev is not None and prev[0] != bs_src:
                    raise ValueError(f"conflicting build script path: {bs_rel}")
                staged_scripts[bs_rel] = (bs_src, bs_size)
                lines.append(f"build-script:elf {bs_rel}{digest_suffix}")
            elif "src" in bs:
                bs_ed = bs.get("edition", target["edition"])
                if bs_ed not in ("2015", "2018", "2021", "2024"):
                    raise ValueError(f"invalid build script edition: {bs_ed!r}")
                bs_path = Path(bs["src"]).resolve()
                bs_rel = bs_path.relative_to(root).as_posix()
                if (not bs_path.is_relative_to(manifest.parent) or not bs_path.is_file()
                        or not bs_rel.endswith(".rs") or any(c.isspace() for c in bs_rel)):
                    raise ValueError(f"invalid build script source: {bs_rel!r}")
                selected.add(bs_path)
                if bs_rel not in unit_sel:
                    unit_sel.append(bs_rel)
                lines.append(f"build-script:src {bs_ed} {bs_rel}{digest_suffix}")
            else:
                raise ValueError(f"invalid build script spec for {pkg_id}")
        if unit_settings is not None and pkg_id in unit_settings:
            records = unit_settings[pkg_id]
            if len(records) > SCOPED_UNIT_SETTINGS:
                raise ValueError(f"excessive compiler settings for {pkg_id}")
            lines.extend(records)
        if unit_generated is not None and pkg_id in unit_generated:
            gen_items = unit_generated[pkg_id]
            if len(gen_items) > SCOPED_UNIT_GENERATED:
                raise ValueError(f"excessive generated inputs for {pkg_id}")
            pkg_rel = manifest.parent.relative_to(root).as_posix()
            for sub_rel, src_file in sorted(gen_items, key=lambda x: x[0]):
                src_path = Path(src_file).resolve()
                if (src_path.is_symlink() or not src_path.is_file()
                        or ".." in Path(sub_rel).parts or Path(sub_rel).is_absolute()):
                    raise ValueError(f"invalid generated input {sub_rel!r}")
                gen_rel = f"{pkg_rel}/out/{Path(sub_rel).as_posix()}"
                gen_digest = hashlib.sha256(src_path.read_bytes()).hexdigest()
                prev = staged_generated.get(gen_rel)
                if prev is not None and prev[1] != gen_digest:
                    raise ValueError(f"conflicting generated input {gen_rel!r}")
                staged_generated[gen_rel] = (src_path, gen_digest)
                lines.append(f"generated:{gen_rel} {gen_digest}")
                unit_sel.append(gen_rel)
        lines.extend(unit_pm_lines)
        if scoped:
            selections.append(unit_sel)
        return out_idx

    visit(graph["roots"][0])
    if not has_extras and len(built) != len(graph["units"]):
        raise ValueError("unreachable compile unit")
    if len(staged_workers) > SCOPED_MACRO_WORKERS_LIMIT:
        raise ValueError("too many distinct frozen macro workers")
    if sum(sz for _, sz in staged_workers.values()) > SCOPED_MACRO_WORKERS_TOTAL:
        raise ValueError("combined frozen macro workers exceed volume limit")
    if len(staged_scripts) > SCOPED_BUILD_SCRIPTS_LIMIT:
        raise ValueError("too many distinct frozen build scripts")
    if sum(sz for _, sz in staged_scripts.values()) > SCOPED_BUILD_SCRIPTS_TOTAL:
        raise ValueError("combined frozen build scripts exceed volume limit")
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
    for gen_rel, (src_path, _) in sorted(staged_generated.items()):
        total += src_path.stat().st_size
        if total > (256 << 20):
            raise ValueError("invalid or oversized frozen source selection")
        out = dest / gen_rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_path, out)
        out.chmod(0o644)
    for worker_rel, (src_path, _) in sorted(staged_workers.items()):
        out = dest / worker_rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_path, out)
        out.chmod(0o755)
    for script_rel, (src_path, _) in sorted(staged_scripts.items()):
        out = dest / script_rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_path, out)
        out.chmod(0o755)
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
