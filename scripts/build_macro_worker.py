#!/usr/bin/env python3
"""Cross-build a static CranOS worker for a standalone Rust proc-macro crate."""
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
import tomllib

from build_native_rustc import PINNED_COMMIT, PINNED_TOOLCHAIN, _replace_once_str

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "tools/native-rustc/macro-worker"
TARGET = "x86_64-unknown-cranos"
SERVER = "src/tools/rust-analyzer/crates/proc-macro-srv/src"
# The Rust checkout stays read-only. Both input modes verify the same five files.
SOURCES = {
    "compiler/rustc_lexer/src/lib.rs": "4a166dbfc7b39b40bc97aa45dcec72698a8e46806bbb6ef52d619dd16f3e300c",
    f"{SERVER}/bridge.rs": "2de543c767bd9883cb5944c547d5227f6f59cb6d5f29f67961b915c5119635d9",
    f"{SERVER}/token_stream.rs": "ce142608f7ad9bbd1380e425d3284c91a7a504f9ee5d5760dde87fde2286d4d1",
    f"{SERVER}/server_impl.rs": "b38c97d33d3905d9e0b4636d62a939d4db79f6b07529ffb45aca9b30c72f6e37",
    f"{SERVER}/server_impl/token_id.rs": "43bba08f6d31c949cae2ecacb3a995fa20fffa377772090647eb450c3c87911a",
}


def fetch_source(rel):
    curl = ["curl", "--fail", "--silent", "--show-error", "--retry", "1",
            "--connect-timeout", "10", "--max-time", "30", "--retry-max-time", "30"]
    try:
        return subprocess.check_output([
            *curl, f"https://raw.githubusercontent.com/rust-lang/rust/{PINNED_COMMIT}/{rel}",
        ])
    except subprocess.CalledProcessError:
        # A raw host outage can outlast all retries. Ask GitHub for the same revision.
        return subprocess.check_output([
            *curl, "--header", "Accept: application/vnd.github.raw+json",
            f"https://api.github.com/repos/rust-lang/rust/contents/{rel}?ref={PINNED_COMMIT}",
        ])


def prepare(rust, work, cache=None):
    for rel, digest in SOURCES.items():
        cached = cache / digest if cache is not None else None
        if rust is not None:
            raw = (rust / rel).read_bytes()
        elif cached is not None and cached.is_file():
            raw = cached.read_bytes()
        else:
            raw = fetch_source(rel)
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Rust source differs from {PINNED_COMMIT}: {rel}")
        if rust is None and cached is not None and not cached.exists():
            cache.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=cache, delete=False) as temp:
                temp.write(raw)
            os.replace(temp.name, cached)
        name = Path(rel).name
        text = raw.decode().replace("\r\n", "\n")

        def replace(old, new):
            nonlocal text
            text = _replace_once_str(rel, text, old, new)

        if name == "lib.rs":
            name = "rustc_lexer.rs"
        if name == "token_stream.rs":
            # Use the fixed SpanId backend. The range backend needs the IDE database.
            text = text[:text.index("impl SpanLike for crate::Span {")]
            replace("use rustc_lexer::{", "use crate::rustc_lexer;\nuse rustc_lexer::{")
        if name == "server_impl.rs":
            replace("pub(crate) mod rust_analyzer_span;", "use crate::rustc_lexer;")
        if name == "token_id.rs":
            name = "server_impl/token_id.rs"
            (work / "server_impl").mkdir(exist_ok=True)
            replace("    ProcMacroClientHandle,\n", "")
            replace("    pub callback: Option<ProcMacroClientHandle<'a>>,\n", "")
            replace("SpanIdServer<'a>", "SpanIdServer")
            replace("SpanIdServer<'_>", "SpanIdServer")
            # A standalone worker has no compiler callbacks. Fail closed on diagnostics.
            replace("fn emit_diagnostic(&mut self, _: Diagnostic<Self::Span>) {}",
                    'fn emit_diagnostic(&mut self, _: Diagnostic<Self::Span>) { panic!("macro diagnostic") }')
            replace("Ok(self_.clone())", "let _ = self_; Err(())")
            replace("fn span_resolved_at(&mut self, _span: Self::Span, _at: Self::Span) -> Self::Span {\n        self.call_site\n    }",
                    "fn span_resolved_at(&mut self, _span: Self::Span, at: Self::Span) -> Self::Span {\n        at\n    }")
            replace("fn span_end(&mut self, _self_: Self::Span) -> Self::Span {\n        self.call_site\n    }",
                    "fn span_end(&mut self, self_: Self::Span) -> Self::Span {\n        self_\n    }")
            replace("fn span_start(&mut self, _self_: Self::Span) -> Self::Span {\n        self.call_site\n    }",
                    "fn span_start(&mut self, self_: Self::Span) -> Self::Span {\n        self_\n    }")
        dst = work / name
        if not dst.is_file() or dst.read_text() != text:
            dst.write_text(text)
    modules = work / "modules.rs"
    mod_src = "#[allow(dead_code, unused_imports)] mod rustc_lexer;\nmod bridge;\nmod server_impl;\n#[allow(dead_code)] mod token_stream;\n"
    if not modules.is_file() or modules.read_text() != mod_src:
        modules.write_text(mod_src)
    return modules


def write_rustc_metadata_obj(rmeta_path, out_obj):
    """Wrap raw rustc .rmeta bytes in a non-SHF_ALLOC ELF64 .rustc section object.

    rust-lld copies non-alloc sections outside every PT_LOAD segment so the static
    Ring-3 worker keeps its exact W^X memory image while cranos-rustc can read
    proc-macro crate metadata via standard ELF `.rustc` section lookup.
    """
    rmeta = rmeta_path.read_bytes()
    if len(rmeta) < 8 or rmeta[:4] != b"rust":
        raise ValueError(f"invalid rustc metadata header in {rmeta_path}")
    packed = rmeta[:8] + struct.pack("<Q", len(rmeta)) + rmeta
    shstrtab = b"\x00.rustc\x00.shstrtab\x00"
    ehdr_size = 64
    rustc_off = ehdr_size
    shstr_off = rustc_off + len(packed)
    raw_end = shstr_off + len(shstrtab)
    pad = (-raw_end) & 7
    shoff = raw_end + pad
    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01" + b"\x00" * 9,
        1,          # ET_REL
        62,         # EM_X86_64
        1,          # EV_CURRENT
        0,          # e_entry
        0,          # e_phoff
        shoff,      # e_shoff
        0,          # e_flags
        ehdr_size,  # e_ehsize
        0,          # e_phentsize
        0,          # e_phnum
        64,         # e_shentsize
        3,          # e_shnum
        2,          # e_shstrndx
    )
    sh_null = b"\x00" * 64
    sh_rustc = struct.pack(
        "<IIQQQQIIQQ",
        1, 1, 0, 0, rustc_off, len(packed), 0, 0, 1, 0,
    )
    sh_strtab = struct.pack(
        "<IIQQQQIIQQ",
        8, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0,
    )
    out_obj.write_bytes(ehdr + packed + shstrtab + (b"\x00" * pad) + sh_null + sh_rustc + sh_strtab)


def verify_rustc_metadata_section(elf_path):
    """Verify a static Ring-3 worker ELF keeps W^X PT_LOAD segments and a non-alloc .rustc section."""
    raw = Path(elf_path).read_bytes()
    if len(raw) < 64 or raw[:7] != b"\x7fELF\x02\x01\x01":
        raise ValueError(f"invalid ELF64 header in {elf_path}")
    e_type, e_machine = struct.unpack_from("<HH", raw, 16)
    if (e_type, e_machine) != (2, 62):
        raise ValueError(f"expected static x86_64 ET_EXEC in {elf_path}, got ({e_type}, {e_machine})")
    e_phoff, e_shoff = struct.unpack_from("<QQ", raw, 32)
    e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHHHH", raw, 54)
    if e_phnum == 0 or e_phentsize < 56 or e_phoff + e_phnum * e_phentsize > len(raw):
        raise ValueError(f"invalid program header table in {elf_path}")
    for i in range(e_phnum):
        p_type, p_flags = struct.unpack_from("<II", raw, e_phoff + i * e_phentsize)
        if p_type == 1 and (p_flags & 0x3) == 0x3:  # PT_LOAD with PF_W | PF_X
            raise ValueError(f"worker ELF violates W^X in {elf_path}")
    if (e_shnum == 0 or e_shentsize < 64 or e_shstrndx >= e_shnum
            or e_shoff + e_shnum * e_shentsize > len(raw)):
        raise ValueError(f"invalid section header table in {elf_path}")
    shstr_off, shstr_sz = struct.unpack_from("<QQ", raw, e_shoff + e_shstrndx * e_shentsize + 24)
    if shstr_off + shstr_sz > len(raw):
        raise ValueError(f"corrupt .shstrtab in {elf_path}")
    shstr = raw[shstr_off:shstr_off + shstr_sz]
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name, sh_type, sh_flags, _sh_addr, s_off, s_sz = struct.unpack_from("<IIQQQQ", raw, off)
        if sh_name >= len(shstr):
            continue
        end = shstr.find(b"\x00", sh_name)
        name = shstr[sh_name:len(shstr) if end < 0 else end]
        if name != b".rustc":
            continue
        if sh_type != 1 or sh_flags != 0 or s_sz < 24 or s_off + s_sz > len(raw):
            raise ValueError(f"invalid .rustc section attributes in {elf_path}")
        sec = raw[s_off:s_off + s_sz]
        rmeta_len = struct.unpack_from("<Q", sec, 8)[0]
        if sec[:4] != b"rust" or 16 + rmeta_len != s_sz or sec[16:20] != b"rust":
            raise ValueError(f"corrupt .rustc metadata header in {elf_path}")
        return s_sz
    raise ValueError(f"missing non-SHF_ALLOC .rustc metadata section in {elf_path}")


def compile_source_macro(rustc, target, sysroot, remaps, source, work, crate_name="macros"):
    obj, meta = work / "macros.o", work / "libmacros.rmeta"
    common = [*rustc, "--edition=2024", f"--crate-name={crate_name}", "--crate-type=proc-macro",
              "--target", str(target), "--sysroot", str(sysroot), "-Zunstable-options",
              "-Ccodegen-units=1", "-Cpanic=abort", "-Copt-level=2", *remaps, str(source)]
    subprocess.run([*common, f"--emit=obj={obj},metadata={meta}"], check=True)
    root = subprocess.check_output([*rustc, "-Zls=root", str(meta)], text=True)
    expanded = subprocess.check_output([*common, "-Zunpretty=expanded"], text=True)
    return obj, meta, [], root, expanded


def parse_build_script_stdout(stdout):
    """Parse Cargo build script directives (`cargo:` and `cargo::` syntax)."""
    flags = []
    env_vars = {}
    for raw in stdout.splitlines():
        if raw.startswith("cargo::"):
            directive = raw[len("cargo::"):]
        elif raw.startswith("cargo:"):
            directive = raw[len("cargo:"):]
        else:
            continue
        key, sep, val = directive.partition("=")
        if not sep:
            continue
        if key == "rustc-cfg":
            flags.extend(["--cfg", val])
        elif key == "rustc-check-cfg":
            flags.extend(["--check-cfg", val])
        elif key == "rustc-env":
            ek, esep, ev = val.partition("=")
            if esep:
                env_vars[ek] = ev
        elif key in ("rustc-link-lib", "rustc-link-search", "rustc-link-arg"):
            raise ValueError(f"unsupported native link directive in proc-macro build script: {raw}")
    return flags, env_vars


def compile_cargo_macro(rustc, target, sysroot, remaps, manifest, package, features, no_default_features, rust, work):
    """Cross-compile a Cargo proc-macro crate and its locked dependency DAG for x86_64-unknown-cranos."""
    offline = ["--offline"] if rust is not None else []
    graph_cmd = [
        "cargo", f"+{PINNED_TOOLCHAIN}", "rustc", "--locked", "--release",
        "--manifest-path", str(manifest), "--package", package, "--lib",
        "--target", str(target), "-Zjson-target-spec", "-Zunstable-options", "--unit-graph",
        *offline,
    ]
    if no_default_features:
        graph_cmd.append("--no-default-features")
    if features:
        graph_cmd.extend(["--features", features])
    graph = json.loads(subprocess.check_output(graph_cmd, text=True))
    units = graph["units"]
    packages = {}
    for unit in units:
        pid = unit["pkg_id"]
        if pid in packages:
            continue
        cur = Path(unit["target"]["src_path"]).resolve().parent
        mf = None
        while cur != cur.parent:
            if (cur / "Cargo.toml").is_file():
                mf = cur / "Cargo.toml"
                break
            cur = cur.parent
        pkg = (tomllib.loads(mf.read_text(encoding="utf-8", errors="replace")).get("package") or {}) if mf else {}
        ver = pkg.get("version")
        if not isinstance(ver, str):
            ver = pid.rsplit("@", 1)[-1] if "@" in pid else "0.0.0"
        packages[pid] = {
            "id": pid,
            "name": pkg.get("name") or unit["target"]["name"],
            "version": ver,
            "manifest_path": str(mf) if mf else str(manifest),
            "authors": pkg.get("authors") if isinstance(pkg.get("authors"), list) else [],
            "description": pkg.get("description") if isinstance(pkg.get("description"), str) else "",
            "homepage": pkg.get("homepage") if isinstance(pkg.get("homepage"), str) else "",
            "repository": pkg.get("repository") if isinstance(pkg.get("repository"), str) else "",
            "license": pkg.get("license") if isinstance(pkg.get("license"), str) else "",
            "license_file": pkg.get("license_file") if isinstance(pkg.get("license_file"), str) else "",
            "rust_version": pkg.get("rust-version") if isinstance(pkg.get("rust-version"), str) else "",
        }
    workspace_root = manifest.parent.resolve()
    if len(graph["roots"]) != 1:
        raise ValueError(f"expected single proc-macro root unit, got {graph['roots']}")
    root_idx = graph["roots"][0]

    rustc_exe = subprocess.check_output(["rustup", "which", "--toolchain", PINNED_TOOLCHAIN, "rustc"], text=True).strip()
    host_triple = next(
        line.split(": ", 1)[1]
        for line in subprocess.check_output([*rustc, "-vV"], text=True).splitlines()
        if line.startswith("host: ")
    )
    remaps = [*remaps, f"--remap-path-prefix={workspace_root}=/macros"]
    target_deps_dir = work / "cargo-target-deps"
    host_deps_dir = work / "cargo-host-deps"
    out_root = work / "cargo-out"
    target_deps_dir.mkdir(parents=True, exist_ok=True)
    host_deps_dir.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    def pkg_env(pkg, unit_features, out_dir, *, for_host=False):
        ver = pkg["version"].split("+", 1)[0]
        base_ver, _, pre = ver.partition("-")
        parts = (base_ver.split(".") + ["0", "0", "0"])[:3]
        manifest_dir = str(Path(pkg["manifest_path"]).parent)
        e = dict(os.environ)
        e["RUSTC_BOOTSTRAP"] = "1"
        e.update({
            "CARGO_MANIFEST_DIR": manifest_dir,
            "CARGO_MANIFEST_PATH": pkg["manifest_path"],
            "CARGO_PKG_NAME": pkg["name"],
            "CARGO_PKG_VERSION": pkg["version"],
            "CARGO_PKG_VERSION_MAJOR": parts[0],
            "CARGO_PKG_VERSION_MINOR": parts[1],
            "CARGO_PKG_VERSION_PATCH": parts[2],
            "CARGO_PKG_VERSION_PRE": pre,
            "CARGO_PKG_AUTHORS": ":".join(pkg.get("authors") or []),
            "CARGO_PKG_DESCRIPTION": pkg.get("description") or "",
            "CARGO_PKG_HOMEPAGE": pkg.get("homepage") or "",
            "CARGO_PKG_REPOSITORY": pkg.get("repository") or "",
            "CARGO_PKG_LICENSE": pkg.get("license") or "",
            "CARGO_PKG_LICENSE_FILE": pkg.get("license_file") or "",
            "CARGO_PKG_RUST_VERSION": pkg.get("rust_version") or "",
            "CARGO_CRATE_NAME": pkg["name"].replace("-", "_"),
            "OUT_DIR": str(out_dir),
            "RUSTC": rustc_exe,
            "HOST": host_triple,
            "TARGET": host_triple if for_host else TARGET,
            "OPT_LEVEL": "0" if for_host else "2",
            "DEBUG": "false",
            "PROFILE": "release",
            "NUM_JOBS": "1",
        })
        if not for_host:
            e.update({
                "CARGO_CFG_TARGET_ARCH": "x86_64",
                "CARGO_CFG_TARGET_ENDIAN": "little",
                "CARGO_CFG_TARGET_ENV": "",
                "CARGO_CFG_TARGET_FAMILY": "",
                "CARGO_CFG_TARGET_FEATURE": "fxsr,sse,sse2",
                "CARGO_CFG_TARGET_HAS_ATOMIC": "8,16,32,64,ptr",
                "CARGO_CFG_TARGET_OS": "zkvm",
                "CARGO_CFG_TARGET_POINTER_WIDTH": "64",
                "CARGO_CFG_TARGET_VENDOR": "unknown",
                "CARGO_CFG_PANIC": "abort",
            })
        for feat in unit_features:
            e["CARGO_FEATURE_" + feat.upper().replace("-", "_")] = "1"
        return e

    built_target = {}   # unit idx -> Path (.rlib)
    built_host = {}     # unit idx -> Path (host bin or rlib)
    script_out = {}     # run-custom-build unit idx -> (flags, env_vars, out_dir)
    dep_rlibs = []
    obj, meta = work / "macros.o", work / "libmacros.rmeta"
    root_common = None
    root_env = None

    def build_host_unit(idx):
        if idx in built_host:
            return built_host[idx]
        u = units[idx]
        t = u["target"]
        pkg = packages[u["pkg_id"]]
        crate_name = t["name"].replace("-", "_")
        is_bin = "custom-build" in t["kind"] or "bin" in t["kind"]
        is_pm = "proc-macro" in t["kind"]
        out_path = host_deps_dir / (
            f"{crate_name}_{idx}" if is_bin
            else (f"lib{crate_name}-h{idx}.so" if is_pm else f"lib{crate_name}-h{idx}.rlib")
        )
        extra_flags = ["--extern", "proc_macro"] if is_pm else []
        extra_env = {}
        out_dir = out_root / f"host_{idx}"
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            *rustc, f"--edition={t['edition']}", f"--crate-name={crate_name}",
            "--crate-type=bin" if is_bin else ("--crate-type=proc-macro" if is_pm else "--crate-type=rlib"),
            f"-Cmetadata=h{idx}", "-Copt-level=0", "--cap-lints=allow",
            "-L", f"dependency={host_deps_dir}",
        ]
        for feat in sorted(u["features"]):
            cmd.extend(["--cfg", f'feature="{feat}"'])
        for dep in sorted(u["dependencies"], key=lambda d: (d["extern_crate_name"], d["index"])):
            di = dep["index"]
            du = units[di]
            if du["mode"] == "run-custom-build":
                sf, se, sdir = run_build_script(di, for_host=True)
                extra_flags.extend(sf)
                extra_env.update(se)
                out_dir = sdir
            else:
                dep_path = build_host_unit(di)
                cmd.extend(["--extern", f"{dep['extern_crate_name']}={dep_path}"])
        cmd.extend(extra_flags)
        cmd.extend(["-o", str(out_path), t["src_path"]])
        env = pkg_env(pkg, u["features"], out_dir, for_host=True)
        env.update(extra_env)
        subprocess.run(cmd, check=True, env=env)
        built_host[idx] = out_path
        return out_path

    def run_build_script(idx, *, for_host=False):
        key = (idx, for_host)
        if key in script_out:
            return script_out[key]
        u = units[idx]
        pkg = packages[u["pkg_id"]]
        bin_dep = next(d["index"] for d in u["dependencies"] if units[d["index"]]["mode"] == "build")
        script_bin = build_host_unit(bin_dep)
        out_dir = out_root / f"u{idx}_{'h' if for_host else 't'}"
        out_dir.mkdir(parents=True, exist_ok=True)
        env = pkg_env(pkg, u["features"], out_dir, for_host=for_host)
        stdout = subprocess.check_output(
            [str(script_bin)],
            cwd=str(Path(pkg["manifest_path"]).parent),
            env=env,
            text=True,
        )
        res = (*parse_build_script_stdout(stdout), out_dir)
        script_out[key] = res
        return res

    def build_target_unit(idx):
        nonlocal root_common, root_env
        if idx in built_target:
            return built_target[idx]
        u = units[idx]
        t = u["target"]
        pkg = packages[u["pkg_id"]]
        crate_name = t["name"].replace("-", "_")
        is_root = idx == root_idx
        if is_root and "proc-macro" not in t["kind"]:
            raise ValueError(f"package {package!r} is not a proc-macro crate (kind={t['kind']})")
        if not is_root and "proc-macro" in t["kind"]:
            return build_host_unit(idx)

        extra_flags = []
        extra_env = {}
        out_dir = out_root / f"target_{idx}"
        out_dir.mkdir(parents=True, exist_ok=True)
        extern_args = []
        for dep in sorted(u["dependencies"], key=lambda d: (d["extern_crate_name"], d["index"])):
            di = dep["index"]
            du = units[di]
            if du["mode"] == "run-custom-build":
                sf, se, sdir = run_build_script(di, for_host=False)
                extra_flags.extend(sf)
                extra_env.update(se)
                out_dir = sdir
            else:
                dep_rlib = build_target_unit(di)
                extern_args.extend(["--extern", f"{dep['extern_crate_name']}={dep_rlib}"])

        cmd = [
            *rustc, f"--edition={t['edition']}", f"--crate-name={crate_name}",
            "--crate-type=proc-macro" if is_root else "--crate-type=rlib",
            "--target", str(target), "--sysroot", str(sysroot),
            "-Zunstable-options", "-Cpanic=abort", "-Copt-level=2",
            "--cap-lints=allow",
            "-L", f"dependency={target_deps_dir}",
            "-L", f"dependency={host_deps_dir}",
            *remaps,
        ]
        if is_root:
            cmd.extend(["-Ccodegen-units=1", "--extern", "proc_macro"])
        else:
            cmd.append(f"-Cmetadata=pmu{idx}")
        for feat in sorted(u["features"]):
            cmd.extend(["--cfg", f'feature="{feat}"'])
        cmd.extend(extra_flags)
        cmd.extend(extern_args)
        cmd.append(t["src_path"])

        env = pkg_env(pkg, u["features"], out_dir)
        env.update(extra_env)
        if is_root:
            subprocess.run([*cmd, f"--emit=obj={obj},metadata={meta}"], check=True, env=env)
            root_common = cmd
            root_env = env
            built_target[idx] = obj
            return obj

        rlib_path = target_deps_dir / f"lib{crate_name}-pmu{idx}.rlib"
        subprocess.run([*cmd, "-o", str(rlib_path)], check=True, env=env)
        built_target[idx] = rlib_path
        dep_rlibs.append(rlib_path)
        return rlib_path

    build_target_unit(root_idx)
    root = subprocess.check_output([*rustc, "-Zls=root", str(meta)], text=True)
    expanded = subprocess.check_output([*root_common, "-Zunpretty=expanded"], env=root_env, text=True)
    return obj, meta, dep_rlibs, root, expanded


def build(rust, source, work, dest, *, manifest=None, package=None, features=None,
          no_default_features=False, crate_name="macros", target_dir=None, fetch_cache=None):
    rustc = ["rustc", f"+{PINNED_TOOLCHAIN}"]
    if f"commit-hash: {PINNED_COMMIT}" not in subprocess.check_output(rustc + ["-vV"], text=True).splitlines():
        raise ValueError("unexpected rustc revision")
    if source is not None and source == dest.resolve():
        raise ValueError("output would replace the macro source")
    if manifest is not None and manifest == dest.resolve():
        raise ValueError("output would replace the Cargo manifest")
    worker_dir = (target_dir / "worker-src") if target_dir is not None else work
    worker_dir.mkdir(parents=True, exist_ok=True)
    target = worker_dir / f"{TARGET}.json"
    spec = json.loads((ROOT / target.name).read_bytes())
    # rustc only accepts proc-macro crates on a dylib-capable target. We request
    # object and metadata only. The final process uses the static worker script.
    spec["dynamic-linking"] = True
    target.write_text(json.dumps(spec))
    toolchain = subprocess.check_output([*rustc, "--print", "sysroot"], text=True).strip()
    macro_root = source.parent if source is not None else manifest.parent
    paths = [(Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")), "/cargo"),
             (toolchain, "/rust"), (ROOT, "/cranos"), (macro_root, "/macros"),
             (worker_dir, "/worker")]
    remaps = [f"--remap-path-prefix={path}={name}" for path, name in paths]
    flags = ['--cfg=getrandom_backend="custom"', *remaps]
    env = dict(os.environ, CRANOS_MACRO_MODULES=str(prepare(rust, worker_dir, fetch_cache)),
               CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags),
               CARGO_TARGET_DIR=str(target_dir if target_dir is not None else work / "target"))
    env.pop("RUSTFLAGS", None)
    cargo = ["cargo", f"+{PINNED_TOOLCHAIN}", "rustc", "--locked", "--release",
             "--manifest-path", str(PACKAGE / "Cargo.toml"), "--target", str(target),
             "-Zjson-target-spec", "-Zbuild-std=std,panic_abort,proc_macro",
             "-Zbuild-std-features=compiler-builtins-mem", "--message-format=json-render-diagnostics"]
    if rust is not None:
        cargo.append("--offline")
    events = subprocess.check_output([*cargo, "--lib"], env=env)
    sysroot = work / "sysroot"
    libs = sysroot / "lib/rustlib" / TARGET / "lib"
    libs.mkdir(parents=True)
    for line in events.splitlines():
        event = json.loads(line)
        for file in event.get("filenames", []):
            p = Path(file)
            if TARGET in p.parts and p.suffix in (".rlib", ".rmeta"):
                (libs / p.name).symlink_to(p)
    if source is not None:
        obj, meta, dep_rlibs, root, expanded = compile_source_macro(
            rustc, target, sysroot, remaps, source, work, crate_name=crate_name
        )
    else:
        obj, meta, dep_rlibs, root, expanded = compile_cargo_macro(
            rustc, target, sysroot, remaps, manifest, package, features, no_default_features, rust, work
        )
    meta_obj = work / "rustc_meta.o"
    write_rustc_metadata_obj(meta, meta_obj)
    registry = work / "registry.rs"
    registry.write_text(registrar(root, expanded))
    env["CRANOS_MACRO_REGISTRY"] = str(registry)
    link_args = [
        f"-Clink-arg=-T{ROOT}/crates/cranos-user/app.ld",
        f"-Clink-arg={obj}",
        f"-Clink-arg={meta_obj}",
        "-Cstrip=symbols",
    ]
    if dep_rlibs:
        link_args.append("-Clink-arg=--start-group")
        link_args.extend(f"-Clink-arg={rlib}" for rlib in dep_rlibs)
        link_args.append("-Clink-arg=--end-group")
    events = subprocess.check_output([*cargo, "--bin", "cranos-macro-worker", "--", *link_args], env=env)
    executable, = [e["executable"] for e in map(json.loads, events.splitlines()) if e.get("executable")]
    verify_rustc_metadata_section(executable)
    # Only publish after the compiler, registry check, metadata section check, and link have succeeded.
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as stage:
        output = Path(stage) / "worker.elf"
        shutil.copyfile(executable, output)
        os.replace(output, dest)


def registrar(root, expanded):
    m = re.search(r"stable_crate_id StableCrateId\(([0-9]+)\)\nproc_macro true\n", root)
    if not m:
        raise ValueError("missing proc-macro crate id")
    symbol = f"__rustc_proc_macro_decls_{int(m[1]):08x}__"
    # rustc generates a final constant that pairs each client with its function.
    # Reject unfamiliar shapes instead of guessing the registry order or arity.
    _, marker, tail = expanded.rpartition("#[rustc_proc_macro_decls]")
    if not marker:
        raise ValueError("missing compiler registrar")
    body = "".join(tail.split())
    entries = re.fullmatch(r"#\[used\]#\[allow\(deprecated\)\]static_DECLS:&\[proc_macro::bridge::client::Client\]=&\[(.+)\];};", body)
    if not entries:
        raise ValueError("unknown compiler registrar")
    slots = []
    names = set()
    for entry in entries[1].rstrip(",").split(","):
        decl = re.fullmatch(r"proc_macro::bridge::client::Client::expand([12])\(([a-zA-Z_][a-zA-Z0-9_]*)\)", entry)
        if not decl or decl[2] in names:
            raise ValueError("unsupported proc-macro declaration")
        names.add(decl[2])
        slots.append(f'("{decl[2]}", {"true" if decl[1] == "2" else "false"})')
    return (f'unsafe extern "Rust" {{ #[link_name="{symbol}"] static CLIENTS: &\'static [Client]; }}\n'
            f'const SLOTS: &[(&str, bool)] = &[{", ".join(slots)}];\n')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--rust-dir", type=Path, help="Offline build from pinned Rust sources")
    inputs.add_argument("--fetch", action="store_true", help="Fetch five verified Rust inputs and allow Cargo downloads")
    parser.add_argument("--fetch-cache", type=Path, help="Keep verified Rust inputs for later --fetch builds")
    source_kind = parser.add_mutually_exclusive_group(required=True)
    source_kind.add_argument("--source", type=Path, help="Standalone single-file proc-macro crate (.rs)")
    source_kind.add_argument("--manifest-path", type=Path, help="Cargo.toml of a proc-macro crate or workspace")
    parser.add_argument("--package", help="Cargo package name (required with --manifest-path)")
    parser.add_argument("--crate-name", default="macros", help="Crate name for --source mode (default: macros)")
    parser.add_argument("--features", help="Comma-separated Cargo features for --manifest-path")
    parser.add_argument("--no-default-features", action="store_true")
    parser.add_argument("--target-dir", type=Path, help="Optional shared Cargo target dir for cranos-macro-worker")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.fetch_cache is not None and not args.fetch:
        parser.error("--fetch-cache requires --fetch")
    if args.manifest_path and not args.package:
        parser.error("--package is required with --manifest-path")
    if args.manifest_path and args.crate_name != "macros":
        parser.error("--crate-name is only valid with --source")
    if args.source and (args.package or args.features or args.no_default_features):
        parser.error("--package/--features/--no-default-features require --manifest-path")
    with tempfile.TemporaryDirectory(prefix="cranos-macro-") as temp:
        build(
            args.rust_dir,
            args.source.resolve() if args.source else None,
            Path(temp),
            args.out,
            manifest=args.manifest_path.resolve() if args.manifest_path else None,
            package=args.package,
            features=args.features,
            no_default_features=args.no_default_features,
            crate_name=args.crate_name,
            target_dir=args.target_dir.resolve() if args.target_dir else None,
            fetch_cache=args.fetch_cache,
        )
