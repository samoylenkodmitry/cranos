#!/usr/bin/env python3
"""Cross-build a static CranOS worker for a standalone Rust proc-macro crate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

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


def prepare(rust, work):
    for rel, digest in SOURCES.items():
        if rust is None:
            raw = subprocess.check_output([
                "curl", "--fail", "--silent", "--show-error", "--retry", "3", "--max-time", "60",
                f"https://raw.githubusercontent.com/rust-lang/rust/{PINNED_COMMIT}/{rel}",
            ])
        else:
            raw = (rust / rel).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Rust source differs from {PINNED_COMMIT}: {rel}")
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
            (work / "server_impl").mkdir()
            replace("    ProcMacroClientHandle,\n", "")
            replace("    pub callback: Option<ProcMacroClientHandle<'a>>,\n", "")
            replace("SpanIdServer<'a>", "SpanIdServer")
            replace("SpanIdServer<'_>", "SpanIdServer")
            # A standalone worker has no compiler callbacks. Fail closed on diagnostics.
            replace("fn emit_diagnostic(&mut self, _: Diagnostic<Self::Span>) {}",
                    'fn emit_diagnostic(&mut self, _: Diagnostic<Self::Span>) { panic!("macro diagnostic") }')
            replace("Ok(self_.clone())", "let _ = self_; Err(())")
        (work / name).write_text(text)
    modules = work / "modules.rs"
    modules.write_text("#[allow(dead_code, unused_imports)] mod rustc_lexer;\nmod bridge;\nmod server_impl;\n#[allow(dead_code)] mod token_stream;\n")
    return modules


def build(rust, source, work, dest):
    rustc = ["rustc", f"+{PINNED_TOOLCHAIN}"]
    if f"commit-hash: {PINNED_COMMIT}" not in subprocess.check_output(rustc + ["-vV"], text=True).splitlines():
        raise ValueError("unexpected rustc revision")
    if source == dest.resolve():
        raise ValueError("output would replace the macro source")
    target = work / f"{TARGET}.json"
    spec = json.loads((ROOT / target.name).read_bytes())
    # rustc only accepts proc-macro crates on a dylib-capable target. We request
    # object and metadata only. The final process uses the static worker script.
    spec["dynamic-linking"] = True
    target.write_text(json.dumps(spec))
    toolchain = subprocess.check_output([*rustc, "--print", "sysroot"], text=True).strip()
    paths = [(Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")), "/cargo"),
             (toolchain, "/rust"), (ROOT, "/cranos"), (source.parent, "/macros"),
             (work, "/worker")]
    remaps = [f"--remap-path-prefix={path}={name}" for path, name in paths]
    flags = ['--cfg=getrandom_backend="custom"', *remaps]
    env = dict(os.environ, CRANOS_MACRO_MODULES=str(prepare(rust, work)),
               CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags), CARGO_TARGET_DIR=str(work / "target"))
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
    obj, meta = work / "macros.o", work / "libmacros.rmeta"
    common = [*rustc, "--edition=2024", "--crate-name=macros", "--crate-type=proc-macro",
              "--target", str(target), "--sysroot", str(sysroot), "-Zunstable-options",
              "-Ccodegen-units=1", "-Cpanic=abort", "-Copt-level=2", *remaps, str(source)]
    subprocess.run([*common, f"--emit=obj={obj},metadata={meta}"], check=True)
    root = subprocess.check_output([*rustc, "-Zls=root", str(meta)], text=True)
    expanded = subprocess.check_output([*common, "-Zunpretty=expanded"], text=True)
    registry = work / "registry.rs"
    registry.write_text(registrar(root, expanded))
    env["CRANOS_MACRO_REGISTRY"] = str(registry)
    link = f"-Clink-arg=-T{ROOT}/crates/cranos-user/app.ld"
    events = subprocess.check_output([*cargo, "--bin", "cranos-macro-worker", "--",
                                      link, f"-Clink-arg={obj}"], env=env)
    executable, = [e["executable"] for e in map(json.loads, events.splitlines()) if e.get("executable")]
    # Only publish after the compiler, registry check and link have succeeded.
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
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-macro-") as temp:
        build(args.rust_dir, args.source.resolve(), Path(temp), args.out)
