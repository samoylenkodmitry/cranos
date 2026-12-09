#!/usr/bin/env python3
"""Offline WGSL -> SPIR-V (naga 31.0.1) -> Turing/Ampere/Ada SPH v4 + SASS (Mesa NAK) driver."""

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile


def default_nak() -> str:
    return os.environ.get(
        "CRANOS_NAK_COMPILE",
        os.path.expanduser("~/develop/tools/mesa-nak/mesa/build/src/nouveau/compiler/cranos-nak-compile"),
    )


def default_wgsl2spv() -> str:
    root = pathlib.Path(__file__).resolve().parent.parent
    return os.environ.get(
        "CRANOS_WGSL2SPV",
        str(root / "tools" / "wgsl2spv" / "target" / "release" / "wgsl2spv"),
    )


def compile_wgsl(
    wgsl_path: str,
    out_dir: str,
    *,
    prepends: list[str],
    overrides: list[str] = (),
    only_entries: set[str] | None = None,
    sm: int,
    rust_prefix: str | None,
    wgsl2spv: str,
    nak: str,
) -> list[dict]:
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = pathlib.Path(wgsl_path).stem
    results = []
    with tempfile.TemporaryDirectory(prefix="cranos_wgsl_") as tmp:
        cmd = [wgsl2spv, "--out-dir", tmp]
        for p in prepends:
            cmd += ["--prepend", p]
        for ov in overrides:
            cmd += ["--override", ov]
        cmd.append(wgsl_path)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"wgsl2spv failed for {wgsl_path}:\n{proc.stderr.strip()}")
        for line in proc.stdout.strip().splitlines():
            stage, entry, spv_path = line.split("\t")
            if only_entries is not None and entry not in only_entries:
                continue
            crnv_path = out / f"{stem}__{stage}__{entry}.crnv"
            ncmd = [nak, "--sm", str(sm), "--stage", stage, "--entry", entry, "--crnv", str(crnv_path)]
            if rust_prefix:
                tag = f"{rust_prefix}_{stage}_{entry}".upper().replace("-", "_")
                ncmd += ["--rust", str(out / f"{stem}__{stage}__{entry}.rs"), "--name", tag]
            ncmd.append(spv_path)
            nproc = subprocess.run(ncmd, capture_output=True, text=True)
            if nproc.returncode != 0:
                results.append({"file": wgsl_path, "stage": stage, "entry": entry, "ok": False, "error": nproc.stderr.strip().splitlines()[-1] if nproc.stderr.strip() else "failed"})
            else:
                info = json.loads(nproc.stdout.strip())
                info["file"] = wgsl_path
                info["crnv"] = str(crnv_path)
                results.append(info)
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile WGSL entry points to NVIDIA CRNV (SPH v4 + SASS) via naga + Mesa NAK.")
    ap.add_argument("wgsl", nargs="+", help="Input .wgsl files")
    ap.add_argument("--prepend", action="append", default=[], help="WGSL prelude/library file(s) prepended to each input")
    ap.add_argument("--override", action="append", default=[], help="WGSL pipeline override constant KEY=VALUE")
    ap.add_argument("--only-entries", default=None, help="Optional comma-separated entry point allowlist")
    ap.add_argument("--out-dir", required=True, help="Output directory for .crnv (and optional .rs) files")
    ap.add_argument("--sm", type=int, default=75, help="Target NVIDIA SM architecture (default: 75)")
    ap.add_argument("--rust-prefix", default=None, help="Optional Rust constant prefix to also emit .rs modules")
    ap.add_argument("--wgsl2spv", default=default_wgsl2spv())
    ap.add_argument("--nak", default=default_nak())
    args = ap.parse_args()

    ok_cnt = 0
    fail_cnt = 0
    all_res = []
    for path in args.wgsl:
        res = compile_wgsl(
            path,
            args.out_dir,
            prepends=args.prepend,
            overrides=args.override,
            only_entries=set(args.only_entries.split(",")) if args.only_entries else None,
            sm=args.sm,
            rust_prefix=args.rust_prefix,
            wgsl2spv=args.wgsl2spv,
            nak=args.nak,
        )
        for r in res:
            all_res.append(r)
            if r["ok"]:
                ok_cnt += 1
            else:
                fail_cnt += 1
                print(f"FAIL {r['file']}::{r['entry']} ({r['stage']}): {r['error']}", file=sys.stderr)
    print(json.dumps({"ok": fail_cnt == 0, "compiled": ok_cnt, "failed": fail_cnt, "shaders": all_res}, indent=2))
    return 0 if fail_cnt == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
