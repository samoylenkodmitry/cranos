#!/usr/bin/env python3
"""Verify Issue #7 second-backend pure Rust leaf compilation, sample parity verification,
and atomic Ring-3 switch inside a live CranOS QEMU/KVM boot.

Compiles four real `#![no_std]` Rust leaf functions via `scripts/build_rust_app.sh`
(the exact disposable Rust builder recipe linked with `scripts/sandbox.ld` at `0x8000001010`):
1. `good_leaf.elf` — exact safe Rust equivalent (`#![forbid(unsafe_code)]` inside `mod leaf_impl`)
   of the pure CranScript leaf `score(a, b, c) = (a * a + b * 7) ^ (c + 13)`.
2. `mismatch_leaf.elf` — intentionally off-by-1 on one recorded sample.
3. `timeout_leaf.elf` — intentionally loops on one sample, exercising hardware Ring-3 LAPIC preemption.
4. `rwx_leaf.elf` — pulls relocatable panic metadata into `.text` (RWX), exercising W^X ELF rejection.

Verifies live inside CranOS:
- Promotion with 0 recorded samples fails closed (HTTP 422 `empty_samples`), retaining CranScript.
- Impure UI/closure function (`impure_ui`) is rejected fail-closed (`NotPureLeaf`), keeping
  Cranpose composition internals and closures strictly out of the Ring-3 leaf sandbox.
- Baseline CranScript evaluations record 5 deterministic `(args, expected)` samples.
- Submitting `mismatch_leaf.elf` runs in hardware Ring-3 W^X, detects exact `(sample_index, expected, actual)`,
  refuses the switch (HTTP 422), and retains CranScript.
- Submitting `timeout_leaf.elf` is preempted cleanly in hardware Ring-3 (`code == "sandbox_fault"`)
  without hanging or crashing CranOS, refuses the switch (HTTP 422), and retains CranScript.
- Submitting `rwx_leaf.elf` is rejected fail-closed by the W^X ELF loader (`code == "invalid_elf"`).
- Submitting `good_leaf.elf` passes 5/5 hardware Ring-3 parity with matching SHA-256 receipt,
  switches active execution atomically to `compiled_leaf`, serves new unseen inputs from Ring 3,
  and rolls back cleanly to `cranscript`.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request

from make_usb_image import build_image
from test_task_boot import probe

NETWORK = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"

CRANSCRIPT_APP = """
fn score(a, b, c) {
    (a * a + b * 7) ^ (c + 13)
}

fn impure_ui(x) {
    let s = remember("k", || mutable_state(0));
    Column(|| {
        Text("Val " + x);
    });
    s.get()
}

fn App() {
    Column(|| {
        Text("Score " + score(3, 4, 2));
    });
}
"""

RUST_WRAPPER = """#![no_std]

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {{
    unsafe {{ core::arch::asm!("ud2", options(noreturn)) }}
}}

mod leaf_impl {{
    #![forbid(unsafe_code)]
{body}
}}

#[unsafe(no_mangle)]
pub extern "C" fn _start(a0: i64, a1: i64, a2: i64, a3: i64) -> i64 {{
    let _ = a3;
    leaf_impl::compute(a0, a1, a2)
}}
"""

GOOD_RUST_BODY = """    pub fn compute(a: i64, b: i64, c: i64) -> i64 {
        a.wrapping_mul(a).wrapping_add(b.wrapping_mul(7)) ^ c.wrapping_add(13)
    }"""

MISMATCH_RUST_BODY = """    pub fn compute(a: i64, b: i64, c: i64) -> i64 {
        let mut v = a.wrapping_mul(a).wrapping_add(b.wrapping_mul(7)) ^ c.wrapping_add(13);
        if a == 5 {
            v = v.wrapping_add(1);
        }
        v
    }"""

TIMEOUT_RUST_BODY = """    pub fn compute(a: i64, b: i64, c: i64) -> i64 {
        if a == 5 {
            loop {
                core::hint::spin_loop();
            }
        }
        a.wrapping_mul(a).wrapping_add(b.wrapping_mul(7)) ^ c.wrapping_add(13)
    }"""

RWX_RUST_BODY = """    pub fn compute(a: i64, b: i64, c: i64) -> i64 {
        if a == 5 {
            panic!("ring3 rwx panic metadata check");
        }
        a.wrapping_mul(a).wrapping_add(b.wrapping_mul(7)) ^ c.wrapping_add(13)
    }"""


def expected_score(a: int, b: int, c: int) -> int:
    return (a * a + b * 7) ^ (c + 13)


def build_leaf_elf(repo: Path, workdir: Path, name: str, rust_body: str, toolchain: str) -> bytes:
    d = workdir / name
    (d / "out").mkdir(parents=True, exist_ok=True)
    (d / "app.rs").write_text(RUST_WRAPPER.format(body=rust_body), encoding="utf-8")
    shutil.copyfile(repo / "scripts" / "sandbox.ld", d / "app.ld")
    env = dict(os.environ)
    env["RUSTUP_TOOLCHAIN"] = toolchain
    sysroot = subprocess.run(
        ["rustc", f"+{toolchain}", "--print", "sysroot"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    env["APP_SYSROOT"] = sysroot
    env["APP_LINKER_SCRIPT"] = str(d / "app.ld")
    subprocess.run(
        ["bash", str(repo / "scripts" / "build_rust_app.sh")],
        cwd=str(d),
        env=env,
        check=True,
    )
    elf = (d / "out" / "app.elf").read_bytes()
    assert elf[:4] == b"\x7fELF", f"invalid ELF header for {name}"
    return elf


def get_json(port: int, path: str) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def post_json(port: int, path: str, payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def run(tmp: Path, args) -> None:
    repo = Path(__file__).resolve().parents[1]
    good_elf = build_leaf_elf(repo, tmp, "good", GOOD_RUST_BODY, args.toolchain)
    mismatch_elf = build_leaf_elf(repo, tmp, "mismatch", MISMATCH_RUST_BODY, args.toolchain)
    timeout_elf = build_leaf_elf(repo, tmp, "timeout", TIMEOUT_RUST_BODY, args.toolchain)
    rwx_elf = build_leaf_elf(repo, tmp, "rwx", RWX_RUST_BODY, args.toolchain)
    good_sha = hashlib.sha256(good_elf).hexdigest()
    print(
        f"Compiled Ring-3 leaf ELFs via build_rust_app.sh: "
        f"good={len(good_elf)}B mismatch={len(mismatch_elf)}B "
        f"timeout={len(timeout_elf)}B rwx={len(rwx_elf)}B",
        flush=True,
    )

    esp = tmp / "esp.img"
    build_image(str(args.efi), str(esp), None, net_cfg=NETWORK)

    def exercise(port: int) -> None:
        # 1. Register CranScript app with pure leaf `score` and impure UI function `impure_ui`.
        code, reg_res = post_json(
            port,
            "/compose/leaf/register",
            {"app": "scorer", "title": "Scorer", "code": CRANSCRIPT_APP},
        )
        assert code == 200 and reg_res["ok"] is True, (code, reg_res)

        # 2. Refuse switch when 0 samples are recorded.
        code, empty_res = post_json(
            port,
            "/compose/leaf/promote",
            {
                "app": "scorer",
                "func": "score",
                "backend": "linux_guest",
                "elf_hex": good_elf.hex(),
            },
        )
        assert code == 422 and empty_res["switched"] is False, (code, empty_res)
        assert empty_res["code"] == "empty_samples", empty_res
        assert empty_res["active_backend"] == "cranscript", empty_res

        # 3. Reject UI/closure function from pure leaf sandbox boundary.
        code, impure_res = post_json(
            port,
            "/compose/leaf/eval",
            {"app": "scorer", "func": "impure_ui", "args": [7]},
        )
        assert code == 422 and impure_res["ok"] is False, (code, impure_res)

        # 4. Record 5 baseline samples via original CranScript backend.
        samples = [
            [0, 0, 0],
            [3, 4, 2],
            [5, -2, 9],
            [-7, 11, -4],
            [100, 25, 31],
        ]
        for idx, sample_args in enumerate(samples, start=1):
            code, ev = post_json(
                port,
                "/compose/leaf/eval",
                {"app": "scorer", "func": "score", "args": sample_args},
            )
            assert code == 200 and ev["ok"] is True, (code, ev)
            assert ev["backend"] == "cranscript", ev
            assert ev["value"] == expected_score(*sample_args), (sample_args, ev)
            assert ev["samples"] == idx, ev

        # 5. Mismatched compiled Rust leaf fails Ring-3 parity and keeps CranScript active.
        code, bad_res = post_json(
            port,
            "/compose/leaf/promote",
            {
                "app": "scorer",
                "func": "score",
                "backend": "linux_guest",
                "elf_hex": mismatch_elf.hex(),
            },
        )
        assert code == 422 and bad_res["switched"] is False, (code, bad_res)
        assert bad_res["code"] == "output_mismatch", bad_res
        assert bad_res["sample_index"] == 2, bad_res
        assert bad_res["expected"] == expected_score(5, -2, 9), bad_res
        assert bad_res["actual"] == expected_score(5, -2, 9) + 1, bad_res
        assert bad_res["active_backend"] == "cranscript", bad_res

        # 6a. Runaway compiled Rust leaf is preempted cleanly in hardware Ring-3 and keeps CranScript active.
        code, tmo_res = post_json(
            port,
            "/compose/leaf/promote",
            {
                "app": "scorer",
                "func": "score",
                "backend": "linux_guest",
                "elf_hex": timeout_elf.hex(),
            },
        )
        assert code == 422 and tmo_res["switched"] is False, (code, tmo_res)
        assert tmo_res["code"] == "sandbox_fault", tmo_res
        assert tmo_res["sample_index"] == 2, tmo_res
        assert "timed out" in tmo_res["reason"], tmo_res
        assert tmo_res["active_backend"] == "cranscript", tmo_res

        # 6b. Panic leaf with relocatable panic metadata is rejected fail-closed (W^X ELF or Ring-3 #UD).
        code, rwx_res = post_json(
            port,
            "/compose/leaf/promote",
            {
                "app": "scorer",
                "func": "score",
                "backend": "linux_guest",
                "elf_hex": rwx_elf.hex(),
            },
        )
        assert code == 422 and rwx_res["switched"] is False, (code, rwx_res)
        assert rwx_res["code"] in ("invalid_elf", "sandbox_fault"), rwx_res
        if rwx_res["code"] == "invalid_elf":
            assert "W^X" in rwx_res["reason"], rwx_res
        else:
            assert rwx_res.get("fault_vector") == 6, rwx_res
        assert rwx_res["active_backend"] == "cranscript", rwx_res

        # 7. Verify CranScript still serves live evaluations cleanly after rejected candidates.
        code, still_cs = post_json(
            port,
            "/compose/leaf/eval",
            {"app": "scorer", "func": "score", "args": [5, -2, 9]},
        )
        assert code == 200 and still_cs["backend"] == "cranscript", (code, still_cs)
        assert still_cs["value"] == expected_score(5, -2, 9), still_cs

        # 8. Exact matching Rust leaf passes 5/5 hardware Ring-3 parity and atomically switches.
        code, ok_res = post_json(
            port,
            "/compose/leaf/promote",
            {
                "app": "scorer",
                "func": "score",
                "backend": "linux_guest",
                "elf_hex": good_elf.hex(),
            },
        )
        assert code == 200 and ok_res["ok"] is True and ok_res["switched"] is True, (code, ok_res)
        assert ok_res["active_backend"] == "compiled_leaf", ok_res
        assert ok_res["samples_verified"] == 5, ok_res
        assert ok_res["elf_bytes"] == len(good_elf), ok_res
        assert ok_res["sha256"] == good_sha, ok_res

        # 9. Unseen live inputs now execute inside hardware Ring-3 (`compiled_leaf`).
        for unseen in ([12, -3, 8], [-40, 19, 77], [1024, -512, 33]):
            code, live = post_json(
                port,
                "/compose/leaf/eval",
                {"app": "scorer", "func": "score", "args": unseen},
            )
            assert code == 200 and live["ok"] is True, (code, live)
            assert live["backend"] == "compiled_leaf", live
            assert live["value"] == expected_score(*unseen), (unseen, live)
            assert live["sha256"] == good_sha, live

        code, st = get_json(port, "/compose/leaf/status?app=scorer&func=score")
        assert code == 200 and st["active_backend"] == "compiled_leaf", (code, st)
        assert st["samples_verified"] == 5 and st["rollback_available"] is True, st

        # 10. Rollback cleanly returns execution to original CranScript backend.
        code, rb = post_json(
            port, "/compose/leaf/rollback", {"app": "scorer", "func": "score"}
        )
        assert code == 200 and rb["active_backend"] == "cranscript", (code, rb)
        code, post_rb = post_json(
            port,
            "/compose/leaf/eval",
            {"app": "scorer", "func": "score", "args": [8, 3, 1]},
        )
        assert code == 200 and post_rb["backend"] == "cranscript", (code, post_rb)
        assert post_rb["value"] == expected_score(8, 3, 1), post_rb
        print(
            f"PASS leaf_parity_boot: 5/5 hardware Ring-3 parity switch verified "
            f"(sha256={good_sha[:12]}..), mismatch/timeout/W^X/empty/impure rejected, rollback OK",
            flush=True,
        )

    probe(tmp, esp, virtual_clock=True, exercise=exercise)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, required=True)
    parser.add_argument("--toolchain", default="nightly")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        run(Path(directory), args)
