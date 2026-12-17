#!/usr/bin/env python3
"""Verify Linux-free native Rust compilation, linking, execution, and reboot persistence in CranOS.

Boot 1 attaches only the ESP and a pinned CRANBLD1 NVMe toolchain volume (no Linux builder disk;
QEMU user-mode networking uses restrict=on so external egress is blocked while loopback host
control stays reachable). Boot 2 restarts from the same ESP with neither Linux nor toolchain disk
attached to verify the natively built Ring-3 app persists and runs across reboot.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_task_boot import probe
from test_worker_boot import NETWORK, get_json, post_json, wait_worker

ROOT = "/build/toolchain"

# Pure-Rust no_std + core + alloc + cranos_hosted app compiled & linked natively in CranOS.
HOSTED_APP_RS = r"""#![no_std]
#![no_main]
extern crate alloc;
extern crate cranos_hosted;

use alloc::format;
use alloc::vec::Vec;
use cranos_hosted::sys;

// Both exported text and Cranelift's generated inline wrappers must survive
// the native archive and link steps. The output depends on the assembly.
core::arch::global_asm!(
    ".globl twice",
    "twice:",
    "mov rax, rdi",
    "add rax, rax",
    "ret",
    // Compile both instruction sets without requiring either CPU feature.
    ".globl vector_ops",
    "vector_ops:",
    "vfmaddsd xmm0, xmm1, xmm2, xmm3",
    "vfmadd213ss xmm0, xmm1, xmm2",
    "ret",
);
unsafe extern "C" { fn twice(input: u64) -> u64; }

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(version: u64) -> ! {
    unsafe { cranos_hosted::run(version, app_main) }
}

fn app_main() -> i32 {
    let items: Vec<u64> = (1..=6).collect();
    let total = unsafe {
        core::arch::asm!("pause", options(nomem, nostack));
        let mut value = items.iter().sum::<u64>().pow(2) as f64;
        core::arch::asm!("sqrtsd {x}, {x}", x = inout(xmm_reg) value, options(nomem, nostack));
        twice(value as u64)
    };
    let msg = format!("NATIVE_CRANOS_RUSTC_OK sum={total}\n");
    let _ = sys::write(1, msg.as_bytes());
    0
}
"""

BAD_APP_RS = r"""#![no_std]
pub fn broken() -> u32 {
    "not a u32"
}
"""

TIMER_SOURCE = """Start: running = true;
Pause: running = false;
Reset: running = false; ms = 0; count = 0;"""


def wait_scan(client, ident):
    end = time.monotonic() + 180
    while time.monotonic() < end:
        status = get_json(client, f"{ROOT}/status?id={ident}")
        if status["state"] != "running":
            return status
        time.sleep(0.05)
    raise AssertionError("toolchain scan timeout")


def call_tool(client: CranosClient, tool_name: str, /, **args) -> str:
    status, text = client.post_json("/tool", {"name": tool_name, "args": args}, timeout=240)
    assert status == 200, (tool_name, status, text)
    return json.loads(text)["result"]


def extract_build_id(report: str) -> int:
    m = re.search(r"build_id=(\d+)", report)
    assert m, report
    return int(m.group(1))


def run(tmp: Path, args):
    esp = tmp / "esp.img"
    disk = tmp / "toolchain.img"
    shutil.copyfile(args.volume, disk)
    with disk.open("rb") as f:
        header = f.read(4096)
        manifest = f.read(struct.unpack_from("<I", header, 8)[0])
    assert hashlib.sha256(manifest).hexdigest() == args.pin
    lines = manifest.decode("ascii").splitlines()
    commit = lines[1].split("=")[1]
    files = {row.split()[2]: int(row.split()[1]) for row in lines[4:]}
    assert "bin/rustc" in files and "bin/ld" in files, "volume missing bin/rustc or bin/ld"

    extra_esp = []
    if args.smoke:
        extra_esp.append(("SMOKE.ELF", str(args.smoke)))
    build_image(str(args.efi), str(esp), None, net_cfg=NETWORK, extra_esp_files=extra_esp)

    def lib_grant_files():
        return [
            k
            for k in sorted(files)
            if k == "x86_64-unknown-cranos.json"
            or k.startswith("lib/rustlib/x86_64-unknown-cranos/lib/")
        ]

    saved_state = {}

    def check_boot1(port: int):
        client = CranosClient("127.0.0.1", port)

        if args.smoke:
            job = post_json(
                client,
                "/worker/start",
                {
                    "elf": "SMOKE.ELF",
                    "args": ["/bin/smoke", "stage2b"],
                    "env": [["CRANOS_TEST", "1"]],
                    "time_budget_ms": 30_000,
                },
            )
            res = wait_worker(client, job["id"], timeout_s=60)
            assert res.get("ok") and res["exit_code"] == 0 and res["fault_vector"] is None, res
            assert "CRANOS_STD_SMOKE_OK" in res["stdout"], res
            assert res["allocated_bytes"] == 0, res
            print(
                f"PASS native std PAL smoke: {res['stdout'].strip()} "
                f"(slices={res['slices']} syscalls={res['syscalls']})",
                flush=True,
            )

        # 1. Native backend must report not_installed before volume verification.
        before_backends = call_tool(client, "vm_exec", action="backends")
        assert "native_process(not_installed)" in before_backends, before_backends

        # 2. Verify full NVMe toolchain volume including bin/rustc and bin/ld.
        scan = post_json(client, f"{ROOT}/verify", {"sha256": args.pin, "commit": commit})
        st = wait_scan(client, scan["id"])
        assert st["state"] == "verified", st
        assert st["result"]["compiler_present"] and st["result"]["linker_present"], st
        print(f"PASS CRANBLD1 verify: {st['result']}", flush=True)

        after_backends = call_tool(client, "vm_exec", action="backends")
        assert "native_process(available)" in after_backends, after_backends
        print(f"PASS backends discovery: {after_backends}", flush=True)

        compiler_only = {"sha256": args.pin, "commit": commit, "files": ["bin/rustc"]}

        def query(elf, argv, *, selection=compiler_only, expected_error=None, **options):
            request = {
                "elf": elf, "args": argv, "memory_limit": 512 << 20,
                "time_budget_ms": 60_000, **options,
            }
            if selection:
                request["toolchain"] = selection
            started = time.monotonic()
            job = post_json(client, "/worker/start", request)
            result = wait_worker(client, job["id"], timeout_s=120)
            assert result["fault_vector"] is None and result["allocated_bytes"] == 0, result
            if expected_error is None:
                assert result["exit_code"] == 0, result
            else:
                assert result["exit_code"] != 0 and expected_error in result["stderr"], result
            print(
                f"PASS {argv} ({time.monotonic() - started:.2f}s) "
                f"slices={result['slices']} syscalls={result['syscalls']} "
                f"peak={result['peak_bytes'] >> 20} MiB",
                flush=True,
            )
            return result["stdout"]

        # No sysroot, target JSON or dynamic codegen library is in the grant.
        if args.smoke:
            smoke_options = dict(seed_self=True, env=[["CRANOS_TEST", "1"]])
            denied = query("SMOKE.ELF", ["smoke", "denied"], selection=None, **smoke_options)
            assert "CRANOS_COMMAND_OK granted=false" in denied, denied
            print("PASS Command::output child status, streams, env and grant denial", flush=True)

        short = query("bin/rustc", ["/bin/rustc", "--version"])
        assert f"({commit[:9]}" in short, short
        verbose = query("bin/rustc", ["/bin/rustc", "-vV"])
        assert verbose.startswith(short) and f"commit-hash: {commit}\n" in verbose, verbose
        assert "host: x86_64-unknown-cranos\n" in verbose, verbose
        assert re.search(r"^Cranelift version: [0-9]+\.", verbose, re.MULTILINE), verbose
        print("PASS native rustc --version and -vV with executable-only grant", flush=True)
        if args.smoke:
            child = query("SMOKE.ELF", ["smoke", "granted"], **smoke_options)
            assert child == verbose + "CRANOS_COMMAND_OK granted=true\n", child
            print("PASS Command::output rustc --verbose --version matches -vV", flush=True)

        # Exercise both early dispatch and the configured compiler session.
        target = "x86_64-unknown-cranos.json"
        with_target = dict(compiler_only, files=["bin/rustc", target])
        config = ["/bin/rustc", "--print=cfg", "-Zunstable-options", f"--target=/{target}", "--sysroot=/"]
        cfg = query("bin/rustc", [*config, "-Zcodegen-backend=cranelift"], selection=with_target)
        assert 'target_arch="x86_64"' in cfg, cfg
        for argv, selection in [(["/bin/rustc", "-vV"], compiler_only), (config, with_target)]:
            query(
                "bin/rustc", [*argv, "-Zcodegen-backend=llvm"], selection=selection,
                expected_error="unsupported codegen backend: llvm",
            )

        # 4. Typed NativeBuildSpec rejection checks: no substring parsing, no reserved path shadowing.
        bad_cmd = call_tool(
            client, "vm_exec", action="run", backend="native_process", inputs="", cmd="echo --exec"
        )
        assert bad_cmd.startswith("error:") and "unsupported cmd" in bad_cmd, bad_cmd

        call_tool(client, "write_file", path="/ram/tmp/evil.rs", content=HOSTED_APP_RS)
        bad_path = call_tool(
            client, "vm_exec", action="run", backend="native_process", inputs="tmp/evil.rs", cmd="build"
        )
        assert bad_path.startswith("error:") and "reserved" in bad_path, bad_path
        print("PASS typed native cmd & reserved input path rejection", flush=True)

        # 5. Full BuildBackend::NativeProcess via vm_exec: compile-only default (`cmd="build"`).
        call_tool(client, "write_file", path="/ram/src/app.rs", content=HOSTED_APP_RS)
        t0 = time.monotonic()
        compile_only = call_tool(
            client,
            "vm_exec",
            action="run",
            backend="native_process",
            inputs="src/app.rs",
            cmd="build",
        )
        dt = time.monotonic() - t0
        assert not compile_only.startswith("error:"), compile_only
        assert "exit_status=0" in compile_only, compile_only
        assert "backend=native layout=standalone" in compile_only, compile_only
        assert "worker_allocated_after=0 arena_bytes_after=0" in compile_only, compile_only
        assert "app.elf (" in compile_only and "kind=elf" in compile_only, compile_only
        assert "CRANOS_LD_OK" in compile_only and "CRANOS_LD_EXEC" not in compile_only, compile_only
        current = {"build_id": extract_build_id(compile_only), "artifact": "app.elf"}

        def run_artifact(selector, **grants):
            job = post_json(client, "/worker/start", {**selector, **grants})
            result = wait_worker(client, job["id"])
            assert result["fault_vector"] is None and result["exit_code"] == 0, result
            assert result["allocated_bytes"] == 0, result
            assert result["stdout"].strip() == "NATIVE_CRANOS_RUSTC_OK sum=42", result
            return dict(result["workspace_files"])

        assert run_artifact(current) == {}
        for invalid in [dict(current, artifact="wrong.elf"), dict(current, elf="WORKER.ELF")]:
            rejected = post_json(client, "/worker/start", invalid, expected=422)
            assert not rejected["ok"], rejected
        print(
            f"PASS vm_exec(backend=native, cmd='build') compile-only ({dt:.2f}s): "
            f"{compile_only.splitlines()[0]}",
            flush=True,
        )

        # 6. Full compile + link + execute (`cmd="build --exec"`) + #155 pin contract!
        t0 = time.monotonic()
        compiled_exec = call_tool(
            client,
            "vm_exec",
            action="run",
            backend="native_process",
            inputs="src/app.rs",
            cmd="build --exec",
        )
        dt = time.monotonic() - t0
        assert not compiled_exec.startswith("error:"), compiled_exec
        assert "exit_status=0" in compiled_exec, compiled_exec
        assert "CRANOS_LD_EXEC rc=0 fault=0 stdout=NATIVE_CRANOS_RUSTC_OK sum=42" in compiled_exec, (
            compiled_exec
        )
        assert "worker_allocated_after=0 arena_bytes_after=0" in compiled_exec, compiled_exec
        good_id = extract_build_id(compiled_exec)
        pin_res = call_tool(client, "vm_exec", action="pin", build_id=good_id)
        assert pin_res == f"build_id={good_id} pinned outputs=1", pin_res
        pinned_list = call_tool(client, "vm_exec", action="pinned")
        assert f"build_id={good_id}:" in pinned_list and "app.elf(" in pinned_list, pinned_list
        print(
            f"PASS vm_exec(backend=native, cmd='build --exec') + pin ({dt:.2f}s): "
            f"build_id={good_id} sum=42",
            flush=True,
        )

        # 7. Real compiler diagnostics via vm_exec(backend=native): fails cleanly, preserves pin.
        call_tool(client, "write_file", path="/ram/main.rs", content=BAD_APP_RS)
        bad_build = call_tool(
            client,
            "vm_exec",
            action="run",
            backend="native_process",
            inputs="main.rs",
            cmd="build",
        )
        assert bad_build.startswith("error:"), bad_build
        assert "E0308" in bad_build or "mismatched types" in bad_build, bad_build
        assert "worker_allocated_after=0 arena_bytes_after=0" in bad_build, bad_build
        # An encoder failure must keep the previous artifact runnable.
        invalid = HOSTED_APP_RS.replace('"add rax, rax"', '"invalidopcode"')
        call_tool(client, "write_file", path="/ram/main.rs", content=invalid)
        asm_error = call_tool(
            client, "vm_exec", action="run", backend="native_process", inputs="main.rs", cmd="build"
        )
        assert asm_error.startswith("error:") and "CranOS assembly failed" in asm_error, asm_error
        assert "CRANOS_LD_OK" not in asm_error and "panicked" not in asm_error, asm_error
        assert "worker_allocated_after=0 arena_bytes_after=0" in asm_error, asm_error
        print("PASS native global_asm, inline asm and invalid instruction diagnostic", flush=True)
        pinned_after_fail = call_tool(client, "vm_exec", action="pinned")
        assert f"build_id={good_id}:" in pinned_after_fail, pinned_after_fail
        stale = post_json(client, "/worker/start", current, expected=422)
        assert "stale build_id" in stale["error"], stale
        pinned = {"build_id": good_id, "artifact": "app.elf"}
        assert run_artifact(pinned, toolchain=compiler_only) == {"bin/rustc": files["bin/rustc"]}
        assert run_artifact(pinned) == {}
        print("PASS current and pinned workers, stale selector rejection and fresh grants", flush=True)
        print("PASS vm_exec(backend=native) diagnostics + pin preserved", flush=True)

        # 8. Mid-build cancellation leaves zero leaked worker allocations.
        started = call_tool(
            client,
            "vm_exec",
            action="start",
            backend="native_process",
            inputs="src/app.rs",
            cmd="build",
        )
        cancel_id = extract_build_id(started)
        time.sleep(0.08)
        cancelled = call_tool(client, "vm_exec", action="cancel", build_id=cancel_id)
        assert "cancelled" in cancelled or "exit_status=0" in cancelled, cancelled
        vm_st = get_json(client, "/vm/status")
        assert vm_st["vm_arena_used_bytes"] == 0, vm_st
        print(f"PASS vm_exec(backend=native) start+cancel: {cancelled.splitlines()[0]}", flush=True)

        # 9. Full interactive Ring-3 sandbox rust_app compiled natively & saved to ESP!
        t0 = time.monotonic()
        app_res = call_tool(
            client,
            "rust_app",
            action="build",
            name="NativeTimer",
            backend="native_process",
            source=TIMER_SOURCE,
        )
        dt = time.monotonic() - t0
        assert not app_res.startswith("error:"), app_res
        app_info = json.loads(app_res)
        assert app_info["name"] == "NativeTimer" and not app_info["fault"], app_info
        assert not app_info["running"] and app_info["ms"] == 0, app_info

        started_app = json.loads(
            call_tool(client, "rust_app", action="press", name="NativeTimer", button="Start")
        )
        assert started_app["running"] and not started_app["fault"], started_app
        time.sleep(0.2)
        paused_app = json.loads(
            call_tool(client, "rust_app", action="press", name="NativeTimer", button="Pause")
        )
        assert not paused_app["running"] and paused_app["ms"] > 0 and not paused_app["fault"], (
            paused_app
        )

        saved_app = json.loads(call_tool(client, "rust_app", action="save", name="NativeTimer"))
        assert saved_app["saved"] and not saved_app["fault"], saved_app
        saved_state["build_id"] = saved_app["build_id"]
        saved_state["ms"] = saved_app["ms"]
        print(
            f"PASS rust_app(backend=native) build+run+save ({dt:.2f}s): "
            f"build_id={saved_app['build_id']} ms={saved_app['ms']}",
            flush=True,
        )

        # Malformed upgrade must fail without corrupting the saved native app.
        bad_upgrade = call_tool(
            client,
            "rust_app",
            action="append",
            name="NativeTimer",
            backend="native_process",
            source="Bad: missing_symbol();",
        )
        assert bad_upgrade.startswith("error:"), bad_upgrade
        after_bad = json.loads(call_tool(client, "rust_app", action="query", name="NativeTimer"))
        assert after_bad["build_id"] == saved_state["build_id"] and after_bad["saved"], after_bad
        print("PASS rust_app(backend=native) bad upgrade rejected, saved app intact", flush=True)

    probe(tmp, esp, volumes=(disk,), virtual_clock=True, memory_mib=4096, exercise=check_boot1)

    # Boot 2: Reboot from the SAME ESP with ZERO Linux disk AND ZERO toolchain volume attached!
    def check_boot2(port: int):
        client = CranosClient("127.0.0.1", port)
        backends = call_tool(client, "vm_exec", action="backends")
        assert "native_process(not_installed)" in backends, backends
        restored = json.loads(call_tool(client, "rust_app", action="query", name="NativeTimer"))
        assert restored["saved"] and not restored["fault"], restored
        assert restored["build_id"] == saved_state["build_id"], restored
        assert restored["ms"] == saved_state["ms"], restored

        opened = json.loads(call_tool(client, "rust_app", action="open", name="NativeTimer"))
        assert opened["surface"] and not opened["fault"], opened
        running = json.loads(
            call_tool(client, "rust_app", action="press", name="NativeTimer", button="Start")
        )
        assert running["running"] and not running["fault"], running
        time.sleep(0.15)
        paused = json.loads(
            call_tool(client, "rust_app", action="press", name="NativeTimer", button="Pause")
        )
        assert not paused["running"] and paused["ms"] > saved_state["ms"], paused
        print(
            f"PASS Boot 2 persistence (zero Linux, zero toolchain disk): "
            f"restored NativeTimer build_id={paused['build_id']} ms={saved_state['ms']}->{paused['ms']}",
            flush=True,
        )

    probe(tmp, esp, volumes=(), virtual_clock=True, memory_mib=2048, exercise=check_boot2)
    print("ALL STAGE 2B NATIVE COMPILER + LINKER + REBOOT PERSISTENCE CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--efi", required=True, type=Path)
    ap.add_argument("--volume", required=True, type=Path)
    ap.add_argument("--pin", required=True)
    ap.add_argument("--smoke", type=Path)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        run(Path(directory), args)
