#!/usr/bin/env python3
"""Exercise vm_exec on an idle CranOS test machine with the AMD SVM builder.

The test replaces the transient build selection. All sources and outputs stay
in the guest workspace. It does not install modules or change boot slots.
"""
import argparse
import json
import re
import time

from cranos_ctl import CranosClient


BUILD = """set -e
cat > probe.rs <<'RS'
#![no_std]
#[unsafe(no_mangle)]
pub extern "C" fn _start(a: u64, b: u64) -> u64 { a * 6 + b }
#[unsafe(no_mangle)]
pub extern "C" fn other(a: u64, b: u64) -> u64 { a + b }
RS
rustc --edition 2024 --crate-type lib --emit=obj -C panic=abort -C opt-level=2 \
    --sysroot /mnt/rust probe.rs -o probe.o
ld -T /mnt/scripts/sandbox.ld -nostdlib -static -o out/probe.elf probe.o
"""


def check(client: CranosClient, max_startup_ms=None):
    def status():
        return json.loads(client.get("/vm/status")[0])

    def tool(name, **args):
        code, body = client.post_json("/tool", {"name": name, "args": args}, timeout=180)
        assert code == 200, (code, body)
        result = json.loads(body)["result"]
        print(name, args["action"], result.strip(), flush=True)
        return result

    def build(cmd, action="run"):
        return tool("vm_exec", action=action, inputs="", cmd=cmd)

    def launch(**selector):
        return tool("sandbox_elf", action="run_last", a0=6, a1=6, **selector)

    def released(report):
        assert "arena_bytes_after=0" in report, report
        assert status()["vm_arena_used_bytes"] == 0

    def successful(report):
        released(report)
        match = re.match(r"build_id=(\d+) exit_status=0 ", report)
        assert match and re.search(r"probe\.elf .*kind=elf.*sha256=[0-9a-f]{64}\b", report), report
        return int(match[1])

    initial = status()
    assert initial["ready_for_vmrun"] and initial["vm_arena_used_bytes"] == 0, initial
    model = json.loads(client.get("/health")[0])["model"]
    # A long guest command gives the host time to serve requests between VM exits.
    ticket = build(BUILD + "while (( SECONDS < 30 )); do :; done", action="start")
    match = re.fullmatch(r"build_id=(\d+) queued", ticket)
    assert match, ticket
    job = int(match[1])
    try:
        # The builder can answer requests during image I/O, before it owns
        # any guest RAM. Wait for a guest so cancellation exercises teardown.
        deadline = time.monotonic() + 30
        while status()["vm_arena_used_bytes"] == 0:
            running = tool("vm_exec", action="status", build_id=job)
            assert "running polls=" in running, running
            assert time.monotonic() < deadline, "compiler guest did not start"
            time.sleep(0.02)
        running = tool("vm_exec", action="status", build_id=job)
        poll = re.search(r"running polls=[1-9]\d* longest_us=(\d+)", running)
        assert poll, running
        if max_startup_ms is not None:
            assert int(poll[1]) <= max_startup_ms * 1000, running
        assert build("true", action="start") == "error: builder busy"
    finally:
        start = time.monotonic()
        cancelled = tool("vm_exec", action="cancel", build_id=job)
        print(f"Cancel round trip {(time.monotonic() - start) * 1000:.1f} ms")
    assert f"build_id={job} cancelled" in cancelled
    released(cancelled)

    first = successful(build(BUILD))
    assert first > job
    assert json.loads(launch())["rax"] == 42

    # Leave a valid partial ELF before a real rustc error. Neither this file
    # nor the preceding build may be available after the failure.
    failed = build(BUILD + "echo 'fn broken(' > bad.rs\nrustc --crate-type lib bad.rs")
    released(failed)
    assert failed.startswith("error:") and "exit_status=1 " in failed and "bad.rs" in failed
    assert launch().startswith("error: no matching")
    assert launch(build_id=first, artifact="probe.elf") == "error: stale build_id"

    retry = successful(build(BUILD + "ld -T /mnt/scripts/sandbox.ld -e other "
                             "-nostdlib -static -o out/other.elf probe.o"))
    assert retry > first
    assert launch().startswith("error: ambiguous")
    for name, expected in [("probe.elf", 42), ("other.elf", 12)]:
        result = json.loads(launch(build_id=retry, artifact=name))
        assert result["artifact"] == name and result["rax"] == expected

    # Deliberately pin the known-good multi-output build; it must stay launchable
    # by explicit build_id (including from CranScript) after a log-only build,
    # while implicit default launch still fails.
    assert tool("vm_exec", action="pin", build_id=retry) == f"build_id={retry} pinned outputs=2"
    try:
        empty = build("echo log-only")
        released(empty)
        assert "exit_status=0 " in empty and "log-only" in empty
        assert launch().startswith("error: no matching")
        assert json.loads(launch(build_id=retry, artifact="probe.elf"))["rax"] == 42
        code, body = client.post_json(
            "/script",
            {"code": f"return elf_run_build({retry}, 'other.elf', 6, 6);"},
            timeout=30,
        )
        assert code == 200 and json.loads(body)["return"] == "12", (code, body)
    finally:
        assert tool("vm_exec", action="unpin", build_id=retry) == f"build_id={retry} unpinned"
    assert launch(build_id=retry, artifact="probe.elf") == "error: stale build_id"
    assert json.loads(client.get("/health")[0])["model"] == model
    print("PASS live compiler cancellation, failed output rejection, pinning and named retry")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", help="CranOS test node")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--max-startup-ms", type=float, help="Limit the longest observed startup poll")
    args = parser.parse_args()
    check(CranosClient(args.host, args.port), args.max_startup_ms)
