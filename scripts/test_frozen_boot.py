#!/usr/bin/env python3
"""Run the frozen cranos-boot-info digest example without a Linux builder disk."""
import argparse
import hashlib
from pathlib import Path
import re
import shutil
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_native_compiler_boot import ROOT, call_tool, extract_build_id, wait_scan
from test_task_boot import probe
from test_worker_boot import NETWORK, get_json, post_json


def run(tmp, args):
    esp = tmp / "esp.img"
    compiler = tmp / "compiler.img"
    source = tmp / "source.img"
    shutil.copyfile(args.compiler, compiler)
    shutil.copyfile(args.source, source)
    build_image(str(args.efi), str(esp), None, net_cfg=NETWORK)
    command = "build --frozen " + args.pin

    def boot(port):
        client = CranosClient("127.0.0.1", port)
        scan = post_json(client, ROOT + "/verify", {"sha256": args.compiler_pin})
        status = wait_scan(client, scan["id"])
        assert status["state"] == "verified", status

        def build(cmd=command, action="run", **extra):
            return call_tool(client, "vm_exec", action=action, backend="native_process", cmd=cmd, **extra)

        missing = build("build --frozen " + "0" * 64)
        assert "pinned frozen source volume not found" in missing, missing
        call_tool(client, "write_file", path="/ram/src/main.rs", content="compile_error!(\"ambient\");")
        mixed = build(inputs="src/main.rs")
        assert "no RAM inputs" in mixed, mixed

        hashes = set()
        for n in range(3):
            t = time.monotonic()
            result = build(command + " --exec" if n else command)
            assert "exit_status=0" in result and "worker_allocated_after=0 arena_bytes_after=0" in result, result
            assert f"frozen={args.pin}" in result and f"toolchain={args.compiler_pin} units=3" in result, result
            if n:
                expect = hashlib.sha256(b"").hexdigest()
                assert f"CRANOS_LD_EXEC rc=0 fault=0 stdout={expect}" in result, result
            else:
                assert "CRANOS_LD_EXEC" not in result, result
            match = re.search(r"app\.elf .*sha256=([0-9a-f]{64})", result)
            assert match, result
            hashes.add(match[1])
            print(f"build {n+1} in {time.monotonic()-t:.2f}s {result}", flush=True)
        assert len(hashes) == 1, hashes
        ident = extract_build_id(result)
        call_tool(client, "vm_exec", action="pin", build_id=ident)
        job = extract_build_id(build(action="start"))
        time.sleep(.1)
        cancel = call_tool(client, "vm_exec", action="cancel", build_id=job)
        assert "cancelled" in cancel, cancel
        assert get_json(client, "/worker/stats")["allocated_bytes"] == 0
        assert f"build_id={ident}:" in call_tool(client, "vm_exec", action="pinned")
        print("PASS frozen build repeatability, input isolation, cancellation and pin retention", flush=True)

    probe(tmp, esp, volumes=(compiler, source), virtual_clock=True, memory_mib=4096, exercise=boot)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--efi", required=True, type=Path)
    ap.add_argument("--compiler", required=True, type=Path)
    ap.add_argument("--compiler-pin", required=True)
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--pin", required=True)
    with tempfile.TemporaryDirectory() as directory:
        run(Path(directory), ap.parse_args())
