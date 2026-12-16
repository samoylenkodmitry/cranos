#!/usr/bin/env python3
"""Verify a pinned sysroot on disposable NVMe and run a worker linked against it."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import struct
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_task_boot import probe
from test_worker_boot import NETWORK, get_json, post_json, wait_worker

ROOT = "/build/toolchain"


def wait_scan(client, ident):
    end = time.monotonic() + 120
    while time.monotonic() < end:
        status = get_json(client, f"{ROOT}/status?id={ident}")
        assert status["id"] == ident, status
        if status["state"] != "running":
            return status
        time.sleep(0.04)
    raise AssertionError("scan timeout")


def run(tmp, args):
    esp = tmp / "esp.img"
    disk = tmp / "sysroot.img"
    shutil.copyfile(args.volume, disk)
    with disk.open("rb") as f:
        header = f.read(4096)
        manifest = f.read(struct.unpack_from("<I", header, 8)[0])
    assert hashlib.sha256(manifest).hexdigest() == args.pin
    lines = manifest.decode("ascii").splitlines()
    commit = lines[1].split("=")[1]
    files = {row.split()[2]: int(row.split()[1]) for row in lines[4:]}
    payload_bytes = sum(files.values())
    [archive] = [key for key in files if "/libcore-" in key and key.endswith(".rlib")]
    metadata = archive.removesuffix(".rlib") + ".rmeta"
    assert files[metadata] > 16 * 1024 * 1024
    grant = {"sha256": args.pin, "commit": commit, "files": [archive, metadata]}
    request = {"elf": "PROBE.ELF", "args": ["probe", archive, metadata], "toolchain": grant}
    build_image(str(args.efi), str(esp), None, net_cfg=NETWORK,
                extra_esp_files=[("PROBE.ELF", str(args.worker))])

    def start(client, sha=args.pin, revision=commit):
        return post_json(client, f"{ROOT}/verify", {"sha256": sha, "commit": revision})["id"]

    def check(port):
        client = CranosClient("127.0.0.1", port)
        post_json(client, f"{ROOT}/verify", {"sha256": "short"}, 422)
        missing = wait_scan(client, start(client, sha="0" * 64))
        assert "not found" in missing["error"], missing
        mismatch = wait_scan(client, start(client, revision="0" * 40))
        assert "incompatible rustc" in mismatch["error"], mismatch
        job = start(client)
        post_json(client, f"{ROOT}/verify", {"sha256": args.pin}, 422)
        rejected = post_json(client, f"{ROOT}/cancel?id={job - 1}", {}, 422)
        assert "unknown" in rejected["error"]
        assert post_json(client, f"{ROOT}/cancel?id={job}", {})["state"] == "cancelled"
        job = start(client)
        post_json(client, "/worker/start", {"toolchain": {}}, 422)
        for invalid, reason in [({"commit": "0" * 40}, "incompatible rustc"),
                                ({"files": ["../app.ld"]}, "unknown toolchain input"),
                                ({"files": [archive, archive]}, "duplicate toolchain input")]:
            failed = post_json(client, "/worker/start", dict(request, toolchain=dict(grant, **invalid)))
            result = wait_worker(client, failed["id"], timeout_s=120, expect_ok=False)
            assert reason in result["error"] and result["allocated_bytes"] == 0, result
        failed = post_json(client, "/worker/start", dict(request, elf="bin/ld", toolchain=dict(grant, files=[archive])))
        missing = wait_worker(client, failed["id"], timeout_s=120, expect_ok=False)
        assert "executable grant" in missing["error"] and missing["allocated_bytes"] == 0, missing
        worker = post_json(client, "/worker/start", request)
        cancelled = post_json(client, "/worker/cancel", {"id": worker["id"]})
        assert cancelled["cancelled"] and cancelled["allocated_bytes"] == 0, cancelled
        limited = post_json(client, "/worker/start", dict(request, memory_limit=16 << 20))
        denied = wait_worker(client, limited["id"], timeout_s=120)
        assert denied["exit_code"] == 5 and denied["allocated_bytes"] == 0, denied
        worker = post_json(client, "/worker/start", request)
        finished = wait_worker(client, worker["id"], timeout_s=120)
        assert finished["exit_code"] == 23 and "read-only archive" in finished["stdout"], finished
        assert f"metadata read {files[metadata]} " in finished["stdout"], finished
        assert finished["peak_bytes"] > files[metadata], finished
        assert dict(finished["workspace_files"]) == {archive: files[archive], metadata: files[metadata]}
        print("PASS scoped worker inputs", finished["stdout"].strip(), flush=True)
        assert finished["allocated_bytes"] == 0
        status = wait_scan(client, job)
        assert status["state"] == "verified", status
        result = status["result"]
        assert result["verified_bytes"] == payload_bytes and result["files"] == len(lines) - 4
        assert result["commit"] == commit and result["target"] == "x86_64-unknown-cranos"
        print("PASS pin and compiler checks, cancellation, re-entry and hosted worker", result, flush=True)
        if args.link_and_run:
            [builtins] = [k for k in files if "/libcompiler_builtins-" in k and k.endswith(".rlib")]
            inputs = [args.link_and_run, archive, builtins]
            command = ["cranos-ld", "--layout", "standalone", "--exec", "-o", "out/app.elf", *inputs]
            linker = post_json(client, "/worker/start", {
                "elf": "bin/ld", "args": command,
                "toolchain": dict(grant, files=["bin/ld", *inputs]),
            })
            linked = wait_worker(client, linker["id"], timeout_s=120)
            assert linked["exit_code"] == 0 and linked["allocated_bytes"] == 0, linked
            assert dict(linked["workspace_files"])["out/app.elf"] > 0
            assert "CRANOS_LD_OK" in linked["stdout"] and args.expect in linked["stdout"], linked
            print("PASS native linker and child", linked["stdout"].strip(), flush=True)

    probe(tmp, esp, volumes=(disk,), virtual_clock=True, exercise=check)
    clone = tmp / "clone.img"
    shutil.copyfile(disk, clone)

    def reject(port, reason):
        client = CranosClient("127.0.0.1", port)
        status = wait_scan(client, start(client))
        assert status["state"] == "failed" and reason in status["error"], status
        print("PASS", status["error"], flush=True)
        worker = post_json(client, "/worker/start", request)
        result = wait_worker(client, worker["id"], timeout_s=120, expect_ok=False)
        assert reason in result["error"] and result["allocated_bytes"] == 0, result

    probe(tmp, esp, volumes=(disk, clone), virtual_clock=True,
          exercise=lambda port: reject(port, "ambiguous"))
    with disk.open("r+b") as f:
        # Change one payload byte after a successful boot. The pin remains intact.
        pos = 4096 + ((len(manifest) + 4095) // 4096) * 4096
        for name, size in files.items():
            if name == metadata:
                break
            pos += (size + 4095) // 4096 * 4096
        pos += files[metadata] - 1
        f.seek(pos)
        byte = f.read(1)[0]
        f.seek(pos)
        f.write(bytes([byte ^ 1]))
        f.flush()
        os.fsync(f.fileno())
    probe(tmp, esp, volumes=(disk,), virtual_clock=True,
          exercise=lambda port: reject(port, "file digest mismatch"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--efi", "--volume", "--worker"):
        parser.add_argument(flag, type=Path, required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--link-and-run", help="manifest object path for an optional native bin/ld test")
    parser.add_argument("--expect", help="expected child output for the native linker test")
    args = parser.parse_args()
    if bool(args.link_and_run) != bool(args.expect):
        parser.error("--link-and-run and --expect must be used together")
    with tempfile.TemporaryDirectory() as directory:
        run(Path(directory), args)
