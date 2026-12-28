#!/usr/bin/env python3
"""Boot-level KVM gate for standalone Ring-3 shader compiler isolation and fault/timeout recovery.

Boots CranOS in QEMU/KVM and verifies without needing any Linux guest boot:
1. `GET /gpu/compiler/status` reports `backend == "ring3_nak"`, `linux_guest_boots == 0`,
   and `ring3_allocated_bytes == 0`.
2. `POST /gpu/compiler/selftest` executes all 6 isolated Ring-3 probes (`ud2` #UD vector 6,
   null-deref #PF vector 14, infinite-loop LAPIC preemption timeout vector 0x40, path-escape
   `SYS_OPEN("../etc/passwd")` denial, `SYS_DRV_OP` `-EACCES` denial, and `SYS_SPAWN_WAIT`
   `-ELOOP` denial) with `zero_leaked_pages == true` and `zero_guest_boots == true`.
3. Post-selftest `GET /gpu/compiler/status` confirms `linux_guest_boots == 0` and
   `ring3_allocated_bytes == 0`.
"""
from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from make_usb_image import build_image
from test_task_boot import ovmf_paths

NET_CFG = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def http_json(port: int, method: str, path: str, body: str = "", timeout: float = 20.0) -> tuple[int, dict]:
    data = body.encode("utf-8") if method == "POST" else None
    headers = {"Content-Type": "application/json"} if method == "POST" else {}
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            return err.code, json.loads(raw)
        except Exception:
            return err.code, {"raw": raw}


def wait_ready(port: int, log: Path, timeout: float = 90.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            code, data = http_json(port, "GET", "/gpu/compiler/status", timeout=2.0)
            if code == 200 and data.get("ok") is True:
                return
        except Exception:
            pass
        time.sleep(0.25)
    tail = "\n".join(log.read_text(errors="replace").splitlines()[-40:]) if log.exists() else ""
    raise TimeoutError(f"CranOS API not ready on port {port} within {timeout}s\n{tail}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, required=True)
    parser.add_argument("--cpus", type=int, default=2)
    parser.add_argument("--memory-mib", type=int, default=2048)
    args = parser.parse_args()

    ovmf_code, ovmf_vars_src = ovmf_paths()
    port = free_port()
    with tempfile.TemporaryDirectory(prefix="cranos-ring3-compiler-") as td:
        tmp = Path(td)
        esp = tmp / "esp.img"
        ovmf_vars = tmp / "OVMF_VARS.fd"
        ovmf_vars.write_bytes(Path(ovmf_vars_src).read_bytes())
        build_image(str(args.efi), str(esp), None, net_cfg=NET_CFG)
        log = tmp / "serial.log"
        cmd = [
            "qemu-system-x86_64",
            "-machine", "q35",
            "-accel", "kvm",
            "-cpu", "host",
            "-smp", str(args.cpus),
            "-m", str(args.memory_mib),
            "-display", "none",
            "-no-reboot",
            "-serial", f"file:{log}",
            "-drive", f"if=pflash,format=raw,readonly=on,file={ovmf_code}",
            "-drive", f"if=pflash,format=raw,file={ovmf_vars}",
            "-drive", f"file={esp},format=raw,if=none,id=esp",
            "-device", "nvme,drive=esp,serial=esp0",
            "-netdev", f"user,id=n0,hostfwd=tcp:127.0.0.1:{port}-:8080",
            "-device", "e1000,netdev=n0",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            wait_ready(port, log)

            code, st0 = http_json(port, "GET", "/gpu/compiler/status")
            assert code == 200 and st0.get("ok") is True, (code, st0)
            assert st0["backend"] == "ring3_nak", st0
            assert int(st0["linux_guest_boots"]) == 0, st0
            assert int(st0["ring3_allocated_bytes"]) == 0, st0

            code, stest = http_json(port, "POST", "/gpu/compiler/selftest", "", timeout=30.0)
            assert code == 200 and stest.get("ok") is True, (code, stest)
            assert int(stest["probes_passed"]) == 6 and int(stest["probes_total"]) == 6, stest
            assert int(stest["ud2_vector"]) == 6, stest
            assert int(stest["pf_vector"]) == 14, stest
            assert int(stest["timeout_vector"]) == 0x40, stest
            assert stest["path_escape_denied"] is True, stest
            assert stest["drv_op_denied"] is True, stest
            assert stest["spawn_denied"] is True, stest
            assert stest["zero_leaked_pages"] is True, stest
            assert stest["zero_guest_boots"] is True, stest

            code, st1 = http_json(port, "GET", "/gpu/compiler/status")
            assert code == 200 and st1.get("ok") is True, (code, st1)
            assert int(st1["linux_guest_boots"]) == 0, st1
            assert int(st1["ring3_allocated_bytes"]) == 0, st1

            print(
                f"RING3_SHADER_COMPILER_BOOT_PASS probes={stest['probes_passed']}/{stest['probes_total']} "
                f"ud2={stest['ud2_vector']} pf={stest['pf_vector']} timeout={stest['timeout_vector']} "
                f"leaked_bytes={int(st1['ring3_allocated_bytes'])} guest_boots={int(st1['linux_guest_boots'])}",
                flush=True,
            )
        except Exception:
            if log.exists():
                print("=== CRANOS SERIAL TAIL ===", file=sys.stderr, flush=True)
                print("\n".join(log.read_text(errors="replace").splitlines()[-50:]), file=sys.stderr, flush=True)
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    main()
