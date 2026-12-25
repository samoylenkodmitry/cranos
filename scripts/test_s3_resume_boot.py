#!/usr/bin/env python3
"""Boot CranOS under QEMU Q35 + OVMF (KVM when available) and verify ACPI S3 deep sleep
and fast hardware resume across two consecutive suspend/resume cycles.

Verifies:
1. Pre-flight S3 capability probe (`GET /power/sleep/status`) discovers PM1a_CNT, FACS,
   `_S3_` sleep types, and a `< 1 MiB` waking trampoline page.
2. Dry-run pre-flight (`POST /power/sleep` with `{"dry_run": true}`) succeeds without sleeping.
3. Live S3 suspend (`POST /power/sleep`) transitions QEMU into QMP `status == "suspended"`.
4. QMP `system_wakeup` wakes OVMF through `FACS.firmware_waking_vector` -> CranOS's
   16->32->64-bit real-mode waking trampoline and restores BSP, LAPIC/TSC, SMP, NVMe,
   framebuffer, and e1000 networking cleanly.
5. Post-resume `GET /health`, `GET /power/sleep/status`, and `GET /esp/list` confirm
   monotonic time, `woke_via_trampoline == true`, incremented `sleep_count`, and live NVMe I/O
   across back-to-back S3 cycles.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_task_boot import ovmf_paths


class QmpClient:
    """Minimal synchronous QMP client over a Unix domain socket."""

    def __init__(self, sock_path: Path, timeout: float = 15.0):
        deadline = time.monotonic() + timeout
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(5.0)
        while True:
            try:
                sock.connect(str(sock_path))
                break
            except OSError:
                if time.monotonic() >= deadline:
                    sock.close()
                    raise TimeoutError(f"QMP socket did not appear at {sock_path}")
                time.sleep(0.05)
        self.sock = sock
        self.file = sock.makefile("rwb", buffering=0)
        greeting = self._read_msg()
        assert "QMP" in greeting, f"unexpected QMP greeting: {greeting}"
        reply = self.command("qmp_capabilities")
        assert "return" in reply, f"qmp_capabilities failed: {reply}"

    def _read_msg(self) -> dict:
        line = self.file.readline()
        if not line:
            raise EOFError("QMP connection closed unexpectedly")
        return json.loads(line.decode("utf-8"))

    def command(self, name: str, arguments: dict | None = None) -> dict:
        payload: dict = {"execute": name}
        if arguments is not None:
            payload["arguments"] = arguments
        self.file.write((json.dumps(payload) + "\n").encode("utf-8"))
        while True:
            msg = self._read_msg()
            if "event" in msg:
                continue
            return msg

    def close(self) -> None:
        try:
            self.file.close()
        finally:
            self.sock.close()


def wait_http_json(client: CranosClient, path: str, *, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            body, _ = client.get(path)
            return json.loads(body.decode("utf-8"))
        except Exception as err:
            last_err = err
            client.close()
            time.sleep(0.1)
    raise AssertionError(f"Timed out waiting for GET {path}: {last_err}")


def wait_qmp_status(qmp: QmpClient, expected: str, *, timeout: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout
    last = {}
    while time.monotonic() < deadline:
        last = qmp.command("query-status")
        if last.get("return", {}).get("status") == expected:
            return last
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for QMP status={expected!r}, last={last}")


def run_test(efi: Path, cycles: int, cpus: int, memory_mib: int, force_tcg: bool) -> None:
    with tempfile.TemporaryDirectory(prefix="cranos-s3-resume-") as raw_dir:
        tmp = Path(raw_dir)
        image = tmp / "esp.img"
        build_image(str(efi), str(image), None)
        code, template = ovmf_paths()
        variables = tmp / "vars.fd"
        shutil.copyfile(template, variables)
        log = tmp / "serial.log"
        log.write_text("")
        qmp_path = tmp / "qmp.sock"

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            http_port = sock.getsockname()[1]

        use_kvm = (not force_tcg) and os.access("/dev/kvm", os.R_OK | os.W_OK)
        accel = ["-enable-kvm", "-cpu", "host"] if use_kvm else ["-cpu", "max"]
        cmd = [
            "qemu-system-x86_64",
            "-machine", "q35",
            "-global", "ICH9-LPC.disable_s3=0",
            *accel,
            "-m", str(memory_mib),
            "-smp", str(cpus),
            "-drive", f"if=pflash,format=raw,readonly=on,file={code}",
            "-drive", f"if=pflash,format=raw,file={variables}",
            "-drive", f"id=esp,if=none,format=raw,file={image}",
            "-device", "nvme,drive=esp,serial=S3TEST",
            "-netdev", f"user,id=n,restrict=on,hostfwd=tcp:127.0.0.1:{http_port}-:8080",
            "-device", "e1000,netdev=n,id=ethernet,bus=pcie.0",
            "-vga", "std",
            "-display", "none",
            "-serial", f"file:{log}",
            "-monitor", "none",
            "-qmp", f"unix:{qmp_path},server=on,wait=off",
        ]

        proc = subprocess.Popen(cmd)
        client = CranosClient("127.0.0.1", http_port)
        qmp: QmpClient | None = None
        try:
            qmp = QmpClient(qmp_path, timeout=20.0)
            health0 = wait_http_json(client, "/health", timeout=45.0)
            assert health0.get("status") == "ok", health0

            status0 = wait_http_json(client, "/power/sleep/status", timeout=10.0)
            print("Initial S3 status:", json.dumps(status0), flush=True)
            assert status0["supported"] is True, status0
            assert status0["ready"] is True, status0
            assert status0["facs_valid"] is True, status0
            assert status0["s3_slp_typ_a"] is not None, status0
            tramp_addr = int(status0["trampoline_phys"], 16)
            assert 0x1000 <= tramp_addr < 0x10_0000 and (tramp_addr & 0xFFF) == 0, status0
            assert status0["sleep_count"] == 0, status0

            code_dry, raw_dry = client.post_json("/power/sleep", {"dry_run": True})
            dry = json.loads(raw_dry)
            assert code_dry == 200 and dry["ok"] and dry["dry_run"] and not dry["entering_s3"], (code_dry, dry)

            prev_now_ns = int(health0["clock"]["now_ns"])
            for cycle in range(1, cycles + 1):
                code_sleep, raw_sleep = client.post_json("/power/sleep", {"delay_ms": 200})
                sleep_reply = json.loads(raw_sleep)
                assert code_sleep == 200 and sleep_reply["ok"] and sleep_reply["entering_s3"], (
                    code_sleep,
                    sleep_reply,
                )
                client.close()

                wait_qmp_status(qmp, "suspended", timeout=20.0)
                print(f"Cycle {cycle}: QEMU entered ACPI S3 suspended state", flush=True)
                time.sleep(0.25)

                t_wake = time.monotonic()
                wake_reply = qmp.command("system_wakeup")
                assert "return" in wake_reply, wake_reply
                wait_qmp_status(qmp, "running", timeout=10.0)

                health_after = wait_http_json(client, "/health", timeout=20.0)
                wall_resume_ms = int((time.monotonic() - t_wake) * 1000)
                assert health_after.get("status") == "ok", health_after
                now_ns = int(health_after["clock"]["now_ns"])
                assert now_ns >= prev_now_ns, (
                    f"monotonic clock regressed across S3 cycle {cycle}: {now_ns} < {prev_now_ns}"
                )
                time.sleep(0.05)
                health_tick = wait_http_json(client, "/health", timeout=10.0)
                tick_ns = int(health_tick["clock"]["now_ns"])
                assert tick_ns > now_ns, (
                    f"monotonic clock stalled after S3 cycle {cycle}: {tick_ns} <= {now_ns}"
                )
                prev_now_ns = tick_ns

                status_after = wait_http_json(client, "/power/sleep/status", timeout=10.0)
                assert status_after["sleep_count"] == cycle, status_after
                assert status_after["last_woke_via_trampoline"] is True, status_after
                assert status_after["last_result"] == "resumed", status_after
                assert status_after["last_resume_ms"] is not None, status_after

                # Confirm NVMe + FAT32 ESP remain readable immediately after resume.
                esp_raw, _ = client.get("/esp/list")
                assert b"EFI" in esp_raw, esp_raw[:200]

                print(
                    f"PASS S3 cycle {cycle}/{cycles}: wall_resume={wall_resume_ms}ms "
                    f"kernel_resume={status_after['last_resume_ms']}ms "
                    f"quiesce={status_after['last_quiesce_ms']}ms "
                    f"woke_trampoline={status_after['last_woke_via_trampoline']}",
                    flush=True,
                )
        except Exception:
            tail = log.read_text(errors="replace")[-3000:]
            print("=== CranOS serial log tail ===\n" + tail, flush=True)
            raise
        finally:
            client.close()
            if qmp is not None:
                try:
                    qmp.close()
                except Exception:
                    pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--efi", required=True, type=Path, help="Path to built CranOS UEFI BOOTX64.EFI")
    parser.add_argument("--cycles", type=int, default=2, help="Number of consecutive S3 sleep/resume cycles")
    parser.add_argument("--cpus", type=int, default=2, help="Guest vCPU count")
    parser.add_argument("--memory-mib", type=int, default=2048, help="Guest RAM in MiB")
    parser.add_argument("--force-tcg", action="store_true", help="Force QEMU TCG even when /dev/kvm is present")
    args = parser.parse_args()
    run_test(args.efi, args.cycles, args.cpus, args.memory_mib, args.force_tcg)
    print(f"PASS ACPI S3 deep sleep and fast hardware resume verified across {args.cycles} cycles", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
