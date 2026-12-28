#!/usr/bin/env python3
"""Boot CranOS under QEMU Q35 + OVMF (KVM when available) and verify ACPI S3 deep sleep
and fast hardware resume across desktop menu, Control Center, and HTTP triggers.

Verifies:
1. Pre-flight S3 capability probe (`GET /power/sleep/status`) discovers PM1a_CNT, FACS,
   `_S3_` sleep types, and a `< 1 MiB` waking trampoline page.
2. Dry-run pre-flight (`POST /power/sleep` with `{"dry_run": true}`) succeeds without sleeping.
3. Live S3 suspend via real desktop pointer clicks (`bar:system` -> `menu:sleep`,
   `bar:control` -> `control:sleep`) and HTTP (`POST /power/sleep`) transitions QEMU into
   QMP `status == "suspended"`.
4. QMP `system_wakeup` wakes OVMF through `FACS.firmware_waking_vector` -> CranOS's
   16->32->64-bit real-mode waking trampoline and restores BSP, LAPIC/TSC, SMP, PCI BARs,
   NVMe, framebuffer, VGA display output, and e1000 networking cleanly.
5. Post-resume checks confirm monotonic time, `woke_via_trampoline == true`, incremented
   `sleep_count`, closed popovers, live NVMe I/O, password-protected wake-lock (`lock:sleep`),
   and fail-closed desktop toast refusal when ACPI `_S3_` is disabled (`disable_s3=1`).
"""
import argparse
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import struct
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_lock_boot import KEYS, PASSWORD, key_file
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


def wait_http_json(
    client: CranosClient,
    path: str,
    *,
    timeout: float = 30.0,
    probe_timeout: float = 0.5,
) -> dict:
    deadline = time.monotonic() + timeout
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            body, _ = client.get(path, timeout=probe_timeout)
            return json.loads(body.decode("utf-8"))
        except Exception as err:
            last_err = err
            client.close()
            time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for GET {path}: {last_err}")


def qmp_screendump_pixels(qmp: QmpClient, path: Path) -> bytes:
    """Capture QEMU's live emulated VGA/GOP display output via QMP screendump (PPM P6)."""
    reply = qmp.command("screendump", {"filename": str(path)})
    assert "return" in reply, reply
    data = path.read_bytes()
    idx = 0
    tokens = []
    while len(tokens) < 4:
        while idx < len(data) and data[idx] in b" \t\r\n":
            idx += 1
        start = idx
        while idx < len(data) and data[idx] not in b" \t\r\n":
            idx += 1
        tokens.append(data[start:idx].decode("ascii"))
    assert tokens[0] == "P6", f"unexpected screendump format: {tokens}"
    pixels = data[idx + 1 :]
    assert pixels and any(pixels), "QEMU VGA screendump is completely black"
    return pixels


def verify_pci_bars_mapped(qmp: QmpClient) -> None:
    """Verify QEMU PCI VGA BAR0 and SATA AHCI BAR5 remain mapped after S3 resume."""
    info = qmp.command("human-monitor-command", {"command-line": "info pci"})["return"]
    vga_idx = info.find("1234:1111")
    assert vga_idx != -1, f"missing VGA device in info pci:\n{info}"
    vga_block = info[vga_idx : vga_idx + 260]
    assert "BAR0: 32 bit prefetchable memory at 0x" in vga_block, (
        f"VGA BAR0 unmapped after S3 resume:\n{vga_block}"
    )
    sata_idx = info.find("8086:2922")
    if sata_idx != -1:
        sata_block = info[sata_idx : sata_idx + 260]
        assert "BAR5: 32 bit memory at 0x" in sata_block, (
            f"SATA AHCI BAR5 unmapped after S3 resume:\n{sata_block}"
        )


def wait_qmp_status(qmp: QmpClient, expected: str, *, timeout: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout
    last = {}
    while time.monotonic() < deadline:
        last = qmp.command("query-status")
        if last.get("return", {}).get("status") == expected:
            return last
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for QMP status={expected!r}, last={last}")


def click_control(
    client: CranosClient,
    tag: str,
    *,
    allow_sleep_drop: bool = False,
    timeout: float = 20.0,
) -> None:
    controls = wait_controls(
        client,
        lambda cs: any(
            c.get("tag") == tag and c.get("reachable") and c.get("enabled") for c in cs
        ),
        f"clickable control {tag!r}",
        timeout=timeout,
    )
    matches = [
        c for c in controls if c.get("tag") == tag and c.get("reachable") and c.get("enabled")
    ]
    assert len(matches) == 1, (tag, matches)
    target = matches[0]
    x = round(target["x"] + target["w"] / 2)
    y = round(target["y"] + target["h"] / 2)
    payload = {"type": "mouse", "action": "click", "x": x, "y": y}
    if allow_sleep_drop:
        try:
            status, body = client.post_json("/input", payload, timeout=5.0)
            assert status == 200, (tag, status, body)
        except Exception:
            pass
        finally:
            client.close()
    else:
        status, body = client.post_json("/input", payload, timeout=10.0)
        assert status == 200, (tag, status, body)
        time.sleep(0.15)


def trigger_sleep_cycle(client: CranosClient, cycle: int) -> str:
    if cycle == 1:
        click_control(client, "bar:system")
        click_control(client, "menu:sleep", allow_sleep_drop=True)
        return "menu:sleep"
    if cycle == 2:
        click_control(client, "bar:control")
        click_control(client, "control:sleep", allow_sleep_drop=True)
        return "control:sleep"
    code_sleep, raw_sleep = client.post_json("/power/sleep", {"delay_ms": 200})
    sleep_reply = json.loads(raw_sleep)
    assert code_sleep == 200 and sleep_reply["ok"] and sleep_reply["entering_s3"], (
        code_sleep,
        sleep_reply,
    )
    client.close()
    return "POST /power/sleep"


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
                trigger = trigger_sleep_cycle(client, cycle)

                wait_qmp_status(qmp, "suspended", timeout=20.0)
                print(
                    f"Cycle {cycle} ({trigger}): QEMU entered ACPI S3 suspended state",
                    flush=True,
                )
                time.sleep(0.25)

                t_wake = time.monotonic()
                wake_reply = qmp.command("system_wakeup")
                assert "return" in wake_reply, wake_reply
                wait_qmp_status(qmp, "running", timeout=10.0)

                health_after = wait_http_json(client, "/health", timeout=20.0)
                wall_resume_ms = int((time.monotonic() - t_wake) * 1000)
                assert health_after.get("status") == "ok", health_after
                assert len(health_after.get("interfaces", [])) == len(
                    health0.get("interfaces", [])
                ), (
                    f"interface count changed across S3 cycle {cycle}: "
                    f"before={health0.get('interfaces')} after={health_after.get('interfaces')}"
                )
                wifi_after = wait_http_json(client, "/wifi/status", timeout=10.0)
                assert wifi_after.get("last_error") is None, (
                    f"Wi-Fi reported stale stop error after S3 cycle {cycle}: {wifi_after}"
                )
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
                if use_kvm:
                    assert int(status_after["last_resume_ms"]) < 1000, (
                        f"KVM kernel S3 resume exceeded 1000ms budget: {status_after}"
                    )

                # Confirm PCI VGA BAR0 + SATA AHCI BAR5 were restored across S3.
                verify_pci_bars_mapped(qmp)

                # Confirm all SMP AP cores returned online after S3 resume.
                warm_st = wait_http_json(client, "/boot/warm-handoff/status", timeout=10.0)
                assert warm_st["online_cores"] == cpus, (
                    f"SMP core count mismatch after S3 cycle {cycle}: expected {cpus}, got {warm_st}"
                )

                # Confirm NVMe + FAT32 ESP remain readable immediately after resume.
                esp_raw, _ = client.get("/esp/list")
                assert b"EFI" in esp_raw, esp_raw[:200]

                # Confirm desktop compositor and real VGA display output remain alive,
                # and that the menu/control popover closed cleanly across S3.
                controls = wait_controls(
                    client,
                    lambda cs: any(c.get("tag") == "dock:launcher" for c in cs),
                    f"cycle {cycle} desktop controls",
                )
                assert controls, controls
                assert not any(
                    c.get("tag") in ("menu:sleep", "control:sleep") for c in controls
                ), f"sleep popover stayed open after S3 cycle {cycle}: {controls}"
                _ = fetch_bmp_pixels(client)
                _ = qmp_screendump_pixels(qmp, tmp / f"vga-cycle-{cycle}.ppm")

                print(
                    f"PASS S3 cycle {cycle}/{cycles} ({trigger}): wall_resume={wall_resume_ms}ms "
                    f"kernel_resume={status_after['last_resume_ms']}ms "
                    f"quiesce={status_after['last_quiesce_ms']}ms "
                    f"cores={warm_st['online_cores']} "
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


def qmp_type_text(qmp: QmpClient, text: str) -> None:
    for ch in text:
        qcode = KEYS.get(ch, ch.lower())
        keys = [{"type": "qcode", "data": qcode}]
        if ch.isupper():
            keys.insert(0, {"type": "qcode", "data": "shift"})
        reply = qmp.command("send-key", {"keys": keys, "hold-time": 30})
        assert "return" in reply, reply
        time.sleep(0.06)


def wait_controls(client: CranosClient, predicate, desc: str, *, timeout: float = 20.0) -> list[dict]:
    deadline = time.monotonic() + timeout
    last: list[dict] = []
    while time.monotonic() < deadline:
        try:
            body, _ = client.get("/desktop/controls")
            last = json.loads(body.decode("utf-8")).get("controls", [])
            if predicate(last):
                return last
        except Exception:
            client.close()
        time.sleep(0.1)
    raise AssertionError(f"Timed out waiting for {desc}; last controls={last[:8]}")


def fetch_bmp_pixels(client: CranosClient) -> bytes:
    raw, _ = client.get("/screen.bmp?scale=2", timeout=20.0)
    assert raw[:2] == b"BM" and len(raw) > 54, f"invalid BMP ({len(raw)} bytes)"
    off = struct.unpack_from("<I", raw, 10)[0]
    pixels = raw[off:]
    assert pixels and any(pixels), "screen.bmp is completely black"
    return pixels


def run_locked_test(efi: Path, cpus: int, memory_mib: int, force_tcg: bool, capture: Path | None) -> None:
    """Verify password-protected CranOS locks on S3 entry, wakes directly into the lock screen
    (including across full-screen repaint), and can sleep again from the lock screen."""
    with tempfile.TemporaryDirectory(prefix="cranos-s3-lock-") as raw_dir:
        tmp = Path(raw_dir)
        image = tmp / "esp-locked.img"
        lock_file = tmp / "LOCK.KEY"
        lock_file.write_bytes(key_file(PASSWORD))
        token = secrets.token_hex(16)
        build_image(
            str(efi),
            str(image),
            None,
            token=token,
            no_vnc=True,
            extra_esp_files=[("LOCK.KEY", str(lock_file))],
            net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3",
        )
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
            "-device", "nvme,drive=esp,serial=S3LOCK",
            "-netdev", f"user,id=n,restrict=on,hostfwd=tcp:127.0.0.1:{http_port}-:8080",
            "-device", "e1000,netdev=n,id=ethernet,bus=pcie.0",
            "-vga", "std",
            "-display", "none",
            "-serial", f"file:{log}",
            "-monitor", "none",
            "-qmp", f"unix:{qmp_path},server=on,wait=off",
        ]

        proc = subprocess.Popen(cmd)
        client = CranosClient("127.0.0.1", http_port, token=token)
        qmp: QmpClient | None = None
        try:
            qmp = QmpClient(qmp_path, timeout=20.0)
            health0 = wait_http_json(client, "/health", timeout=45.0)
            assert health0.get("status") == "ok", health0

            # Starts locked because LOCK.KEY is present; unlock via local QMP keyboard.
            wait_controls(client, lambda cs: any(c.get("tag") == "lock:password" for c in cs), "initial lock screen")
            st_init = wait_http_json(client, "/power/sleep/status", timeout=10.0)
            assert st_init["locked"] is True, st_init
            qmp_type_text(qmp, PASSWORD + "\n")
            wait_controls(client, lambda cs: any(c.get("tag") == "dock:launcher" for c in cs), "unlocked desktop")
            st_open = wait_http_json(client, "/power/sleep/status", timeout=10.0)
            assert st_open["locked"] is False, st_open
            unlocked_bmp = fetch_bmp_pixels(client)
            unlocked_vga = qmp_screendump_pixels(qmp, tmp / "vga-unlocked.ppm")

            # Dry run must not lock an unlocked desktop.
            code_dry, raw_dry = client.post_json("/power/sleep", {"dry_run": True})
            assert code_dry == 200 and json.loads(raw_dry)["ok"], (code_dry, raw_dry)
            assert wait_http_json(client, "/power/sleep/status", timeout=10.0)["locked"] is False

            # Cycle 1: sleep from unlocked desktop -> must wake locked with lock screen painted first.
            code_s1, raw_s1 = client.post_json("/power/sleep", {"delay_ms": 200})
            assert code_s1 == 200 and json.loads(raw_s1)["entering_s3"], (code_s1, raw_s1)
            client.close()
            wait_qmp_status(qmp, "suspended", timeout=20.0)
            time.sleep(0.25)
            assert "return" in qmp.command("system_wakeup")
            wait_qmp_status(qmp, "running", timeout=10.0)

            st_wake1 = wait_http_json(client, "/power/sleep/status", timeout=20.0)
            assert st_wake1["sleep_count"] == 1 and st_wake1["last_woke_via_trampoline"] is True, st_wake1
            assert st_wake1["locked"] is True, f"password-protected desktop woke unlocked: {st_wake1}"

            wake_bmp = fetch_bmp_pixels(client)
            assert wake_bmp != unlocked_bmp, "first wake screenshot still matches unlocked desktop"
            if capture is not None:
                capture.mkdir(parents=True, exist_ok=True)
                raw_bmp, _ = client.get("/screen.bmp?scale=2", timeout=20.0)
                (capture / "s3-wake-locked.bmp").write_bytes(raw_bmp)

            wake_controls = wait_controls(
                client,
                lambda cs: any(c.get("tag") == "lock:password" for c in cs),
                "post-wake lock screen controls",
            )
            assert any(
                c.get("tag") == "lock:sleep" and c.get("clickable") for c in wake_controls
            ), f"missing clickable lock:sleep on S3-capable lock screen: {wake_controls}"
            assert all(c.get("tag", "").startswith("lock:") or not c.get("clickable") for c in wake_controls), wake_controls
            assert not any(c.get("tag") == "dock:launcher" for c in wake_controls), wake_controls
            verify_pci_bars_mapped(qmp)
            # Verify the real hardware VGA/GOP display output painted the non-black lock screen.
            wake_vga = qmp_screendump_pixels(qmp, tmp / "vga-wake-locked.ppm")
            assert wake_vga != unlocked_vga, "hardware VGA output still shows unlocked desktop"

            # Explicit full-screen repaint while locked must still paint the lock screen, never the desktop.
            rc_rep, _ = client.post_json("/desktop", {"action": "repaint"})
            assert rc_rep == 200, rc_rep
            repaint_bmp = fetch_bmp_pixels(client)
            assert repaint_bmp != unlocked_bmp, "full-screen repaint revealed unlocked desktop"

            # Cycle 2: sleep while already locked -> wake still locked -> unlock with password.
            code_s2, raw_s2 = client.post_json("/power/sleep", {"delay_ms": 200})
            assert code_s2 == 200 and json.loads(raw_s2)["entering_s3"], (code_s2, raw_s2)
            client.close()
            wait_qmp_status(qmp, "suspended", timeout=20.0)
            time.sleep(0.25)
            assert "return" in qmp.command("system_wakeup")
            wait_qmp_status(qmp, "running", timeout=10.0)

            st_wake2 = wait_http_json(client, "/power/sleep/status", timeout=20.0)
            assert st_wake2["sleep_count"] == 2 and st_wake2["locked"] is True, st_wake2
            wait_controls(client, lambda cs: any(c.get("tag") == "lock:password" for c in cs), "cycle-2 lock screen")
            qmp_type_text(qmp, PASSWORD + "\n")
            wait_controls(client, lambda cs: any(c.get("tag") == "dock:launcher" for c in cs), "unlocked after wake")
            assert wait_http_json(client, "/power/sleep/status", timeout=10.0)["locked"] is False
            reunlocked_vga = qmp_screendump_pixels(qmp, tmp / "vga-reunlocked.ppm")
            assert reunlocked_vga != wake_vga, "hardware VGA output stayed stuck on lock screen after unlock"
            print("PASS password-protected S3 wake-lock, repaint isolation, hardware VGA display, and locked-state sleep verified", flush=True)
        except Exception:
            tail = log.read_text(errors="replace")[-3000:]
            print("=== CranOS locked S3 serial log tail ===\n" + tail, flush=True)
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


def run_refusal_test(efi: Path, cpus: int, memory_mib: int, force_tcg: bool) -> None:
    """Verify clicking Sleep in the system menu refuses fail-closed with a user-visible
    desktop toast when ACPI `_S3_` is disabled (`ICH9-LPC.disable_s3=1`)."""
    with tempfile.TemporaryDirectory(prefix="cranos-s3-refuse-") as raw_dir:
        tmp = Path(raw_dir)
        image = tmp / "esp-nos3.img"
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
            "-global", "ICH9-LPC.disable_s3=1",
            *accel,
            "-m", str(memory_mib),
            "-smp", str(cpus),
            "-drive", f"if=pflash,format=raw,readonly=on,file={code}",
            "-drive", f"if=pflash,format=raw,file={variables}",
            "-drive", f"id=esp,if=none,format=raw,file={image}",
            "-device", "nvme,drive=esp,serial=S3NOS3",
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
            health = wait_http_json(client, "/health", timeout=45.0)
            assert health.get("status") == "ok", health

            st0 = wait_http_json(client, "/power/sleep/status", timeout=10.0)
            assert st0["supported"] is False and st0["ready"] is False, st0
            assert st0["sleep_count"] == 0 and st0["reason"], st0

            click_control(client, "bar:system")
            click_control(client, "menu:sleep")

            qmp_st = qmp.command("query-status")
            assert qmp_st.get("return", {}).get("status") == "running", qmp_st

            toast_controls = wait_controls(
                client,
                lambda cs: any(
                    c.get("window") == "__toast" and "Cannot sleep:" in c.get("label", "")
                    for c in cs
                ),
                "S3 refusal desktop toast",
                timeout=10.0,
            )
            assert not any(c.get("tag") == "menu:sleep" for c in toast_controls), toast_controls
            assert any(
                c.get("tag") == "dock:launcher" and c.get("reachable") for c in toast_controls
            ), toast_controls

            st1 = wait_http_json(client, "/power/sleep/status", timeout=10.0)
            assert st1["sleep_count"] == 0, st1
            assert str(st1["last_result"]).startswith("refused:"), st1
            print(
                f"PASS S3 refusal UI path verified (disable_s3=1): last_result={st1['last_result']!r}",
                flush=True,
            )
        except Exception:
            tail = log.read_text(errors="replace")[-3000:]
            print("=== CranOS S3 refusal serial log tail ===\n" + tail, flush=True)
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
    parser.add_argument("--cycles", type=int, default=3, help="Number of consecutive S3 sleep/resume cycles")
    parser.add_argument("--cpus", type=int, default=2, help="Guest vCPU count")
    parser.add_argument("--memory-mib", type=int, default=2048, help="Guest RAM in MiB")
    parser.add_argument("--force-tcg", action="store_true", help="Force QEMU TCG even when /dev/kvm is present")
    parser.add_argument("--capture", type=Path, help="Optional directory for post-wake lock screenshot BMP")
    parser.add_argument("--skip-locked", action="store_true", help="Skip the password-protected S3 wake-lock test")
    parser.add_argument("--skip-refusal", action="store_true", help="Skip the ACPI disable_s3=1 UI refusal toast test")
    args = parser.parse_args()
    run_test(args.efi, args.cycles, args.cpus, args.memory_mib, args.force_tcg)
    if not args.skip_locked:
        run_locked_test(args.efi, args.cpus, args.memory_mib, args.force_tcg, args.capture)
    if not args.skip_refusal:
        run_refusal_test(args.efi, args.cpus, args.memory_mib, args.force_tcg)
    print(f"PASS ACPI S3 deep sleep and fast hardware resume verified across {args.cycles} cycles", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
