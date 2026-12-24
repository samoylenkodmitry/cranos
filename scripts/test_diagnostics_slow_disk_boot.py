#!/usr/bin/env python3
"""Open System Settings, Diagnostics, and /triage while the NVMe boot disk takes 1.5 s per read.

The check of the memory reads its list when it starts. This must not block the desktop.
Opening System Settings on General must not block the desktop on NVMe SMART/GPT checks.
Switching to Diagnostics, clicking Check Again, and requesting /triage or /bundle.json over HTTP
must keep desktop passes and disk waits short while the hardware report loads in the background,
then populate the live NVMe SMART, GPT, and Error Information Log lines once the disk answers.
"""
import argparse
import json
from pathlib import Path
import tempfile
import threading
import time

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from make_usb_image import build_image
from test_rust_app import Desktop
from test_task_boot import probe

READ_SECONDS = 1.5
MAX_DISK_WAIT_MS = 20.0
MAX_PASS_MS = 600.0


def wait(check, message, timeout=45):
    end = time.monotonic() + timeout
    while not (value := check()):
        assert time.monotonic() < end, message() if callable(message) else message
        time.sleep(0.05)
    return value


class PauseTracker:
    def __init__(self, client):
        self.client = client
        self.longest_ms = 0.0
        self.disk_ms = 0.0

    def sample(self):
        raw, _ = self.client.get("/desktop/pause", timeout=15)
        reply = json.loads(raw)
        self.longest_ms = max(self.longest_ms, reply["longest_us"] / 1000.0)
        self.disk_ms = max(self.disk_ms, reply["disk_us"] / 1000.0)
        return reply

    def reset(self):
        self.sample()
        self.longest_ms = 0.0
        self.disk_ms = 0.0

    def check(self, label):
        self.sample()
        print(
            f"  [{label}] longest pass={self.longest_ms:.1f} ms, longest disk wait={self.disk_ms:.1f} ms",
            flush=True,
        )
        assert self.disk_ms < MAX_DISK_WAIT_MS, (label, self.disk_ms, self.longest_ms)
        assert self.longest_ms < MAX_PASS_MS, (label, self.disk_ms, self.longest_ms)


def run(efi, tmp, capture):
    image = tmp / "esp.img"
    build_image(str(efi), str(image), None)
    disk = FaultDisk(image, tmp / "disk")

    def exercise(port):
        client = CranosClient("127.0.0.1", port)
        d = Desktop(client, capture)
        pause = PauseTracker(client)

        def labels():
            return [c["label"] for c in d.controls() if c["owner"] == "desktop:system"]

        def running():
            return any("The check of the hardware runs." in t for t in labels())

        def read_page():
            """Every text of the page. The list of the controls has only those on the screen."""
            row = d.control(tag="settings:general")
            at = dict(type="mouse", action="wheel", x=round(row["x"] + row["w"] + 100), y=round(row["y"] + 200))
            seen, before = [], None
            while before != (now := labels()):
                before = now
                seen += [t for t in now if t not in seen]
                d.post("/input", dict(at, delta=-3))
                time.sleep(0.3)
            d.post("/input", dict(at, delta=99))
            return seen

        # Wait for boot-time background disk look to finish before enabling slow reads.
        wait(lambda: not pause.sample()["saving"], "boot save did not finish")
        time.sleep(1.0)

        # 0. The check of the memory reads its two files some seconds after the start.
        disk.slow = {"read": READ_SECONDS}
        reads_before = disk.count["read"]
        pause.reset()

        def memory_is_checked():
            pause.sample()
            return json.loads(client.get("/health", timeout=10)[0])["memory_check"]["checked_mib"] > 0

        wait(memory_is_checked, "the check of the memory did not start", timeout=60)
        assert disk.count["read"] > reads_before, "the check of the memory read nothing"
        pause.check("memory-check-start")
        print("PASS the check of the memory starts without a wait for the disk", flush=True)

        # 1. Open System Settings on General while disk reads are slow.
        pause.reset()
        d.post("/desktop", dict(action="open", app="triage"))
        wait(lambda: "General" in labels(), lambda: f"System Settings did not open: {labels()}")
        pause.check("open-general-slow-disk")
        print("PASS System Settings opens on General without stalling on slow NVMe", flush=True)

        # 2. Switch to Diagnostics while reads take 1.5 s each: desktop must stay responsive
        # and show the in-progress note until SMART + GPT + Error Log finish.
        reads_before = disk.count["read"]
        pause.reset()
        d.press(tag="settings:triage")
        wait(lambda: "Diagnostics" in labels(), lambda: f"Diagnostics did not open: {labels()}")
        wait(running, "expected in-progress note while slow Diagnostics sweep ran", timeout=10)
        wait(lambda: pause.sample() and not running(), lambda: f"Diagnostics report did not populate: {labels()}")
        # One line for each part. The lines of the report are behind this button.
        assert any("Disk QEMU" in t for t in labels()) and "NVMe SMART" not in str(labels()), labels()
        d.press(tag="diagnostics:details")
        cur = read_page()
        for part in ("NVMe SMART & Storage Audit", "NVMe Error Information Log", "SMART:", "EFI System"):
            assert any(part in t for t in cur), (part, cur)
        assert disk.count["read"] > reads_before, "expected slow GPT disk reads during Diagnostics"
        pause.check("diagnostics-first-load")
        if capture:
            d.screen("diagnostics-loaded")
        print(
            f"PASS Diagnostics loaded live SMART+GPT+ErrorLog ({disk.count['read'] - reads_before} slow reads) without blocking",
            flush=True,
        )

        # 3. Click Check Again while slow reads are active: previous report stays visible with
        # the running note, desktop stays responsive, and the note clears once finished.
        reads_before = disk.count["read"]
        pause.reset()
        d.press(tag="diagnostics:refresh")
        wait(
            running,
            lambda: f"expected running note after Check Again: {labels()}",
            timeout=10,
        )
        wait(
            lambda: not running(),
            lambda: f"Check Again never finished: {labels()}",
            timeout=30,
        )
        assert disk.count["read"] > reads_before, "Check Again did not re-read GPT"
        pause.check("diagnostics-check-again")
        print("PASS Diagnostics Check Again runs in background without blocking", flush=True)

        # 4. Request HTTP /triage and /bundle.json while disk reads are slow; verify /health stays fast.
        for endpoint in ("/triage", "/bundle.json"):
            reads_before = disk.count["read"]
            pause.reset()
            result = {}

            def fetch():
                try:
                    c = CranosClient("127.0.0.1", port)
                    result["body"], _ = c.get(endpoint, timeout=30)
                except BaseException as err:
                    result["error"] = err

            worker = threading.Thread(target=fetch)
            worker.start()
            worst_health_ms = 0.0
            while worker.is_alive():
                t0 = time.monotonic()
                client.get("/health", timeout=10)
                worst_health_ms = max(worst_health_ms, (time.monotonic() - t0) * 1000.0)
                pause.sample()
                time.sleep(0.05)
            worker.join()
            assert "error" not in result, result
            text = result["body"].decode("utf-8", errors="replace")
            if endpoint == "/triage":
                assert "CranOS v0.22 Autonomous Bare-Metal Triage" in text, text[:300]
                assert "NVMe SMART & Storage Audit" in text and "SMART:" in text, text[:800]
                assert "[OK] nvme0" in text and "[CRITICAL] nvme0" not in text, text[:800]
                assert "EFI System" in text and "NVMe Error Information Log" in text, text[:1200]
            else:
                parsed = json.loads(text)
                assert parsed["os"] == "CranOS v0.22", parsed.keys()
                assert "NVMe SMART & Storage Audit" in parsed["triage"] and "SMART:" in parsed["triage"]
            assert disk.count["read"] > reads_before, f"{endpoint} did not read slow disk"
            assert worst_health_ms < MAX_PASS_MS, (endpoint, worst_health_ms)
            pause.check(f"http-{endpoint.strip('/')}")
            print(
                f"PASS {endpoint} completed asynchronously (worst /health={worst_health_ms:.1f} ms)",
                flush=True,
            )

    try:
        probe(tmp, disk.uri, exercise=exercise)
    finally:
        disk.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    if args.capture:
        args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-diag-slow-") as directory:
        run(args.efi, Path(directory), args.capture)
    print("PASS Diagnostics and NVMe health keep the desktop responsive on a slow disk", flush=True)
