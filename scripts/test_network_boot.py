#!/usr/bin/env python3
"""Probe disconnected boot, DHCP retries and late link recovery under KVM."""
import argparse
from pathlib import Path
import socket
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_boot_timing import record
from test_nvme_recovery import Monitor
from test_task_boot import probe


def run(efi, mode):
    with tempfile.TemporaryDirectory() as directory, socket.socket(socket.AF_UNIX) as sock:
        tmp = Path(directory)
        image = tmp / "desktop.img"
        fallback = "ip=10.0.2.42 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"
        build_image(str(efi), str(image), None, net_cfg=fallback if mode in ("static", "late") else None)
        isolated = mode in ("static", "retry", "early")
        monitor = None

        def start(path):
            nonlocal monitor
            sock.settimeout(5)
            deadline = time.monotonic() + 10
            while True:
                try:
                    sock.connect(str(path))
                    break
                except (FileNotFoundError, ConnectionRefusedError):
                    assert time.monotonic() < deadline
                    time.sleep(.02)
            monitor = Monitor(sock, sock.makefile("rb"))
            if mode == "late":
                monitor.call("set_link", name="first", up=False)
            if not isolated:
                monitor.call("set_link", name="ethernet", up=False)
            monitor.call("cont")
            if mode == "early":
                # The kernel has configured PS/2. Queue a real key during
                # first paint, before the guest can accept remote input.
                wait("[sandbox] exchange verified", timeout=90, interval=.002)
                monitor.call("send-key", keys=[{"type": "qcode", "data": "f9"}])

        def wait(marker, count=1, timeout=10, interval=.025):
            end = time.monotonic() + timeout
            while True:
                text = (tmp / "serial.log").read_text(errors="replace")
                if text.count(marker) >= count and text.endswith("\n"):
                    return text
                assert time.monotonic() < end, (marker, text[-500:])
                time.sleep(interval)

        def check(port):
            boot = record(wait("[BOOT_US]"), "BOOT_US")
            elapsed = int(boot["network"]) - int(boot["audio"])
            assert 0 <= elapsed < 500_000, (mode, elapsed)
            if mode == "static":
                wait("Static IPv4 fallback active IP=10.0.2.42")
            if mode == "late":
                # Both links stay down past the fast polling window. Neither
                # interface should claim the configured fallback yet.
                time.sleep(4.6)
                assert "Static IPv4 fallback active" not in (tmp / "serial.log").read_text(errors="replace")
            if mode == "retry":
                # Include the first background retry and both reply deadlines.
                time.sleep(5.2)
            if mode != "early":
                monitor.call("send-key", keys=[{"type": "qcode", "data": "f9"}])
            text = wait('"System & Triage"@(')
            if mode == "early":
                assert text.index("[DESKTOP_FRAME]") < text.index("[BOOT_INPUT_US]") < text.index("[ahci] Ready")
                assert text.index('"System & Triage"@(') < text.index("[ahci] Ready")
            gap = int(record(text, "BOOT_INPUT_US")["max_dispatch_gap"])
            assert 0 < gap < 500_000, (mode, gap)
            assert "DHCP lease IP=" not in text
            if not isolated:
                monitor.call("set_link", name="ethernet", up=True)
                wait("DHCP lease IP=10.0.2.15")
                client = CranosClient("127.0.0.1", port)
                assert b"10.0.2.15" in client.get("/health")[0]
                status, body = client.post_json("/tool", {"name": "net_diag", "action": "renew"})
                assert status == 200 and "DHCP renewal started" in body, body
                wait("DHCP lease IP=10.0.2.15", count=2)
                status, body = client.post_json("/tool", {"name": "net_diag", "action": "ping",
                                                         "target": "10.0.2.2"})
                assert status == 200 and "/4 replies" in body and "0/4 replies" not in body, body
            print("PASS", mode, "network_us", elapsed, "max_dispatch_gap_us", gap, flush=True)

        extra = ("-netdev", "hubport,id=h,hubid=1", "-device",
                 "e1000,id=first,netdev=h,mac=52:54:00:12:34:21,romfile=")
        probe(tmp, image, exercise=check, before_start=start,
              extra_devices=extra if mode == "late" else (),
              netdev="hubport,id=n,hubid=0" if isolated else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    args = parser.parse_args()
    for case in ("early", "late", "link", "retry", "static"):
        run(args.efi, case)
