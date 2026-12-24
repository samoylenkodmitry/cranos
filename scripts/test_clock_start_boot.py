#!/usr/bin/env python3
"""Stop QEMU again and again while CranOS measures the rate of the processor clock.

The firmware of a computer can stop the processor in the same way. The TSC and the timers go on during a
stop, so a measurement with a stop gives a false rate. The clock must still have the right rate."""
import argparse
import os
from pathlib import Path
import re
import signal
import socket
import struct
import tempfile
import threading
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_driver_boot import qmp_exec
from test_rust_app import Desktop
from test_task_boot import probe

STOP_S = 0.2
# The first measurement takes 2 ms. A stop falls into almost each one.
RUN_S = 0.003
LAST_LINE = "[boot] Active slot="


def process_of(path):
    """Return the process that listens at a Unix socket."""
    with socket.socket(socket.AF_UNIX) as sock:
        sock.connect(str(path))
        return struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[0]


def stop_often(pid, log, stops):
    """Stop the process from the last line before the measurement on. End after the line of its result."""
    try:
        while LAST_LINE not in log.read_text(errors="replace"):
            time.sleep(0.0002)
        # An image without this line gets all stops.
        while "[clock] TSC" not in log.read_text(errors="replace") and len(stops) < 40:
            os.kill(pid, signal.SIGSTOP)
            time.sleep(STOP_S)
            os.kill(pid, signal.SIGCONT)
            stops.append(time.monotonic())
            time.sleep(RUN_S)
    except ProcessLookupError:
        pass


def error_of(desktop, seconds):
    """Return the error of the clock as a share, and the doubt of this measurement."""

    def sample():
        best = None
        for _ in range(8):
            began = time.monotonic()
            value = desktop.get("/health")["clock"]["now_ns"] / 1e9
            took = time.monotonic() - began
            if best is None or took < best[0]:
                best = (took, began + took / 2, value)
        return best

    took, began, first = sample()
    time.sleep(seconds)
    took_last, ended, last = sample()
    return (last - first) / (ended - began) - 1, (took + took_last) / 2 / (ended - began)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--no-stop", action="store_true", help="do not stop QEMU")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-clock-start-") as directory:
        tmp = Path(directory)
        log, stops = tmp / "serial.log", []

        def begin(qmp):
            if not args.no_stop:
                threading.Thread(target=stop_often, args=(process_of(qmp), log, stops), daemon=True).start()
            qmp_exec(qmp, "cont")

        def exercise(port):
            desktop = Desktop(CranosClient("127.0.0.1", port), args.capture)
            end = time.monotonic() + 40
            while (clock := desktop.get("/health")["clock"])["state"] == "waits" and time.monotonic() < end:
                time.sleep(0.2)
            text = log.read_text(errors="replace")
            print("\n".join(line for line in text.splitlines() if line.startswith("[clock]")))
            print(f"{len(stops)} stops, {clock}", flush=True)
            share, doubt = error_of(desktop, 20)
            print(f"the clock has an error of {share * 100:+.3f} % (doubt {doubt * 100:.3f} %)", flush=True)
            assert abs(share) < 0.001 + doubt, "the clock has a wrong rate"
            assert clock["state"] == "corrected" and clock["hz"] == clock["timer_hz"], clock
            tries = re.search(r"\[clock\] TSC .* tries=(\d+)", text)
            assert args.no_stop or int(tries[1]) > 2, "no stop fell into the first measurement"
            print("PASS the clock has the right rate after stops at the start", flush=True)
            desktop.post("/desktop", {"action": "system_tab", "tab": "triage"})
            end = time.monotonic() + 15
            while not (rows := [c["label"] for c in desktop.controls() if "Processor clock" in c["label"]]):
                assert time.monotonic() < end, desktop.controls()
                time.sleep(0.2)
            print(rows[0])
            assert "from the ACPI timer. At the start the PIT timer gave" in rows[0], rows
            desktop.screen("diagnostics")
            print("PASS Diagnostics names both rates", flush=True)

        try:
            build_image(str(args.efi), str(tmp / "esp.img"), None,
                        net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
            probe(tmp, tmp / "esp.img", exercise=exercise, before_start=begin)
        finally:
            (args.capture / "serial.log").write_bytes(log.read_bytes())
    print("PASS CLOCK START")


if __name__ == "__main__":
    main()
