#!/usr/bin/env python3
"""Stop QEMU again and again while CranOS measures the rate of the processor clock.

The firmware of a computer can stop the processor in the same way. The TSC and the timers go on during a
stop. A stop at the end of a measurement gives a false rate. The clock must still have the right rate.

The first boot has no stops. A stop hits the first measurement by chance, so the test starts several
times. It fails when no boot had a hit."""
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

# The first measurement takes 2 ms. A stop of 3 ms gives up to 2.5 times the rate. A much longer one
# gives a rate that no processor has.
SHORT_S, RUN_S = 0.003, 0.001
LONG_S = 0.2


def process_of(path):
    """Return the process that listens at a Unix socket."""
    with socket.socket(socket.AF_UNIX) as sock:
        sock.connect(str(path))
        return struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[0]


def stop_often(pid, log):
    """Stop the process with short stops during the first measurement, then with long ones during the check."""

    def stops(length, run, most, last_line):
        for _ in range(most):
            if last_line in log.read_text(errors="replace"):
                return
            os.kill(pid, signal.SIGSTOP)
            time.sleep(length)
            os.kill(pid, signal.SIGCONT)
            time.sleep(run)

    def wait(line):
        while line not in log.read_text(errors="replace"):
            time.sleep(0.0002)

    try:
        wait("[boot] Active slot=")
        # An image without this line gets all stops.
        stops(SHORT_S, RUN_S, 60, "[clock] TSC")
        wait("[smp] 200 barriers")
        stops(LONG_S, 0.03, 8, "by the ACPI timer after")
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


def boot(tmp, efi, capture, with_stops):
    """Return the number of the first measurements and the ticks of the core timers."""
    log = tmp / "serial.log"
    result = []

    def begin(qmp):
        end = time.monotonic() + 20
        while not qmp.exists():
            assert time.monotonic() < end, "QEMU does not start"
            time.sleep(0.05)
        if with_stops:
            threading.Thread(target=stop_often, args=(process_of(qmp), log), daemon=True).start()
        qmp_exec(qmp, "cont")

    def exercise(port):
        desktop = Desktop(CranosClient("127.0.0.1", port), capture)
        end = time.monotonic() + 40
        while (clock := desktop.get("/health")["clock"])["state"] in ("waits", "runs"):
            assert time.monotonic() < end, clock
            time.sleep(0.2)
        text = log.read_text(errors="replace")
        print("\n".join(line for line in text.splitlines() if "[clock]" in line or "timers of the cores" in line))
        print(f"{clock}", flush=True)
        share, doubt = error_of(desktop, 20)
        print(f"the clock has an error of {share * 100:+.3f} % (doubt {doubt * 100:.3f} %)", flush=True)
        assert abs(share) < 0.001 + doubt, "the clock has a wrong rate"
        assert clock["state"] == "corrected" and clock["hz"] == clock.get("timer_hz"), clock
        result[:] = (int(re.search(rule, text)[1]) for rule in
                     (r"\[clock\] TSC .* tries=(\d+)", r"timers of the cores have (\d+) ticks"))
        desktop.post("/desktop", {"action": "system_tab", "tab": "triage"})
        desktop.press(tag="diagnostics:details")
        end = time.monotonic() + 15
        while not (rows := [c["label"] for c in desktop.controls() if "Processor clock" in c["label"]]):
            assert time.monotonic() < end, desktop.controls()
            time.sleep(0.2)
        print(rows[0])
        assert "from the ACPI timer. At the start" in rows[0], rows
        desktop.screen("diagnostics")

    build_image(str(efi), str(tmp / "esp.img"), None,
                net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
    try:
        probe(tmp, tmp / "esp.img", exercise=exercise, before_start=begin)
    finally:
        (capture / f"serial-{'stops' if with_stops else 'calm'}.log").write_bytes(log.read_bytes())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--boots", type=int, default=4, help="boots with stops")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    hits, failures, calm = 0, [], None
    with tempfile.TemporaryDirectory(prefix="cranos-clock-start-") as directory:
        for number in range(args.boots + 1):
            print(f"--- boot {number} {'with' if number else 'without'} stops", flush=True)
            try:
                tries, ticks = boot(Path(directory), args.efi, args.capture, number > 0)
                calm = calm or ticks
                assert abs(ticks - calm) < calm / 50, f"the core timers have {ticks} ticks, not {calm}"
                hits += number > 0 and tries > 2
            except AssertionError as error:
                print(f"FAIL boot {number}: {error}", flush=True)
                failures.append(number)
    assert not failures, f"boots {failures} of 0 to {args.boots} failed"
    assert hits, "no stop fell into the first measurement"
    print(f"PASS CLOCK START, a stop fell into the first measurement in {hits} of {args.boots} boots")


if __name__ == "__main__":
    main()
