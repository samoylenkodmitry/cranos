#!/usr/bin/env python3
"""Observe the dedicated CranOS scroll test guest. Run before opening the test."""
import argparse
import json
from pathlib import Path
import time

from cranos_ctl import CranosClient


def difference(before, after):
    if before["surface"] != after["surface"] or before["instance"] != after["instance"]:
        raise ValueError("guest changed during scroll")
    keys = ("frames", "cpu_imports", "gpu_imports", "cpu_blits", "gpu_blits", "total_bytes")
    delta = {k: after[k] - before[k] for k in keys}
    if (min(delta.values()) < 0 or not delta["frames"] or not delta["total_bytes"]
            or not delta["cpu_blits"] + delta["gpu_blits"]):
        raise ValueError(f"no consistent guest and desktop progress: {delta}")
    return delta


def observe(client, directory, timeout):
    deadline = time.monotonic() + timeout

    def read(path):
        # A dropped connection can outlive the diagnostic. Only retry
        # reads. Each fresh connection shares the original time budget.
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("no response within the capture deadline")
            try:
                return client.get(path, timeout=min(left, 4))[0]
            except (TimeoutError, ConnectionError):
                time.sleep(0.1)

    def get(path):
        return json.loads(read(path))

    def check_window(window):
        if not window["active"]:
            raise RuntimeError("guest exited before showing the result")
        if window["saved"] or len(window["sessions"]) != 1:
            raise RuntimeError("use only one temporary diagnostic session")
        if before and (window["instance"] != before["instance"] or
                       window["surface_id"] != before["surface"]):
            raise ValueError("guest changed during scroll")

    def snapshot(window):
        check_window(window)
        ui = get("/desktop")["ui_present"]
        return dict(surface=window["surface_id"], instance=window["instance"],
                    frames=window["frames"], cpu_imports=window["cpu_imports"],
                    gpu_imports=window["gpu_imports"], cpu_blits=ui["cpu_blits"],
                    gpu_blits=ui["gpu_blits"], total_bytes=ui["total_bytes"])

    before = after = None
    while time.monotonic() < deadline:
        time.sleep(0.2)
        window = get("/vm/window")
        if not window["active"] and not before:
            continue
        check_window(window)
        # Require a large area of the test color. Leave the rest of the desktop out
        # of the measurement. Store only the two test pages and the final report.
        bmp = read("/screen.bmp?scale=4")
        if before is None and bmp.count(bytes.fromhex("2277dd")) > 5000:
            service = get("/gpu/service/status")
            if not service["ready"] or service["clients"] != 1:
                raise RuntimeError("expected exactly one active Venus client")
            before = snapshot(window)
            (directory / "before.bmp").write_bytes(bmp)
            print("Stationary page", before, flush=True)
        elif before and after is None and bmp.count(bytes.fromhex("cc8833")) > 5000:
            time.sleep(1)
            after = snapshot(get("/vm/window"))
            (directory / "after.bmp").write_bytes(bmp)
            print("Scroll interval", difference(before, after), flush=True)
        elif before and bmp.count(bytes.fromhex("322149")) > 5000:
            (directory / "late.bmp").write_bytes(read("/screen.bmp?scale=1"))
            raise RuntimeError("guest missed the scroll deadline")
        elif after and bmp.count(bytes.fromhex("3a2411")) > 5000:
            report = read("/screen.bmp?scale=1")
            check_window(get("/vm/window"))
            if report.count(bytes.fromhex("3a2411")) < 80000:
                raise RuntimeError("missing result page")
            (directory / "queues.bmp").write_bytes(report)
            return {"before": before, "after": after, "delta": difference(before, after)}
    raise TimeoutError("missing stationary page, scrolled page or result")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("capture", type=Path)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    args.capture.mkdir(mode=0o700)
    data = observe(CranosClient(args.host), args.capture, args.timeout)
    (args.capture / "copies.json").write_text(json.dumps(data, indent=2) + "\n")
