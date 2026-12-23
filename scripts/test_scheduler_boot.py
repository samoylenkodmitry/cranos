#!/usr/bin/env python3
"""Observe two independently preempted programs and drop a retired frame."""
import argparse
import json
import re
from pathlib import Path
import tempfile
import time
from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_rust_app import Desktop
from test_task_boot import probe


def exercise(port, capture):
    d = Desktop(CranosClient("127.0.0.1", port), capture)

    def app(action, item=None, fail=False):
        args = {"action": action}
        if item:
            args.update({key: item[key] for key in ("handle", "run", "surface")})
        result = d.post("/tool", {"name": "application", "args": args})["result"]
        assert result.startswith("error:") == fail, result
        return result if fail else json.loads(result)

    def wait_frame(run):
        end = time.monotonic() + 45
        while time.monotonic() < end:
            status = app("metrics", run)
            if not status["pending"]:
                return status
            time.sleep(0.01)
        raise AssertionError(status)

    def interrupted_frame(run):
        end = time.monotonic() + 30
        while time.monotonic() < end:
            status = app("metrics", run)
            if status["yields"]:
                assert status["pending"] and not status["loading"]
                return status
            time.sleep(0.002)
        raise AssertionError(status)

    one, two, stall = [item for item in app("list") if item["kind"] == "Process"]
    a = app("open", one)
    b = app("open", two)
    left, right = wait_frame(a), wait_frame(b)
    print("completed", left, right, flush=True)
    for result in [left, right]:
        assert result["frames"] == result["published"] == 1 and result["yields"] > 0
        assert result["turns"] == result["yields"] + 1
        assert 0 < result["first_turn_ns"] < result["last_turn_ns"]
        assert 0 < result["longest_ns"] < result["cpu_ns"]
    # Both computations must start before either runs its final slice.
    # A host request can arrive after both frames have already finished.
    start = max(left["first_turn_ns"], right["first_turn_ns"])
    end = min(left["last_turn_ns"], right["last_turn_ns"])
    assert start < end, (left, right)
    print("overlap_ns", end - start, flush=True)
    d.screen("completed")
    app("stop", a)
    app("stop", b)
    c = app("open", one)
    assert "retired" in app("metrics", a, fail=True)
    interrupted_frame(c)
    closed = app("close", c)
    renewed = app("open", closed)
    assert renewed["surface"] != c["surface"]
    result = wait_frame(renewed)
    print("retired", result, flush=True)
    assert (result["frames"], result["published"], result["discarded"]) == (2, 1, 1)
    d.screen("reopened")
    app("stop", renewed)

    interrupted = app("open", one)
    before = interrupted_frame(interrupted)
    assert before["pending"] and before["yields"]
    app("stop", interrupted)
    assert "retired" in app("metrics", interrupted, fail=True)
    print("cancelled", before, flush=True)

    frozen = app("open", stall)
    assert wait_frame(frozen)["published"] == 1
    d.screen("stalled")
    d.post("/input", dict(type="mouse", action="click", x=240, y=280))
    end = time.monotonic() + 45
    observed = []
    while time.monotonic() < end:
        current = [a for a in app("list") if a["kind"] == "Process"]
        if not current[2]["run"]:
            break
        observed.append(time.monotonic())
    assert current == [one, two, stall]
    logs = d.client.get("/logs")[0].decode(errors="replace")
    stats = re.search(r"STALL.ELF user fault 64 .*?yields=(\d+) charged_ns=(\d+) longest_ns=(\d+)", logs)
    assert stats
    yields, charged, longest = map(int, stats.groups())
    print("stall", yields, charged, longest, len(observed), flush=True)
    assert observed and yields > 1 and charged >= 50_000_000 and longest < charged
    assert re.search(r"STALL.ELF stopped released=\d+ live=0", logs)
    print("PASS SIMD results, progress and preemptive timeouts")


def run(args):
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        manifest = tmp / "APPS.TXT"
        manifest.write_text("A.ELF Compute\nB.ELF Compute\nSTALL.ELF Stalled\n")
        files = [("APPS.TXT", str(manifest)), ("A.ELF", str(args.app)),
                 ("B.ELF", str(args.app)), ("STALL.ELF", str(args.stalled))]
        image = tmp / "esp.img"
        build_image(str(args.efi), str(image), None, extra_esp_files=files,
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        probe(tmp, image, exercise=lambda port: exercise(port, args.capture), virtual_clock=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("efi", "app", "stalled", "capture"):
        p.add_argument("--" + option, required=True, type=Path)
    args = p.parse_args()
    args.capture.mkdir(exist_ok=True)
    run(args)
