#!/usr/bin/env python3
"""Run two copies of an independent Cranpose executable in a disposable ESP."""
import argparse
import json
import re
import struct
from pathlib import Path
import tempfile
import time
from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_rust_app import Desktop
from test_task_boot import probe


def counter(bitmap, displacement=0):
    # Only the digit in the counter label changes here. The surrounding
    # example also renders random values and the desktop draws a clock.
    off, _, width, height = struct.unpack_from("<IIii", bitmap, 10)
    pitch = (width * 3 + 3) & ~3
    rows = []
    for y in range(262 + displacement, 288 + displacement):
        start = off + pitch * (height - 1 - y if height > 0 else y) + (158 + displacement) * 3
        rows.append(bitmap[start:start + 72 * 3])
    return b"".join(rows)


def check(client, capture):
    d = Desktop(client, capture)
    def app(action, item=None, fail=False):
        args = {"action": action}
        if item:
            args.update({key: item[key] for key in ("handle", "run", "surface")})
        result = d.post("/tool", {"name": "application", "args": args})["result"]
        assert result.startswith("error:") == fail, result
        return result if fail else json.loads(result)

    def presented(item):
        end = time.monotonic() + 45
        while not app("metrics", item)["published"]:
            if time.monotonic() > end:
                raise AssertionError(f"no first frame for {item}")
            time.sleep(0.01)

    def wait_pixels(label, predicate, offset=0):
        # A single click includes a press and a release. The desktop can
        # process these in different frames under software emulation.
        end = time.monotonic() + 50
        while True:
            bmp = d.screen(label)
            if predicate(counter(bmp, offset)):
                return bmp
            if time.monotonic() >= end:
                raise AssertionError(f"no matching counter in {label}")

    assert not d.get("/health")["model"]

    def catalog():
        return [a for a in app("list") if a["kind"] == "Process"]

    first, second, stalled = catalog()
    row = [a for a in app("list") if a["pinned"]].index(first)
    assert all(a["kind"] == "Process" and not a["run"] for a in [first, second, stalled])
    assert first["name"] == second["name"]
    assert d.post("/desktop", {"action": "launcher"})["launcher"]
    d.screen("launcher")
    d.click((85, 96 + row * 39))
    one = catalog()[0]
    presented(one)
    before = d.screen("first")
    assert one["surface"], one
    d.click((188, 345))
    after = wait_pixels("clicked", lambda pixels: pixels != counter(before))
    two = app("open", second)
    presented(two)
    assert two["run"] != one["run"] and two["surface"] != one["surface"]
    assert counter(after) != counter(before)
    wait_pixels("two", lambda pixels: pixels == counter(before), 50)
    two = app("close", two)
    reported = catalog()
    assert reported == [one, two, stalled]
    frozen = app("open", stalled)
    presented(frozen)
    assert frozen["surface"]
    d.screen("stalled")
    d.click((240, 280))
    end = time.monotonic() + 45
    while time.monotonic() < end:
        if not catalog()[2]["run"]:
            break
        time.sleep(0.1)
    assert catalog() == reported
    wait_pixels("survivor", lambda pixels: pixels == counter(after))
    d.click((188, 345))
    alive = counter(wait_pixels("second-click", lambda pixels: pixels not in (counter(before), counter(after))))
    assert alive not in [counter(before), counter(after)]
    assert "retired" in app("close", frozen, fail=True)
    hidden = app("close", one)
    reopened = app("open", hidden)
    presented(reopened)
    assert reopened["run"] == one["run"] and reopened["surface"] != one["surface"]
    assert "retired" in app("close", one, fail=True)
    wait_pixels("reopened", lambda pixels: pixels == alive)
    assert not app("stop", reopened)["run"]
    assert not app("stop", two)["run"]
    assert catalog() == [first, second, stalled]
    fresh = app("open", first)
    presented(fresh)
    assert fresh["run"] != one["run"]
    wait_pixels("restart", lambda pixels: pixels == counter(before))
    app("stop", fresh)
    logs = client.get("/logs")[0].decode(errors="replace")
    assert "[process] STALL.ELF user fault 64" in logs
    sizes = {name: int(size) for name, size in re.findall(r"\[process\] (\w+\.ELF) loaded bytes=\d+ private=(\d+)", logs)}
    stops = [(name, int(size), int(live)) for name, size, live in
             re.findall(r"\[process\] (\w+\.ELF) stopped released=(\d+) live=(\d+)", logs)]
    assert sizes["ONE.ELF"] == sizes["TWO.ELF"] > 0 and sizes["STALL.ELF"] > 0
    size = sizes["ONE.ELF"]
    assert stops[-4:] == [("STALL.ELF", sizes["STALL.ELF"], 2 * size),
                          ("ONE.ELF", size, size), ("TWO.ELF", size, 0), ("ONE.ELF", size, 0)], stops
    assert not d.get("/health")["model"] and not d.get("/vm/status")["vm_arena_used_bytes"]
    print("PASS independent counter pixels, timeout recovery, view recreation and measured page release")


def run(args):
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        image = tmp / "esp.img"
        manifest = tmp / "APPS.TXT"
        manifest.write_text("ONE.ELF Example\nTWO.ELF Example\nSTALL.ELF Stalled\n")
        files = [("APPS.TXT", str(manifest)), ("ONE.ELF", str(args.app)),
                 ("TWO.ELF", str(args.app)), ("STALL.ELF", str(args.stalled))]
        build_image(str(args.efi), str(image), None, extra_esp_files=files,
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        probe(tmp, image, virtual_clock=True, exercise=lambda port: check(CranosClient("127.0.0.1", port), args.capture))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("efi", "app", "stalled", "capture"):
        p.add_argument("--" + option, required=True, type=Path)
    args = p.parse_args()
    args.capture.mkdir(exist_ok=True)
    run(args)
