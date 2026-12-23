#!/usr/bin/env python3
"""Check screen updates during preemption and private file access."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import time

from cranos_ctl import CranosClient
from make_data_volume import create
from make_usb_image import build_image
from test_rust_app import Desktop
from test_task_boot import probe


def stripe(bmp):
    off, _, width, height = struct.unpack_from("<IIii", bmp, 10)
    pitch = (width * 3 + 3) & ~3
    # Sample only with the stripe window unobstructed.
    y = 165
    pos = off + (height - 1 - y if height > 0 else y) * pitch + 100 * 3
    row = bmp[pos:pos + 320 * 3]
    white = [i for i in range(320) if row[3 * i:3 * i + 3] == b"\xff" * 3]
    assert len(white) == 24, white
    return white[0]


def exercise(port, capture):
    d = Desktop(CranosClient("127.0.0.1", port), capture)

    def app(action, item=None, fail=False):
        args = {"action": action}
        if item:
            args.update({key: item[key] for key in ("handle", "run", "surface")})
        result = d.post("/tool", {"name": "application", "args": args})["result"]
        assert result.startswith("error:") == fail, result
        return result if fail else json.loads(result)

    def wait_for(item, count):
        end = time.monotonic() + 30
        while time.monotonic() < end:
            s = app("metrics", item)
            assert s["presented"] + s["replaced"] <= s["published"] <= s["frames"]
            if s["presented"] >= count:
                return s
            time.sleep(0.01)
        raise AssertionError(s)

    def report(phase, before, after):
        delta = {k: after[k] - before[k] for k in ("presented", "missed", "replaced")}
        print(phase, delta, "max_gap_ns", after["max_gap_ns"], flush=True)
        assert delta["presented"] > 0 and after["max_gap_ns"] > 0

    def installed():
        return [item for item in app("list") if item["kind"] == "Process"]

    clock, store, stall = installed()
    active = app("open", clock)
    begin = wait_for(active, 3)
    baseline = wait_for(active, begin["presented"] + 12)
    left = stripe(d.screen("early"))
    right = stripe(d.screen("later"))
    if right == left:
        right = stripe(d.screen("again"))
    assert right != left, (left, right)
    report("idle", begin, baseline)

    frozen = app("open", stall)
    wait_for(frozen, 1)
    d.screen("before-stall")
    before = app("metrics", active)
    d.post("/input", dict(type="mouse", action="click", x=240, y=280))
    end = time.monotonic() + 30
    while installed()[2]["run"]:
        assert time.monotonic() < end
    after = app("metrics", active)
    assert "STALL.ELF user fault 64" in d.client.get("/logs")[0].decode(errors="replace")
    report("stall", before, after)

    before = app("metrics", active)
    writer = app("open", store)
    saved = wait_for(writer, 1)
    assert saved["service_ns"] > 0
    print("file service_ns", saved["service_ns"], flush=True)
    report("storage", before, wait_for(active, before["presented"] + 5))
    d.screen("during-storage-test")
    app("stop", writer)
    stripe(d.screen("after-storage"))
    closed = app("close", active)
    end = time.monotonic() + 10
    while True:
        paused = app("metrics", closed)
        if not paused["pending"]:
            break
        assert time.monotonic() < end
    time.sleep(0.20)
    assert app("metrics", closed) == paused and not paused["presented"]
    reopened = app("open", closed)
    assert reopened["surface"] != active["surface"] and reopened["run"] == active["run"]
    fresh = wait_for(reopened, 4)
    assert fresh["frames"] - paused["frames"] == fresh["published"]
    assert 0 < paused["first_turn_ns"] == fresh["first_turn_ns"]
    assert paused["first_turn_ns"] < paused["last_turn_ns"] < fresh["last_turn_ns"]
    app("stop", reopened)
    assert "retired" in app("metrics", active, fail=True)
    print("PASS moving pixels, timer fault, storage and view retirement", flush=True)


def run(args):
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        data = tmp / "disk.img"
        uid = create(data)
        manifest = tmp / "APPS.TXT"
        manifest.write_text("PACE.ELF Frames\nSTORE.ELF Write\nSTALL.ELF Stalled\n")
        cfg = tmp / "DATA.CFG"
        digest = hashlib.sha256(args.store.read_bytes()).hexdigest()
        cfg.write_text(f"{uid}\n0 STORE.ELF {digest}\n")
        files = [("APPS.TXT", str(manifest)), ("DATA.CFG", str(cfg)),
                 ("PACE.ELF", str(args.app)), ("STORE.ELF", str(args.store)),
                 ("STALL.ELF", str(args.stalled))]
        image = tmp / "esp.img"
        build_image(str(args.efi), str(image), None, extra_esp_files=files,
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        probe(tmp, image, model_disk=data, virtual_clock=True,
              exercise=lambda port: exercise(port, args.capture))
        assert data.read_bytes().count("Новый файл".encode()) == 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("efi", "app", "store", "stalled", "capture"):
        p.add_argument("--" + option, required=True, type=Path)
    args = p.parse_args()
    args.capture.mkdir(exist_ok=True)
    run(args)
