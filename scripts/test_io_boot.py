#!/usr/bin/env python3
"""Stop a reader on a throttled drive. Keep two other processes active."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time

from cranos_ctl import CranosClient
from make_data_volume import create
from make_usb_image import build_image
from test_rust_app import Desktop
from test_task_boot import probe


def check(port, capture):
    d = Desktop(CranosClient("127.0.0.1", port), capture)

    def app(action, item=None, fail=False):
        args = {"action": action}
        if item:
            args.update({key: item[key] for key in ("handle", "run", "surface")})
        result = d.post("/tool", {"name": "application", "args": args})["result"]
        assert result.startswith("error:") == fail, result
        return result if fail else json.loads(result)

    def wait(item, ok):
        deadline = time.monotonic() + 30
        while True:
            m = app("metrics", item)
            if ok(m):
                return m
            assert time.monotonic() < deadline, m
            time.sleep(0.01)

    clock, one, two = [a for a in app("list") if a["kind"] == "Process"]
    active = app("open", clock)
    wait(active, lambda m: m["presented"] > 2)
    reader = app("open", one)
    # A synchronous read cannot answer the next two requests in mid-transfer.
    def pending_read(m):
        assert m["turns"] <= 1 and not m["frames"], ("read already returned", m)
        return m.get("io_polls", 0) > 3 and m.get("waiting_for_io")

    slow = wait(reader, pending_read)
    assert slow["turns"] == 1 and not slow["frames"], slow
    before = app("metrics", active)
    during = wait(active, lambda m: m["presented"] >= before["presented"] + 2)
    paused = app("metrics", reader)
    print("reader", paused, flush=True)
    assert paused["waiting_for_io"] and paused["turns"] == 1, paused
    assert paused["io_polls"] > slow["io_polls"]
    stopped = app("stop", reader)
    assert "retired" in app("metrics", reader, fail=True)
    other = app("open", two)
    fresh = app("open", stopped)
    assert fresh["run"] != reader["run"]
    wait(other, lambda m: m["waiting_for_io"])
    wait(fresh, lambda m: m["waiting_for_io"])
    assert app("metrics", other)["waiting_for_io"]
    print("retired run", reader["run"], "new run", fresh["run"], flush=True)
    for item in [other, fresh]:
        done = wait(item, lambda m: m["presented"] == 1)
        print("completed", done, flush=True)
        assert not done["waiting_for_io"] and done["io_ns"] > done["service_ns"]
        assert done["io_polls"] > 4 and done["turns"] >= 3
        app("stop", item)
    after = app("metrics", active)
    frames = after["presented"] - during["presented"]
    missed = after["missed"] - during["missed"]
    print("concurrent updates", frames, "missed", missed, flush=True)
    assert frames > 2
    d.screen("survivor")
    app("stop", active)
    assert "retired" in app("metrics", reader, fail=True)


def run(args):
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        data = tmp / "data.img"
        uid = create(data)
        manifest = tmp / "APPS.TXT"
        manifest.write_text("PACE.ELF Frames\nA.ELF Files\nB.ELF Files\n")
        cfg = tmp / "DATA.CFG"
        digest = hashlib.sha256(args.store.read_bytes()).hexdigest()
        cfg.write_text(f"{uid}\n0 A.ELF {digest}\n1 B.ELF {digest}\n")
        files = [("APPS.TXT", str(manifest)), ("DATA.CFG", str(cfg)),
                 ("PACE.ELF", str(args.app)), ("A.ELF", str(args.store)), ("B.ELF", str(args.store))]
        image = tmp / "esp.img"
        build_image(str(args.efi), str(image), None, extra_esp_files=files,
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        probe(tmp, image, model_disk=data, disk_bps=262144,
              exercise=lambda port: check(port, args.capture))
        contents = data.read_bytes()
        assert contents.count("Новый файл".encode()) == 2
        print("PASS outstanding read cancellation, queue reuse and simultaneous writers")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("efi", "app", "store", "capture"):
        p.add_argument("--" + option, required=True, type=Path)
    args = p.parse_args()
    args.capture.mkdir(exist_ok=True)
    run(args)
