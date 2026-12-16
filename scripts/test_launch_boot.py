#!/usr/bin/env python3
"""Cancel a slow launch and change the disposable EFI disk during the next one."""
import argparse
import json
from pathlib import Path
import tempfile
import time
from cranos_ctl import CranosClient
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

    def wait(item, condition):
        end = time.monotonic() + 45
        while True:
            stats = app("metrics", item)
            if condition(stats):
                return stats
            assert time.monotonic() < end, stats
            time.sleep(0.01)

    def installed():
        return [a for a in app("list") if a["kind"] == "Process"]

    clock, client, bad = installed()
    active = app("open", clock)
    start = wait(active, lambda s: s["presented"] >= 6)
    first = app("open", client)
    # A blocking open cannot return control while the program is still on disk.
    m = app("metrics", first)
    assert m["open_to_frame_ns"] is None, m
    assert not m["turns"] and m.get("loading"), ("load already finished", m)
    assert app("open", first) == first
    wait(first, lambda s: s["load_polls"] >= 10)
    progress = wait(active, lambda s: s["presented"] >= start["presented"] + 4)
    assert app("metrics", first)["loading"]
    print("loading progress", progress["presented"] - start["presented"], flush=True)
    stopped = app("stop", first)
    assert "retired" in app("metrics", first, fail=True)
    second = app("open", stopped)
    assert second["run"] != first["run"]
    assert wait(second, lambda s: s["load_polls"] >= 10)["loading"]
    # The only disk here is a new disposable test image. A save changes
    # the FAT revision and must not race a DMA read of the executable.
    path = "/esp/SESSION.TXT"
    saved = d.post("/esp/write", dict(path=path, content="new session", confirm=True))
    assert saved["ok"], saved
    assert d.client.get("/esp/read?path=" + path)[0] == b"new session"
    result = wait(second, lambda s: s["presented"] >= 1)
    after = app("metrics", active)
    print("resumed", result, flush=True)
    print("animation", after, flush=True)
    assert not result["loading"] and result["load_ns"] > 0
    assert result["open_to_frame_ns"] >= result["load_ns"]
    assert after["open_to_frame_ns"] == start["open_to_frame_ns"] > 0
    assert after["presented"] > progress["presented"] + 5
    d.screen("loaded")
    app("stop", second)
    broken = app("open", bad)
    end = time.monotonic() + 20
    while installed()[2]["run"]:
        assert time.monotonic() < end
    assert "retired" in app("metrics", broken, fail=True)
    logs = d.client.get("/logs")[0].decode(errors="replace")
    assert logs.count("APP.ELF loaded bytes=") == 1
    assert "APP.ELF invalidated launch" in logs
    assert "BROKEN.ELF loaded bytes=" not in logs
    assert "APP.ELF stopped released=0" in logs
    assert app("metrics", active)["presented"] > after["presented"]
    app("stop", active)
    print("PASS concurrent launch, cancellation, consistent reload and invalid image rejection")


def run(args):
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        image = tmp / "esp.img"
        manifest = tmp / "APPS.TXT"
        manifest.write_text("PACE.ELF Frames\nAPP.ELF Example\nBROKEN.ELF Example\n")
        bad = tmp / "BROKEN.ELF"
        bad.write_bytes(args.app.read_bytes()[:32])
        files = [("APPS.TXT", str(manifest)), ("PACE.ELF", str(args.clock)),
                 ("APP.ELF", str(args.app)), ("BROKEN.ELF", str(bad))]
        build_image(str(args.efi), str(image), None, extra_esp_files=files,
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        probe(tmp, image, esp_read_bps=4 * 1024 * 1024,
              exercise=lambda port: check(port, args.capture))
        data = image.read_bytes()
        assert data.count(b"new session") >= 1 and args.app.read_bytes() in data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("efi", "app", "clock", "capture"):
        p.add_argument("--" + option, required=True, type=Path)
    args = p.parse_args()
    args.capture.mkdir(exist_ok=True)
    run(args)
