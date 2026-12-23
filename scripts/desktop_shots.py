#!/usr/bin/env python3
"""Boot an EFI, save one screenshot of each desktop screen and measure the frame cost.

The two display sizes are 1920x1080 and 1024x768. The script needs no guest image.
"""
import argparse
import json
from pathlib import Path
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_rust_app import Desktop
from test_task_boot import probe

TABS = ("general", "apps", "storage", "shortcuts", "installer", "audio", "network", "displays", "triage")
CATALOG = """desktop chrome Google Chrome
desktop calc Calculator
"""


def measure(d, capture, name):
    """Count frames, compositions and redrawn pixels at rest and in common actions."""
    def counters():
        return d.get("/gpu/compositor")

    def run(work):
        before = counters()
        started = time.monotonic()
        work()
        after = counters()
        frames = after["ui_frames"] - before["ui_frames"]
        spent = after["ui_total_us"] - before["ui_total_us"]
        return dict(seconds=round(time.monotonic() - started, 1), frames=frames,
                    compositions=after["ui_compositions"] - before["ui_compositions"],
                    mean_us=round(spent / frames) if frames else 0,
                    mean_px=round((after["cpu_redrawn_px"] - before["cpu_redrawn_px"]) / frames)
                    if frames else 0)

    def move(x, y, action="move"):
        d.post("/input", dict(type="mouse", action=action, x=round(x), y=round(y)))

    result = {}
    move(600, 400)
    time.sleep(2)
    result["idle"] = run(lambda: time.sleep(20))
    dock = [c for c in d.controls(clickable=True) if c["tag"].startswith("dock:")]
    left = min(c["x"] for c in dock)
    right = max(c["x"] + c["w"] for c in dock)
    y = dock[0]["y"] + dock[0]["h"] / 2

    def sweep():
        for step in range(60):
            move(left + (right - left) * step / 59, y)
            time.sleep(0.03)

    result["dock_sweep"] = run(sweep)
    move(600, 400)
    d.post("/desktop", dict(action="open", app="files"))
    d.post("/desktop", dict(action="open", app="terminal", x=420, y=80, w=760, h=460))
    time.sleep(1)
    grip = d.center(d.control(tag="window:title", window="Terminal"))

    def drag():
        move(*grip, "down")
        for step in range(60):
            move(grip[0] - 3 * step, grip[1] + 2 * step)
            time.sleep(0.03)
        move(grip[0] - 180, grip[1] + 120, "up")

    result["window_drag"] = run(drag)
    # Open a menu over the windows and sweep the pointer over its rows.
    d.post("/desktop", dict(action="context_menu", x=700, y=240))
    time.sleep(0.5)
    rows = [c for c in d.controls(clickable=True) if c["window"] == "__context_menu"]

    def menu():
        for _ in range(6):
            for row in rows:
                move(*d.center(row))
                time.sleep(0.03)

    result["menu_sweep"] = run(menu)
    d.post("/desktop", dict(action="workspace", id=1))

    def menu_toggle():
        for _ in range(10):
            d.post("/desktop", dict(action="context_menu", x=700, y=240))
            time.sleep(0.1)
            d.post("/desktop", dict(action="workspace", id=1))
            time.sleep(0.1)

    result["menu_toggle"] = run(menu_toggle)

    def launcher():
        for _ in range(10):
            d.post("/desktop", dict(action="launcher"))
            time.sleep(0.1)

    result["launcher_toggle"] = run(launcher)
    result["compositor"] = {k: v for k, v in counters().items() if k.startswith(("cpu_", "ui_"))}
    (capture / f"{name}-metrics.json").write_text(json.dumps(result, indent=2))
    print(name, json.dumps(result), flush=True)


def shots(port, capture, name, with_metrics):
    client = CranosClient("127.0.0.1", port)
    d = Desktop(client, capture)

    def shot(label):
        d.post("/input", dict(type="mouse", action="move", x=4, y=300))
        d.screen(f"{name}-{label}", settle=0.6)

    def desktop(action, **args):
        return d.post("/desktop", dict(action=action, **args))

    shot("desktop")
    if with_metrics:
        measure(d, capture, name)
        for app in ("files", "terminal"):
            desktop("close", app=app)
    desktop("launcher")
    shot("launcher")
    desktop("launcher")
    desktop("power_menu")
    shot("control-center")
    desktop("power_menu")
    desktop("context_menu", x=700, y=240)
    shot("context-menu")
    desktop("workspace", id=1)
    d.post("/input", dict(type="key", code="Escape"))
    for tab in TABS:
        desktop("system_tab", tab=tab)
        shot(f"settings-{tab}")
    desktop("close", app="triage")
    for app in ("files", "chat", "models", "terminal", "editor", "web", "kiwix", "apps", "guest"):
        desktop("open", app=app)
        shot(app)
        desktop("close", app=app)
    listed = json.loads(d.post("/tool", {"name": "application", "args": {"action": "list"}})["result"])
    for item in [a for a in listed if a["kind"] == "Process"]:
        args = {"action": "open", **{k: item[k] for k in ("handle", "run", "surface")}}
        d.post("/tool", {"name": "application", "args": args})
    time.sleep(1)
    shot("processes")
    desktop("open", app="terminal")
    desktop("open", app="files")
    shot("windows")
    desktop("minimize", app="terminal")
    shot("minimized")
    desktop("tile")
    shot("tiled")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, required=True)
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--no-metrics", action="store_true")
    parser.add_argument("--sizes", default="wide,narrow")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        manifest, catalog, image = tmp / "APPS.TXT", tmp / "LINUX.CFG", tmp / "esp.img"
        manifest.write_text("ONE.ELF Example\nTWO.ELF Example\n")
        catalog.write_text(CATALOG)
        build_image(str(args.efi), str(image), None,
                    extra_esp_files=[("APPS.TXT", str(manifest)), ("ONE.ELF", str(args.app)),
                                     ("TWO.ELF", str(args.app)), ("LINUX.CFG", str(catalog))],
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        for name, vga in (("wide", "std"), ("narrow", "cirrus")):
            if name in args.sizes.split(","):
                folder = tmp / name
                folder.mkdir()
                probe(folder, image, vga=vga, exercise=lambda port: shots(
                    port, args.capture, name, not args.no_metrics))


if __name__ == "__main__":
    main()
