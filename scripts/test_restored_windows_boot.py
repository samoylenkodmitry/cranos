#!/usr/bin/env python3
"""Save the memory of programs and open them again. Each window must come back once.

One program has three windows. Another one has a window with a dialog. A third program computes all the
time and must stay open. The test runs on Linux with KVM, a C compiler, wayland-scanner and debugfs. It
needs an unpacked bundle of build_desktop.py. The emulator has no GPU for the guest."""
import argparse
from collections import Counter
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from cranos_ctl import CranosClient
from linux_guest import start_entry, wait_released
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_guest_windows_boot import START, Desktop, add_files, build_client, libraries, wait_windows, windows
from test_task_boot import probe

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "linux_app"))
from build import build_compositor  # noqa: E402


def titles(d):
    return Counter(w["title"] for w in windows(d).values())


def press(d, code):
    d.post("/input", {"type": "key", "code": code})


def comes_back(d, entry, count, prepare=None):
    session = start_entry(d, entry)
    if prepare:
        wait_windows(d, "the first window", lambda ws: len(ws) == 1)
        press(d, prepare)
    wait_windows(d, "all windows", lambda ws: len(ws) == count)
    # The counted key shows later that the program did not start fresh.
    fresh = titles(d)
    press(d, "a")
    wait_windows(d, "a key", lambda ws: titles(d) != fresh)
    time.sleep(1)
    before, ids = titles(d), set(windows(d))
    reply = d.post("/vm/snapshot/app", {"surface_id": session, "exit": False})
    assert reply["ok"], reply
    # The program stops for the copy and goes on. No event tells the end of this.
    time.sleep(3)
    assert set(windows(d)) == ids, ("a copy of an open program", titles(d))
    for _ in range(2):
        d.client.delete("/vm/snapshots")
        # A plain close keeps the memory only of a program that draws into the older single window.
        reply = d.post("/vm/snapshot/app", {"surface_id": session, "exit": True})
        assert reply["ok"], reply
        wait_windows(d, "the end", lambda ws: not ws)
        end = time.monotonic() + 20
        while not d.get("/vm/snapshots")["snapshots"]:
            assert time.monotonic() < end, "no saved memory"
            time.sleep(0.1)
        session = start_entry(d, entry)
        wait_windows(d, "the windows from the saved memory", lambda ws: len(ws) >= count)
        # A second window for the same one would come with the second signal.
        time.sleep(3)
        assert titles(d) == before, ("windows after the restore", before, titles(d))
    press(d, "a")
    wait_windows(d, "a key after the restore", lambda ws: titles(d) != before and len(ws) == count)
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": session})
    wait_windows(d, "the end", lambda ws: not ws)
    wait_released(d)


def red_button(d, entry):
    """The red button of the last window keeps the program. Quit ends it."""
    start_entry(d, entry)
    wait_windows(d, "all windows", lambda ws: len(ws) == 3)
    for left in (2, 1):
        d.press(window_id=min(windows(d)), tag="window:close")
        wait_windows(d, f"{left} windows", lambda ws: len(ws) == left)
    time.sleep(1)
    fresh = titles(d)
    press(d, "a")
    wait_windows(d, "a key", lambda ws: titles(d) != fresh)
    time.sleep(1)
    before = titles(d)
    # The person starts the program again at once. The program still saves then.
    d.press(window_id=min(windows(d)), tag="window:close")
    wait_windows(d, "the close", lambda ws: not ws)
    start_entry(d, entry)
    wait_windows(d, "the window from the kept memory", lambda ws: len(ws) >= 1)
    time.sleep(3)
    assert titles(d) == before, ("the red button", before, titles(d))
    d.press(tag="bar:app")
    d.press(tag="menu:quit")
    wait_windows(d, "the end after Quit", lambda ws: not ws)
    # The old run still ends. The kept memory goes with it, so the new run must wait.
    start_entry(d, entry)
    wait_windows(d, "all windows of a new start", lambda ws: len(ws) == 3)
    d.press(tag="bar:app")
    d.press(tag="menu:quit")
    wait_windows(d, "the end", lambda ws: not ws)
    wait_released(d)


def stays_open(d, entry):
    """CranOS ends a guest after 34 s of running time when it shows no picture. A window of a program is
    a picture too. This guest has one processor and runs all the time."""
    session = start_entry(d, entry)
    [host] = wait_windows(d, "the window", lambda ws: len(ws) == 1 and ws)
    end = time.monotonic() + 100
    while time.monotonic() < end:
        assert list(windows(d)) == [host], ("the program ended", d.get("/vm/window"))
        time.sleep(1)
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": session})
    wait_windows(d, "the end", lambda ws: not ws)
    wait_released(d)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("efi", "kernel", "initrd", "bundle"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--server", type=Path, help="another wl_headless for a comparison")
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-restored-") as directory:
        tmp = Path(directory)
        server, client, bridge = args.server or build_compositor(tmp), build_client(tmp), tmp / "x11"
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-Wl,--as-needed", HERE / "linux_app/x11.c",
                        "-o", bridge, "-lX11", "-lXtst", "-lXdamage", "-lXext"], check=True)
        starts = {}
        for name, arguments in (("three", ""), ("dialog", "own")):
            starts[f"/apps/{name}.sh"] = script = tmp / f"{name}.sh"
            script.write_text(START.replace("{arguments}", arguments))
        starts["/apps/busy.sh"] = script = tmp / "busy.sh"
        script.write_text(START.replace("{arguments}", "own").replace(
            "WAYLAND_DISPLAY=", "(while :; do :; done) &\nWAYLAND_DISPLAY="))
        image, esp, disk, cfg = (tmp / name for name in ("desktop.img", "esp.img", "disk.img", "LINUX.CFG"))
        cfg.write_text("desktop three Three windows\ndesktop dialog Dialog\ndesktop busy Busy\n")
        shutil.copyfile(args.bundle / "desktop.img", image)
        add_files(image, {
            "/session.sh": HERE / "linux_app/session.sh", "/x11": bridge, "/wl_headless": server, "/twins": client,
            **starts, **libraries(server, ("libwayland-server.so", "libvulkan.so")),
            # Without this file the guest takes the display program of the EFI.
            **({"/etc/cran-own-tools": cfg} if args.server else {}),
        })
        build_image(str(args.efi), str(esp), None,
                    extra_esp_files=[("CRANOSBL.CPO", str(args.initrd)), ("LINUX.CFG", str(cfg))])
        build_gpt_ext4_disk(str(image), str(disk), str(tmp / "root"), kernel=str(args.kernel))

        def run(port):
            d = Desktop(CranosClient("127.0.0.1", port), args.capture)
            comes_back(d, 0, 3)
            print("PASS three windows stay three after a copy and two restores", flush=True)
            comes_back(d, 1, 2, "d")
            print("PASS a window and its dialog come back once", flush=True)
            red_button(d, 0)
            print("PASS the red button of the last window keeps the program, and Quit ends it", flush=True)
            stays_open(d, 2)
            print("PASS a program that computes stays open", flush=True)

        probe(tmp, esp, model_disk=disk, exercise=run)


if __name__ == "__main__":
    main()
