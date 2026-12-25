#!/usr/bin/env python3
"""A window shows the newest picture of its program after each new drawing of the desktop.

The desktop copies most pictures of a program straight to the screen. This test makes the desktop draw the
window again after such a copy: with the other look, with another size, and with a picture that the window had
before the copy. The machine is the same as in test_guest_windows_boot.py."""
import struct
import time

from linux_guest import start_entry, wait_released
from test_guest_windows_boot import run, wait_windows, windows
from test_program_look_boot import look
from test_rust_app import Desktop

COLORS = [(0x2f, 0x6f, 0xde), (0x2e, 0x9e, 0x6b), (0xb0, 0x66, 0x2e)]


def exercise(client, log_path, capture):
    d = Desktop(client, capture)
    failed = []

    def shown(name):
        """The number of the color of the window beside the pointer."""
        bmp = d.screen(name, settle=0)
        view = d.control(window_id=host, tag="guest:view")
        x, y = round(view["x"] + view["w"] / 4), round(view["y"] + view["h"] / 4)
        start, (width, height) = struct.unpack_from("<I", bmp, 10)[0], struct.unpack_from("<ii", bmp, 18)
        at = start + ((width * 3 + 3) & ~3) * (height - 1 - y if height > 0 else y) + 3 * x
        color = bmp[at + 2], bmp[at + 1], bmp[at]
        return COLORS.index(color) if color in COLORS else color

    def key(code):
        d.post("/input", {"type": "key", "code": code})

    def becomes(number, name, seconds=5):
        end = time.monotonic() + seconds
        while (color := shown(name)) != number and time.monotonic() < end:
            time.sleep(0.05)
        print(f"{name}: color {color}, the program has {number}", flush=True)
        if color != number:
            failed.append(name)

    def stays(number, name):
        """The desktop needs some frames for its own change."""
        time.sleep(1)
        becomes(number, name, 0)

    look(d, "dark")
    session = start_entry(d, 0)
    [host] = wait_windows(d, "one window", lambda ws: len(ws) == 1 and ws)
    d.click(d.center(d.control(window_id=host, tag="guest:view")))
    becomes(0, "first picture")
    now = 0

    def next_copy(name):
        """The next picture goes straight to the screen. The desktop does no copy while it shows a message."""
        nonlocal now
        d.click(d.center(d.control(window_id=host, tag="guest:view")))
        end = time.monotonic() + 30
        while True:
            time.sleep(1)
            key("a")
            now = (now + 1) % 3
            becomes(now, name)
            window = windows(d)[host]
            if window["scene_seq"] < window["commit_seq"]:
                return
            assert time.monotonic() < end, f"no copy: {window}"

    next_copy("copy")
    look(d, "light")
    stays(now, "other look")

    next_copy("copy before another size")
    d.press(window_id=host, tag="window:zoom")
    wait_windows(d, "large window", lambda ws: ws[host]["maximized"])
    stays(now, "large window")
    d.press(window_id=host, tag="window:zoom")
    wait_windows(d, "first size", lambda ws: not ws[host]["maximized"])
    stays(now, "first size")

    def color_before(name):
        """The picture comes while a panel is open, so it takes the way through the scene."""
        nonlocal now
        d.click(d.center(d.control(window_id=host, tag="guest:view")))
        key("t")
        d.press(tag="bar:control")
        d.control(tag="control:network", reachable=True)
        now = (now + 2) % 3
        time.sleep(1.5)
        becomes(now, name)
        d.press(tag="bar:control")

    color_before("scene")
    next_copy("copy after the scene")
    color_before("same picture as the scene")

    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": session})
    wait_released(d)
    assert not failed, failed
    print("PASS each window shows the newest picture of its program", flush=True)


if __name__ == "__main__":
    run(__doc__, [("colors", "Colors")], exercise)
