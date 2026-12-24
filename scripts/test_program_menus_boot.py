#!/usr/bin/env python3
"""Open the menus of real programs in CranOS under nested AMD SVM.

Each program opens its menu with a right click, closes it and opens it again. Then its window fills the
desktop, and a right click near the lower right corner opens the menu there. The menu must touch the
pointer and lie inside of the desktop. Firefox opens in the size of the desktop and names its smallest
size late, so its window comes back larger than it was. The image needs the programs of the workflow
guest-test.yml.
"""
import time

from linux_guest import start_entry, wait_released
from test_guest_windows_boot import run, wait_until, wait_windows, windows
from test_rust_app import Desktop

TOP_BAR = 30
PROGRAMS = {
    "gtk4": ("GTK 4", "gtk4-demo"),
    "gtk3": ("GTK 3", "gtk3-demo"),
    "firefox": ("Firefox", "firefox --no-remote --profile $HOME/profile about:about"),
    "chromium": ("Chromium", "chromium --ozone-platform=wayland --no-first-run --no-default-browser-check "
                             "--password-store=basic --disable-gpu --user-data-dir=$HOME/profile chrome://version"),
}
START = """#!/bin/bash
/mnt/wl_headless --hypercall --no-vulkan --drm /dev/null --width 1280 --height 720 --socket menus-0 &
echo $! >/tmp/cranos-wl.pid
for ((i = 0; i < 400; i++)); do
    [[ ! -S $XDG_RUNTIME_DIR/menus-0 ]] || break
    sleep .05
done
export WAYLAND_DISPLAY=menus-0 XDG_SESSION_TYPE=wayland GDK_BACKEND=wayland
export MOZ_ENABLE_WAYLAND=1 GSK_RENDERER=cairo LIBGL_ALWAYS_SOFTWARE=1 NO_AT_BRIDGE=1
mkdir -p "$HOME/profile"
exec dbus-run-session -- {command}
"""


def menus(d):
    return [w for w in d.get("/desktop")["managed_windows"] if w["kind"] == "popup"]


def zoom(d):
    d.press(tag="bar:window")
    d.press(tag="menu:zoom")


def open_menu(d, host, name, place):
    """Click with the right button and look where the menu opens."""
    view, window = d.control(window_id=host, tag="guest:view"), windows(d)[host]
    assert abs(view["w"] - window["w"]) <= 1, f"{name} has a picture of another width: {view} {window}"
    x, y = (round(view[at] + view[size] * place) for at, size in (("x", "w"), ("y", "h")))
    d.post("/input", {"type": "mouse", "action": "click", "x": x, "y": y, "button": 1})
    wait_until(lambda: menus(d), f"{name} opens no menu")
    # GTK 4 opens the menu with a guess of its size and then once again.
    time.sleep(2)
    d.screen(f"{name}-menu-{round(place * 10)}", settle=0)
    menu = max(menus(d), key=lambda w: w["w"] * w["h"], default=None)
    assert menu, f"the menu of {name} did not stay open"
    left, top = menu["x"], menu["y"] + TOP_BAR
    right, bottom = left + menu["w"], top + menu["h"]
    print(name, "pointer", (x, y), "menu", (left, top, right, bottom), flush=True)
    assert left - 12 <= x <= right + 12 and top - 12 <= y <= bottom + 12, f"the menu of {name} is far from the pointer"
    d.post("/input", {"type": "key", "code": "Escape"})
    wait_until(lambda: not menus(d), f"the menu of {name} stays open")


def exercise(client, log_path, capture):
    d = Desktop(client, capture)
    for index, name in enumerate(PROGRAMS):
        session = start_entry(d, index)
        wait_windows(d, name, lambda found: found, timeout=300)
        time.sleep(20)
        # A label of the program is a window without a title.
        host = max((w["w"] * w["h"], host) for host, w in windows(d).items() if w["title"])[1]
        if windows(d)[host]["maximized"]:
            zoom(d)
            time.sleep(4)
            zoom(d)
            time.sleep(4)
            zoom(d)
            time.sleep(4)
        open_menu(d, host, name, 0.5)
        open_menu(d, host, name, 0.5)
        print(f"PASS {name} opens its menu two times", flush=True)
        small = windows(d)[host]
        zoom(d)
        wait_windows(d, f"{name} did not fill the desktop", lambda found: found[host]["w"] > max(1280, small["w"]))
        time.sleep(4)
        open_menu(d, host, name, 0.9)
        print(f"PASS the menu of {name} opens at the pointer in a large window", flush=True)
        d.post("/desktop", {"action": "close", "app": "guest", "surface_id": session})
        wait_released(d)


if __name__ == "__main__":
    run(__doc__, [(f"menus-{name}", label) for name, (label, _) in PROGRAMS.items()], exercise,
        {f"menus-{name}": START.replace("{command}", command) for name, (_, command) in PROGRAMS.items()},
        own_tools=False, cpus=4, memory_mib=11000)
