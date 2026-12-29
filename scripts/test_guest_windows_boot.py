#!/usr/bin/env python3
"""Boot a guest that opens three windows with the same title. Use and close them.

The guest runs the display server of the Linux bundle and a small client. Both need no
GPU. The test selects a window by its ID, clicks the real control of this window and
proves with the title of the other window that the other window still takes input. It
runs on Linux with KVM, a C compiler, wayland-scanner and debugfs. The X11
bridge needs the development files for X11, Xtst and Xdamage."""
import argparse
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from cranos_ctl import CranosClient
from linux_guest import start_entry, surfaces, wait_released
from make_usb_image import build_image
from test_dock_boot import USUAL, Dock, tag as dock_tag
from test_dock_boot import wait as wait_until
from test_ext4_boot import build_gpt_ext4_disk
from test_rust_app import Desktop
from test_shell_boot import TEARDOWN, ends
from test_task_boot import probe

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "linux_app"))
from build import build_compositor  # noqa: E402

START = """#!/bin/bash
set -euo pipefail
/mnt/wl_headless --hypercall --no-vulkan --drm /dev/null --width 1280 --height 720 --socket twins-0 &
echo $! >/tmp/cranos-wl.pid
for ((i = 0; i < 200; i++)); do
    [[ ! -S $XDG_RUNTIME_DIR/twins-0 ]] || break
    sleep .05
done
WAYLAND_DISPLAY=twins-0 /mnt/twins {arguments}
"""


# Both programs run in one guest. Its display server listens before they start.
SHARED = """#!/bin/bash
# A child of the program must die from SIGPIPE even though the supervisor ignores it.
(kill -PIPE "$BASHPID")
[[ $? == 141 ]] || exit 1
exec /mnt/twins {arguments}
"""

NO_WINDOW = "#!/bin/bash\nexec sleep 1000\n"
SCRIPTS = {
    "left": SHARED.replace("{arguments}", "own"), "right": SHARED.replace("{arguments}", ""),
    "timer": NO_WINDOW, "alarm": NO_WINDOW,
    "backup": NO_WINDOW.replace("exec", "trap '' TERM\nexec"),
}

# The shared guest starts its display server only with a GPU file. This test has no GPU, so a null
# device takes the name of the file, and the server gets the same options as in `START`.
NO_GPU_GROUP = """#!/bin/bash
mkdir -p /dev/dri
ln -sfn /dev/null /dev/dri/renderD128
exec /mnt/cranos_zygote.bin "$@"
"""
NO_GPU_SERVER = """#!/bin/bash
exec /mnt/wl_headless.bin "$@" --no-vulkan --drm /dev/null
"""


# A file takes the place of the graphics card, and the guest finds a driver for it. A program that has this
# file open keeps the guest from a copy of its memory.
WITH_CARD = """#!/bin/bash
if [[ $1 == --live-session ]]; then
    mkdir -p /dev/dri
    : >/dev/dri/card1
    chmod 666 /dev/dri/card1
    mount -t tmpfs none /sys/bus/virtio/drivers
    mkdir -p /sys/bus/virtio/drivers/virtio_gpu/virtio9
fi
exec /mnt/cranos_snap_wait.bin "$@"
"""


def build_client(build, source=HERE / "guest_windows" / "twins.c", libraries=("-lxkbcommon",)):
    protocols = {
        "xdg-shell": "stable/xdg-shell/xdg-shell.xml",
        "xdg-decoration-unstable-v1":
            "unstable/xdg-decoration/xdg-decoration-unstable-v1.xml",
        "xdg-dialog-v1": "staging/xdg-dialog/xdg-dialog-v1.xml",
    }
    sources = []
    for name, path in protocols.items():
        xml = Path("/usr/share/wayland-protocols") / path
        header, code = build / f"{name}-client-protocol.h", build / f"{name}-client.c"
        subprocess.run(["wayland-scanner", "client-header", xml, header], check=True)
        subprocess.run(["wayland-scanner", "private-code", xml, code], check=True)
        sources.append(code)
    client = build / source.stem
    subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{build}", source, *sources, "-o", client,
                    "-lwayland-client", *libraries], check=True)
    return client


def add_files(image, files):
    """Write files into an ext4 image without a mount. The key is the path in the image."""
    for path, source in files.items():
        for command in (f"rm {path}", f"write {source} {path}",
                        f"set_inode_field {path} mode 0100755"):
            subprocess.run(["debugfs", "-w", "-R", command, image],
                           check=True, capture_output=True, text=True)
        size = subprocess.run(["debugfs", "-R", f"stat {path}", image],
                              check=True, capture_output=True, text=True).stdout
        assert f"Size: {source.stat().st_size}" in size, (path, size)


def libraries(binary, names):
    """Return the files of the shared libraries that the bundle does not hold."""
    found = {}
    for line in subprocess.check_output(["ldd", binary], text=True).splitlines():
        name = line.split()[0]
        if name.startswith(names):
            found[f"/usr/lib/{name}"] = Path(line.split("=>")[1].split()[0]).resolve()
    assert len(found) == len(names), found
    return found


def windows(d):
    return {w["host_id"]: w for w in d.get("/vm/window").get("v2_windows", [])}


def wait_windows(d, label, ready, timeout=60):
    end = time.monotonic() + timeout
    while not (found := ready(windows(d))):
        assert time.monotonic() < end, (label, d.get("/vm/window"))
        time.sleep(0.05)
    return found


# Height of the title bar that the desktop draws on each window of a program, with the line below it.
BAR = 29


def body(window):
    """Size of the picture of the program in its window."""
    return window["w"], window["h"] - (0 if window["fullscreen"] else BAR)


def headset(d, press, label, ready):
    """Send one press from the menu that CranVR shows in the headset, then wait for its effect.

    The desktop reads these presses while a headset grant is active. The reply does not tell what
    the desktop did."""
    d.post("/vr/desktop/grant", {})
    try:
        d.post("/vr/menu/request", {"action": "run", **press(d)})
        return wait_windows(d, label, ready)
    finally:
        d.post("/vr/desktop/revoke", {})


def focus_button(host):
    """The "Focus" button of one window in the menu. The menu names the window by its title."""
    def press(d):
        title, end = windows(d)[host]["title"], time.monotonic() + 10
        while not (found := [
                button["press"] for page in d.get("/vr/menu")["pages"] for item in page["items"]
                if item.get("title") == title for button in item.get("buttons", [])
                if (button.get("press") or {}).get("id") == "window.focus"]):
            assert time.monotonic() < end, (title, d.get("/vr/menu"))
            time.sleep(0.05)
        return found[0]
    return press


def numbers(window):
    """The numbers in the title of the program: keys, active, maximized, width, height."""
    return tuple(int(word) for word in window["title"].replace("x", " ").split() if word.isdigit())


def slow_program(d):
    """A window goes to another size and back before its program answers. The late picture of the
    other size must not move the window. A size that the program chooses later still counts."""
    def wait(label, ready):
        return wait_windows(d, label, ready)

    def mouse(action, x, y):
        d.post("/input", {"type": "mouse", "action": action, "x": round(x), "y": round(y)})

    def idle(size, active=1):
        wait(f"answer {size}", lambda ws: numbers(ws[host])[1:] == (active, 0, *size))

    def same_window(label):
        """Follow the late pictures. The title tells the size of each of them."""
        seen, end, last = [(480, 300)], time.monotonic() + 20, None
        while last is None or time.monotonic() < last:
            now = windows(d)[host]
            assert all(now[side] == before[side] for side in ("x", "y", "w", "h", "maximized")), (
                label, seen, before, now)
            size = numbers(now)[3:]
            if size != seen[-1]:
                seen.append(size)
            if last is None and len(seen) > 2 and size == seen[0]:
                last = time.monotonic() + 1.5
            assert time.monotonic() < end, (label, seen, now)
        assert max(seen) > seen[0], (label, seen)
        print(f"{label}: late pictures {seen}", flush=True)

    session = start_entry(d, 2)
    [host] = wait("one window", lambda ws: len(ws) == 1 and ws)
    d.click(d.center(d.control(window_id=host, tag="guest:view")))
    idle((480, 300))
    before = windows(d)[host]

    d.press(window_id=host, tag="window:zoom")
    wait("maximized window", lambda ws: ws[host]["maximized"])
    d.press(window_id=host, tag="window:zoom")
    wait("restored window", lambda ws: not ws[host]["maximized"])
    same_window("quick maximize and restore")

    view = d.control(window_id=host, tag="guest:view")
    corner = view["x"] + view["w"] - 6, view["y"] + view["h"] - 6
    mouse("down", *corner)
    mouse("move", corner[0] + 160, corner[1] + 120)
    wait("larger window", lambda ws: ws[host]["w"] > before["w"])
    time.sleep(0.1)
    mouse("move", *corner)
    wait("first size", lambda ws: ws[host]["w"] == before["w"])
    mouse("up", *corner)
    same_window("drag there and back")

    # The next size is the choice of the program. It stays when the focus goes away and returns.
    d.post("/input", {"type": "key", "code": "g"})
    wait("own size", lambda ws: ws[host]["w"] == 520 and ws[host]["h"] == before["h"] + 40)
    idle((520, 340))
    d.post("/desktop", {"action": "open", "app": "files"})
    idle((520, 340), active=0)
    d.post("/desktop", {"action": "close", "app": "files"})
    d.click(d.center(d.control(window_id=host, tag="guest:view")))
    idle((520, 340))
    assert windows(d)[host]["w"] == 520, windows(d)

    # A desktop-decorated window also enters full screen without a title bar and returns on Escape.
    d.post("/input", {"type": "key", "code": "f"})
    fs = wait("slow full screen", lambda ws: ws[host]["fullscreen"] and " full" in ws[host]["title"] and ws)[host]
    wait("slow full frame", lambda ws: numbers(ws[host])[3:] == (fs["w"], fs["h"]))
    view = d.control(window_id=host, tag="guest:view", reachable=True)
    assert (round(view["x"]), round(view["y"]), round(view["w"]), round(view["h"])) == (
        0, 0, round(fs["w"]), round(fs["h"])), (view, fs)
    assert not d.controls(window_id=host, tag="window:title"), "title bar shown in full screen"
    assert not d.controls(tag="dock:launcher"), "dock shown over full-screen window"
    assert not d.controls(tag="bar:clock", reachable=True), "menu bar reachable over full-screen window"
    d.post("/input", {"type": "key", "code": "Escape"})
    wait("slow exits full screen", lambda ws: not ws[host]["fullscreen"] and " full" not in ws[host]["title"])
    idle((520, 340))
    assert windows(d)[host]["w"] == 520 and windows(d)[host]["h"] == before["h"] + 40, windows(d)
    assert d.controls(window_id=host, tag="window:title", reachable=True), "title bar did not return"
    assert d.controls(tag="dock:launcher", reachable=True), "dock did not return"
    assert d.controls(tag="bar:clock", reachable=True), "menu bar did not return"

    d.screen("slow-program")
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": session})
    wait_released(d)
    print("PASS late pictures of a slow program did not move its window", flush=True)


def first_size(d):
    """A program can show a picture of one point before its first real one. The window opens with the
    real picture, and the program never hears the small size."""
    def start(index):
        session, began = start_entry(d, index), time.monotonic()
        [(host, window)] = wait_windows(d, "one window", lambda ws: len(ws) == 1 and [*ws.items()])
        return session, host, window, time.monotonic() - began

    def size(host):
        return body(windows(d)[host])

    def stays(host, wanted):
        """The window has this size, and the program has it too."""
        wait_windows(d, f"size {wanted}", lambda ws: (size(host), numbers(ws[host])[3:]) == (wanted, wanted))
        time.sleep(1)
        assert (size(host), numbers(windows(d)[host])[3:]) == (wanted, wanted), windows(d)

    def close(session):
        d.post("/desktop", {"action": "close", "app": "guest", "surface_id": session})
        wait_released(d)

    session, host, window, _ = start(6)
    assert body(window) == (900, 600), window
    stays(host, (900, 600))
    d.screen("late-picture")
    close(session)
    print("PASS a window opened with the first real picture of its program", flush=True)

    # The program asked for the whole desktop before its first real picture. Zoom in the menu bar gives
    # the window the size of this picture and not that of the first point.
    session, host, _, _ = start(7)
    wait_windows(d, "a large window", lambda ws: ws[host]["maximized"] and numbers(ws[host])[2:4] == (1, ws[host]["w"]))
    large = size(host)
    assert large[0] > 900, large
    for wanted, maximized in (((900, 600), 0), (large, 1), ((900, 600), 0)):
        d.press(tag="bar:window")
        d.press(tag="menu:zoom")
        stays(host, wanted)
        assert numbers(windows(d)[host])[2] == maximized, windows(d)
    close(session)
    print("PASS Zoom in the menu bar changed the size of a Linux window", flush=True)

    session, host, window, seconds = start(8)
    assert body(window) == (160, 64) and seconds > 3, (window, seconds)
    assert numbers(windows(d)[host])[3:] == (40, 30), windows(d)
    close(session)
    print("PASS a very small program got its window later", flush=True)

    session, host, window, _ = start(9)
    assert window["w"] == 960 and window["h"] >= 480, window
    stays(host, body(window))
    close(session)
    print("PASS a program that came back as a flat strip got the usual size", flush=True)


def own_title_bar(d):
    """A program can draw a title bar and buttons of its own. The desktop puts its bar above them, as
    for each other program. The bar of the desktop and the buttons of the program both work."""
    def wait(label, ready):
        return wait_windows(d, label, ready)

    def state(host):
        return numbers(windows(d)[host])

    def shows(host, *numbers):
        wait(f"{host} shows {numbers}", lambda ws: state(host)[:len(numbers)] == numbers)

    def button(host, from_right):
        # A message covers the buttons of a large window for some seconds.
        wait("no message", lambda ws: not d.controls(window="__toast"))
        view = d.control(window_id=host, tag="guest:view", reachable=True)
        d.click((round(view["x"] + view["w"]) - 32 * from_right + 16, round(view["y"]) + 16))

    def key(code):
        d.post("/input", {"type": "key", "code": code})

    session = start_entry(d, 1)
    [host] = wait("one window", lambda ws: len(ws) == 1 and ws)
    buttons = [d.control(window_id=host, tag=f"window:{name}", reachable=True)
               for name in ("close", "minimize", "zoom")]
    assert [b["x"] for b in buttons] == sorted(b["x"] for b in buttons), buttons
    view = d.control(window_id=host, tag="guest:view")
    d.click(d.center(view))
    shows(host, 0, 1, 0)
    d.screen("own-bar")

    # The bar of the desktop moves the window. The program gets no part of these clicks.
    before = windows(d)[host]
    assert body(before) == (480, 300) == (round(view["w"]), round(view["h"])), (before, view)
    x, y = d.center(d.control(window_id=host, tag="window:title"))
    for action, dx, dy in (("down", 0, 0), ("move", 60, 40), ("up", 60, 40)):
        d.post("/input", {"type": "mouse", "action": action, "x": x + dx, "y": y + dy})
        time.sleep(0.1)
    # The mouse has 32768 steps over the screen, so its way is not exactly 60 and 40 points long.
    wait("moved window", lambda ws: abs(ws[host]["x"] - before["x"] - 60) <= 1
         and abs(ws[host]["y"] - before["y"] - 40) <= 1)

    # A double click on the bar and the green button both fill the desktop and give the size back.
    before = windows(d)[host]
    for press in (lambda: [d.click((x + 60, y + 40)) for _ in range(2)],
                  lambda: d.press(window_id=host, tag="window:zoom")):
        press()
        large = wait("maximized window", lambda ws: ws[host]["maximized"] and ws)[host]
        shows(host, 0, 1, 1, *body(large))
        d.press(window_id=host, tag="window:zoom")
        shows(host, 0, 1, 0, *body(before))
        after = windows(d)[host]
        assert [after[side] for side in "xywh"] == [before[side] for side in "xywh"], (before, after)

    # The button of the program moves the window into the dock. The program learns that it lost
    # the focus. After the return it has the focus, draws again and gets the keys.
    before = windows(d)[host]
    button(host, 2)
    wait("minimized window", lambda ws: ws[host]["minimized"] and not ws[host]["focused"])
    shows(host, 0, 0, 0)
    assert not d.controls(window_id=host), "the minimized window is still on the desktop"
    d.press(tag=f"dock:minimized:window:{host}")
    wait("restored window", lambda ws: ws[host]["focused"] and not ws[host]["minimized"])
    shows(host, 0, 1, 0)
    after = wait("a new frame", lambda ws: ws[host]["commit_seq"] > before["commit_seq"] and ws)[host]
    assert [after[side] for side in "xywh"] == [before[side] for side in "xywh"], (before, after)
    key("a")
    shows(host, 1, 1, 0)

    # The other button fills the desktop. The same button returns to the size before.
    button(host, 1)
    shows(host, 1, 1, 1)
    large = windows(d)[host]
    assert (large["x"], large["y"]) == (0, 0) and large["w"] > before["w"], (before, large)
    wait("a large frame", lambda ws: state(host)[3:] == body(large))
    # The pointer left the dock. The label of its icon is gone too, also after the window came back
    # from there.
    end = time.monotonic() + 10
    while d.controls(tag="dock:label"):
        assert time.monotonic() < end, "the label of the dock stays"
        time.sleep(0.05)
    d.screen("own-bar-maximized")
    button(host, 2)
    wait("minimized large window", lambda ws: ws[host]["minimized"])
    d.press(tag=f"dock:minimized:window:{host}")
    shows(host, 1, 1, 1, *body(large))
    button(host, 1)
    shows(host, 1, 1, 0, *body(before))
    after = windows(d)[host]
    assert [after[side] for side in "xywh"] == [before[side] for side in "xywh"], (before, after)

    # Full screen covers both the menu bar and the dock; Escape returns without leaking a key.
    key("f")
    fs = wait("full screen", lambda ws: ws[host]["fullscreen"] and " full" in ws[host]["title"] and ws)[host]
    assert (fs["x"], fs["y"]) == (0, 0) and fs["h"] > large["h"] and not fs["maximized"], (large, fs)
    shows(host, 1, 1, 0, fs["w"], fs["h"])
    view = d.control(window_id=host, tag="guest:view", reachable=True)
    assert (round(view["x"]), round(view["y"]), round(view["w"]), round(view["h"])) == (
        0, 0, round(fs["w"]), round(fs["h"])), (view, fs)
    assert not d.controls(tag="dock:launcher"), "dock shown over full-screen window"
    assert not d.controls(tag="bar:clock", reachable=True), "menu bar reachable over full-screen window"
    d.screen("own-bar-fullscreen")
    key("Escape")
    wait("exited full screen on Escape",
         lambda ws: not ws[host]["fullscreen"] and " full" not in ws[host]["title"])
    shows(host, 1, 1, 0, *body(before))
    after = windows(d)[host]
    assert [after[side] for side in "xywh"] == [before[side] for side in "xywh"], (before, after)
    assert d.controls(tag="dock:launcher", reachable=True), "dock did not return after Escape"
    assert d.controls(tag="bar:clock", reachable=True), "menu bar did not return after Escape"

    # Full screen from maximized returns to maximized on the program's second (unset) request.
    button(host, 1)
    shows(host, 1, 1, 1, *body(large))
    key("f")
    wait("full screen from maximized",
         lambda ws: ws[host]["fullscreen"] and not ws[host]["maximized"] and " full" in ws[host]["title"])
    shows(host, 1, 1, 0, fs["w"], fs["h"])
    assert not d.controls(tag="dock:launcher"), "dock shown over full-screen window"
    key("f")
    wait("unset full screen returns to maximized",
         lambda ws: not ws[host]["fullscreen"] and ws[host]["maximized"] and " full" not in ws[host]["title"])
    shows(host, 1, 1, 1, *body(large))
    assert d.controls(tag="dock:launcher", reachable=True), "dock did not return after unset_fullscreen"
    button(host, 1)
    shows(host, 1, 1, 0, *body(before))
    after = windows(d)[host]
    assert [after[side] for side in "xywh"] == [before[side] for side in "xywh"], (before, after)

    # The program changes its size on its own. The window follows. The size stays when the focus
    # moves to a dialog, although the last request of the desktop named the size before.
    key("g")
    shows(host, 1, 1, 0, 520, 340)
    wait("a larger window", lambda ws: body(ws[host]) == (520, 340))

    # A dialog that blocks the window asks for the dock. Both go there and come back together.
    # The dialog has the focus before and after.
    key("d")
    both = wait("the dialog", lambda ws: len(ws) == 2 and ws)
    [dialog] = both.keys() - {host}
    wait("focus of the dialog", lambda ws: ws[dialog]["focused"])
    shows(dialog, 0, 1, 0)
    shows(host, 1, 0, 0, 520, 340)

    # The dialog keeps its size and its place. Its next key proves that the desktop handled the
    # request before it.
    small, owner = (windows(d)[one] for one in (dialog, host))
    assert body(small) == (240, 160), small
    assert abs(small["x"] - owner["x"] - (owner["w"] - 240) / 2) <= 1 and small["y"] > owner["y"], (small, owner)
    button(dialog, 1)
    key("f")
    for count in (1, 2):
        key("a")
        shows(dialog, count, 1, 0, *body(small))
    after = windows(d)[dialog]
    assert [after[side] for side in "xywh"] == [small[side] for side in "xywh"], (small, after)
    assert not windows(d)[dialog]["fullscreen"], windows(d)
    assert not windows(d)[host]["maximized"] and not windows(d)[host]["fullscreen"], windows(d)
    d.screen("small-dialog")

    # The dialog takes a larger size on its own. Its window follows.
    key("g")
    wait("a larger dialog", lambda ws: body(ws[dialog]) == (300, 220))
    shows(dialog, 2, 1, 0, 300, 220)

    button(dialog, 2)
    wait("minimized windows", lambda ws: all(w["minimized"] for w in ws.values()))
    assert not d.controls(tag=f"dock:minimized:window:{dialog}"), "the dialog has its own icon"
    d.press(tag=f"dock:minimized:window:{host}")
    wait("restored dialog", lambda ws: ws[dialog]["focused"]
         and not any(w["minimized"] for w in ws.values()))
    key("a")
    shows(dialog, 3, 1)
    shows(host, 1, 0)

    # A person with a headset chooses the blocked window. The same happens as with the dock.
    button(dialog, 2)
    wait("minimized windows", lambda ws: all(w["minimized"] for w in ws.values()))
    headset(d, focus_button(host), "dialog in the headset",
            lambda ws: ws[dialog]["focused"] and not any(w["minimized"] for w in ws.values()))
    key("a")
    shows(dialog, 4, 1)
    shows(host, 1, 0)
    key("q")
    wait("the window after its dialog", lambda ws: dialog not in ws and ws[host]["focused"])

    # The window fills the desktop while the program names a smallest size. The older size is smaller, so
    # the window comes back in the smallest size.
    d.press(window_id=host, tag="window:zoom")
    shows(host, 1, 1, 1, *body(large))
    key("m")
    key("a")
    shows(host, 2, 1, 1)
    d.press(window_id=host, tag="window:zoom")
    shows(host, 2, 1, 0, 640, 420)
    assert body(windows(d)[host]) == (640, 420), windows(d)
    key("q")
    wait("no window", lambda ws: not ws)
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": session})
    wait_released(d)
    print("PASS a program with its own title bar used the dock and the whole desktop", flush=True)


def icon_tags(dock):
    return [icon["tag"] for icon in dock.icons()]


def kept_in_dock(d, twins):
    """Keep a running program in the dock. Its three windows then have one icon together."""
    dock, program = Dock(d), "dock:container:desktop/twins"
    first, second, third = hosts = sorted(twins)
    usual = ["dock:launcher", *map(dock_tag, USUAL)]
    alone = usual + [f"dock:window:{host}" for host in hosts]

    def shows(*tags):
        wait_until(lambda: sorted(icon_tags(dock)) == sorted(tags), lambda: (tags, icon_tags(dock)))

    def focused(host):
        wait_windows(d, f"focus of {host}", lambda ws: ws[host]["focused"] and not ws[host]["minimized"])
        d.control(tag="window:title", window_id=host, reachable=True)

    shows(*alone)
    title = twins[first]["title"]
    assert dock.menu(f"dock:window:{first}") == {
        f"item:window:{first}": title, "item:dock": "Keep in Dock", "item:startup": "Open at Startup",
        "item:quit": "Close Window"}
    dock.choose("item:dock")
    shows(*usual, program)
    assert dock.saved()[-1] == "container:desktop/twins", dock.saved()

    # A click brings the highest window of the program to the front, over a window of the desktop.
    d.click(d.center(d.control(tag="window:title", window_id=second)))
    focused(second)
    d.post("/desktop", {"action": "open", "app": "files"})
    wait_windows(d, "no focus", lambda ws: not any(w["focused"] for w in ws.values()))
    d.press(tag=program)
    focused(second)
    d.post("/desktop", {"action": "close", "app": "files"})

    # The menu names each window. It opens the chosen one.
    commands = dock.menu(program)
    # The text at the right of "Quit" tells that the program does not continue.
    assert re.findall(r"\w+", commands.pop("item:quit")) == ["Quit", "Starts", "new"], commands
    assert commands == {
        **{f"item:window:{host}": title for host in hosts}, "item:dock": "Remove from Dock",
        "item:startup": "Open at Startup"}, commands
    d.screen("kept-program-menu")
    dock.choose(f"item:window:{first}")
    focused(first)

    # A minimized window has its own icon at the right. The icon of the program keeps the others.
    d.press(window_id=first, tag="window:minimize")
    shows(*usual, program, f"dock:minimized:window:{first}")
    d.press(tag=program)
    assert windows(d)[first]["minimized"], windows(d)
    for host in (second, third):
        d.press(window_id=host, tag="window:minimize")
    shows(*usual, program, *(f"dock:minimized:window:{host}" for host in hosts))
    d.press(tag=program)
    wait_windows(d, "one window", lambda ws: sum(not w["minimized"] for w in ws.values()) == 1)
    for host, window in windows(d).items():
        if window["minimized"]:
            d.press(tag=f"dock:minimized:window:{host}")
            focused(host)

    # Without its place in the dock each window has an icon again.
    dock.menu(program)
    dock.choose("item:dock")
    shows(*alone)
    print("PASS a program kept in the dock has one icon for its three windows", flush=True)


def shared_guest(d):
    """Two programs run in one guest. The dock tells their windows apart."""
    dock, left, right = Dock(d), "dock:container:desktop/left", "dock:container:desktop/right"
    d.post("/config", {"dock": ["container:desktop/right", "container:desktop/left"]})
    wait_until(lambda: icon_tags(dock) == ["dock:launcher", right, left], lambda: icon_tags(dock))

    def rows(tag):
        """Windows in the menu of an icon."""
        found = {int(name.rsplit(":", 1)[1]) for name in dock.menu(tag) if name.startswith("item:window:")}
        d.post("/input", {"type": "key", "code": "Escape"})
        wait_until(lambda: not d.controls(window="__dock_menu"), "the menu stays open")
        return found

    # The guest runs without a program at first. The requests below add one each. A click on the icon
    # of a program without a GPU asks for X11, which has no windows of its own here.
    def start(program):
        reply = d.post("/zygote/spawn", {"group": "pair", "program": program, "label": program.title()})
        assert reply["ok"], reply

    def running():
        return [a["program"] for g in d.get("/zygote/status")["groups"] for a in g["apps"]
                if a["state"] == "running"]

    d.post("/zygote/warm", {"group": "pair", "image": "desktop", "venus": False, "web": False})
    wait_until(lambda: any(g["ready"] for g in d.get("/zygote/status")["groups"]),
               lambda: d.get("/zygote/status"), timeout=60)
    start("left")
    [own] = wait_windows(d, "the left window", lambda ws: len(ws) == 1 and ws)
    start("right")
    both = wait_windows(d, "all windows", lambda ws: len(ws) == 4 and ws)
    state = d.get("/vm/window")
    assert len(state["sessions"]) == 1, state["sessions"]
    assert len({w["launch_id"] for w in both.values()}) == 2, both
    others = both.keys() - {own}
    assert icon_tags(dock) == ["dock:launcher", right, left], icon_tags(dock)
    assert rows(left) == {own} and rows(right) == others, (both, rows(left), rows(right))
    d.screen("shared-guest")
    for tag, group in ((left, {own}), (right, others), (left, {own})):
        d.press(tag=tag)
        wait_windows(d, tag, lambda ws: any(ws[host]["focused"] for host in group))

    # One program ends and starts again. The other one keeps its windows.
    dock.menu(right)
    dock.choose("item:quit")
    wait_windows(d, "one window", lambda ws: list(ws) == [own])
    assert icon_tags(dock) == ["dock:launcher", right, left], icon_tags(dock)
    wait_until(lambda: running() == ["left"], lambda: d.get("/zygote/status"))
    start("right")
    wait_windows(d, "all windows again", lambda ws: len(ws) == 4)
    assert rows(left) == {own}, windows(d)

    # Programs without windows share the common window when no other program has one. Each has its
    # own icon. The end of one does not end the guest, and the end of the last one does.
    start("timer")
    start("backup")
    wait_until(lambda: sorted(running()) == ["backup", "left", "right", "timer"], running)
    assert icon_tags(dock) == ["dock:launcher", right, left], icon_tags(dock)
    for tag in (left, right):
        dock.menu(tag)
        dock.choose("item:quit")

    def names():
        return {c["label"]: c["tag"] for c in dock.icons() if c["tag"].startswith("dock:guest:")}

    wait_until(lambda: list(names()) == ["Timer", "Backup"], names)
    d.screen("shared-guest-names")
    dock.menu(names()["Timer"])
    dock.choose("item:quit")
    wait_until(lambda: list(names()) == ["Backup"] and running() == ["backup"], names)
    print("PASS two programs in one guest have an own icon each", flush=True)

    def common_window():
        return next(w for w in d.get("/desktop")["windows"] if w["app"] == "guest")

    # A program with windows of its own starts between two programs of the common window. The close
    # of the front one shows the other one.
    group = d.get("/vm/window")["surface_id"]
    twins = start_entry(d, 0)
    wait_windows(d, "three own windows", lambda ws: len(ws) == 3 and any(w["focused"] for w in ws.values()))
    host = next(host for host, window in windows(d).items() if window["focused"])
    d.screen("own-windows-over-common")
    start_entry(d, 5)
    wait_until(lambda: sorted(names()) == ["Alarm", "Backup"], names)

    # The end of a program behind a guest window takes no keys away.
    d.click(d.center(d.control(tag="window:title", window_id=host)))
    wait_windows(d, f"focus of {host}", lambda ws: ws[host]["focused"])
    dock.menu(names()["Alarm"])
    dock.choose("item:quit")
    wait_until(lambda: surfaces(d.get("/vm/window")) == {group, twins}, lambda: d.get("/vm/window"))
    wait_windows(d, f"focus of {host} again", lambda ws: ws[host]["focused"])
    # The common window shows the program that is left, behind the other window.
    assert common_window()["open"] and list(names()) == ["Backup"], (common_window(), names())

    start_entry(d, 5)
    wait_until(lambda: sorted(names()) == ["Alarm", "Backup"], names)
    dock.menu(names()["Alarm"])
    dock.choose("item:quit")
    wait_until(lambda: d.get("/vm/window")["surface_id"] == group and common_window()["open"],
               lambda: (group, twins, d.get("/vm/window"), common_window()))
    assert list(names()) == ["Backup"], names()
    for action in ("focus", "close"):
        d.post("/desktop", {"action": action, "app": "guest", "surface_id": twins})
    wait_until(lambda: surfaces(d.get("/vm/window")) == {group}, lambda: d.get("/vm/window"))
    assert common_window()["open"], common_window()
    print("PASS the common window shows the next program without own windows", flush=True)

    # A person quits both guests of the common window. Backup ignores the request to end, so its
    # guest needs some seconds. Its window stays as long, because a program can show a question.
    start_entry(d, 5)
    wait_until(lambda: sorted(names()) == ["Alarm", "Backup"], names)
    for left, name in ((["Alarm"], "Backup"), ([], "Alarm")):
        dock.menu(names()[name])
        dock.choose("item:quit")
        wait_until(lambda: list(names()) == left, names, timeout=30)
    wait_until(lambda: not surfaces(d.get("/vm/window")) and not common_window()["open"],
               lambda: (d.get("/vm/window"), common_window()))
    wait_released(d)
    d.post("/config", {"dock": USUAL})
    print("PASS two guests of the common window quit", flush=True)


def exercise(client, log_path, capture):
    d = Desktop(client, capture)

    def wait(label, ready, timeout=60):
        return wait_windows(d, label, ready, timeout)

    def title(keys, presses, releases):
        return f"Twin keys {keys} presses {presses} releases {releases}"

    def shows(host, *counts):
        """Wait until the window `host` has exactly these counts of keys, presses and releases."""
        wait(f"{host} shows {counts}", lambda ws: ws[host]["title"] == title(*counts))

    session = start_entry(d, 0)
    twins = wait("three windows", lambda ws: len(ws) == 3 and ws)
    titles = {w["title"] for w in twins.values()}
    assert titles == {title(0, 0, 0)}, twins
    # The desktop shows each picture in its own size, also the small one.
    views = [d.controls(window_id=host, tag="guest:view")[0] for host in twins]
    assert sorted((v["w"], v["h"]) for v in views) == [(220, 120), (480, 300), (480, 300)], views
    # Move the windows apart. Each view and each title bar is then in reach.
    for host, target in zip(sorted(twins), ((420, 300), (1040, 300), (420, 680))):
        x, y = d.center(d.control(window_id=host, tag="window:title"))
        for action, point in (("down", (x, y)), ("move", target), ("up", target)):
            d.post("/input", {"type": "mouse", "action": action, "x": point[0], "y": point[1]})
            time.sleep(0.1)
    d.screen("twins")
    closes = d.controls(tag="window:close", window=titles.pop(), reachable=True)
    assert {c["window_id"]: c["owner"] for c in closes} == {
        host: f"guest:{host}" for host in twins}, closes
    gone, kept, spare = sorted(twins)
    kept_in_dock(d, twins)

    # A desktop window covers them. The dock brings one guest window to the front again.
    d.post("/desktop", {"action": "open", "app": "files"})
    files = d.control(tag="window:title", owner="desktop:files")
    covered = d.controls(tag="window:title", window_id=kept, reachable=True)
    assert not covered, covered
    d.press(tag=f"dock:window:{kept}")
    d.control(tag="window:title", window_id=kept, reachable=True)
    # The menu of the bar belongs to the container only while its window is in front.
    d.control(tag="bar:container", reachable=True)
    d.screen("guest-over-files")
    d.press(tag="bar:control")
    d.control(tag="control:network", reachable=True)
    # The open panel takes the keyboard. The guest stays the front app of the bar.
    d.control(tag="bar:container")
    d.screen("guest-control-center")
    d.press(tag="bar:control")
    d.click(d.center(d.control(tag="window:title", window_id=files["window_id"])))
    assert not d.controls(tag="bar:container"), "the desktop window shows the container menu"
    d.post("/desktop", {"action": "close", "app": "files"})

    # Real input reaches only the window that the pointer selects.
    def use(host, count):
        d.click(d.center(d.control(window_id=host, tag="guest:view")))
        d.post("/input", {"type": "key", "code": "a"})
        shows(host, count, count, count)

    for host, count in ((gone, 1), (kept, 1), (kept, 2)):
        use(host, count)
    counts = windows(d)
    assert counts[gone]["title"] == title(1, 1, 1), counts
    assert counts[kept]["focused"] and not counts[gone]["focused"], counts

    # A click on another window closes the open panel. The next key goes to this window.
    d.press(tag="bar:control")
    d.control(tag="control:network", reachable=True)
    use(gone, 2)
    assert not d.controls(tag="control:network"), "the panel stays open"
    print("PASS a click on a guest window closed the panel, and the window got the next key",
          flush=True)

    # A drag begins in a window and ends above a panel. The window gets the release.
    def mouse(action, point):
        d.post("/input", {"type": "mouse", "action": action, "x": point[0], "y": point[1]})

    start, other = (d.center(d.control(window_id=w, tag="guest:view")) for w in (gone, kept))
    mouse("down", start)
    shows(gone, 2, 3, 2)
    d.post("/desktop", {"action": "power_menu"})
    above = d.center(d.control(tag="control:network", reachable=True))
    mouse("move", above)
    time.sleep(0.5)
    shows(gone, 2, 3, 2)
    mouse("up", above)
    shows(gone, 2, 3, 3)
    d.control(tag="control:network", reachable=True)
    # The key comes after each pointer event. The counts then show a second release too.
    d.press(tag="bar:control")
    d.post("/input", {"type": "key", "code": "a"})
    shows(gone, 3, 3, 3)
    print("PASS a drag that ended above a panel released the button of the window once", flush=True)

    # The same drag without a panel ends above the other window. Only a routed release can
    # reach the first window here.
    mouse("down", start)
    shows(gone, 3, 4, 3)
    middle = tuple((a + b) / 2 for a, b in zip(start, other))
    for point in (middle, other):
        mouse("move", point)
        time.sleep(0.1)
    shows(gone, 3, 4, 3)
    mouse("up", other)
    shows(gone, 3, 4, 4)
    d.post("/input", {"type": "key", "code": "a"})
    shows(gone, 4, 4, 4)
    shows(kept, 2, 2, 2)
    print("PASS a drag across the other window released the button of the first window once",
          flush=True)

    # The question of a restart opens during a drag. It takes the keys.
    mouse("down", start)
    shows(gone, 4, 5, 4)
    d.post("/input", {"type": "key", "code": "Delete", "ctrl": True, "alt": True})
    d.control(tag="restart:cancel")
    d.post("/input", {"type": "key", "code": "a"})
    time.sleep(0.5)
    shows(gone, 4, 5, 4)
    d.post("/input", {"type": "key", "code": "Escape"})
    end = time.monotonic() + 10
    while d.controls(tag="restart:cancel"):
        assert time.monotonic() < end, "Escape did not close the question"
        time.sleep(0.05)
    mouse("up", start)
    shows(gone, 4, 5, 5)
    d.post("/input", {"type": "key", "code": "a"})
    shows(gone, 5, 5, 5)
    print("PASS the question of a restart took the keys during a drag", flush=True)

    # The program closes a window during its drag. The next window gets the keys at once, before
    # the button goes up. A later click there works as before.
    use(kept, 3)
    point = d.center(d.control(window_id=spare, tag="guest:view"))
    mouse("down", point)
    shows(spare, 0, 1, 0)
    d.post("/input", {"type": "key", "code": "q"})
    wait("the next window", lambda ws: spare not in ws and ws[kept]["focused"])
    d.post("/input", {"type": "key", "code": "a"})
    shows(kept, 4, 3, 3)
    mouse("up", point)
    d.click(d.center(d.control(window_id=kept, tag="guest:view")))
    shows(kept, 4, 4, 4)
    print("PASS a window closed during its drag, and the next window got the keys", flush=True)

    # The yellow light moves one window into the dock. The other window takes the keyboard.
    before = windows(d)[kept]
    d.click(d.center(d.control(window_id=kept, tag="window:title")))
    d.press(window_id=kept, tag="window:minimize")
    wait("minimized window", lambda ws: ws[kept]["minimized"] and not ws[kept]["focused"])
    end = time.monotonic() + 10
    while d.controls(window_id=kept):
        assert time.monotonic() < end, "the minimized window is still on the desktop"
        time.sleep(0.05)
    d.control(tag=f"dock:minimized:window:{kept}")
    d.screen("minimized")
    # The next letter needs no click.
    wait("focus of the other window", lambda ws: ws[gone]["focused"])
    d.post("/input", {"type": "key", "code": "a"})
    shows(gone, 6, 5, 5)
    d.click(d.center(d.control(window_id=gone, tag="guest:view")))
    shows(gone, 6, 6, 6)
    shows(kept, 4, 4, 4)
    # The dock brings it back to its place, in front and with the keyboard.
    d.press(tag=f"dock:minimized:window:{kept}")
    wait("restored window", lambda ws: ws[kept]["focused"] and not ws[kept]["minimized"])
    d.control(window_id=kept, tag="window:title", reachable=True)
    after = windows(d)[kept]
    assert [after[key] for key in "xywh"] == [before[key] for key in "xywh"], (before, after)
    d.post("/input", {"type": "key", "code": "a"})
    shows(kept, 5, 4, 4)
    assert not d.controls(tag=f"dock:minimized:window:{kept}")
    # Show Desktop moves both windows away.
    d.post("/desktop", {"action": "minimize_all"})
    wait("free desktop", lambda ws: all(w["minimized"] for w in ws.values()))
    # A person asks for the running program, not for a window. One window comes back.
    def program(d):
        info = d.get("/vm/window")
        return {"id": "cranos.focus",
                "subject": f"binding:{info['instance']}:{info['surface_id']}"}

    headset(d, program, "one window of the program",
            lambda ws: [w["focused"] for w in ws.values() if not w["minimized"]] == [True])
    d.post("/desktop", {"action": "minimize_all"})
    wait("free desktop", lambda ws: all(w["minimized"] for w in ws.values()))
    d.press(tag=f"dock:minimized:window:{gone}")
    wait("restored window", lambda ws: ws[gone]["focused"])
    headset(d, focus_button(kept), "window in the headset",
            lambda ws: ws[kept]["focused"] and not ws[kept]["minimized"])
    d.post("/input", {"type": "key", "code": "a"})
    shows(kept, 6, 4, 4)
    shows(gone, 6, 6, 6)
    print("PASS a guest window went into the dock and came back with its place and input",
          flush=True)

    # Both windows show the same title again before the close.
    for count in (5, 6):
        d.click(d.center(d.control(window_id=kept, tag="guest:view")))
        shows(kept, 6, count, count)
    assert {w["title"] for w in windows(d).values()} == {title(6, 6, 6)}, windows(d)
    d.press(window_id=gone, tag="window:close")
    left = wait("one window", lambda ws: len(ws) == 1 and ws)
    assert list(left) == [kept] and left[kept]["title"] == title(6, 6, 6), left
    assert not d.controls(window_id=gone), "the closed window still has controls"
    d.screen("one-twin")
    use(kept, 7)
    print("PASS closed one of two guest windows with one title, the other took the input",
          flush=True)
    d.press(window_id=kept, tag="window:close")
    wait("no window", lambda ws: not ws)
    # The last window closes its program, so nobody has to close an empty container.
    wait_released(d)
    print("PASS the last window closed its container and released its memory", flush=True)

    # The container ends during a drag. The desktop takes the keys and the pointer back.
    session = start_entry(d, 0)
    front = max(wait("three windows", lambda ws: len(ws) == 3 and ws))
    point = d.center(d.control(window_id=front, tag="guest:view"))
    mouse("down", point)
    shows(front, 0, 1, 0)
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": session})
    wait_released(d)
    assert not windows(d), windows(d)
    d.post("/input", {"type": "key", "code": "Delete", "ctrl": True, "alt": True})
    d.control(tag="restart:cancel")
    mouse("up", point)
    d.press(tag="restart:cancel")
    d.press(tag="bar:control")
    d.control(tag="control:network", reachable=True)
    d.press(tag="bar:control")
    print("PASS the container ended during a drag, and the desktop took the input back", flush=True)
    first_size(d)
    own_title_bar(d)
    slow_program(d)
    shared_guest(d)

    # A Linux window has the keyboard. The first Ctrl+Alt+Delete asks and a held key changes
    # nothing. The desktop sees the release too, so the second press restarts.
    def chord(action):
        d.post("/input", {"type": "key", "code": "Delete", "ctrl": True, "alt": True,
                          "action": action})

    start_entry(d, 0)
    front = max(wait("three windows", lambda ws: len(ws) == 3 and ws))
    use(front, 1)
    for _ in range(3):
        chord("down")
        d.control(tag="restart:cancel")
    time.sleep(0.5)
    shows(front, 1, 1, 1)
    chord("up")
    d.control(tag="restart:cancel")
    assert TEARDOWN not in log_path.read_text(errors="replace"), "a held key restarts"
    ends(log_path, lambda: chord("down"))
    print("PASS the second Ctrl+Alt+Delete over a Linux window restarted", flush=True)


def run(doc, programs, exercise, scripts={}, old_server=lambda source: None, bridge_source=lambda source: source,
        x11=False, x11_programs={}, own_tools=True, card=False, settings=None, change=lambda image, tmp: None,
        **machine):
    """Boot CranOS with `programs`, a list of the mode of the test client and its label.

    A start script in `scripts` takes the place of the test client. A script without an entry in
    `programs` is only in the image. A mode with "-old" at the end uses another display server.
    `old_server` changes the text of its source, and `bridge_source` that of the X11 bridge. With `x11`
    the programs of a shared guest use X11. `x11_programs` names the C file and the arguments of a
    program for the X11 display. Such a program has no windows of its own. Without `own_tools` a guest
    takes the tools of the EFI. With `card` a program can open `/dev/dri/card1`. `settings`: the
    bytes of the settings file. `change` gets the finished image and a folder for its own files."""
    parser = argparse.ArgumentParser(description=doc)
    for key in ("efi", "kernel", "initrd", "bundle", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-twins-") as directory:
        tmp = Path(directory)
        server, client = build_compositor(tmp), build_client(tmp)
        # An older bundle ends the session when the last client exits. The current
        # session script keeps it alive through the control FIFO created by x11.
        bridge, source = tmp / "x11", tmp / "x11.c"
        source.write_text(bridge_source((HERE / "linux_app/x11.c").read_text()))
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-Wl,--as-needed", f"-I{HERE / 'linux_app'}",
                        source, "-o", bridge, "-lX11", "-lXtst", "-lXdamage", "-lXext"], check=True)
        starts = {}
        texts = {}
        for name in (name.split("+")[0] for name, _ in programs if name not in x11_programs):
            mode, _, old = name.partition("-")
            text = START.replace("{arguments}", mode)
            texts[name] = text.replace("/wl_headless", "/wl_old") if old else text
        for name, text in {**texts, **scripts}.items():
            starts[f"/apps/{name}.sh"] = script = tmp / f"{name}.sh"
            script.write_text(text)
        for name, (code, *words) in x11_programs.items():
            subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", HERE / code, "-o", tmp / name,
                            "-lX11"], check=True)
            starts[f"/x11-{name}"] = tmp / name
            starts[f"/apps/{name}.sh"] = script = tmp / f"{name}.sh"
            script.write_text(f"#!/bin/bash\nexec /mnt/x11-{name} {' '.join(words)}\n")
            starts[f"/apps/{name}.x11"] = mark = tmp / f"{name}.x11"
            mark.touch()
        wrappers = () if x11 else (("cranos_zygote", NO_GPU_GROUP), ("wl_headless", NO_GPU_SERVER))
        servers = {"/wl_headless.bin": server}
        if card:
            wrappers += (("cranos_snap_wait", WITH_CARD),)
            servers["/cranos_snap_wait.bin"] = saver = tmp / "cranos_snap_wait.bin"
            subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-static",
                            HERE / "linux_app/cranos_snap_wait.c", "-o", saver], check=True)
        for name, text in wrappers:
            starts[f"/{name}"] = script = tmp / f"{name}.sh"
            script.write_text(text)
        if text := old_server((HERE / "linux_app/wl_headless.c").read_text()):
            (tmp / "old").mkdir()
            (tmp / "old/wl_headless.c").write_text(text)
            servers["/wl_old"] = build_compositor(tmp / "old", source=tmp / "old/wl_headless.c")
        image = tmp / "desktop.img"
        shutil.copyfile(args.bundle / "desktop.img", image)
        group = tmp / "cranos_zygote.bin"
        # NO_GPU_GROUP needs the supervisor under test, even with an older cached image.
        subprocess.run(["cc", "-O2", "-static", HERE / "linux_app/cranos_zygote.c", "-ldl", "-o", group],
                       check=True)
        add_files(image, {
            "/session.sh": HERE / "linux_app/session.sh", "/x11": bridge,
            **servers, "/cranos_zygote.bin": group, "/twins": client, **starts,
            **libraries(server, ("libwayland-server.so", "libvulkan.so")),
            # With this file the guest keeps the programs of its image and takes none from the EFI.
            **({"/etc/cran-own-tools": source} if own_tools else {}),
        })
        change(image, tmp)
        cfg, esp, disk = tmp / "LINUX.CFG", tmp / "esp.img", tmp / "disk.img"
        cfg.write_text("".join(f"desktop {name} {label}\n" for name, label in programs))
        files = [("CRANOSBL.CPO", str(args.initrd)), ("LINUX.CFG", str(cfg))]
        if settings:
            (tmp / "CRANCFG.DAT").write_bytes(settings)
            files.append(("/CRANCFG.DAT", str(tmp / "CRANCFG.DAT")))
        build_image(str(args.efi), str(esp), None, extra_esp_files=files)
        build_gpt_ext4_disk(str(image), str(disk), str(tmp / "root"), kernel=str(args.kernel))
        probe(tmp, esp, model_disk=disk, **machine,
              exercise=lambda port: exercise(CranosClient("127.0.0.1", port), tmp / "serial.log",
                                             args.capture))


def main():
    programs = [("twins", "Twins"), ("own", "Own title bar"), ("slow", "Slow program"),
                ("left+share=pair", "Left"), ("right+share=pair", "Right"), ("alarm", "Alarm"),
                ("late", "Late picture"), ("fills", "Late large picture"), ("tiny", "Tiny program"),
                ("strip", "Flat strip")]
    # A shared guest needs two processors of its own.
    run(__doc__, programs, exercise, SCRIPTS, cpus=4, memory_mib=6144)


if __name__ == "__main__":
    main()
