#!/usr/bin/env python3
"""Keep programs in the dock, remove them and change their order. Restart with a disk that takes no
changes and with more programs than places. Show the pictures of programs from their Linux image."""
import argparse
from pathlib import Path
import struct
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_rust_app import Desktop
from test_task_boot import probe

NOTES, DRAWING = "container:desktop/notes", "container:desktop/draw"
# The dock of a new computer. test_system_config_boot.py has the one of an older settings file.
USUAL = ["builtin:files", "builtin:chat", "builtin:installer", "builtin:triage"]
# The dock at 832x624 has 14 places. One entry belongs to a program that is not installed.
CROWD = [f"container:desktop/p{n}" for n in range(16)]
MANY = USUAL[:1] + CROWD[:8] + ["container:desktop/gone"] + CROWD[8:]


GREEN = (20, 230, 40)
# Side of the green square in the picture of each program.
PICTURES = {"p0": 128, "p1": 48}


def icon_file(side):
    """Picture of a program in its image: a green square with a clear border."""
    edge = (128 - side) // 2
    row = bytes(4 * edge) + bytes([*GREEN, 255]) * side + bytes(4 * edge)
    clear = bytes(4 * 128 * edge)
    return b"CRANICO1" + struct.pack("<II", 128, 128) + clear + row * side + clear


def linux_image(tmp):
    """Disk with the image `desktop`. The picture of one more program is cut."""
    apps = tmp / "tree/apps"
    apps.mkdir(parents=True)
    for program, side in PICTURES.items():
        (apps / f"{program}.icon").write_bytes(icon_file(side))
    (apps / "p2.icon").write_bytes(icon_file(128)[:5000])
    image, disk = tmp / "desktop.img", tmp / "disk.img"
    subprocess.run(["mke2fs", "-q", "-t", "ext4", "-d", tmp / "tree", image, "8M"], check=True)
    build_gpt_ext4_disk(str(image), str(disk), str(tmp / "root"))
    return disk


def pixel(bmp, column, row):
    """Red, green and blue of a pixel on the screen."""
    offset, = struct.unpack_from("<I", bmp, 10)
    width, height = struct.unpack_from("<ii", bmp, 18)
    stride = (width * 3 + 3) // 4 * 4
    start = offset + (height - 1 - row if height > 0 else row) * stride + column * 3
    return tuple(reversed(bmp[start:start + 3]))


def green(bmp, control):
    """Size of the green part of a control on the screen."""
    x, y, w, h = (round(control[key]) for key in ("x", "y", "w", "h"))
    found = [(column, row) for row in range(y, y + h) for column in range(x, x + w)
             if max(abs(a - b) for a, b in zip(pixel(bmp, column, row), GREEN)) < 8]
    if not found:
        return 0, 0
    columns, rows = zip(*found)
    return max(columns) - min(columns) + 1, max(rows) - min(rows) + 1


def tag(item):
    return "dock:" + item.removeprefix("builtin:").replace("triage", "system")


def wait(check, message, timeout=20):
    end = time.monotonic() + timeout
    while not (value := check()):
        assert time.monotonic() < end, message() if callable(message) else message
        time.sleep(0.05)
    return value


class Dock:
    def __init__(self, desktop):
        self.d = desktop

    def icons(self):
        """Icons from left to right."""
        found = self.d.controls(window="__dock", clickable=True)
        return sorted((c for c in found if c["tag"].startswith("dock:")), key=lambda c: c["x"])

    def shows(self, *items):
        """Wait for the kept programs in this order, without a gap between them."""
        want = ["dock:launcher"] + [tag(item) for item in items]
        wait(lambda: [c["tag"] for c in self.icons()][:len(want)] == want,
             lambda: (want, [c["tag"] for c in self.icons()]))
        icons = self.icons()
        for left, right in zip(icons, icons[1:len(want)]):
            assert abs(left["x"] + left["w"] - right["x"]) < 1, ("a gap", left, right)
        return icons

    def saved(self):
        return self.d.get("/config")["dock"]

    def menu(self, name):
        """Open the menu of an icon with the secondary button. Return its commands."""
        x, y = self.d.center(self.d.control(tag=name))
        self.d.post("/input", dict(type="mouse", action="click", button=1, x=x, y=y))
        return self.commands()

    def commands(self):
        found = wait(lambda: [c for c in self.d.controls(clickable=True) if c["tag"].startswith("item:")], "no menu")
        return {c["tag"]: c["label"] for c in found}

    def choose(self, command):
        self.d.press(tag=command)
        wait(lambda: not self.d.controls(tag=command), "the menu stays open")

    def pull(self, item, *stops, release=True):
        """Pull an icon over the places of other icons."""
        x, y = self.d.center(self.d.control(tag=tag(item)))
        places = [self.d.center(self.d.control(tag=tag(stop)))[0] for stop in stops]
        mouse = dict(type="mouse", y=y)
        self.d.post("/input", dict(mouse, action="down", x=x))
        for stop in places:
            for at in ((x + stop) // 2, stop):
                self.d.post("/input", dict(mouse, action="move", x=at))
                time.sleep(0.1)
            x = stop
        if release:
            self.d.post("/input", dict(mouse, action="up", x=x))
        return lambda: self.d.post("/input", dict(mouse, action="up", x=x))


def keep_and_remove(port, capture):
    dock = Dock(Desktop(CranosClient("127.0.0.1", port), capture))
    d = dock.d
    [files, chat, installer, settings] = USUAL
    # A new disk has no settings file.
    dock.shows(*USUAL)
    assert dock.saved() == USUAL

    # The secondary button opens the menu and does not open the program.
    commands = dock.menu("dock:files")
    assert commands == {"item:open": "Open", "item:dock": "Remove from Dock", "item:startup": "Open at Startup"}, commands
    d.screen("dock-menu")
    assert not next(w for w in d.get("/desktop")["windows"] if w["app"] == "files")["open"]
    d.post("/input", dict(type="key", code="Escape"))
    wait(lambda: not d.controls(tag="item:dock"), "Escape does not close the menu")

    # The launcher adds a Linux program.
    for index, item in enumerate((NOTES, DRAWING)):
        d.press(tag="dock:launcher")
        assert dock.menu(f"launcher:container:{index}")["item:dock"] == "Keep in Dock"
        dock.choose("item:dock")
        wait(lambda: dock.saved()[-1] == item, dock.saved)
        d.post("/input", dict(type="key", code="Escape"))
    icons = dock.shows(*USUAL, NOTES, DRAWING)
    assert [c["label"] for c in icons[5:7]] == ["Notes", "Drawing"], icons
    assert dock.menu(tag(NOTES)) == {
        "item:open": "Open", "item:dock": "Remove from Dock", "item:startup": "Open at Startup"}
    d.screen("dock-linux-menu")

    # The other icons close the gap of a removed program.
    d.post("/input", dict(type="key", code="Escape"))
    dock.menu("dock:chat")
    dock.choose("item:dock")
    dock.shows(files, installer, settings, NOTES, DRAWING)
    assert dock.saved() == [files, installer, settings, NOTES, DRAWING]

    # It shows its icon while it runs, and its menu puts it back.
    d.post("/desktop", dict(action="open", app="chat"))
    wait(lambda: "dock:chat" in [c["tag"] for c in dock.icons()], "no icon for an open app")
    commands = dock.menu("dock:chat")
    assert commands["item:dock"] == "Keep in Dock" and commands["item:quit"] == "Quit", commands
    dock.choose("item:quit")
    wait(lambda: "dock:chat" not in [c["tag"] for c in dock.icons()], "the icon of a closed app stays")
    print("PASS the menus keep programs in the dock and remove them without a gap", flush=True)

    # App Installer is a page of System Settings with an icon of its own.
    assert dock.menu("dock:installer") == {
        "item:open": "Open", "item:dock": "Remove from Dock", "item:startup": "Open at Startup"}
    dock.choose("item:dock")
    dock.shows(files, settings, NOTES, DRAWING)
    d.press(tag="dock:launcher")
    assert dock.menu("launcher:installer")["item:dock"] == "Keep in Dock"
    dock.choose("item:dock")
    d.post("/input", dict(type="key", code="Escape"))
    dock.shows(files, settings, NOTES, DRAWING, installer)
    # Models was in the dock of earlier versions. A right click brings it back.
    models = "builtin:models"
    d.press(tag="dock:launcher")
    assert dock.menu("launcher:app:models")["item:dock"] == "Keep in Dock"
    dock.choose("item:dock")
    d.post("/input", dict(type="key", code="Escape"))
    dock.shows(files, settings, NOTES, DRAWING, installer, models)
    dock.menu("dock:models")
    dock.choose("item:dock")
    dock.shows(files, settings, NOTES, DRAWING, installer)
    d.press(tag="dock:installer")
    wait(lambda: d.controls(tag="installer:query"), "the icon does not open the App Installer")
    d.post("/desktop", dict(action="close", app="triage"))
    dock.pull(installer, settings)
    dock.shows(files, installer, settings, NOTES, DRAWING)
    print("PASS App Installer has an icon in the dock and opens its page", flush=True)

    # The window of a label ends with the label. The blue wallpaper is below it.
    x, y = d.center(d.control(tag="dock:files"))
    d.post("/input", dict(type="mouse", action="move", x=x, y=y))
    label = wait(lambda: d.controls(tag="dock:label"), "no label")[0]
    shot = d.screen("dock-label", settle=0.5)
    x, y = round(label["x"] + label["w"] / 2), round(label["y"] + label["h"])
    below = [pixel(shot, x, y + step) for step in range(1, 5)]
    assert all(blue - red > 20 for red, _, blue in below), (label, below)
    print("PASS nothing covers the wallpaper below the label of an icon", flush=True)

    # The icons change places during a pull. The settings change at the end.
    release = dock.pull(DRAWING, files, release=False)
    dock.shows(DRAWING, files, installer, settings, NOTES)
    d.screen("dock-pull")
    assert not d.controls(tag="dock:label"), "a label covers the pull"
    assert dock.saved() == [files, installer, settings, NOTES, DRAWING], "a pull writes before its end"
    release()
    wait(lambda: dock.saved() == [DRAWING, files, installer, settings, NOTES], dock.saved)
    dock.shows(DRAWING, files, installer, settings, NOTES)
    # A pull that comes back changes nothing, and it is no click.
    dock.pull(files, NOTES, files)
    time.sleep(0.5)
    assert dock.saved() == [DRAWING, files, installer, settings, NOTES], dock.saved()
    dock.shows(DRAWING, files, installer, settings, NOTES)
    state = d.get("/desktop")
    assert not any(w["open"] for w in state["windows"]), state["windows"]
    print("PASS a pull changes the order and starts no program", flush=True)

    # Another GPU setting changes the identity of a program. Its icon keeps the place.
    d.post("/config/containers", dict(action="upsert", index=1, render="cpu"))
    changed = DRAWING + "+reference"
    dock.shows(changed, files, installer, settings, NOTES)
    # A program that leaves the catalog leaves the dock.
    d.post("/config/containers", dict(action="remove", index=0))
    dock.shows(changed, files, installer, settings)
    assert dock.saved() == [changed, files, installer, settings], dock.saved()
    print("PASS the dock follows the list of installed programs", flush=True)

    status, reply = d.client.post_json("/config", dict(dock=["builtin:weather"]))
    assert status != 200 and dock.saved() == [changed, files, installer, settings], (status, reply)
    d.post("/config", dict(dock=MANY))
    assert dock.saved() == MANY


def after_restart(port, capture):
    dock = Dock(Desktop(CranosClient("127.0.0.1", port), capture))
    d = dock.d
    assert dock.saved() == MANY
    width = 832
    icons = dock.icons()
    assert all(0 <= c["x"] and c["x"] + c["w"] <= width for c in icons), icons
    shown = [tag(item) for item in MANY if not item.endswith("gone")]
    tags = [c["tag"] for c in icons]
    assert tags[0] == "dock:launcher" and tags[-1] == "dock:more", tags
    kept = tags[1:-1]
    assert len(kept) >= 8 and kept == shown[:len(kept)], tags
    dock.shows(*MANY[:5])
    # A picture keeps the size of the built-in icons. A program without a good picture has a letter.
    names = [f"desktop/{program}" for program in PICTURES]
    wait(lambda: d.get("/desktop")["pictures"] == names, lambda: d.get("/desktop")["pictures"])
    bmp = d.screen("dock-narrow")
    sizes = [green(bmp, d.control(tag=tag(item))) for item in CROWD[:4]]
    assert all(38 <= side <= 42 for size in sizes[:2] for side in size) and sizes[2:] == [(0, 0)] * 2, sizes
    print(f"PASS the dock shows the pictures of the programs ({sizes[:2]} pixels)", flush=True)
    d.press(tag="dock:more")
    rows = wait(lambda: [c["tag"] for c in d.controls(window="__dock_overflow", clickable=True)], "no list")
    assert sorted(rows) == sorted(name.replace("dock:", "more:", 1) for name in shown[len(kept):]), rows
    d.screen("dock-narrow-list")
    d.post("/input", dict(type="key", code="Escape"))
    print(f"PASS the dock comes back after a restart with {len(kept)} icons and {len(rows)} names in its list", flush=True)

    # The disk takes no changes. The dock follows the person, and a message tells what a restart does.
    dock.menu(tag(CROWD[0]))
    dock.choose("item:dock")
    message = wait(lambda: [c["label"] for c in d.controls(window="__toast")], "no message about the failed change")
    assert any("will be lost at a restart" in text for text in message), message
    d.screen("dock-failed")
    left = [item for item in MANY if item != CROWD[0]]
    assert dock.saved() == left
    dock.pull(CROWD[1], CROWD[3])
    left[1:4] = CROWD[2], CROWD[3], CROWD[1]
    dock.shows(*left[:5])
    wait(lambda: dock.saved() == left, dock.saved)
    print("PASS a change that the disk refuses stays for this session, and a message says it", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, required=True)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    if args.capture:
        args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        catalog, image = tmp / "LINUX.CFG", tmp / "esp.img"
        names = [("notes", "Notes"), ("draw", "Drawing")]
        names += [(f"p{n}", f"Program {n}") for n in range(len(CROWD))]
        catalog.write_text("".join(f"desktop {program} {label}\n" for program, label in names))
        build_image(str(args.efi), str(image), None, extra_esp_files=[("LINUX.CFG", str(catalog))],
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        probe(tmp, image, exercise=lambda port: keep_and_remove(port, args.capture))
        # 832x624 is the largest mode in 2 MiB.
        probe(tmp, image, esp_readonly=True, model_disk=linux_image(tmp), extra_devices=("-global", "VGA.vgamem_mb=2"),
              exercise=lambda port: after_restart(port, args.capture))


if __name__ == "__main__":
    main()
