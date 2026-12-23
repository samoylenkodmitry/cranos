#!/usr/bin/env python3
"""Keep programs in the dock, remove them and change their order. Restart with a disk that takes no
changes and with more programs than places."""
import argparse
from pathlib import Path
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_rust_app import Desktop
from test_task_boot import probe

NOTES, DRAWING = "container:desktop/notes", "container:desktop/draw"
USUAL = ["builtin:files", "builtin:chat", "builtin:models"]
# The dock at 832x624 has 14 places. One entry belongs to a program that is not installed.
CROWD = [f"container:desktop/p{n}" for n in range(16)]
MANY = USUAL[:1] + CROWD[:8] + ["container:desktop/gone"] + CROWD[8:]


def tag(item):
    return "dock:" + item.removeprefix("builtin:")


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
    [files, chat, models] = USUAL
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
    assert [c["label"] for c in icons[4:6]] == ["Notes", "Drawing"], icons
    assert dock.menu(tag(NOTES)) == {
        "item:open": "Open", "item:dock": "Remove from Dock", "item:startup": "Open at Startup"}
    d.screen("dock-linux-menu")

    # The other icons close the gap of a removed program.
    d.post("/input", dict(type="key", code="Escape"))
    dock.menu("dock:chat")
    dock.choose("item:dock")
    dock.shows(files, models, NOTES, DRAWING)
    assert dock.saved() == [files, models, NOTES, DRAWING]

    # It shows its icon while it runs, and its menu puts it back.
    d.post("/desktop", dict(action="open", app="chat"))
    wait(lambda: "dock:chat" in [c["tag"] for c in dock.icons()], "no icon for an open app")
    commands = dock.menu("dock:chat")
    assert commands["item:dock"] == "Keep in Dock" and commands["item:quit"] == "Quit", commands
    dock.choose("item:quit")
    wait(lambda: "dock:chat" not in [c["tag"] for c in dock.icons()], "the icon of a closed app stays")
    print("PASS the menus keep programs in the dock and remove them without a gap", flush=True)

    # The icons change places during a pull. The settings change at the end.
    release = dock.pull(DRAWING, files, release=False)
    dock.shows(DRAWING, files, models, NOTES)
    d.screen("dock-pull")
    assert not d.controls(tag="dock:label"), "a label covers the pull"
    assert dock.saved() == [files, models, NOTES, DRAWING], "a pull writes before its end"
    release()
    wait(lambda: dock.saved() == [DRAWING, files, models, NOTES], dock.saved)
    dock.shows(DRAWING, files, models, NOTES)
    # A pull that comes back changes nothing, and it is no click.
    dock.pull(files, NOTES, files)
    time.sleep(0.5)
    assert dock.saved() == [DRAWING, files, models, NOTES], dock.saved()
    dock.shows(DRAWING, files, models, NOTES)
    state = d.get("/desktop")
    assert not any(w["open"] for w in state["windows"]), state["windows"]
    print("PASS a pull changes the order and starts no program", flush=True)

    # Another GPU setting changes the identity of a program. Its icon keeps the place.
    d.post("/config/containers", dict(action="upsert", index=1, render="cpu"))
    changed = DRAWING + "+reference"
    dock.shows(changed, files, models, NOTES)
    # A program that leaves the catalog leaves the dock.
    d.post("/config/containers", dict(action="remove", index=0))
    dock.shows(changed, files, models)
    assert dock.saved() == [changed, files, models], dock.saved()
    print("PASS the dock follows the list of installed programs", flush=True)

    status, reply = d.client.post_json("/config", dict(dock=["builtin:weather"]))
    assert status != 200 and dock.saved() == [changed, files, models], (status, reply)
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
    d.screen("dock-narrow")
    d.press(tag="dock:more")
    rows = wait(lambda: [c["tag"] for c in d.controls(window="__dock_overflow", clickable=True)], "no list")
    assert sorted(rows) == sorted(name.replace("dock:", "more:", 1) for name in shown[len(kept):]), rows
    d.screen("dock-narrow-list")
    d.post("/input", dict(type="key", code="Escape"))
    print(f"PASS the dock comes back after a restart with {len(kept)} icons and {len(rows)} names in its list", flush=True)

    # The disk takes no changes. The dock stays as the settings file has it.
    dock.menu(tag(CROWD[0]))
    dock.choose("item:dock")
    wait(lambda: d.controls(window="__toast"), "no message about the failed change")
    d.screen("dock-failed")
    assert dock.saved() == MANY
    dock.pull(CROWD[0], CROWD[2])
    time.sleep(0.5)
    dock.shows(*MANY[:5])
    print("PASS a change that the disk refuses leaves the dock as it was", flush=True)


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
        probe(tmp, image, esp_readonly=True, extra_devices=("-global", "VGA.vgamem_mb=2"),
              exercise=lambda port: after_restart(port, args.capture))


if __name__ == "__main__":
    main()
