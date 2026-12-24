#!/usr/bin/env python3
"""Use System Settings with the pointer: pages, switches, pop-up menus and the container editor."""
import argparse
from pathlib import Path
import struct
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_rust_app import Desktop
from test_task_boot import probe

PAGES = {
    "general": "General",
    "appearance": "Appearance",
    "apps": "Applications",
    "storage": "Containers & Storage",
    "shortcuts": "Keyboard Shortcuts",
    "installer": "App Installer",
    "audio": "Sound",
    "network": "Network",
    "displays": "Displays",
    "triage": "Diagnostics",
}
OWNER = "desktop:system"


def wait(check, message, timeout=20):
    end = time.monotonic() + timeout
    while not (value := check()):
        assert time.monotonic() < end, message() if callable(message) else message
        time.sleep(0.1)
    return value


def exercise(port, capture):
    client = CranosClient("127.0.0.1", port)
    d = Desktop(client, capture)

    def config():
        return d.get("/config")

    def labels():
        return [c["label"] for c in d.controls() if c["owner"] == OWNER]

    def page(name):
        d.press(tag=f"settings:{name}")
        wait(lambda: PAGES[name] in labels(), f"no page {name}: {labels()}")

    def seen(tag):
        # The edge of the window takes a click on a control that shows only a few pixels.
        return next(((c["x"], c["y"]) for c in d.controls(tag=tag) if c["reachable"] and c["h"] >= 16), None)

    def press(tag):
        """Scroll the page to the control, also upwards, and click it."""
        row = d.control(tag="settings:general")
        at = dict(type="mouse", action="wheel", x=round(row["x"] + row["w"] + 100), y=round(row["y"] + 200))
        for delta in (12, 12) + (-2,) * 30:
            if seen(tag):
                break
            d.post("/input", dict(at, delta=delta))
            time.sleep(0.2)
        place = None
        while place != (place := seen(tag)):
            time.sleep(0.1)
        d.press(tag=tag)

    d.post("/desktop", dict(action="open", app="triage"))
    for name in PAGES:
        page(name)
        d.screen(f"settings-{name}")
    print("PASS Every page opens from the sidebar", flush=True)

    # A switch writes the setting, and a second click takes it back.
    page("general")
    before = config()["boot_apps"]
    press("startup:files")
    wait(lambda: "builtin:files" in config()["boot_apps"], "the switch changed nothing")
    press("startup:files")
    wait(lambda: config()["boot_apps"] == before, "the second click changed nothing")
    print("PASS A switch writes one setting and restores it", flush=True)

    # The window follows the look at once. The wallpaper follows some frames later. The store keeps the look.
    def brightness(x, y):
        bmp = d.screen("settings-look")
        off, _, width, height = struct.unpack_from("<IIii", bmp, 10)
        row_at = height - 1 - y if height > 0 else y
        at = off + row_at * ((width * 3 + 3) & ~3) + x * 3
        return max(bmp[at:at + 3])

    def sidebar():
        row = d.control(tag="settings:general")
        return brightness(round(row["x"] + row["w"] - 4), round(row["y"] + row["h"] / 2))

    def wallpaper():
        return brightness(8, 200)

    page("appearance")
    assert config()["desktop"] == {"appearance": "dark", "accent": "blue"}, config()["desktop"]
    assert sidebar() < 80
    dark = wallpaper()
    d.press(tag="look:light")
    wait(lambda: config()["desktop"]["appearance"] == "light", "the look is not stored")
    wait(lambda: sidebar() > 200, "the sidebar stays dark")
    wait(lambda: wallpaper() > dark + 60, lambda: ("the wallpaper stays dark", dark, wallpaper()))
    # A new look stops the drawing of the one before.
    light = wallpaper()
    for look in ("look:dark", "look:light"):
        d.press(tag=look)
    time.sleep(2)
    assert config()["desktop"]["appearance"] == "light" and sidebar() > 200, config()["desktop"]
    assert wallpaper() == light, ("the wallpaper of the wrong look", light, wallpaper())
    d.press(tag="accent:green")
    wait(lambda: config()["desktop"]["accent"] == "green", "the accent is not stored")
    d.screen("settings-light")
    d.press(tag="look:dark")
    d.press(tag="accent:blue")
    wait(lambda: config()["desktop"] == {"appearance": "dark", "accent": "blue"}, "the old look does not come back")
    wait(lambda: sidebar() < 80, "the sidebar stays light")
    wait(lambda: wallpaper() == dark, lambda: ("the dark wallpaper does not come back", dark, wallpaper()))
    print("PASS The desktop follows the appearance and the accent color", flush=True)

    # Escape closes a pop-up menu without a change. A row of the menu changes the container.
    page("storage")
    technical = [text for text in labels() if any(word in text for word in ("owner", "vol0:", "host_ro", "/esp", ".img"))]
    assert not technical, technical
    press("container:edit:0")
    memory = config()["catalog"][0]["memory_mib"]
    press("container:memory")
    choices = wait(lambda: [c for c in d.controls(clickable=True) if c["tag"].startswith("choice:")], "no menu")
    d.screen("settings-pop-up")
    d.post("/input", dict(type="key", code="Escape"))
    wait(lambda: not [c for c in d.controls() if c["tag"].startswith("choice:")], "the menu stays open")
    press("container:memory")
    other = wait(lambda: [c for c in d.controls(clickable=True) if c["tag"] == choices[-1]["tag"]], "no menu")[0]
    d.click(d.center(other))
    wait(lambda: d.controls(tag="container:memory", window=choices[0]["window"]) == [], "the menu stays open")
    assert config()["catalog"][0]["memory_mib"] == memory, "a choice was stored before Save"

    # Cancel drops the draft. Save stores it.
    press("container:cancel")
    assert config()["catalog"][0]["memory_mib"] == memory
    press("container:edit:0")
    press("container:memory")
    d.press(tag=choices[-1]["tag"])
    # The folders come from the volumes of this computer.
    press("mount:add")
    folder = wait(lambda: [c for c in d.controls(clickable=True) if c["tag"].startswith("choice:") and c["label"] == "Boot Volume"], "no folder")
    d.click(d.center(folder[0]))
    wait(lambda: d.controls(tag="mount:mode:0"), "no row for the folder")
    press("container:label")
    d.post("/input", dict(type="text", text=" Two"))
    d.screen("settings-container")
    press("container:save")
    saved = wait(lambda: next((c for c in config()["catalog"] if c["label"] == "Notes Two"), None),
                 lambda: ("not saved", config()["catalog"], d.get("/desktop"), labels()))
    assert saved["memory_mib"] != memory, saved
    assert saved["mounts"] == [{"alias": "esp", "host_path": "/esp", "mode": "ro"}], saved
    assert "container:edit:0" in [c["tag"] for c in d.controls()], "the list does not come back"
    print("PASS The container editor cancels and saves a draft", flush=True)

    # The field of the installer takes the keyboard. Another page releases it.
    page("installer")
    press("installer:query")
    d.post("/input", dict(type="text", text="a bc"))
    assert d.get("/desktop")["active_input"] == "installer_query", d.get("/desktop")
    wait(lambda: "a bc" in labels(), labels())
    page("network")
    assert d.get("/desktop")["active_input"] == "none", d.get("/desktop")
    print("PASS A page change releases the keyboard", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, required=True)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    if args.capture:
        args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        catalog = tmp / "LINUX.CFG"
        catalog.write_text("desktop notes Notes\ndesktop draw Drawing\n")
        for name, vga in (("wide", "std"), ("narrow", "cirrus")):
            folder = tmp / name
            folder.mkdir()
            # Each run changes its disk.
            build_image(str(args.efi), str(folder / "esp.img"), None, extra_esp_files=[("LINUX.CFG", str(catalog))],
                        net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
            capture = args.capture / name if args.capture else None
            if capture:
                capture.mkdir(exist_ok=True)
            probe(folder, folder / "esp.img", vga=vga, exercise=lambda port: exercise(port, capture))


if __name__ == "__main__":
    main()
