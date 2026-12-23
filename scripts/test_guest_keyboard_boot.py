#!/usr/bin/env python3
"""Type into a Linux program with the keyboard layouts of the desktop.

The emulator presses real keys. The program shows its text in the title of its window. With
--old-server a second entry runs an older display server, as an older Linux image does. An EFI
without the layouts gets a short test of the US keys. The test runs on Linux with KVM, a C compiler,
wayland-scanner and debugfs."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from linux_guest import start_entry, wait_released
from make_usb_image import build_image
from test_driver_boot import qmp_exec
from test_ext4_boot import build_gpt_ext4_disk
from test_guest_windows_boot import HERE, START, add_files, build_client, libraries, wait_windows, windows
from test_keyboard_boot import SWITCH, Keyboard
from test_task_boot import probe

sys.path.insert(0, str(HERE / "linux_app"))
from build import build_compositor  # noqa: E402


class Guest(Keyboard):
    def open(self, entry):
        session = start_entry(self, entry)
        self.host = max(wait_windows(self, "the window", lambda ws: len(ws) == 1 and ws))
        time.sleep(1)
        return session

    def shows(self, text):
        wait_windows(self, text, lambda ws: ws[self.host]["title"].rstrip() == f"Typed {text}".rstrip())

    def key(self, name, down):
        event = {"type": "key", "data": {"down": down, "key": {"type": "qcode", "data": name}}}
        qmp_exec(self.monitor, "input-send-event", {"events": [event]})

    def close_guest(self, session):
        self.post("/desktop", {"action": "close", "app": "guest", "surface_id": session})


def new_image(d):
    d.layouts("us,ru")
    d.state(keyboard_layout="us")
    session = d.open(0)
    d.type("a")
    d.shows("a")
    d.tap(*SWITCH)
    d.type("Ghbdtn")
    d.shows("aПривет")
    d.tap("ctrl", "c")
    d.type("c")
    d.shows("aПривет^cс")
    d.tap("esc")
    d.shows("")
    print("PASS a Linux program gets the letters of the layout, and Super+Space stays in the desktop", flush=True)

    # The key goes down in one layout and up in the next one.
    d.key("a", True)
    d.shows("ф")
    d.tap(*SWITCH)
    d.state(keyboard_layout="us")
    d.key("a", False)
    d.type("a")
    d.shows("фa")
    d.post("/input", {"type": "text", "text": "я!ß"})
    d.type("q")
    d.shows("фaя!q")
    print("PASS a held key and text from another computer", flush=True)

    d.tap("esc")
    d.layouts("us,de")
    d.tap(*SWITCH)
    d.state(keyboard_layout="de")
    d.type("y;")
    d.tap("alt_r", "q")
    d.type("`e")
    d.tap("caps_lock")
    d.type("y")
    d.tap("kp_7")
    d.tap("caps_lock")
    d.shows("zö@[dead_circumflex]eZ7")
    d.screen("german")
    print("PASS a new list, AltGr, a dead key, Caps Lock and the number block", flush=True)

    # The program comes back from its saved memory, where the German layout is active.
    d.tap("esc")
    d.type("y")
    d.shows("z")
    reply = d.post("/vm/snapshot/app", {"surface_id": session, "exit": True})
    assert reply["ok"], reply
    wait_windows(d, "the end", lambda ws: not ws)
    end = time.monotonic() + 20
    while not d.get("/vm/snapshots")["snapshots"]:
        assert time.monotonic() < end, d.get("/vm/snapshots")
        time.sleep(0.1)
    d.layouts("ru,us")
    d.state(keyboard_layout="ru")
    session = d.open(0)
    before = windows(d)[d.host]["title"].removeprefix("Typed").strip()
    d.type("a")
    d.shows(before + "ф")
    print(f"PASS a program from its saved memory has the layouts of today (it kept {before!r})", flush=True)
    d.close_guest(session)
    wait_released(d)


def old_image(d):
    d.layouts("us,ru,de")
    d.state(keyboard_layout="ru")
    session = d.open(1)
    d.type("Ghb")
    d.shows("Ghb")
    d.post("/desktop", {"action": "system_tab", "tab": "keyboard"})
    d.screen("old-image")
    d.post("/desktop", {"action": "close", "app": "system"})
    d.tap(*SWITCH)
    d.state(keyboard_layout="de")
    d.type("y")
    d.tap("ctrl", "c")
    d.shows("Ghbz^c")
    print("PASS a program of an older image keeps the US keys", flush=True)
    d.close_guest(session)
    wait_released(d)


def old_desktop(d):
    session = d.open(0)
    d.type("aB,")
    d.tap("ctrl", "c")
    d.shows("aB,^c")
    print("PASS a program of a new image keeps the US keys on an older desktop", flush=True)
    d.close_guest(session)
    wait_released(d)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("efi", "kernel", "initrd", "bundle", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--old-server", type=Path)
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-letters-") as directory:
        tmp = Path(directory)
        server, client = build_compositor(tmp), build_client(tmp)
        old = args.old_server or server
        starts = {}
        for name, program in (("letters", "wl_headless"), ("old", "wl_headless_old")):
            starts[f"/apps/{name}.sh"] = script = tmp / f"{name}.sh"
            script.write_text(START.replace("{arguments}", "typing").replace("/mnt/wl_headless", f"/mnt/{program}"))
        bridge = tmp / "x11"
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-Wl,--as-needed", HERE / "linux_app/x11.c",
                        "-o", bridge, "-lX11", "-lXtst", "-lXdamage"], check=True)
        image = tmp / "desktop.img"
        shutil.copyfile(args.bundle / "desktop.img", image)
        add_files(image, {
            "/session.sh": HERE / "linux_app/session.sh", "/x11": bridge, "/wl_headless": server,
            "/wl_headless_old": old, "/twins": client, **starts,
            **libraries(server, ("libwayland-server.so", "libvulkan.so")),
        })
        cfg, esp, disk = tmp / "LINUX.CFG", tmp / "esp.img", tmp / "disk.img"
        cfg.write_text("desktop letters Letters\ndesktop old Older image\n")
        build_image(str(args.efi), str(esp), None,
                    extra_esp_files=[("CRANOSBL.CPO", str(args.initrd)), ("LINUX.CFG", str(cfg))])
        build_gpt_ext4_disk(str(image), str(disk), str(tmp / "root"), kernel=str(args.kernel))
        monitor = tmp / "monitor"

        def run(port):
            d = Guest(port, args.capture, monitor)
            if "keyboard" not in d.get("/config"):
                old_desktop(d)
                return
            new_image(d)
            if args.old_server:
                old_image(d)

        probe(tmp, esp, model_disk=disk, extra_devices=("-qmp", f"unix:{monitor},server=on,wait=off"), exercise=run)


if __name__ == "__main__":
    main()
