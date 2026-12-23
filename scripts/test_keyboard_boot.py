#!/usr/bin/env python3
"""Type with several keyboard layouts on a USB keyboard and on a PS/2 keyboard.

The emulator presses real keys. Text for `POST /input` has its letters already, so it says nothing
about a layout.
"""
import argparse
from pathlib import Path
import subprocess
import tempfile

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_driver_boot import qmp_exec
from test_rust_app import Desktop
from test_settings_boot import wait
from test_task_boot import probe

KEYS = {"`": "grave_accent", "-": "minus", "=": "equal", "[": "bracket_left", "]": "bracket_right", ";": "semicolon",
        "'": "apostrophe", "\\": "backslash", ",": "comma", ".": "dot", "/": "slash", " ": "spc"}
SWITCH = ("meta_l", "spc")


class Keyboard(Desktop):
    def __init__(self, port, capture, monitor):
        super().__init__(CranosClient("127.0.0.1", port), capture)
        self.monitor = monitor

    def tap(self, *keys):
        """Press the keys together, then release them."""
        keys = [{"type": "qcode", "data": key} for key in keys]
        qmp_exec(self.monitor, "send-key", {"keys": keys, "hold-time": 40})

    def type(self, text):
        """Press the US key of each character. A capital letter holds Shift."""
        for c in text:
            key = KEYS.get(c, c.lower())
            self.tap(*(("shift", key) if c.isupper() else (key,)))

    def state(self, **want):
        """Wait for fields of `GET /desktop`."""
        def ready():
            now = self.get("/desktop")
            return all(now[key] == value for key, value in want.items())
        wait(ready, lambda: (want, {key: self.get("/desktop")[key] for key in want}))

    def field(self, presses, text):
        """Open the search field of the launcher, press keys and read the text."""
        self.tap("alt", "spc")
        self.state(launcher=True)
        presses() if callable(presses) else self.type(presses)
        self.state(launcher_query=text)
        self.tap("esc")
        self.state(launcher_query="")
        self.tap("esc")
        self.state(launcher=False)

    def layouts(self, names):
        self.post("/config", {"keyboard_layouts": names})

    def config(self):
        return self.get("/config")["keyboard"]


def types_with_each_layout(d):
    d.layouts("us")
    d.state(keyboard_layout="us")
    assert not d.controls(tag="bar:keyboard"), "one layout needs no item"
    d.field("Hello, World", "Hello, World")
    d.tap(*SWITCH)
    d.field("y", "y")
    d.layouts("us,ru,de,fr")
    d.control(tag="bar:keyboard")
    # The keys after the switch come in one row with it. They get the new layout.
    d.tap("alt", "spc")
    d.state(launcher=True)
    d.tap(*SWITCH)
    d.type("Ghbdtn, vbh")
    d.state(launcher_query="Приветб мир", keyboard_layout="ru")
    d.screen("typed")
    d.tap("esc")
    d.tap("esc")
    d.state(launcher=False)
    print("PASS A key switches the layout, and the next letters follow it", flush=True)

    # Shortcuts have the Latin letter of the key.
    before = d.get("/desktop")["layout"]
    d.tap("alt", "l")
    wait(lambda: d.get("/desktop")["layout"] != before, "Alt+L does nothing")
    d.tap("alt", "l")
    d.state(layout=before)
    d.tap("ctrl", "shift", "v")
    d.state(clipboard_open=True)
    d.tap("ctrl", "shift", "v")
    d.state(clipboard_open=False)
    d.field(lambda: (d.type("fsd"), d.tap("ctrl", "a"), d.type("b")), "и")
    print("PASS Shortcuts work while a layout without Latin letters is active", flush=True)

    d.tap(*SWITCH)
    d.state(keyboard_layout="de")
    d.field("yz;-", "zyöß")
    d.field(lambda: (d.tap("alt_r", "q"), d.tap("alt_r", "e")), "@€")
    d.field(lambda: (d.type("`"), d.type("e"), d.type("`"), d.type("r")), "ê^r")
    d.tap(*SWITCH)
    d.state(keyboard_layout="fr")
    d.field("qwerty;[u", "azertymû")
    # The French A is on the key of the US Q.
    d.field(lambda: (d.type("asd"), d.tap("ctrl", "q"), d.type("e")), "e")
    print("PASS German and French letters, AltGr and dead keys", flush=True)

    d.tap("caps_lock")
    d.state(caps_lock=True)
    d.field("w;", "ZM")
    d.tap("caps_lock")
    d.state(caps_lock=False)
    d.press(tag="bar:keyboard")
    d.state(keyboard_layout="us")
    print("PASS Caps Lock, and a click in the menu bar", flush=True)


def the_page_of_the_settings(d):
    def page(tab):
        d.post("/desktop", {"action": "system_tab", "tab": tab})
    # Nobody chose a layout yet, so the list comes from the Linux system on the disk.
    assert d.config() == {"chosen": "", "layouts": "us,es", "found": True}, d.config()
    page("keyboard")
    d.press(tag="keyboard:down:us")
    wait(lambda: d.config() == {"chosen": "es,us", "layouts": "es,us", "found": False}, d.config)
    d.press(tag="keyboard:add")
    german = [c for c in d.controls(clickable=True) if c["tag"].startswith("choice:") and c["label"] == "German"]
    d.press(tag=german[0]["tag"])
    wait(lambda: d.config()["chosen"] == "es,us,de", d.config)
    d.press(tag="keyboard:remove:es")
    wait(lambda: d.config()["chosen"] == "us,de", d.config)
    d.screen("page")
    for bad in ("us,xx", "", "us,us", 3):
        status, text = d.client.post_json("/config", {"keyboard_layouts": bad})
        assert status >= 400, (bad, status, text)
    assert d.config()["chosen"] == "us,de"
    print("PASS The page changes the list, and a wrong list changes nothing", flush=True)

    # Another shortcut with the same keys comes first.
    d.state(keyboard_layout="us")
    page("shortcuts")
    d.press(tag="shortcut:record:clipboard")
    d.tap(*SWITCH)
    wait(lambda: any(h["id"] == "clipboard" and h["chord"] == "Super+Space" for h in d.get("/apps")["hotkeys"]), "keys")
    d.screen("same-keys")
    d.tap(*SWITCH)
    d.state(clipboard_open=True, keyboard_layout="us")
    d.tap(*SWITCH)
    d.state(clipboard_open=False)
    # New keys for the switch. A recorded letter has its Latin name with every layout.
    d.press(tag="bar:keyboard")
    d.state(keyboard_layout="de")
    page("keyboard")
    d.press(tag="shortcut:record:keyboard")
    d.tap("ctrl", "alt", "y")
    wait(lambda: any(h["id"] == "keyboard" and h["chord"] == "Ctrl+Alt+Z" for h in d.get("/apps")["hotkeys"]), "keys")
    d.tap("ctrl", "alt", "y")
    d.state(keyboard_layout="us")
    page("shortcuts")
    d.press(tag="shortcuts:reset")
    d.tap(*SWITCH)
    d.state(keyboard_layout="de")
    print("PASS The keys of the switch can change, and an older shortcut keeps its keys", flush=True)


def machine_without_ps2():
    """QEMU sends the keys to the USB keyboard when the machine has no other one."""
    text = subprocess.run(["qemu-system-x86_64", "-machine", "q35,help"], capture_output=True, text=True).stdout
    return ("-machine", "i8042=off") if "i8042" in text else ()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, required=True)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        root, linux, esp, monitor = tmp / "root", tmp / "linux.img", tmp / "esp.img", tmp / "monitor"
        (root / "etc").mkdir(parents=True)
        (root / "etc/vconsole.conf").write_text("KEYMAP=es\nXKBLAYOUT=us,es\n")
        with linux.open("wb") as disk:
            disk.truncate(64 << 20)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-d", root, linux], check=True)
        build_image(str(args.efi), str(esp), None, net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        qmp = ("-qmp", f"unix:{monitor},server=on,wait=off")

        def step(name, *checks):
            capture = args.capture and args.capture / name
            if capture:
                capture.mkdir(parents=True, exist_ok=True)

            def run(port):
                print(f"-- {name} keyboard", flush=True)
                desktop = Keyboard(port, capture, monitor)
                for check in checks:
                    check(desktop)
            return run

        def kept(d):
            d.state(keyboard_layout="de")
            assert d.config() == {"chosen": "de,us", "layouts": "de,us", "found": False}, d.config()
            print("PASS The list stays after a restart and starts with its first layout", flush=True)

        usb = (*machine_without_ps2(), "-device", "qemu-xhci,id=usb", "-device", "usb-kbd,bus=usb.0")
        probe(tmp, esp, volumes=(linux,), extra_devices=(*usb, *qmp),
              exercise=step("usb", the_page_of_the_settings, types_with_each_layout, lambda d: d.layouts("de,us")))
        probe(tmp, esp, extra_devices=qmp, exercise=step("ps2", kept, types_with_each_layout))


if __name__ == "__main__":
    main()
