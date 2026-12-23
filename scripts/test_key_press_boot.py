#!/usr/bin/env python3
"""Return and Space press a control only while it shows the ring of the keyboard focus.

A click can remove a row. The next row then takes the place of the control that the person clicked.
A key that repeats the last click would remove the next row too.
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


def exercise(port, capture):
    client = CranosClient("127.0.0.1", port)
    d = Desktop(client, capture)

    def rows(start):
        found = [c for c in d.controls(clickable=True) if c["tag"].startswith(start)]
        return [c["tag"] for c in sorted(found, key=lambda c: c["y"])]

    def wait(check, message, timeout=15):
        end = time.monotonic() + timeout
        while not (value := check()):
            assert time.monotonic() < end, (message, [c["label"] for c in d.controls()])
            time.sleep(0.1)
        return value

    def key(code, **held):
        d.post("/input", dict(type="key", code=code, **held))

    def settled(start, number):
        """Wait for this number of rows, then see that it stays."""
        end = time.monotonic() + 15
        while len(rows(start)) != number:
            assert time.monotonic() < end, (start, number, rows(start))
            time.sleep(0.1)
        time.sleep(1)
        assert len(rows(start)) == number, (start, number, rows(start))

    def click_then_press(start, name):
        before = rows(start)
        assert len(before) > 3, before
        d.press(tag=before[0])
        settled(start, len(before) - 1)
        for code in (" ", "Enter"):
            key(code)
            settled(start, len(before) - 1)
        assert rows(start) == before[1:], (before, rows(start))
        d.screen(name)

    # A list of a panel over the desktop.
    for text in ("one", "two", "three", "four", "five"):
        assert d.post("/clipboard", dict(text=text))["ok"]
    d.press(tag="bar:clipboard")
    click_then_press("clipboard:delete:", "keys-clipboard")
    # Tab brings the ring to the next control. Now a key presses it.
    before = json.dumps(d.get("/clipboard"))
    for _ in range(12):
        key("Tab")
        key("Enter")
        time.sleep(0.5)
        if json.dumps(d.get("/clipboard")) != before:
            break
    else:
        raise AssertionError("Return does not press the control with the ring")
    key("Escape")
    print("PASS A key presses only the control with the ring in a panel", flush=True)

    # A list of a window.
    d.post("/desktop", dict(action="open", app="system", x=40, y=30, w=1000, h=640))
    d.press(tag="settings:shortcuts")
    click_then_press("shortcut:remove:", "keys-shortcuts")
    print("PASS A key does not repeat the last click in a window", flush=True)

    # A text field keeps both keys. Return runs the command, so the field is empty again.
    d.post("/desktop", dict(action="open", app="terminal", x=40, y=30, w=900, h=600))
    d.press(tag="terminal:command")
    d.post("/input", dict(type="text", text="two words\n"))
    wait(lambda: "Type help" in d.control(tag="terminal:command")["label"], "Return does not run the command")
    wait(lambda: any("two words" in c["label"] for c in d.controls()), "the command has no Space")
    # So does the field of a small app. Its window belongs to CranOS, and its content does not.
    app = """fn App() {
        let name = remember_text_state("");
        Column(|| { TextField(name); Text("Name: [" + name.text() + "]"); });
    }"""
    reply = d.post("/tool", dict(name="compose_app", args=dict(action="run", name="keys", code=app)))
    assert reply["ok"], reply
    label = wait(lambda: [c for c in d.controls() if c["label"] == "Name: []"], "the app does not open")[0]
    # The field stands above the label.
    d.post("/input", dict(type="mouse", action="click", x=round(label["x"] + 60), y=round(label["y"] - 14)))
    d.post("/input", dict(type="text", text="two words"))
    wait(lambda: any(c["label"] == "Name: [two words]" for c in d.controls()), "the app does not get the Space")
    d.screen("keys-app")
    print("PASS A text field keeps Return and Space", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, required=True)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    if args.capture:
        args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        build_image(str(args.efi), str(tmp / "esp.img"), None,
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        probe(tmp, tmp / "esp.img", exercise=lambda port: exercise(port, args.capture))


if __name__ == "__main__":
    main()
