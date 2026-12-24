#!/usr/bin/env python3
"""Return and Space press a control only while it shows the ring of the keyboard focus.

The Tab key gives a control the focus and the ring. A click hides the ring, but the control keeps the
focus. A key would then press a control that the person cannot see.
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

    def page():
        return [(c["tag"], c["label"], c["selected"], c["toggled"]) for c in d.controls(owner="desktop:system")]

    def open_page():
        d.post("/desktop", dict(action="open", app="system", x=40, y=30, w=1000, h=640))
        d.press(tag="settings:shortcuts")
        wait(lambda: len(rows("shortcut:guest:")) > 2, "the page shows no shortcuts")
        return page()

    def with_ring():
        """Return presses the control with the ring."""
        for control in range(1, 9):
            before = open_page()
            key("Tab")
            key("Enter")
            time.sleep(1)
            if (after := page()) != before:
                d.screen("keys-ring")
                print(f"  step {control} changed {[c for c in after if c not in before][:3] or 'the window'}", flush=True)
                # The control can wait for the keys of a new shortcut.
                key("Escape")
                return
        raise AssertionError("Return does not press the control with the ring")

    def without_ring():
        """Return and Space leave a control alone after a click hid its ring."""
        for code in ("Enter", " "):
            for control in range(1, 9):
                before = open_page()
                key("Tab")
                d.press(tag="settings:shortcuts")
                key(code)
                time.sleep(1)
                if page() != before:
                    d.screen("keys-hidden")
                    raise AssertionError(f"{code!r} pressed a control without a ring, step {control}")

    def text_fields():
        """A text field of CranOS and one of a small app keep both keys."""
        d.post("/desktop", dict(action="open", app="terminal", x=40, y=30, w=900, h=600))
        d.press(tag="terminal:command")
        d.post("/input", dict(type="text", text="two words\n"))
        # Return runs the command, so the field is empty again.
        wait(lambda: "Type help" in d.control(tag="terminal:command")["label"], "Return does not run the command")
        wait(lambda: any("two words" in c["label"] for c in d.controls()), "the command has no Space")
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

    failed = []
    for part in (without_ring, with_ring, text_fields):
        try:
            part()
            print(f"PASS {part.__doc__}", flush=True)
        except AssertionError as error:
            failed.append(part.__name__)
            print(f"  FAILED {part.__doc__} {str(error)[:600]}", flush=True)
            d.screen(f"failed-{part.__name__}")
    assert not failed, failed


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
