#!/usr/bin/env python3
"""Edit the text of a search field, of the editor and of the launcher with the keys of a text field."""
import argparse
from pathlib import Path
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_rust_app import Desktop
from test_settings_boot import wait
from test_task_boot import probe


class Fields(Desktop):
    def key(self, code, times=1, **held):
        for _ in range(times):
            self.post("/input", dict(type="key", code=code, **held))

    def text(self, text):
        self.post("/input", dict(type="text", text=text))

    def shows(self, text):
        """Wait for a label with exactly this text."""
        labels = lambda: [c["label"] for c in self.controls()]
        wait(lambda: text in labels(), lambda: (text, labels()))

    def clipboard(self, text):
        wait(lambda: self.get("/clipboard")["text"] == text, lambda: (text, self.get("/clipboard")))


def exercise(port, capture):
    d = Fields(CranosClient("127.0.0.1", port), capture)
    d.post("/clipboard", dict(text="old"))

    # End would move the page of the installer. The field keeps its place.
    d.post("/desktop", dict(action="open", app="triage"))
    d.press(tag="settings:installer")
    d.press(tag="installer:query")
    place = d.control(tag="installer:query")["y"]
    d.text("beta")
    d.key("Home")
    d.text("alpha ")
    d.key("End")
    time.sleep(0.5)
    assert [c["y"] for c in d.controls(tag="installer:query")] == [place], "End moved the page"
    d.text(" c")
    d.shows("alpha beta c")
    print("PASS Home and End move the cursor of the field, and the page stays", flush=True)

    d.key("Left", 2)
    d.key("Left", 4, shift=True)
    d.screen("field-selection")
    d.key("c", ctrl=True)
    d.clipboard("beta")
    d.key("x", ctrl=True)
    d.shows("alpha  c")
    d.key("v", ctrl=True)
    d.key("v", ctrl=True)
    d.shows("alpha betabeta c")
    d.key("Delete")
    d.key("Backspace")
    d.shows("alpha betabetc")
    print("PASS Shift with an arrow key selects, and the clipboard keys work", flush=True)

    d.key("a", ctrl=True)
    d.key("Backspace")
    wait(lambda: not any("betabet" in c["label"] for c in d.controls()), "Ctrl+A did not select the text")
    assert d.get("/desktop")["active_input"] == "installer_query"
    d.text("again")
    d.key("a", ctrl=True)
    d.text("new")
    d.shows("new")
    print("PASS Ctrl+A selects the text of the field", flush=True)

    # Without a field the page gets the keys.
    d.key("Escape")
    wait(lambda: d.get("/desktop")["active_input"] == "none", "the field keeps the keyboard")
    d.key("End")
    wait(lambda: [c["y"] for c in d.controls(tag="installer:query")] != [place], "End does not move the page")
    d.key("Home")
    wait(lambda: d.control(tag="installer:query")["y"] == place, "Home does not move the page")
    print("PASS The page scrolls with Home and End when no field has the focus", flush=True)

    d.post("/desktop", dict(action="open", app="editor"))
    d.press(tag="editor:name")
    wait(lambda: d.get("/desktop")["active_input"] == "editor_name", "the name does not get the keyboard")
    d.press(tag="editor:line:1")
    wait(lambda: d.get("/desktop")["active_input"] == "editor_body", "the line does not get the keyboard")
    d.key("a", ctrl=True)
    d.text("one\ntwo\nthree")
    d.key("Up")
    d.key("Home")
    d.text("a ")
    d.key("Up", shift=True)
    d.screen("editor-selection")
    d.shows("a two")
    d.key("Home", ctrl=True)
    d.key("End", shift=True, ctrl=True)
    d.key("c", ctrl=True)
    d.clipboard("one\na two\nthree")
    print("PASS The cursor of the editor goes to each line", flush=True)

    d.post("/desktop", dict(action="launcher"))
    query = lambda: d.get("/desktop")["launcher_query"]
    d.text("eded")
    d.key("Left", 2, shift=True)
    d.key("Backspace")
    wait(lambda: query() == "ed", query)
    d.key("a", ctrl=True)
    d.text("fil")
    wait(lambda: query() == "fil", query)
    d.screen("launcher-query")
    print("PASS The launcher uses the same keys", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, required=True)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    if args.capture:
        args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        # The page of the installer is longer than a window on the small screen of this display.
        probe(tmp, tmp / "esp.img", vga="cirrus", exercise=lambda port: exercise(port, args.capture))


if __name__ == "__main__":
    main()
