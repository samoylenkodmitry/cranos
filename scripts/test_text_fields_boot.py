#!/usr/bin/env python3
"""Edit the text of a search field, of the editor and of the launcher with the keys and with the mouse."""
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

    def mouse(self, action, x, y):
        self.post("/input", dict(type="mouse", action=action, x=round(x), y=round(y)))
        time.sleep(0.1)

    def drag(self, *points):
        self.mouse("down", *points[0])
        for point in points[1:]:
            self.mouse("move", *point)
        self.mouse("up", *points[-1])

    def clicks(self, x, y, times):
        """Click at a new place. The pause ends a row of earlier clicks."""
        time.sleep(0.7)
        for _ in range(times):
            self.post("/input", dict(type="mouse", action="click", x=round(x), y=round(y)))
        time.sleep(0.15)

    def edit_menu(self, command):
        """Choose a command of the menu Edit. Return the commands that were not gray."""
        self.press(tag="bar:edit")
        wait(lambda: self.controls(tag=f"edit:{command}"), "the menu Edit does not open")
        ready = {c["tag"].removeprefix("edit:") for c in self.controls() if c["tag"].startswith("edit:") and c["enabled"]}
        self.press(tag=f"edit:{command}")
        wait(lambda: not self.controls(tag=f"edit:{command}"), "the menu Edit stays open")
        return ready

    def copies(self, text):
        self.key("c", ctrl=True)
        self.clipboard(text)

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

    d.key("z", ctrl=True)
    d.shows("again")
    d.key("z", ctrl=True)
    d.key("z", ctrl=True)
    d.shows("alpha betabetc")
    d.key("Z", ctrl=True, shift=True)
    d.key("y", ctrl=True)
    d.shows("again")
    d.key("a", ctrl=True)
    d.text("alpha beta gamma")
    d.shows("alpha beta gamma")
    print("PASS Ctrl+Z takes a change back, and Ctrl+Y makes it again", flush=True)

    # The menu Edit does the same as the keys. The field keeps the keyboard.
    assert d.edit_menu("undo") == {"undo", "all", "paste"}
    d.shows("alpha beta ")
    assert d.edit_menu("redo") == {"undo", "redo", "all", "paste"}
    d.shows("alpha beta gamma")
    d.edit_menu("all")
    d.post("/clipboard", dict(text="old"))
    assert d.edit_menu("copy") == {"undo", "cut", "copy", "all", "paste"}
    d.clipboard("alpha beta gamma")
    d.edit_menu("cut")
    d.edit_menu("paste")
    d.edit_menu("paste")
    d.shows("alpha beta gammaalpha beta gamma")
    d.edit_menu("undo")
    d.key("End")
    d.shows("alpha beta gamma")
    print("PASS The menu Edit changes the text of the field", flush=True)

    # The text begins after the symbol of the field. A press before it gives only the keyboard.
    field = d.control(tag="installer:query")
    left, right = field["x"] + 30, field["x"] + field["w"] - 12
    y = field["y"] + field["h"] / 2
    d.clicks(left + 8, y, 2)
    d.copies("alpha")
    d.clicks(left + 8, y, 3)
    d.screen("field-mouse")
    d.copies("alpha beta gamma")
    d.drag((right, y), (left + 60, y + 90), (left - 6, y))
    d.text("1")
    d.shows("1")
    d.key("z", ctrl=True)
    d.shows("alpha beta gamma")
    d.clicks(left + 1, y, 1)
    d.key("Right", 6)
    # The key without a letter holds Shift for the click.
    d.key("F13", action="down", shift=True)
    d.clicks(right, y, 1)
    d.key("F13", action="up")
    d.copies("beta gamma")
    print("PASS The mouse selects a word, the whole text and a part of it", flush=True)

    # Without a field the page gets the keys, and the menu Edit has nothing to change.
    d.key("Escape")
    wait(lambda: d.get("/desktop")["active_input"] == "none", "the field keeps the keyboard")
    d.press(tag="bar:edit")
    rows = wait(lambda: [c for c in d.controls() if c["tag"].startswith("edit:")], "the menu Edit does not open")
    assert len(rows) == 6 and not any(c["enabled"] for c in rows), rows
    d.key("Escape")
    wait(lambda: not d.controls(tag="edit:undo"), "Escape does not close the menu Edit")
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

    line = lambda number: d.control(tag=f"editor:line:{number}")
    middle = lambda place: place["y"] + place["h"] / 2
    left = line(1)["x"] + 46
    d.drag((left + 1, middle(line(2))), (left + 200, middle(line(3))))
    d.screen("editor-mouse")
    d.copies("a two\nthree")
    d.clicks(left + 20, middle(line(2)), 2)
    d.copies("two")
    print("PASS The mouse selects over two lines of the editor", flush=True)

    d.key("a", ctrl=True)
    lines = [f"line {number}" for number in range(1, 61)]
    # One request takes 256 characters.
    for part in range(0, 60, 20):
        d.text("\n" * bool(part) + "\n".join(lines[part:part + 20]))
        d.shows(lines[part + 19])
    # The page follows the cursor to a new line at the end and back.
    d.shows(lines[-1])
    d.screen("editor-end")
    assert not d.controls(tag="editor:line:1"), d.controls(tag="editor:line:1")
    d.key("Up", 59)
    d.shows(lines[0])
    assert not d.controls(tag="editor:line:60"), d.controls(tag="editor:line:60")
    # The wheel moves the page, and the page stays there without a new place of the cursor.
    d.mouse("move", left + 100, middle(line(3)))
    for _ in range(12):
        d.post("/input", dict(type="mouse", action="wheel", delta=-12))
    wait(lambda: not d.controls(tag="editor:line:1"), "the wheel does not move the page")
    time.sleep(1.5)
    assert not d.controls(tag="editor:line:1"), "the page went back to the cursor"
    d.text("x")
    d.shows("line 1x")
    print("PASS The page of the editor follows its cursor", flush=True)

    # A press on the text of a field brings its window to the front.
    for app, zone in ("triage", "left"), ("editor", "right"):
        d.post("/desktop", dict(action="snap", app=app, zone=zone))
    for tag, app, field, typed in (("installer:query", "System", "installer_query", "alpha beta gamma!"),
                                   ("editor:line:1", "Code", "editor_body", "line 1x!")):
        assert d.get("/desktop")["focused"] != app
        d.press(tag=tag)
        wait(lambda: (now := d.get("/desktop"))["focused"] == app and now["active_input"] == field, f"no focus: {tag}")
        d.key("End")
        d.text("!")
        d.shows(typed)
    d.screen("two-windows")
    print("PASS A press on a field behind another window brings its window to the front", flush=True)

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

    def save_is_ready():
        d.press(tag="bar:file")
        ready = wait(lambda: d.controls(tag="menu:save"), "the menu File does not open")[0]["enabled"]
        d.key("Escape")
        wait(lambda: not d.controls(tag="menu:save"), "Escape does not close the menu File")
        return ready

    def write(text):
        """The editor saves only a program without an error."""
        d.press(tag="editor:line:1")
        d.key("a", ctrl=True)
        d.text(text)
        d.shows(text)
        assert save_is_ready(), "Save is gray after a change"
    write("ret")
    d.press(tag="bar:file")
    d.press(tag="menu:save")
    wait(lambda: not save_is_ready(), "Save of the menu bar does not save")
    write("nop")
    d.key("s", ctrl=True)
    wait(lambda: not save_is_ready(), "Ctrl+S does not save")
    d.shows("nop")
    print("PASS The menu File and Ctrl+S save the text of the editor", flush=True)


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
