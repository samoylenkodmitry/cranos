#!/usr/bin/env python3
"""Use the Files window with the pointer and the keyboard: places, history, preview and search."""
import argparse
import json
from pathlib import Path
import socket
import struct
import tempfile
import time
from urllib.parse import quote

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_rust_app import Desktop
from test_task_boot import probe

NOTE = "The quick brown walrus reads the boot order.\n"


def remote_ctrl_c(port):
    """Press Ctrl and C at the remote screen (RFB 3.8) and let both go."""
    with socket.create_connection(("127.0.0.1", port), timeout=10) as screen:
        for size, answer in ((12, b"RFB 003.008\n"), (2, b"\x01"), (4, b"\x01")):
            assert len(screen.recv(size, socket.MSG_WAITALL)) == size
            screen.sendall(answer)
        *_, length = struct.unpack(">HH16xI", screen.recv(24, socket.MSG_WAITALL))
        screen.recv(length, socket.MSG_WAITALL)
        for down, key in ((1, 0xFFE3), (1, ord("c")), (0, ord("c")), (0, 0xFFE3)):
            screen.sendall(struct.pack(">BBxxI", 4, down, key))
        time.sleep(1)


def exercise(port, screen_port, capture):
    client = CranosClient("127.0.0.1", port)
    d = Desktop(client, capture)

    def shown():
        return {c["tag"]: c for c in d.controls() if c["tag"].startswith("files:")}

    def names():
        return sorted(tag.split(":", 2)[2] for tag in shown() if tag.startswith("files:item:"))

    def folders():
        rows = [c for tag, c in shown().items() if tag.startswith("files:path:")]
        return [c["label"] for c in sorted(rows, key=lambda c: c["x"])]

    def wait(check, message, timeout=20):
        end = time.monotonic() + timeout
        while not (value := check()):
            assert time.monotonic() < end, (message, folders(), names())
            time.sleep(0.1)
        return value

    def open_row(name):
        point = d.center(d.control(tag=f"files:item:{name}", clickable=True))
        for _ in range(2):
            d.post("/input", dict(type="mouse", action="click", x=point[0], y=point[1]))

    def key(code):
        d.post("/input", dict(type="key", code=code))

    # The boot volume, two folders down, then back and forward through the history.
    d.post("/desktop", dict(action="open", app="files", x=40, y=20, w=940, h=560))
    d.press(tag="files:place:esp0")
    wait(lambda: "EFI" in names(), "no boot volume")
    d.screen("files-root")
    open_row("EFI")
    wait(lambda: folders() == ["Boot Volume", "EFI"], "the folder does not open")
    root = [name for name in names()]
    d.press(tag="files:back")
    wait(lambda: folders() == ["Boot Volume"], "back does not leave the folder")
    d.press(tag="files:forward")
    wait(lambda: folders() == ["Boot Volume", "EFI"] and names() == root, "forward does not return")
    d.press(tag="files:up")
    wait(lambda: folders() == ["Boot Volume"], "up does not reach the disk")
    print("PASS A double click opens a folder, and the history goes both ways", flush=True)

    # A click after a key with Ctrl is a plain click. With Ctrl two clicks open no folder.
    for name, press in (("network", lambda: d.post("/input", dict(type="key", code="c", ctrl=True))),
                        ("remote screen", lambda: remote_ctrl_c(screen_port))):
        press()
        open_row("EFI")
        wait(lambda: folders() == ["Boot Volume", "EFI"], f"Ctrl stays down after a key of the {name}")
        d.press(tag="files:up")
        wait(lambda: folders() == ["Boot Volume"], "up does not reach the disk")
        print(f"PASS Ctrl goes up after a key of the {name}", flush=True)

    # One click selects a file and shows its text. The arrow keys move the selection.
    open_row("EFI")
    wait(lambda: folders() == ["Boot Volume", "EFI"], "the folder does not open")
    open_row(next(name for name in names() if name.lower() == "cranos"))
    wait(lambda: "NOTE.TXT" in names(), "the folder of CranOS does not open")
    place = folders()
    path = "/esp0/" + "/".join(place[1:]) + "/NOTE.TXT"
    d.press(tag="files:item:NOTE.TXT")
    wait(lambda: "files:open" in shown() and any("walrus" in c["label"] for c in d.controls()), "no preview")
    d.screen("files-preview")
    rows = {tag: c["selected"] for tag, c in shown().items() if tag.startswith("files:item:")}
    assert [tag for tag, selected in rows.items() if selected] == ["files:item:NOTE.TXT"], rows
    key("Up")
    wait(lambda: not shown()["files:item:NOTE.TXT"]["selected"], "the Up key does not move the selection")
    key("Down")
    wait(lambda: shown()["files:item:NOTE.TXT"]["selected"], "the Down key does not return")
    assert d.get("/desktop")["focused"].lower() == "files", d.get("/desktop")
    key("Enter")
    wait(lambda: "files:list" in shown() and "files:item:NOTE.TXT" not in shown(), "the file does not fill the window")
    d.screen("files-reader")
    key("Escape")
    wait(lambda: "files:item:NOTE.TXT" in shown(), "Escape does not bring the list back")
    print("PASS A file opens with the keyboard and closes with Escape", flush=True)

    # The menu of a row belongs to this row, and it opens at the pointer.
    other = next(name for name in names() if name != "NOTE.TXT")
    d.press(tag=f"files:item:{other}")
    wait(lambda: shown()[f"files:item:{other}"]["selected"], "a click selects no row")
    point = d.center(d.control(tag="files:item:NOTE.TXT", clickable=True))
    d.post("/input", dict(type="mouse", action="click", x=point[0], y=point[1], button=1))
    wait(lambda: "files:menu:open" in shown(), "the menu has no Open")
    row = shown()["files:menu:open"]
    assert abs(row["x"] - point[0]) < 40 and 0 <= row["y"] - point[1] < 40, (point, row)
    # Return and Space do not reach the list behind the menu.
    for code in ("Enter", " "):
        key(code)
        time.sleep(1)
        assert "files:menu:open" in shown() and "files:list" not in shown(), f"{code!r} went to the list behind the menu"
    d.press(tag="files:menu:open")
    wait(lambda: "files:list" in shown() and any("walrus" in c["label"] for c in d.controls()), "Open shows another file")
    key("Escape")
    wait(lambda: "files:item:NOTE.TXT" in shown(), "Escape does not bring the list back")
    print("PASS The menu of a row opens at the pointer and opens the file of this row", flush=True)

    # The app for a kind of file is a choice of the user, and the standard app returns.
    def default():
        return d.get("/intents?path=" + quote(path, safe=""))["default"]

    before = default()
    d.press(tag="files:open-with")
    d.screen("files-open-with")
    rows = [c for c in d.controls(clickable=True) if c["tag"].startswith("files:always:")]
    d.click(d.center(next(c for c in rows if c["label"] == "Code Studio")))
    wait(lambda: default() == "native:editor", "the choice changed nothing")
    d.press(tag="files:open-with")
    d.press(tag="files:default")
    wait(lambda: default() == before, "the standard app does not return")
    print("PASS Open With stores a default app and takes it back", flush=True)

    # The Tab key brings the ring to the button. Its menu opens at the button, not at the pointer.
    d.press(tag="files:item:NOTE.TXT")
    d.post("/input", dict(type="mouse", action="move", x=8, y=700))
    def focused():
        return next(((c["tag"], c["x"], c["y"]) for c in d.controls() if c["focused"]), None)

    for _ in range(60):
        ring = focused()
        key("Tab")
        # The ring moves in a later pass of the desktop. A second Tab before that would go one step too far.
        wait(lambda: focused() != ring, "the Tab key does not move the ring")
        if (ring := focused()) and ring[0] == "files:open-with":
            break
    else:
        raise AssertionError(("the Tab key does not reach the button", ring))
    key("Enter")
    wait(lambda: "files:default" in shown() or any(tag.startswith("files:always:") for tag in shown()), "Return opens no menu")
    d.screen("files-key-menu")
    left = min(c["x"] for tag, c in shown().items() if tag.startswith("files:always:"))
    top = min(c["y"] for tag, c in shown().items() if tag.startswith("files:always:"))
    assert abs(left - ring[1]) < 60 and 0 < top - ring[2] < 200, (ring, left, top)
    key("Escape")
    wait(lambda: not any(tag.startswith("files:always:") for tag in shown()), "Escape does not close the menu")
    # A click after the key opens the menu at the pointer again.
    x, y = d.center(d.control(tag="files:item:NOTE.TXT", clickable=True))
    d.post("/input", dict(type="mouse", action="click", x=x, y=y, button=1))
    row = wait(lambda: shown().get("files:menu:open"), "the right button opens no menu after a key")
    assert abs(row["x"] - x) < 40 and 0 <= row["y"] - y < 40, (x, y, row)
    key("Escape")
    wait(lambda: "files:menu:open" not in shown(), "Escape does not close the menu of the item")
    print("PASS The menu of a button opens at the button when a key pressed it", flush=True)

    # Nobody can change the boot volume. Its menu shows the commands in gray, with the reason.
    code, reply = client.post_json("/desktop", {"action": "files_change", "op": "access", "path": path})
    access = json.loads(reply)
    assert code == 200 and access["writable"] is False and access["reason"], (code, reply)
    point = d.center(d.control(tag="files:item:NOTE.TXT", clickable=True))
    d.post("/input", dict(type="mouse", action="click", x=point[0], y=point[1], button=1))
    wait(lambda: "files:menu:trash" in shown(), "a right click opens no menu")
    d.screen("files-item-menu")
    rows = {tag: c["enabled"] for tag, c in shown().items() if tag.startswith("files:menu:")}
    assert [tag for tag, enabled in rows.items() if enabled] == ["files:menu:open"] and len(rows) == 6, rows
    key("Escape")
    wait(lambda: "files:menu:trash" not in shown(), "Escape does not close the menu")

    # The menu bar has the same commands with the same reason.
    def bar(menu):
        d.press(tag=f"bar:{menu}")
        wait(lambda: any(tag.startswith("files:menu:") for tag in shown()), f"the menu {menu} does not open")
        return {tag.removeprefix("files:menu:"): c["enabled"] for tag, c in shown().items() if tag.startswith("files:menu:")}

    def close():
        key("Escape")
        wait(lambda: not any(tag.startswith("files:menu:") for tag in shown()), "Escape does not close the menu")

    rows = bar("file")
    assert set(rows) == {"new", "open", "rename", "duplicate", "trash", "eject"}, rows
    assert [name for name, enabled in rows.items() if enabled] == ["open"], rows
    # A long reason has several lines.
    words = " ".join(c["label"].strip() for c in d.controls(window="__file_menu"))
    assert access["reason"] in words, words
    d.screen("files-bar-file")
    close()
    rows = bar("edit")
    assert set(rows) == {"cut", "copy", "paste", "all"} and rows["all"], rows
    d.press(tag="files:menu:all")
    wait(lambda: all(c["selected"] for tag, c in shown().items() if tag.startswith("files:item:")), "Select All selects not all")
    d.press(tag="files:item:NOTE.TXT")
    bar("file")
    d.press(tag="files:menu:open")
    wait(lambda: "files:list" in shown(), "Open of the menu bar opens no file")
    # The page of a file has no list, so only the disks are left.
    assert not any(bar("edit").values()), "Edit changes a list that nobody sees"
    close()
    key("Escape")
    wait(lambda: "files:item:NOTE.TXT" in shown(), "Escape does not bring the list back")
    print("PASS The menus File and Edit have the commands of the list", flush=True)
    for code in ("Delete", "F2"):
        key(code)
        wait(lambda: shown().get("files:notice", {}).get("label") == access["reason"], f"{code} does not say why nothing happens")
        key("Escape")
        wait(lambda: "files:notice" not in shown(), "Escape does not close the message")
    code, reply = client.post_json("/desktop", {"action": "files_change", "op": "trash", "path": path})
    if code == 200:
        change = json.loads(reply)["id"]
        ask = {"action": "files_change", "op": "status", "id": change}
        state = wait(lambda: (now := json.loads(client.post_json("/desktop", ask)[1]))["state"] in ("done", "failed") and now,
                     "the change does not end")
        assert state["state"] == "failed", state
    assert "files:name" not in shown() and "NOTE.TXT" in names(), "a key changed the boot volume"
    print("PASS A volume that nobody can change shows the reason", flush=True)

    # Without an index the search offers to build one. Then it finds the text of the file.
    assert d.get("/desktop")["active_input"] == "none", d.get("/desktop")
    # Return goes to the search field, because it is newer than the ring of this button.
    key("Tab")
    assert wait(lambda: next((c for c in d.controls() if c["focused"]), None), "the Tab key gives no focus")["clickable"]
    d.post("/input", dict(type="key", code="f", ctrl=True))
    wait(lambda: d.get("/desktop")["active_input"] == "files_search", "Ctrl+F does not start a search")
    d.post("/input", dict(type="text", text="walrus"))
    key("Enter")
    d.press(tag="files:index")
    wait(lambda: "files:hit:0" in shown(), "no match", timeout=60)
    d.screen("files-search")
    d.press(tag="files:hit:0")
    wait(lambda: "files:hit:0" not in shown(), "the match does not open")
    key("Escape")
    wait(lambda: "files:hit:0" in shown(), "Escape does not return to the matches")
    key("Escape")
    wait(lambda: "files:item:NOTE.TXT" in shown(), "Escape does not return to the folder")
    d.press(tag="files:item:NOTE.TXT")
    d.post("/input", dict(type="key", code="f", ctrl=True))
    wait(lambda: d.get("/desktop")["active_input"] == "files_search", "Ctrl+F does not start a search")
    key("Up")
    wait(lambda: d.get("/desktop")["active_input"] == "none", "an arrow key does not go from the search field to the list")
    wait(lambda: not shown()["files:item:NOTE.TXT"]["selected"], "the arrow key does not move the selection")
    print("PASS The search builds its index and opens a match", flush=True)

    # Hidden files stay hidden until the menu shows them.
    d.press(tag="files:more")
    d.screen("files-menu")
    d.press(tag="files:hidden")
    d.press(tag="files:place:ram")
    wait(lambda: folders() == ["Memory"], "no memory disk")
    d.press(tag="files:back")
    wait(lambda: folders() == place, "back does not leave the memory disk")
    print("PASS Places, menu and history work together", flush=True)

    # The tiled layout puts the windows side by side. The floating layout puts them back.
    def span(title):
        found = [c for c in d.controls() if c["window"].startswith(title)]
        return min(c["x"] for c in found), max(c["x"] + c["w"] for c in found)

    def apart():
        files, chat = span("Files"), span("AI Chat")
        return files[1] <= chat[0] or chat[1] <= files[0]

    d.post("/desktop", dict(action="open", app="chat"))
    wait(lambda: any(c["window"].startswith("AI Chat") for c in d.controls()), "no chat window")
    before = span("Files"), span("AI Chat")
    assert not apart(), before
    d.post("/desktop", dict(action="tile"))
    wait(apart, "the windows still overlap")
    d.screen("files-tiled")
    d.post("/desktop", dict(action="float"))
    wait(lambda: (span("Files"), span("AI Chat")) == before, "the windows do not return")
    print("PASS The layout moves the windows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, required=True)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    if args.capture:
        args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        note = tmp / "NOTE.TXT"
        note.write_text(NOTE)
        for name, vga in (("wide", "std"), ("narrow", "cirrus")):
            folder = tmp / name
            folder.mkdir()
            # Each run changes its disk.
            build_image(str(args.efi), str(folder / "esp.img"), None, extra_esp_files=[("NOTE.TXT", str(note))],
                        net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
            capture = args.capture / name if args.capture else None
            if capture:
                capture.mkdir(exist_ok=True)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                screen = sock.getsockname()[1]
            probe(folder, folder / "esp.img", vga=vga, remote_screen=screen,
                  exercise=lambda port: exercise(port, screen, capture))


if __name__ == "__main__":
    main()
