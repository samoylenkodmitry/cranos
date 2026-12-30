#!/usr/bin/env python3
"""Change files in the Files window and through the desktop API, under nested AMD SVM.

The disk has the files of a person, an installed Linux and a small volume that gets full. It also has
an NTFS and an exFAT volume when this computer has the tools to make them. The first boot uses the
window. It then sends each kind of change to each file system and tries the guards. The second boot
loses the power after a change. In the third boot the storage guest ends inside a change. In the
fourth boot a slow disk shows that the desktop stays responsive.

The other boots copy and move items between disks: in the window, with a power cut during the copy
and during the delete of the old items, and with a storage guest that ends inside a move. The last boot
asks for a restart and for a shutdown while a copy runs.

The host needs KVM with nested AMD SVM, e2fsprogs and a C compiler with a static libc. Pass the CranOS
guest kernel. Its virtio_mmio driver and its file systems are built in.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import struct
import subprocess
import tempfile
import time
import uuid
import zlib

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from make_usb_image import build_image
from test_rust_app import Desktop
from test_shell_boot import turns_off
from test_storage_faults_boot import BUILD, next_start, start, vfs
from test_task_boot import probe

SECTOR = 512
MIB = 1 << 20
PERSON_MIB = 192
STORE_MIB = 64
OTHER_MIB = 256
BIG = 96 * MIB
HEAP = 6000
LINUX = uuid.UUID("0FC63DAF-8483-4772-8E79-3D69D8477DE4")
WINDOWS = uuid.UUID("EBD0A0A2-B9E5-4433-87C0-68B6B72699C7")


def write_disk(path, parts):
    """Write a GPT disk. Each part is an image and a type. The first part starts at 1 MiB."""
    offsets, place = [], MIB
    entries = bytearray(128 * 128)
    for index, (image, kind) in enumerate(parts):
        size = image.stat().st_size
        assert size % SECTOR == 0, image
        entries[index * 128:index * 128 + 56] = kind.bytes_le + uuid.uuid4().bytes_le + struct.pack(
            "<QQQ", place // SECTOR, (place + size) // SECTOR - 1, 0)
        offsets.append(place)
        place = (place + size + MIB - 1) // MIB * MIB
    total = place // SECTOR + 2048
    disk = uuid.uuid4().bytes_le

    def header(here, other, table):
        text = bytearray(struct.pack("<8sIIIIQQQQ16sQIII", b"EFI PART", 0x10000, 92, 0, 0, here, other, 34,
                                     total - 34, disk, table, 128, 128, zlib.crc32(entries)))
        struct.pack_into("<I", text, 16, zlib.crc32(text))
        return bytes(text).ljust(SECTOR, b"\0")

    protective = bytearray(SECTOR)
    protective[446:462] = struct.pack("<BBBBBBBBII", 0, 0, 2, 0, 0xEE, 0xFF, 0xFF, 0xFF, 1, total - 1)
    protective[510:512] = b"\x55\xAA"
    with open(path, "wb") as out:
        out.truncate(total * SECTOR)
        out.write(bytes(protective) + header(1, total - 1, 2) + bytes(entries))
        out.seek((total - 33) * SECTOR)
        out.write(bytes(entries) + header(total - 1, 1, total - 33))
        for (image, _), offset in zip(parts, offsets):
            out.seek(offset)
            with open(image, "rb") as source:
                shutil.copyfileobj(source, out, 8 * MIB)


def file_system(tmp, tree, size):
    """Make an ext4 file system from a folder. Both have one name.

    mkfs.ext4 gives a small disk blocks of 1 KiB. A disk of a person has blocks of 4 KiB, and CranOS opens
    its saved states only there.
    """
    block = "4096" if size >= PERSON_MIB else "1024"
    image = tmp / f"{tree.name}.part"
    subprocess.run(["truncate", "-s", f"{size}M", image], check=True)
    subprocess.run(["mkfs.ext4", "-q", "-F", "-b", block, "-m", "0", "-d", tree, image], check=True)
    return image, LINUX


def make_two_volumes(tmp, kernel):
    """Make two large volumes and a small one for copies and moves."""
    person, other, small = (tmp / name for name in ("person", "other", "small"))
    for folder in ("boot", "docs/photos/old", "docs/set/deep", "outside"):
        (person / folder).mkdir(parents=True)
    shutil.copyfile(kernel, person / "boot/vmlinuz-linux-lts")
    for name, text in (("report.txt", "the report"), ("notes.txt", "one"), ("a:b.txt", "colon"), ("photos/a.jpg", "a"),
                       ("photos/old/b.jpg", "b"), ("../outside/keep.txt", "keep")):
        (person / "docs" / name).write_text(text)
    (person / "docs/photos/link").symlink_to("/outside")
    for name, mode in MODES.items():
        (person / "docs" / name).chmod(mode)
    os.utime(person / "docs/report.txt", (1_600_000_000, 1_600_000_000))
    (person / "docs/big.bin").write_bytes(os.urandom(BIG))
    for number in range(SET_FILES):
        folder = person / "docs/set" / ("deep" if number % 2 else "")
        (folder / f"{number}.bin").write_bytes(set_file(number))
    for tree in (other, small):
        tree.mkdir()
        (tree / f"{tree.name}.txt").write_text(tree.name)
    return [file_system(tmp, person, OTHER_MIB), file_system(tmp, other, OTHER_MIB), file_system(tmp, small, 8), *windows_volumes(tmp)]


SET_FILES = 40
MODES = {"report.txt": 0o600, "photos/a.jpg": 0o664, "photos/old": 0o775}


def set_file(number):
    """The text of one file of the folder that the moves take."""
    return hashlib.sha256(str(number).encode()).digest() * 8192


def windows_volumes(tmp):
    parts = []
    for name, tool in (("NTFS", ["mkntfs", "-F", "-Q", "-q"]), ("exFAT", ["mkfs.exfat"])):
        if not shutil.which(tool[0]):
            print(f"SKIP {name}: this computer has no {tool[0]}", flush=True)
            continue
        image = tmp / f"{name}.part"
        subprocess.run(["truncate", "-s", "64M", image], check=True)
        subprocess.run([*tool, image], check=True, stdout=subprocess.DEVNULL)
        parts.append((image, WINDOWS))
    return parts


def make_volumes(tmp, kernel):
    """Make the file systems. The volume of the person comes first."""
    person, system, small = (tmp / name for name in ("person", "system", "small"))
    for folder in ("boot", "docs/photos/old", "outside", "cranos/homes/editor/Downloads", "cranos/images"):
        (person / folder).mkdir(parents=True)
    shutil.copyfile(kernel, person / "boot/vmlinuz-linux-lts")
    for name, text in (("report.txt", "the report"), ("notes 1.txt", "one"), ("notes 2.txt", "two"),
                       ("photos/a.jpg", "a"), ("photos/old/b.jpg", "b"), ("../outside/keep.txt", "keep")):
        (person / "docs" / name).write_text(text)
    # CranOS writes its saved states past the file system. mkfs.ext4 makes a hole for each block of zeros.
    (person / "cranos/snapshots.img").write_bytes(b"\xff" * MIB * STORE_MIB)
    # A delete of these files takes longer than a few questions of a test.
    (person / "heap").mkdir()
    for number in range(HEAP):
        (person / "heap" / f"{number}").touch()
    # A recursive delete must not follow these links.
    (person / "docs/photos/link").symlink_to("/outside")
    (person / "docs/shortcut").symlink_to("../outside")
    for folder in ("etc", "usr/bin", "home/me"):
        (system / folder).mkdir(parents=True)
    (system / "etc/os-release").write_text("NAME=Test\n")
    (system / "usr/bin/tool").write_text("tool")
    (system / "home/me/notes.txt").write_text("mine")
    small.mkdir()
    (small / "last.txt").write_text("last")
    ext4 = [file_system(tmp, tree, size) for tree, size in ((person, PERSON_MIB), (system, 48), (small, 8))]
    return [*ext4, *windows_volumes(tmp)]


class Files:
    """The Files window, and the same changes through the API."""

    def __init__(self, desktop):
        self.client, self.d = desktop.client, desktop

    def ask(self, op, *paths, **more):
        code, reply = self.client.post_json("/desktop", {"action": "files_change", "op": op, "paths": paths, **more})
        return code, json.loads(reply)

    def begin(self, op, *paths, **more):
        code, reply = self.ask(op, *paths, **more)
        assert code == 200, (op, paths, code, reply)
        return reply["id"]

    def state(self, change):
        return self.ask("status", id=change)[1]

    def end(self, change, timeout=90):
        limit = time.monotonic() + timeout
        while (state := self.state(change))["state"] in ("waits", "runs"):
            assert time.monotonic() < limit, state
            time.sleep(0.05)
        return state

    def change(self, op, *paths, **more):
        state = self.end(self.begin(op, *paths, **more))
        assert state["state"] == "done", (op, paths, state)
        return state

    def access(self, path, timeout=30):
        """Reason why nobody can change `path`, or None, after CranOS looked at the volume."""
        limit = time.monotonic() + timeout
        while not (reply := self.ask("access", path)[1])["checked"]:
            assert time.monotonic() < limit, reply
            time.sleep(0.1)
        assert reply["writable"] is (reply["reason"] is None), reply
        return reply["reason"]

    def refused(self, op, *paths, **more):
        """A guard can answer at once or when it has looked at the disk."""
        code, reply = self.ask(op, *paths, **more)
        if code != 200:
            return reply["error"]
        state = self.end(reply["id"])
        assert state["state"] == "failed", (op, paths, state)
        return state["message"]

    def names(self, folder):
        reply = vfs(self.client, "readdir", folder)
        assert reply["ok"], (folder, reply)
        return sorted(entry["name"] for entry in reply["entries"])

    def text(self, path):
        reply = vfs(self.client, "read", path)
        return reply["text"] if reply["ok"] else None

    def write(self, path, text):
        reply = vfs(self.client, "write", path, text)
        assert reply["ok"], (path, reply)

    def shown(self):
        return {c["tag"]: c for c in self.d.controls() if c["tag"].startswith("files:")}

    def rows(self):
        return sorted(tag.split(":", 2)[2] for tag in self.shown() if tag.startswith("files:item:"))

    def selected(self):
        return sorted(tag.split(":", 2)[2] for tag, c in self.shown().items()
                      if tag.startswith("files:item:") and c["selected"])

    def notice(self):
        return self.shown().get("files:notice", {}).get("label", "")

    def says(self, text):
        return any(text in c["label"] for c in self.d.controls())

    def wait(self, check, message, timeout=20):
        limit = time.monotonic() + timeout
        while not (value := check()):
            assert time.monotonic() < limit, (message, self.rows(), self.selected(), self.notice())
            time.sleep(0.1)
        return value

    def key(self, code, **held):
        self.d.post("/input", dict(type="key", code=code, **held))

    def type(self, text):
        self.d.post("/input", dict(type="text", text=text))

    def click(self, name, button=0, **held):
        x, y = self.d.center(self.d.control(tag=f"files:item:{name}", clickable=True))
        # The desktop learns from each key event which modifiers are down. F13 has no other effect.
        self.key("F13", action="down", **held)
        self.d.post("/input", dict(type="mouse", action="click", x=x, y=y, button=button))
        self.key("F13", action="down")

    def open(self, path, row):
        self.d.post("/desktop", dict(action="files_cd", path=path))
        self.wait(lambda: row in self.rows() if row else self.rows() == [], f"{path} does not open")


def wait_for_states(f):
    """The saved states of the programs share the disk with the files of the person."""
    f.wait(lambda: f.d.get("/vm/snapshots")["store"]["mounted"], "CranOS does not open its saved states", 60)


def use_window(f):
    wait_for_states(f)
    f.d.post("/desktop", dict(action="open", app="files", x=40, y=20, w=1000, h=600))
    # The menu knows the folders of the programs before anybody looked at the disk.
    f.open("vol0:/", "cranos")
    f.click("cranos", button=1)
    f.wait(lambda: "files:menu:trash" in f.shown(), "a right click opens no menu")
    f.d.screen("files-programs")
    menu = f.shown()
    assert not menu["files:menu:trash"]["enabled"] and not menu["files:menu:rename"]["enabled"], menu
    assert any(c["label"] == "CranOS keeps its programs here." for c in f.d.controls()), "the menu gives no reason"
    f.key("Escape")
    f.open("vol0:/docs", "report.txt")
    assert json.loads(f.client.get("/storage/service")[0])["state"] == "stopped"
    f.click("report.txt", button=1)
    f.d.screen("files-item-menu")
    f.d.press(tag="files:menu:trash")
    # The first change starts the storage guest.
    f.wait(lambda: "report.txt" not in f.rows(), "the file stays in the folder", 60)
    assert "report.txt" not in f.names("/vol0/docs")
    f.d.press(tag="files:trash")
    f.wait(lambda: f.rows() == ["report.txt"], "the Trash does not show the file")
    f.d.screen("files-trash")
    f.click("report.txt", button=1)
    f.d.press(tag="files:menu:back")
    f.wait(lambda: f.rows() == [], "the file stays in the Trash")
    assert f.text("/vol0/docs/report.txt") == "the report"
    print("PASS A file goes to the Trash and back with the pointer", flush=True)

    f.open("vol0:/docs", "report.txt")
    f.key("n", ctrl=True, shift=True)
    f.wait(lambda: "files:name" in f.shown(), "a new folder does not ask for its name")
    f.d.screen("files-new-folder")
    f.type("plans")
    f.key("Enter")
    f.wait(lambda: "plans" in f.rows() and "files:name" not in f.shown(), "the new folder has no name")
    assert "plans" in f.names("/vol0/docs") and "untitled folder" not in f.names("/vol0/docs")

    def name(row, text, end="Enter"):
        f.click(row)
        f.wait(lambda: f.selected() == [row], "a click does not select one row")
        f.key("F2")
        f.wait(lambda: "files:name" in f.shown(), "F2 does not start the typing")
        # The mark covers the name without its extension.
        f.type(text)
        f.key(end)
        f.wait(lambda: "files:name" not in f.shown(), f"{end} does not end the typing")

    name("report.txt", "summary")
    f.wait(lambda: "summary.txt" in f.rows(), "the file has no new name")
    assert f.text("/vol0/docs/summary.txt") == "the report"
    name("summary.txt", "notes 1")
    f.d.control(tag="files:dismiss")
    assert f.says("notes 1.txt"), f.notice()
    f.d.screen("files-taken-name")
    f.d.press(tag="files:dismiss")
    assert f.text("/vol0/docs/notes 1.txt") == "one" and f.text("/vol0/docs/summary.txt") == "the report"
    name("summary.txt", "lost", end="Escape")
    assert "summary.txt" in f.names("/vol0/docs")
    # The name has the keys of each text field.
    f.key("F2")
    f.wait(lambda: "files:name" in f.shown(), "F2 does not start the typing")
    f.key("a", ctrl=True)
    f.key("c", ctrl=True)
    f.wait(lambda: f.d.get("/clipboard")["text"] == "summary.txt", "the clipboard does not get the name")
    f.key("Home")
    f.type("my ")
    f.key("Left", shift=True)
    f.key("Down")
    f.d.screen("files-name")
    assert f.shown()["files:name"]["label"] == "my summary.txt", f.shown()["files:name"]
    f.key("Enter")
    f.wait(lambda: "my summary.txt" in f.rows(), "the file has no new name")
    name("my summary.txt", "summary")
    f.wait(lambda: "summary.txt" in f.rows(), "the file does not get its old name")
    print("PASS The keys make a folder and give new names", flush=True)

    # The menu bar has the same commands.
    def bar(menu, command):
        f.d.press(tag=f"bar:{menu}")
        f.d.press(tag=f"files:menu:{command}")
        f.wait(lambda: f"files:menu:{command}" not in f.shown(), f"the menu {menu} stays open")

    f.click("summary.txt")
    f.wait(lambda: f.selected() == ["summary.txt"], "a click does not select one row")
    bar("edit", "copy")
    bar("file", "new")
    f.wait(lambda: "files:name" in f.shown(), "New Folder of the menu bar does not ask for its name")
    f.type("copies")
    # The menu Edit belongs to the name now and not to the items.
    f.d.press(tag="bar:edit")
    f.wait(lambda: f.d.controls(tag="edit:undo"), "the menu Edit does not belong to the text")
    f.key("Escape")
    f.key("Enter")
    f.wait(lambda: "copies" in f.rows() and "files:name" not in f.shown(), "the new folder has no name")
    f.open("vol0:/docs/copies", None)
    bar("edit", "paste")
    f.wait(lambda: f.rows() == ["summary.txt"], "Paste of the menu bar brings no copy")
    assert f.text("/vol0/docs/copies/summary.txt") == f.text("/vol0/docs/summary.txt") == "the report"
    f.d.screen("files-bar-paste")
    f.open("vol0:/docs", "copies")
    f.click("copies")
    f.wait(lambda: f.selected() == ["copies"], "a click does not select one row")
    bar("file", "trash")
    f.wait(lambda: "copies" not in f.rows(), "Move to Trash of the menu bar moves nothing")
    f.change("empty_trash", "/vol0", confirm=True)
    print("PASS The menus File and Edit change files", flush=True)

    f.click("notes 1.txt")
    f.click("notes 2.txt", shift=True)
    f.wait(lambda: f.selected() == ["notes 1.txt", "notes 2.txt"], "Shift does not select a range")
    assert f.says("2 of 6 items selected"), "the footer does not count the selection"
    f.click("notes 2.txt", ctrl=True)
    f.click("photos", ctrl=True)
    f.click("shortcut", ctrl=True)
    chosen = ["notes 1.txt", "photos", "shortcut"]
    f.wait(lambda: f.selected() == chosen, "Ctrl does not change the selection by one row")
    f.d.screen("files-selection")
    f.key("Delete")
    f.wait(lambda: f.rows() == ["notes 2.txt", "plans", "summary.txt"], "Delete does not move the items")
    f.d.press(tag="files:trash")
    f.wait(lambda: f.rows() == chosen, "the Trash does not have three items")
    f.d.press(tag="files:empty")
    f.wait(lambda: "files:delete" in f.shown(), "the window does not ask")
    f.d.screen("files-question")
    # No key answers the question.
    for code in ("Enter", " ", "Delete"):
        f.key(code)
    time.sleep(2)
    assert "files:delete" in f.shown() and f.names("/vol0/.Trash-0/files") == chosen
    f.d.press(tag="files:keep")
    f.wait(lambda: "files:delete" not in f.shown(), "Cancel does not close the question")
    assert f.names("/vol0/.Trash-0/files") == chosen
    f.d.press(tag="files:empty")
    f.d.press(tag="files:delete")
    f.wait(lambda: f.rows() == [], "the Trash is not empty")
    assert f.names("/vol0/.Trash-0/files") == [] and f.names("/vol0/.Trash-0/info") == []
    assert f.text("/vol0/outside/keep.txt") == "keep", "the delete followed a link"
    print("PASS Several items go away for good after a question, and a link keeps its target", flush=True)


def show_new_files(f):
    """The storage guest writes the place of a new file to the disk later, but the person sees the file at once."""
    def kind(name):
        return json.loads(f.client.get(f"/intents?path=/vol0/docs/{name}")[0])["category"]

    f.write("/vol0/docs/letter", "#!/bin/sh\n")
    assert kind("letter") == "Text", "CranOS does not know the kind of a new file"
    f.write("/vol0/docs/other.pdf", "%PDF-1.4 other")
    for text in ("first", "second"):
        f.write("/vol0/docs/new.pdf", f"%PDF-1.4 {text}")
        f.open("vol0:/docs", "new.pdf")
        f.click("other.pdf")
        f.wait(lambda: f.says("PDF Header: %PDF-1.4 other"), "no preview of the other new file", 5)
        f.click("new.pdf")
        f.wait(lambda: f.says(f"PDF Header: %PDF-1.4 {text}"), f"the preview does not show the {text} text", 5)
    f.d.screen("files-new-file")
    names = [f"/vol0/docs/{name}" for name in ("letter", "other.pdf", "new.pdf")]
    f.change("trash", *names)
    f.change("empty_trash", "/vol0", confirm=True)
    code, reply = f.client.post_json("/files/open", {"path": names[-1], "target": "native:files"})
    assert (code, json.loads(reply)["error"]) == (400, "path not found"), "the preview shows a file that is gone"
    print("PASS Files shows a new file and a changed file at once", flush=True)


def use_file_system(f, fs, vol):
    top = f"/{vol}/work"
    f.change("new_folder", f"/{vol}", name="work")
    f.change("new_folder", top)
    f.change("new_folder", top)
    assert f.names(top) == ["untitled folder", "untitled folder 2"], (fs, f.names(top))
    f.change("rename", f"{top}/untitled folder", name="Über uns")
    f.write(f"{top}/Über uns/a.txt", "a")
    f.write(f"{top}/b.txt", "b")
    f.write(f"{top}/c.txt", "c")
    why = f.refused("rename", f"{top}/b.txt", name="c.txt")
    assert "c.txt" in why and (f.text(f"{top}/b.txt"), f.text(f"{top}/c.txt")) == ("b", "c"), (fs, why)
    f.change("trash", f"{top}/Über uns", f"{top}/b.txt")
    assert f.names(top) == ["c.txt", "untitled folder 2"], (fs, f.names(top))
    f.write(f"{top}/b.txt", "newer")
    back = f.change("put_back", f"/{vol}/.Trash-0/files/Über uns", f"/{vol}/.Trash-0/files/b.txt")
    assert len(back["places"]) == 2 and f.text(f"{top}/Über uns/a.txt") == "a", (fs, back)
    assert (f.text(f"{top}/b.txt"), f.text(f"{top}/b 2.txt")) == ("newer", "b"), (fs, f.names(top))
    f.change("trash", top)
    code, reply = f.ask("empty_trash", f"/{vol}")
    assert code != 200 and "confirm" in reply["error"], (code, reply)
    f.change("empty_trash", f"/{vol}", confirm=True)
    assert f.names(f"/{vol}/.Trash-0/files") == [], fs
    print(f"PASS {fs} makes, renames, moves, brings back and deletes", flush=True)


def try_guards(f, person, system):
    why = f.refused("trash", f"/{system}/usr/bin/tool")
    print(f"  an installed system: {why}", flush=True)
    for path in ("home/me", "home", "etc", "usr"):
        f.refused("rename", f"/{system}/{path}", name="gone")
    f.refused("new_folder", f"/{system}/usr", name="mine")
    f.change("trash", f"/{system}/home/me/notes.txt")
    assert "installed Linux" in f.access(f"/{system}/usr/bin/tool")
    assert f.access(f"/{person}/docs") is None
    for path in ("", "/.Trash-0"):
        f.refused("trash", f"/{person}{path}")
    # CranOS uses the blocks of this file now, so the service refuses it too.
    reply = vfs(f.client, "write", f"/{person}/cranos/snapshots.img", "states")
    assert "-16" in reply.get("error", ""), reply
    f.write(f"/{person}/cranos/images/tool.img", "image")
    for path in ("", "/homes", "/homes/editor", "/images", "/images/tool.img", "/snapshots.img"):
        for op, more in (("trash", {}), ("rename", dict(name="gone"))):
            why = f.refused(op, f"/{person}/cranos{path}", **more)
            assert why == "CranOS keeps its programs here.", (path, why)
        reason = f.access(f"/{person}/cranos{path}")
        assert reason == "CranOS keeps its programs here.", (path, reason)
    f.refused("trash", "/esp0/EFI")
    f.refused("new_folder", "/ram", name="x")
    assert f.text(f"/{system}/usr/bin/tool") == "tool" and "homes" in f.names(f"/{person}/cranos")
    print("PASS An installed system, the programs and the boot volume keep their files", flush=True)


def fill_disk(f, small):
    number = 0
    for size in (60_000, 4_000, 1):
        while vfs(f.client, "write", f"/{small}/fill {number}", "x" * size)["ok"]:
            number += 1
            assert number < 2000
    state = f.end(f.begin("trash", f"/{small}/last.txt"))
    print(f"  a change on a full disk: {state}", flush=True)
    if state["state"] == "failed":
        assert "full" in state["message"], state
        assert f.text(f"/{small}/last.txt") == "last"
    else:
        assert f.text(f"/{small}/.Trash-0/files/last.txt") == "last"
        assert "last.txt" in f.text(f"/{small}/.Trash-0/info/last.txt.trashinfo")
    print("PASS A full disk loses no file", flush=True)


def leave_ntfs_alone(f, ntfs):
    f.write(f"/{ntfs}/file.txt", "text")
    for op, path, more in (("new_folder", "", dict(name="mine")), ("rename", "/file.txt", dict(name="other.txt")), ("trash", "/file.txt", {})):
        why = f.refused(op, f"/{ntfs}{path}", **more)
        assert "NTFS" in why, why
    names = f.names(f"/{ntfs}")
    assert "file.txt" in names and not {"mine", "other.txt", ".Trash-0"} & set(names), names
    print("PASS An NTFS disk does not change", flush=True)


def put_windows_to_sleep(f, person, ntfs, others):
    for number, (begin, sleeps) in enumerate((("hibr", True), ("HIBR", True), ("wake", False), ("\0\0\0\0", False))):
        vfs(f.client, "unlink", f"/{ntfs}/hiberfil.sys")
        f.write(f"/{ntfs}/hiberfil.sys", begin.ljust(4096, "\0"))
        for fs, vol in others.items():
            state = f.end(f.begin("new_folder", f"/{vol}", name=f"round {number}"))
            assert (state["state"] == "failed") == sleeps, (fs, begin, state)
            assert not sleeps or "Windows is not fully shut down" in state["message"], state
        f.change("new_folder", f"/{person}/docs", name=f"round {number}")
    print("PASS A sleeping Windows closes its disks", flush=True)


def first_boot(f, disk):
    use_window(f)
    show_new_files(f)
    ext4, windows = {}, {}
    for part in json.loads(f.client.get("/storage/service")[0])["partitions"]:
        print(f"  {part}", flush=True)
        if part["fs"] == "ext4":
            names = f.names("/" + part["vol"])
            ext4["person" if "docs" in names else "system" if "etc" in names else "small"] = part["vol"]
        elif part["fs"] in ("ntfs3", "exfat"):
            windows[part["fs"]] = part["vol"]
    assert len(ext4) == 3 and ext4["person"] == "vol0", ext4
    ntfs = windows.pop("ntfs3", None)
    for fs, vol in (("ext4", "vol0"), *windows.items()):
        use_file_system(f, fs, vol)
    try_guards(f, ext4["person"], ext4["system"])
    fill_disk(f, ext4["small"])
    if ntfs:
        leave_ntfs_alone(f, ntfs)
        put_windows_to_sleep(f, ext4["person"], ntfs, windows)


def lose_power(f, disk):
    wait_for_states(f)
    start(f.client)
    f.change("new_folder", "vol0:/docs", name="kept folder")
    f.change("rename", "vol0:/docs/notes 1.txt", name="kept name.txt")
    f.change("trash", "vol0:/docs/report.txt", "vol0:/docs/photos")
    print(f"  the disk lost {disk.cut_power()} sectors", flush=True)


def after_power(tmp):
    person = Offline(tmp, "person", 1, PERSON_MIB)

    def ask(request):
        return person.ask(request).decode()

    for path, text in (("/docs/kept name.txt", "one"), ("/.Trash-0/files/report.txt", "the report"),
                       ("/.Trash-0/files/photos/a.jpg", "a")):
        assert ask(f'cat "{path}"') == text, path
    info = ask('cat "/.Trash-0/info/report.txt.trashinfo"')
    assert "Path=docs/report.txt\n" in info, info
    names = ask("ls /docs")
    assert "kept folder" in names and "report.txt" not in names and "photos" not in names, names


def end_in_a_change(f, disk):
    """Each round ends the storage guest at another request of one change."""
    wait_for_states(f)
    runs = start(f.client)
    lost = set()
    for round_ in range(6):
        for step in range(40):
            name = f"round {round_} {step}.txt"
            if not vfs(f.client, "write", f"/vol0/docs/{name}", name)["ok"]:
                break
            state = f.end(f.begin("trash", f"/vol0/docs/{name}"))
            if state["state"] == "failed":
                lost.add(state["message"].replace(name, "<name>"))
                runs = next_start(f.client, runs)
                places = [path for path in (f"/vol0/docs/{name}", f"/vol0/.Trash-0/files/{name}") if f.text(path) == name]
                assert len(places) == 1, (name, places, state)
                print(f"  {state['message']} The file is in {places[0]}", flush=True)
                break
        else:
            raise AssertionError("the storage guest did not end")
        state = json.loads(f.client.get("/storage/service")[0])
        if (state["state"], state["generation"]) != ("ready", runs):
            runs = next_start(f.client, runs)
    assert lost, "no change ended in the middle"


def stay_responsive(f, disk):
    wait_for_states(f)
    start(f.client)
    f.change("new_folder", "vol0:/docs", name="many")
    for number in range(60):
        f.write(f"/vol0/docs/many/{number}", str(number))
    f.d.post("/desktop", dict(action="open", app="files", x=40, y=20, w=1000, h=600))
    f.open("vol0:/docs", "many")
    f.click("many")
    f.wait(lambda: f.selected() == ["many"], "a click does not select the folder")
    disk.delay = 0.15
    f.key("Delete")
    f.wait(lambda: "files:stop" in f.shown(), "a slow change shows no progress", 30)
    f.d.screen("files-progress")
    slowest = 0
    for _ in range(60):
        asked = time.monotonic()
        f.client.get("/desktop")
        slowest = max(slowest, time.monotonic() - asked)
        time.sleep(0.02)
    print(f"  the slowest answer of the desktop took {slowest * 1000:.0f} ms", flush=True)
    assert slowest < 0.5, slowest
    disk.delay = 0
    f.wait(lambda: "many" not in f.rows(), "the folder stays", 60)
    f.change("empty_trash", "vol0:/", confirm=True)
    f.change("trash", "vol0:/heap")
    change = f.begin("empty_trash", "vol0:/", confirm=True)
    f.wait(lambda: f.state(change).get("done", 0) > 3, "the Trash does not get smaller", 60)
    f.ask("stop")
    state = f.end(change)
    left = f.names("/vol0/.Trash-0/files")
    print(f"  after Stop: {state}", flush=True)
    assert state["state"] == "failed" and "Stopped" in state["message"] and left == ["heap"], (state, left)
    files = len(f.names("/vol0/.Trash-0/files/heap"))
    print(f"  {files} of {HEAP} files stay", flush=True)
    assert 0 < files < HEAP
    assert f.text("/vol0/.Trash-0/info/heap.trashinfo"), "the text about a folder is gone before the folder"
    f.change("empty_trash", "vol0:/", confirm=True)
    assert f.names("/vol0/.Trash-0/files") == []


def copy_volumes(f):
    """Find the volumes of `make_two_volumes`."""
    found = {}
    for part in json.loads(f.client.get("/storage/service")[0])["partitions"]:
        if part["fs"] == "ext4":
            names = f.names("/" + part["vol"])
            found["person" if "docs" in names else "other" if "other.txt" in names else "small"] = part["vol"]
        elif part["fs"] in ("ntfs", "exfat"):
            found[part["fs"]] = part["vol"]
    assert found["person"] == "vol0", found
    return found


def copy_items(f, disk):
    start(f.client)
    vols = copy_volumes(f)
    other = vols["other"]
    f.d.post("/desktop", dict(action="open", app="files", x=40, y=20, w=1000, h=600))

    def open_other():
        f.open(f"{other}:/", "other.txt")

    # Copy, and each answer for a taken name.
    f.open("vol0:/docs", "report.txt")
    f.click("photos")
    f.click("report.txt", ctrl=True)
    f.wait(lambda: f.selected() == ["photos", "report.txt"], "Ctrl does not add a row")
    f.key("c", ctrl=True)
    f.wait(lambda: f.says("2 items copied"), "the window does not say that it keeps the items")
    open_other()
    f.key("v", ctrl=True)
    f.wait(lambda: {"photos", "report.txt"} <= set(f.rows()), "Paste brings no items", 60)
    assert f.text(f"/{other}/photos/old/b.jpg") == "b" and f.text(f"/{other}/report.txt") == "the report"
    assert f.text("/vol0/docs/photos/old/b.jpg") == "b" and f.text("/vol0/docs/report.txt") == "the report"
    before = f.names(f"/{other}")
    f.key("v", ctrl=True)
    f.wait(lambda: "files:both" in f.shown(), "a taken name is no question")
    f.d.screen("copy-question")
    for code in ("Enter", " "):
        f.key(code)
    time.sleep(1)
    assert "files:both" in f.shown() and f.names(f"/{other}") == before, "a key answers the question"
    f.d.press(tag="files:skip")
    f.wait(lambda: f.says("Left out 2 items"), "Skip does not say what it left out")
    assert f.names(f"/{other}") == before
    f.key("v", ctrl=True)
    f.d.press(tag="files:both")
    f.wait(lambda: {"photos 2", "report 2.txt"} <= set(f.rows()), "Keep Both makes no second item")
    f.write(f"/{other}/report.txt", "newer")
    f.key("v", ctrl=True)
    f.d.press(tag="files:replace")
    f.wait(lambda: f.text(f"/{other}/report.txt") == "the report", "Replace does not replace")
    assert f.text(f"/{other}/.Trash-0/files/report.txt") == "newer", "the old item is not in the Trash"
    f.wait(lambda: f.selected() == ["photos", "report.txt"], "the window does not select the new items")
    f.click("report.txt")
    f.wait(lambda: f.selected() == ["report.txt"], "a click does not select one row")
    f.key("d", ctrl=True)
    f.wait(lambda: "report 3.txt" in f.rows(), "Duplicate makes no item")
    print("PASS Copy, Paste and Duplicate work with the keys, and a taken name is a question", flush=True)

    # Cut leaves the item until Paste. A second Paste has nothing to move.
    f.open("vol0:/docs", "notes.txt")
    f.click("notes.txt", button=1)
    f.d.screen("copy-menu")
    f.d.press(tag="files:menu:cut")
    f.wait(lambda: f.says("1 item cut"), "the window does not say that it keeps the item")
    assert f.text("/vol0/docs/notes.txt") == "one"
    open_other()
    f.key("v", ctrl=True)
    f.wait(lambda: "notes.txt" in f.rows(), "Paste moves no item")
    assert f.text(f"/{other}/notes.txt") == "one" and "notes.txt" not in f.names("/vol0/docs")
    f.key("v", ctrl=True)
    time.sleep(1)
    assert "files:notice" not in f.shown(), f.notice()
    print("PASS Cut and Paste move an item to another disk", flush=True)

    # A large file, with progress and Stop.
    change = f.begin("move", "/vol0/docs/big.bin", to=f"/{other}")
    f.wait(lambda: f.state(change).get("bytes", 0) > 4 * MIB, "the copy does not start")
    f.ask("stop")
    state = f.end(change)
    assert state["state"] == "failed" and "Stopped" in state["message"], state
    assert "big.bin" in f.names("/vol0/docs") and not [n for n in f.names(f"/{other}") if "big" in n or "cran" in n]
    asked = time.monotonic()
    change = f.begin("copy", "/vol0/docs/big.bin", to=f"/{other}")
    f.wait(lambda: "files:part" in f.shown(), "a long copy shows no progress")
    f.d.screen("copy-progress")
    slowest = 0
    while f.state(change)["state"] == "runs":
        one = time.monotonic()
        f.client.get("/desktop")
        slowest = max(slowest, time.monotonic() - one)
        time.sleep(0.02)
    state = f.end(change)
    speed = BIG / MIB / (time.monotonic() - asked)
    print(f"  {speed:.0f} MiB/s between two disks, the slowest answer took {slowest * 1000:.0f} ms", flush=True)
    assert state["state"] == "done" and slowest < 0.5, (state, slowest)
    print("PASS A large copy shows its progress, and Stop leaves the source and no rest", flush=True)

    # Refusals before the first write.
    small = vols["small"]
    for to, word in ((f"/{small}", "too little space"), ("/vol0/docs/big.bin", ""), ("/vol0/.Trash-0/files", "Trash"), ("/ram", "memory")):
        why = f.refused("copy", "/vol0/docs/big.bin", to=to)
        print(f"  copy to {to}: {why}", flush=True)
        assert word in why, why
    assert f.names(f"/{small}") == ["lost+found", "small.txt"], f.names(f"/{small}")
    assert "itself" in f.refused("move", "/vol0/docs/photos", to="/vol0/docs/photos/old")
    if "ntfs" in vols:
        assert "NTFS" in f.refused("copy", "/vol0/docs/photos", to=f"/{vols['ntfs']}")
    for fs in ("exfat",):
        if fs not in vols:
            continue
        top = f"/{vols[fs]}"
        assert ":" in f.refused("copy", "/vol0/docs/a:b.txt", to=top)
        state = f.change("copy", "/vol0/docs/photos", "/vol0/docs/set", to=top)
        print(f"  {fs}: {state['message']}", flush=True)
        assert f.text(f"{top}/photos/old/b.jpg") == "b" and len(f.names(f"{top}/set/deep")) == SET_FILES // 2
        assert f.ask("copy", "/vol0/docs/photos", to=top)[0] == 200
        f.change("move", f"{top}/set", to=f"/{other}")
        assert "set" not in f.names(top) and len(f.names(f"/{other}/set/deep")) == SET_FILES // 2
        f.change("trash", f"/{other}/set")
    print("PASS A copy that cannot work changes nothing", flush=True)


class Offline:
    """An ext4 volume of the disk after the emulator ended. e2fsck repairs its journal as a mount does."""

    def __init__(self, tmp, name, offset_mib, size_mib):
        self.part = tmp / f"{name}.after"
        with open(tmp / "data.img", "rb") as source:
            source.seek(offset_mib * MIB)
            self.part.write_bytes(source.read(size_mib * MIB))
        done = subprocess.run(["e2fsck", "-fp", self.part], capture_output=True, text=True)
        assert done.returncode in (0, 1), done

    def ask(self, request):
        return subprocess.run(["debugfs", "-c", "-R", request, self.part], check=True, capture_output=True).stdout

    def read(self, path):
        return self.ask(f'cat "{path}"')

    def names(self, path):
        lines = self.ask(f'ls -p "{path}"').decode().splitlines()
        names = [line.split("/")[5] for line in lines if line.count("/") > 5]
        return [name for name in names if name not in (".", "..")]


def difference(found, whole):
    """Says how two copies of a file differ. Bad memory of this computer changes one bit. A fault of
    CranOS changes a block or the length."""
    wrong = [at for at, (a, b) in enumerate(zip(found, whole)) if a != b]
    blocks = sorted({at // 4096 for at in wrong})
    text = [f"{len(found)} and {len(whole)} bytes, {len(wrong)} differ in {len(blocks)} blocks"]
    text += [f"offset {at} (byte {at % 8} of its word) {found[at]:02x} and {whole[at]:02x}, xor {found[at] ^ whole[at]:02x}"
             for at in wrong[:16]]
    text += [f"block {block} starts with {found[block * 4096:][:16].hex()} and {whole[block * 4096:][:16].hex()}"
             for block in blocks[:4]]
    return "; ".join(text)


def forget(path):
    """Drops a file from the memory of this computer, so the next read asks the disk below it."""
    with open(path, "rb") as file:
        os.fsync(file.fileno())
        os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def same_bytes(tmp, volume, inner, outer):
    """Compares a file of the first volume with the file from which the test made the disk."""
    found, whole = volume.read(inner), outer.read_bytes()
    if found == whole:
        return
    lines = [f"{inner} has other bytes: {difference(found, whole)}"]
    forget(tmp / "data.img")
    forget(outer)
    found_again, whole_again = two_volumes(tmp)[0].read(inner), outer.read_bytes()
    lines.append(f"a new read of the disk against the first one: {difference(found_again, found)}")
    lines.append(f"a new read of the source against the first one: {difference(whole_again, whole)}")
    raise AssertionError("\n".join(lines))


def two_volumes(tmp):
    return Offline(tmp, "person", 1, OTHER_MIB), Offline(tmp, "other", 1 + OTHER_MIB, OTHER_MIB)


def after_copy(tmp):
    person, other = two_volumes(tmp)
    assert hashlib.sha256(person.read("/docs/big.bin")).digest() == hashlib.sha256(other.read("/big.bin")).digest()
    link, report = other.ask('stat "/photos/link"').decode(), other.ask('stat "/report.txt"').decode()
    assert "Type: symlink" in link and '"/outside"' in link, link
    assert f"mtime: 0x{1_600_000_000:x}" in report, report
    for name, mode in MODES.items():
        copy = other.ask(f'stat "/{name}"').decode()
        assert f"Mode:  {mode:04o}" in copy, (name, copy)
    assert not [name for name in other.names("/") if name.startswith(".cran-copy")], other.names("/")
    print("PASS The copy on the disk has each byte, link, mode and time", flush=True)


def move_until(part):
    def cut(f, disk):
        start(f.client)
        other = copy_volumes(f)["other"]
        change = f.begin("move", "/vol0/docs/set", to=f"/{other}")
        limit = time.monotonic() + 90
        while (state := f.state(change))["state"] in ("waits", "runs"):
            if state.get("all_bytes") and state["bytes"] >= state["all_bytes"] * part:
                break
            assert time.monotonic() < limit, state
        print(f"  the disk lost {disk.cut_power()} sectors at {state}", flush=True)
    return cut


def after_move(tmp):
    person, other = two_volumes(tmp)
    at = {"source": 0, "target": 0}
    complete = "set" in other.names("/")
    for number in range(SET_FILES):
        name = f"set/{'deep/' if number % 2 else ''}{number}.bin"
        old, new = person.read(f"/docs/{name}") == set_file(number), other.read(f"/{name}") == set_file(number)
        assert old or new, f"{name} is gone"
        assert new or not complete, f"{name} is not complete under its final name"
        at["source"] += old
        at["target"] += new
    print(f"  whole files after the power cut: {at}", flush=True)


def end_in_a_move(f, disk):
    """The storage guest ends at its 61st request, in the middle of a move."""
    runs = start(f.client)
    other = copy_volumes(f)["other"]
    state = f.end(f.begin("move", "/vol0/docs/set", to=f"/{other}"))
    print(f"  {state['message']}", flush=True)
    assert state["state"] == "failed" and "stopped answering" in state["message"], state
    runs = next_start(f.client, runs)
    names = f.names(f"/{other}")
    assert "set" not in names and len(f.names("/vol0/docs/set/deep")) == SET_FILES // 2, names
    # The window shows the rest of the lost copy, although its name starts with a dot.
    f.d.post("/desktop", dict(action="open", app="files", x=40, y=20, w=1000, h=600))
    f.open(f"{other}:/", ".cran-copy-1")
    f.wait(lambda: f.says("Unfinished copy"), "the list does not say that the copy is not complete")
    f.d.screen("unfinished-copy")
    # This service ends at its 61st request too, so the next copy gets a new one.
    f.d.post("/desktop", dict(action="close", app="files"))
    while f.text("/vol0/docs/report.txt"):
        pass
    runs = next_start(f.client, runs)
    # The next copy into this folder removes the rest.
    f.change("copy", "/vol0/docs/report.txt", to=f"/{other}")
    names = f.names(f"/{other}")
    assert "report.txt" in names and not [name for name in names if name.startswith(".cran-copy")], names


def shut_down_in_a_move(f, disk):
    """The first request to end is cancelled. The second one stops the move."""
    name = "The change in Files"
    start(f.client)
    other = copy_volumes(f)["other"]
    disk.delay = 0.15
    copy = f.begin("copy", "/vol0/docs/set", to=f"/{other}")
    later = f.begin("new_folder", "/vol0/docs", name="later")
    f.wait(lambda: f.state(copy).get("bytes"), "the copy does not start", 60)
    reply = f.d.post("/reboot", {})
    assert reply["rebooting"] is False and reply["waiting_for"] == [name], reply
    code, reply = f.ask("new_folder", "/vol0/docs", name="refused")
    assert code != 200 and "Cancel this first" in reply["error"], (code, reply)
    state = f.d.post("/reboot", {"cancel": True})
    assert not state["active"] and state["outcome"] == "cancelled", state
    disk.delay = 0
    states = [f.end(change)["state"] for change in (copy, later)]
    assert states == ["done", "done"], states
    assert len(f.names(f"/{other}/set/deep")) == SET_FILES // 2
    print("PASS Cancel in the window of a restart keeps the copy and the change after it", flush=True)

    move = f.begin("move", "/vol0/docs", to=f"/{other}")
    f.begin("new_folder", f"/{other}", name="never")
    f.wait(lambda: f.state(move).get("bytes", 0) > BIG // 8, "the move does not start", 60)
    # From here on each request takes longer, also the ones that remove the unfinished copy.
    disk.delay = 0.03
    f.d.press(tag="bar:system")
    f.d.press(tag="menu:shutdown")
    f.d.press(tag="restart:confirm")
    f.wait(lambda: f.says(f"{name} still runs"), "the panel does not name the change")
    assert f.state(move)["state"] == "runs", f.state(move)
    f.d.screen("files-shut-down")
    point = f.d.center(f.d.control(tag="session-end:anyway", label="Shut Down Anyway"))
    turns_off(f.client, Path(disk.image.name).with_name("serial.log"), lambda: f.d.click(point))


def after_shut_down(tmp):
    person, other = two_volumes(tmp)
    assert sorted(other.names("/")) == ["lost+found", "other.txt", "set"], other.names("/")
    assert "later" in person.names("/docs")
    source = tmp / "person/docs"
    for path in (path for path in source.rglob("*") if path.is_file() and not path.is_symlink()):
        name = path.relative_to(source)
        same_bytes(tmp, person, f"/docs/{name}", path)


CASES = {
    "window": (first_boot, (), False, "changes work in the window and on each file system"),
    "power": (lose_power, (), True, "a finished change survives a power cut"),
    "end": (end_in_a_change, ("-DSTORAGE_TEST_EXIT_AFTER=61",), False,
            "a file has one place after the storage guest ended"),
    "slow": (stay_responsive, (), True, "a slow disk leaves the desktop responsive, and Stop ends a change"),
    "copy": (copy_items, (), False, "items copy and move between folders and disks"),
    "copy-power": (move_until(0.5), (), True, "a power cut during the copy loses no file"),
    "move-power": (move_until(1), (), True, "a power cut after the copy loses no file"),
    "copy-end": (end_in_a_move, ("-DSTORAGE_TEST_EXIT_AFTER=61",), False,
                 "a move keeps the source when the storage guest ends"),
    "shut-down": (shut_down_in_a_move, (), True, "Shut Down Anyway removes the unfinished copy and keeps the source"),
}
TWO_VOLUMES = {"copy": after_copy, "copy-power": after_move, "move-power": after_move, "copy-end": None,
               "shut-down": after_shut_down}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("efi", "kernel", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--case", choices=CASES, action="append", help="run only this case")
    args = parser.parse_args()
    for case in args.case or CASES:
        exercise, flags, faults, promise = CASES[case]
        capture = args.capture / case
        capture.mkdir(parents=True, exist_ok=True)
        log = args.capture / f"{case}.log"
        with tempfile.TemporaryDirectory(prefix="cranos-files-") as directory:
            tmp = Path(directory)
            subprocess.run(["bash", BUILD, tmp / "storage.cpio", *flags], check=True, stdout=subprocess.DEVNULL)
            make = make_two_volumes if case in TWO_VOLUMES else make_volumes
            write_disk(tmp / "data.img", make(tmp, args.kernel))
            token = secrets.token_hex(32)
            build_image(str(args.efi), str(tmp / "esp.img"), None, token=token,
                        extra_esp_files=[("STORAGE.CPO", str(tmp / "storage.cpio"))],
                        net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
            disk = FaultDisk(tmp / "data.img", tmp / "disk") if faults else None
            try:
                # A fast copy can end before the test looks at its progress.
                probe(tmp, tmp / "esp.img", model_disk=disk.uri if faults else tmp / "data.img", cpus=4,
                      disk_bps=64 * MIB if case == "copy" else None, console_token=token,
                      exercise=lambda port: exercise(Files(Desktop(CranosClient("127.0.0.1", port, token=token), capture)), disk))
            finally:
                shutil.copyfile(tmp / "serial.log", log)
            check = after_power if case == "power" else TWO_VOLUMES.get(case)
            if check:
                check(tmp)
        assert not re.search(r"panicked|PANIC", log.read_text(errors="replace")), case
        print(f"PASS {promise}", flush=True)


if __name__ == "__main__":
    main()
