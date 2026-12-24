#!/usr/bin/env python3
"""Change files in the Files window and through the desktop API, under nested AMD SVM.

The disk has the files of a person, an installed Linux and a small volume that gets full. It also has
an NTFS and an exFAT volume when this computer has the tools to make them. The first boot uses the
window. It then sends each kind of change to each file system and tries the guards. The second boot
loses the power after a change. In the third boot the storage guest ends inside a change. In the
fourth boot a slow disk shows that the desktop stays responsive.

The host needs KVM with nested AMD SVM, e2fsprogs and a C compiler with a static libc. Pass the CranOS
guest kernel. Its virtio_mmio driver and its file systems are built in.
"""
import argparse
import json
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
from test_storage_faults_boot import BUILD, start, vfs, wait_stopped
from test_task_boot import probe

SECTOR = 512
MIB = 1 << 20
PERSON_MIB = 192
STORE_MIB = 64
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
    parts = []
    # mkfs.ext4 gives a small disk blocks of 1 KiB. CranOS opens its saved states only on blocks of 4 KiB.
    for tree, size, block in ((person, PERSON_MIB, 4096), (system, 48, 1024), (small, 8, 1024)):
        image = tmp / f"{tree.name}.part"
        subprocess.run(["truncate", "-s", f"{size}M", image], check=True)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-b", str(block), "-m", "0", "-d", tree, image], check=True)
        parts.append((image, LINUX))
    for name, tool in (("NTFS", ["mkntfs", "-F", "-Q", "-q"]), ("exFAT", ["mkfs.exfat"])):
        if not shutil.which(tool[0]):
            print(f"SKIP {name}: this computer has no {tool[0]}", flush=True)
            continue
        image = tmp / f"{name}.part"
        subprocess.run(["truncate", "-s", "64M", image], check=True)
        subprocess.run([*tool, image], check=True, stdout=subprocess.DEVNULL)
        parts.append((image, WINDOWS))
    return parts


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
        self.wait(lambda: row in self.rows(), f"{path} does not open")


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
    ext4, windows = {}, {}
    for part in json.loads(f.client.get("/storage/service")[0])["partitions"]:
        print(f"  {part}", flush=True)
        if part["fs"] == "ext4":
            names = f.names("/" + part["vol"])
            ext4["person" if "docs" in names else "system" if "etc" in names else "small"] = part["vol"]
        elif part["fs"] in ("ntfs", "exfat"):
            windows[part["fs"]] = part["vol"]
    assert len(ext4) == 3 and ext4["person"] == "vol0", ext4
    ntfs = windows.pop("ntfs", None)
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
    # Linux repairs the journal when it mounts the volume again. e2fsck does the same here.
    part = tmp / "after.part"
    with open(tmp / "data.img", "rb") as source:
        source.seek(MIB)
        part.write_bytes(source.read(PERSON_MIB * MIB))
    done = subprocess.run(["e2fsck", "-fp", part], capture_output=True, text=True)
    assert done.returncode in (0, 1), done

    def ask(request):
        return subprocess.run(["debugfs", "-c", "-R", request, part], check=True, capture_output=True, text=True).stdout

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
    start(f.client)
    lost = set()
    for round_ in range(6):
        for step in range(40):
            name = f"round {round_} {step}.txt"
            if not vfs(f.client, "write", f"/vol0/docs/{name}", name)["ok"]:
                break
            state = f.end(f.begin("trash", f"/vol0/docs/{name}"))
            if state["state"] == "failed":
                lost.add(state["message"].replace(name, "<name>"))
                wait_stopped(f.client)
                start(f.client)
                places = [path for path in (f"/vol0/docs/{name}", f"/vol0/.Trash-0/files/{name}") if f.text(path) == name]
                assert len(places) == 1, (name, places, state)
                print(f"  {state['message']} The file is in {places[0]}", flush=True)
                break
        else:
            raise AssertionError("the storage guest did not end")
        if json.loads(f.client.get("/storage/service")[0])["state"] != "ready":
            wait_stopped(f.client)
            start(f.client)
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


CASES = {
    "window": (first_boot, (), False, "changes work in the window and on each file system"),
    "power": (lose_power, (), True, "a finished change survives a power cut"),
    "end": (end_in_a_change, ("-DSTORAGE_TEST_EXIT_AFTER=61",), False,
            "a file has one place after the storage guest ended"),
    "slow": (stay_responsive, (), True, "a slow disk leaves the desktop responsive, and Stop ends a change"),
}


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
            write_disk(tmp / "data.img", make_volumes(tmp, args.kernel))
            token = secrets.token_hex(32)
            build_image(str(args.efi), str(tmp / "esp.img"), None, token=token,
                        extra_esp_files=[("STORAGE.CPO", str(tmp / "storage.cpio"))],
                        net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
            disk = FaultDisk(tmp / "data.img", tmp / "disk") if faults else None
            try:
                probe(tmp, tmp / "esp.img", model_disk=disk.uri if faults else tmp / "data.img", cpus=4,
                      console_token=token, exercise=lambda port: exercise(Files(Desktop(CranosClient("127.0.0.1", port, token=token), capture)), disk))
            finally:
                shutil.copyfile(tmp / "serial.log", log)
            if case == "power":
                after_power(tmp)
        assert not re.search(r"panicked|PANIC", log.read_text(errors="replace")), case
        print(f"PASS {promise}", flush=True)


if __name__ == "__main__":
    main()
