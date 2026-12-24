#!/usr/bin/env python3
"""Open the Files window on the Home folder of the person, under nested AMD SVM.

first    CranOS makes the folder at the first look. The power goes away after that. The next start opens it.
nothing  A computer without a disk for own files gets a text.
two      Two disks have the folder. The one from the last time counts. A disk that is away gets no copy.
name     Another entry has the name of the folder. It stays.
full     A full disk gets a text and keeps no part of the folder.
power    The power goes away while CranOS makes the folder.

The host needs KVM with nested AMD SVM, e2fsprogs and a C compiler with a static libc. Pass the CranOS guest
kernel.
"""
import argparse
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import tempfile

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from make_usb_image import build_image
from test_file_ops_boot import MIB, PERSON_MIB, Files, Offline, file_system, write_disk
from test_rust_app import Desktop
from test_storage_faults_boot import BUILD
from test_task_boot import probe

FOLDERS = ["Documents", "Downloads", "Pictures"]
HOME = "/vol0/cranos/user"
OWN = ["files:own:home", "files:own:documents", "files:own:downloads"]


class Window(Files):
    def __init__(self, desktop):
        super().__init__(desktop)
        self.d.post("/desktop", dict(action="open", app="files", x=40, y=20, w=1000, h=600))

    def folders(self):
        rows = [c for tag, c in self.shown().items() if tag.startswith("files:path:")]
        return [c["label"] for c in sorted(rows, key=lambda c: c["x"])]

    def places(self):
        """The rows of the sidebar for folders and disks, from top to bottom."""
        rows = [(c["y"], tag) for tag, c in self.shown().items() if re.fullmatch("files:(own:(?!make)[a-z]+|place:[a-z0-9]+|trash)", tag)]
        return [tag for _, tag in sorted(rows)]

    def is_home(self, *more):
        self.wait(lambda: self.folders() == ["Home"] and set(self.rows()) == {*FOLDERS, *more}, f"Home does not open: {self.folders()}", 60)

    def tells(self, text):
        self.wait(lambda: self.says(text), f"the window does not say: {text}", 60)


class Computer:
    """One computer. The boot disk with the settings stays the same."""

    def __init__(self, tmp, args, case):
        self.tmp, self.args, self.case, self.starts = tmp, args, case, 0
        self.token = secrets.token_hex(32)
        subprocess.run(["bash", BUILD, tmp / "storage.cpio"], check=True, stdout=subprocess.DEVNULL)
        build_image(str(args.efi), str(tmp / "esp.img"), None, token=self.token,
                    extra_esp_files=[("STORAGE.CPO", str(tmp / "storage.cpio"))],
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")

    def run(self, exercise, parts=(), disk=None):
        if parts:
            write_disk(self.tmp / "data.img", parts)
            disk = self.tmp / "data.img"
        self.starts += 1
        capture = self.args.capture / self.case / str(self.starts)
        capture.mkdir(parents=True, exist_ok=True)
        try:
            probe(self.tmp, self.tmp / "esp.img", model_disk=disk, cpus=4, console_token=self.token,
                  exercise=lambda port: exercise(Window(Desktop(CranosClient("127.0.0.1", port, token=self.token), capture))))
        finally:
            log = (self.tmp / "serial.log").read_text(errors="replace")
            (capture / "serial.log").write_text(log)
        assert not re.search("panicked|PANIC", log), capture

    def disk(self, name, *files, size=PERSON_MIB):
        """A disk with a Linux system. `files` are more paths on it."""
        tree = self.tmp / name
        for path in ("boot/vmlinuz-linux-lts", "home/anna/letter.txt", *files):
            (tree / path).parent.mkdir(parents=True, exist_ok=True)
            (tree / path).write_text(path)
        shutil.copyfile(self.args.kernel, tree / "boot/vmlinuz-linux-lts")
        return file_system(self.tmp, tree, size)

    def after(self, name, offset=1, size=PERSON_MIB):
        return Offline(self.tmp, name, offset, size)


def whole_home(disk):
    assert set(disk.names("/cranos/user")) >= set(FOLDERS), disk.names("/cranos/user")
    assert ".user-new" not in disk.names("/cranos"), disk.names("/cranos")


def first(pc):
    write_disk(pc.tmp / "data.img", [pc.disk("person", "cranos/homes/walrus/state")])
    disk = FaultDisk(pc.tmp / "data.img", pc.tmp / "disk")

    def look(w):
        w.is_home()
        assert w.places() == [*OWN, "files:place:vol0", "files:trash"], w.places()
        assert w.shown()["files:own:home"]["selected"] and not w.shown()["files:place:vol0"]["selected"]
        w.d.screen("home")
        w.d.press(tag="files:own:documents")
        w.wait(lambda: w.folders() == ["Home", "Documents"], "Documents does not open")
        assert [tag for tag in w.places() if w.shown()[tag]["selected"]] == ["files:own:documents"]
        w.d.press(tag="files:up")
        w.is_home()
        for op, more in (("trash", {}), ("rename", dict(name="mine")), ("move", dict(to="/vol0/home"))):
            assert "your Home folder" in (text := w.refused(op, HOME, **more)), text
        # The disks of CranOS itself come with the menu, and nobody changes files there.
        w.d.press(tag="files:more")
        w.d.press(tag="files:system")
        w.wait(lambda: {"files:place:esp0", "files:place:ram"} <= set(w.places()), f"no system disks: {w.places()}")
        w.d.press(tag="files:place:esp0")
        w.wait(lambda: w.folders() == ["Boot Volume"], "the boot volume does not open")
        assert w.access("/esp0/EFI"), "the boot volume is open for changes"
        w.d.screen("system-disks")
        # The folder is on the disk, also when the power goes away now.
        disk.cut_power()

    pc.run(look, disk=disk.uri)
    disk.close()
    after = pc.after("person")
    whole_home(after)
    assert after.read("/home/anna/letter.txt") == b"home/anna/letter.txt"
    assert after.read("/cranos/homes/walrus/state") == b"cranos/homes/walrus/state"
    mode = after.ask("stat /cranos/user/Documents").decode()
    assert re.search(r"Mode:\s+0755", mode), mode
    # The storage service gives a new folder the owner of the folder that holds it.
    owner = [re.search(r"User:\s+(\d+)\s+Group:\s+(\d+)", after.ask(f"stat {path}").decode()).groups() for path in ("/cranos", "/cranos/user/Documents")]
    assert owner[0] == owner[1], owner

    def again(w):
        w.is_home()
        assert w.places() == [*OWN, "files:place:vol0", "files:trash"], w.places()
        w.change("new_folder", f"{HOME}/Documents", name="letters")
        # A folder that the person deleted comes back only when somebody opens it.
        w.change("trash", f"{HOME}/Downloads", f"{HOME}/Pictures")
        w.d.press(tag="files:own:documents")
        w.wait(lambda: w.rows() == ["letters"], "the new folder is not in Documents")
        w.d.press(tag="files:own:home")
        w.wait(lambda: w.rows() == ["Documents"], "Home shows a deleted folder")
        w.d.press(tag="files:own:downloads")
        w.wait(lambda: w.folders() == ["Home", "Downloads"], "Downloads does not come back")
        assert w.names(HOME) == ["Documents", "Downloads"], w.names(HOME)

    pc.run(again, disk=pc.tmp / "data.img")


def nothing(pc):
    def look(w):
        w.tells("This computer has no disk for your own files.")
        assert "files:own:make" not in w.shown()
        assert w.places() == OWN, w.places()
        w.d.screen("no-disk")
        w.d.press(tag="files:own:documents")
        w.tells("This computer has no disk for your own files.")
        w.d.post("/desktop", dict(action="files_cd", path="/esp0/"))
        w.wait(lambda: "EFI" in w.rows(), "the boot volume does not open")

    pc.run(look)


def two(pc):
    part = pc.disk("mine")
    pc.run(lambda w: (w.is_home(), w.write(f"{HOME}/mine.txt", "mine"), w.change("new_folder", HOME, name="kept")), [part])
    mine = (pc.after("mine").part, part[1])
    old = pc.disk("old", "cranos/user/old.txt")

    def last_time(w):
        w.wait(lambda: "mine.txt" in w.rows() and w.folders() == ["Home"], "the disk from the last time does not open", 60)
        assert "old.txt" in w.names(HOME), "vol0 is another disk"
        # The other folder is a folder like each other one.
        w.open(HOME, "old.txt")
        assert w.folders()[1:] == ["cranos", "user"], w.folders()

    pc.run(last_time, [old, mine])
    # Without the disk, a folder on another disk stands in. CranOS does not forget the disk.
    pc.run(lambda w: w.wait(lambda: "old.txt" in w.rows(), "no other folder", 60), [old])
    pc.run(last_time, [old, mine])

    def away(w):
        w.tells("The disk with your Home folder is not there.")
        # CranOS itself can have a folder there for its images.
        assert "cranos" not in w.names("/vol0") or "user" not in w.names("/vol0/cranos")
        w.d.screen("disk-away")
        w.d.press(tag="files:own:make")
        w.is_home()

    pc.run(away, [pc.disk("new")])
    new = (pc.after("new").part, part[1])
    pc.run(lambda w: (w.is_home(), w.wait(lambda: "mine.txt" in w.names(HOME), "vol0 is another disk")), [mine, new])


def name(pc):
    def look(w):
        w.tells("Give vol0:/cranos/user another name.")
        w.d.screen("other-entry")
        assert w.text(HOME) == "cranos/user"
        w.change("rename", HOME, name="old")
        w.d.press(tag="files:own:home")
        w.is_home()
        assert w.text("/vol0/cranos/old") == "cranos/user"

    pc.run(look, [pc.disk("person", "cranos/user")])


def fill(image):
    """Takes the last free blocks of a file system."""
    source = image.with_name("fill")
    source.write_bytes(b"x" * (64 * MIB))
    subprocess.run(["debugfs", "-w", "-R", f"write {source} fill", image], capture_output=True)
    subprocess.run(["e2fsck", "-fy", image], capture_output=True)
    text = subprocess.run(["dumpe2fs", "-h", image], check=True, capture_output=True, text=True).stdout
    assert int(re.search(r"Free blocks:\s+(\d+)", text)[1]) == 0, text


def full(pc):
    part = pc.disk("person", "cranos/homes/walrus/state", size=32)
    fill(part[0])

    def look(w):
        w.tells("the disk is full")
        w.d.screen("full")
        assert w.names("/vol0/cranos") == ["homes"], w.names("/vol0/cranos")

    pc.run(look, [part])
    after = pc.after("person", size=32)
    assert after.names("/cranos") == ["homes"], after.names("/cranos")


def power(pc):
    for seed in (None, 1, 2):
        write_disk(pc.tmp / "data.img", [pc.disk(f"person{seed}")])
        disk = FaultDisk(pc.tmp / "data.img", pc.tmp / f"disk{seed}")

        def cut(w):
            w.wait(lambda: disk.count["flush"], "no flush", 60)
            disk.cut_power(seed)

        pc.run(cut, disk=disk.uri)
        disk.close()
        after = pc.after("person")
        made = "user" in (after.names("/cranos") if "cranos" in after.names("/") else [])
        print(f"  the folder is on the disk: {made}", flush=True)
        if made:
            whole_home(after)
        pc.run(lambda w: w.is_home(), disk=pc.tmp / "data.img")
        whole_home(pc.after("person"))


CASES = {
    "first": (first, "Files opens on the Home folder, and the folder survives a power cut"),
    "nothing": (nothing, "a computer without a disk for own files says so"),
    "two": (two, "the disk from the last time has the Home folder"),
    "name": (name, "another entry with the name of the folder stays"),
    "full": (full, "a full disk keeps no part of the folder"),
    "power": (power, "a power cut leaves the whole folder or none"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("efi", "kernel", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--case", choices=CASES, action="append", help="run only this case")
    args = parser.parse_args()
    for case in args.case or CASES:
        exercise, promise = CASES[case]
        with tempfile.TemporaryDirectory(prefix="cranos-home-") as directory:
            exercise(Computer(Path(directory), args, case))
        print(f"PASS {promise}", flush=True)


if __name__ == "__main__":
    main()
