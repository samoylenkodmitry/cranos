#!/usr/bin/env python3
"""One partition holds the saved memory of programs, a home in an image file and a home folder.

CranOS writes the first two past the file system. The storage service mounts the partition for the
third. Both programs must start in each order and run side by side. The service must refuse each
request on a file in use. Then an eject, a reset of the disk during a save and a loss of power come
while the files are in use. The disk loses its write cache with the power. In the end both file
systems must be whole and each start of a program must be in its home.

--without-store leaves out the file for the saved memory. --old-storage takes a STORAGE.CPO that does
not protect files. The folder home must stay closed then, as before. The host needs KVM with nested
AMD SVM.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from linux_guest import start_entry, surfaces
from make_guest_volume import create
from make_usb_image import build_image
from test_disk_faults_boot import Machine
from test_pooled_vfs_boot import (NET_CFG, build_data_disk, build_initrd, build_storage_initrd, build_test_image,
                                  start_qemu, wait_present, wait_storage_ready)
from test_rust_app import Desktop

MIB = 1 << 20
BLOCK = 4096
START = 2048 * 512
STORE, HOME = "cranos/snapshots.img", "cranos/homes/volume.img"
LABELS = FOLDER, VOLUME = "Folder", "Volume"
PROGRAMS = {FOLDER: "calc_persist", VOLUME: "calc_shared1"}
CATALOG = """pvfs calc_persist+home=dir:/vol0/homes/one Folder
pvfs calc_shared1+home={volume} Volume
"""


def debugfs(disk, command):
    return subprocess.run(["debugfs", "-R", command, f"{disk}?offset={START}"], capture_output=True, text=True,
                          check=True).stdout


def extents(disk, path):
    """Return the first block, the place on the partition and the length of each part of a file."""
    found = []
    for line in debugfs(disk, f"dump_extents /{path}").splitlines()[1:]:
        # A row has the level, the depth, the entry and its count, then two ranges, a length and flags.
        level, depth, _, _, *row = re.sub(r"[/-]", " ", line).split()
        if level == depth:
            first, _, at, _, count, *flag = row
            assert not flag, f"{path} has a part without data: {line}"
            found.append((int(first), int(at), int(count)))
    return found


def fill(disk, path, source):
    """Write `source` into the blocks of a file. CranOS accepts no file with a hole."""
    done = 0
    with source.open("rb") as file, disk.open("r+b") as out:
        for first, at, count in extents(disk, path):
            assert first == done, f"{path} has a hole at block {done}"
            file.seek(first * BLOCK)
            out.seek(START + at * BLOCK)
            out.write(file.read(count * BLOCK))
            done += count
    assert done * BLOCK == source.stat().st_size, f"{path} has {done} blocks"


def build_disk(tmp, args, more={}):
    """Return the identifier of the home in the image file. `more` has the sizes of other files."""
    volume = tmp / "volume.img"
    identifier = create(volume, 128)
    sizes = {HOME: volume.stat().st_size, **more}
    if not args.without_store:
        sizes[STORE] = 1024 * MIB
    extra = tmp / "extra"
    # mkfs.ext4 makes a hole for each block of zeros.
    block = b"\xff" * MIB
    for path, size in sizes.items():
        (extra / path).parent.mkdir(parents=True, exist_ok=True)
        with (extra / path).open("wb") as file:
            for _ in range(size // MIB):
                file.write(block)
            file.write(block[:size % MIB])
    disk = tmp / "data.img"
    build_data_disk(tmp / "pvfs.img", disk, tmp / "root", args.app_kernel, args.storage_kernel, extra)
    fill(disk, HOME, volume)
    for path in sizes:
        print(f"  {path}: {len(extents(disk, path))} parts", flush=True)
    return identifier


def build(tmp, args, more={}):
    """Build the disk with the files and the EFI partition with the programs."""
    build_initrd(tmp / "CRANOSBL.CPO")
    if args.old_storage:
        shutil.copyfile(args.old_storage, tmp / "STORAGE.CPO")
    else:
        build_storage_initrd(tmp / "STORAGE.CPO")
    build_test_image(tmp / "pvfs.img")
    (tmp / "LINUX.CFG").write_text(CATALOG.format(volume=build_disk(tmp, args, more)))
    build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
        (file, str(tmp / file)) for file in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])


class Test:
    def __init__(self, tmp, capture, stores, one_processor):
        self.tmp, self.capture, self.stores, self.one_processor, self.boots = tmp, capture, stores, one_processor, 0
        self.fresh = dict.fromkeys(LABELS, 0)
        self.programs = {}
        self.faults = []

    def boot(self, **options):
        self.boots += 1
        endpoints = [self.tmp / f"{name}-{self.boots}" for name in ("disk", "monitor")]
        self.disk = FaultDisk(self.tmp / "data.img", endpoints[0])
        self.qemu, port, self.log = start_qemu(self.tmp, self.tmp / "esp.img", self.disk.uri, cpus=4,
                                               more=("-qmp", f"unix:{endpoints[1]},server=on,wait=off"), **options)
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(60)
        self.sock.connect(str(endpoints[1]))
        self.machine = Machine(self.sock, self.sock.makefile("rb"))
        self.d = Desktop(CranosClient("127.0.0.1", port), self.tmp)
        self.d.post("/desktop", {"action": "workspace", "id": 2})
        if self.one_processor and self.boots == 1:
            for index in range(len(LABELS)):
                self.d.post("/config/containers", {"action": "upsert", "index": index, "vcpus": 1})
        if self.stores:
            self.wait("store", 30, lambda: "[vm-snapshot-store] mounted" in self.text())
        print(f"  the store is {'open' if self.stores else 'absent'}, vol0 has the owner {self.owner()}", flush=True)

    def lose_power(self):
        """The disk loses each write without a flush."""
        lost = self.disk.cut_power()
        self.qemu.kill()
        self.qemu.wait()
        self.sock.close()
        self.disk.close()
        if self.capture:
            self.capture.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.log, self.capture / f"serial-{self.boots}.log")
        found = re.findall(r"(?:fault:|panick|EXT4-fs error).*", self.text())
        self.check(not found, f"boot {self.boots} has {found[:3]}")
        return lost * 512

    def check(self, right, fault):
        """Note a fault and go on, so one run shows every case."""
        if not right:
            self.faults.append(fault)
            print(f"  FAULT {fault}", flush=True)

    def wait(self, what, seconds, condition):
        deadline = time.monotonic() + seconds
        while not (found := condition()):
            assert time.monotonic() < deadline, (f"no {what}", self.text()[-3000:])
            time.sleep(0.05)
        return found

    def text(self):
        return self.log.read_text(errors="replace")

    def owner(self):
        parts = self.d.get("/storage/service")["partitions"]
        return next(part["owner"] for part in parts if part["vol"] == "vol0")

    def start(self, label, *, works=True, continues=None):
        """Start a program with its saved home. Return its surface."""
        at, began = len(self.text()), time.monotonic()
        known = surfaces(self.d.get("/vm/window"))
        failure = lambda: re.search(rf"'{label}' failed: (.*)", self.text()[at:])

        def session():
            # A start that fails at once has no session.
            while not failure() and time.monotonic() < began + 10:
                info = self.d.get("/vm/window")
                if info["active"] and info["surface_id"] not in known:
                    return info["surface_id"]
                time.sleep(0.05)
            return None

        surface = start_entry(self.d, LABELS.index(label), saved=True, wait=session)
        shown = lambda: any(s["surface_id"] == surface and s["frames"]
                            for s in self.d.get("/vm/window").get("sessions", []))
        self.wait(f"start of {label}", 60, lambda: failure() or shown())
        failed, copied = failure(), re.search(rf"forked 'app:pvfs/{PROGRAMS[label]}['~]", self.text()[at:]) is not None
        how = f"fails: {failed[1]}" if failed else "continues" if copied else "starts fresh"
        print(f"  {label} {how} after {time.monotonic() - began:.1f} s, vol0 has the owner {self.owner()}", flush=True)
        self.check(bool(failed) != works, f"boot {self.boots}: {label} {how}")
        if not failed:
            self.fresh[label] += not copied
            self.check(continues in (None, copied), f"boot {self.boots}: {label} {how}")
            wait_present(self.d, surface, max_rtt_ms=5000)
            self.programs[surface] = PROGRAMS[label]
        return None if failed else surface

    def close(self, surface, during=lambda: None):
        """Close a program and wait for its save. Another program can go on."""
        if surface is None:
            return
        time.sleep(1)
        saves = re.compile(rf"persist(?:ed)? 'pvfs/{self.programs[surface]}[~']")
        before = len(saves.findall(self.text()))
        for action in ("focus", "close"):
            self.d.post("/desktop", {"action": action, "app": "guest", "surface_id": surface})
        during()
        self.wait("end of the program", 60, lambda: len(saves.findall(self.text())) > before
                  and surface not in surfaces(self.d.get("/vm/window")))

    def use(self, label, **expected):
        self.close(self.start(label, **expected))

    def vfs(self, action, path, **more):
        return self.d.post("/storage/vfs", {"action": action, "path": f"/vol0/{path}", "text": "x", **more})

    def refuses(self, path):
        """The service must not read, change or move a file in use, and no folder above it."""
        above = path.rsplit("/", 1)[0]
        for action, place, more in (("read", path, {}), ("write", path, {}), ("unlink", path, {}),
                                    ("rename", path, dict(dst="/vol0/taken")),
                                    ("rename", "homes/note", dict(dst=f"/vol0/{path}")),
                                    ("rename", above, dict(dst="/vol0/taken")),
                                    ("rename", "cranos", dict(dst="/vol0/taken"))):
            reply = self.vfs(action, place, **more)
            self.check("-16" in reply.get("error", ""), f"{action} of {place} for {path}: {reply}")
        assert self.vfs("write", f"{above}/note").get("ok") and self.vfs("read", f"{above}/note").get("ok")
        print(f"  the service refuses each request on {path}", flush=True)

    def eject(self):
        reply = json.loads(self.d.client.post_json("/storage/service/stop", {}, timeout=60)[1])
        self.wait("eject", 60, lambda: self.d.get("/storage/service")["state"] == "stopped")
        return reply

    def break_controller(self):
        """The controller reports a fatal status in the middle of a save."""
        written = lambda: self.disk.count["write"]
        before = written()
        self.wait("save", 30, lambda: written() >= before + 100)
        disk = self.machine.devices()["disk"]
        with self.machine.paused():
            self.machine.config(disk, 4, self.machine.config(disk, 4) & 0xFFFF & ~4)
        self.wait("reset", 30, lambda: "ready after a reset" in self.text())
        print("  the disk was reset during a save", flush=True)


def run(test, first, second):
    print(f"{first} first, after a clean eject", flush=True)
    test.boot()
    test.use(first)
    test.use(second)
    running = {label: test.start(label) for label in (first, second)}
    test.vfs("write", "homes/note")
    test.refuses(HOME)
    if test.stores:
        test.refuses(STORE)

    print("an eject while the image home and the store are in use", flush=True)
    test.close(running[FOLDER])
    assert test.eject().get("ok")
    test.close(running[VOLUME])
    test.use(VOLUME, continues=test.stores or None)
    volume = test.start(VOLUME)
    wait_storage_ready(test.d)
    test.refuses(HOME)
    test.use(FOLDER, continues=test.stores or None)
    test.close(volume)

    if test.stores:
        print("a reset of the disk while the store saves a program", flush=True)
        test.close(test.start(VOLUME), during=test.break_controller)
        # After an error of its disk the service keeps the volume read-only until its next start.
        test.eject()
        wait_storage_ready(test.d)
        test.use(VOLUME)
        test.use(VOLUME, continues=True)

    print("a loss of power while both homes and the store are in use", flush=True)
    test.start(first)
    test.start(second)
    # The service saves this file after its answer. The power fails before the flush of the disk.
    time.sleep(2)
    test.vfs("write", "homes/note", text="x" * 500_000)
    deadline = time.monotonic() + 10
    while not test.disk.cache:
        assert time.monotonic() < deadline, "the service writes nothing"
    lost = test.lose_power()
    test.check(lost, "the disk lost nothing")
    print(f"  the disk loses {lost >> 10} KiB", flush=True)
    test.boot()
    for label in (second, first):
        # The program used its files after the last save. The old memory does not fit them.
        test.use(label, continues=False)
        test.use(label, continues=test.stores or None)
    assert test.eject().get("ok")
    test.lose_power()


def run_one_processor(test):
    """Of several programs with one processor only the newest one can save its memory."""
    test.boot()
    for label in LABELS:
        test.use(label)
        test.use(label, continues=True)
    assert test.eject().get("ok")
    test.use(VOLUME, continues=True)
    test.start(VOLUME, continues=True)
    test.lose_power()
    test.boot()
    test.use(VOLUME, continues=False)
    test.use(FOLDER, continues=True)
    assert test.eject().get("ok")
    test.lose_power()


def run_old(test):
    """The service does not know the files in use, so nobody may write to the volume."""
    test.boot()
    volume = test.start(VOLUME)
    test.start(FOLDER, works=False)
    test.close(volume)
    test.use(VOLUME, continues=True)
    test.eject()
    test.use(VOLUME, continues=True)
    test.lose_power()


def check_files(test, tmp, lines=True):
    """Both file systems are whole, and each fresh start left its line in the home."""
    disk, home = tmp / "data.img", tmp / "home.img"
    blocks = extents(disk, HOME)
    with disk.open("rb") as source, home.open("wb") as out:
        for _, at, count in blocks:
            source.seek(START + at * BLOCK)
            out.write(source.read(count * BLOCK))
    for image, offset in ((disk, START), (home, BLOCK)):
        # The home was in use at the end, so its journal can have changes. The copy gets them.
        subprocess.run(["e2fsck", "-fy", "-E", "journal_only", f"{image}?offset={offset}"], capture_output=True)
        check = subprocess.run(["e2fsck", "-fn", f"{image}?offset={offset}"], capture_output=True, text=True)
        test.check(check.returncode == 0, f"{image.name}: {check.stdout[-1500:]}")
    if not lines:
        return
    for image, offset, path, label in ((disk, START, "homes/one", FOLDER), (home, BLOCK, "files", VOLUME)):
        found = subprocess.run(["debugfs", "-R", f"cat /{path}/launches.log", f"{image}?offset={offset}"],
                               capture_output=True, text=True).stdout.splitlines()
        test.check(found == [PROGRAMS[label]] * test.fresh[label], f"{label}: {found}, not {test.fresh[label]} starts")
        print(f"  {label}: {len(found)} fresh starts in its home", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "storage-kernel"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--without-store", action="store_true")
    parser.add_argument("--old-storage", type=Path)
    parser.add_argument("--one-processor", action="store_true", help="each program has one processor")
    parser.add_argument("--first", choices=LABELS, help="run only one order")
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--work", type=Path, help="folder for the temporary disks")
    args = parser.parse_args()
    faults = []
    for first in [args.first] if args.first else [FOLDER] if args.old_storage or args.one_processor else LABELS:
        with tempfile.TemporaryDirectory(prefix="cranos-shared-partition-", dir=args.work) as directory:
            tmp = Path(directory)
            build(tmp, args)
            test = Test(tmp, args.capture and args.capture / first, not args.without_store, args.one_processor)
            try:
                if args.old_storage:
                    run_old(test)
                elif args.one_processor:
                    run_one_processor(test)
                else:
                    run(test, first, next(label for label in LABELS if label != first))
                check_files(test, tmp)
            finally:
                if test.qemu.poll() is None:
                    test.lose_power()
            faults += test.faults
    assert not faults, "\n" + "\n".join(faults)
    print("PASS an older service changes nothing on a partition with a file in use" if args.old_storage else
          "PASS one partition serves the saved memory, an image home and a home folder")


if __name__ == "__main__":
    sys.exit(main())
