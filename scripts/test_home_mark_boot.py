#!/usr/bin/env python3
"""A closed program continues from its memory only when nobody changed its folder home.

The program notes each new start in its home. A program that continues adds no note. The home changes
in each way that a person can use: the desktop writes a file, Files moves a file to the Trash, another
program replaces a file, the settings give the program another home. The storage service also stops
and starts between two starts.
A program with an own volume and a temporary start keep their behavior. Every case runs with two
processors and with one, because CranOS copies the memory in two ways. A program with its home on an NTFS
disk continues too. After each start of the storage service a sum over the files proves such a home. This
part needs mkntfs.

--old-storage takes a STORAGE.CPO from before the marks. The program must start fresh then.
--files makes a home with this many files and prints the time of its first sum. The caches are cold.
The host needs KVM with nested AMD SVM. The image has XCalc and Bash of the host.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time

from cranos_ctl import CranosClient
from linux_guest import live_bytes, start_entry
from make_guest_volume import create
from make_usb_image import build_image
from test_file_ops_boot import WINDOWS, Files, write_disk
from test_pooled_vfs_boot import (NET_CFG, build_data_disk, build_initrd, build_storage_initrd, build_test_image,
                                  start_qemu, vfs, wait_app_released, wait_present, wait_storage_ready)
from test_rust_app import Desktop

CHANGED = "Keeps started fresh, because its files changed."
NTFS_CHANGED = "Windows started fresh, because its files changed."
MOUNTED = "[close] Replaces: CranOS keeps no memory, because it has a folder of the computer"
CATALOG = """pvfs calc_persist+home=dir:/vol0/homes/one Keeps
pvfs calc_replace+mount=one=/vol0/homes/one:rw Replaces
pvfs calc_shared1+home={volume} Volume
"""
ON_NTFS = "pvfs calc_persist+home=dir:/ntfs0/homes/one Windows\n"
MANY = "pvfs calc_persist+home=dir:/vol0/homes/many Many\n"
SUM = r"\[storage-svc\] home ([0-9a-f]{16}): (.*), (\d+) entries in (\d+) us"


class Test:
    def __init__(self, desktop, log):
        self.d, self.log, self.times, self.faults = desktop, log, {}, []
        self.index, self.vol = 0, "vol0"
        self.d.post("/desktop", {"action": "workspace", "id": 2})
        wait_storage_ready(self.d)
        self.memory = live_bytes(self.d)

    def check(self, right, fault):
        """Note a fault and go on, so one run shows every case."""
        if not right:
            self.faults.append(fault)
            print(f"  FAULT {fault}", flush=True)

    def ok(self, reply):
        assert reply.get("ok"), reply
        return reply

    def restart_storage(self):
        self.ok(json.loads(self.d.client.post_json("/storage/service/stop", {}, timeout=60)[1]))
        deadline = time.monotonic() + 60
        while self.d.get("/storage/service")["state"] != "stopped":
            assert time.monotonic() < deadline, self.d.get("/storage/service")
            time.sleep(0.1)
        wait_storage_ready(self.d)

    def note(self, name, began):
        self.times.setdefault(name, []).append((time.monotonic() - began) * 1000)

    def use(self, index, look=None, saved=True):
        """Start a program and close it. Return the new lines of the log. `look` runs after the start."""
        at = len(self.log.read_text(errors="replace"))
        began = time.monotonic()
        surface = start_entry(self.d, index, saved=saved)
        found = look and look()
        wait_present(self.d, surface, max_rtt_ms=5000)
        self.note("start", began)
        time.sleep(1)
        began = time.monotonic()
        self.d.post("/desktop", {"action": "close", "app": "guest", "surface_id": surface})
        wait_app_released(self.d, self.memory)
        self.note("close", began)
        self.check(not look or found, "the desktop shows no message")
        return self.log.read_text(errors="replace")[at:]

    def expect(self, what, home, continues, look=None):
        """The program continues, or it starts fresh and leaves a note in its home."""
        before = self.starts(home)
        text = self.use(self.index, look)
        new = self.starts(home) - before
        self.check(new == (0 if continues else 1), f"{what}: {new} new starts")
        print(f"  {what}: {'starts fresh' if new else 'continues'}", flush=True)
        return text

    def starts(self, home):
        return len(vfs(self.d, "read", f"/{self.vol}/homes/{home}/launches.log").get("text", "").split())

    def toast(self, text=CHANGED):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if any(text in control["label"] for control in self.d.controls()):
                return True
            time.sleep(0.1)
        return False

    def set_up(self, index=0, **values):
        self.d.post("/config/containers", {"action": "upsert", "index": index, **values})


def copies(text, program):
    """Return the copies of this program that the starts in this log used."""
    return re.findall(rf"forked '(app:pvfs/{program}[^']*)'", text)


def marks(test):
    d = test.d
    files = Files(d)
    for processors in (2, 1):
        print(f"{processors} processors", flush=True)
        test.set_up(vcpus=processors)
        test.set_up(2, vcpus=processors)
        d.client.delete("/vm/snapshots")
        test.expect("no saved memory", "one", False)
        test.times.clear()
        for _ in range(4):
            test.expect("no change", "one", True)
        for name, times in test.times.items():
            print(f"  {name}: {statistics.median(times):.0f} ms, the longest {max(times):.0f} ms", flush=True)
        test.ok(vfs(d, "write", "/vol0/homes/note", "beside the home"))
        test.expect("a change beside the home", "one", True)
        test.ok(vfs(d, "write", "/vol0/homes/one/note", "in the home"))
        text = test.expect("the desktop writes a file", "one", False, test.toast)
        test.check(f"[home-mark] {CHANGED}" in text, "the log has no message")
        test.expect("no change", "one", True)
        # Files leaves a home alone while its program runs.
        note = "/vol0/homes/one/note"
        refused = lambda: "Keeps" in files.refused("trash", note) and vfs(d, "read", note).get("ok")
        test.expect("Files refuses a file of a running program", "one", True, refused)
        files.change("trash", note)
        test.expect("Files moves a file to the Trash", "one", False)
        test.check(MOUNTED in test.use(1, saved=False), "the log does not say why CranOS keeps no memory")
        test.expect("another program replaces a file", "one", False)
        test.restart_storage()
        test.expect("the storage service stops and starts", "one", True)
        test.set_up(home_dir="vol0:/homes/two")
        test.expect("another home", "two", False)
        test.set_up(home_dir="vol0:/homes/one")
        test.expect("the first home again", "one", True)
        text = test.use(0, saved=False)
        test.check(not copies(text, "calc_persist"), "a temporary start took the memory of the home")
        test.expect("a temporary start before", "one", True)
        if processors > 1:
            # With one processor CranOS cannot read the state of the volume, so it keeps no copy.
            test.check(not copies(test.use(2), "calc_shared1"), "the first start with a volume took a copy")
            test.check(copies(test.use(2), "calc_shared1"), "a program with its own volume starts fresh")


def ntfs(test):
    """A home on an NTFS disk. The disk does not tell whether another system used it, so each start of the
    storage service needs the sum over the files."""
    d, test.index, test.vol = test.d, 3, "ntfs0"
    for folder in ("", "/one", "/two"):
        test.ok(vfs(d, "mkdir", f"/ntfs0/homes{folder}"))
    for processors in (2, 1):
        print(f"NTFS, {processors} processors", flush=True)
        test.set_up(3, vcpus=processors)
        d.client.delete("/vm/snapshots")
        test.expect("no saved memory", "one", False)
        test.expect("no change", "one", True)
        test.expect("no change again", "one", True)
        test.ok(vfs(d, "write", "/ntfs0/homes/two/note", "beside the home"))
        test.expect("a change beside the home", "one", True)
        test.ok(vfs(d, "write", "/ntfs0/homes/one/note", "in the home"))
        text = test.expect("the desktop writes a file", "one", False, lambda: test.toast(NTFS_CHANGED))
        test.check(f"[home-mark] {NTFS_CHANGED}" in text, "the log has no message")
        test.expect("no change", "one", True)
        found = vfs(d, "write", "/ntfs0/HOMES/One/note", "another spelling").get("ok")
        print(f"  this disk {'finds' if found else 'does not find'} the home under another spelling", flush=True)
        test.expect("a change under another spelling", "one", not found)
        test.expect("no change", "one", True)
        for _ in range(2):
            at = len(test.log.read_text(errors="replace"))
            test.restart_storage()
            test.expect("the storage service stops and starts", "one", True)
            sums = re.findall(SUM, test.log.read_text(errors="replace")[at:])
            test.check(any(state == "no file changed" for _, state, *_ in sums), f"no proof in the log: {sums}")
    # The last system did not unmount this disk. CranOS only reads it, so no home on it has a mark.
    test.check(vfs(d, "write", "/ntfs1/note", "x").get("ok") is not True, "CranOS writes on a dirty disk")


def many(test):
    """The time of a sum over many files."""
    deadline = time.monotonic() + 60
    while len(test.d.get("/config")["catalog"]) < 4:
        assert time.monotonic() < deadline, "no catalog"
        time.sleep(0.1)
    test.use(3)
    while not (sums := re.findall(SUM, test.log.read_text(errors="replace"))):
        assert time.monotonic() < deadline, "no sum in the log"
        time.sleep(0.1)
    for _, state, entries, us in sums:
        print(f"  {state}: {entries} entries in {int(us) / 1000:.0f} ms", flush=True)


def many_files(folder, count):
    """Make a home like that of a browser: many small files in a few hundred folders."""
    for i in range(count):
        path = folder / f"homes/many/{i % 7}/{i % 331:03}"
        if i < 2317:
            path.mkdir(parents=True, exist_ok=True)
        (path / f"{i:032x}").write_bytes(b"x" * (i % 40 * 1024))
    return folder


def drop_cache(*files):
    """The next read of these files comes from the disk."""
    for file in files:
        with open(file, "rb") as image:
            os.fsync(image.fileno())
            os.posix_fadvise(image.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def leave_dirty(part):
    """Set the mark of a volume that a system left without an unmount. It is in the record 3 of the MFT."""
    with open(part, "r+b") as image:
        boot = image.read(512)
        sector, cluster = struct.unpack_from("<HB", boot, 11)
        record = struct.unpack_from("<Q", boot, 48)[0] * sector * cluster + 3 * 1024
        image.seek(record)
        text = image.read(1024)
        at = struct.unpack_from("<H", text, 20)[0]
        while (kind := struct.unpack_from("<I", text, at)[0]) != 0x70:
            assert kind != 0xFFFFFFFF, "no volume information"
            at += struct.unpack_from("<I", text, at + 4)[0]
        flags = at + struct.unpack_from("<H", text, at + 20)[0] + 10
        image.seek(record + flags)
        image.write(struct.pack("<H", struct.unpack_from("<H", text, flags)[0] | 1))


def ntfs_disk(tmp):
    """Make a disk with two NTFS file systems. Nobody unmounted the second one. Return nothing when this
    computer has no mkntfs."""
    if not shutil.which("mkntfs"):
        print("SKIP NTFS: this computer has no mkntfs", flush=True)
        return None
    parts, disk = (tmp / "ntfs.part", tmp / "dirty.part"), tmp / "ntfs.img"
    for part in parts:
        subprocess.run(["truncate", "-s", "64M", part], check=True)
        subprocess.run(["mkntfs", "-F", "-Q", "-q", part], check=True, stdout=subprocess.DEVNULL)
    leave_dirty(parts[1])
    write_disk(disk, [(part, WINDOWS) for part in parts])
    return disk


def old_storage(test):
    for processors in (2, 1):
        test.set_up(vcpus=processors)
        test.expect("an old storage service", "one", False)
        test.expect("an old storage service", "one", False)
        saved = [s["name"] for s in test.d.get("/vm/snapshots")["snapshots"]]
        test.check(not any("calc_persist" in name for name in saved), f"copies without a mark: {saved}")
    text = test.log.read_text(errors="replace")
    assert "STORAGE.CPO is too old. A program with a home folder starts fresh after each close." in text


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "storage-kernel"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--old-storage", type=Path)
    parser.add_argument("--files", type=int)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--work", type=Path, help="folder for the temporary disks")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-home-mark-", dir=args.work) as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        if args.old_storage:
            shutil.copyfile(args.old_storage, tmp / "STORAGE.CPO")
        else:
            build_storage_initrd(tmp / "STORAGE.CPO")
        build_test_image(tmp / "pvfs.img")
        volume = tmp / "volume.img"
        windows = ntfs_disk(tmp) if not args.old_storage and not args.files else None
        (tmp / "LINUX.CFG").write_text(CATALOG.format(volume=create(volume, 256)) + (ON_NTFS if windows else "")
                                       + (MANY if args.files else ""))
        build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
            (file, str(tmp / file)) for file in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])
        build_data_disk(tmp / "pvfs.img", tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel,
                        extra=many_files(tmp / "many", args.files) if args.files else None)
        drop_cache(tmp / "data.img")
        machine, port, log = start_qemu(tmp, tmp / "esp.img", tmp / "data.img", cpus=4,
                                        volumes=[volume, *([windows] if windows else [])])
        try:
            test = Test(Desktop(CranosClient("127.0.0.1", port), args.capture or tmp), log)
            (old_storage if args.old_storage else many if args.files else marks)(test)
            if windows:
                ntfs(test)
            assert not test.faults, "\n".join(test.faults)
        finally:
            if args.capture:
                args.capture.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(log, args.capture / "serial.log")
            machine.terminate()
            try:
                machine.wait(timeout=10)
            except subprocess.TimeoutExpired:
                machine.kill()
    print("PASS a program with a changed home starts fresh")


if __name__ == "__main__":
    sys.exit(main())
