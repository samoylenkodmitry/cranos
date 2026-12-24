#!/usr/bin/env python3
"""CranOS writes to no disk that Windows left open, under nested AMD SVM.

asleep   Windows sleeps on one disk and also uses the other one. No byte of both changes.
unclean  Windows lost power on one disk. No byte of it changes, and the other disk takes changes.
cut      CranOS loses power in the middle of a change. The disk stays open for reading.
program  The home of a program is on a closed disk. A panel says why and opens the program without it.

The driver of Linux makes the log of a volume empty when it mounts the volume for writing. mkntfs also
makes an empty log. So the test writes a log as Windows does. The host needs KVM with nested AMD SVM,
Arch Linux packages for the guest image, ntfsprogs and guest kernels.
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

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from linux_guest import live_bytes, start_entry
from make_usb_image import build_image
from test_file_ops_boot import MIB, PERSON_MIB, WINDOWS, Files, file_system, forget, vfs, write_disk
from test_home_files_boot import build_guest
from test_pooled_vfs_boot import build_initrd, wait_app_released, wait_present
from test_rust_app import Desktop
from test_storage_faults_boot import BUILD, start
from test_task_boot import probe

NTFS_MIB = 64
PAGE, SECTOR = 4096, 512
NOBODY = 0xFFFF
HOME = "/homes/memory"


def tool(*args):
    done = subprocess.run([str(arg) for arg in args], capture_output=True, text=True)
    assert done.returncode == 0, (args, done.stdout, done.stderr)
    return done.stdout


def restart_page(number, log_bytes, is_open, version):
    """A page at the start of the log. Windows is a client of an open log."""
    page = bytearray(PAGE)
    struct.pack_into("<4sHHQIIHHH", page, 0, b"RSTR", 30, PAGE // SECTOR + 1, 0, PAGE, PAGE, 48, *version[::-1])
    client = 48 + 64
    struct.pack_into("<QHHHHIHHQIHHI", page, 48, number, 1, NOBODY if is_open else 0, 0 if is_open else NOBODY,
                     0 if is_open else 2, 67 - log_bytes.bit_length(), 64 + 160, 64, log_bytes, 0, 48, 64, 1)
    struct.pack_into("<QQHHH6xI8s", page, client, number, 0, NOBODY, NOBODY, 0, 8, "NTFS".encode("utf-16-le"))
    # The last word of each sector goes to the head, and a check value takes its place.
    struct.pack_into("<H", page, 30, 1)
    for sector in range(PAGE // SECTOR):
        end = (sector + 1) * SECTOR - 2
        page[32 + 2 * sector:34 + 2 * sector] = page[end:end + 2]
        struct.pack_into("<H", page, end, 1)
    return bytes(page)


def log_of(volume):
    """The place and the length of the log on a volume."""
    word = lambda at, code="<H": struct.unpack_from(code, volume, at)[0]
    cluster = word(11) * volume[13]
    size = word(64, "<b")
    size = 1 << -size if size < 0 else size * cluster
    start = word(48, "<Q") * cluster + 2 * size
    record = volume[start:start + size]
    assert record[:4] == b"FILE" and size == 1024, (record[:4], size)
    at = struct.unpack_from("<H", record, 20)[0]
    while struct.unpack_from("<I", record, at)[0] != 0x80:
        at += struct.unpack_from("<I", record, at + 4)[0]
    run = at + struct.unpack_from("<H", record, at + 32)[0]
    length, place = record[run] & 15, record[run] >> 4
    clusters = int.from_bytes(record[run + 1:run + 1 + length], "little")
    first = int.from_bytes(record[run + 1 + length:run + 1 + length + place], "little")
    assert clusters * cluster >= 4 * PAGE, clusters
    return first * cluster, struct.unpack_from("<Q", record, at + 48)[0]


class Computer:
    """A disk with a Linux volume and two volumes of Windows. The boot disk stays the same."""

    def __init__(self, tmp, args, case, flags=()):
        """`flags` build a storage service with a fault."""
        self.tmp, self.args, self.case, self.starts = tmp, args, case, 0
        self.token = secrets.token_hex(32)
        self.person_mib, files = PERSON_MIB, ["STORAGE.CPO"]
        tool("bash", BUILD, tmp / "STORAGE.CPO", *flags)
        person = tmp / "person"
        for folder in ("boot", "docs", "cranos", "homes/files"):
            (person / folder).mkdir(parents=True)
        shutil.copyfile(args.kernel, person / "boot/vmlinuz-linux-lts")
        (person / "docs/report.txt").write_text("the report")
        self.big = os.urandom(12 * MIB)
        for name in ("big.bin", "ends.bin"):
            (person / "docs" / name).write_bytes(self.big)
        if case == "program":
            build_initrd(tmp / "CRANOSBL.CPO")
            build_guest(person / "cranos/guest.img")
            shutil.copyfile(args.app_kernel, person / "cranos/vmlinuz-cranos-app")
            (tmp / "LINUX.CFG").write_text(f"guest memory+home=dir:/ntfs0{HOME} Notes\n")
            files += ["CRANOSBL.CPO", "LINUX.CFG"]
            self.person_mib += (person / "cranos/guest.img").stat().st_size // MIB
        build_image(str(args.efi), str(tmp / "esp.img"), None, token=self.token,
                    extra_esp_files=[(name, str(tmp / name)) for name in files],
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        parts = [file_system(tmp, person, self.person_mib)]
        for name in ("system", "data"):
            image, letter = tmp / f"{name}.part", tmp / "letter.txt"
            letter.write_text(name)
            tool("truncate", "-s", f"{NTFS_MIB}M", image)
            tool("mkntfs", "-F", "-Q", "-q", "-L", name, image)
            tool("ntfscp", "-f", image, letter, "letter.txt")
            parts.append((image, WINDOWS))
        write_disk(tmp / "data.img", parts)

    def run(self, exercise, disk=None):
        """`disk` is a disk with faults in front of the image."""
        self.starts += 1
        capture = self.args.capture / self.case / str(self.starts)
        capture.mkdir(parents=True, exist_ok=True)
        try:
            probe(self.tmp, self.tmp / "esp.img", model_disk=disk.uri if disk else self.tmp / "data.img", cpus=4, console_token=self.token,
                  exercise=lambda port: exercise(Windows(Desktop(CranosClient("127.0.0.1", port, token=self.token), capture))))
        finally:
            log = (self.tmp / "serial.log").read_text(errors="replace")
            (capture / "serial.log").write_text(log)
            self.log = log
        assert not re.search("panicked|PANIC", log), capture

    def volume(self, index):
        """A copy of a Windows volume."""
        out = self.tmp / f"ntfs{index}.after"
        forget(self.tmp / "data.img")
        with open(self.tmp / "data.img", "rb") as disk:
            disk.seek((1 + self.person_mib + index * NTFS_MIB) * MIB)
            out.write_bytes(disk.read(NTFS_MIB * MIB))
        return out

    def put(self, index, image):
        with open(self.tmp / "data.img", "r+b") as disk:
            disk.seek((1 + self.person_mib + index * NTFS_MIB) * MIB)
            disk.write(image.read_bytes())

    def windows_closes(self, index, is_open=False, version=(1, 1)):
        """Writes the log that Windows leaves. `is_open`: Windows still works with the volume."""
        image = self.volume(index)
        volume = bytearray(image.read_bytes())
        place, length = log_of(volume)
        for page in range(2):
            volume[place + page * PAGE:place + (page + 1) * PAGE] = restart_page(1 + page, length, is_open, version)
        image.write_bytes(volume)
        self.put(index, image)

    def add(self, index, name, content):
        image, source = self.volume(index), self.tmp / "source"
        source.write_bytes(content)
        tool("ntfscp", "-f", image, source, name)
        self.put(index, image)


class Windows(Files):
    def start(self):
        """Start the file service. Return the names of the Windows volumes."""
        start(self.client)
        parts = json.loads(self.client.get("/storage/service")[0])["partitions"]
        print(f"  {[(part['vol'], part['fs'], part['rw']) for part in parts]}", flush=True)
        return [part["vol"] for part in parts if part["fs"] == "ntfs3"]

    def takes(self, vol):
        """A write reaches the volume."""
        return vfs(self.client, "write", f"/{vol}/from CranOS.txt", "text")["ok"]

    def eject(self):
        reply = json.loads(self.client.post_json("/storage/service/stop", {}, timeout=60)[1])
        assert reply["ok"], reply
        self.wait(lambda: json.loads(self.client.get("/storage/service")[0])["state"] == "stopped", "the service stays", 60)


def explain(before, after):
    """The changed clusters and the files that hold them."""
    old, new = before.read_bytes(), after.read_bytes()
    wrong = [at for at in range(0, len(old), 4096) if old[at:at + 4096] != new[at:at + 4096]]
    text = [f"{len(wrong)} clusters differ"]
    for at in wrong[:12]:
        owner = subprocess.run(["ntfscluster", "-f", "-c", str(at // 4096), after], capture_output=True, text=True).stdout
        text.append(f"cluster {at // 4096}: {' '.join(owner.split())[-120:]}")
    return "; ".join(text)


def stays_the_same(pc, exercise, volumes=(0, 1)):
    before = {index: pc.volume(index).rename(pc.tmp / f"before{index}") for index in volumes}
    pc.run(exercise)
    changes = []
    for index, old in before.items():
        new = pc.volume(index)
        if hashlib.sha256(old.read_bytes()).digest() != hashlib.sha256(new.read_bytes()).digest():
            changes.append(f"volume {index}: {explain(old, new)}")
    assert not changes, changes


def look(w, open_volumes=()):
    """The files are there, and only the volumes of Windows that are closed take a change."""
    vols = w.start()
    assert vols == ["ntfs0", "ntfs1"], vols
    found = [vol for vol in vols if w.takes(vol)]
    assert "letter.txt" in w.names("/ntfs0") and "letter.txt" in w.names("/ntfs1")
    w.eject()
    print(f"  open for changes: {found}", flush=True)
    return found


def asleep(pc):
    # ntfscp makes the log empty, so the log comes last.
    pc.add(0, "hiberfil.sys", b"hibr".ljust(8192, b"\0"))
    pc.windows_closes(0, is_open=True, version=(2, 0))
    pc.windows_closes(1)
    # Nobody changes a file here. A start of the file service, a look at a file and an eject must leave
    # the disks as they are.
    def only_reads(w):
        assert [w.text(f"/{vol}/letter.txt") for vol in w.start()] == ["system", "data"]
        w.eject()

    stays_the_same(pc, only_reads)
    print("  a start, a look at a file and an eject change no byte", flush=True)
    found = []
    stays_the_same(pc, lambda w: found.extend(look(w)))
    assert not found, found


def unclean(pc):
    pc.windows_closes(0, is_open=True)
    pc.windows_closes(1)
    found = []
    stays_the_same(pc, lambda w: found.extend(look(w)), volumes=(0,))
    assert found == ["ntfs1"], found
    # A driver of Linux leaves an empty log, and the volume stays open for the next start.
    found.clear()
    pc.run(lambda w: found.extend(look(w)))
    assert found == ["ntfs1"], found


def cut(pc):
    for index in range(2):
        pc.windows_closes(index)
    disk = FaultDisk(pc.tmp / "data.img", pc.tmp / "cut.sock")

    def loses_power(w):
        w.start()
        assert w.takes("ntfs0") and w.takes("ntfs1")
        # A sync of the volume would remove the mark of an unclean volume.
        for number in range(200):
            vfs(w.client, "write", f"/ntfs0/number {number}", "x" * 2000)
        print(f"  the power goes with {disk.cut_power()} sectors in the memory of the disk", flush=True)

    pc.run(loses_power, disk)
    disk.close()
    mark = "DIRTY" in tool("ntfsinfo", "-m", "-f", pc.volume(0)).upper()
    print(f"  the volume has the mark of an unclean volume: {mark}", flush=True)
    if not mark:
        image = pc.volume(0)
        tool("ntfsfix", image)
        assert "DIRTY" in tool("ntfsinfo", "-m", "-f", image).upper(), "ntfsfix sets no mark"
        pc.put(0, image)
    found = []
    stays_the_same(pc, lambda w: found.extend(look(w)), volumes=(0,))
    assert "ntfs0" not in found and "ntfs0 is CutOff" in pc.log, found


def program(pc):
    """The first start has the disks of a Windows that was shut down completely."""
    notes = f"/ntfs0{HOME}/deleted"
    for index in range(2):
        pc.windows_closes(index)

    def first(w):
        w.start()
        idle = live_bytes(w.d)
        surface = start_entry(w.d, 0, saved=True)
        wait_present(w.d, surface, max_rtt_ms=5000)
        w.wait(lambda: w.text(notes), "the program does not write into its home", 30)
        w.d.post("/desktop", {"action": "close", "app": "guest", "surface_id": surface})
        wait_app_released(w.d, idle)
        w.eject()
        print("  the program starts with its home on a closed Windows disk", flush=True)

    pc.run(first)
    pc.windows_closes(0, is_open=True)

    def closed(w):
        w.start()
        panel = lambda: [c for c in w.d.controls() if c["tag"].startswith("ended:open:")]
        button = start_entry(w.d, 0, saved=True, wait=lambda: w.wait(panel, "no panel", 30))[0]
        assert button["label"] == "Open Temporary", button
        for text in ("Notes cannot open its saved files", "Windows did not close this disk."):
            assert w.says(text), (text, [c["label"] for c in w.d.controls()])
        w.d.screen("closed-home")
        w.d.press(tag=button["tag"])
        window = w.wait(lambda: w.d.get("/vm/window").get("presented") and w.d.get("/vm/window"), "the program does not open", 40)
        assert not [c for c in w.d.controls() if c["tag"].startswith("ended:")], "the panel stays"
        w.d.screen("temporary")
        w.d.post("/desktop", {"action": "close", "app": "guest", "surface_id": window["surface_id"]})
        assert w.text(notes) == "yes\n", "the home is gone"

    stays_the_same(pc, closed, volumes=(0,))


CASES = {
    "asleep": (asleep, "a sleeping Windows keeps each byte of its disks"),
    "unclean": (unclean, "a disk that Windows did not close keeps each byte, and the other one takes changes"),
    "cut": (cut, "a disk after a power cut stays open for reading"),
    "program": (program, "a program with a closed home says why and opens without its files"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ("efi", "kernel", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--app-kernel", type=Path, help="the kernel for programs, for the case program")
    parser.add_argument("--case", choices=CASES, action="append", help="run only this case")
    args = parser.parse_args()
    cases = args.case or [case for case in CASES if case != "program" or args.app_kernel]
    if "program" in cases and not args.app_kernel:
        parser.error("the case program needs --app-kernel")
    for case in cases:
        exercise, promise = CASES[case]
        with tempfile.TemporaryDirectory(prefix="cranos-ntfs-") as directory:
            exercise(Computer(Path(directory), args, case))
        print(f"PASS {promise}", flush=True)


if __name__ == "__main__":
    main()
