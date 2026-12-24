#!/usr/bin/env python3
"""A closed program must continue after another system used the disk with its home.

CranOS runs beside another system on many computers. That system mounts the volume with the home for writing
at each of its starts, also when nobody opens a file of the home. The test closes a program, turns CranOS off
and starts a small Linux with the same disk. This Linux mounts the volume, does one step and unmounts it.
Then CranOS starts the program again.

look       Linux reads a file of the home. The program must continue.
beside     Linux writes a file beside the home. The program must continue.
same-size  Linux changes a file of the home. The file keeps its size and its date. The program must start fresh,
           because its memory does not know the new content. CranOS tells the person.
replace    Linux gives another file the name of the first one. The program must start fresh.
power      Linux reads a file and ends without an unmount of the ext4 volume. The change times can be old then,
           so the program must start fresh. The NTFS volume gets its unmount, so its program continues.

A run without the other system comes first. The home has 2000 files, as many as the profile of a browser, so
the times of the starts also show the price of the check. `--files 30000` is a large profile. Each start of CranOS
reads from the disk and not from the memory of the test computer. During each start a second reader asks for a
file again and again, as another program does. The desktop and this reader must not wait for the check.
--ntfs does the same with a home on an NTFS disk. It needs mkntfs.
The host needs KVM with nested AMD SVM. The image has XCalc and Bash of the host.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time

from make_usb_image import build_image
from test_file_ops_boot import WINDOWS, write_disk
from test_pooled_vfs_boot import (NET_CFG, build_initrd, build_storage_initrd, build_test_image, vfs,
                                  wait_storage_ready)
from test_shared_partition_boot import START
from test_snapshot_store_create_boot import BootRun, check_fs_clean, make_data_disk, wait_for

HERE = Path(__file__).resolve().parent
# The disk for the tests has a small NTFS volume already, so the one of this test is the second.
CATALOG = "pvfs calc_persist+home=dir:/vol0/homes/one Keeps\n"
ON_NTFS = "pvfs calc_shared2+home=dir:/ntfs1/homes/one Windows\n"
CHANGED, MAYBE = "because its files changed.", "because its files may have changed."
# The text for the person when the program starts fresh.
STEPS = [(None, None), ("look", None), ("beside", None), ("same-size", CHANGED), ("replace", CHANGED),
         ("power", MAYBE)]


# The check of 30,000 files takes longer, so a longer wait shows that somebody waited for the check.
WAIT_MS = 250


class Reader:
    """Read a file of the volume again and again. `longest` is the longest answer in milliseconds."""

    def __init__(self, desktop, path):
        self.desktop, self.path, self.longest, self.count, self.end = desktop, path, 0, 0, threading.Event()
        self.thread = threading.Thread(target=self.work)

    def work(self):
        while not self.end.wait(.005):
            began = time.monotonic()
            assert "text" in vfs(self.desktop, "read", self.path)
            self.longest = max(self.longest, (time.monotonic() - began) * 1000)
            self.count += 1

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.end.set()
        self.thread.join()


def drop_cache(file):
    """The next read of this file comes from the disk."""
    with file.open("rb") as image:
        os.fsync(image.fileno())
        os.posix_fadvise(image.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


class Computer:
    def __init__(self, tmp, args):
        self.tmp, self.args, self.boots, self.faults = tmp, args, 0, []
        self.homes = {"Keeps": "/vol0/homes/one", **({"Windows": "/ntfs1/homes/one"} if args.ntfs else {})}
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        build_test_image(tmp / "pvfs.img")
        (tmp / "LINUX.CFG").write_text(CATALOG + (ON_NTFS if args.ntfs else ""))
        self.esp = tmp / "esp.img"
        build_image(str(args.efi), str(self.esp), None, net_cfg=NET_CFG, extra_esp_files=[
            (file, str(tmp / file)) for file in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])
        self.disk = make_data_disk(tmp, "data", tmp / "pvfs.img", args, extra_free_mib=1536)
        # Each volume of the other system: the file, the first byte and the length.
        self.volumes = [(self.disk, START, self.linux_size())]
        self.windows = None
        if args.ntfs:
            part, self.windows = tmp / "windows.part", tmp / "windows.img"
            subprocess.run(["truncate", "-s", "1G", part], check=True)
            subprocess.run(["mkntfs", "-F", "-Q", "-q", part], check=True, stdout=subprocess.DEVNULL)
            write_disk(self.windows, [(part, WINDOWS)])
            self.volumes.append((self.windows, START, part.stat().st_size))
        root = tmp / "other"
        root.mkdir()
        subprocess.run(["cc", "-O2", "-static", "-Wall", "-Wextra", "-Werror", HERE / "other_system.c",
                        "-o", root / "init"], check=True)
        made = subprocess.run(["cpio", "-o", "-H", "newc"], cwd=root, input=b"init\n", capture_output=True, check=True)
        (tmp / "other.cpio").write_bytes(made.stdout)

    def linux_size(self):
        with self.disk.open("rb") as file:
            file.seek(2 * 512)
            entry = file.read(128)
        first, last = (int.from_bytes(entry[at:at + 8], "little") for at in (32, 40))
        assert first * 512 == START
        return (last + 1 - first) * 512

    def other_system(self, step):
        """Start the small Linux with the disks of this computer. It ends after its step."""
        command = ["qemu-system-x86_64", "-machine", "microvm,acpi=off", "-enable-kvm", "-cpu", "host",
                   "-m", "512", "-display", "none", "-monitor", "none", "-serial", "stdio", "-no-reboot", "-nodefaults",
                   "-kernel", self.args.storage_kernel, "-initrd", self.tmp / "other.cpio",
                   "-append", f"console=ttyS0 reboot=t panic=-1 other={step},{int(time.time())},{self.args.files}"]
        for number, (disk, first, size) in enumerate(self.volumes):
            command += ["-blockdev", f"driver=raw,node-name=v{number},offset={first},size={size},"
                        f"file.driver=file,file.filename={disk}",
                        "-device", f"virtio-blk-device,drive=v{number}"]
        done = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=1500)
        assert f"[other-system] done: {step}" in done.stdout, done.stdout[-2500:] + done.stderr[-500:]

    def cranos(self, step, use):
        """Start CranOS, use each program once and take the disks out."""
        self.boots += 1
        for disk in filter(None, (self.disk, self.windows)):
            drop_cache(disk)
        run = BootRun(self.tmp, self.esp, self.disk, f"{self.boots}-{step or 'nothing'}", self.args.capture,
                      memory_mib=8192, volumes=[self.windows] if self.windows else None)
        try:
            wait_storage_ready(run.d)
            for index, (label, home) in enumerate(self.homes.items()):
                use(run, index, label, home)
            assert run.eject().get("ok")
        finally:
            run.stop()
        check_fs_clean(self.disk)

    def use(self, run, index, label, home, what, text):
        if text == MAYBE and label == "Windows":
            text = None
        continues = text is None
        run.longest_ms()
        began, at = time.monotonic(), len(run.text())
        with Reader(run.d, f"{home}/note") as reader:
            surface, continued = run.start_app(index)
            took = time.monotonic() - began
        pause = run.longest_ms()
        starts = len(vfs(run.d, "read", f"{home}/launches.log").get("text", "").split())
        print(f"  {label}, {what}: {'continues' if continued else 'starts fresh'} in {took:.1f} s, "
              f"{starts} fresh starts, longest pause of the desktop {pause:.0f} ms, "
              f"longest of {reader.count} reads {reader.longest:.0f} ms", flush=True)
        if not reader.count or max(pause, reader.longest) > WAIT_MS:
            self.faults.append(f"{label}, {what}: the desktop or another program waited")
        if continued != continues:
            self.faults.append(f"{label}, {what}: {'continues' if continued else 'starts fresh'}")
        said = [line for line in run.text()[at:].splitlines() if "[home-mark]" in line]
        for line in said:
            print(f"    {line}", flush=True)
        if what != "first start" and not continued:
            if text and not any(text in line for line in said):
                self.faults.append(f"{label}, {what}: CranOS does not say {text!r}")
        note = vfs(run.d, "read", f"{home}/note").get("text")
        assert note in ("one", "two"), note
        run.close_app(surface)
        wait_for("memory on the disk", lambda: (s := run.snapshots())["store"]["slots"] and not s["saving"], 180, 0.2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "storage-kernel"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--files", type=int, default=2000, help="files in the home")
    parser.add_argument("--ntfs", action="store_true", help="use a home on an NTFS disk too")
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--work", type=Path, help="folder for the temporary disks")
    args = parser.parse_args()
    if args.ntfs and not shutil.which("mkntfs"):
        sys.exit("--ntfs needs mkntfs")
    with tempfile.TemporaryDirectory(prefix="cranos-other-system-", dir=args.work) as directory:
        computer = Computer(Path(directory), args)
        computer.other_system("fill")
        computer.cranos("fill", lambda *program: computer.use(*program, "first start", ""))
        for step, text in STEPS:
            if step:
                computer.other_system(step)
            what = f"after the step {step} of the other system" if step else "without another system"
            computer.cranos(step, lambda *program: computer.use(*program, what, text))
        assert not computer.faults, "\n".join(computer.faults)
    print("PASS a program continues after another system used its disk, and starts fresh after a change")


if __name__ == "__main__":
    sys.exit(main())
