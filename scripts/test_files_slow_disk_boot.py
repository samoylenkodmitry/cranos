#!/usr/bin/env python3
"""Open folders, files and the settings while a disk needs a long time for each read.

The desktop must go on while the Files window waits. The window says that it reads the disk. The last click of
the person counts. A folder that the disk cannot read gives a message, and the window stays where it is.

The test uses KVM and disk images. The slow disk is a program on this machine.
"""
import argparse
from pathlib import Path
import shutil
from statistics import median
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from make_usb_image import build_image
from test_rust_app import Desktop
from test_task_boot import probe

READ_SECONDS = 0.4
LONGEST_MS = 20
WAITS = "Reading the disk..."


class Files:
    def __init__(self, port):
        self.d = Desktop(CranosClient("127.0.0.1", port), None)
        self.d.post("/desktop", dict(action="open", app="files", x=40, y=20, w=940, h=560))
        self.disk = 0

    def labels(self):
        return [c["label"] for c in self.d.controls()]

    def names(self):
        found = (c["tag"] for c in self.d.controls())
        return {tag.split(":", 2)[2] for tag in found if tag.startswith("files:item:")}

    def wait(self, check, message, timeout=60):
        end = time.monotonic() + timeout
        while not (value := check()):
            assert time.monotonic() < end, (message, self.names(), self.labels())
            time.sleep(0.1)
        return value

    def click(self, name, count=1):
        x, y = self.d.center(self.d.control(tag=f"files:item:{name}", clickable=True))
        for _ in range(count):
            self.d.post("/input", dict(type="mouse", action="click", x=x, y=y))

    def waited(self):
        """The longest wait of the desktop core for a disk in one pass since the last call, in ms."""
        return self.d.get("/desktop/pause")["disk_us"] / 1000


def settings(files, disk):
    """Open the launcher and the pages that look at all disks and at the installed images."""
    reads = 0

    def look(work):
        """Do the work and wait for the end of its reads."""
        nonlocal reads
        before = last = disk.count["read"]
        work()
        time.sleep(4 * READ_SECONDS)
        while last != (last := disk.count["read"]):
            time.sleep(4 * READ_SECONDS)
        reads += last - before
        return last - before

    def launcher():
        """Open the launcher and close it. It looks for a missing picture after the looks of the start, which end after 30 s."""
        press = lambda: files.d.press(tag="dock:launcher")
        count = look(press)
        press()
        return count

    files.waited()
    disk.slow = {"read": READ_SECONDS}
    files.wait(launcher, "the launcher did not look for the picture of a program")
    files.d.post("/desktop", dict(action="open", app="triage"))
    files.d.press(tag="settings:installer")
    files.wait(lambda: any("App Installer looks for its file" in t for t in files.labels()), "the page does not say that it looks")
    look(lambda: None)
    assert not any("package builder" in t.lower() for t in files.labels()), files.labels()
    for page in ("storage", "apps"):
        look(lambda: files.d.press(tag=f"settings:{page}"))
    disk.slow = {}
    waited = files.waited()
    print(f"  the launcher and the settings: {reads} reads. The longest wait of the desktop was {waited:.1f} ms", flush=True)
    files.d.post("/desktop", dict(action="close", app="triage"))
    return waited


def exercise(port, disk):
    files = Files(port)
    files.d.press(tag="files:place:vol0")
    files.wait(lambda: {"many", "one", "note.txt"} <= files.names(), "no Linux disk")
    results = []

    def check(name, work, done):
        """Do the work on the slow disk. The desktop core never waits for it."""
        time.sleep(1)
        files.waited()
        reads, start = disk.count["read"], time.monotonic()
        disk.slow = {"read": READ_SECONDS}
        work()
        files.wait(lambda: WAITS in files.labels(), "the window does not say that it waits")
        files.wait(done, f"{name}: no end")
        seconds, reads = time.monotonic() - start, disk.count["read"] - reads
        disk.slow = {}
        assert WAITS not in files.labels(), files.labels()
        results.append((name, files.waited()))
        print(f"  {name}: {reads} reads in {seconds:.1f} s. The longest wait of the desktop was {results[-1][1]:.1f} ms",
              flush=True)

    check("open a folder", lambda: files.click("many", 2), lambda: "file-001.txt" in files.names())
    check("go back", lambda: files.d.press(tag="files:back"), lambda: "note.txt" in files.names())
    check("show a file", lambda: files.click("note.txt"), lambda: any("walrus" in label for label in files.labels()))

    def two():
        files.click("many", 2)
        time.sleep(READ_SECONDS)
        files.click("one", 2)

    check("two folders", two, lambda: "only.txt" in files.names())
    time.sleep(3)
    assert "only.txt" in files.names(), files.names()
    results.append(("settings", settings(files, disk)))
    # A full computer can stop the emulator for some milliseconds. A wait for the disk has at least one read.
    waits = [waited for _, waited in results]
    assert median(waits) < LONGEST_MS and max(waits) < READ_SECONDS * 1000 / 4, results

    files.d.press(tag="files:back")
    files.wait(lambda: "note.txt" in files.names(), "back does not work")
    disk.fail = {"read"}
    files.click("many", 2)
    text = files.wait(lambda: next((t for t in files.labels() if "did not open" in t), None), "no message")
    assert "note.txt" in files.names(), files.names()
    print(f"  the disk refuses: {text!r}", flush=True)
    disk.fail = set()
    files.click("many", 2)
    files.wait(lambda: "file-001.txt" in files.names(), "the folder does not open after the fault")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--efi", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-files-slow-") as directory:
        tmp = Path(directory)
        (tmp / "tree/many").mkdir(parents=True)
        (tmp / "tree/one").mkdir()
        (tmp / "tree/note.txt").write_text("The walrus reads slowly.\n")
        (tmp / "tree/one/only.txt").write_text("one\n")
        # Two installed images. The settings read their files.
        (tmp / "image/apps").mkdir(parents=True)
        (tmp / "image/cran-install-names-v1").write_text("")
        (tmp / "image/apps/demo.sh").write_text("#!/bin/sh\n")
        (tmp / "tree/cranos").mkdir()
        mke2fs = ("mke2fs", "-q", "-t", "ext4", "-b", "4096", "-d")
        subprocess.run([*mke2fs, tmp / "image", tmp / "tree/cranos/demo.img", "8M"], check=True)
        shutil.copyfile(tmp / "tree/cranos/demo.img", tmp / "tree/cranos/pkgbuilder.img")
        for index in range(400):
            (tmp / f"tree/many/file-{index:03}.txt").write_text(f"{index}\n")
        # A disk of a person has blocks of 4 KiB.
        subprocess.run([*mke2fs, tmp / "tree", tmp / "linux.img", "64M"], check=True)
        # The launcher looks again for the picture of a program without an image.
        (tmp / "LINUX.CFG").write_text("demo demo Demo\ngone gone Gone\n")
        build_image(str(args.efi), str(tmp / "esp.img"), None, extra_esp_files=[("LINUX.CFG", str(tmp / "LINUX.CFG"))])
        disk = FaultDisk(tmp / "linux.img", tmp / "disk")
        probe(tmp, tmp / "esp.img", volumes=[disk.uri], exercise=lambda port: exercise(port, disk))
        disk.close()
    print("PASS the desktop goes on while a slow disk opens a folder", flush=True)


if __name__ == "__main__":
    main()
