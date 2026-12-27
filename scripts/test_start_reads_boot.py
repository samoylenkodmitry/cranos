#!/usr/bin/env python3
"""Start a program after each of several power-ons, and look where the data of its image comes from.

CranOS keeps a list of the parts that a start reads. It writes the list beside the image and reads these parts
ahead at the next start, see crates/cranos-runtime/src/start_reads.rs. Between two power-ons this test changes
the disk: it puts another image under the same name, it breaks the list, and it forbids new files. The program must
show its own color each time, so an old list never gives old data. The test also closes a program right after its click.
A second program reads a large file at its start. CranOS reads the image of this program without the storage service.
The test runs on Linux with KVM, nested SVM and debugfs. It needs no GPU.
"""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from linux_guest import start_entry, surfaces
from make_usb_image import build_image
from test_base_template_boot import build_multi_image_disk, wait_visible_app, write_xcalc_app
from test_close_copy_boot import wait_for
from test_linux_base_boot import COLORS, GuestImage, checkpoint
from test_pooled_vfs_boot import NET_CFG, build_initrd, build_storage_initrd, start_qemu, wait_storage_ready
from test_rust_app import Desktop

START = 2048 * 512
# The App Installer writes its images into this folder. Only the storage service reads it.
FOLDER = "/cranos/images"
IMAGE, LIST = FOLDER + "/first.img", FOLDER + "/first.img.reads"
# CranOS reads an image in this folder itself. The service still writes the list.
LARGE, LARGE_LIST, LARGE_MIB = "/cranos/large.img", "/cranos/large.img.reads", 400
READS = re.compile(r"\[start\] first picture after (\d+) ms: .*?, (\d+) reads with (\d+) KiB took (\d+) ms")
DIRECT = re.compile(r", (\d+) reads needed no desktop core \d+ ms")
AHEAD = re.compile(r"\[start\] (\d+) reads with (\d+) KiB came from the memory\. "
                   r"The start used (\d+) KiB in (\d+) parts of its image\.")


def make_image(tmp, color, name="first", mib=0):
    """An image with one program. The program paints its window with this color. It first reads a file of `mib` MiB."""
    root, path = tmp / "tree", tmp / f"{name}.img"
    image = GuestImage(root)
    image.base(tmp)
    image.calculator()
    if mib:
        (root / "usr/share").mkdir(parents=True, exist_ok=True)
        (root / "usr/share/large").write_bytes(b"\1" * (mib << 20))
    write_xcalc_app(root, name, "#%02x%02x%02x" % color, "540x580+285+60", "cat /usr/share/large > /dev/null" if mib else "")
    path.unlink(missing_ok=True)
    with path.open("wb") as out:
        out.truncate(512 + mib << 20)
    subprocess.run(["mkfs.ext4", "-q", "-F", "-d", root, path], check=True)
    shutil.rmtree(root)
    return path


class Disk:
    """The volume of CranOS while the computer is off."""

    def __init__(self, path, tmp):
        self.name, self.tmp = f"{path}?offset={START}", tmp

    def run(self, *commands):
        script = "".join(f"{command}\n" for command in commands)
        done = subprocess.run(["debugfs", "-w", "-f", "-", self.name], input=script, text=True, check=True,
                              capture_output=True)
        return done.stdout + done.stderr

    def list(self, path=LIST):
        out = self.tmp / "list"
        out.unlink(missing_ok=True)
        self.run(f"dump {path} {out}")
        return out.read_text() if out.exists() else None

    def files(self):
        return sorted(line.split("/")[5] for line in self.run(f"ls -p {FOLDER}").splitlines() if line.startswith("/"))

    def forbid_changes(self):
        """Linux makes no new file in a folder with this flag."""
        flags = int(re.search(r"Flags: (0x[0-9a-f]+)", self.run(f"stat {FOLDER}"))[1], 16)
        self.run(f"set_inode_field {FOLDER} flags {flags | 0x10:#x}")

    def put(self, source, target):
        self.run(f"rm {target}", f"write {source} {target}")
        assert "Type: regular" in self.run(f"stat {target}"), target


class Computer:
    """One power-on."""

    def __init__(self, tmp, capture, name):
        self.log_copy = capture / f"{name}.log"
        self.proc, port, self.log = start_qemu(tmp, tmp / "esp.img", tmp / "data.img", cpus=8, memory_mib=16384)
        self.desktop = Desktop(CranosClient("127.0.0.1", port), capture)

    def __enter__(self):
        wait_storage_ready(self.desktop)
        wait_for("stored Linux", lambda: checkpoint(self.desktop), 90)
        return self

    def __exit__(self, kind, *_):
        try:
            if kind is None:
                self.desktop.post("/poweroff", {})
                self.proc.wait(timeout=40)
        finally:
            if self.proc.poll() is None:
                self.proc.terminate()
                self.proc.wait(timeout=20)
            shutil.copyfile(self.log, self.log_copy)

    def surfaces(self):
        return surfaces(self.desktop.get("/vm/window"))

    def end(self, surface):
        self.desktop.post("/desktop", dict(action="quit", app="guest", surface_id=surface))
        wait_for("end of the program", lambda: surface not in self.surfaces(), 30)
        for copy in self.desktop.get("/vm/snapshots")["snapshots"]:
            if copy["name"].startswith("app:"):
                self.desktop.client.delete("/vm/snapshots", {"name": copy["name"]})

    def start(self, color, entry=0):
        """Starts the program and returns its reads, the ones from the memory, and the KiB of the start."""
        offset, began = self.log.stat().st_size, time.monotonic()
        surface = start_entry(self.desktop, entry)
        wait_visible_app(self.desktop, surface, color, "program", t0=began, max_rtt_ms=3000, timeout_s=60)
        text = lambda: self.log.read_bytes()[offset:].decode(errors="replace")
        ahead = wait_for("record of the reads", lambda: AHEAD.search(text()), 20)
        reads = READS.search(text())
        direct = DIRECT.search(text())
        for line in (reads[0], ahead[0], direct[0]):
            print(f"  {line}", flush=True)
        self.end(surface)
        # The record ends with the first picture, and the other count goes on for a second.
        assert int(direct[1]) <= int(ahead[1]), "CranOS counted a read twice"
        self.direct = int(direct[1]) / int(reads[2])
        return int(reads[2]), int(ahead[1]), int(ahead[3])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-start-reads-") as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        (tmp / "LINUX.CFG").write_text("first first+vcpus=6 Calculator\nlarge large+vcpus=6 Large\n")
        build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
            (name, str(tmp / name)) for name in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])
        image, large = make_image(tmp, COLORS[0]), make_image(tmp, COLORS[1], "large", LARGE_MIB)
        store = tmp / "snapshots.img"
        with store.open("wb") as out:
            for _ in range(1024):
                out.write(b"\1" * (1 << 20))
        build_multi_image_disk([image, large, store], tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel)
        shutil.rmtree(tmp / "root")
        disk = Disk(tmp / "data.img", tmp)
        disk.run(f"mkdir {FOLDER}", f"ln /cranos/first.img {IMAGE}", "unlink /cranos/first.img")
        assert disk.list() is None

        with Computer(tmp, args.capture, "1-no-list") as computer:
            reads, ahead, _ = computer.start(COLORS[0])
            assert reads and not ahead, (reads, ahead)
            reads, ahead, used = computer.start(COLORS[1], 1)
            assert reads and not ahead and used >= LARGE_MIB << 10, (reads, ahead, used)
        first = disk.list()
        assert first and first.startswith("cranos start reads 1\nprogram "), first
        assert (disk.list(LARGE_LIST) or "").startswith("cranos start reads 1\nprogram "), "no list for the large program"
        print("PASS the first start leaves a list beside the image", flush=True)

        with Computer(tmp, args.capture, "2-list") as computer:
            reads, ahead, _ = computer.start(COLORS[0])
            assert ahead >= reads * 3 // 4, (reads, ahead)
            assert computer.direct > 0.5, f"too many reads waited for the desktop core: {computer.direct:.2f}"
            print("PASS the first start after a power-on finds its data in the memory", flush=True)
            reads, ahead, used = computer.start(COLORS[1], 1)
            assert ahead >= reads * 3 // 4 and used >= LARGE_MIB << 10, (reads, ahead, used)
            # This program reads as fast as the disk, so many of its pieces are still on their way.
            assert computer.direct, "each read waited for the desktop core"
            print("PASS a large program finds its data in the memory, and CranOS reads its image itself", flush=True)
            for _ in range(3):
                computer.end(start_entry(computer.desktop, 0))
            _, ahead, _ = computer.start(COLORS[0])
            assert ahead, "a start after an early end has no data in the memory"
            print("PASS the end of a program right after its click changes nothing for the next start", flush=True)
        assert disk.files() == [".", "..", "first.img", "first.img.reads"], disk.files()

        # The two images differ only in the script of the program, so its place in the list stays the same.
        disk.put(make_image(tmp, COLORS[1]), IMAGE)
        with Computer(tmp, args.capture, "3-other-image") as computer:
            computer.start(COLORS[1])
        print("PASS an old list never gives the data of an old image", flush=True)

        for number, broken in enumerate((b"", b"\xff\x00 no text", b"cranos start reads 1\nprogram 1\n0 fffffffffffffff0\n")):
            (tmp / "broken").write_bytes(broken)
            disk.put(tmp / "broken", LIST)
            with Computer(tmp, args.capture, f"4-broken-{number}") as computer:
                reads, ahead, _ = computer.start(COLORS[1])
                assert reads and not ahead, (reads, ahead)
            assert disk.list().startswith("cranos start reads 1\nprogram "), "no new list replaced the broken one"
        print("PASS a start repairs a broken list", flush=True)

        disk.run(f"rm {LIST}")
        disk.forbid_changes()
        with Computer(tmp, args.capture, "5-no-new-files") as computer:
            for start in range(2):
                reads, ahead, _ = computer.start(COLORS[1])
                assert ahead >= reads * 3 // 4 if start else not ahead, (reads, ahead)
            assert "the list of the parts is not on the disk" in computer.log.read_text(errors="replace")
        assert disk.files() == [".", "..", "first.img"], disk.files()
        print("PASS a program starts without a place for its list, and the memory keeps the list", flush=True)


if __name__ == "__main__":
    main()
