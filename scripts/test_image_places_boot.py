#!/usr/bin/env python3
"""CranOS reads the image of a program itself while the storage service has the volume.

The App Installer writes its images into cranos/images. The storage service tells the places of such an image on the
disk, and it refuses each change of the file while a program runs. test_image_places.c reads a file of its image again
and again and compares each block. Two parts of the image have no data: one is a hole, and one has blocks on the disk
that nobody wrote. All free blocks of the disk hold other bytes, so a read of a wrong block never looks right.

Two programs share the image. The test ends the storage service under them, and they must go on without it. It tries to
change the image while a program reads it and after the last program ended. The next power-on starts the first program
with the list of its reads. The test also starts the program with a service that knows no such places: --old-storage is
a STORAGE.CPO of an older CranOS. An update can also leave an older CranOS with the new service: --old-efi. The test
runs on Linux with KVM, nested SVM and debugfs. It needs no GPU.
"""
import argparse
from collections import Counter
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import time

from linux_guest import start_entry, surfaces
from test_linux_base_boot import checkpoint
from test_pooled_vfs_boot import (
    NET_CFG, SCRIPTS, CranosClient, Desktop, build_data_disk, build_image, build_initrd, build_storage_initrd,
    linux_build, start_qemu, vfs, wait_storage_ready,
)

START, BLOCK = 2048 * 512, 4096
FOLDER, NUMBERS = "/cranos/images", "/usr/share/numbers"
IMAGE = f"/vol0{FOLDER}/first.img"
BLOCKS = 64 << 8
# The first block and the number of blocks in the file of the program.
HOLE, EMPTY = (4096, 2048), (9001, 3000)
CATALOG = "first first First\nfirst second Second\n"
ITSELF = f"[start] CranOS reads {IMAGE} itself"
SERVICE = f"[start] the storage service reads {IMAGE}"
BUSY = "-16"
# The red part of the color of each program, and the blue part before and after a fault.
RED, GOOD, BROKEN = {"First": 0x40, "Second": 0xc0}, 0x5a, 0xa5


def wait(what, seconds, ready):
    deadline = time.monotonic() + seconds
    while not (found := ready()):
        assert time.monotonic() < deadline, f"no {what}"
        time.sleep(0.1)
    return found


def debugfs(target, *commands):
    done = subprocess.run(["debugfs", "-w", "-f", "-", target], input="".join(f"{c}\n" for c in commands), text=True,
                          check=True, capture_output=True)
    return done.stdout


def places(target, file, first, count):
    """The blocks of the file system that hold these blocks of the file."""
    out = debugfs(target, *(f"bmap {file} {block}" for block in range(first, first + count)))
    found = [int(line.split()[0]) for line in out.splitlines() if line[:1].isdigit()]
    assert len(found) == count and all(found), (len(found), out[:300])
    return found


def runs(blocks):
    """The first and the last block of each part without a gap."""
    found = []
    for block in blocks:
        if found and found[-1][1] + 1 == block:
            found[-1][1] = block
        else:
            found.append([block, block])
    return found


def make_image(tmp):
    """Return the image and the parts of it that get blocks without data."""
    tree, path = tmp / "tree", tmp / "first.img"
    image = linux_build.Image(tree)
    image.base(tmp)
    image.calculator()
    subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", SCRIPTS / "test_image_places.c", "-o", tmp / "places",
                    "-lX11"], check=True)
    image.binary(tmp / "places", "places")
    for name in ("first", "second"):
        ranges = " ".join(str(number) for part in (HOLE, EMPTY) for number in part)
        image.write(f"apps/{name}.sh", f"#!/bin/bash\nexec /mnt/places {RED[name.title()]} {NUMBERS} {ranges}\n")
        (tree / f"apps/{name}.sh").chmod(0o755)
        shutil.copyfile(tree / "apps/calc.x11", tree / f"apps/{name}.x11")
    (tree / "usr/share").mkdir(parents=True, exist_ok=True)
    with (tree / NUMBERS[1:]).open("wb") as out:
        for block in range(BLOCKS):
            out.write(struct.pack("<I", block) * (BLOCK // 4))
    size = sum(p.stat().st_size for p in tree.rglob("*") if p.is_file()) + (128 << 20)
    with path.open("xb") as out:
        out.truncate(size >> 20 << 20)
    subprocess.run(["mkfs.ext4", "-q", "-F", "-b", str(BLOCK), "-d", tree, path], check=True)
    shutil.rmtree(tree)
    empty = runs(places(path, NUMBERS, *EMPTY))
    for first, last in runs(places(path, NUMBERS, *HOLE)) + empty:
        subprocess.run(["fallocate", "-p", "-o", str(first * BLOCK), "-l", str((last - first + 1) * BLOCK), path],
                       check=True)
    return path, empty


def fill_free_blocks(disk):
    volume = f"{disk}?offset={START}"
    state = debugfs(volume, "stats")
    assert re.search(r"^Block size:\s+4096$", state, re.M), state[:2000]
    count = re.search(r"^Free blocks:\s+(\d+)$", state, re.M)[1]
    free = [int(block) for block in re.search(r"Free blocks found: ([\d ]+)", debugfs(volume, f"ffb {count}"))[1].split()]
    with disk.open("r+b") as file:
        for first, last in runs(free):
            file.seek(START + first * BLOCK)
            for _ in range(first, last + 1):
                file.write(b"\xee" * BLOCK)


def make_disk(tmp, args):
    image, empty = make_image(tmp)
    disk, store = tmp / "data.img", tmp / "store"
    with store.open("wb") as out:
        for _ in range(1024):
            out.write(b"\1" * (1 << 20))
    build_data_disk(image, disk, tmp / "root", args.app_kernel, args.storage_kernel, store=store)
    store.unlink()
    shutil.rmtree(tmp / "root")
    fill_free_blocks(disk)
    volume = f"{disk}?offset={START}"
    debugfs(volume, f"mkdir {FOLDER}", f"ln /cranos/first.img {FOLDER}/first.img", "unlink /cranos/first.img",
            *(f"fallocate {FOLDER}/first.img {first} {last}" for first, last in empty))
    # Each block without data must hold other bytes on the disk.
    [place] = places(volume, f"{FOLDER}/first.img", empty[0][0], 1)
    with disk.open("rb") as file:
        file.seek(START + place * BLOCK)
        assert file.read(BLOCK) == b"\xee" * BLOCK, place
    parts = subprocess.run(["debugfs", "-R", f"ex {FOLDER}/first.img", volume], check=True, capture_output=True,
                           text=True).stdout
    assert "Uninit" in parts, parts
    print(f"  the image has {len(parts.splitlines()) - 1} parts on the disk", flush=True)
    return disk


class Computer:
    """One power-on."""

    def __init__(self, tmp, args, name, storage="STORAGE.CPO", efi=None):
        esp = tmp / f"esp-{name}.img"
        shutil.copyfile(tmp / storage, tmp / "esp-storage")
        build_image(str(efi or args.efi), str(esp), None, net_cfg=NET_CFG, extra_esp_files=[
            ("LINUX.CFG", str(tmp / "LINUX.CFG")), ("CRANOSBL.CPO", str(tmp / "CRANOSBL.CPO")),
            ("STORAGE.CPO", str(tmp / "esp-storage"))])
        self.saved = args.capture / f"{name}.log"
        self.proc, port, self.log = start_qemu(tmp, esp, tmp / "data.img", cpus=8, memory_mib=12288)
        self.d = Desktop(CranosClient("127.0.0.1", port), args.capture)

    def __enter__(self):
        wait_storage_ready(self.d)
        wait("stored Linux", 90, lambda: checkpoint(self.d))
        return self

    def __exit__(self, kind, *_):
        try:
            if kind is None:
                self.d.post("/poweroff", {})
                self.proc.wait(timeout=40)
        finally:
            if self.proc.poll() is None:
                self.proc.terminate()
                self.proc.wait(timeout=20)
            shutil.copyfile(self.log, self.saved)

    def count(self, text):
        return self.log.read_text(errors="replace").count(text)

    def color(self, name):
        """The number in the color of the window. It changes after each complete read of the file."""
        bmp = self.d.client.get("/screen.bmp?scale=4")[0]
        offset, = struct.unpack_from("<I", bmp, 10)
        width, height = struct.unpack_from("<ii", bmp, 18)
        stride, found, broken = (width * 3 + 3) // 4 * 4, Counter(), Counter()
        for row in range(0, abs(height), 4):
            for at in range(offset + row * stride, offset + row * stride + width * 3 - 11, 12):
                blue, green, red = bmp[at:at + 3]
                if abs(red - RED[name]) < 4 and abs(green % 16 - 8) < 4:
                    if abs(blue - GOOD) < 4:
                        found[green // 16] += 1
                    elif abs(blue - BROKEN) < 4:
                        broken[green // 16] += 1
        if max(broken.values(), default=0) > 400:
            self.d.screen(f"{name}-fault")
            raise AssertionError(f"{name} read wrong bytes, see the picture")
        return max(found, key=found.get) if max(found.values(), default=0) > 100 else None

    def goes_on(self, name, seconds=60):
        seen = []

        def look():
            color = self.color(name)
            if color is not None and color not in seen[-1:]:
                seen.append(color)
            return len(seen) > 3

        wait(f"new reads of {name}", seconds, look)

    def end(self, surface):
        # Only the program in front takes the request.
        self.d.post("/desktop", {"action": "focus", "app": "guest", "surface_id": surface})
        wait("the program in front", 10, lambda: self.d.get("/vm/window").get("surface_id") == surface)
        self.d.post("/desktop", {"action": "quit", "app": "guest", "surface_id": surface})
        wait("end of the program", 30, lambda: surface not in surfaces(self.d.get("/vm/window")))
        for copy in self.d.get("/vm/snapshots")["snapshots"]:
            if copy["name"].startswith("app:"):
                self.d.client.delete("/vm/snapshots", {"name": copy["name"]})

    def refuses(self, action, path=IMAGE, **more):
        reply = self.d.post("/storage/vfs", {"action": action, "path": path, **more})
        assert not reply["ok"] and BUSY in reply["error"], (action, reply)


def share(run):
    first = start_entry(run.d, 0)
    run.goes_on("First")
    assert run.count(ITSELF) == 1 and not run.count(SERVICE), "the service reads the image"
    second = start_entry(run.d, 1)
    run.goes_on("Second")
    assert run.count(ITSELF) == 2 and not run.count(SERVICE), "the service reads the image for the second program"
    print("PASS two programs read one image past the storage service, and holes read as zeros", flush=True)

    size = vfs(run.d, "stat", IMAGE)
    assert size["ok"], size
    refused = [("unlink", {}), ("write", {"text": "new"}), ("rename", {"dst": "/vol0/cranos/images/other.img"})]
    for action, more in refused:
        run.refuses(action, **more)
    run.refuses("rename", FOLDER.replace("/cranos", "/vol0/cranos", 1), dst="/vol0/cranos/old")
    assert vfs(run.d, "write", "/vol0/cranos/images/new.img", "an image")["ok"]
    run.refuses("rename", "/vol0/cranos/images/new.img", dst=IMAGE)
    run.end(first)
    run.refuses("unlink")
    run.goes_on("Second")
    print("PASS nobody changes the image while the last program reads it", flush=True)

    for stop in range(3):
        reply = run.d.post("/storage/service/stop", {})
        assert reply["ok"], reply
        wait("end of the storage service", 60, lambda: run.d.get("/storage/service")["state"] == "stopped")
        run.goes_on("Second")
        wait_storage_ready(run.d)
        run.refuses("unlink")
        run.goes_on("Second")
    assert not run.count("does not protect") and not run.count(SERVICE)
    print("PASS the program reads on without the storage service, and the next service protects the image", flush=True)
    run.end(second)
    kept = "/vol0/cranos/images/kept.img"
    reply = run.d.post("/storage/vfs", {"action": "rename", "path": IMAGE, "dst": kept})
    assert reply["ok"], reply
    reply = run.d.post("/storage/vfs", {"action": "rename", "path": kept, "dst": IMAGE})
    assert reply["ok"], reply
    print("PASS the image is free again after the last program", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--old-storage", type=Path)
    parser.add_argument("--old-efi", type=Path)
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-image-places-") as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        (tmp / "LINUX.CFG").write_text(CATALOG)
        make_disk(tmp, args)
        with Computer(tmp, args, "1-share") as run:
            share(run)
        with Computer(tmp, args, "2-list") as run:
            surface = start_entry(run.d, 0)
            run.goes_on("First")
            assert run.count(ITSELF) == 1
            found = re.search(r"\[start\] (\d+) reads with \d+ KiB came from the memory", run.log.read_text(errors="replace"))
            assert found and int(found[1]), "the start used no list"
            run.end(surface)
        print("PASS a start with the list of its reads gets the same bytes", flush=True)
        if args.old_storage:
            shutil.copyfile(args.old_storage, tmp / "OLD.CPO")
            with Computer(tmp, args, "3-old", "OLD.CPO") as run:
                surface = start_entry(run.d, 0)
                run.goes_on("First")
                assert run.count(SERVICE) == 1 and not run.count(ITSELF)
                run.end(surface)
            print("PASS an older storage service reads the image for the program", flush=True)
        if args.old_efi:
            with Computer(tmp, args, "4-old-efi", efi=args.old_efi) as run:
                surface = start_entry(run.d, 0)
                run.goes_on("First")
                assert not run.count("[start] CranOS reads")
                run.end(surface)
            print("PASS an older CranOS starts the program with the new storage service", flush=True)


if __name__ == "__main__":
    main()
