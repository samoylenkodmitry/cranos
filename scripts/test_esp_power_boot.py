#!/usr/bin/env python3
"""Cut the power of the boot disk between the steps of a file change.

CranOS replaces a file with a backup and adds files with long names to a folder. The disk loses its power
before command 1 of a change, then before command 2 and so on. It loses its write cache. In a second round it
keeps a random half of the cached sectors. The name must have its old contents or its new ones. The backup
must have the old contents after a change. fsck.fat checks each chain. A confirmed file must still be there.

The test uses KVM and a disk image. The disk is a program on this machine.
"""
import argparse
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import urllib.error
import urllib.parse

from cranos_ctl import CranosClient
from fault_disk import FLUSH, WRITE, FaultDisk
from make_usb_image import build_image
from test_task_boot import probe

# The firmware reads the boot loader from this folder at the next start.
FOLDER = "/esp/EFI/BOOT"
FILE, BACKUP = f"{FOLDER}/POWER.CFG", f"{FOLDER}/POWER.BAK"
# A power loss can leave clusters without a file. It can also stop between the two copies of the table. A
# torn write of a folder can leave the first parts of a name. Readers skip them.
HARMLESS = re.compile(r"fsck\.fat |Reclaimed|unused cluster|Free cluster summary|Dirty bit|differences between boot"
                      r"|Not automatically|Auto-correcting|Leaving filesystem unchanged|files, \d+/\d+ clusters|FATs differ but appear"
                      r"|^\s*$|^  ?(\d+:|\d\) |Automatically|No action)|Using first FAT"
                      r"|Orphaned long file name part|^  Auto-deleting\.$"
                      # The next name can follow such a rest. Each reader starts again at its first part.
                      r"|A new long file name starts within an old one|^  Not auto-correcting this\.$")


class StepDisk(FaultDisk):
    def __init__(self, *args):
        super().__init__(*args)
        self.arm(None, None)

    def arm(self, cut, seed):
        self.cut, self.seed, self.steps, self.powered = cut, seed, [], True

    def _serve(self, kind, offset, length, data):
        if self.powered and kind in (WRITE, FLUSH):
            if len(self.steps) + 1 == self.cut:
                self.cut_power(self.seed)
            else:
                self.steps.append("flush" if kind == FLUSH else "write")
        return super()._serve(kind, offset, length, data)


def check_image(image, tmp):
    with image.open("rb") as disk:
        disk.seek(1024 + 32)
        first, last = struct.unpack("<QQ", disk.read(16))
        disk.seek(first * 512)
        copy = tmp / "esp.copy"
        copy.write_bytes(disk.read((last - first + 1) * 512))
    done = subprocess.run(["fsck.fat", "-n", copy], capture_output=True, text=True)
    faults = [line for line in (done.stdout + done.stderr).splitlines() if not HARMLESS.search(line)]
    assert done.returncode in (0, 1) and not faults, done.stdout + done.stderr
    copy.unlink()


def run(efi, tmp):
    image = tmp / "esp.img"
    build_image(str(efi), str(image), None)
    disk = StepDisk(image, tmp / "disk")
    confirmed = {}

    def read(client, path):
        try:
            return client.get("/esp/read?path=" + urllib.parse.quote(path))[0].decode()
        except urllib.error.HTTPError as error:
            assert error.code == 404 or b"not found" in error.read(), (path, error)
            return None

    def change(client, path, text, cut, seed):
        """Return False when the change ended before the cut."""
        old, older = read(client, path), read(client, BACKUP)
        disk.arm(cut, seed)
        status, body = client.post_json("/esp/write", {"path": path, "content": text, "confirm": True})
        cut_done, steps = not disk.powered, disk.steps
        disk.last = steps
        assert (status == 200) != cut_done, (path, cut, steps, body)
        if cut_done:
            check_image(image, tmp)
        disk.arm(None, None)
        now = read(client, path)
        assert now == text or cut_done and now == old, (path, cut, steps, now and now[:20], old and old[:20])
        if path == FILE:
            backup = read(client, BACKUP)
            assert backup == old if now != old else backup in (old, older), (cut, steps, backup)
        if now:
            confirmed[path] = now
        return cut_done

    def cuts(client):
        text = lambda number, size: (f"contents {number:06d}\n" * (size // 16 + 1))[:size]
        number = 0
        assert not change(client, FILE, text(number, 5000), None, None)
        for seeded in (False, True):
            for cut in range(1, 100):
                number += 1
                if not change(client, FILE, text(number, 3000 + number * 211), cut, number if seeded else None):
                    break
            writes, flushes = disk.last.count("write"), disk.last.count("flush")
            print(f"  replaced a file {cut} times. A whole change sends {writes} writes and {flushes} flushes",
                  flush=True)
        # Seven of these names fill a cluster of the folder.
        for number in range(1, 37):
            name = f"{FOLDER}/{number:02d}-{'a long name ' * 17}.cfg"
            # Three rounds. Each cut happens with and without the rest of the cache.
            turn, cut = divmod(number - 1, 12)
            change(client, name, text(number, 600), cut + 1, number if (turn + cut) % 2 else None)
        print(f"  added {len(confirmed) - 1} files with long names", flush=True)

    def first(port):
        cuts(CranosClient("127.0.0.1", port))

    def second(port):
        client = CranosClient("127.0.0.1", port)
        for path, text in confirmed.items():
            assert read(client, path) == text, path
        print(f"  the next start found all {len(confirmed)} files", flush=True)

    for exercise in (first, second):
        disk.arm(None, None)
        probe(tmp, disk.uri, exercise=exercise)
        disk.cut_power()
        check_image(image, tmp)
    disk.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--efi", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-esp-power-") as directory:
        run(args.efi, Path(directory))
    print("PASS a power loss leaves the old or the new file on the boot partition", flush=True)
