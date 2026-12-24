#!/usr/bin/env python3
"""Cut the power while a Linux guest saves a file in its home.

The guest replaces one file again and again: it writes a new file, calls fsync, renames the file and
calls fsync for the folder. Save n starts after the end of save n-1. A disk that received data of
save n therefore proves that the guest got the confirmation of save n-1.

Each round cuts the power at a later request of one save. The disk drops its write cache. In every
second round it keeps a random half of the cached sectors. Then e2fsck checks the filesystem. The next
start of the guest compares the file. It must be whole, and it must not be older than the last
confirmed save.

own     the home is a volume on its own disk
folder  the home is a folder on the disk with the guest image, behind the storage guest

The test needs the same machine as test_home_faults_boot.py. It uses disk images only.
"""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from fault_disk import FLUSH, WRITE, FaultDisk
from make_guest_volume import HEADER as VOLUME_HEADER
from test_home_faults_boot import HEADER, MIB, Test, build_disks
from test_task_boot import probe

SIZE = 14 * 8192
PROGRAM = HEADER + rf"""
n=0
if [ -e state ]; then
  last=$(head -c 13 state)
  yes "$last" | head -c {SIZE} | cmp state - || report "the file is not whole"
  n=$((10#${{last#save-}}))
fi
while :; do
  n=$((n+1)); printf -v text save-%08d $n
  yes "$text" | head -c {SIZE} > new && sync new && mv new state && sync . || report "save $n failed"
done
"""
COMMANDS = ("cmp", "head", "mv", "sync", "tr", "yes")


class SaveDisk(FaultDisk):
    """Knows the saves in the written data and cuts the power at one request of a save."""

    def __init__(self, image, endpoint):
        super().__init__(image, endpoint)
        self.start(None, None)

    def start(self, cut_at, seed):
        self.cut_at, self.seed, self.lost = cut_at, seed, None
        self.saves, self.requests, self.stage = [], 0, []
        self.powered = True

    def _serve(self, kind, offset, length, data):
        if self.powered and kind in (WRITE, FLUSH):
            found = None
            for at in range(0, len(data), 4096):
                if found := re.search(rb"save-(\d{8})\n", data[at:at + 64]):
                    break
            if found and (save := int(found[1])) not in self.saves:
                self.saves.append(save)
                self.requests, self.stage = 0, []
            if self.saves:
                self.requests += 1
                self.stage.append("flush" if kind == FLUSH else "data" if found else "journal")
                # The first saves of a guest also contain the end of its start.
                if self.cut_at is not None and len(self.saves) > 3 and self.requests >= self.cut_at:
                    self.lost = self.cut_power(self.seed)
        return super()._serve(kind, offset, length, data)


def check_filesystem(image, offset):
    # e2fsck forgets an offset after the journal, so the copy starts with the filesystem.
    copy = image.with_suffix(".copy")
    with image.open("rb") as source, copy.open("wb") as target:
        source.seek(offset)
        shutil.copyfileobj(source, target, MIB)
    # The first run repeats the journal. The second run must find no error.
    for flags, allowed in (("-fp", (0, 1)), ("-fn", (0,))):
        done = subprocess.run(["e2fsck", flags, copy], capture_output=True, text=True)
        assert done.returncode in allowed, (flags, done.stdout, done.stderr)
    copy.unlink()


def run(case, args, tmp):
    own = case == "own"
    build_disks(args, tmp, PROGRAM, COMMANDS, own)
    image = tmp / ("home.img" if own else "data.img")
    disk = SaveDisk(image, tmp / "disk")
    devices = ["-drive", f"id=saves,if=none,format=raw,file={disk.uri}", "-device", "nvme,drive=saves,serial=SAVES"]
    newest = 0
    for stage in range(args.stages + 1):
        last = stage == args.stages
        disk.start(None if last else stage + 1, stage if stage % 2 else None)

        def exercise(port):
            test = Test(CranosClient("127.0.0.1", port), None, folder / "serial.log", disk)
            test.post("/vr/desktop/grant", {})
            if not own:
                test.storage("start")
            test.start()
            end = time.monotonic() + 60
            while disk.powered and not (last and len(disk.saves) > 3):
                assert not test.reports(), test.reports()
                assert time.monotonic() < end, f"the guest saved {len(disk.saves)} files"
                time.sleep(0.01)

        folder = tmp / f"stage{stage}"
        folder.mkdir()
        try:
            probe(folder, tmp / "esp.img", model_disk=tmp / "data.img" if own else None,
                  extra_devices=devices, exercise=exercise, memory_mib=8192, cpus=8)
        finally:
            shutil.copyfile(folder / "serial.log", args.capture / f"{case}-{stage}.log")
        # The guest wrote the save after the one in the file.
        found = disk.saves[0] - 1
        if stage:
            print(f"    found save {found}, the last confirmed save is {newest - 1}", flush=True)
            assert newest - 1 <= found <= newest, "a confirmed save is lost"
        newest = disk.saves[-1]
        if not last:
            print(f"  cut in save {newest} at request {stage + 1} ({disk.stage[-1]}), lost {disk.lost} sectors"
                  f"{', kept a random half' if stage % 2 else ''}", flush=True)
            check_filesystem(image, VOLUME_HEADER if own else MIB)
    disk.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--case", choices=("own", "folder"), action="append", help="run only this case")
    parser.add_argument("--stages", type=int, default=12, help="the number of cuts")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    for case in args.case or ("own", "folder"):
        print("case", case, flush=True)
        with tempfile.TemporaryDirectory(prefix="cranos-power-") as directory:
            run(case, args, Path(directory))
        print("PASS", case, flush=True)
