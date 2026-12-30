#!/usr/bin/env python3
"""A guest reads a packed file of NTFS to its end. The disk packs each new file."""
import argparse
from pathlib import Path
import subprocess
import tempfile

from test_late_disks import Machine, start_disk, tsc_khz

FILE_KIB = 24 << 10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", type=Path, required=True)
    parser.add_argument("--accel", default="kvm")
    parser.add_argument("--cpu", default="host")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        disk = tmp / "disk"
        with disk.open("wb") as out:
            out.truncate(96 << 20)
        subprocess.run(["mkntfs", "-F", "-Q", "-q", "-C", disk], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with Machine(args, tsc_khz(tmp), 2, tmp, start_disk(tmp, "packed_files.c"),
                     "-drive", f"file={disk},id=disk,if=none,format=raw",
                     "-device", "virtio-blk-device,drive=disk,bus=virtio-mmio-bus.0") as machine:
            used = int(machine.until(r"PACKED-DONE (\d+)", seconds=60)[1])
    print(f"a file of {FILE_KIB} KiB uses {used} KiB of the disk", flush=True)
    assert 0 < used < FILE_KIB * 3 // 4, used
    print("PASS a packed file gives its bytes to a read, a mapping, a pipe, a request to read ahead and two readers")


if __name__ == "__main__":
    main()
