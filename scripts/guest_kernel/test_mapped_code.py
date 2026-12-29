#!/usr/bin/env python3
"""One touch of a program or a library reads a small part of the file. Plain data keeps the window of the disk."""
import argparse
from pathlib import Path
import os
import subprocess
import tempfile

from test_late_disks import Machine, start_disk, tsc_khz

CODE_KIB, WINDOW_KIB = 512, 8192


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", type=Path, required=True)
    parser.add_argument("--accel", default="kvm")
    parser.add_argument("--cpu", default="host")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        tree, image = tmp / "tree", tmp / "image"
        tree.mkdir()
        (tree / "library").write_bytes(os.urandom(32 << 20))
        with image.open("wb") as out:
            out.truncate(64 << 20)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-d", tree, image], check=True)
        with Machine(args, tsc_khz(tmp), 2, tmp, start_disk(tmp, "mapped_code.c"),
                     "-drive", f"file={image},id=image,if=none,format=raw,readonly=on",
                     "-device", "virtio-blk-device,drive=image,bus=virtio-mmio-bus.0") as machine:
            found = machine.until(r"MAPPED-DONE (\d+) (\d+) (\d+) (\d+)")
    code, tables, data, ahead = map(int, found.groups())
    print(f"one touch read {code} KiB of code, {tables} KiB of tables, {data} KiB of data. "
          f"A plain read had {ahead} KiB ahead", flush=True)
    assert 0 < code <= CODE_KIB, code
    assert 0 < tables <= CODE_KIB, tables
    assert data == WINDOW_KIB, data
    assert ahead > WINDOW_KIB // 4, ahead
    print("PASS a program reads less around its code than around plain data")


if __name__ == "__main__":
    main()
