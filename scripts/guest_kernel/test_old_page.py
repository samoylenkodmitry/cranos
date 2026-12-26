#!/usr/bin/env python3
"""A program that follows a file sees each write, also when another program opens the file at that moment.

The guest is its own file server. It holds a write until the other program has read the old text.
"""
import argparse
from pathlib import Path
import tempfile

from test_late_disks import Machine, start_disk, tsc_khz


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", type=Path, required=True)
    parser.add_argument("--accel", default="kvm")
    parser.add_argument("--cpu", default="host")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        with Machine(args, tsc_khz(tmp), 2, tmp, start_disk(tmp, "old_page.c")) as machine:
            machine.until("OLD-PAGE-DONE")
    print("PASS an append and a change were in the open file of a second program")


if __name__ == "__main__":
    main()
