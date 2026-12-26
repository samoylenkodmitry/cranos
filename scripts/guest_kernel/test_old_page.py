#!/usr/bin/env python3
"""A reader and a shared mapping must see the bytes accepted by the file server.

The guest holds each write until a second opener reads the old text or edits a different byte.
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
    print("PASS the open file kept the accepted bytes. Mapped edits survived a sync and reopen.")


if __name__ == "__main__":
    main()
