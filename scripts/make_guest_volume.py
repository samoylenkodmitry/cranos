#!/usr/bin/env python3
"""Create a new private ext4 block volume in a regular file."""
import argparse
import os
from pathlib import Path
import secrets
import struct
import subprocess


def create(path, mib):
    if not 64 <= mib <= 65536:
        raise ValueError("volume size must be 64 to 65536 MiB")
    disk_id = secrets.token_bytes(16)
    size = mib << 20
    # Exclusive creation prevents overwriting existing images and device nodes.
    with path.open("xb") as f:
        os.fchmod(f.fileno(), 0o600)
        f.truncate(4096 + size)
        f.write(struct.pack("<8s16sQ", b"CRANVOL1", disk_id, size))
    subprocess.run(["mkfs.ext4", "-q", "-F", "-b", "4096", "-m", "0", "-E",
                    "offset=4096,lazy_itable_init=0,lazy_journal_init=0",
                    str(path), str(size // 4096)], check=True)
    return disk_id.hex()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--mib", type=int, default=1024)
    args = parser.parse_args()
    print("+home=" + create(args.file, args.mib))
