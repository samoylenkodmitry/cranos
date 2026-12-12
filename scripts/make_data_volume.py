#!/usr/bin/env python3
"""Create a new private file test image. Print its DATA.CFG volume ID."""
import argparse
import hashlib
from pathlib import Path
import secrets
import struct

PAGE = 4096
SIZE = PAGE + 16 * 2 * 17 * PAGE


def create(path):
    identifier = secrets.token_bytes(16)
    header = bytearray(PAGE)
    struct.pack_into("<8s16sQ", header, 0, b"CRVOL001", identifier, SIZE)
    header[-32:] = hashlib.sha256(header[:-32]).digest()
    with path.open("xb") as out:
        out.write(header)
        out.truncate(SIZE)
    return identifier.hex()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    print(create(parser.parse_args().image))
