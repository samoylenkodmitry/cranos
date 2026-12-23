#!/usr/bin/env python3
"""Key and trim the Cargo dependency directories that CI saves."""
import hashlib
import json
import sys
import tomllib
from pathlib import Path


def main(directories):
    lock = tomllib.loads(Path("Cargo.lock").read_text())
    local = set()
    for package in lock["package"]:
        # Each key covers the entire local web-time patch.
        if "source" in package or package["name"] == "web-time":
            continue
        # Only the crates removed below may change their direct dependencies.
        # Cargo checks the enabled features of each remaining dependency.
        local.add(package["name"])
        package.pop("dependencies", None)

    if directories == ["--key"]:
        print(hashlib.sha256(json.dumps(lock, sort_keys=True).encode()).hexdigest())
        return

    for build in map(Path, directories):
        for name in sorted(local):
            entry = build / name
            if entry.is_dir():
                entry.rename(build.parent / ("local-" + name))


if __name__ == "__main__":
    main(sys.argv[1:])
