#!/usr/bin/env python3
"""Move local crates outside the Cargo build directories that CI saves."""
import sys
import tomllib
from pathlib import Path


def main(directories):
    packages = tomllib.loads(Path("Cargo.lock").read_text())["package"]
    local = {p["name"] for p in packages if "source" not in p}
    # Each cache key includes the entire local web-time patch.
    local.discard("web-time")
    for build in map(Path, directories):
        for name in sorted(local):
            entry = build / name
            if entry.is_dir():
                entry.rename(build.parent / ("local-" + name))


if __name__ == "__main__":
    main(sys.argv[1:])
