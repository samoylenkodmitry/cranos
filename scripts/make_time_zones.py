#!/usr/bin/env python3
"""Write the table of time zones for CranOS from the zone files of this computer.

    python3 scripts/make_time_zones.py > crates/cranos-runtime/src/time_zones.txt

One line holds a rule in the form of the POSIX variable TZ and the zones that follow it. The
last line of each zone file has this rule. It holds for the present and the future.

A line that starts with "until" names a zone that keeps another time before its rule starts.
A line that starts with "link" holds a zone and its old names.
"""
from pathlib import Path
import struct

ZONES = Path("/usr/share/zoneinfo")
# Cuba keeps its summer time in the winter of 2026. Remove the line after its last moment.
UNTIL = [(1805000400, "CDT4", "America/Havana")]


def rule(name):
    data = (ZONES / name).read_bytes()
    at = 0
    for width in (4, 8):
        assert data[at:at + 4] == b"TZif" and data[at + 4:at + 5] >= b"2", name
        isut, isstd, leap, times, types, chars = struct.unpack(">6I", data[at + 20:at + 44])
        at += 44 + times * (width + 1) + types * 6 + chars + leap * (width + 4) + isstd + isut
    return data[at:].decode().strip()


def main():
    version = (ZONES / "tzdata.zi").read_text().split("\n", 1)[0].split()[-1].split("-")[0]
    rows = (line.split("\t") for line in (ZONES / "zone.tab").read_text().splitlines())
    names = sorted(row[2] for row in rows if not row[0].startswith("#"))
    links = {}
    for line in (ZONES / "tzdata.zi").read_text().splitlines():
        if line.startswith("L "):
            _, name, old = line.split()
            name = "UTC" if name in ("Etc/UTC", "Etc/GMT") else name
            if old != name and old not in names:
                links.setdefault(name, []).append(old)
    links["UTC"] += ["Etc/UTC", "Etc/GMT"]
    rules = {}
    for name in names:
        rules.setdefault(rule(name), []).append(name)
    print(f"# tzdata {version}, written by scripts/make_time_zones.py")
    for line in UNTIL:
        print("until", *line)
    for name, old in sorted(links.items()):
        print("link", name, *old)
    print("UTC0 UTC")
    for text, zones in sorted(rules.items(), key=lambda item: item[1][0]):
        print(text, *zones)


if __name__ == "__main__":
    main()
