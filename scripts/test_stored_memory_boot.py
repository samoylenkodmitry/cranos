#!/usr/bin/env python3
"""CranOS brings the stored memory of programs from the disk into the RAM after its start.

Each read of the disk takes 10 ms, and the disk works on many reads at a time. One read after the other
would need 10 s for this memory. The desktop goes on during the reads.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from make_usb_image import build_image
from saved_memory import write_store
from test_task_boot import probe

PROGRAMS = {"one/program": 128, "two/program": 390}
READ_SECONDS = 0.01
PIECE_MIB = 0.5
DONE = re.compile(r"prefetched '([^']+)' \((\d+) MiB, vcpus=1\) in (\d+) ms(?:, (\d+) requests)?[^\n]*\n")


def exercise(port, disk, log):
    client = CranosClient("127.0.0.1", port)
    longest = waited = 0
    loads = False
    end = time.monotonic() + 120
    while len(found := DONE.findall(log.read_text(errors="replace"))) < len(PROGRAMS):
        assert time.monotonic() < end, log.read_text(errors="replace")[-3000:]
        pause = json.loads(client.get("/desktop/pause", timeout=15)[0])
        # The search for the store reads some blocks one after the other. The loads come after it.
        if loads:
            longest, waited = max(longest, pause["longest_us"]), max(waited, pause["disk_us"])
        loads = "mounted vol0:/cranos/snapshots.img" in log.read_text(errors="replace")
        time.sleep(0.05)
    for name, mib, took, most in found:
        alone = int(mib) / PIECE_MIB * READ_SECONDS * 1000
        print(f"  {name}: {mib} MiB in {took} ms, {most or 1} reads at a time. One after the other: {alone:.0f} ms")
    print(f"  the longest pass {longest / 1000:.1f} ms, the longest wait for the disk {waited / 1000:.1f} ms,"
          f" at most {disk.most} reads in the disk", flush=True)
    assert [(name, int(mib)) for name, mib, *_ in found] == list(reversed(PROGRAMS.items())), found
    for name, mib, took, most in found:
        assert int(took) < int(mib) / PIECE_MIB * READ_SECONDS * 1000 / 2 and int(most) >= 4, (name, took, most)
    assert disk.most >= 4 and waited < 20_000, (disk.most, waited)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--efi", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-stored-memory-") as directory:
        tmp = Path(directory)
        (tmp / "tree/cranos").mkdir(parents=True)
        write_store(tmp / "tree/cranos/snapshots.img", PROGRAMS)
        subprocess.run(["mke2fs", "-q", "-t", "ext4", "-b", "4096", "-d", tmp / "tree", tmp / "linux.img", "800M"],
                       check=True)
        build_image(str(args.efi), str(tmp / "esp.img"), None)
        disk = FaultDisk(tmp / "linux.img", tmp / "disk", width=32)
        disk.slow = {"read": READ_SECONDS}
        try:
            probe(tmp, tmp / "esp.img", volumes=[disk.uri], cpus=4,
                  exercise=lambda port: exercise(port, disk, tmp / "serial.log"))
        finally:
            disk.close()
    print("PASS the stored memory comes with several reads at a time", flush=True)


if __name__ == "__main__":
    main()
