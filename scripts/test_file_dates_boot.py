#!/usr/bin/env python3
"""New files and folders have the date of today.

The storage service makes a file and a folder. A Linux program makes the same in its home folder and
tells its own time. This happens again after a restart of the storage service, and with a program that
continues from its memory. The program stays closed for longer than the allowed difference, so a clock
that stood still meanwhile shows a fault. A last start with one processor covers the storage service on
the desktop core.

The host needs KVM with nested AMD SVM. The image has XCalc and Bash of the host.
"""
import argparse
import contextlib
import datetime
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from linux_guest import live_bytes, start_entry
from make_usb_image import build_image
from test_pooled_vfs_boot import (NET_CFG, SCRIPTS, build_data_disk, build_initrd, build_storage_initrd,
                                  linux_build, start_qemu, vfs, wait_app_released, wait_present, wait_storage_ready)
from test_rust_app import Desktop

ALLOWED, CLOSED = 120, 150
HOME = "/vol0/homes/dates"
# The program answers each question file with a new file, a new folder and its own time.
PROGRAM = """#!/bin/bash
cd "$HOME" && echo "$$" >>starts
{ n=0; while :; do
    if [[ -e ask-$n ]]; then
        echo text >"file-$n" && mkdir "folder-$n" && date +%s >"time-$n.new" && mv "time-$n.new" "time-$n"
        n=$((n + 1))
    fi
    sleep .2
done; } &
exec /usr/bin/xcalc -geometry 540x580+10+60
"""


def build_guest(out):
    with tempfile.TemporaryDirectory(prefix="cranos-dates-", dir=out.parent) as directory:
        temp = Path(directory)
        tree = temp / "tree"
        image = linux_build.Image(tree)
        image.base(temp)
        image.calculator()
        source = SCRIPTS / "linux_app/vfs_ro.c"
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", source, "-o", temp / "vfs_ro"], check=True)
        image.binary(temp / "vfs_ro", "vfs_ro")
        for command in ("date", "mkdir", "mv", "sleep"):
            image.binary(f"/usr/bin/{command}")
        for marker in ("cran-vfs-ro-v1", "cran-vfs-daemon-v1"):
            image.write(f"etc/{marker}", "1\n")
        image.write("apps/dates.sh", PROGRAM)
        (tree / "apps/dates.sh").chmod(0o755)
        shutil.copyfile(tree / "apps/calc.x11", tree / "apps/dates.x11")
        size = sum(p.stat().st_size for p in tree.rglob("*") if p.is_file()) + (128 << 20)
        with out.open("xb") as file:
            file.truncate(size >> 20 << 20)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-d", tree, out], check=True)


def must(reply):
    assert reply.get("ok"), reply
    return reply


def read(d, path):
    reply = vfs(d, "read", path)
    return reply["text"] if reply.get("ok") else None


class Test:
    def __init__(self, desktop):
        self.d, self.faults, self.number = desktop, [], 0
        wait_storage_ready(desktop)

    def check(self, what, seconds):
        """Compare with the clock of the host, which is also the hardware clock of CranOS."""
        off = seconds - time.time()
        date = datetime.datetime.fromtimestamp(seconds, datetime.timezone.utc)
        right = abs(off) <= ALLOWED
        print(f"  {'ok   ' if right else 'FAULT'} {what}: {date:%Y-%m-%d %H:%M:%S}, {off:+.0f} s", flush=True)
        if not right:
            self.faults.append(f"{what}: {date:%Y-%m-%d %H:%M:%S}")

    def date(self, what, path):
        self.check(what, must(vfs(self.d, "stat", path))["mtime"])

    def service(self, when):
        """The storage service makes a file and a folder."""
        self.number += 1
        path = f"/vol0/by-cranos-{self.number}"
        must(vfs(self.d, "mkdir", path))
        must(vfs(self.d, "write", f"{path}/file", "text"))
        self.date(f"{when}, folder of CranOS", path)
        self.date(f"{when}, file of CranOS", f"{path}/file")

    def ask(self, number, when):
        """The running program makes a file and a folder."""
        must(vfs(self.d, "write", f"{HOME}/ask-{number}", "now"))
        end = time.monotonic() + 30
        while not (own := read(self.d, f"{HOME}/time-{number}")):
            assert time.monotonic() < end, "the program does not answer"
            time.sleep(0.2)
        self.check(f"{when}, clock of the program", int(own))
        self.date(f"{when}, file of the program", f"{HOME}/file-{number}")
        self.date(f"{when}, folder of the program", f"{HOME}/folder-{number}")

    def restart_service(self):
        must(json.loads(self.d.client.post_json("/storage/service/stop", {}, timeout=60)[1]))
        end = time.monotonic() + 60
        while self.d.get("/storage/service")["state"] != "stopped":
            assert time.monotonic() < end, self.d.get("/storage/service")
            time.sleep(0.1)
        wait_storage_ready(self.d)


def programs(test):
    d, idle = test.d, live_bytes(test.d)
    test.service("first start")
    surface = start_entry(d, 0, saved=True)
    wait_present(d, surface, max_rtt_ms=5000)
    test.ask(0, "first start")
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": surface})
    wait_app_released(d, idle)
    assert any("dates" in kept["name"] for kept in d.get("/vm/snapshots")["snapshots"]), "no memory is kept"
    print(f"  the program is closed for {CLOSED} s", flush=True)
    time.sleep(CLOSED)
    surface = start_entry(d, 0, saved=True)
    wait_present(d, surface, max_rtt_ms=5000)
    test.ask(1, "from the memory")
    assert len(read(d, f"{HOME}/starts").split()) == 1, "the program started fresh"
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": surface})
    wait_app_released(d, idle)
    test.restart_service()
    test.service("service started again")


@contextlib.contextmanager
def machine(tmp, processors, capture):
    process, port, log = start_qemu(tmp, tmp / "esp.img", tmp / "data.img", cpus=processors)
    try:
        yield Test(Desktop(CranosClient("127.0.0.1", port), capture or tmp))
    finally:
        if capture:
            capture.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(log, capture / f"serial-{processors}.log")
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "storage-kernel"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--work", type=Path, help="folder for the temporary disks")
    args = parser.parse_args()
    faults = []
    with tempfile.TemporaryDirectory(prefix="cranos-file-dates-", dir=args.work) as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        build_guest(tmp / "dates.img")
        (tmp / "LINUX.CFG").write_text("dates dates+home=dir:/vol0/homes/dates Dates\n")
        build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
            (file, str(tmp / file)) for file in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])
        build_data_disk(tmp / "dates.img", tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel)
        for processors in (4, 1):
            print(f"{processors} processors", flush=True)
            with machine(tmp, processors, args.capture) as test:
                programs(test) if processors > 1 else test.service("one processor")
                faults += test.faults
    assert not faults, "wrong dates:\n" + "\n".join(faults)
    print("PASS new files have the date of today")


if __name__ == "__main__":
    main()
