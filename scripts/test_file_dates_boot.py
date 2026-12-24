#!/usr/bin/env python3
"""New files and folders have the date of today.

The storage service makes a file and a folder. A Linux program makes the same in its home folder and
tells its own time. This happens again after a restart of the storage service, and with a program that
continues from its memory. The program stays closed for longer than the allowed difference, so a clock
that stood still meanwhile shows a fault.

With --clock-off the hardware clock is wrong by this number of seconds. A time server on the host
answers after the first program started. Files of the storage service, the running program, a program
from its memory and a program that starts now then have the right time. The hardware clock stays as it is. With --web an
address on the internet shows that the check of certificates uses this time too.

The host needs KVM with nested AMD SVM. The image has XCalc and Bash of the host.
"""
import argparse
import datetime
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from urllib.error import HTTPError
from urllib.parse import quote

from cranos_ctl import CranosClient
from linux_guest import live_bytes, start_entry
from make_usb_image import build_image
from test_pooled_vfs_boot import (NET_CFG, SCRIPTS, build_data_disk, build_initrd, build_storage_initrd,
                                  linux_build, start_qemu, vfs, wait_app_released, wait_present, wait_storage_ready)
from test_rust_app import Desktop
from test_sntp_boot import TimeServer, hardware_clock

ALLOWED, EXACT, CLOSED = 120, 3, 150
HOME = "/vol0/homes/{}"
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
        # A list with the same program twice does not count.
        for name in ("dates", "late"):
            image.write(f"apps/{name}.sh", PROGRAM)
            (tree / f"apps/{name}.sh").chmod(0o755)
            shutil.copyfile(tree / "apps/calc.x11", tree / f"apps/{name}.x11")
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
    def __init__(self, desktop, clock_off=0):
        self.d, self.faults, self.number, self.clock_off = desktop, [], 0, clock_off
        self.corrected = False
        wait_storage_ready(desktop)

    def check(self, what, seconds, allowed=ALLOWED):
        """Compare with the clock of the host. The clock of CranOS can still be wrong."""
        off = seconds - time.time() - self.clock_off
        date = datetime.datetime.fromtimestamp(seconds, datetime.timezone.utc)
        right = abs(off) <= allowed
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

    def ask(self, number, when, name="dates"):
        """The running program makes a file and a folder."""
        home = HOME.format(name)
        must(vfs(self.d, "write", f"{home}/ask-{number}", "now"))
        end = time.monotonic() + 30
        while not (own := read(self.d, f"{home}/time-{number}")):
            assert time.monotonic() < end, "the program does not answer"
            time.sleep(0.2)
        # A time server corrects also the small error of a clock in a program.
        self.check(f"{when}, clock of the program", int(own), EXACT if self.corrected else ALLOWED)
        self.date(f"{when}, file of the program", f"{home}/file-{number}")
        self.date(f"{when}, folder of the program", f"{home}/folder-{number}")

    def restart_service(self):
        must(json.loads(self.d.client.post_json("/storage/service/stop", {}, timeout=60)[1]))
        end = time.monotonic() + 60
        while self.d.get("/storage/service")["state"] != "stopped":
            assert time.monotonic() < end, self.d.get("/storage/service")
            time.sleep(0.1)
        wait_storage_ready(self.d)

    def web(self, address, works):
        try:
            reply = json.loads(self.d.client.get(f"/search/fetch?url={quote(address, safe='')}", timeout=60)[0])
        except HTTPError as error:
            reply = {"ok": False, "error": error.read().decode(errors="replace")}
        print(f"  {address}: {str(reply)[:200]}", flush=True)
        assert bool(reply.get("ok")) == works, reply

    def answer(self, server, address):
        """The time servers answer now."""
        clock = self.d.get("/time")
        assert not clock["synced"] and server.asked, (clock, server.asked)
        self.check("clock of the desktop before the answer", clock["unix"])
        if address:
            self.web(address, False)
        server.off, hardware, self.clock_off, self.corrected = 0, self.clock_off, 0, True
        end = time.monotonic() + 90
        while not (clock := self.d.get("/time"))["synced"]:
            assert time.monotonic() < end, clock
            # The service works all the time. Its next new file must have the new time.
            must(vfs(self.d, "stat", "/vol0"))
            time.sleep(0.1)
        self.check("clock of the desktop after the answer", clock["unix"])
        assert abs(clock["rtc_unix"] - time.time() - hardware) < ALLOWED, clock
        self.service("after the answer")
        if address:
            self.web(address, True)


def programs(test, server=None, address=None):
    d, idle = test.d, live_bytes(test.d)
    test.service("first start")
    surface = start_entry(d, 0, saved=True)
    wait_present(d, surface, max_rtt_ms=5000)
    test.ask(0, "first start")
    if server:
        test.answer(server, address)
        time.sleep(3)
        test.ask(1, "the program runs since before the answer")
        late = start_entry(d, 1, saved=True)
        wait_present(d, late, max_rtt_ms=5000)
        test.ask(0, "start after the answer", "late")
        d.post("/desktop", {"action": "close", "app": "guest", "surface_id": late})
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": surface})
    wait_app_released(d, idle)
    assert any("dates" in kept["name"] for kept in d.get("/vm/snapshots")["snapshots"]), "no memory is kept"
    if not server:
        print(f"  the program is closed for {CLOSED} s", flush=True)
        time.sleep(CLOSED)
    surface = start_entry(d, 0, saved=True)
    wait_present(d, surface, max_rtt_ms=5000)
    test.ask(2 if server else 1, "from the memory")
    assert len(read(d, f"{HOME.format('dates')}/starts").split()) == 1, "the program started fresh"
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": surface})
    wait_app_released(d, idle)
    test.restart_service()
    test.service("service started again")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "storage-kernel"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--work", type=Path, help="folder for the temporary disks")
    parser.add_argument("--clock-off", type=int, default=0, help="error of the hardware clock in seconds")
    parser.add_argument("--web", help="address on the internet for the check of certificates")
    args = parser.parse_args()
    server, network, more = None, NET_CFG, ()
    if args.clock_off:
        server = TimeServer(None)
        network, more = f"{NET_CFG} ntp=10.0.2.2:{server.port}", hardware_clock(args.clock_off)
    with tempfile.TemporaryDirectory(prefix="cranos-file-dates-", dir=args.work) as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        build_guest(tmp / "dates.img")
        (tmp / "LINUX.CFG").write_text("dates dates+home=dir:/vol0/homes/dates Dates\n"
                                       "dates late+home=dir:/vol0/homes/late Late\n")
        build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=network, extra_esp_files=[
            (file, str(tmp / file)) for file in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])
        build_data_disk(tmp / "dates.img", tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel)
        machine, port, log = start_qemu(tmp, tmp / "esp.img", tmp / "data.img", cpus=4, more=more,
                                        network=server is not None)
        try:
            test = Test(Desktop(CranosClient("127.0.0.1", port), args.capture or tmp), args.clock_off)
            programs(test, server, args.web)
            assert not test.faults, "wrong dates:\n" + "\n".join(test.faults)
        finally:
            if args.capture:
                args.capture.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(log, args.capture / "serial.log")
            machine.terminate()
            try:
                machine.wait(timeout=10)
            except subprocess.TimeoutExpired:
                machine.kill()
    print("PASS new files have the date of today")


if __name__ == "__main__":
    main()
