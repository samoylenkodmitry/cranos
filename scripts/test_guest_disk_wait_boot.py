#!/usr/bin/env python3
"""Keep the CPUs of a Linux guest running while its disk is slow.

slow   Each request to the home of a guest takes a second. Another guest starts meanwhile. One clock runs
       on each CPU of the first guest. No clock may stop for the time of a request.
close  The disk of the home gives no answer. The desktop closes the guest. Another guest starts in the
       free slot. Then the disk answers again. The next start of the first program finds its last
       confirmed save.
launch The disk with the kernel and the images needs 100 ms for each read. The desktop goes on until the
       guest runs.

The test needs the same machine as test_home_faults_boot.py. It uses disk images only.
"""
import argparse
from pathlib import Path
import re
import shutil
import tempfile
import time

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from linux_guest import surfaces
from make_guest_volume import HEADER as VOLUME_HEADER
from test_disk_faults_boot import Watch
from test_home_faults_boot import HEADER, Test, build_disks
from test_home_power_boot import SIZE, SaveDisk, check_filesystem
from test_task_boot import probe

CPUS = 3
DELAY = 1.0
READ_DELAY = 0.1
LONGEST_MS = 20
# The time of a clock has steps of 10 ms.
FILES = HEADER + rf"""
clock() {{
  taskset -cp "$1" $BASHPID > /tmp/cpu; longest=0; read -r now _ < /proc/uptime; last=$((10#${{now/./}}))
  while [ ! -e /tmp/stop ]; do
    read -r now _ < /proc/uptime; now=$((10#${{now/./}}))
    [ $((now-last)) -gt $longest ] && longest=$((now-last)); last=$now
  done
  echo "$((longest*10))" > "/tmp/clock$1"
}}
n=0
if [ -e state ]; then
  last=$(head -c 13 state)
  yes "$last" | head -c {SIZE} | cmp state - || report "the file is not whole"
  n=$((10#${{last#save-}}))
fi
[ "$(nproc)" = {CPUS} ] || report "$(nproc) CPUs"
for cpu in {{0..{CPUS - 1}}}; do clock $cpu & done
SECONDS=0
while [ $SECONDS -lt 25 ]; do
  n=$((n+1)); printf -v text save-%08d $n
  yes "$text" | head -c {SIZE} > new && sync new && mv new state && sync . || report "save $n failed"
  sleep 0.1
done
echo > /tmp/stop; wait
report "saved=$n pauses=$(cat /tmp/clock*)"
"""
NEXT = HEADER.replace('cd "$HOME" || report "no home"', 'report "ready"')
COMMANDS = ("cat", "cmp", "head", "mv", "nproc", "sleep", "sync", "taskset", "tr", "yes")


def start(test, disk):
    test.start()
    test.wait("saves", 60, lambda: len(disk.saves) > 5)


def slow(test, disk):
    start(test, disk)
    disk.delay, began = DELAY, time.monotonic()
    test.start(1)
    assert test.report() == "ready"
    print(f"  the other guest was ready after {time.monotonic() - began:.1f} s", flush=True)
    time.sleep(max(0, 5 * DELAY - time.monotonic() + began))
    disk.delay = 0
    print(f"  the disk had {disk.delayed} slow requests", flush=True)
    assert disk.delayed, "no request was slow"
    report = test.finish()
    pauses = [int(pause) for pause in re.search(r"pauses=(.*)", report)[1].split()]
    assert len(pauses) == CPUS and int(re.search(r"saved=(\d+)", report)[1]) == disk.saves[-1], report
    assert max(pauses) < DELAY * 500, f"a CPU of the guest stopped for {max(pauses)} ms"


def close(test, disk):
    start(test, disk)
    disk.open.clear()
    print("  the disk holds a", test.wait("request without an answer", 10, lambda: disk.held), flush=True)
    newest = disk.saves[-1]
    session, = surfaces(test.get("/vm/window"))
    began = time.monotonic()
    test.post("/desktop", {"action": "close", "app": "guest", "surface_id": session})
    test.wait("end of the guest", 10, lambda: session not in surfaces(test.get("/vm/window")))
    print(f"  the guest ended after {time.monotonic() - began:.1f} s without an answer of the disk", flush=True)
    # The close of a window also ends the grant.
    test.post("/vr/desktop/grant", {})
    test.start(1)
    assert test.finish() == "ready"
    slots = re.findall(r"\[guest-smp\] slot=(\d+)", test.log.read_text(errors="replace"))
    assert len(slots) == 2 and slots[0] == slots[1], slots
    assert disk.held, "the disk gave an answer before the end of the guest"
    disk.open.set()
    # The disk finishes the last request of the closed guest first.
    time.sleep(2)
    disk.start(None, None)
    test.start()
    test.finish()
    # The guest wrote the save after the one in the file.
    print(f"  found save {disk.saves[0] - 1}, the last confirmed save is {newest - 1}", flush=True)
    assert newest - 1 <= disk.saves[0] - 1 <= newest, "a confirmed save is lost"


def launch(test, _):
    ran = lambda: "[guest-smp] slot=" in test.log.read_text(errors="replace")
    time.sleep(2)
    test.get("/desktop/pause")
    reads, began = test.images.count["read"], time.monotonic()
    test.images.slow = {"read": READ_DELAY}
    test.start(1)
    test.wait("start of the guest", 60, ran)
    pause = test.get("/desktop/pause")
    test.images.slow = {}
    print(f"  the guest ran after {time.monotonic() - began:.1f} s and {test.images.count['read'] - reads} reads. "
          f"The desktop waited {pause['disk_us'] / 1000:.1f} ms for the disk in one pass. Its longest pass was "
          f"{pause['longest_us'] / 1000:.1f} ms", flush=True)
    assert test.finish() == "ready"
    assert pause["disk_us"] < LONGEST_MS * 1000, pause


CASES = {"slow": slow, "close": close, "launch": launch}


def run(case, args, tmp):
    build_disks(args, tmp, FILES, COMMANDS, True, next=NEXT)
    disk = SaveDisk(tmp / "home.img", tmp / "disk")
    images = FaultDisk(tmp / "data.img", tmp / "images")
    devices = ["-drive", f"id=saves,if=none,format=raw,file={disk.uri}", "-device", "nvme,drive=saves,serial=SAVES"]

    def exercise(port):
        test = Test(CranosClient("127.0.0.1", port), None, tmp / "serial.log", disk)
        test.images = images
        test.post("/vr/desktop/grant", {})
        watch = Watch(port)
        CASES[case](test, disk)
        watch.active = False
        print(f"  the desktop answered within {watch.longest:.2f} s", flush=True)
        assert watch.error is None and watch.longest < 1, (watch.error, watch.longest)

    try:
        probe(tmp, tmp / "esp.img", model_disk=images.uri, extra_devices=devices, exercise=exercise,
              memory_mib=8192, cpus=8)
    finally:
        shutil.copyfile(tmp / "serial.log", args.capture / f"wait-{case}.log")
    disk.cut_power()
    check_filesystem(tmp / "home.img", VOLUME_HEADER)
    disk.close()
    images.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--case", choices=CASES, action="append", help="run only this case")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    for case in args.case or CASES:
        print("case", case, flush=True)
        with tempfile.TemporaryDirectory(prefix="cranos-wait-") as directory:
            run(case, args, Path(directory))
        print("PASS", case, flush=True)
