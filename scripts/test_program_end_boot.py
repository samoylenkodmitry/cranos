#!/usr/bin/env python3
"""Cut the power right after the end of a program and look for its files.

A disk with a write cache holds the homes. No program here saves a file to the drive (`fsync`). At the moment
when CranOS says that the program has ended, the test copies the image of the disk without its cache. A
second copy also has a random half of the cached sectors. Both are possible disks after a power cut. Then
e2fsck checks the copy, and the test compares each file of the home.

exit    A program writes many small files, replaces a file with a new one and ends.
quit    A person quits a program that goes on to write. Each file from before the quit must be there.
shared  Two programs share one home. One writes many small files and ends. The other one stays open and saves
        a small file to the drive again and again. The test shows how long its saves take before, during and
        after the end of the first program.
service A program leaves a service that holds a change in its memory. The service writes it when it gets SIGTERM,
        as the settings service of XFCE does. One program has its own container, the other one a shared container.
        The first container ends by itself after a Quit. CranOS does not have to end it.
slow    The disk answers each flush late. The program is gone from the screen at once, and it can start again.
        CranOS says that it still saves. A stop of the storage service, as before a restart, waits for the disk.
refused The disk refuses each write. The person reads that the program could not save.
own     The home is a volume on its own disk. The guest saves it before its end.

The test needs KVM with nested AMD SVM, Arch Linux packages for the guest image and guest kernels. It uses disk
images only.
"""
import argparse
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile
import time

from fault_disk import SECTOR, FaultDisk
from make_guest_volume import HEADER, create
from test_home_files_boot import build_guest, messages, must, text, wait
from test_pooled_vfs_boot import (
    NET_CFG, CranosClient, Desktop, build_data_disk, build_image, build_initrd, build_storage_initrd,
    start_entry, start_qemu, vfs, wait_storage_ready,
)
from linux_guest import surfaces

MIB = 1 << 20
FILES = 2000
# The last save of 2000 files needs about 30 flushes on a slow disk, so this is some seconds in all.
SLOW_FLUSH = 0.25
# One flush takes longer than a start. A save cannot end before a start that does not wait for it.
HELD_FLUSH = 5
# The script writes files without the start of another program, so the guest does nothing else.
MAKE = """#!/bin/bash
cd "$HOME" || exit 1
make() { local n t; mkdir -p "$1"; for ((n = 0; n < $2; n++)); do printf -v t '%04096d' $n; printf %s "$t" >"$1/$n"; done; }
"""
# A guest ends after its program only when the program had a window.
WINDOW = """/usr/bin/xcalc -geometry 540x580+10+60 & window=$!
while [[ ! -e /tmp/cranos-first-present ]]; do sleep .05; done
"""
WRITER = MAKE + WINDOW + f"""
run=1; while [[ -e run$run ]]; do run=$((run + 1)); done
echo "text $((run - 1))" >state
make "run$run" {FILES}
echo "text $run" >state.new && mv state.new state
kill $window
"""
RUNNER = MAKE + WINDOW + """
make before 500
echo yes >ready
n=0; while :; do make "later$n" 50; n=$((n + 1)); done
"""
# The marker of an X11 program (xcalc) is enough for the shared container. These two have no window.
FIRST = MAKE + f"""# xcalc
echo $EPOCHREALTIME >first.start
make first {FILES}
echo $EPOCHREALTIME >first.end
"""
SECOND = MAKE + """# xcalc
: >saves
while [[ ! -e stop ]]; do
  began=${EPOCHREALTIME/./}
  echo $began >mine; sync mine
  echo "$began $((${EPOCHREALTIME/./} - began))" >>saves
  sleep 0.01
done
"""
# The service has its own process group, so the end of the program does not reach it.
SERVICE = """/usr/bin/setsid /usr/bin/bash -c 'trap "echo kept >held; exit 0" TERM; echo yes >ready; while :; do sleep .05; done' &
while [[ ! -e ready ]]; do sleep .05; done
"""
# The message bus starts most services. CranOS knows them by this entry. Such a service does not hold a Quit.
KEEPER = MAKE + WINDOW + "DBUS_STARTER_BUS_TYPE=session " + SERVICE + "wait $window\n"
HOLDER = MAKE + "# xcalc\n" + SERVICE
PROGRAMS = {"writer": WRITER, "owner": WRITER, "runner": RUNNER, "first": FIRST, "second": SECOND, "keeper": KEEPER, "holder": HOLDER, "spare": SECOND}
ROWS = """guest writer+home=dir:/vol0/homes/writer Writer
guest runner+home=dir:/vol0/homes/runner Runner
guest first+share=work+home=dir:/vol0/homes/work First
#group-home
guest second+share=work Second
guest owner+home=VOLUME Owner
guest keeper+home=dir:/vol0/homes/keeper Keeper
guest holder+share=held+home=dir:/vol0/homes/holder Holder
#group-home
guest spare+share=held Spare
"""


class EndDisk(FaultDisk):
    def copy(self, out, seed=None):
        """Writes the disk as it is after a power cut now. Returns the number of lost sectors."""
        with self.lock:
            subprocess.run(["cp", "--sparse=always", self.image.name, out], check=True)
            cache = list(self.cache)
        if seed is None:
            return len(cache)
        pick = random.Random(seed)
        kept = [entry for entry in cache if pick.random() < 0.5]
        with out.open("r+b") as image:
            for sector, data in kept:
                image.seek(sector * SECTOR)
                image.write(data)
        return len(cache) - len(kept)


def home_of(copy, folder, out, start=MIB):
    """Repairs the file system as Linux does at the next mount and reads one home from it."""
    volume = copy.with_suffix(".ext4")
    with copy.open("rb") as source, volume.open("wb") as target:
        source.seek(start)
        shutil.copyfileobj(source, target, MIB)
    # The first run repeats the journal. The second run must find no error.
    for flags, allowed in (("-fp", (0, 1)), ("-fn", (0,))):
        done = subprocess.run(["e2fsck", flags, volume], capture_output=True, text=True)
        assert done.returncode in allowed, (flags, done.stdout, done.stderr)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    subprocess.run(["debugfs", "-R", f"rdump {folder} {out}", volume], check=True, capture_output=True)
    volume.unlink()
    copy.unlink()
    return out / Path(folder).name


def faults_in(folder, files):
    """The files that are not whole."""
    missing = [n for n in range(files) if not (folder / str(n)).is_file()]
    wrong = [n for n in range(files) if n not in set(missing) and (folder / str(n)).read_text() != f"{n:04096d}"]
    empty = sum((folder / str(n)).stat().st_size == 0 for n in wrong)
    if not missing and not wrong:
        return []
    return [f"{len(missing)} of {files} files are missing and {len(wrong)} are damaged, {empty} of them empty"]


class Run:
    def __init__(self, d, disk, own, tmp, log):
        self.d, self.disk, self.own, self.tmp, self.log = d, disk, own, tmp, log

    def saving(self):
        # An older CranOS does not know this list.
        return self.d.get("/storage/service").get("saving", [])

    def is_open(self, surface):
        return surface in surfaces(self.d.get("/vm/window"))

    def ended(self, surface):
        return not self.is_open(surface) and not self.saving()

    def time(self, program):
        """The last time from an end to the files on the disk, in ms."""
        found = re.findall(rf"\[last-save\] '{program}': vol0 has its files after (\d+) ms", self.log.read_text(errors="replace"))
        return int(found[-1]) if found else None

    def copies(self, name):
        """The home in the two copies of the disk from this moment."""
        now = [(self.tmp / f"{seed}.img", seed) for seed in (None, 1)]
        lost = [self.disk.copy(out, seed) for out, seed in now]
        for (out, seed), sectors in zip(now, lost):
            kind = "without its cache" if seed is None else "with a random half of its cache"
            print(f"  the disk {kind}: {sectors} sectors are lost", flush=True)
            yield kind, home_of(out, f"/homes/{name}", self.tmp / "home")


def exit_(run):
    surface = start_entry(run.d, 0, saved=True)
    wait("end of the program", 90, lambda: run.ended(surface))
    faults = []
    for kind, home in run.copies("writer"):
        found = faults_in(home / "run1", FILES)
        state = (home / "state").read_text() if (home / "state").is_file() else "no file"
        # The old text shows that Linux did not bring the last rename to the disk.
        found += [] if state == "text 1\n" else [f"the replaced file has {state!r}"]
        faults += [f"the disk {kind}: {fault}" for fault in found]
    print(f"  {FILES} small files were on the disk {run.time('Writer')} ms after the end", flush=True)
    return faults


def quit_(run):
    surface = start_entry(run.d, 1, saved=True)
    wait("files of the program", 60, lambda: text(run.d, "/vol0/homes/runner/ready"))
    run.d.post("/desktop", {"action": "quit", "app": "guest", "surface_id": surface})
    wait("end of the program", 60, lambda: run.ended(surface))
    faults = []
    for kind, home in run.copies("runner"):
        faults += [f"the disk {kind}: {fault}" for fault in faults_in(home / "before", 500)]
    print(f"  the files were on the disk {run.time('Runner')} ms after the quit", flush=True)
    return faults


def shared(run):
    home, before = "/vol0/homes/work", surfaces(run.d.get("/vm/window"))
    start_entry(run.d, 3, saved=True)
    wait("saves of the second program", 60, lambda: text(run.d, f"{home}/saves"))
    time.sleep(3)

    def first():
        groups = run.d.get("/zygote/status")["groups"]
        return next((app for group in groups for app in group["apps"] if app["program"] == "first"), None)

    start_entry(run.d, 2, saved=True, wait=lambda: wait("first program", 30, first))
    wait("end of the first program", 90, lambda: first()["state"] == "exited" and not run.saving())
    copies = list(run.copies("work"))
    faults = [f"the disk {kind}: {fault}" for kind, out in copies for fault in faults_in(out / "first", FILES)]
    assert first()["state"] == "exited" and surfaces(run.d.get("/vm/window")) != before, "the second program ended"
    time.sleep(3)
    must(vfs(run.d, "write", f"{home}/stop", "now"))
    wait("end of the second program", 60, lambda: surfaces(run.d.get("/vm/window")) == before and not run.saving())

    took = run.time("First") or 0
    began, ended = (int(text(run.d, f"{home}/first.{name}").strip().replace(".", "")) for name in ("start", "end"))
    saves = [tuple(map(int, line.split())) for line in text(run.d, f"{home}/saves").splitlines() if " " in line]
    parts = {
        "before": [us for at, us in saves if at + us < began],
        "while the first one wrote": [us for at, us in saves if at + us >= began and at < ended],
        f"in the {took} ms of its last save": [us for at, us in saves if at + us >= ended and at < ended + took * 1000],
        "after": [us for at, us in saves if at >= ended + took * 1000],
    }
    for name, times in parts.items():
        if times:
            middle = sorted(times)[len(times) // 2]
            print(f"  {len(times)} saves of the second program {name}: middle {middle / 1000:.1f} ms, "
                  f"longest {max(times) / 1000:.1f} ms", flush=True)
    return faults


def service(run):
    faults, before = [], surfaces(run.d.get("/vm/window"))
    for index, name in ((5, "keeper"), (6, "holder")):
        surface = start_entry(run.d, index, saved=True)
        if name == "keeper":
            wait("service", 60, lambda: text(run.d, "/vol0/homes/keeper/ready"))
            run.d.post("/desktop", {"action": "quit", "app": "guest", "surface_id": surface})
        wait(f"end of {name}", 90, lambda: surfaces(run.d.get("/vm/window")) == before and not run.saving())
        if text(run.d, f"/vol0/homes/{name}/held") != "kept\n":
            faults.append(f"the change in the memory of the service of {name} is lost")
    if held := re.findall(r"'Keeper' ended by CranOS with these processes: .*", run.log.read_text(errors="replace")):
        faults.append(f"a service holds the container after a Quit: {held}")
    return faults


def slow(run):
    must(vfs(run.d, "read", "/vol0/homes/writer/state"))
    surface = start_entry(run.d, 0, saved=True)
    run.disk.slow = {"flush": HELD_FLUSH}
    wait("end of the program", 90, lambda: not run.is_open(surface))
    faults = [] if "Writer" in run.saving() else ["CranOS does not say that the program still saves"]
    began = time.monotonic()
    again = start_entry(run.d, 0, saved=True)
    started = time.monotonic() - began
    waited = "Writer" not in run.saving()
    run.disk.slow = {"flush": SLOW_FLUSH}
    print(f"  the program started again after {started:.2f} s", flush=True)
    if waited and faults == []:
        faults.append("the new start waited for the last save")
    wait("end of the first save", 60, lambda: run.time("Writer") is not None and "Writer" not in run.saving() or
         not run.is_open(again))
    print(f"  the first save took {run.time('Writer')} ms", flush=True)
    wait("end of the program", 90, lambda: not run.is_open(again))
    # CranOS stops the service before a restart in the same way.
    began = time.monotonic()
    run.d.client.post_json("/storage/service/stop", {}, timeout=60)
    wait("end of the storage service", 60, lambda: run.d.get("/storage/service")["state"] == "stopped")
    print(f"  the stop waited {time.monotonic() - began:.2f} s for the disk", flush=True)
    run.disk.slow = {}
    for kind, home in run.copies("writer"):
        faults += [f"the disk {kind}: {fault}" for fault in faults_in(home / "run3", FILES)]
    wait("end of the last save", 5, lambda: not run.saving())
    wait_storage_ready(run.d)
    return faults


def refused(run):
    vfs(run.d, "unlink", "/vol0/homes/runner/ready")
    surface = start_entry(run.d, 1, saved=True)
    wait("files of the program", 60, lambda: text(run.d, "/vol0/homes/runner/ready"))
    run.disk.fail = {"write"}
    run.d.post("/desktop", {"action": "quit", "app": "guest", "surface_id": surface})
    wait("end of the program", 90, lambda: run.ended(surface))
    time.sleep(1)
    run.disk.fail = set()
    now = messages(run.d)
    run.d.screen("refused")
    print(f"  the person reads {now}", flush=True)
    return [] if "Runner could not save" in now else ["the disk lost files, and the person reads nothing"]


def own(run):
    surface = start_entry(run.d, 4, saved=True)
    wait("end of the program", 90, lambda: not run.is_open(surface))
    copy = run.tmp / "own.copy"
    print(f"  the disk without its cache: {run.own.copy(copy)} sectors are lost", flush=True)
    return faults_in(home_of(copy, "/files", run.tmp / "home", HEADER) / "run1", FILES)


CASES = {"exit": exit_, "quit": quit_, "shared": shared, "service": service, "slow": slow, "refused": refused, "own": own}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--case", choices=CASES, action="append", help="run only this case")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-end-boot-") as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        build_guest(tmp / "guest.img", PROGRAMS, ("mkdir", "mv", "setsid", "sleep", "sync"))
        (tmp / "LINUX.CFG").write_text(ROWS.replace("VOLUME", create(tmp / "own.img", 256)))
        build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
            (name, str(tmp / name)) for name in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])
        build_data_disk(tmp / "guest.img", tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel)
        disk, volume = EndDisk(tmp / "data.img", tmp / "disk"), EndDisk(tmp / "own.img", tmp / "own")
        process, port, log = start_qemu(tmp, tmp / "esp.img", disk.uri, cpus=8, volumes=[volume.uri])
        faults = []
        try:
            desktop = Desktop(CranosClient("127.0.0.1", port), args.capture)
            wait_storage_ready(desktop)
            run = Run(desktop, disk, volume, tmp, log)
            # `slow` needs the files of `exit`.
            wanted = [name for name in CASES if not args.case or name in args.case or name == "exit" and "slow" in args.case]
            for name in wanted:
                print("case", name, flush=True)
                found = CASES[name](run)
                print(f"{'FAIL' if found else 'PASS'} {name}" + f": {found}" * bool(found), flush=True)
                faults += found
        finally:
            shutil.copyfile(log, args.capture / "serial.log")
            process.terminate()
            process.wait()
            disk.close()
            volume.close()
    assert not faults, faults
    print("PASS a power cut after the end of a program takes no file")


if __name__ == "__main__":
    main()
