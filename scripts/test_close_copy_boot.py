#!/usr/bin/env python3
"""Close a Linux program with much memory. The desktop must go on, and no memory may be lost or damaged.

A close keeps the memory of the program for its next start. The desktop core also takes the input,
shows the picture and mixes the sound, so a long pause of it stops everything. The test measures the
longest pause with GET /desktop/pause. The program checks all its memory after each start.

1. Close the program. Start it again while its memory is on the way to the disk, then after that.
   Restart during the last copy.
2. The program goes on after the boot. Cut the power while its memory is on the way to the disk.
3. Boot again. The program goes on with its whole memory or starts new.
4. Give CranOS little memory. Close the program and start another one at once. The first one must go on.
   Its memory comes from the disk. The desktop goes on in that time, and a person can cancel the start.
   The disk needs 100 ms for each request in a part of a start, and when CranOS forgets all copies.
With --store 0 the disk has no place for the memory, and CranOS has little memory from the start. The
copy stays until the second program needs the memory. Then the desktop names the program that starts new.

The host needs KVM with nested AMD SVM, the libX11 headers and the two guest kernels.
"""
import argparse
from http.client import HTTPException
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

sys.path[:0] = [str(Path(__file__).resolve().parent / "linux_app")]
import build as linux_build
from cranos_ctl import CranosClient
from fault_disk import READ, WRITE, FaultDisk
from linux_guest import start_entry, surfaces
from make_usb_image import build_image
from test_pooled_vfs_boot import NET_CFG, build_data_disk, build_initrd, build_storage_initrd
from test_rust_app import Desktop
from test_task_boot import probe
from test_uefi_vm_boot import build_ext4_with_files

HERE = Path(__file__).resolve().parent
PROGRAMS = {"first": "First Program", "second": "Second Program"}
SLOW = 0.1
# The desktop core may wait this long for a slow disk in one pass.
SLOW_MS = 20


class SlowDisk(FaultDisk):
    """A disk without a cache of its own, for much data. It lists its slow requests."""

    slow_requests = ()

    def _serve(self, kind, offset, length, data):
        if self.delay:
            self.slow_requests += (kind, offset, length),
        if kind == READ:
            return 0, os.pread(self.image.fileno(), length, offset)
        if kind == WRITE:
            os.pwrite(self.image.fileno(), data, offset)
        return 0, b""


def wait_for(what, ready, seconds=60, pause=0.02):
    end = time.monotonic() + seconds
    while not (value := ready()):
        assert time.monotonic() < end, f"no {what} after {seconds} s"
        time.sleep(pause)
    return value


def build_program_image(out, memory, programs=PROGRAMS, texts={}):
    """`texts` has a text for the memory of a program. The image holds it only in another form."""
    with tempfile.TemporaryDirectory(dir=out.parent) as directory:
        tmp = Path(directory)
        image = linux_build.Image(tmp / "tree")
        image.base(tmp)
        for source, name, flags in ((HERE / "test_close_memory.c", "close_memory", ["-lX11"]),
                                    (HERE / "linux_app/vfs_ro.c", "vfs_ro", [])):
            subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", source, "-o", tmp / name, *flags], check=True)
            image.binary(tmp / name, name)
        for name in ("etc/cran-vfs-ro-v1", "etc/cran-vfs-daemon-v1"):
            image.write(name, "1\n")
        for name in programs:
            text = "".join(chr(ord(letter) + 1) for letter in texts.get(name, ""))
            image.write(f"apps/{name}.sh", f'cd "$HOME"\nexec /mnt/close_memory {memory} {text}\n')
        with out.open("xb") as file:
            file.truncate(512 << 20)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-d", tmp / "tree", out], check=True)


class Session:
    programs = PROGRAMS

    def __init__(self, port, log, capture):
        self.desktop = Desktop(CranosClient("127.0.0.1", port), capture)
        self.log = log
        self.desktop.post("/storage/service/start", {})
        wait_for("storage service", lambda: self.desktop.get("/storage/service")["state"] == "ready")

    def text(self):
        return self.log.read_text(errors="replace")

    def longest_ms(self):
        """The longest pause of the desktop core since the last call."""
        return self.desktop.get("/desktop/pause")["longest_us"] / 1000

    def memory(self):
        return self.desktop.get("/vm/snapshots")

    def report(self, program):
        reply = self.desktop.post("/storage/vfs", dict(action="read", path=f"/vol1/{program}/report"))
        return dict(re.findall(r"(\w+)=(\w+)", reply.get("text", ""))) if reply["ok"] else {}

    def slowly(self, what, disk, limit, work, seconds):
        """Do this work with a slow disk. The desktop core must not wait for the disk."""
        self.longest_ms()
        disk.slow_requests, disk.delay = (), SLOW
        value = work()
        time.sleep(seconds)
        pause = self.desktop.get("/desktop/pause")
        disk.delay = 0
        waited, longest = pause["disk_us"] / 1000, pause["longest_us"] / 1000
        requests = disk.slow_requests
        print(f"  {what} with {len(requests)} slow requests: the desktop waited {waited:.1f} ms for the disk "
              f"in one pass, longest pause {longest:.1f} ms", flush=True)
        assert len(requests) >= 2 and waited < SLOW_MS and longest < limit, (pause, requests)
        return value

    def start(self, program, limit=None, during=lambda: None, begin=None):
        """Start the program and check its memory. Return its report.

        `limit` is the longest allowed pause until its first picture, for a memory from the disk.
        `during` runs while this memory comes from the disk. `begin` returns the surface when another
        action starts the program.
        """
        before = self.report(program)
        self.longest_ms()
        began = time.monotonic()
        surface = begin() if begin else start_entry(self.desktop, list(self.programs).index(program), saved=True)

        def shown():
            window = self.desktop.get("/vm/window")
            assert surface in surfaces(window), f"the program ended: {self.text()[-3000:]}"
            return window["surface_id"] == surface and window["presented"]

        if limit:
            wait_for("progress", lambda: self.memory()["loading_percent"], 10)
        during()
        wait_for("first picture", shown, 90)
        pause = self.longest_ms()
        print(f"  {program}: a picture after {time.monotonic() - began:.1f} s, longest pause {pause:.1f} ms", flush=True)
        assert not limit or pause < limit, f"the desktop stood still for {pause:.0f} ms"
        # A new run writes a report without a check. An old one has its report from before the close.
        wait_for("report", lambda: self.report(program), 90)
        self.desktop.post("/desktop", dict(action="open", app="guest", surface_id=surface, x=264, y=72, w=1120, h=735))
        time.sleep(1)
        self.key("F3")

        def checked():
            report = self.report(program)
            return report if report.get("checks", "0") != "0" and report != before else None

        report = wait_for("check of the memory", checked, 60)
        assert report["bad"] == "0", f"damaged memory: {report}"
        time.sleep(1)
        return surface, report

    def stop_start(self, program):
        """Close the window while the memory of the program comes from the disk."""
        surface = start_entry(self.desktop, list(self.programs).index(program), saved=True)
        percent = wait_for("progress", lambda: self.memory()["loading_percent"], 10)
        self.desktop.screen("coming-back", settle=0)
        self.desktop.press(tag="window:close", owner="desktop:guest")
        wait_for("end of the start", lambda: surface not in surfaces(self.desktop.get("/vm/window")), 10)
        assert self.memory()["loading_percent"] is None and "vm-snapshot-store] loaded 'programs/" not in self.text()
        print(f"  {program}: the start ended after {percent} % of its memory", flush=True)

    def ask_restart(self):
        self.desktop.press(tag="bar:system")
        self.desktop.press(tag="menu:restart")
        wait_for("question", lambda: self.desktop.controls(tag="restart:confirm", reachable=True), 5)

    def key(self, code):
        self.desktop.post("/input", dict(type="key", code=code))

    def close(self, program, surface, limit):
        """Close the window like a person. Return the time until it is gone. The copy can still run."""
        self.key("a")
        time.sleep(.5)
        running = self.longest_ms()
        began = time.monotonic()
        self.desktop.press(tag="window:close", owner="desktop:guest")
        wait_for("end of the program", lambda: surface not in surfaces(self.desktop.get("/vm/window")), 30)
        gone, pause = (time.monotonic() - began) * 1000, self.longest_ms()
        print(f"  {program}: gone after {gone:.0f} ms, longest pause {pause:.1f} ms "
              f"({running:.1f} ms while it ran)", flush=True)
        assert pause < limit, f"the desktop stood still for {pause:.0f} ms"

    def told(self, program):
        """Return true when the desktop said that the program starts new."""
        return f"not enough to keep {self.programs[program]}." in self.text()

    def programs_on_disk(self):
        return [s for s in self.memory()["store"]["slots"] if s["app_key"] != "base:@linux"]

    def saving(self):
        return self.memory()["saving"]

    def wait_saved(self, limit):
        """Wait until the memory is on the disk."""
        before, began = self.text().count("persisted"), time.monotonic()
        size = sum(copy["total_mib"] for copy in self.saving())
        wait_for("copy on the disk", lambda: not self.saving(), 120)
        seconds, pause = time.monotonic() - began, self.longest_ms()
        print(f"  {size} MiB went to the disk in {seconds:.1f} s, longest pause {pause:.1f} ms", flush=True)
        assert self.text().count("persisted") > before, self.text()[-3000:]
        assert pause < limit, f"the desktop stood still for {pause:.0f} ms"


def same(report, before, checks=1):
    """The program went on: the same run with one more typed letter."""
    assert report["run"] == before["run"], f"a new run: {report} after {before}"
    assert int(report["keys"]) == int(before["keys"]) + 1, (report, before)
    assert int(report["checks"]) == int(before["checks"]) + checks, (report, before)
    return report


def first_boot(session, limit, store):
    session.longest_ms()
    time.sleep(3)
    print(f"[1] an idle desktop has a longest pause of {session.longest_ms():.1f} ms", flush=True)
    surface, report = session.start("first")
    session.close("first", surface, limit)
    if not store:
        time.sleep(3)
        assert not session.saving() and session.memory()["only_in_ram"] == [PROGRAMS["first"]], session.memory()
        session.ask_restart()
        text = [c["label"] for c in session.desktop.controls() if "will start new" in c["label"]]
        session.desktop.screen("not-saved")
        assert text and PROGRAMS["first"] in text[0], session.desktop.controls()
        session.desktop.press(tag="restart:cancel")
        print("PASS the question before a restart names the program", flush=True)
        surface, again = session.start("first")
        report = same(again, report)
        print("PASS the program goes on from the RAM", flush=True)
        session.close("first", surface, limit)
        surface, _ = session.start("second")
        assert session.told("first"), "nobody told the person"
        assert not session.memory()["only_in_ram"], session.memory()
        session.close("second", surface, limit)
        assert session.start("first")[1]["run"] != report["run"]
        print("PASS the second program got the memory of the first one", flush=True)
        return None
    copies = session.saving()
    assert copies and copies[0]["label"] == PROGRAMS["first"], f"no copy is on its way: {copies}"
    surface, again = session.start("first")
    report = same(again, report)
    assert not session.saving() and not session.programs_on_disk(), "an old copy is still there"
    print("PASS a start during the copy goes on with the same memory", flush=True)
    session.close("first", surface, limit)
    session.wait_saved(limit)
    surface, again = session.start("first")
    report = same(again, report)
    print("PASS a start after the copy goes on with the same memory", flush=True)
    session.close("first", surface, limit)
    left = [(copy["done_mib"], copy["total_mib"]) for copy in session.saving()]
    assert left, "no copy is on its way"
    session.longest_ms()
    session.ask_restart()
    session.desktop.press(tag="restart:confirm")
    wait_for("copy after the click", lambda: session.desktop.get("/reboot")["active"] and session.saving(), 5)
    # A fast disk ends the copy in less than a second. So look until CranOS is gone.
    pauses, end = [], time.monotonic() + 60
    while time.monotonic() < end:
        try:
            pauses.append(session.longest_ms())
        except (OSError, HTTPException):
            break
        time.sleep(0.05)
    wait_for("restart", lambda: "[reboot] DMA quiesced" in session.text(), 5)
    pause = max(pauses)
    print(f"  the restart waits for the copy, longest pause {pause:.1f} ms in {len(pauses)} looks", flush=True)
    assert pause < limit, f"the desktop stood still for {pause:.0f} ms"
    print(f"  a restart with {left} MiB on the disk", flush=True)
    return report


def second_boot(session, limit, report):
    session.longest_ms()
    wait_for("memory of the program", lambda: "prefetched" in session.text(), 60)
    pause = session.longest_ms()
    print(f"PASS the memory came from the disk after the boot, longest pause {pause:.1f} ms", flush=True)
    assert pause < limit, f"the desktop stood still for {pause:.0f} ms"
    surface, again = session.start("first")
    report = same(again, report)
    print("PASS the program goes on after a restart during its copy", flush=True)
    session.close("first", surface, limit)
    wait_for("half of the copy", lambda: any(c["done_mib"] * 2 > c["total_mib"] for c in session.saving()), 30, 0)
    print("  the power fails in the middle of the copy", flush=True)
    return report


def third_boot(session, limit, report):
    slots = session.programs_on_disk()
    assert not slots, f"the disk names a half copy: {slots}"
    _, again = session.start("first")
    assert again["run"] != report["run"] and again["keys"] == "0", (again, report)
    print("PASS the program starts new after a power cut in the copy", flush=True)


def little_memory(session, limit, disk):
    surface, report = session.start("first")
    session.close("first", surface, limit)
    session.wait_saved(limit)
    print(f"  {session.memory()['free_bytes'] >> 20} MiB are free", flush=True)
    surface, second = session.start("second")
    memory = session.memory()
    assert not any("first" in copy["name"] for copy in memory["snapshots"]), memory
    print("PASS the second program got its memory", flush=True)
    session.close("second", surface, limit)
    session.wait_saved(limit)
    session.stop_start("first")
    surface, again = session.start(
        "first", limit, lambda: session.slowly("a load", disk, limit, session.memory, 3))
    report = same(again, report)
    print("PASS the first program goes on from the disk, also after a cancelled start", flush=True)
    session.close("first", surface, limit)
    # The copy of the first program is on its way. It arrives in time, or the desktop names the program.
    surface, again = session.start("second")
    same(again, second)
    told = session.told("first")
    session.close("second", surface, limit)
    session.wait_saved(limit)
    _, again = session.start("first")
    if told:
        assert again["run"] != report["run"], (again, report)
    else:
        same(again, report)
    print(f"PASS a start during the copy with little memory. The memory was {'not ' * told}enough", flush=True)
    assert session.programs_on_disk(), session.memory()
    session.slowly("a removal of all copies", disk, limit, lambda: session.desktop.client.delete("/vm/snapshots"), 1)
    assert not session.programs_on_disk(), session.memory()
    print("PASS the desktop goes on while the disk is slow", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--work", type=Path, help="folder for the temporary disks")
    parser.add_argument("--memory", type=int, default=1280, help="MiB that the program uses")
    # A new copy can be larger than the place of the old one. Three copies fit, so none leaves the disk.
    parser.add_argument("--store", type=int, default=6144, help="MiB for the memory of closed programs on the disk")
    # A quiet computer stays below 40 ms. Other work on it adds up to 100 ms, also without a close.
    parser.add_argument("--limit", type=float, default=200, help="longest allowed pause in ms")
    parser.add_argument("--little", type=int, default=6144, help="MiB of the computer in the last part")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-close-", dir=args.work) as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        build_program_image(tmp / "programs.img", args.memory)
        store = None
        if args.store:
            store = tmp / "snapshots.img"
            with store.open("wb") as file:
                for _ in range(args.store):
                    file.write(b"\1" * (1 << 20))
        build_data_disk(tmp / "programs.img", tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel,
                        store=store)
        shutil.rmtree(tmp / "root")
        # The homes are on a disk of their own.
        (tmp / "empty").touch()
        build_ext4_with_files(tmp / "homes.img", {"cranos_root/empty": tmp / "empty"})
        (tmp / "LINUX.CFG").write_text("".join(
            f"programs {name}+ram={args.memory + 512}+home=dir:/vol1/{name} {label}\n"
            for name, label in PROGRAMS.items()))
        build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
            (file, str(tmp / file)) for file in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])

        def boot(name, case, *more, memory=16384, disk=tmp / "data.img"):
            print(f"--- {name}", flush=True)
            try:
                return probe(tmp, tmp / "esp.img", model_disk=disk, volumes=[tmp / "homes.img"], memory_mib=memory, cpus=8,
                             exercise=lambda port: case(Session(port, tmp / "serial.log", args.capture), *more))
            finally:
                shutil.copyfile(tmp / "serial.log", args.capture / f"{name}.log")

        report = boot("first", first_boot, args.limit, store, memory=16384 if store else args.little)
        if store:
            report = boot("second", second_boot, args.limit, report)
            boot("third", third_boot, args.limit, report)
            disk = SlowDisk(tmp / "data.img", tmp / "disk")
            boot("little", little_memory, args.limit, disk, memory=args.little, disk=disk.uri)
            disk.close()
    print("PASS CLOSE COPY")


if __name__ == "__main__":
    main()
