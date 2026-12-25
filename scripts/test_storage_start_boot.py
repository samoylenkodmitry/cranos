#!/usr/bin/env python3
"""The storage service starts before the first click of a person (#415 point 128).

click    The disk has the prepared Linux from the boot before, as on each later day. A program with a folder
         home opens at the first click. The service is ready without a click. The test prints the time to the
         desktop, to the service and from the click to the first picture. With `--no-check` it only prints
         them, so an older EFI gives the numbers to compare.
atonce   The same with a click as soon as the desktop has the program.
first    The first boot after an installation. CranOS makes the store and the prepared Linux itself.
without  No program writes to a folder, so the disks stay closed.
nodisk   The computer has no disk for the service. The desktop works, and CranOS tries one time only.
fault    A second disk gives an error for each read from the start of the service. The program on the first
         disk opens.
silent   The second disk gives no answer from this moment for 8 s. The program opens after the disk answers. The
         test prints how long the desktop stands still then (#415 point 132). The emulator itself stands
         still when a disk is silent for longer.
restart  A person restarts the computer while the service starts. The volume must be clean after that.

The test needs KVM with nested AMD SVM, Arch Linux packages for the guest image and guest kernels.
"""
import argparse
from http.client import HTTPException
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time

from fault_disk import FaultDisk
from linux_guest import start_entry
from test_home_files_boot import build_guest
from test_pooled_vfs_boot import NET_CFG, CranosClient, Desktop, build_image, build_initrd, build_storage_initrd, start_qemu, wait_present
from test_shell_boot import TEARDOWN, turns_off
from test_uefi_vm_boot import build_ext4_with_files

NOTES = """#!/bin/bash
echo saved >"$HOME/note"
exec /usr/bin/xcalc -geometry 540x580+10+60
"""
FOLDER, INSIDE = "guest notes+home=dir:/vol0/homes/notes Notes\n", "guest notes Notes\n"
FIRST_FRAME = re.compile(r"\[DESKTOP_FRAME\] boot_ms=(\d+)")
READY = re.compile(r"\[storage-service\] ready (\d+) ms after its start, (\d+) ms after the power-on")
PREPARED, STORED = "[linux-base] ready in RAM", "[linux-base] ready from storage"
SAVED = "[vm-snapshot-store] persisted 'base:@linux'"
STORE_MIB = 1024
SILENCE = 8
# These cases start CranOS a second time. The first boot saves the prepared Linux. Without a store on the
# disk CranOS starts the service itself, because it makes the store.
LATER_DAY = ("click", "atonce", "without")
LAUNCH, FAILED = "[storage-service] launching gen=", "[storage-service] failed: "


class Boot:
    def __init__(self, proc, port, log, capture):
        self.proc = proc
        self.client = CranosClient("127.0.0.1", port)
        self.desktop = Desktop(self.client, capture)
        self.log = log

    def text(self):
        return self.log.read_text(errors="replace")

    def until(self, what, ready, timeout=40):
        end = time.monotonic() + timeout
        while not (found := ready()):
            assert time.monotonic() < end, (what, self.state(), self.text()[-2500:])
            time.sleep(0.02)
        return found

    def state(self):
        return self.desktop.get("/storage/service")["state"]

    def program(self):
        """Click the program. Return the milliseconds until its first picture."""
        self.until("the program in the catalog", lambda: self.desktop.get("/config").get("catalog"))
        began = time.monotonic()
        surface = start_entry(self.desktop, 0, saved=True)
        wait_present(self.desktop, surface, max_rtt_ms=20000, timeout_s=60)
        return round((time.monotonic() - began) * 1000)

    def pause(self):
        """The longest stop of the desktop since the last call, in milliseconds."""
        pause = self.desktop.get("/desktop/pause")
        return {key: round(value / 1000) for key, value in pause.items() if key.endswith("_us")}


def break_disk(disk, case, log):
    """The disk works until the service starts."""
    while not log.exists() or LAUNCH not in log.read_text(errors="replace"):
        time.sleep(0.005)
    if case == "fault":
        disk.fail.add("read")
        return
    disk.open.clear()
    time.sleep(SILENCE)
    disk.open.set()


def click(boot, check):
    boot.until("the prepared Linux", lambda: STORED in boot.text())
    if check:
        boot.until("a service without a click", lambda: boot.state() == "ready")
    # An older EFI gets the same time, so only the service makes a difference.
    time.sleep(2)
    numbers(boot, check)


def numbers(boot, check):
    pauses = boot.pause()
    took = boot.program()
    text = boot.text()
    ready = READY.search(text)
    print(f"NUMBERS desktop {FIRST_FRAME.search(text)[1]} ms, service {ready and ready[2]} ms after the power-on and "
          f"{ready and ready[1]} ms after its start, click to picture {took} ms, pauses before the click {pauses}, after it {boot.pause()}", flush=True)
    assert text.count(LAUNCH) == 1 or not check, "the service started more than one time"


def at_once(boot, check):
    """The click comes before the service is ready."""
    numbers(boot, False)
    assert STORED in boot.text(), "this boot has no stored Linux"


def first(boot, check):
    boot.until("the prepared Linux", lambda: PREPARED in boot.text())
    time.sleep(2)
    numbers(boot, check)


def without(boot, _):
    boot.until("the catalog", lambda: boot.desktop.get("/config").get("catalog"))
    time.sleep(10)
    assert boot.state() == "stopped" and LAUNCH not in boot.text(), boot.state()


def nodisk(boot, _):
    boot.until("the refusal", lambda: FAILED in boot.text())
    time.sleep(5)
    assert boot.text().count(FAILED) == 1, "CranOS tries again and again"
    assert boot.desktop.controls(), "the desktop does not answer"
    print(f"  {next(line for line in boot.text().splitlines() if FAILED in line)}, pauses {boot.pause()}", flush=True)


def beside_a_fault(boot, _):
    print(f"  click to picture {boot.program()} ms, state {boot.state()}, pauses {boot.pause()}", flush=True)
    boot.until("the service", lambda: boot.state() == "ready")


def save_linux(boot, log):
    """The boot before. It ends like each day, so the journal of the disk is empty."""
    boot.until("the saved Linux", lambda: SAVED in boot.text(), 90)
    turns_off(boot.client, log, lambda: boot.desktop.post("/poweroff", {}))


def restart(boot):
    """The emulator ends at a restart, because it runs with `-no-reboot`."""
    began = time.monotonic()
    try:
        boot.desktop.post("/reboot", {})
    except (OSError, HTTPException):
        pass
    boot.proc.wait(40)
    text = boot.text()
    assert TEARDOWN in text, text[-1500:]
    when = "after" if READY.search(text) else "before"
    print(f"  CranOS restarted {time.monotonic() - began:.1f} s after the request, {when} the service was ready", flush=True)


def run_boot(tmp, data, more, disk, copy, work):
    """Start CranOS, do the work and end the emulator. Keep the log."""
    proc, port, log = start_qemu(tmp, tmp / "esp.img", data, cpus=8, volumes=more)
    try:
        work(Boot(proc, port, log, copy.parent), log)
    finally:
        if disk:
            disk.open.set()
        if proc.poll() is None:
            proc.terminate()
        proc.wait(30)
        shutil.copyfile(log, copy)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    cases = {"click": (FOLDER, click), "atonce": (FOLDER, at_once), "first": (FOLDER, first), "without": (INSIDE, without), "nodisk": (FOLDER, nodisk),
             "fault": (FOLDER, beside_a_fault), "silent": (FOLDER, beside_a_fault), "restart": (FOLDER, None)}
    parser.add_argument("--case", choices=cases, action="append")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--no-check", action="store_true", help="only print the numbers")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-storage-start-") as folder:
        tmp = Path(folder)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        with (tmp / "snapshots.img").open("wb") as store:  # Zero blocks would be holes.
            for _ in range(STORE_MIB):
                store.write(b"\1" * (1 << 20))
        build_guest(tmp / "guest.img", {"notes": NOTES}, ("cat",))
        for case in args.case or cases:
            row, exercise = cases[case]
            for run in range(args.runs):
                files = {"cranos_root/cranos/guest.img": tmp / "guest.img",
                         "cranos_root/cranos/vmlinuz-cranos-app": args.app_kernel,
                         "cranos_root/cranos/vmlinuz-cranos-storage": args.storage_kernel}
                if case in LATER_DAY:
                    files["cranos_root/cranos/snapshots.img"] = tmp / "snapshots.img"
                data = tmp / "data.img"
                build_ext4_with_files(data, files)
                (tmp / "LINUX.CFG").write_text(row)
                build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG,
                            extra_esp_files=[(name, str(tmp / name)) for name in ("CRANOSBL.CPO", "STORAGE.CPO", "LINUX.CFG")])
                disk, more = None, ()
                if case in ("fault", "silent"):
                    build_ext4_with_files(tmp / "second.img", {"cranos_root/other/file": tmp / "LINUX.CFG"})
                    disk = FaultDisk(tmp / "second.img", tmp / f"disk{run}-{case}")
                    more = (disk.uri,)
                    (tmp / "serial.log").unlink(missing_ok=True)
                    threading.Thread(target=break_disk, args=(disk, case, tmp / "serial.log"), daemon=True).start()
                if case == "nodisk":
                    data.unlink()
                    with data.open("xb") as file:
                        file.truncate(64 << 20)
                if case in LATER_DAY:
                    run_boot(tmp, data, (), None, args.capture / f"{case}-{run}-before.log", save_linux)

                def work(boot, log):
                    if case == "restart":
                        boot.until("the start of the service", lambda: LAUNCH in boot.text())
                        restart(boot)
                    else:
                        exercise(boot, not args.no_check)
                run_boot(tmp, data, more, disk, args.capture / f"{case}-{run}.log", work)
                if case == "restart":
                    state = subprocess.run(["debugfs", "-R", "stats -h", f"{data}?offset=1048576"], capture_output=True, text=True).stdout
                    assert "needs_recovery" not in state and re.search(r"state:\s+clean\b", state), state
                print(f"PASS {case}", flush=True)


if __name__ == "__main__":
    main()
