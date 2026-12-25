#!/usr/bin/env python3
"""Measure the start of a Linux program with several EFI files in turns (#415 point 137).

Each boot starts one program `--starts` times as Temporary and as often with its kept memory. A Temporary
start is a fork of the prepared Linux. A start with kept memory is a fork of the program from its last close.
The first start with a home is a fork of the prepared Linux too, so it does not count. The time goes from the
click to the first picture. The program is a calculator with a folder home.

The EFI files take turns, and each second round goes the other way round: old new, new old. The output has
for each kind the median, the quartiles, the slowest start and the median of `cow_faults`. This number is
the count of pages of 2 MiB that a session copied until its end.

With `--limit 5` the program ends with status 1 when a median of the second EFI is more than 5 percent above
the median of the first one. A start without a picture in 60 s ends the program too.

The host needs KVM with nested AMD SVM and nothing else to do.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
from statistics import median, quantiles
import sys
import tempfile
import time

from cranos_ctl import CranosClient
from linux_guest import start_entry, surfaces
from make_usb_image import build_image
from test_home_files_boot import build_guest
from test_pooled_vfs_boot import NET_CFG, build_initrd, build_storage_initrd, start_qemu, wait_storage_ready
from test_rust_app import Desktop
from test_uefi_vm_boot import build_ext4_with_files

PROGRAM = "#!/bin/bash\nexec /usr/bin/xcalc -geometry 540x580+10+60\n"
PREPARED = "[linux-base] ready in RAM"
ENDED = re.compile(r"\[guest-app-snap\] '[^']*' restored from '([^']+)' .*?cow_faults=(\d+)")
KINDS = {"temporary": False, "kept": True}


def wait_for(what, ready, seconds=60, pause=0.05):
    end = time.monotonic() + seconds
    while not (value := ready()):
        assert time.monotonic() < end, f"no {what} after {seconds} s"
        time.sleep(pause)
    return value


def start(desktop, saved):
    """Return the milliseconds from the click to the first picture."""
    known = surfaces(desktop.get("/vm/window"))
    began = time.monotonic()

    def picture():
        window = desktop.get("/vm/window")
        return window.get("presented") and window["surface_id"] not in known and window["surface_id"]

    surface = start_entry(desktop, 0, saved=saved, wait=lambda: wait_for("picture", picture, pause=0.004))
    took = (time.monotonic() - began) * 1000
    # The program goes on for a moment, so the count has the same work in each session.
    time.sleep(2)
    desktop.post("/desktop", dict(action="close", app="guest", surface_id=surface))
    wait_for("end of the program", lambda: surface not in surfaces(desktop.get("/vm/window")))
    time.sleep(3)
    return took


def boot(tmp, starts, keep):
    proc, port, log = start_qemu(tmp, tmp / "esp.img", tmp / "data.img", cpus=8, memory_mib=12288)
    try:
        desktop = Desktop(CranosClient("127.0.0.1", port), tmp)
        text = lambda: log.read_text(errors="replace")
        wait_for("prepared Linux", lambda: PREPARED in text(), 120)
        wait_storage_ready(desktop)
        times, copies = {}, {}
        for kind, saved in KINDS.items():
            if saved:
                start(desktop, True)
            before = len(text())
            times[kind] = [start(desktop, saved) for _ in range(starts)]
            copies[kind] = [int(count) for _, count in ENDED.findall(text()[before:])]
        return times, copies
    finally:
        proc.terminate()
        proc.wait(30)
        shutil.copyfile(log, keep)


def numbers(values):
    if not values:
        return "none"
    low, _, high = quantiles(values, n=4) if len(values) > 1 else (values[0],) * 3
    return f"median {median(values):.0f} ({low:.0f} to {high:.0f}), most {max(values):.0f}, {len(values)} values"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--efi", required=True, type=Path, nargs="+", help="the EFI files, the old one first")
    for option in ("app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--work", type=Path, help="folder for the temporary disks")
    parser.add_argument("--starts", type=int, default=6, help="starts of each kind in one boot")
    parser.add_argument("--rounds", type=int, default=2, help="boots of each EFI")
    parser.add_argument("--limit", type=float, help="percent that the last EFI can be slower than the first one")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    times = {efi: {kind: [] for kind in KINDS} for efi in args.efi}
    copies = {efi: {kind: [] for kind in KINDS} for efi in args.efi}
    with tempfile.TemporaryDirectory(prefix="cranos-starts-", dir=args.work) as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        build_guest(tmp / "guest.img", {"measured": PROGRAM}, ())
        (tmp / "LINUX.CFG").write_text("guest measured+home=dir:/vol0/homes/measured Calculator\n")
        for number in range(args.rounds):
            for efi in args.efi[::-1] if number % 2 else args.efi:
                build_ext4_with_files(tmp / "data.img", {
                    "cranos_root/cranos/guest.img": tmp / "guest.img",
                    "cranos_root/cranos/vmlinuz-cranos-app": args.app_kernel,
                    "cranos_root/cranos/vmlinuz-cranos-storage": args.storage_kernel})
                build_image(str(efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
                    (name, str(tmp / name)) for name in ("CRANOSBL.CPO", "STORAGE.CPO", "LINUX.CFG")])
                took, copied = boot(tmp, args.starts, args.capture / f"{efi.stem}-{number}.log")
                for kind in KINDS:
                    times[efi][kind] += took[kind]
                    copies[efi][kind] += copied[kind]
                    print(f"  {efi.stem} boot {number} {kind}: {' '.join(f'{ms:.0f}' for ms in took[kind])} ms, "
                          f"copies {copied[kind]}", flush=True)
    for kind in KINDS:
        for efi in args.efi:
            print(f"{kind} {efi.stem}: ms {numbers(times[efi][kind])}; cow_faults {numbers(copies[efi][kind])}")
    (args.capture / "starts.json").write_text(json.dumps(
        {efi.stem: dict(ms=times[efi], cow_faults=copies[efi]) for efi in args.efi}, indent=1))
    slow = False
    for kind in KINDS:
        old, new = (median(times[efi][kind]) for efi in (args.efi[0], args.efi[-1]))
        change = (new / old - 1) * 100
        slow |= args.limit is not None and change > args.limit
        print(f"{kind}: the median of {args.efi[-1].stem} is {change:+.1f} percent against {args.efi[0].stem}")
    if slow:
        sys.exit(f"FAIL more than {args.limit:g} percent slower")
    print("PASS LINUX STARTS")


if __name__ == "__main__":
    main()
