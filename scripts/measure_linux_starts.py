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

On a real computer the program measures the CranOS that runs there:

    measure_linux_starts.py --host ADDRESS --program "Shared Pages" --name old-1 --capture DIR
    measure_linux_starts.py --old DIR/old-1.json DIR/old-2.json --new DIR/new-1.json DIR/new-2.json --limit 5

It starts this program of the launcher 6 times of each kind. Two boots of one EFI differ by some percent, so
measure each EFI in two boots: old, new, new, old. A token comes from CRANOS_TOKEN.
"page_waits" is the state of the last start: how often a change of the page table waited for the other
processors of the guest, the sum of these waits and the longest one in microseconds.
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


def start(desktop, saved, index=0):
    """Return the milliseconds from the click to the first picture."""
    known = surfaces(desktop.get("/vm/window"))
    began = time.monotonic()

    def picture():
        window = desktop.get("/vm/window")
        return window.get("presented") and window["surface_id"] not in known and window["surface_id"]

    surface = start_entry(desktop, index, saved=saved, wait=lambda: wait_for("picture", picture, pause=0.004))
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


def measure_computer(args):
    host, _, port = args.host.partition(":")
    desktop = Desktop(CranosClient(host, int(port or 8080)), args.capture)
    labels = [entry["label"] for entry in desktop.get("/config")["catalog"]]
    index = labels.index(args.program)
    found = {}
    for kind, saved in KINDS.items():
        if saved:
            start(desktop, True, index)
        times, waits = [], []
        for _ in range(args.starts):
            times.append(start(desktop, saved, index))
            waits.append(desktop.get("/vm/status").get("page_waits"))
        found[kind] = dict(ms=times, page_waits=waits)
        print(f"{kind} {args.name}: ms {numbers(times)}; page_waits {waits}", flush=True)
    (args.capture / f"{args.name}.json").write_text(json.dumps(found, indent=1))


def compare(old, new, limit):
    """Return true when a median of `new` is above the limit."""
    slow = False
    for kind in KINDS:
        before, after = median(old[kind]), median(new[kind])
        change = (after / before - 1) * 100
        slow |= limit is not None and change > limit
        print(f"{kind}: median {before:.0f} ms, then {after:.0f} ms, {change:+.1f} percent")
    return slow


def numbers(values):
    if not values:
        return "none"
    low, _, high = quantiles(values, n=4) if len(values) > 1 else (values[0],) * 3
    return f"median {median(values):.0f} ({low:.0f} to {high:.0f}), most {max(values):.0f}, {len(values)} values"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--efi", type=Path, nargs="+", help="the EFI files, the old one first")
    for option in ("app-kernel", "storage-kernel"):
        parser.add_argument("--" + option, type=Path)
    parser.add_argument("--capture", type=Path, help="folder for the logs and the numbers")
    parser.add_argument("--host", help="address[:port], measure the CranOS on this computer")
    parser.add_argument("--program", help="the name of the program in its launcher")
    parser.add_argument("--name", help="the name of the CranOS that runs there")
    parser.add_argument("--old", type=Path, nargs="+", help="files with numbers of --host")
    parser.add_argument("--new", type=Path, nargs="+", help="files to compare with them")
    parser.add_argument("--work", type=Path, help="folder for the temporary disks")
    parser.add_argument("--starts", type=int, default=6, help="starts of each kind in one boot")
    parser.add_argument("--rounds", type=int, default=2, help="boots of each EFI")
    parser.add_argument("--limit", type=float, help="percent that the last EFI can be slower than the first one")
    args = parser.parse_args()
    if args.old and args.new:
        old, new = ([json.loads(path.read_text()) for path in paths] for paths in (args.old, args.new))
        old, new = ({kind: [ms for boot in boots for ms in boot[kind]["ms"]] for kind in KINDS} for boots in (old, new))
        sys.exit(f"FAIL more than {args.limit:g} percent slower" if compare(old, new, args.limit) else 0)
    args.capture.mkdir(parents=True, exist_ok=True)
    if args.host:
        return measure_computer(args)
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
    if compare(times[args.efi[0]], times[args.efi[-1]], args.limit):
        sys.exit(f"FAIL more than {args.limit:g} percent slower")
    print("PASS LINUX STARTS")


if __name__ == "__main__":
    main()
