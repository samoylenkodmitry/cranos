#!/usr/bin/env python3
"""The processor of a guest gets the answers for its files without the desktop core.

test_home_requests.c writes and reads files of its home all the time while its window changes. CranOS
counts how each request ended. Most answers must come without the desktop core. The rest goes to the
desktop core, for example a request that needs the disk.

The test ends the guest in the middle of these requests in four ways. It closes the program and keeps
its memory, it closes a program without kept memory, it stops the storage service under a running
program, and it powers off the guest abruptly via HC_SHUTDOWN while another processor waits in a file
request. No file may be broken after that, and the program must go on.

The host needs KVM with nested AMD SVM, Arch Linux packages for the guest image and guest kernels.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from linux_guest import live_bytes
from test_home_files_boot import must, text, wait
from test_pooled_vfs_boot import (
    NET_CFG, SCRIPTS, CranosClient, Desktop, build_data_disk, build_image, build_initrd,
    build_storage_initrd, linux_build, start_entry, start_qemu, vfs, wait_app_released, wait_present,
    wait_storage_ready,
)

KEPT, PLAIN, ABRUPT = "/vol0/homes/kept", "/vol0/homes/plain", "/vol0/homes/abrupt"
CATALOG = (
    f"requests keeps+home=dir:{KEPT} Keeps\n"
    f"requests plain+mount=work={PLAIN}:rw Plain\n"
    f"requests abrupt+mount=work={ABRUPT}:rw Abrupt\n"
)
PROGRAM = """#!/bin/bash
exec /mnt/home_requests %s
"""


def build_guest(out):
    with tempfile.TemporaryDirectory(prefix="cranos-requests-", dir=out.parent) as directory:
        temp = Path(directory)
        tree = temp / "tree"
        image = linux_build.Image(tree)
        image.base(temp)
        image.calculator()
        for source, name, more in ((SCRIPTS / "linux_app/vfs_ro.c", "vfs_ro", ()),
                                   (SCRIPTS / "test_home_requests.c", "home_requests", ("-pthread", "-lX11"))):
            subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", source, "-o", temp / name, *more], check=True)
            image.binary(temp / name, name)
        for marker in ("cran-vfs-ro-v1", "cran-vfs-daemon-v1"):
            image.write(f"etc/{marker}", "1\n")
        for name, args in (("keeps", '"$HOME"'), ("plain", "/host/work"), ("abrupt", "/host/work abrupt")):
            image.write(f"apps/{name}.sh", PROGRAM % args)
            (tree / f"apps/{name}.sh").chmod(0o755)
            shutil.copyfile(tree / "apps/calc.x11", tree / f"apps/{name}.x11")
        size = sum(p.stat().st_size for p in tree.rglob("*") if p.is_file()) + (128 << 20)
        with out.open("xb") as file:
            file.truncate(size >> 20 << 20)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-d", tree, out], check=True)


def counts(d):
    found = d.get("/storage/service").get("file_requests")
    assert found, "the desktop core does all requests"
    return found


WORK_BYTES = 32 << 10
WORK_LINES = WORK_BYTES // 16


def rounds(d, folder, *, strict=False):
    """The number in each of the two files. Every line of a file must have the same text."""
    found = []
    for worker in "ab":
        raw = text(d, f"{folder}/work-{worker}")
        if strict:
            assert raw is not None, f"{folder}/work-{worker} is missing"
            encoded = raw.encode("utf-8")
            assert len(encoded) == WORK_BYTES, f"{folder}/work-{worker} has {len(encoded)} bytes, expected {WORK_BYTES}"
            split = raw.splitlines()
            assert len(split) == WORK_LINES, f"{folder}/work-{worker} has {len(split)} lines, expected {WORK_LINES}"
            lines = set(split)
        else:
            lines = set((raw or f"{worker} 0\n").splitlines())
        assert len(lines) == 1, f"{folder}/work-{worker} has {sorted(lines)[:4]}"
        name, number = lines.pop().split()
        assert name == worker, (name, worker)
        value = int(number)
        if strict:
            assert value >= 3, f"{folder}/work-{worker} only reached round {value}"
        found.append(value)
    fault = text(d, f"{folder}/broken")
    assert not fault, f"{folder}: {fault}"
    return found


def go_on(d, folder, seconds=30):
    """Wait until both threads have three new rounds."""
    old = rounds(d, folder)
    wait(f"new round in {folder}", seconds, lambda: all(new >= was + 3 for new, was in zip(rounds(d, folder), old)))


def starts(d, folder):
    return len((text(d, f"{folder}/starts") or "").splitlines())


def open_program(d, entry, saved, folder):
    surface = start_entry(d, entry, saved=saved)
    wait_present(d, surface, max_rtt_ms=5000)
    wait("start of the program", 20, lambda: text(d, f"{folder}/starts"))
    go_on(d, folder)
    return surface


def close(d, surface, idle):
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": surface})
    wait_app_released(d, idle)


def answers(d, few_cores):
    """Most answers come without the desktop core. With few cores the storage service needs the core of
    the program, so the desktop core gets more requests."""
    before, began = counts(d), time.monotonic()
    first = rounds(d, KEPT)
    time.sleep(10)
    seconds = time.monotonic() - began
    ends = {name: count - before[name] for name, count in counts(d).items()}
    made = sum(rounds(d, KEPT)) - sum(first)
    print(f"  {made / seconds:.1f} rounds each second, ends of the requests: {ends}", flush=True)
    whole = sum(ends.values())
    if few_cores:
        assert ends["core_needed"], "the storage service never waited for the core of the program"
    else:
        assert ends["answered"] * 2 > whole, "the desktop core does most requests"
    assert ends["answered"], "the processor of the program got no answer"
    assert whole > ends["answered"], "no request went to the desktop core, so the test does not cover this way"


def restart_service(d, stay):
    reply = json.loads(d.client.post_json("/storage/service/stop", {}, timeout=60)[1])
    assert reply["ok"], reply
    wait("end of the storage service", 60, lambda: d.get("/storage/service")["state"] == "stopped")
    time.sleep(stay)
    wait_storage_ready(d)


def exercise(d, cycles, few_cores):
    must(vfs(d, "mkdir", "/vol0/homes"))
    must(vfs(d, "mkdir", KEPT))
    must(vfs(d, "mkdir", PLAIN))
    must(vfs(d, "mkdir", ABRUPT))
    idle = live_bytes(d)
    surface = open_program(d, 0, True, KEPT)
    answers(d, few_cores)
    for cycle in range(cycles):
        close(d, surface, idle)
        rounds(d, KEPT)
        surface = open_program(d, 0, True, KEPT)
        assert starts(d, KEPT) == 1, f"the program started again after close {cycle + 1}"
    print(f"  {cycles} closes with kept memory: the files are whole and the program goes on", flush=True)
    for cycle in range(cycles):
        restart_service(d, cycle % 2)
        go_on(d, KEPT, 60)
        assert starts(d, KEPT) == 1, f"the program ended with stop {cycle + 1} of the storage service"
    print(f"  {cycles} stops of the storage service: the files are whole and the program goes on", flush=True)
    close(d, surface, idle)
    for cycle in range(cycles):
        surface = open_program(d, 1, False, PLAIN)
        assert starts(d, PLAIN) == cycle + 1, "a temporary program has kept memory"
        # The program knows no request to close, so it ends in the middle of its work.
        close(d, surface, idle)
        rounds(d, PLAIN)
    print(f"  {cycles} closes without kept memory: the files are whole", flush=True)
    before_abrupt = counts(d)["stopped"]
    abrupt_cycles = max(cycles, 5)
    for cycle in range(abrupt_cycles):
        start_entry(d, 2, saved=False)
        wait(f"abrupt program start {cycle + 1}", 20, lambda: starts(d, ABRUPT) >= cycle + 1)
        wait_app_released(d, idle)
        assert starts(d, ABRUPT) == cycle + 1, f"abrupt run {cycle + 1} started {starts(d, ABRUPT)} times"
        rounds(d, ABRUPT, strict=True)
    stopped = counts(d)["stopped"] - before_abrupt
    print(
        f"  {abrupt_cycles} abrupt power-offs during file requests: {stopped} stopped in flight, files are whole",
        flush=True,
    )
    assert stopped > 0, f"no file request saw the abrupt guest stop: {counts(d)}"
    # Verify the storage service and normal programs still work cleanly after abrupt stops.
    surface = open_program(d, 0, True, KEPT)
    close(d, surface, idle)
    ends = counts(d)
    print(f"  all requests: {ends}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--cpus", type=int, default=6,
                        help="with 3 the program and the storage service share two cores. With fewer the "
                             "desktop core runs the program, and this way does not exist")
    args = parser.parse_args()
    if args.cpus < 3:
        parser.error("--cpus needs 3 or more")
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-requests-boot-") as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        build_guest(tmp / "requests.img")
        (tmp / "LINUX.CFG").write_text(CATALOG)
        build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
            (name, str(tmp / name)) for name in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])
        build_data_disk(tmp / "requests.img", tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel)
        process, port, log = start_qemu(tmp, tmp / "esp.img", tmp / "data.img", cpus=args.cpus)
        try:
            desktop = Desktop(CranosClient("127.0.0.1", port), args.capture)
            wait_storage_ready(desktop)
            exercise(desktop, args.cycles, args.cpus < 4)
        finally:
            shutil.copyfile(log, args.capture / "serial.log")
            process.terminate()
            process.wait()
    print("PASS the processor of a guest gets the answers for its files")


if __name__ == "__main__":
    main()
