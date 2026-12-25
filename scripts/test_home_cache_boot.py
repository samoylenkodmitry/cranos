#!/usr/bin/env python3
"""A guest keeps the writes of its programs for a moment and sends them together.

This happens in each folder home that no other guest can change. Each case runs a program of test_home_cache.c.
With --today the same cases show an EFI image from before this change.

log    A program writes 20000 short lines. The desktop must get far fewer requests.
save   The power goes away while a program makes files and saves some of them. Each file must be on the
       disk when its save returned before the cut. Another program saves nothing. It can lose the last 35 s,
       as a program on a disk of Linux.
files  A program writes a line each millisecond. Files must see it after 1.9 s at the latest. The program must
       see a new file of the person after 2 s at the latest.
change The person changes a closed file of a running program. The program must read the whole new text.
end    A guest ends without a word in the middle of its changes. It can lose the last 1.6 s.
keep   CranOS keeps the memory of the program. Each line that the program wrote before must be in the file.
both   A program has a home, and a second guest mounts the same folder. Each must see each closed file of the
       other soon.
sizes  A program reads its files while Linux in the guest has not sent all their writes. One process writes a log, and
       another one reads it to the end. Each text must be right.
full   A program makes files without a save, and another one takes the rest of the disk. Each file must be whole
       when the program heard of no error.

The test needs KVM with nested AMD SVM, Arch Linux packages for the guest image and guest kernels.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from fault_disk import FaultDisk
from linux_guest import live_bytes, surfaces
from test_home_files_boot import must, text, wait
from test_pooled_vfs_boot import (
    NET_CFG, SCRIPTS, CranosClient, Desktop, build_data_disk, build_image, build_initrd,
    build_storage_initrd, linux_build, start_entry, start_qemu, vfs, wait_app_released, wait_present,
    wait_storage_ready,
)

HOMES, SHARED = "/vol0/homes", "/vol0/shared"
ROWS = {"log": "log", "save": "save", "files": "ticks", "change": "change", "end": "end", "keep": "ticks",
        "old": "ticks", "sizes": "sizes", "full": "full", "fill": "fill"}
LINE = 23
# Linux writes a change to the disk 30 s later. It looks for old changes every 5 s.
LINUX_LOSS_MS = 35000


def build_guest(out):
    with tempfile.TemporaryDirectory(prefix="cranos-cache-", dir=out.parent) as directory:
        temp = Path(directory)
        tree = temp / "tree"
        image = linux_build.Image(tree)
        image.base(temp)
        image.calculator()
        for source, name, more in ((SCRIPTS / "linux_app/vfs_ro.c", "vfs_ro", ()),
                                   (SCRIPTS / "test_home_cache.c", "home_cache", ("-pthread", "-lX11"))):
            subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", source, "-o", temp / name, *more], check=True)
            image.binary(temp / name, name)
        for marker in ("cran-vfs-ro-v1", "cran-vfs-daemon-v1"):
            image.write(f"etc/{marker}", "1\n")
        for name, work in [*((case, f'"$HOME" {work}') for case, work in ROWS.items()),
                           ("a", '"$HOME" both a'), ("b", "/host/work both b")]:
            image.write(f"apps/{name}.sh", f"#!/bin/bash\nexec /mnt/home_cache {work}\n")
            (tree / f"apps/{name}.sh").chmod(0o755)
            shutil.copyfile(tree / "apps/calc.x11", tree / f"apps/{name}.x11")
        size = sum(p.stat().st_size for p in tree.rglob("*") if p.is_file()) + (128 << 20)
        with out.open("xb") as file:
            file.truncate(size >> 20 << 20)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-d", tree, out], check=True)


def entries(d, folder):
    return {entry["name"]: entry["size"] for entry in must(vfs(d, "readdir", folder))["entries"]}


def content(name):
    return ((name + "\n") * 4096)[:4096]


def requests(d):
    return sum(d.get("/storage/service")["file_requests"].values())


def start(d, name, seen=None, saved=True):
    """Start the program of a case. Wait for its window or for its first file. A temporary start has another home."""
    index = next(i for i, e in enumerate(d.get("/config")["catalog"]) if e["program"] == name)
    surface = start_entry(d, index, saved=saved)
    if seen:
        wait(f"start of {name}", 40, lambda: vfs(d, "stat", seen)["ok"])
    else:
        wait_present(d, surface, max_rtt_ms=5000)
    return surface


def close(d, surface, idle, *others):
    # CranOS closes only the window in front.
    for number in (surface, *others):
        d.post("/desktop", {"action": "focus", "app": "guest", "surface_id": number})
        wait("window in front", 10, lambda: d.get("/vm/window")["surface_id"] == number)
        d.post("/desktop", {"action": "close", "app": "guest", "surface_id": number})
        wait("end of the window", 20, lambda: number not in surfaces(d.get("/vm/window")))
    if idle is not None:
        wait_app_released(d, idle)


def whole(d, folder):
    fault = text(d, f"{folder}/broken")
    assert not fault, f"{folder}: {fault}"


def log(d, today):
    home, idle = f"{HOMES}/log", live_bytes(d)
    before = requests(d)
    surface = start(d, "log", seen=f"{home}/log-done")
    made = requests(d) - before
    whole(d, home)
    assert text(d, f"{home}/log").splitlines() == [f"line {i:08}" for i in range(1, 20001)]
    close(d, surface, idle)
    print(f"  20000 writes took {made} requests", flush=True)
    assert made < 2000 or today, "each write is one request"


def change(d, today):
    home, idle = f"{HOMES}/change", live_bytes(d)
    surface = start(d, "change", seen=f"{home}/echo")
    longest = 0
    for new in ("a much longer text\n" * 150, "short", "SHORT", "x" * 4096, "letter of the person"):
        must(vfs(d, "write", f"{home}/letter", new))
        began = time.monotonic()
        wait(f"text with {len(new)} bytes", 5, lambda: text(d, f"{home}/echo") == new)
        longest = max(longest, time.monotonic() - began)
        # The next change must have another time.
        time.sleep(1.1)
    print(f"  the program sees a new text of its file after {longest:.1f} s at the latest", flush=True)
    must(vfs(d, "write", f"{home}/stop", "now"))
    wait("last words of the program", 20, lambda: vfs(d, "stat", f"{home}/stopped")["ok"])
    whole(d, home)
    assert text(d, f"{home}/letter") == "letter of the person end"
    close(d, surface, idle)


def files(d, today):
    home, idle = f"{HOMES}/files", live_bytes(d)
    surface = start(d, "files", seen=f"{home}/ticks")
    late = []
    began = time.monotonic()
    while (now := time.monotonic()) < began + 8:
        size = must(vfs(d, "stat", f"{home}/ticks"))["size"]
        late.append((now - began) * 1000 - size // LINE)
        time.sleep(0.003)
    old = max(late) - min(late)
    print(f"  Files sees the lines of the program after {old:.0f} ms at the latest", flush=True)
    must(vfs(d, "write", f"{home}/stop", "now"))
    began = time.monotonic()
    wait("answer to a new file", 20, lambda: vfs(d, "stat", f"{home}/stopped")["ok"])
    seen = time.monotonic() - began
    print(f"  the program sees a new file of the person after {seen:.1f} s", flush=True)
    whole(d, home)
    lines = text(d, f"{home}/ticks").splitlines()
    assert [int(line.split()[0]) for line in lines] == list(range(1, len(lines) + 1)), "a line is missing"
    close(d, surface, idle)
    assert old < 1900 and seen < 2, (old, seen)


def end(d, today):
    home = f"{HOMES}/end"
    start(d, "end", seen=f"{home}/ticks")
    wait("end of the guest", 30, lambda: not d.get("/vm/window")["active"])
    time.sleep(1)
    lines = text(d, f"{home}/ticks").splitlines()
    assert [int(line.split()[0]) for line in lines] == list(range(1, len(lines) + 1)), "a line is missing"
    print(f"  the end of a guest without a word loses the last {4000 - len(lines)} ms", flush=True)
    assert len(lines) >= (4000 if today else 2400), len(lines)


def keep(d, today):
    home, idle = f"{HOMES}/keep", live_bytes(d)
    surface = start(d, "keep", seen=f"{home}/ticks")
    before = 0
    for turn in range(3):
        time.sleep(1.5)
        close(d, surface, idle)
        kept = must(vfs(d, "stat", f"{home}/ticks"))["size"] // LINE
        time.sleep(2)
        assert must(vfs(d, "stat", f"{home}/ticks"))["size"] // LINE == kept, "a kept program writes"
        surface = start(d, "keep")
        wait("next line of the program", 30, lambda: must(vfs(d, "stat", f"{home}/ticks"))["size"] // LINE > kept + 600)
        lines = [[int(part) for part in line.split()] for line in text(d, f"{home}/ticks").splitlines()]
        assert [line[0] for line in lines] == list(range(1, len(lines) + 1)), "a line is missing, or the program started again"
        last = max(range(before + 1, len(lines)), key=lambda i: lines[i][1] - lines[i - 1][1])
        print(f"  the memory has line {last}, the file had line {kept}, "
              f"the pause was {(lines[last][1] - lines[last - 1][1]) / 1000:.1f} s", flush=True)
        assert last == kept, "a line was only in the kept memory"
        before = kept
    must(vfs(d, "write", f"{home}/stop", "now"))
    wait("answer to a new file", 20, lambda: vfs(d, "stat", f"{home}/stopped")["ok"])
    whole(d, home)
    close(d, surface, idle)


def both(d, today):
    idle = live_bytes(d)
    must(vfs(d, "mkdir", SHARED))
    first = start(d, "a", seen=f"{SHARED}/a-0001")
    # This program has no home. It has only the folder of the first one, so CranOS refuses a start with a saved home.
    second = start(d, "b", seen=f"{SHARED}/b-0001", saved=False)
    wait("end of both programs", 120, lambda: {"a-done", "b-done"} <= entries(d, SHARED).keys() or
         (whole(d, SHARED) and False))
    whole(d, SHARED)
    longest = max(int(text(d, f"{SHARED}/{letter}-done")) for letter in "ab")
    print(f"  each program sees a file of the other after {longest / 1000:.1f} s at the latest", flush=True)
    for letter in "ab":
        assert text(d, f"{SHARED}/{letter}-0060") == content(f"{letter}-0060")
    close(d, second, idle, first)


def sizes(d, today):
    home, idle = f"{HOMES}/sizes", live_bytes(d)
    surface = start(d, "sizes")
    wait("end of the checks", 60, lambda: vfs(d, "stat", f"{home}/sizes-done")["ok"] or (whole(d, home) and False))
    whole(d, home)
    print(f"  {text(d, f'{home}/sizes-done').strip()} reads of a growing log", flush=True)
    close(d, surface, idle)


def full(d, today):
    home = f"{HOMES}/full"
    first = start(d, "fill", seen=f"{HOMES}/fill/big")
    second = start(d, "full", seen=f"{home}/part-0100")
    must(vfs(d, "write", f"{HOMES}/fill/go", "now"))
    # The file has its text when the disk has a place for it again.
    wait("end of the space", 90, lambda: text(d, f"{home}/full-done") or (whole(d, home) and False))
    count, error = text(d, f"{home}/full-done").split(maxsplit=1)
    found = entries(d, home)
    sizes = {name: found.get(name) for name in (f"part-{i:04}" for i in range(1, int(count) + 1))}
    lost = [name for name, size in sizes.items() if size != 65536]
    print(f"  the program made {count} files and then heard: {error.strip()}. {len(lost)} files are lost", flush=True)
    whole(d, home)
    must(vfs(d, "unlink", f"{HOMES}/fill/big"))
    # The storage service keeps memory after so many writes, so there is no number to compare.
    close(d, second, None, first)
    assert not lost, lost[:9]


def save(d, disk):
    """Cut the power. Returns the number of the last save that had returned, and the lines of the other program."""
    home = f"{HOMES}/save"
    start(d, "old", seen=f"{HOMES}/old/ticks")
    time.sleep(LINUX_LOSS_MS / 1000 + 12)
    start(d, "save", seen=f"{home}/saved-00040")
    time.sleep(0.137)
    saved = max(int(name[6:]) for name in entries(d, home) if name.startswith("saved-"))
    lines = must(vfs(d, "stat", f"{HOMES}/old/ticks"))["size"] // LINE
    lost = disk.cut_power()
    print(f"  the disk lost {lost} sectors after {saved // 4} saves", flush=True)
    return saved, lines


def after_the_cut(tmp, saved, lines):
    """The files on the disk after the repair of its journal, as a mount does it."""
    part = tmp / "part.img"
    size = subprocess.run(["sfdisk", "--json", tmp / "data.img"], check=True, capture_output=True, text=True).stdout
    first = json.loads(size)["partitiontable"]["partitions"][0]
    subprocess.run(["dd", f"if={tmp / 'data.img'}", f"of={part}", "bs=512", f"skip={first['start']}",
                    f"count={first['size']}", "status=none", "conv=sparse"], check=True)
    done = subprocess.run(["e2fsck", "-fp", part], capture_output=True, text=True)
    assert done.returncode in (0, 1), done.stdout + done.stderr
    for number in range(4, saved + 1, 4):
        name = f"file-{number:05}"
        found = subprocess.run(["debugfs", "-R", f"cat /homes/save/{name}", part], check=True, capture_output=True, text=True)
        assert found.stdout == content(name), f"{name} is not on the disk, and its save returned: {found.stdout[:60]!r}"
    print(f"  each of the {saved // 4} saved files is on the disk", flush=True)
    found = subprocess.run(["debugfs", "-R", "cat /homes/old/ticks", part], check=True, capture_output=True).stdout
    # Linux writes whole pages. A program that goes on with its file can leave zeros in the last page.
    whole_lines = found.rstrip(b"\0")
    assert len(found) - len(whole_lines) < 4096, "more than the last page has zeros"
    numbers = [int(line.split()[0]) for line in whole_lines.splitlines(keepends=True) if line.endswith(b"\n")]
    assert numbers == list(range(1, len(numbers) + 1)), "a line is missing"
    lost = lines - len(numbers)
    print(f"  a program without a save had {lines} lines and lost the last {lost / 1000:.1f} s", flush=True)
    assert lost < LINUX_LOSS_MS


CASES = {case.__name__: case for case in (log, files, change, end, keep, both, sizes, full)}


def boot(args, tmp, cases, cut):
    build_initrd(tmp / "CRANOSBL.CPO")
    build_storage_initrd(tmp / "STORAGE.CPO")
    build_guest(tmp / "guest.img")
    fresh = "#keep-memory=off\n"
    rows = [f"{'' if case == 'keep' else fresh}guest {case}+home=dir:{HOMES}/{case} {case.title()}\n"
            for case in ROWS]
    rows += [f"{fresh}guest a+home=dir:{SHARED} Both a\n", f"{fresh}guest b+mount=work={SHARED}:rw Both b\n"]
    (tmp / "LINUX.CFG").write_text("".join(rows))
    build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
        (name, str(tmp / name)) for name in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])
    build_data_disk(tmp / "guest.img", tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel)
    disk = FaultDisk(tmp / "data.img", tmp / "disk") if cut else None
    process, port, log = start_qemu(tmp, tmp / "esp.img", disk.uri if disk else tmp / "data.img", cpus=args.cpus)
    saved = None
    try:
        d = Desktop(CranosClient("127.0.0.1", port), args.capture)
        wait_storage_ready(d)
        vfs(d, "mkdir", HOMES)
        for name in ROWS:
            must(vfs(d, "mkdir", f"{HOMES}/{name}"))
        for name in cases:
            print(f"case {name}", flush=True)
            try:
                CASES[name](d, args.today)
            except Exception:
                print(d.get("/vm/window"), {folder: entries(d, f"{HOMES}/{folder}") for folder in ROWS}, flush=True)
                (args.capture / f"{name}.bmp").write_bytes(d.client.get("/screen.bmp?scale=1", timeout=45)[0])
                raise
        if cut:
            print("case save", flush=True)
            saved = save(d, disk)
    finally:
        shutil.copyfile(log, args.capture / ("cut.log" if cut else "serial.log"))
        process.terminate()
        process.wait()
    if cut:
        disk.close()
        after_the_cut(tmp, *saved)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--today", action="store_true", help="the EFI image sends each write alone")
    parser.add_argument("--case", choices=[*CASES, "save"], action="append", help="run only this case")
    parser.add_argument("--cpus", type=int, default=6)
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    chosen = args.case or [*CASES, "save"]
    cases = [name for name in chosen if name != "save"]
    for cut in (False, True):
        if cases if not cut else "save" in chosen:
            with tempfile.TemporaryDirectory(prefix="cranos-cache-boot-") as directory:
                boot(args, Path(directory), [] if cut else cases, cut)
    print("PASS the writes of a home reach the disk in time")


if __name__ == "__main__":
    main()
