#!/usr/bin/env python3
"""Delete and replace files of a saved home while a Linux program has them open or mapped.

files   test_home_files.c runs in a folder home and in a mounted folder. Every check must pass. The
        folder with the hidden files must be gone at the end. A file that an earlier guest left there
        must go at the start. A new one in the mounted folder must stay, because another guest can use it.
        The guest asks for a name until CranOS makes the file. It must see the file after one second at
        the latest, because it keeps the answer for a missing name for one second.
memory  A program has a deleted file open. A click closes its window and CranOS keeps its memory. After
        the next start the program must still read the file. Its end must delete the file.

The test needs KVM with nested AMD SVM, Arch Linux packages for the guest image and guest kernels.
"""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from test_pooled_vfs_boot import (
    NET_CFG, SCRIPTS, CranosClient, Desktop, build_data_disk, build_image, build_initrd,
    build_storage_initrd, linux_build, live_bytes, start_entry, start_qemu, vfs, wait_app_released,
    wait_present, wait_storage_ready,
)

HIDDEN = ".cran-save-open"
HOME, DOCS = "/vol0/homes/files", "/vol0/docs"
FILES = """#!/bin/bash
cd "$HOME" && echo yes >asked
while [[ ! -e from-files ]]; do sleep .02; done
echo yes >seen
cd "$HOME" && /mnt/home_files 2>in-home
cd /host/docs && /mnt/home_files 2>"$HOME/in-mount"
echo done >"$HOME/done"
# An error ends the guest. After a normal end the guest waits for the next program.
exit 3
"""
# A shell keeps the deleted file open beside the window. It answers after the next start.
MEMORY = """#!/bin/bash
cd "$HOME" && echo "text of a deleted file" >held && exec 5<held && rm held && echo yes >deleted
{ while [[ ! -e ask ]]; do sleep .2; done; cat <&5 >answer; } &
exec 5<&-
exec /usr/bin/xcalc -geometry 540x580+10+60
"""


def build_guest(out, programs, commands):
    """Programs with a window need the X11 bridge of the calculator."""
    with tempfile.TemporaryDirectory(prefix="cranos-files-", dir=out.parent) as directory:
        temp = Path(directory)
        tree = temp / "tree"
        image = linux_build.Image(tree)
        image.base(temp)
        image.calculator()
        for source, name in ((SCRIPTS / "linux_app/vfs_ro.c", "vfs_ro"), (SCRIPTS / "test_home_files.c", "home_files")):
            subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", source, "-o", temp / name], check=True)
            image.binary(temp / name, name)
        for command in commands:
            image.binary(f"/usr/bin/{command}")
        for marker in ("cran-vfs-ro-v1", "cran-vfs-daemon-v1"):
            image.write(f"etc/{marker}", "1\n")
        for name, text in programs.items():
            image.write(f"apps/{name}.sh", text)
            (tree / f"apps/{name}.sh").chmod(0o755)
            if "xcalc" in text:
                shutil.copyfile(tree / "apps/calc.x11", tree / f"apps/{name}.x11")
        size = sum(p.stat().st_size for p in tree.rglob("*") if p.is_file()) + (128 << 20)
        with out.open("xb") as file:
            file.truncate(size >> 20 << 20)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-d", tree, out], check=True)


def names(d, folder):
    reply = vfs(d, "readdir", folder)
    return [entry["name"] for entry in reply["entries"]] if reply["ok"] else None


def must(reply):
    assert reply["ok"], reply
    return reply


def wait(what, seconds, condition):
    end = time.monotonic() + seconds
    while not (found := condition()):
        assert time.monotonic() < end, f"no {what}"
        time.sleep(0.2)
    return found


def text(d, path):
    reply = vfs(d, "read", path)
    return reply["text"] if reply["ok"] else None


def files(d):
    now = int(time.time())
    vfs(d, "mkdir", "/vol0/homes")
    for folder in (HOME, DOCS):
        must(vfs(d, "mkdir", folder))
        must(vfs(d, "mkdir", f"{folder}/{HIDDEN}"))
        must(vfs(d, "write", f"{folder}/{HIDDEN}/{now:x}-1f-1", "left by another guest"))
    start_entry(d, 0, saved=True)
    wait("question of the guest", 30, lambda: text(d, f"{HOME}/asked"))
    time.sleep(0.5)
    must(vfs(d, "write", f"{HOME}/from-files", "a new file"))
    began = time.monotonic()
    wait("answer of the guest", 20, lambda: text(d, f"{HOME}/seen"))
    seen = time.monotonic() - began
    print(f"  the guest sees a new file of CranOS after {seen:.1f} s", flush=True)
    wait("end of the checks", 90, lambda: text(d, f"{HOME}/done"))
    wait("end of the guest", 20, lambda: not d.get("/vm/window")["active"])
    faults = [] if seen < 2 else [f"the guest sees a new file only after {seen:.1f} s"]
    for place in ("in-home", "in-mount"):
        results = re.findall(r"REPORT ([a-z-]+)=([^\n]*)", text(d, f"{HOME}/{place}"))
        print(f"  {place}: " + ", ".join(f"{name} {result}" for name, result in results), flush=True)
        assert len(results) == 10, text(d, f"{HOME}/{place}")
        faults += [f"{place} {name}: {result}" for name, result in results if not result.endswith("ok")]
    if names(d, f"{HOME}/{HIDDEN}") is not None:
        faults.append(f"hidden files in the home: {names(d, f'{HOME}/{HIDDEN}')}")
    if names(d, f"{DOCS}/{HIDDEN}") != [f"{now:x}-1f-1"]:
        faults.append(f"hidden files in the mounted folder: {names(d, f'{DOCS}/{HIDDEN}')}")
    return faults


def memory(d):
    home, idle = "/vol0/homes/memory", live_bytes(d)
    surface = start_entry(d, 1, saved=True)
    wait_present(d, surface, max_rtt_ms=5000)
    wait("deleted file", 20, lambda: text(d, f"{home}/deleted"))
    assert "held" not in names(d, home)
    if len(names(d, f"{home}/{HIDDEN}") or ()) != 1:
        return ["the open file is gone from the disk"]
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": surface})
    wait_app_released(d, idle)
    kept = [snapshot["name"] for snapshot in d.get("/vm/snapshots")["snapshots"]]
    assert any("memory" in name for name in kept), kept
    assert len(names(d, f"{home}/{HIDDEN}")) == 1
    surface = start_entry(d, 1, saved=True)
    wait_present(d, surface, max_rtt_ms=5000)
    must(vfs(d, "write", f"{home}/ask", "now"))
    answer = wait("answer of the program", 20, lambda: text(d, f"{home}/answer"))
    faults = [] if answer == "text of a deleted file\n" else [f"the program reads {answer!r}"]
    end = time.monotonic() + 10
    while names(d, f"{home}/{HIDDEN}") is not None and time.monotonic() < end:
        time.sleep(0.2)
    if names(d, f"{home}/{HIDDEN}") is not None:
        faults.append("the hidden file stays after its last use")
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": surface})
    return faults


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + option, required=True, type=Path)
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-files-boot-") as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        build_guest(tmp / "guest.img", {"files": FILES, "memory": MEMORY}, ("cat", "rm", "sleep"))
        (tmp / "LINUX.CFG").write_text(
            f"guest files+home=dir:{HOME}+mount=docs={DOCS}:rw Open Files\n"
            "guest memory+home=dir:/vol0/homes/memory Memory\n")
        build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
            (name, str(tmp / name)) for name in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])
        build_data_disk(tmp / "guest.img", tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel)
        process, port, log = start_qemu(tmp, tmp / "esp.img", tmp / "data.img", cpus=4)
        faults = []
        try:
            desktop = Desktop(CranosClient("127.0.0.1", port), args.capture)
            wait_storage_ready(desktop)
            for case in (files, memory):
                found = case(desktop)
                print(f"{'FAIL' if found else 'PASS'} {case.__name__}: {found or 'every file kept its content'}", flush=True)
                faults += found
        finally:
            shutil.copyfile(log, args.capture / "serial.log")
            process.terminate()
            process.wait()
    assert not faults, faults
    print("PASS deleted and replaced files live until their last use")


if __name__ == "__main__":
    main()
