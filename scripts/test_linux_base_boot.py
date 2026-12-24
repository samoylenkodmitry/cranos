#!/usr/bin/env python3
"""Start two unrelated images from one empty Linux checkpoint under nested AMD SVM.

The first boot runs no application. The second has no RAM from the first. Each
disk contains only one of the two launch scripts. Both write the same private
path, so a shared writable guest or a stale mounted root fails this test.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from cranos_ctl import CranosClient
from linux_guest import start_entry, surfaces
from make_usb_image import build_image
from test_base_template_boot import build_multi_image_disk
from test_close_copy_boot import wait_for
from test_pooled_vfs_boot import NET_CFG, build_initrd, build_storage_initrd, start_qemu, wait_present, wait_storage_ready
from test_rust_app import Desktop

sys.path.insert(0, str(Path(__file__).resolve().parent / "linux_app"))
from build import Image

KEY = "base:@linux"
NAMES = ("first", "second")


def make_program(tmp, name):
    root = tmp / name
    image = Image(root)
    image.base(tmp)
    image.calculator()
    image.write(f"apps/{name}.x11", "")
    image.write(f"apps/{name}.sh", f"""#!/bin/bash
set -eu
test ! -e /tmp/clone-owner
echo {name} >/tmp/clone-owner
exec /usr/bin/xcalc -geometry 540x580+285+60
""")
    path = tmp / f"{name}.img"
    with path.open("wb") as out:
        out.truncate(512 << 20)
    subprocess.run(["mkfs.ext4", "-q", "-F", "-d", root, path], check=True)
    shutil.rmtree(root)
    return path


def checkpoint(desktop):
    state = desktop.get("/vm/snapshots")
    return next((s for s in state["store"].get("slots", []) if s["app_key"] == KEY), None)


def launch(desktop, log, index, control=False):
    offset = log.stat().st_size
    start = time.monotonic()
    surface = start_entry(desktop, index)
    wait_present(desktop, surface, max_rtt_ms=3000, timeout_s=60)
    elapsed = time.monotonic() - start
    lines = log.read_bytes()[offset:].decode(errors="replace")
    if control:
        assert "forked '" not in lines and "launching" in lines, lines[-2000:]
        print(f"CONTROL {NAMES[index]} booted Linux, first frame after {elapsed:.3f} s", flush=True)
    else:
        assert f"forked '{KEY}'" in lines, lines[-2000:]
        print(f"PASS {NAMES[index]} used {KEY}, first frame after {elapsed:.3f} s", flush=True)
    return surface


def exercise(tmp, args, stored):
    proc, port, log = start_qemu(tmp, tmp / "esp.img", tmp / "data.img", cpus=8)
    try:
        desktop = Desktop(CranosClient("127.0.0.1", port), args.capture)
        wait_storage_ready(desktop)
        if args.control:
            assert not checkpoint(desktop)
            launch(desktop, log, 0, control=True)
            return
        if stored is None:
            slot = wait_for("diskless Linux on NVMe", lambda: checkpoint(desktop), 90)
            assert slot["home_write_seq"] == 0
            print(f"PASS stored {slot['mib']} MiB before any app ran", flush=True)
            return slot
        first = launch(desktop, log, 0)
        second = launch(desktop, log, 1)
        assert first != second and {first, second} <= surfaces(desktop.get("/vm/window"))
        desktop.post("/desktop", dict(action="quit", app="guest", surface_id=first))
        wait_for("first exit", lambda: first not in surfaces(desktop.get("/vm/window")))
        assert second in surfaces(desktop.get("/vm/window"))
        assert checkpoint(desktop) == stored
        trace = log.read_text(errors="replace")
        assert "[linux-base] preparing" not in trace, trace[-2000:]
        assert trace.count(f"forked '{KEY}'") == 2
        print("PASS two independent containers after power-off, zero new Linux boots", flush=True)
    finally:
        proc.terminate()
        proc.wait(timeout=20)
        shutil.copyfile(log, args.capture / ("cold.log" if stored else "prepare.log"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", action="store_true", help="verify that an older EFI starts Linux at the click")
    for flag in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-linux-base-") as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        images = [make_program(tmp, name) for name in NAMES]
        (tmp / "LINUX.CFG").write_text("".join(f"{name} {name} Calculator {name}\n" for name in NAMES))
        build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
            (name, str(tmp / name)) for name in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])
        store = tmp / "snapshots.img"
        with store.open("wb") as out:
            for _ in range(1024):
                out.write(b"\1" * (1 << 20))
        build_multi_image_disk(images + [store], tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel)
        stored = exercise(tmp, args, None)
        if not args.control:
            exercise(tmp, args, stored)


if __name__ == "__main__":
    main()
