#!/usr/bin/env python3
"""Show a program of the X11 display in a window with the size of this display.

The display of `scripts/linux_app/session.sh` has a fixed size and ignores a new size of its window.
A window with another size stretches each picture. The letters are then blurred, and the desktop draws
each pixel of each picture again. The program test_x11_window.c shows columns that are one pixel wide.

1. The window starts with the size of the display. Each column has its own pixel on the screen, and
   the frames take the short way to the screen.
2. The window gets a wrong size before the program starts. It gets the size of the display again.
3. A person gives the running program another size. The window keeps it.

The test needs KVM with nested AMD SVM, Arch Linux packages for the guest image and a guest kernel.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from test_home_files_boot import wait
from test_pooled_vfs_boot import (
    NET_CFG, SCRIPTS, CranosClient, Desktop, build_data_disk, build_image, build_initrd, linux_build,
    start_entry, start_qemu, wait_present,
)

DISPLAY = [1120, 700]


def build_guest(out):
    with tempfile.TemporaryDirectory(prefix="cranos-x11-", dir=out.parent) as directory:
        temp = Path(directory)
        tree = temp / "tree"
        image = linux_build.Image(tree)
        image.base(temp)
        image.calculator()
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", SCRIPTS / "test_x11_window.c",
                        "-o", temp / "columns", "-lX11"], check=True)
        image.binary(temp / "columns", "columns")
        image.write("apps/columns.sh", "#!/bin/bash\nexec /mnt/columns\n")
        (tree / "apps/columns.sh").chmod(0o755)
        shutil.copyfile(tree / "apps/calc.x11", tree / "apps/columns.x11")
        size = sum(p.stat().st_size for p in tree.rglob("*") if p.is_file()) + (128 << 20)
        with out.open("xb") as file:
            file.truncate(size >> 20 << 20)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-d", tree, out], check=True)


def window(d):
    return d.get("/vm/window")


def drawing(d, seconds=5):
    """How the desktop draws the running program: frames of the short way, pictures and their time."""
    first, before = window(d), d.get("/gpu/compositor")
    time.sleep(seconds)
    last, after = window(d), d.get("/gpu/compositor")
    short = last["fast_blits"] - first["fast_blits"]
    pictures = after["ui_frames"] - before["ui_frames"]
    each = (after["ui_total_us"] - before["ui_total_us"]) / max(pictures, 1) / 1000
    print(f"  {last['width']}x{last['height']} in {last['viewport']}: {short / seconds:.1f} frames each second take "
          f"the short way, {pictures / seconds:.1f} pictures of {each:.1f} ms", flush=True)
    return short / seconds, pictures / seconds, each


def sharp(d, label):
    """The part of the neighbour pixels in one row of the program that are black and white by turns."""
    bmp = d.screen(label, settle=0)
    view = d.control(tag="guest:view")
    start = int.from_bytes(bmp[10:14], "little")
    width, height = (int.from_bytes(bmp[at:at + 4], "little", signed=True) for at in (18, 22))
    step = int.from_bytes(bmp[28:30], "little") // 8
    y = round(view["y"] + view["h"] / 2)
    y = y if height < 0 else height - 1 - y
    row = bmp[start + y * ((width * step + 3) & ~3):]
    pixels = [row[x * step + 1] for x in range(round(view["x"]) + 20, round(view["x"] + view["w"]) - 20)]
    pairs = [abs(a - b) == 255 for a, b in zip(pixels, pixels[1:])]
    return sum(pairs) / len(pairs)


def set_window(d, surface, w, h):
    d.post("/desktop", dict(action="focus", app="guest", surface_id=surface, x=60, y=40, w=w, h=h))


def exercise(d):
    surface = start_entry(d, 0)
    wait_present(d, surface, max_rtt_ms=5000)
    wait("window with the size of the display", 5, lambda: window(d)["viewport"] == DISPLAY)
    time.sleep(1)
    short, _, _ = drawing(d)
    part = sharp(d, "columns")
    assert part == 1, f"only {part:.0%} of the columns have their own pixel"
    assert short > 5, "the frames do not take the short way"

    set_window(d, surface, 1000, 600)
    wait("smaller window", 5, lambda: window(d)["viewport"] != DISPLAY)
    size = window(d)["viewport"]
    time.sleep(3)
    assert window(d)["viewport"] == size, "the window did not keep the size of the person"
    drawing(d)
    print(f"  {sharp(d, 'smaller'):.0%} of the columns are sharp in the smaller window")
    d.post("/desktop", dict(action="close", app="guest", surface_id=surface))
    wait("closed program", 30, lambda: not window(d)["active"])

    surface = start_entry(d, 0)
    wait_present(d, surface, max_rtt_ms=5000)
    wait("window with the size of the display after a wrong start size", 5, lambda: window(d)["viewport"] == DISPLAY)
    assert sharp(d, "again") == 1
    print("PASS x11 window")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "capture"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--keep", type=Path, help="keep the image of the guest here for the next run")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-x11-boot-") as directory:
        run(args, Path(directory))


def run(args, tmp):
    build_initrd(tmp / "CRANOSBL.CPO")
    guest = (args.keep or tmp) / "columns.img"
    if not guest.exists():
        build_guest(guest)
    (tmp / "LINUX.CFG").write_text(f"{guest.stem} columns Columns\n")
    build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
        (name, str(tmp / name)) for name in ("LINUX.CFG", "CRANOSBL.CPO")])
    build_data_disk(guest, tmp / "data.img", tmp / "root", args.app_kernel, args.app_kernel)
    process, port, log = start_qemu(tmp, tmp / "esp.img", tmp / "data.img", cpus=4)
    try:
        exercise(Desktop(CranosClient("127.0.0.1", port), args.capture))
    finally:
        shutil.copyfile(log, args.capture / "serial.log")
        process.terminate()
        process.wait()


if __name__ == "__main__":
    main()
