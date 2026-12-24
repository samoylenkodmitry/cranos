#!/usr/bin/env python3
"""Verify X11 guest display sizing: dynamic RandR resize and fixed-display fallback.

The program test_x11_window.c fills its window with alternating one-pixel black and white columns.

1. With libXrandr.so.2 in the image, the X11 display starts at 1120x700 and follows every window
   resize (shrink, continuous drag past the 0.7 s FixedGuestFit wait without pullback, grow beyond
   1120x700, and reopen at the resized window) with crisp 1:1 columns and fast-blit frames.
2. On an image without libXrandr.so.2, the guest tools upgrade still runs x11 cleanly, the display
   stays at 1120x700, a wrong start size snaps back to 1120x700, and a later user resize stays.

The test needs KVM with nested AMD SVM, Arch Linux packages for the guest image and a guest kernel.
"""
import argparse
import os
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


def build_guest(out, with_randr=True):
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
        if not with_randr:
            for lib in (tree / "usr/lib").glob("libXrandr.so*"):
                lib.unlink()
            marker = tree / "etc/cran-x11-randr-v1"
            if marker.exists():
                marker.unlink()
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


def assert_matched_sharp(d, label, want_w=None):
    def matched():
        w = window(d)
        vp = w["viewport"]
        return w["width"] == vp[0] and w["height"] == vp[1] and (want_w is None or vp[0] == want_w)

    wait(f"display matched {label}", 5, matched)
    before_blits = window(d)["fast_blits"]
    # Wait for any transient close toast to clear before measuring steady fast-blit rate.
    wait(f"short way active for {label}", 8, lambda: window(d)["fast_blits"] > before_blits)
    short, _, _ = drawing(d, seconds=3)
    part = sharp(d, label)
    assert part == 1, f"{label}: only {part:.0%} of the columns have their own pixel"
    assert short > 5, f"{label}: frames did not take the short way ({short:.1f}/s)"


def exercise(d):
    # 1. Resizable X11 guest (with libXrandr.so.2).
    surface = start_entry(d, 0)
    wait_present(d, surface, max_rtt_ms=5000)
    wait("window with the size of the display", 5, lambda: window(d)["viewport"] == DISPLAY)
    assert_matched_sharp(d, "columns", want_w=DISPLAY[0])

    # Shrink below 1120x700: display follows, remains 1:1 sharp and fast-blitted.
    set_window(d, surface, 1000, 600)
    assert_matched_sharp(d, "smaller", want_w=1000)

    # Continuous drag past FOLLOW_NS (0.7 s) growing past 1120x700: FixedGuestFit must not pull back.
    drag_steps = [(1060, 630), (1140, 670), (1220, 710), (1300, 750), (1380, 790), (1440, 820)]
    for w_req, h_req in drag_steps:
        set_window(d, surface, w_req, h_req)
        time.sleep(0.2)
        cur = window(d)
        assert cur["viewport"][0] == w_req, f"window pulled back during drag: {cur}"
    time.sleep(1.2)
    cur = window(d)
    assert cur["viewport"][0] == drag_steps[-1][0], f"window pulled back after drag: {cur}"
    assert_matched_sharp(d, "larger", want_w=drag_steps[-1][0])

    d.post("/desktop", dict(action="close", app="guest", surface_id=surface))
    wait("closed resizable program", 30, lambda: not window(d)["active"])

    # Reopen resizable program while window is at 1440x820: guest adopts that viewport cleanly
    # and continues following resizes after live-session snapshot restore.
    surface = start_entry(d, 0)
    wait_present(d, surface, max_rtt_ms=5000)
    assert_matched_sharp(d, "reopened", want_w=drag_steps[-1][0])
    set_window(d, surface, 1200, 700)
    assert_matched_sharp(d, "reopened-resized", want_w=1200)
    d.post("/desktop", dict(action="close", app="guest", surface_id=surface))
    wait("closed reopened program", 30, lambda: not window(d)["active"])

    # 2. Old image without libXrandr.so.2: keeps fixed 1120x700 display and FixedGuestFit behavior.
    surface = start_entry(d, 1)
    wait_present(d, surface, max_rtt_ms=5000)
    wait("fixed guest snaps wrong start size back to 1120x700", 5, lambda: window(d)["viewport"] == DISPLAY)
    assert_matched_sharp(d, "fixed-fallback", want_w=DISPLAY[0])
    set_window(d, surface, 1000, 600)
    wait("fixed guest keeps user resize", 5, lambda: window(d)["viewport"][0] == 1000)
    size = window(d)["viewport"]
    time.sleep(1.5)
    assert window(d)["viewport"] == size, "fixed guest did not keep the size of the person"
    d.screen("fixed-smaller")
    d.post("/desktop", dict(action="close", app="guest", surface_id=surface))
    wait("closed fixed program", 30, lambda: not window(d)["active"])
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
    fixed_guest = (args.keep or tmp) / "columns-fixed.img"
    if not guest.exists():
        build_guest(guest, with_randr=True)
    if not fixed_guest.exists():
        build_guest(fixed_guest, with_randr=False)
    (tmp / "LINUX.CFG").write_text(
        f"{guest.stem} columns Columns\n{fixed_guest.stem} columns Fixed\n"
    )
    build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
        (name, str(tmp / name)) for name in ("LINUX.CFG", "CRANOSBL.CPO")])
    extra = tmp / "extra"
    (extra / "cranos").mkdir(parents=True)
    try:
        os.link(fixed_guest, extra / "cranos" / fixed_guest.name)
    except OSError:
        shutil.copyfile(fixed_guest, extra / "cranos" / fixed_guest.name)
    build_data_disk(guest, tmp / "data.img", tmp / "root", args.app_kernel, args.app_kernel, extra=extra)
    process, port, log = start_qemu(tmp, tmp / "esp.img", tmp / "data.img", cpus=4)
    try:
        exercise(Desktop(CranosClient("127.0.0.1", port), args.capture))
    finally:
        shutil.copyfile(log, args.capture / "serial.log")
        process.terminate()
        process.wait()


if __name__ == "__main__":
    main()
