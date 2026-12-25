#!/usr/bin/env python3
"""Look for old memory after a guest processor writes to a page that a start shares (#415 point 137).

test_page_change.c explains the check. Each round starts the program with its kept memory, runs the check and
closes the program. The last lines name the copies and the time to the first picture. Run the test in turns
with an EFI from before a change of the page tables and with a new one.

In an emulator with nested AMD SVM the host cares for the TLB of all processors. The host can hide the fault,
so no old word in the emulator proves nothing about the hardware. The steps for a real computer are:

1. Run this script on Linux with `--image pages.img`. It only writes the image of the program.
2. Put the image into the folder `cranos` beside the other images. Add this line to LINUX.CFG, with a volume
   for the home:  pages pages+vcpus=4+ram=1024+home=dir:/vol1/pages Shared Pages
   The program needs at least 3 processors in its guest. "Keep programs after a close" must be on.
3. Boot an EFI from before the change. Open "Shared Pages", press F3 and close the window. The first check is
   no proof, because the memory is new. Then do this ten times: open, press F3, wait 2 s, close, wait 3 s.
4. Read the file `reports` in the home. It has one line for each check and one line for a new run. All lines
   have the same `run`, else the memory was not kept. Each check after the first one needs `copies` above 100.
   A `bad` above 0 shows the fault.
5. Do steps 3 and 4 with an EFI with the change. Each `bad` must be 0. When the old EFI also has only 0, the
   program did not hit the moment, and the test proves nothing.
"""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

sys.path[:0] = [str(Path(__file__).resolve().parent / "linux_app")]
import build as linux_build
from make_usb_image import build_image
from test_close_copy_boot import Session, same
from test_pooled_vfs_boot import NET_CFG, build_data_disk, build_initrd, build_storage_initrd
from test_task_boot import probe
from test_uefi_vm_boot import build_ext4_with_files

HERE = Path(__file__).resolve().parent
NAME = "pages"


class Pages(Session):
    programs = {NAME: "Shared Pages"}


def build_program(out, memory):
    with tempfile.TemporaryDirectory(dir=out.parent) as directory:
        tmp = Path(directory)
        image = linux_build.Image(tmp / "tree")
        image.base(tmp)
        for source, name, flags in ((HERE / "test_page_change.c", "page_change", ["-pthread", "-lX11"]),
                                    (HERE / "linux_app/vfs_ro.c", "vfs_ro", [])):
            subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", source, "-o", tmp / name, *flags], check=True)
            image.binary(tmp / name, name)
        for name in ("etc/cran-vfs-ro-v1", "etc/cran-vfs-daemon-v1"):
            image.write(name, "1\n")
        image.write(f"apps/{NAME}.sh", f'cd "$HOME"\nexec /mnt/page_change {memory}\n')
        with out.open("xb") as file:
            file.truncate(512 << 20)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-d", tmp / "tree", out], check=True)


def rounds(session, count, limit):
    """Session.start stops the test at the first old word."""
    before = None
    for number in range(count + 1):
        surface, report = session.start(NAME)
        print(f"  round {number}: {report}", flush=True)
        if before:
            same(report, before)
            assert int(report["copies"]) > 100, f"the memory was not shared: {report}"
        before = report
        session.close(NAME, surface, limit)
        time.sleep(3)
    copies = re.findall(r"cow_faults=(\d+)", session.text())
    print(f"copies of pages in each run: {', '.join(copies)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, help="only write the image of the program to this file")
    for option in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + option, type=Path)
    parser.add_argument("--work", type=Path, help="folder for the temporary disks")
    parser.add_argument("--memory", type=int, default=512, help="MiB that the program uses")
    parser.add_argument("--rounds", type=int, default=5, help="starts with kept memory")
    parser.add_argument("--limit", type=float, default=200, help="longest allowed pause in ms")
    args = parser.parse_args()
    if args.image:
        return build_program(args.image.absolute(), args.memory)
    if not all((args.efi, args.app_kernel, args.storage_kernel, args.capture)):
        parser.error("the test needs --efi, --app-kernel, --storage-kernel and --capture")
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-pages-", dir=args.work) as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        build_program(tmp / "programs.img", args.memory)
        build_data_disk(tmp / "programs.img", tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel)
        (tmp / "empty").touch()
        build_ext4_with_files(tmp / "homes.img", {"cranos_root/empty": tmp / "empty"})
        (tmp / "LINUX.CFG").write_text(
            f"programs {NAME}+vcpus=4+ram={args.memory + 512}+home=dir:/vol1/{NAME} {Pages.programs[NAME]}\n")
        build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
            (file, str(tmp / file)) for file in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])
        try:
            probe(tmp, tmp / "esp.img", model_disk=tmp / "data.img", volumes=[tmp / "homes.img"], memory_mib=16384,
                  cpus=8, exercise=lambda port: rounds(Pages(port, tmp / "serial.log", args.capture), args.rounds,
                                                       args.limit))
        finally:
            if (tmp / "serial.log").exists():
                shutil.copyfile(tmp / "serial.log", args.capture / "pages.log")
    print("PASS SHARED PAGES")


if __name__ == "__main__":
    main()
