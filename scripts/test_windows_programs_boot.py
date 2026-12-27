#!/usr/bin/env python3
"""The content of an image decides whether it can run a program from a Windows disk. No name of a program does.

1. An image without Wine has the native program `twinery`. The settings of an older version call it a Windows
   program, because its name contains "wine". It starts like each other native program.
2. A container with one home has Wine Notepad and the settings of Wine. The second one starts in the guest of the
   first one.
3. A program from a Windows disk can use any container. It gets the image with Wine, and the first image in the
   list does not get it.

The test needs KVM with nested AMD SVM, guest kernels, the packages of Arch Linux and the user ID 1000.
"""
import argparse
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import zlib

from cranos_ctl import CranosClient
from linux_guest import start_entry, surfaces
from make_usb_image import build_image
from test_base_template_boot import build_multi_image_disk
from test_close_copy_boot import wait_for
from test_home_files_boot import must, text
from test_linux_base_boot import GuestImage
from test_pooled_vfs_boot import NET_CFG, build_initrd, build_storage_initrd, start_qemu, vfs, wait_present, wait_storage_ready
from test_prepared_home_boot import add_tools, finish
from test_rust_app import Desktop
from test_shell_boot import turns_off
from test_temp_open_boot import click_apps_open

HOMES = "/vol0/homes"
NOTEPAD = r"C:\windows\system32\notepad.exe"
ROWS = f"""\
twine twinery+home=dir:{HOMES}/twine Twinery
box open+share=work+home=dir:{HOMES}/work Letter
#group-home
box wine+share=work Wine configuration
"""
SETTINGS = f"""\
app.linux_twine_twinery.label=Twinery
app.linux_twine_twinery.source=linux
app.linux_twine_twinery.backend=linux_wine
app.linux_twine_twinery.target=dedicated
app.linux_twine_twinery.cmd=twinery
app.win_editor.label=Editor
app.win_editor.source=windows
app.win_editor.backend=linux_wine
app.win_editor.target=any_shared
app.win_editor.cmd={NOTEPAD}
"""


def images(tmp):
    root = tmp / "twine"
    image = GuestImage(root)
    image.base(tmp)
    add_tools(image, tmp, {"twinery": '#!/bin/bash\necho started >"$HOME/report"\nexit 3\n'})
    yield finish(root, tmp / "twine.img", 256)
    root = tmp / "box"
    image = GuestImage(root)
    image.base(tmp)
    image.wine(None, None, [], [], None)
    add_tools(image, tmp, {"open": f"#!/bin/bash\nexec wine '{NOTEPAD}'\n"})
    image.write("apps/wine.x11", "")
    yield finish(root, tmp / "box.img", 3072)


def exercise(d):
    for home in ("twine", "work"):
        must(vfs(d, "mkdir", f"{HOMES}/{home}"))
    kinds = {app["command"]: (app["id"], app["backend"]) for app in d.get("/apps")["apps"]}
    want = {name: "linux_container" for name in ("twinery", "open", "wine")} | {NOTEPAD: "linux_wine"}
    assert {name: kinds[name][1] for name in want} == want, kinds
    click_apps_open(d, kinds["twinery"][0])
    wait_for("report of Twinery", lambda: text(d, f"{HOMES}/twine/report") == "started\n", 60)
    wait_for("end of Twinery", lambda: not d.get("/vm/window")["active"], 30)
    print("PASS a native program with these letters in its name starts", flush=True)

    def running():
        groups = d.get("/zygote/status")["groups"]
        return sorted(app["program"] for group in groups for app in group["apps"] if app["state"] == "running")

    surface = start_entry(d, 1, saved=True)
    wait_present(d, surface, max_rtt_ms=5000, timeout_s=90)
    start_entry(d, 2, saved=True, wait=lambda: wait_for("both programs", lambda: running() == ["open", "wine"], 60))
    assert surfaces(d.get("/vm/window")) == {surface}, d.get("/vm/window")
    print("PASS two programs of the image with Wine run in one guest with one home", flush=True)
    d.screen("two")

    click_apps_open(d, kinds[NOTEPAD][0])
    wait_for("program from the Windows disk", lambda: running() == ["open", "wine", "wine"], 60)
    assert surfaces(d.get("/vm/window")) == {surface}, d.get("/vm/window")
    d.post("/desktop", dict(action="focus", app="guest", surface_id=surface))
    d.screen("three")
    print("PASS a program from a Windows disk gets the image with Wine", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-windows-programs-") as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        build_multi_image_disk(list(images(tmp)), tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel)
        (tmp / "LINUX.CFG").write_text(ROWS)
        settings = SETTINGS.encode()
        (tmp / "CRANCFG.DAT").write_bytes(b"CRNCFG01" + struct.pack("<I", zlib.crc32(settings)) + settings)
        build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
            (at, str(tmp / at.strip("/"))) for at in ("LINUX.CFG", "/CRANCFG.DAT", "CRANOSBL.CPO", "STORAGE.CPO")])
        proc, port, log = start_qemu(tmp, tmp / "esp.img", tmp / "data.img", cpus=8, memory_mib=16384)
        try:
            client = CranosClient("127.0.0.1", port)
            d = Desktop(client, args.capture)
            wait_storage_ready(d)
            wait_for("common Linux", lambda: "base:@linux" in str(d.get("/vm/snapshots")), 120)
            vfs(d, "mkdir", HOMES)
            exercise(d)
            turns_off(client, log, lambda: d.post("/poweroff", {}))
        finally:
            proc.terminate()
            proc.wait(timeout=20)
            shutil.copyfile(log, args.capture / "boot.log")


if __name__ == "__main__":
    sys.exit(main())
