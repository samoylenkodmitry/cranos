#!/usr/bin/env python3
"""An image brings a prepared folder of the home, and each home of the image has it at once.

layers  A small program checks the folder in the guest. A new home shows the files of the image and keeps its
        own changes. An update of the image reaches the files that the home did not change. A home from the
        time before keeps every file. The volume gets only normal files, folders and links.
wine    With --wine: Wine Notepad opens in a new home without a new setup of Wine. The registry keeps a value
        from the moment before a Quit. A home that Wine filled itself keeps every file byte for byte. After an
        update of the image Wine renews the registry of the home, and the files of the person stay.

The test needs KVM with nested AMD SVM and guest kernels. The Wine part needs the packages of Arch Linux.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from cranos_ctl import CranosClient
from linux_guest import start_entry, surfaces
from make_usb_image import build_image
from test_base_template_boot import build_multi_image_disk, wait_visible_app
from test_close_copy_boot import wait_for
from test_home_files_boot import must, names, text, wait
from test_linux_base_boot import GuestImage
from test_pooled_vfs_boot import NET_CFG, build_initrd, build_storage_initrd, start_qemu, vfs, wait_storage_ready
from test_rust_app import Desktop
from test_shell_boot import turns_off

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS / "linux_app"))

HOMES = "/vol0/homes"
# The kernel log names an overlay that it refused.
LAYERS = r"""#!/bin/bash
exec 2>"$HOME/errors"
cd "$WINEPREFIX/drive" || { echo "no folder" >"$HOME/report"; exit 3; }
show() { local f; for f in *; do if [[ -d $f ]]; then printf '%s/ ' "$f"; else printf '%s=%s ' "$f" "$(<"$f")"; fi; done; echo; }
{ show; (cd program && show); } >"$HOME/before"
if [[ -e $HOME/changes ]]; then
    echo person >changed; echo person >own; rm deleted; mv moved renamed
    rm program/data; rmdir program; mkdir program; echo person >program/mine
    # A file that is open has no name any more, as with a browser.
    exec 5<>held; rm held; echo open >&5; sync .
fi
{ show; (cd program && show); } >"$HOME/after"
mv "$HOME/after" "$HOME/report"
exit 3
"""
IMAGE = {"kept": "one", "changed": "one", "deleted": "one", "moved": "one", "held": "one", "program/data": "one"}
UPDATE = {**dict.fromkeys(IMAGE, "two"), "added": "two"}

# The person has files in the home, and the test compares each file with this list.
NOTEPAD = "exec wine /usr/lib/wine/x86_64-windows/notepad.exe\n"
WINE = {
    # Wine fills the folder of the home, as with an image that has no prepared one.
    "bare": """#!/bin/bash
export WINEPREFIX=$HOME/prefix WINEDEBUG=-all WINEDLLOVERRIDES="mscoree,mshtml="
wine cmd.exe /c exit; wineserver -w
echo "a letter of the person" >"$WINEPREFIX/drive_c/letter.txt"
rm "$WINEPREFIX/drive_c/windows/system32/notepad.exe"
(cd "$WINEPREFIX" && find drive_c -type f -exec sha256sum {} + >"$HOME/list")
echo yes >"$HOME/report"
exit 3
""",
    "check": """#!/bin/bash
export WINEDEBUG=-all
echo "$(cd "$WINEPREFIX" && sha256sum -c --quiet "$HOME/list" 2>&1 | head -c 600)" >"$HOME/report"
""" + NOTEPAD,
    # Wine holds its registry in the memory of its server. It writes the files after some seconds or at its end.
    "open": """#!/bin/bash
export WINEDEBUG=-all
{
    while [[ ! -e $HOME/set ]]; do sleep .1; [[ -d /proc/$$ ]] || exit; done
    wine reg add 'HKCU\\Software\\CranOS' /v setting /d "$(<"$HOME/set")" /f && echo yes >"$HOME/was-set"
} >/dev/null 2>&1 &
""" + NOTEPAD,
}


def finish(tree, path, mib):
    with path.open("wb") as out:
        out.truncate(mib << 20)
    subprocess.run(["mkfs.ext4", "-q", "-F", "-d", tree, path], check=True)
    return path


def add_tools(image, tmp, scripts):
    for tool in ("vfs_ro", "net"):
        source = SCRIPTS / f"linux_app/{tool}.c"
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", source, "-o", tmp / tool], check=True)
        image.binary(tmp / tool, tool)
    for mark in ("cran-vfs-ro-v1", "cran-vfs-daemon-v1"):
        image.write(f"etc/{mark}", "1\n")
    for name, body in scripts.items():
        image.write(f"apps/{name}.sh", body)
        image.write(f"apps/{name}.x11", "")


def layer_image(tmp, name, files):
    root = tmp / name
    image = GuestImage(root)
    image.base(tmp)
    add_tools(image, tmp, {"new": LAYERS, "old": LAYERS})
    for command in ("rm", "rmdir", "mv", "sync"):
        image.binary(f"/usr/bin/{command}")
    for file, body in files.items():
        image.write(f"prefix/drive/{file}", body + "\n")
    path = finish(root, tmp / f"{name}.img", 256)
    shutil.rmtree(root)
    return path


def wine_images(tmp):
    """The same Wine in three images: without the prepared folder, with it, and after an update."""
    root = tmp / "wine"
    image = GuestImage(root)
    image.base(tmp)
    image.wine(None, None, [], [], None)
    add_tools(image, tmp, WINE)
    for command in ("find", "sha256sum", "head", "rm", "sleep"):
        image.binary(f"/usr/bin/{command}")
    prepared = root / "prefix"
    prepared.rename(tmp / "prefix")
    images = [finish(root, tmp / "bare.img", 3072)]
    (tmp / "prefix").rename(prepared)
    images.append(finish(root, tmp / "wine.img", 3072))
    # Wine compares the time of this file with the one in the folder.
    setup = root / "usr/share/wine/wine.inf"
    at = int(setup.stat().st_mtime) + 1000
    os.utime(setup, (at, at))
    (prepared / ".update-timestamp").write_text(f"{at}\n")
    image.write("prefix/drive_c/program/added.txt", "a program of the update\n")
    images.append(finish(root, tmp / "update.img", 3072))
    shutil.rmtree(root)
    return images


class Boot:
    """One start of the computer. A home belongs to one image, so an update of the image needs another catalog."""

    def __init__(self, d, rows):
        self.d, self.rows = d, list(rows)

    def start(self, entry):
        return start_entry(self.d, self.rows.index(entry), saved=True)

    def make_homes(self, *homes):
        for home in homes:
            must(vfs(self.d, "mkdir", f"{HOMES}/{home}"))

    def run(self, home):
        """Runs the small program until its end. Returns the lists before and after its changes."""
        d, folder = self.d, f"{HOMES}/{home}"
        for name in ("report", "before"):
            if text(d, f"{folder}/{name}") is not None:
                must(vfs(d, "unlink", f"{folder}/{name}"))
        self.start(home)
        report = wait("report of the guest", 40, lambda: text(d, f"{folder}/report"))
        wait("end of the guest", 20, lambda: not d.get("/vm/window")["active"])
        assert not text(d, f"{folder}/errors"), text(d, f"{folder}/errors")
        return text(d, f"{folder}/before").splitlines(), report.splitlines()

    def notepad(self, home, shot, seconds):
        began = time.monotonic()
        surface = self.start(home)
        # The message "The Wine configuration is being updated" has a small gray window. The picture that the
        # test counts has a quarter of the width and the height of the screen.
        wait_visible_app(self.d, surface, (255, 255, 255), shot, t0=began, max_rtt_ms=5000, min_pixels=10_000,
                         timeout_s=seconds)
        took = time.monotonic() - began
        self.d.screen(shot)
        return surface, took

    def quit(self, surface):
        d = self.d
        d.post("/desktop", dict(action="focus", app="guest", surface_id=surface))
        began = time.monotonic()
        d.post("/desktop", dict(action="quit", app="guest", surface_id=surface))

        def ended():
            for control in d.controls(clickable=True):
                if control["label"] == "Force Quit":
                    d.click(d.center(control))
                    time.sleep(0.5)
            return surface not in surfaces(d.get("/vm/window"))
        wait_for("end of Notepad", ended, 60)
        took = time.monotonic() - began
        time.sleep(2)
        return took


CHANGED = "changed=person %skept=%s own=person program/ renamed=one "


def layers(boot):
    d = boot.d
    boot.make_homes("new", "old")
    must(vfs(d, "write", f"{HOMES}/new/changes", "yes"))
    before, after = boot.run("new")
    assert before == ["changed=one deleted=one held=one kept=one moved=one program/ ", "data=one "], before
    assert after == [CHANGED % ("", "one"), "mine=person "], after
    folder = names(d, f"{HOMES}/new/prefix/drive")
    assert set(folder) == {"changed", "deleted", "held", "moved", "own", "program", "renamed"}, folder
    must(vfs(d, "unlink", f"{HOMES}/new/changes"))
    print("PASS a new home has the folder of the image and keeps its changes", flush=True)

    # A program filled this home before CranOS had the layer.
    old = {"kept": "old", "own": "old", "deleted": "old"}
    boot.make_homes("old/prefix", "old/prefix/drive", "old/prefix/drive/program")
    for name, body in old.items():
        must(vfs(d, "write", f"{HOMES}/old/prefix/drive/{name}", body + "\n"))
    before, _ = boot.run("old")
    assert before == ["changed=one deleted=old held=one kept=old moved=one own=old program/ ", "data=one "], before
    assert {name: text(d, f"{HOMES}/old/prefix/drive/{name}") for name in old} == \
        {name: body + "\n" for name, body in old.items()}
    print("PASS an old home keeps every file", flush=True)


def layers_after_update(boot):
    before, _ = boot.run("new")
    assert before == ["added=two " + CHANGED % ("", "two"), "mine=person "], before
    print("PASS an update of the image reaches the home, and the files of the home win", flush=True)


def has_own_wine(d, home):
    folder = f"{HOMES}/{home}/prefix/drive_c/windows/system32"
    return "kernel32.dll" in (names(d, folder) or [])


def wine(boot, limit):
    d = boot.d
    boot.make_homes("wine-new", "wine-old")
    lost = 0
    for turn in ("first", "second"):
        surface, took = boot.notepad("wine-new", f"new-{turn}", 60)
        print(f"PASS the {turn} start in a new home takes {took:.1f} s", flush=True)
        assert took < limit, took
        folder = f"{HOMES}/wine-new"
        must(vfs(d, "write", f"{folder}/set", f"{turn} turn"))
        wait("setting of a program", 30, lambda: text(d, f"{folder}/was-set"))
        ended = boot.quit(surface)
        for name in ("set", "was-set"):
            must(vfs(d, "unlink", f"{folder}/{name}"))
        kept = f'"setting"="{turn} turn"' in (text(d, f"{folder}/prefix/user.reg") or "")
        print(f"{'PASS' if kept else 'FAIL'} a setting from the moment before the Quit, end after {ended:.2f} s", flush=True)
        lost += not kept
    assert not lost, "the registry of Wine lost a setting"
    assert not has_own_wine(d, "wine-new")
    must(vfs(d, "write", f"{HOMES}/wine-new/prefix/letter.txt", "a letter of the person"))

    began = time.monotonic()
    boot.start("wine-old")
    wait("folder that Wine fills itself", 240, lambda: text(d, f"{HOMES}/wine-old/report"))
    print(f"  Wine fills an empty home in {time.monotonic() - began:.0f} s", flush=True)
    wait("end of the guest", 60, lambda: not d.get("/vm/window")["active"])
    must(vfs(d, "unlink", f"{HOMES}/wine-old/report"))
    assert has_own_wine(d, "wine-old")


def wine_after_update(boot):
    d = boot.d
    surface, took = boot.notepad("wine-old", "old", 60)
    report = wait("comparison of the files", 60, lambda: text(d, f"{HOMES}/wine-old/report"))
    assert report.strip() == "", report
    print(f"PASS a home that Wine filled keeps every file, start in {took:.1f} s", flush=True)
    boot.quit(surface)

    for turn in ("first", "second"):
        surface, took = boot.notepad("wine-new", f"update-{turn}", 240)
        print(f"PASS the {turn} start after an update of the image takes {took:.1f} s", flush=True)
        assert text(d, f"{HOMES}/wine-new/prefix/letter.txt") == "a letter of the person"
        boot.quit(surface)
    # Wine renewed the registry of the home and wrote its version there.
    assert ".update-timestamp" in names(d, f"{HOMES}/wine-new/prefix")
    print(f"  the home has its own files of Wine now: {has_own_wine(d, 'wine-new')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wine", action="store_true", help="also start Wine Notepad")
    parser.add_argument("--limit", type=float, default=15, help="the longest start of Notepad in a new home, in s")
    for flag in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-prepared-") as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        images = [layer_image(tmp, "one", IMAGE), layer_image(tmp, "two", UPDATE)]
        # The home and its program, before and after the update of the image.
        catalogs = [{"new": "one new", "old": "one old"}, {"new": "two new"}]
        boots = [[layers], [layers_after_update]]
        if args.wine:
            images += wine_images(tmp)
            catalogs[0] |= {"wine-new": "wine open", "wine-old": "bare bare"}
            catalogs[1] |= {"wine-new": "update open", "wine-old": "wine check"}
            boots[0].append(lambda boot: wine(boot, args.limit))
            boots[1].append(wine_after_update)
        # Without a store CranOS prepares nothing, so each start is a first start.
        build_multi_image_disk(images, tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel)
        for number, (rows, steps) in enumerate(zip(catalogs, boots)):
            (tmp / "LINUX.CFG").write_text("".join(
                f"{program}+home=dir:{HOMES}/{home} {home}\n" for home, program in rows.items()))
            build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
                (name, str(tmp / name)) for name in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])
            proc, port, log = start_qemu(tmp, tmp / "esp.img", tmp / "data.img", cpus=8,
                                         memory_mib=16384 if args.wine else 8192)
            try:
                client = CranosClient("127.0.0.1", port)
                d = Desktop(client, args.capture)
                wait_storage_ready(d)
                wait_for("common Linux", lambda: "base:@linux" in str(d.get("/vm/snapshots")), 120)
                vfs(d, "mkdir", HOMES)
                for step in steps:
                    step(Boot(d, rows))
                # A program does not write each change to the disk at once. The service does it here.
                turns_off(client, log, lambda: d.post("/poweroff", {}))
            finally:
                proc.terminate()
                proc.wait(timeout=20)
                shutil.copyfile(log, args.capture / f"boot{number}.log")


if __name__ == "__main__":
    main()
