#!/usr/bin/env python3
"""An image brings a prepared folder of the home, and each home of the image has it at once.

layers  A small program checks the folder in the guest. A new home shows the files of the image and keeps its
        own changes. An update of the image reaches the files that the home did not change. A home from the
        time before keeps every file. The volume gets only normal files, folders and links.
wine    With --wine: Wine Notepad opens in a new home without a new setup of Wine. A home that Wine filled
        itself keeps every file byte for byte. After an update of the image Wine renews the registry of the
        home, and the files of the person stay.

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
    "open": "#!/bin/bash\nexport WINEDEBUG=-all\n" + NOTEPAD,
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
    add_tools(image, tmp, {name: LAYERS})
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
    for command in ("find", "sha256sum", "head", "rm"):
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


def layers(d, start):
    """Runs the program of an entry until its end. Returns the lists before and after its changes."""
    def run(entry, home):
        for name in ("report", "before"):
            if text(d, f"{HOMES}/{home}/{name}") is not None:
                must(vfs(d, "unlink", f"{HOMES}/{home}/{name}"))
        start(entry)
        report = wait("report of the guest", 40, lambda: text(d, f"{HOMES}/{home}/report"))
        wait("end of the guest", 20, lambda: not d.get("/vm/window")["active"])
        assert not text(d, f"{HOMES}/{home}/errors"), text(d, f"{HOMES}/{home}/errors")
        return text(d, f"{HOMES}/{home}/before").splitlines(), report.splitlines()

    for home in ("new", "old"):
        must(vfs(d, "mkdir", f"{HOMES}/{home}"))
    must(vfs(d, "write", f"{HOMES}/new/changes", "yes"))
    before, after = run("new", "new")
    assert before == ["changed=one deleted=one held=one kept=one moved=one program/ ", "data=one "], before
    mine = "changed=person %skept=%s own=person program/ renamed=one "
    assert after == [mine % ("", "one"), "mine=person "], after
    folder = names(d, f"{HOMES}/new/prefix/drive")
    assert set(folder) == {"changed", "deleted", "held", "moved", "own", "program", "renamed"}, folder
    print("PASS a new home has the folder of the image and keeps its changes", flush=True)

    must(vfs(d, "unlink", f"{HOMES}/new/changes"))
    before, _ = run("new-update", "new")
    assert before == ["added=two " + mine % ("", "two"), "mine=person "], before
    print("PASS an update of the image reaches the home, and the files of the home win", flush=True)

    # A program filled this home before CranOS had the layer.
    old = {"kept": "old", "own": "old", "deleted": "old"}
    for folder in ("prefix", "prefix/drive", "prefix/drive/program"):
        must(vfs(d, "mkdir", f"{HOMES}/old/{folder}"))
    for name, body in old.items():
        must(vfs(d, "write", f"{HOMES}/old/prefix/drive/{name}", body + "\n"))
    before, _ = run("old", "old")
    assert before == ["changed=one deleted=old held=one kept=old moved=one own=old program/ ", "data=one "], before
    assert {name: text(d, f"{HOMES}/old/prefix/drive/{name}") for name in old} == \
        {name: body + "\n" for name, body in old.items()}
    print("PASS an old home keeps every file", flush=True)


def wine(d, start, capture, limit):
    def notepad(entry, shot, seconds):
        began = time.monotonic()
        surface = start(entry)
        # The message "The Wine configuration is being updated" has a small gray window.
        wait_visible_app(d, surface, (255, 255, 255), shot, t0=began, max_rtt_ms=5000, min_pixels=150_000,
                         timeout_s=seconds)
        took = time.monotonic() - began
        d.screen(shot)
        return surface, took

    def quit_program(surface):
        d.post("/desktop", dict(action="focus", app="guest", surface_id=surface))
        time.sleep(0.5)
        d.post("/desktop", dict(action="quit", app="guest", surface_id=surface))

        def ended():
            for control in d.controls(clickable=True):
                if control["label"] == "Force Quit":
                    d.click(d.center(control))
                    time.sleep(0.5)
            return surface not in surfaces(d.get("/vm/window"))
        wait_for("end of Notepad", ended, 60)
        time.sleep(2)

    for home in ("wine-new", "wine-old"):
        must(vfs(d, "mkdir", f"{HOMES}/{home}"))
    for turn in ("first", "second"):
        surface, took = notepad("wine-new", f"new-{turn}", 60)
        print(f"PASS the {turn} start in a new home takes {took:.1f} s", flush=True)
        assert took < limit, took
        assert "windows" not in (names(d, f"{HOMES}/wine-new/prefix/drive_c") or []) or \
            "kernel32.dll" not in names(d, f"{HOMES}/wine-new/prefix/drive_c/windows/system32")
        quit_program(surface)
    must(vfs(d, "write", f"{HOMES}/wine-new/prefix/letter.txt", "a letter of the person"))

    began = time.monotonic()
    start("wine-bare")
    wait("folder that Wine fills itself", 240, lambda: text(d, f"{HOMES}/wine-old/report"))
    print(f"  Wine fills an empty home in {time.monotonic() - began:.0f} s", flush=True)
    wait("end of the guest", 60, lambda: not d.get("/vm/window")["active"])
    must(vfs(d, "unlink", f"{HOMES}/wine-old/report"))
    surface, took = notepad("wine-old", "old", 60)
    report = wait("comparison of the files", 60, lambda: text(d, f"{HOMES}/wine-old/report"))
    assert report.strip() == "", report
    print(f"PASS a home that Wine filled keeps every file, start in {took:.1f} s", flush=True)
    quit_program(surface)

    assert ".update-timestamp" not in names(d, f"{HOMES}/wine-new/prefix")
    surface, took = notepad("wine-update", "update", 240)
    print(f"PASS the first start after an update of the image takes {took:.1f} s", flush=True)
    assert ".update-timestamp" in names(d, f"{HOMES}/wine-new/prefix")
    assert text(d, f"{HOMES}/wine-new/prefix/letter.txt") == "a letter of the person"
    quit_program(surface)
    surface, took = notepad("wine-update", "update-second", 60)
    print(f"PASS the next start takes {took:.1f} s", flush=True)
    quit_program(surface)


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
        rows = {"new": ("one one", "new"), "new-update": ("two two", "new"), "old": ("one one", "old")}
        if args.wine:
            images += wine_images(tmp)
            rows |= {"wine-new": ("wine open", "wine-new"), "wine-bare": ("bare bare", "wine-old"),
                     "wine-old": ("wine check", "wine-old"), "wine-update": ("update open", "wine-new")}
        (tmp / "LINUX.CFG").write_text("".join(
            f"{program}+home=dir:{HOMES}/{home} {name}\n" for name, (program, home) in rows.items()))
        build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
            (name, str(tmp / name)) for name in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])
        # Without a store CranOS prepares nothing, so each start is a first start.
        build_multi_image_disk(images, tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel)
        proc, port, log = start_qemu(tmp, tmp / "esp.img", tmp / "data.img", cpus=8,
                                     memory_mib=16384 if args.wine else 8192)
        try:
            d = Desktop(CranosClient("127.0.0.1", port), args.capture)
            wait_storage_ready(d)
            wait_for("common Linux", lambda: "base:@linux" in str(d.get("/vm/snapshots")), 120)

            def start(name):
                return start_entry(d, list(rows).index(name), saved=True)
            must(vfs(d, "mkdir", HOMES))
            layers(d, start)
            if args.wine:
                wine(d, start, args.capture, args.limit)
        finally:
            proc.terminate()
            proc.wait(timeout=20)
            shutil.copyfile(log, args.capture / "prepared-home.log")


if __name__ == "__main__":
    main()
