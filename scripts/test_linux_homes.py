#!/usr/bin/env python3
"""Boot fresh CranOS instances against disposable Linux homes. No network or user profiles."""
import argparse
from pathlib import Path
import secrets
import shutil
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from make_guest_volume import create
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_linux_app import region
from test_rust_app import Desktop
from test_task_boot import probe


def fixture(tmp, source):
    # Work on a copy. Use the installed Chrome binary with a local page.
    image = tmp / "desktop.img"
    shutil.copyfile(source, image)
    (tmp / "storage.html").write_text("""<!doctype html><meta charset=utf-8>
<body style="font:32px sans-serif;color:white;padding:3em">
<script>
const warm = localStorage.getItem('cranos') === 'written';
document.body.style.background = warm ? '#167550' : '#285fba';
document.body.textContent = warm ? 'Chrome read the previous session.' : 'Chrome opened a new profile.';
localStorage.setItem('cranos', 'written');
</script>""")
    (tmp / "browser").write_text("""set -eu
test ! -e "$HOME/calculator"
exec /opt/google/chrome/chrome --user-data-dir="$HOME/profile" --no-first-run \\
    --no-default-browser-check --disable-background-networking --disable-sync \\
    --ozone-platform=x11 --window-position=0,0 --window-size=1120,700 file:///mnt/storage.html
""")
    (tmp / "calculator").write_text("""set -eu
test ! -e "$HOME/profile"
echo test > "$HOME/calculator"
exec /usr/bin/xcalc -geometry 540x580+285+60
""")
    commands = ("write storage.html /storage.html\nrm /apps/chrome.sh\nwrite browser /apps/chrome.sh\n"
                "rm /apps/calc.sh\nwrite calculator /apps/calc.sh\n")
    subprocess.run(["debugfs", "-w", "-f", "-", image], cwd=tmp, input=commands, text=True, check=True)
    return image


def check(client, capture, phase):
    d = Desktop(client, capture)
    d.post("/desktop", dict(action="workspace", id=2))

    def state():
        return d.get("/vm/window")

    def start(index, temporary=False, reject=False):
        d.post("/desktop", dict(action="open", app="guest", surface_id=0,
                                x=264, y=72, w=1120, h=735))
        menu = d.screen(phase + "-launcher")
        color = bytes((98, 78, 67) if temporary else (149, 88, 33))
        # Find the button rectangles, excluding glyphs in the middle of a row.
        tops = []
        prev = -10
        for y in range(175, 550):
            row = region(menu, 285, y, 620, 1)
            loc = row.find(color * 60)
            if loc < 0:
                continue
            if y - prev > 32:
                tops.append((285 + loc // 3 + 10, y + 10))
                prev = y
        assert len(tops) == 2, tops
        d.click(tops[index])
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            info = state()
            if not info["active"]:
                if reject:
                    assert d.get("/vm/status")["vm_arena_used_bytes"] == 0
                    return
                d.screen(phase + "-failure")
                raise AssertionError(("application exited", index, info))
            if info["presented"]:
                assert not reject and info["saved"] == (not temporary), info
                return info["surface_id"]
            time.sleep(.15)
        raise AssertionError(("application timeout", index, state()))

    def wait(label, predicate):
        deadline = time.monotonic() + 35
        while time.monotonic() < deadline:
            assert state()["active"]
            if predicate(d.screen(phase + "-" + label)):
                return
        raise AssertionError(label)

    def close(session):
        d.post("/desktop", dict(action="close", app="guest", surface_id=session))
        assert not state()["active"] and d.get("/vm/status")["vm_arena_used_bytes"] == 0

    def browser(warm, temporary=False):
        session = start(0, temporary=temporary)
        pixel = bytes.fromhex("507516" if warm else "ba5f28")
        wait("temporary" if temporary else "browser",
             lambda b: region(b, 380, 390, 800, 300).count(pixel) > 200000)
        print("PASS", phase, "Chrome", "restored" if warm else "fresh", "temporary" if temporary else "saved", flush=True)
        # Allow Chrome's delayed localStorage commit before simulating power loss.
        time.sleep(6 if not warm else .3)
        return session

    if phase == "first":
        browser(False)
        # Leave Chrome open. The enclosing QEMU instance stops abruptly.
        return
    if phase in ("missing", "duplicate", "failed-write"):
        start(0, reject=True)
        print("PASS", phase, "rejected the saved launch and released the guest", flush=True)
        return
    calc = start(1)
    wait("calculator", lambda b: b.count(b"\xff\xff\xff") > 200000)
    close(calc)
    close(browser(True))
    close(browser(False, temporary=True))
    close(browser(True))
    print("PASS separate home, temporary launch and saved profile after restart", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("efi", "kernel", "initrd", "bundle", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        browser = tmp / "browser.img"
        calc = tmp / "calc.img"
        catalog = tmp / "LINUX.CFG"
        catalog.write_text(f"desktop chrome+home={create(browser, 512)} Chrome\n"
                           f"desktop calc+home={create(calc, 256)} Calculator\n")
        disk = tmp / "data.img"
        apps = fixture(tmp, args.bundle / "desktop.img")
        build_gpt_ext4_disk(str(apps), str(disk), str(tmp / "root"), kernel=str(args.kernel))
        token = secrets.token_hex(32)
        boot = tmp / "esp.img"
        build_image(str(args.efi), str(boot), None, token=token, no_vnc=True,
                    extra_esp_files=[("CRANOSBL.CPO", str(args.initrd)), ("LINUX.CFG", str(catalog))],
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")

        def run(phase, disks):
            probe(tmp, boot, model_disk=disk, memory_mib=8192, volumes=disks, console_token=token, no_vnc=True,
                  exercise=lambda port: check(CranosClient("127.0.0.1", port, token=token), args.capture, phase))

        run("first", [browser, calc])
        run("restart", [calc, browser])
        run("missing", [calc])
        duplicate = tmp / "duplicate.img"
        shutil.copyfile(browser, duplicate)
        run("duplicate", [browser, duplicate])
        # Fail all writes to a disposable copy at the emulated NVMe boundary.
        # Discovery still succeeds. The guest must never start with a temporary
        # profile after the requested volume failed to mount.
        faults = tmp / "write-errors"
        faults.write_text('[inject-error]\nevent = "write_aio"\nerrno = "5"\n')
        run("failed-write", [f"blkdebug:{faults}:{duplicate}"])
        run("recovery", [browser, calc])


if __name__ == "__main__":
    main()
