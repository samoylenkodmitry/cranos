#!/usr/bin/env python3
"""Boot fresh CranOS instances against disposable Linux homes. No network or user profiles."""
import argparse
import mmap
import os
from pathlib import Path
import secrets
import shutil
import struct
import subprocess
import tempfile
import time
import zlib

from cranos_ctl import CranosClient
from linux_guest import arena_bytes, live_bytes, new_surface, start_entry, surfaces, wait_released
from make_guest_volume import HEADER, MIB, create, create_gpt
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_linux_app import picker, region
from test_rust_app import Desktop
from test_task_boot import probe


def fixture(tmp, source, wine):
    # Never edit the original installation.
    image = tmp / "desktop.img"
    shutil.copyfile(source, image)
    # debugfs copies host modes into root-owned files. The guest runs these
    # programs as an unprivileged user. Keep the host directory private.
    if wine:
        # The second marker requires cmd.exe to see its own first file.
        (tmp / "windows").write_text(r"""set -eu
wine cmd.exe /c 'if exist C:\saved.txt (echo cran-reopened>C:\again.txt) else (echo cran-written>C:\saved.txt)'
exec wine winecfg.exe
""")
        (tmp / "windows").chmod(0o644)
        subprocess.run(["debugfs", "-w", "-f", "-", image], cwd=tmp, text=True, check=True,
                       input="rm /apps/wine.sh\nwrite windows /apps/wine.sh\n")
        return image
    subprocess.run(["cc", "-static", "-Os", "-Wall", "-Wextra", "-Werror",
                    Path(__file__).with_name("test_home_origin.c"), "-o", tmp / "origin"], check=True)
    (tmp / "storage.html").write_text("""<!doctype html><meta charset=utf-8>
<body style="font:32px sans-serif;color:white;padding:3em">
<script>
const sentinel = ['cran', 'os', 'profile', 'commit', 'sample'].join('-');
// The strict transaction gives us a browser acknowledgement. Also check
// localStorage independently after its asynchronous write reaches disk.
const prior = localStorage.getItem('cranos');
const openDB = indexedDB.open('home', 1);
openDB.onupgradeneeded = () => openDB.result.createObjectStore('data');
openDB.onsuccess = () => {
    const tx = openDB.result.transaction('data', 'readwrite', {durability: 'strict'});
    const store = tx.objectStore('data');
    const record = store.get('key');
    store.put('confirmed', 'key');
    tx.oncomplete = () => {
        const warm = record.result === 'confirmed' && prior === sentinel;
        const fresh = record.result === undefined && prior === null;
        document.body.style.background = warm ? '#167550' : fresh ? '#285fba' : '#ba283d';
        document.body.textContent = warm ? 'Chrome read the previous session.' :
            fresh ? 'Chrome opened a new profile.' : 'The two storage checks disagree.';
        if (fresh) localStorage.setItem('cranos', sentinel);
        const elapsed = document.body.appendChild(document.createElement('p'));
        setInterval(() => {elapsed.textContent = Math.round(performance.now()/1000) + ' seconds';}, 1000);
    };
};
</script>""")
    (tmp / "browser").write_text("""set -eu
# Verify UTC even though this guest has no web grant.
printf -v now '%(%s)T' -1
(( now >= 1704067200 ))
test ! -e "$HOME/calculator"
/mnt/origin &
export CRANOS_OPEN_URL=http://127.0.0.1:8123/
exec /usr/bin/bash /mnt/chrome.sh
""")
    # Start the launcher of the image. A stopped guest leaves the profile lock
    # of Chrome in the home. The launcher removes it. Otherwise Chrome waits
    # 20 s for a process with the same number and then ends without a window.
    launcher = tmp / "launcher"
    subprocess.run(["debugfs", "-R", f"dump /apps/chrome.sh {launcher}", image], check=True)
    assert "SingletonLock" in launcher.read_text()
    (tmp / "calculator").write_text("""set -eu
test ! -e "$HOME/profile"
echo test > "$HOME/calculator"
exec /usr/bin/xcalc -geometry 540x580+285+60
""")
    (tmp / "origin").chmod(0o755)
    for name in ("storage.html", "browser", "calculator", "launcher"):
        (tmp / name).chmod(0o644)
    commands = ("write origin /origin\nwrite storage.html /storage.html\n"
                "write launcher /chrome.sh\nrm /apps/chrome.sh\nwrite browser /apps/chrome.sh\n"
                "rm /apps/calc.sh\nwrite calculator /apps/calc.sh\n")
    subprocess.run(["debugfs", "-w", "-f", "-", image], cwd=tmp, input=commands, text=True, check=True)
    return image


def check(client, capture, phase, volume, delay, log):
    d = Desktop(client, capture)
    d.post("/desktop", dict(action="workspace", id=2))

    def state():
        return d.get("/vm/window")

    def failures():
        return log.read_text(errors="replace").count("[guest-app] 'Chrome' failed: ")

    def buttons(menu, color):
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
        return tops

    def click_entry(temporary=False):
        """Click a button of the first catalog entry. The launcher has no row for XCalc."""
        alongside_browser = state()["active"]
        if alongside_browser:
            menu = picker(d, state)
        else:
            d.post("/desktop", dict(action="open", app="guest", surface_id=0,
                                    x=264, y=72, w=1120, h=735))
            menu = d.screen(phase + "-launcher")
        saved, fresh = (buttons(menu, bytes(color)) for color in ((149, 88, 33), (98, 78, 67)))
        # A running saved browser offers only Resume and Temporary.
        assert len(saved) == (not alongside_browser) and len(fresh) == 1, (saved, fresh)
        d.click((fresh if temporary else saved)[0])

    def start(index, temporary=False):
        if index:
            session = start_entry(d, index, saved=not temporary)
        else:
            known = surfaces(state())
            click_entry(temporary)
            session = new_surface(d, known)
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            info = state()
            if session not in surfaces(info):
                d.screen(phase + "-failure")
                raise AssertionError(("application exited", index, info))
            assert info["surface_id"] == session, info
            if info["presented"]:
                assert info["saved"] == (not temporary), info
                return session
            time.sleep(.15)
        raise AssertionError(("application timeout", index, state()))

    def reject():
        # An idle window alone cannot show that the kernel read the click.
        before = failures()
        click_entry()
        deadline = time.monotonic() + 90
        while failures() == before or state()["active"]:
            assert not state().get("presented"), state()
            assert time.monotonic() < deadline, state()
            time.sleep(.15)
        assert arena_bytes(d) == 0 and not d.get("/vm/snapshots")["snapshots"]

    def wait(label, predicate):
        deadline = time.monotonic() + 35
        while time.monotonic() < deadline:
            assert state()["active"]
            if predicate(d.screen(phase + "-" + label)):
                return
        raise AssertionError(label)

    def close(session, survivor=None):
        info = state()
        assert info["surface_id"] == session
        if survivor is not None:
            assert [s["surface_id"] for s in info["sessions"]] == [survivor, session]
        both = live_bytes(d)
        d.post("/desktop", dict(action="close", app="guest", surface_id=session))
        if survivor is None:
            # Drop the snapshot too. The next browser must read its disk.
            wait_released(d)
        else:
            deadline = time.monotonic() + 15
            while surfaces(state()) != {survivor} or live_bytes(d) >= both:
                assert time.monotonic() < deadline, (state(), live_bytes(d), both)
                time.sleep(.05)
            info = state()
            assert info["surface_id"] == survivor and info["saved"], info
            wait("survivor", lambda b: region(b, 380, 390, 800, 300).count(bytes.fromhex("507516")) > 200000)

    def browser(warm, temporary=False):
        session = start(0, temporary=temporary)
        pixel = bytes.fromhex("507516" if warm else "ba5f28")
        wait("temporary" if temporary else "browser",
             lambda b: region(b, 380, 390, 800, 300).count(pixel) > 200000)
        print("PASS", phase, "Chrome", "restored" if warm else "fresh", "temporary" if temporary else "saved", flush=True)
        assert state()["web"] is None
        if phase == "first":
            started = time.monotonic()
            # The browser batches storage writes. The rendered page alone
            # proves no durability. The marker never appears in the HTML.
            with volume.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as disk:
                deadline = started + 60
                while disk.find(b"cran-os-profile-commit-sample") == -1:
                    assert time.monotonic() < deadline, "no storage commit"
                    d.screen("clock")
                    time.sleep(2)
            print(f"PASS observed Chrome's write on the private disk after {time.monotonic() - started:.2f}s", flush=True)
            time.sleep(delay)
        return session

    if phase.startswith("wine"):
        start(0)
        wait("winecfg", lambda b: region(b, 306, 320, 302, 155).count(b"\xff\xff\xff") > 33000)
        with volume.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as disk:
            assert disk.find(b"cran-written\r\n") != -1
            assert (disk.find(b"cran-reopened\r\n") != -1) == (phase == "wine-restart")
        print("PASS", phase, "Windows prefix and Wine configuration", flush=True)
        return
    if phase == "first":
        browser(False)
        # Leave Chrome open. The enclosing QEMU instance stops abruptly.
        return
    if phase in ("missing", "duplicate", "failed-write", "corrupt-backup"):
        reject()
        print("PASS", phase, "rejected the saved launch and released the guest", flush=True)
        return
    saved = browser(True)
    if phase == "replay":
        return
    calc = start(1)
    wait("calculator", lambda b: b.count(b"\xff\xff\xff") > 200000)
    close(calc, saved)
    close(browser(False, temporary=True), saved)
    close(saved)
    close(browser(True))
    print("PASS parallel homes, temporary Chrome alongside saved Chrome and saved profile after restart", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("efi", "kernel", "initrd", "bundle", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--wine", action="store_true", help="exercise a Wine image instead of Chrome and XCalc")
    parser.add_argument("--gpt", action="store_true", help="store both Chrome and XCalc as GPT partitions on one NVMe disk")
    parser.add_argument("--power-cuts", action="store_true", help="repeat with five post-write shutdown delays")
    args = parser.parse_args()
    if args.wine and args.power_cuts:
        parser.error("--power-cuts needs the browser fixture")
    if args.wine and args.gpt:
        parser.error("--gpt needs the browser fixture")
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        catalog = tmp / "LINUX.CFG"
        gpt_meta = None
        if args.gpt:
            primary = tmp / "gpt-homes.img"
            vols = create_gpt(primary, [512, 256], neighbor_mib=4, sector_size=512)
            volume_id, chrome_off, chrome_len = vols[0]
            calc_id, calc_off, calc_len = vols[1]
            catalog.write_text(f"desktop chrome+home={volume_id} Chrome\n"
                               f"desktop calc+home={calc_id} Calculator\n")
            total_sz = primary.stat().st_size
            with primary.open("rb") as f:
                def snap(off, ln):
                    f.seek(off)
                    return f.read(ln)
                gpt_meta = {
                    "pri_gpt": (0, 34 * 512, snap(0, 34 * 512)),
                    "bak_gpt": (total_sz - 33 * 512, 33 * 512, snap(total_sz - 33 * 512, 33 * 512)),
                    "neighbor": (MIB, 4 * MIB, snap(MIB, 4 * MIB)),
                    "chrome_hdr": (chrome_off, HEADER, snap(chrome_off, HEADER)),
                    "calc_hdr": (calc_off, HEADER, snap(calc_off, HEADER)),
                    "chrome_slack": (chrome_off + HEADER + 512 * MIB, chrome_len - HEADER - 512 * MIB,
                                     snap(chrome_off + HEADER + 512 * MIB, chrome_len - HEADER - 512 * MIB)),
                    "calc_slack": (calc_off + HEADER + 256 * MIB, calc_len - HEADER - 256 * MIB,
                                   snap(calc_off + HEADER + 256 * MIB, calc_len - HEADER - 256 * MIB)),
                }
        else:
            primary = tmp / "primary.img"
            calc = tmp / "calc.img"
            volume_id = create(primary, 512)
            if args.wine:
                catalog.write_text(f"desktop wine+home={volume_id} Wine\n")
            else:
                catalog.write_text(f"desktop chrome+home={volume_id} Chrome\n"
                                   f"desktop calc+home={create(calc, 256)} Calculator\n")
            # Give the namespace unused space after the designated payload.
            with primary.open("r+b") as f:
                f.truncate(640 << 20)
        disk = tmp / "data.img"
        apps = fixture(tmp, args.bundle / "desktop.img", args.wine)
        build_gpt_ext4_disk(str(apps), str(disk), str(tmp / "root"), kernel=str(args.kernel))
        token = secrets.token_hex(32)
        boot = tmp / "esp.img"
        build_image(str(args.efi), str(boot), None, token=token, no_vnc=True,
                    extra_esp_files=[("CRANOSBL.CPO", str(args.initrd)), ("LINUX.CFG", str(catalog))],
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")

        def run(phase, disks, delay=0):
            probe(tmp, boot, model_disk=disk, memory_mib=8192, volumes=disks, console_token=token, no_vnc=True,
                  exercise=lambda port: check(CranosClient("127.0.0.1", port, token=token), args.capture, phase, primary, delay,
                                              tmp / "serial.log"))

        if args.wine:
            run("wine-first", [primary])
            run("wine-restart", [primary])
            return
        if args.gpt:
            if args.power_cuts:
                clean = tmp / "clean-gpt.img"
                shutil.copyfile(primary, clean)
                for delay in (.15, .75, 1.5, 3, 6):
                    print("Testing GPT post-write shutdown delay", delay, flush=True)
                    run("first", [primary], delay)
                    run("replay", [primary])
                    shutil.copyfile(clean, primary)
            run("first", [primary])
            run("restart", [primary])
            with primary.open("rb") as f:
                for label, (off, ln, expected) in gpt_meta.items():
                    f.seek(off)
                    assert f.read(ln) == expected, f"GPT protected region mutated: {label}"
            print("PASS GPT primary/backup tables, neighbor partition, CRANVOL1 headers, and slack tails unchanged", flush=True)
            corrupt = tmp / "corrupt-backup.img"
            shutil.copyfile(primary, corrupt)
            # Flip backup disk_guid and recompute backup header CRC32 so UEFI OVMF
            # does not auto-repair it from the primary header before CranOS boots;
            # CranOS must still reject the primary/backup disagreement.
            with corrupt.open("r+b") as f:
                f.seek(-512, os.SEEK_END)
                bak = bytearray(f.read(512))
                bak[56] ^= 0xFF
                bak[16:20] = b"\x00\x00\x00\x00"
                struct.pack_into("<I", bak, 16, zlib.crc32(bak[:92]) & 0xFFFF_FFFF)
                f.seek(-512, os.SEEK_END)
                f.write(bak)
            run("corrupt-backup", [corrupt])
            raw_dup = tmp / "raw-dup.img"
            with raw_dup.open("wb") as f:
                f.truncate(HEADER + (512 * MIB))
                f.write(struct.pack("<8s16sQ", b"CRANVOL1", bytes.fromhex(volume_id), 512 * MIB))
            run("duplicate", [primary, raw_dup])
            fault_copy = tmp / "fault-gpt.img"
            shutil.copyfile(primary, fault_copy)
            faults = tmp / "write-errors"
            faults.write_text('[inject-error]\nevent = "write_aio"\nerrno = "5"\n')
            run("failed-write", [f"blkdebug:{faults}:{fault_copy}"])
            return
        if args.power_cuts:
            clean = tmp / "clean.img"
            shutil.copyfile(primary, clean)
            for delay in (.15, .75, 1.5, 3, 6):
                print("Testing post-write shutdown delay", delay, flush=True)
                run("first", [primary, calc], delay)
                run("replay", [calc, primary])
                shutil.copyfile(clean, primary)
        run("first", [primary, calc])
        run("restart", [calc, primary])
        run("missing", [calc])
        duplicate = tmp / "duplicate.img"
        shutil.copyfile(primary, duplicate)
        run("duplicate", [primary, duplicate])
        # Fail all writes to a disposable copy at the emulated NVMe boundary.
        # Discovery still succeeds. The guest must never start with a temporary
        # profile after the requested volume failed to mount.
        faults = tmp / "write-errors"
        faults.write_text('[inject-error]\nevent = "write_aio"\nerrno = "5"\n')
        run("failed-write", [f"blkdebug:{faults}:{duplicate}"])
        run("recovery", [primary, calc])


if __name__ == "__main__":
    main()
