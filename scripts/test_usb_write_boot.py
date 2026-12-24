#!/usr/bin/env python3
"""Change files on USB sticks in the Files window, under nested AMD SVM.

A stick is a file on the host. After each case the test checks the file system of the stick with the tools
of Linux.

change   FAT32, exFAT and ext4: make, rename, move, copy, delete and bring back. Eject, pull and look again.
full     A copy does not fit on the stick.
pull     Pull a stick during a copy to it and during moves in both directions.
crash    The file service of the stick or of the computer ends in the middle of a move.
end      Restart and shut down with changes on two sticks. One stick is slow.
asleep   Windows sleeps on the disk of the computer. The first change on a stick asks.
switch   A switch protects the stick.
start    CranOS starts from a stick.
program  A program reads from the stick during the first change. Needs --app-kernel.

The host needs KVM with nested AMD SVM, e2fsprogs, dosfstools, the tools for exFAT and a C compiler with a static
libc. The case asleep also needs ntfsprogs. Pass the CranOS guest kernel for storage.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from fault_disk import FaultDisk
from test_file_ops_boot import MIB, WINDOWS, file_system, forget, use_file_system, write_disk
from test_pooled_vfs_boot import build_initrd
from test_shell_boot import turns_off
from test_storage_faults_boot import start
from test_usb_files_boot import (BIG, GONE, TEXT, boot, build_programs, digest, make_sticks, open_files, person_disk,
                                 same_big_file)

LAMP = "pictures/lamp.bin"


def check(image, title):
    """The tools of Linux find no fault on the stick, and its writer closed it."""
    forget(image)
    tool = {"PHOTOS": ["fsck.fat", "-n"], "Camera": ["fsck.exfat", "-n"], "backup": ["e2fsck", "-fn"]}[title]
    done = subprocess.run([*tool, image], capture_output=True, text=True)
    assert done.returncode == 0, (title, done.returncode, done.stdout[-1500:], done.stderr[-500:])
    with open(image, "rb") as stick:
        first = stick.read(512)
    marks = {"PHOTOS": first[0x41] & 1, "Camera": first[0x6A] & 2, "backup": 0}
    assert not marks[title], f"{title} still says that somebody uses it"
    if title == "backup":
        state = subprocess.run(["dumpe2fs", "-h", image], capture_output=True, text=True).stdout
        assert "needs_recovery" not in state, state


def repair(image, title):
    """A computer with Linux repairs the stick after a pull. Nothing but the interrupted work is lost."""
    forget(image)
    tool = {"PHOTOS": ["fsck.fat", "-a"], "Camera": ["fsck.exfat", "-p"], "backup": ["e2fsck", "-p"]}[title]
    done = subprocess.run([*tool, image], capture_output=True, text=True)
    assert done.returncode in (0, 1), (title, done.returncode, done.stdout[-1500:], done.stderr[-500:])
    print(f"  {title} after the repair: {done.stdout.strip().splitlines()[-1:]}", flush=True)


def fresh(tmp, images, title, name="stick"):
    """A copy of a stick that somebody closed cleanly."""
    out = tmp / f"{name}-{title}.img"
    shutil.copyfile(images[title], out)
    if title == "PHOTOS":
        with open(out, "r+b") as image:
            image.seek(0x41)
            image.write(b"\0")
    if title == "backup":
        subprocess.run(["e2fsck", "-fy", out], capture_output=True)
    return out


def no_part(p, *folders):
    for folder in folders:
        left = [name for name in p.names(folder) if name.startswith(".cran-copy")]
        assert not left, (folder, left)


def change_case(tmp, args, images):
    sticks = {title: fresh(tmp, images, title) for title in ("PHOTOS", "Camera", "backup")}

    def exercise(p):
        open_files(p)
        p.change("new_folder", "/vol0", name="back")
        for title, image in sticks.items():
            before = digest(image)
            vol = p.plug(title, image, 1)
            p.look_into(vol, "shopping list.txt")
            p.click("shopping list.txt")
            p.wait(lambda: p.says(TEXT), "the window does not show the text of the file")
            p.change("copy", f"/{vol}/shopping list.txt", to="/vol0/photos")
            forget(image)
            assert digest(image) == before, f"a look changed {title}"
            # The first change opens the stick again. The window goes on meanwhile.
            begin = time.monotonic()
            p.change("new_folder", f"/{vol}", name="first")
            print(f"  the first change on {title} took {time.monotonic() - begin:.1f} s", flush=True)
            p.answers()
            assert "first" in p.names(f"/{vol}")
            stick = p.stick(vol)
            assert stick["ready"] and stick["rw"], stick
            use_file_system(p, title, vol)
            p.d.screen(f"write-{title}")
            if title != "backup":
                for name in ("a:b", "dot.", "CON.txt"):
                    print(f"  {name!r}: {p.refused('rename', f'/{vol}/shopping list.txt', name=name)}", flush=True)
                p.write("/vol0/photos/end ", "end")
                why = p.refused("copy", "/vol0/photos/end ", to=f"/{vol}")
                assert "cannot start or end with a space" in why, why
                assert p.text(f"/{vol}/shopping list.txt") == TEXT
            p.change("copy", f"/{vol}/pictures", to="/vol0/back")
            p.change("rename", "/vol0/back/pictures", name=title)
            p.change("copy", f"/vol0/back/{title}", to=f"/{vol}/first")
            p.change("copy", "/vol0/docs/report.txt", to=f"/{vol}/first")
            p.change("move", f"/{vol}/shopping list.txt", to=f"/{vol}/first")
            no_part(p, f"/{vol}", f"/{vol}/first", "/vol0/back")
            p.eject(vol, title)
            p.machine.pull(title)
            check(image, title)
            # The same stick again: all of it arrived.
            vol = p.plug(title, image, 2)
            p.look_into(vol, "first")
            assert p.names(f"/{vol}/first") == sorted([title, "report.txt", "shopping list.txt"]), p.names(f"/{vol}/first")
            assert "shopping list.txt" not in p.names(f"/{vol}")
            p.copies(f"/{vol}/first/shopping list.txt", "/vol0/back")
            p.change("trash", "/vol0/back/shopping list.txt")
            assert p.text(f"/{vol}/first/report.txt") == "the report"
            p.change("new_folder", "/vol0/back", name=f"{title} again")
            p.change("copy", f"/{vol}/first/{title}", to=f"/vol0/back/{title} again")
            closed = digest(image)
            p.eject(vol, title)
            p.machine.pull(title)
            forget(image)
            assert digest(image) == closed, f"a second look changed {title}"
            print(f"PASS {title} takes changes and keeps them after the eject", flush=True)
        turns_off(p.client, p.log, lambda: p.d.post("/poweroff", {}))

    boot(tmp, args, person_disk(tmp, size=256), exercise, name="change")
    same_big_file(tmp, *(f"/back/{title}/lamp.bin" for title in sticks),
                  *(f"/back/{title} again/{title}/lamp.bin" for title in sticks))


def full_case(tmp, args, images):
    sticks = {title: fresh(tmp, images, title) for title in ("PHOTOS", "Camera", "backup")}

    def exercise(p):
        open_files(p)
        for title, image in sticks.items():
            vol = p.plug(title, image, 1)
            p.look_into(vol, "shopping list.txt")
            for number in range(4):
                state = p.end(p.begin("copy", "/vol0/big/lamp.bin", to=f"/{vol}", clash="keep_both"))
                if state["state"] == "failed":
                    break
            print(f"  {title} after {number} copies: {state['message']}", flush=True)
            assert state["state"] == "failed" and ("full" in state["message"] or "free" in state["message"]), state
            no_part(p, f"/{vol}")
            assert p.text(f"/{vol}/shopping list.txt") == TEXT
            p.change("new_folder", f"/{vol}", name="goes on")
            p.eject(vol, title)
            p.machine.pull(title)
            check(image, title)
        print("PASS A full stick gives a text and keeps no part of the copy", flush=True)

    boot(tmp, args, person_disk(tmp, {"big/lamp.bin": tmp / "source" / LAMP}), exercise, name="full")


def pull_case(tmp, args, images):
    works = [("copy", "/vol0/big/lamp.bin", "PHOTOS"), ("move", "/vol0/big/lamp.bin", "Camera"),
             ("move", None, "backup")]
    sticks = {title: fresh(tmp, images, title) for _, _, title in works}

    def exercise(p):
        open_files(p)
        for number, (op, source, title) in enumerate(works):
            faulty = FaultDisk(sticks[title], tmp / f"pull{number}.sock")
            vol = p.plug(title, faulty, 1)
            p.look_into(vol, "shopping list.txt")
            p.change("new_folder", f"/{vol}", name="kept")
            faulty.delay = 0.05
            source, target = (source, f"/{vol}/kept") if source else (f"/{vol}/{LAMP}", "/vol0/photos")
            work = p.begin(op, source, to=target)
            p.wait(lambda: p.state(work).get("bytes", 0) > MIB, "the work does not start", 60)
            p.machine.call("device_del", id=title)
            begin = time.monotonic()
            p.answers()
            state = p.end(work, 30)
            print(f"  {op} with {title}, after {time.monotonic() - begin:.1f} s: {state['message']}", flush=True)
            assert state["state"] == "failed" and GONE in state["message"], state
            p.told(f"{title} was pulled out before its eject.")
            p.wait(lambda: f"files:place:{vol}" not in p.shown(), "the row stays without its stick")
            assert p.names("/vol0/big") == ["lamp.bin"], p.names("/vol0/big")
            no_part(p, "/vol0/photos", "/vol0/big")
            assert "lamp.bin" not in p.names("/vol0/photos")
            faulty.delay = 0
            faulty.close()
            repair(sticks[title], title)
            again = plug_again(p, title, sticks[title])
            p.look_into(again, "pictures")
            assert LAMP.split("/")[1] in p.names(f"/{again}/pictures"), "the source of the move is gone"
            assert "lamp.bin" not in p.names(f"/{again}/kept"), "a part of the copy has the real name"
            p.change("new_folder", f"/{again}", name="next")
            p.eject(again, title)
            p.machine.pull(f"{title}2")
            check(sticks[title], title)
        print("PASS A pull loses only the work that ran, and the next stick works", flush=True)

    boot(tmp, args, person_disk(tmp, {"big/lamp.bin": tmp / "source" / LAMP}), exercise, name="pull")


def plug_again(p, title, image):
    """The old device of this stick can still leave the emulator, so the next one has another name there."""
    p.machine.plug(f"{title}2", image, 2)
    return p.appears(title)


def crash_case(tmp, args, images):
    """Each service ends at the eighth request with a text: the source reads `ends.bin`, and the target
    writes the hidden name of the copy."""
    for number, (at, source, target, broken) in enumerate((
            (".cran-copy-", "/vol0/big/ends.bin", "stick", "stick"), ("ends.bin", "/vol0/big/ends.bin", "stick", "computer"),
            (".cran-copy-", "stick", "/vol0/photos", "computer"), ("ends.bin", "stick", "/vol0/photos", "stick"))):
        image = fresh(tmp, images, "Camera")

        def exercise(p):
            open_files(p)
            vol = p.plug("Camera", image, 1)
            p.look_into(vol, "shopping list.txt")
            here = source if source != "stick" else f"/{vol}/pictures/ends.bin"
            there = target if target != "stick" else f"/{vol}/pictures"
            if source == "stick":
                # A copy with another name first. Its requests do not have the text.
                p.change("rename", f"/{vol}/{LAMP}", name="ends.bin")
            state = p.end(p.begin("move", here, to=there), 60)
            print(f"  the service of the {broken} ends, {here} to {there}: {state['message']}", flush=True)
            assert state["state"] == "failed", state
            p.answers()
            # The service of the computer starts again. The stick opens again.
            p.wait(lambda: p.text("/vol0/docs/report.txt") == "the report", "the files of the computer stay closed", 60)
            p.look_into(vol, "shopping list.txt")
            folder = here.rsplit("/", 1)[0]
            assert "ends.bin" in p.names(folder), "the source is gone"
            assert "ends.bin" not in p.names(there), "a part has the real name"

        boot(tmp, args, person_disk(tmp, {"big/ends.bin": tmp / "source" / LAMP}), exercise, name=f"crash{number}",
             flags=(f'-DSTORAGE_TEST_EXIT_AT="{at}"',))
        repair(image, "Camera")


def end_case(tmp, args, images):
    # A forced restart does not wait for programs. It saves the disks too.
    for way in ("poweroff", "reboot", "force"):
        sticks = {title: fresh(tmp, images, title) for title in ("PHOTOS", "Camera", "backup")}
        only_read = digest(sticks["backup"])
        slow = FaultDisk(sticks["Camera"], tmp / f"{way}.sock")

        def exercise(p):
            open_files(p)
            vols = {}
            for port, (title, image) in enumerate(sticks.items(), 1):
                vols[title] = p.plug(title, slow if title == "Camera" else image, port)
                p.look_into(vols[title], "shopping list.txt")
            for title in ("PHOTOS", "Camera"):
                p.change("new_folder", f"/{vols[title]}", name="late")
                p.change("copy", "/vol0/big/lamp.bin", to=f"/{vols[title]}/late")
            slow.hold["flush"] = 4
            if way == "poweroff":
                p.d.post("/poweroff", {})
                p.wait(lambda: p.says("Camera saves. Do not pull it out yet."), "the panel does not name the stick", 15)
                assert not p.says("PHOTOS saves"), "a stick waits for another one"
                p.d.screen("write-end")
                turns_off(p.client, p.log, lambda: None)
            else:
                ends(p, {"force": way == "force"})

        boot(tmp, args, person_disk(tmp, {"big/lamp.bin": tmp / "source" / LAMP}), exercise, name=f"end-{way}")
        slow.close()
        for title in ("PHOTOS", "Camera"):
            check(sticks[title], title)
        forget(sticks["backup"])
        assert digest(sticks["backup"]) == only_read, "the end of the session changed a stick that nobody changed"
        look_after(tmp, args, sticks, way)
        print(f"PASS {way} saves the sticks", flush=True)


def ends(p, how):
    """The computer restarts. The emulator ends at a restart."""
    try:
        p.d.post("/reboot", how)
    except OSError:
        pass
    limit = time.monotonic() + 60
    while True:
        try:
            p.client.get("/health")
        except OSError:
            return
        assert time.monotonic() < limit, "the computer does not restart"
        time.sleep(0.2)


def look_after(tmp, args, sticks, way):
    """The next start finds the files."""
    def exercise(p):
        open_files(p)
        for title in ("PHOTOS", "Camera"):
            vol = p.appears(title)
            p.look_into(vol, "late")
            p.change("new_folder", "/vol0", name=title)
            p.change("copy", f"/{vol}/late/lamp.bin", to=f"/vol0/{title}")
        turns_off(p.client, p.log, lambda: p.d.post("/poweroff", {}))

    boot(tmp, args, person_disk(tmp), exercise, name=f"after-{way}",
         sticks=[(title, sticks[title]) for title in ("PHOTOS", "Camera")])
    same_big_file(tmp, "/PHOTOS/lamp.bin", "/Camera/lamp.bin")


def asleep_case(tmp, args, images):
    stick = fresh(tmp, images, "PHOTOS")
    before = digest(stick)
    windows = tmp / "windows.part"
    subprocess.run(["truncate", "-s", "64M", windows], check=True)
    subprocess.run(["mkntfs", "-F", "-Q", "-q", windows], check=True, stdout=subprocess.DEVNULL)
    (tmp / "hiberfil").write_bytes(b"hibr".ljust(8192, b"\0"))
    subprocess.run(["ntfscp", windows, tmp / "hiberfil", "hiberfil.sys"], check=True, stdout=subprocess.DEVNULL)
    person = tmp / "sleeper"
    for folder in ("boot", "docs"):
        (person / folder).mkdir(parents=True)
    shutil.copyfile(tmp / "kernel", person / "boot/vmlinuz-linux-lts")
    (person / "docs/report.txt").write_text("the report")
    write_disk(tmp / "windows.img", [file_system(tmp, person, 64), (windows, WINDOWS)])

    def exercise(p):
        def ask(vol):
            p.d.press(tag=f"files:place:{vol}")
            p.wait(lambda: "shopping list.txt" in p.rows(), "the stick does not open")
            p.key("n", ctrl=True, shift=True)
            p.wait(lambda: "files:allow" in p.shown(), "the window does not ask")
            assert p.says("Windows on this computer is asleep."), p.notice()

        open_files(p)
        vol = p.plug("PHOTOS", stick, 1)
        ask(vol)
        p.d.screen("write-asleep")
        # No key says yes.
        for code in ("Enter", " "):
            p.key(code)
        p.d.press(tag="files:refuse")
        p.wait(lambda: "files:allow" not in p.shown(), "Cancel does not close the question")
        assert sorted(p.names(f"/{vol}")) == ["pictures", "shopping list.txt"]
        forget(stick)
        assert digest(stick) == before, "a refused question changed the stick"
        ask(vol)
        p.d.press(tag="files:allow")
        p.wait(lambda: "files:name" in p.shown(), "the folder does not come after the yes", 40)
        p.key("Enter")
        # The answer counts for this stick.
        p.change("new_folder", f"/{vol}", name="second")
        p.eject(vol, "PHOTOS")
        p.machine.pull("PHOTOS")
        check(stick, "PHOTOS")
        vol = p.plug("PHOTOS", stick, 1)
        ask(vol)
        p.d.press(tag="files:refuse")
        why = p.access("/vol0/docs")
        assert why is None, why

    boot(tmp, args, tmp / "windows.img", exercise, name="asleep")


def switch_case(tmp, args, images):
    stick = fresh(tmp, images, "PHOTOS")
    before = digest(stick)

    def exercise(p):
        open_files(p)
        p.machine.call("blockdev-add", **{"node-name": "PHOTOS", "driver": "raw", "read-only": True,
                                          "file": {"driver": "file", "filename": str(stick), "read-only": True}})
        p.machine.call("device_add", driver="usb-storage", id="PHOTOS", bus="usb.0", port="1", drive="PHOTOS")
        vol = p.appears("PHOTOS")
        p.look_into(vol, "shopping list.txt")
        why = p.refused("new_folder", f"/{vol}", name="mine")
        assert why == "The stick PHOTOS is protected against changes. Look for a switch on it. You can copy files from it.", why
        p.copies(f"/{vol}/shopping list.txt", "/vol0/photos")
        p.eject(vol, "PHOTOS")

    boot(tmp, args, person_disk(tmp), exercise, name="switch")
    forget(stick)
    assert digest(stick) == before


def start_case(tmp, args, images):
    def exercise(p):
        open_files(p)
        title = p.wait(lambda: next(iter(p.sticks()), None), "the start stick does not appear")
        vol = p.stick(p.sticks()[title]["vol"])["vol"]
        why = p.refused("new_folder", f"/{vol}", name="mine")
        print(f"  the start stick {title}: {why}", flush=True)
        assert why == f"CranOS started from the stick {title}, so it does not change files there. You can copy files from it.", why
        # Another stick takes changes.
        other = p.plug("Camera", fresh(tmp, images, "Camera"), 1)
        p.look_into(other, "shopping list.txt")
        p.change("new_folder", f"/{other}", name="mine")
        assert p.refused("new_folder", f"/{vol}", name="mine") == why
        p.eject(other, "Camera")

    boot(tmp, args, person_disk(tmp), exercise, name="start", esp_device="usb-storage,bus=usb.0,port=8,bootindex=0")


def program_case(tmp, args, images):
    program = build_programs(tmp)
    build_initrd(tmp / "CRANOSBL.CPO")
    (tmp / "LINUX.CFG").write_text("programs reader Reader\n")
    disk = person_disk(tmp, {"cranos/programs.img": program, "cranos/vmlinuz-cranos-app": args.app_kernel,
                             "cranos/vmlinuz-cranos-storage": tmp / "kernel"}, 192 + (program.stat().st_size >> 20))
    stick = fresh(tmp, images, "PHOTOS")
    counted = FaultDisk(stick, tmp / "program.sock")

    def exercise(p):
        open_files(p)
        start(p.client)
        vol = p.plug("PHOTOS", counted, 1)
        p.look_into(vol, "shopping list.txt")
        reply = p.d.post("/files/open", {"path": f"/{vol}/{LAMP}", "target": "container:programs/reader"})
        assert reply["ok"], reply
        for _ in range(2):
            reads = counted.count["read"]
            p.wait(lambda: counted.count["read"] > reads, "the program does not read the stick", 60)
        why = p.refused("new_folder", f"/{vol}", name="mine")
        assert why == "Reader uses files on PHOTOS. Quit it first. Then CranOS can change files there.", why
        assert not p.stick(vol)["rw"]
        p.wait(lambda: "REPORT parts=" in p.log.read_text(errors="replace"), "the program does not read all of the file", 120)
        p.change("new_folder", f"/{vol}", name="mine")
        p.eject(vol, "PHOTOS")

    boot(tmp, args, disk, exercise, name="program",
         files=[(name, str(tmp / name)) for name in ("LINUX.CFG", "CRANOSBL.CPO")])
    counted.close()
    check(stick, "PHOTOS")


CASES = {
    "change": (change_case, "a person changes files on FAT32, exFAT and ext4 sticks"),
    "full": (full_case, "a full stick gives a text"),
    "pull": (pull_case, "a pull loses only the work that ran"),
    "crash": (crash_case, "an end of one file service loses no file"),
    "end": (end_case, "a restart and a shutdown save the sticks"),
    "asleep": (asleep_case, "a sleeping Windows makes the first change ask"),
    "switch": (switch_case, "a protected stick keeps each byte"),
    "start": (start_case, "the stick that CranOS started from stays closed for changes"),
    "program": (program_case, "a program that reads keeps the stick as it is"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ("efi", "kernel", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--app-kernel", type=Path, help="the kernel for programs, for the case program")
    parser.add_argument("--case", choices=CASES, action="append", help="run only this case")
    args = parser.parse_args()
    cases = args.case or [case for case in CASES if case != "program" or args.app_kernel]
    if "program" in cases and not args.app_kernel:
        parser.error("the case program needs --app-kernel")
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-write-") as directory:
        tmp = Path(directory)
        shutil.copyfile(args.kernel, tmp / "kernel")
        images = make_sticks(tmp, args)
        assert (tmp / "source" / LAMP).stat().st_size == BIG and os.path.exists(images["two"])
        for case in cases:
            exercise, promise = CASES[case]
            exercise(tmp, args, images)
            print(f"PASS {promise}", flush=True)


if __name__ == "__main__":
    main()
