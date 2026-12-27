#!/usr/bin/env python3
"""Keep a stored UEFI guest on the disk while the computer is off (#415 point 110).

The guest is `scripts/uefi_stored_probe.rs`, see `test_stored_uefi_boot.py`. The steps:

1. CranOS stores the guest and saves it. The drive holds no text of the guest, and nothing but the variables
   of the firmware holds the key.
2. After a power-off a container goes on at the next count. No firmware runs, and all bytes of the copy are
   the same. CranOS knows the pages that a container changed before the power-off.
3. The drive is in a computer without the key. The guest starts from the firmware, and CranOS saves a new copy.
4. The image of the guest has one changed byte. The guest starts from the firmware.
5. A person sets a password. The copy with the key of the firmware leaves the drive, and a copy with a key
   behind the password takes its place.
6. After the next start the guest goes on behind the password. The person removes the password.
7. The next start has no key for this copy. The firmware has another key now, and CranOS saves a new copy.

With `--two` the guest has two processors that work, see `test_stored_uefi_processors_boot.py`:

1. The drive has a copy of the guest with one processor. A person starts the guest with two, and CranOS stores it. The
   power fails while the new copy goes to the drive. After the next power-on the old copy starts. With `--small` the
   store has no place for both copies. The old one leaves first, so the guest then starts from the firmware.
2. CranOS saves the new copy. After a power-off both processors go on.
3. An older CranOS (`--older-efi`) does not know this copy. It starts the guest from the firmware and saves a copy of its
   own. The CranOS under test starts this copy.

The host needs KVM with nested AMD SVM, `OVMF.fd`, e2fsprogs and the Rust target x86_64-unknown-uefi.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from make_usb_image import build_image
from saved_memory import write_store
from test_lock_boot import PASSWORD, Person, change_password, set_password
from test_pooled_vfs_boot import start_qemu
from test_stored_uefi_boot import BLOCK, IMAGE, SCRIPTS, Cranos, Run, change_one_byte, check_goes_on, check_steps
from test_stored_uefi_processors_boot import check_both
from test_uefi_vm_boot import build_ext4_with_files

STORE_MIB = 1024
# What the memory of a program leaves free in a small store. The copy with one processor takes 10 MiB and the other
# one 138 MiB.
SMALL_MIB = 144
KEY_NAME = "CranosBoardKey\0".encode("utf-16le")
# The start of the header of a variable in OVMF: the mark and the state "added".
VALID_HEAD = b"\xaa\x55\x3f\x00"


class Computer:
    def __init__(self, tmp: Path, esp: Path, data: Path):
        self.tmp, self.esp, self.data = tmp, esp, data
        self.variables = tmp / "variables.fd"
        self.log = ""

    @contextmanager
    def on(self, esp: Path | None = None, fault: FaultDisk | None = None):
        """The computer runs from here to the end of the block. Then CranOS turns it off. With `fault` the power fails."""
        old = self.variables if self.variables.exists() else None
        keys = self.tmp / f"{secrets.token_hex(4)}.qmp"
        process, port, log = start_qemu(self.tmp, esp or self.esp, fault.uri if fault else self.data, cpus=4, variables=old,
                                        more=("-qmp", f"unix:{keys},server=on,wait=off"))
        cranos = Cranos(port)
        self.person = Person(CranosClient("127.0.0.1", port), None, keys)
        self.serial = log
        try:
            yield cranos
            if fault:
                fault.cut_power()
            else:
                cranos.call("/poweroff", {})
                process.wait(60)
        finally:
            process.kill()
            process.wait()
            self.log = log.read_text(errors="replace")
        shutil.copyfile(self.tmp / "vars.fd", self.variables)

    def key(self) -> bytes:
        """The secret part of the variable. A mark of 8 bytes and an ID of 16 bytes stand before it."""
        # The firmware keeps the bytes of an old variable until it cleans its chip. The state is in the header.
        head = re.escape(VALID_HEAD) + b".{56}" + re.escape(KEY_NAME) + b".{24}(.{32})"
        found = re.findall(head, self.variables.read_bytes(), re.DOTALL)
        assert len(found) == 1, f"the firmware holds the variable {len(found)} times"
        return found[0]

    def store(self) -> bytes:
        """The file of CranOS with the copies. The computer is off."""
        out = self.tmp / "store.img"
        part = f"{self.data}?offset={1 << 20}"
        subprocess.run(["debugfs", "-R", f"dump /cranos/snapshots.img {out}", part], check=True, capture_output=True)
        return out.read_bytes()

    def wait_for_log(self, text: str, seconds: float) -> None:
        end = time.monotonic() + seconds
        while text not in self.serial.read_text(errors="replace"):
            assert time.monotonic() < end, f"the log has no line with {text!r}"
            time.sleep(0.5)


def store(cranos: Cranos, count: int, **options) -> Run:
    """Runs the guest from its firmware to `count` and stores it."""
    cranos.call("/config", {"time_zone": "UTC"})
    base = Run(cranos, **options)
    state = base.until(lambda seen: seen[-1]["n"] >= count, 120)
    assert state["started_from"] == "firmware" and base.seen[0]["n"] == 1, state["started_from"]
    state = base.take(cranos.store())
    assert state["shutdown_reason"] == "stored", state["store_error"]
    return base


def store_and_save(cranos: Cranos, count: int, **options) -> tuple[Run, dict]:
    base = store(cranos, count, **options)
    wait_until_saved(cranos)
    return base, cranos.call("/vm/uefi/stored?hash=1")


def teach(computer: Computer, cranos: Cranos, base: Run) -> int:
    """CranOS looks at the pages of a container without a picture 30 s after its start. Then they go to the drive."""
    one = Run(cranos, base)
    one.until(lambda _: cranos.call("/vm/uefi/stored")["start_pages"], 60)
    cranos.stop()
    computer.wait_for_log("persisted 'base:@windows-pages'", 30)
    return cranos.call("/vm/uefi/stored")["start_pages"]


def wait_until_saved(cranos: Cranos) -> None:
    begin = time.monotonic()
    while (stored := cranos.call("/vm/uefi/stored"))["disk"] != "saved":
        assert stored["present"] and time.monotonic() < begin + 120, stored
        time.sleep(0.2)
    print(f"the copy is on the disk after {time.monotonic() - begin:.1f} s: {stored['about']}", flush=True)


def goes_on(cranos: Cranos, base: Run, stored: dict) -> Run:
    last, one = base.seen[-1], Run(cranos, base)
    state = one.until(lambda seen: len(seen) >= 1)
    assert state["started_from"] == "copy", state["copy_refused"]
    check_goes_on(last, one, "container after the power-off")
    assert cranos.call("/vm/uefi/stored?hash=1")["hash"] == stored["hash"], "the copy from the disk has other bytes"
    state = one.until(lambda seen: seen[-1]["n"] >= last["n"] + 15)
    check_steps(one.seen, "container after the power-off")
    assert "start" not in one.text and not state["debug_tail"], "the firmware ran in the container"
    cranos.stop()
    assert cranos.call("/vm/uefi/stored?hash=1")["hash"] == stored["hash"], "a container changed the copy"
    return one


def check_drive(computer: Computer) -> None:
    saved = computer.store()
    assert b"base:@windows" in saved and b"CRANSEAL" in saved, "the store has no copy of the guest"
    assert b"STORED_PROBE" not in saved and "STORED_PROBE".encode("utf-16le") not in saved, "a person can read the guest"
    key = computer.key()
    assert len(set(key)) > 8, "this is no key"
    for name, blob in (("drive", computer.data.read_bytes()), ("boot drive", computer.esp.read_bytes())):
        assert key not in blob, f"the {name} holds the key"
    assert key.hex() not in computer.log.lower(), "the log holds the key"


def unlock(computer: Computer) -> None:
    # Without a token a locked computer answers only its health.
    computer.person.type(PASSWORD + "\n")
    end = time.monotonic() + 15
    while computer.person.client.post_json("/input", dict(type="mouse", x=5, y=5))[0] == 423:
        assert time.monotonic() < end, "the password does not open the desktop"
        time.sleep(0.2)
    # The desktop opens a moment before the key is there. A start by hand does not wait for it.
    computer.wait_for_log("the password gave a key after", 30)


def exercise(computer: Computer) -> None:
    with computer.on() as cranos:
        base, stored = store_and_save(cranos, 8)
        pages = teach(computer, cranos, base)
    check_drive(computer)
    print("PASS the drive holds the guest only encrypted", flush=True)

    with computer.on() as cranos:
        goes_on(cranos, base, stored)
        assert cranos.call("/vm/uefi/stored")["start_pages"] == pages, "the drive has other pages"
    print(f"PASS the guest goes on after a power-off, and CranOS knows {pages} of its pages", flush=True)

    computer.variables.rename(computer.tmp / "old.fd")
    with computer.on() as cranos:
        base, stored = store_and_save(cranos, 12)
        assert not cranos.call("/vm/uefi/stored")["start_pages"], "these pages belong to the copy without a key"
        pages = teach(computer, cranos, base)
    assert "this computer has no key for it" in computer.log, "the log does not name the reason"
    with computer.on() as cranos:
        goes_on(cranos, base, stored)
        assert cranos.call("/vm/uefi/stored")["start_pages"] == pages, "the drive has other pages"
    print("PASS a computer without the key makes a new copy", flush=True)

    change_one_byte(computer.data)
    with computer.on() as cranos:
        base, stored = store_and_save(cranos, 5)
    assert "belongs to another state" in computer.log, "the log does not name the reason"
    print("PASS a changed disk makes a new copy", flush=True)

    before, key = computer.store(), computer.key()
    at = before.index(b"CRANSEAL")
    with computer.on() as cranos:
        goes_on(cranos, base, stored)
        set_password(computer.person)
        computer.wait_for_log("no old memory of a program without copies is on the disk", 180)
        wait_until_saved(cranos)
    check_drive(computer)
    assert before[at:at + 4096] not in computer.store(), "the drive still has the copy with the key of the firmware"
    print("PASS a password replaces the copy on the drive", flush=True)

    with computer.on() as cranos:
        unlock(computer)
        goes_on(cranos, base, stored)
        change_password(computer.person, PASSWORD, "")
    print("PASS the guest goes on after a power-off with a password", flush=True)

    with computer.on() as cranos:
        store_and_save(cranos, 5)
    assert "this computer has no key for it" in computer.log, "the log does not name the reason"
    check_drive(computer)
    second = computer.key()
    assert second != key, "the old key is still valid"
    for old in key, second:
        assert old not in computer.esp.read_bytes() and old.hex() not in computer.log.lower(), "a key left the firmware"
    print("PASS after the removal of the password the firmware has another key, and CranOS makes a new copy", flush=True)


def with_two_processors(computer: Computer, older: Path | None, has_room: bool) -> None:
    def number(cranos: Cranos) -> int:
        return cranos.call("/vm/uefi/stored")["processors"]

    with computer.on() as cranos:
        one, stored_one = store_and_save(cranos, 8, processors=1)
    fault = FaultDisk(computer.data, computer.tmp / "fault")
    with computer.on(fault=fault) as cranos:
        goes_on(cranos, one, stored_one)
        assert number(cranos) == 1
        two = store(cranos, 8, processors=2)
        refused = cranos.status()["copy_refused"]
        assert refused == "the stored one has another number of processors: 1", refused
        assert number(cranos) == 2
        fault.slow["write"], written = 0.2, fault.count["write"]
        end = time.monotonic() + 60
        while (disk := cranos.call("/vm/uefi/stored")["disk"]) != "saving" or fault.count["write"] < written + 5:
            assert disk != "saved" and time.monotonic() < end, f"no power cut in the save: {disk}"
            time.sleep(0.05)
    fault.close()
    case = "stays until the new one is complete" if has_room else "left first, because the store has no place for both"
    assert f"the older copy of 'base:@windows' {case}" in computer.log, "the log does not name the case"
    with computer.on() as cranos:
        if has_room:
            goes_on(cranos, one, stored_one)
            assert number(cranos) == 1
        else:
            state = Run(cranos, processors=1).until(lambda seen: len(seen) >= 1, 120)
            assert state["started_from"] == "firmware", "a copy without its end came back"
            cranos.stop()
        print(f"PASS a power cut in the save, the older copy {case}", flush=True)
        two, stored_two = store_and_save(cranos, 8, processors=2)
        check_both(two.text, "guest with two processors", 7)
    assert has_room or b"mine/program" in computer.store(), "the memory of a program left for the guest"
    with computer.on() as cranos:
        container = goes_on(cranos, two, stored_two)
        check_both(container.text, "container after the power-off", 14)
        assert number(cranos) == 2
    print("PASS both processors go on after a power-off", flush=True)
    if older:
        with computer.on(older) as cranos:
            base, stored = store_and_save(cranos, 5)
        assert "belongs to another state" in computer.log, "the log does not name the reason"
        with computer.on() as cranos:
            goes_on(cranos, base, stored)
            assert number(cranos) == 1
        print("PASS an older CranOS makes a copy of its own, and this copy starts", flush=True)


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--efi", required=True, type=Path)
    args.add_argument("--ovmf", type=Path, default=Path("/cranos/OVMF.fd"))
    args.add_argument("--probe-efi", type=Path, help="a built uefi_stored_probe.efi")
    args.add_argument("--two", action="store_true", help="only the part with two processors")
    args.add_argument("--small", action="store_true", help="with --two: the store has a place for only one copy")
    args.add_argument("--older-efi", type=Path, help="with --two: a CranOS that stores only guests with one processor")
    args.add_argument("--capture", type=Path, help="keep the last serial log of CranOS in this folder")
    args = args.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-stored-disk-") as folder:
        tmp = Path(folder)
        guest = args.probe_efi or tmp / "probe.efi"
        if args.probe_efi is None:
            subprocess.run(["rustc", "+nightly", "--edition", "2024", "--target", "x86_64-unknown-uefi",
                            "-C", "opt-level=s", "-C", "panic=abort",
                            str(SCRIPTS / "uefi_stored_probe.rs"), "-o", str(guest)], check=True)
        image, esp, data, store = tmp / "probe.img", tmp / "esp.img", tmp / "data.img", tmp / "empty.img"
        build_image(str(guest), str(image), None)
        with open(image, "r+b") as file:
            file.seek((BLOCK + 1) * 512)
            # A container must live for 30 s.
            file.write(b"WORK".ljust(8, b"\0") + b"TWO".ljust(8, b"\0") if args.two else b"LONG")
        build_image(str(args.efi), str(esp), None)
        older = args.older_efi and tmp / "older.img"
        if older:
            build_image(str(args.older_efi), str(older), None)
        if args.small:
            # mkfs.ext4 gives a smaller volume blocks of 1024 bytes, and the store needs 4096.
            write_store(store, {"mine/program": 480}, spare_mib=SMALL_MIB)
        else:
            store.write_bytes(b"\1" * (STORE_MIB << 20))
        build_ext4_with_files(data, {"cranos_root/cranos/OVMF.fd": args.ovmf, f"cranos_root{IMAGE}": image,
                                     "cranos_root/cranos/snapshots.img": store})
        store.unlink()
        computer = Computer(tmp, esp, data)
        try:
            with_two_processors(computer, older, not args.small) if args.two else exercise(computer)
        finally:
            if args.capture:
                args.capture.mkdir(parents=True, exist_ok=True)
                (args.capture / "serial.log").write_text(computer.log)
    print("PASS stored UEFI guest on the disk")


if __name__ == "__main__":
    main()
