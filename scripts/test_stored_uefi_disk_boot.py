#!/usr/bin/env python3
"""Keep a stored UEFI guest on the disk while the computer is off (#415 point 110).

The guest is `scripts/uefi_stored_probe.rs`, see `test_stored_uefi_boot.py`. The steps:

1. CranOS stores the guest and saves it. The drive holds no text of the guest, and nothing but the variables
   of the firmware holds the key.
2. After a power-off a container goes on at the next count. No firmware runs, and all bytes of the copy are
   the same.
3. The drive is in a computer without the key. The guest starts from the firmware, and CranOS saves a new copy.
4. The image of the guest has one changed byte. The guest starts from the firmware.
5. A person sets a password. The copy leaves the drive, and zeros lie in its place. The person removes the
   password again. The guest stays in the RAM, because CranOS has no key until the next start.
6. The next start makes another key, and a new copy goes to the drive. Then the person sets a password.
7. CranOS starts with the password. The drive gets no copy.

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
from make_usb_image import build_image
from test_lock_boot import PASSWORD, Person, set_password
from test_pooled_vfs_boot import start_qemu
from test_stored_uefi_boot import IMAGE, SCRIPTS, Cranos, Run, change_one_byte, check_goes_on, check_steps
from test_uefi_vm_boot import build_ext4_with_files

STORE_MIB = 1024
# The copy of this guest is a little longer.
COPY = 8 << 20
KEY_NAME = "CranosBoardKey\0".encode("utf-16le")
# The start of the header of a variable in OVMF: the mark and the state "added".
VALID_HEAD = b"\xaa\x55\x3f\x00"


class Computer:
    def __init__(self, tmp: Path, esp: Path, data: Path):
        self.tmp, self.esp, self.data = tmp, esp, data
        self.variables = tmp / "variables.fd"
        self.log = ""

    @contextmanager
    def on(self):
        """The computer runs from here to the end of the block. Then CranOS turns it off."""
        old = self.variables if self.variables.exists() else None
        keys = self.tmp / f"{secrets.token_hex(4)}.qmp"
        process, port, log = start_qemu(self.tmp, self.esp, self.data, cpus=4, variables=old,
                                        more=("-qmp", f"unix:{keys},server=on,wait=off"))
        cranos = Cranos(port)
        self.person = Person(CranosClient("127.0.0.1", port), None, keys)
        self.serial = log
        try:
            yield cranos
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


def store_and_save(cranos: Cranos, count: int) -> tuple[dict, dict]:
    """Runs the guest from its firmware to `count` and waits until its copy is on the disk."""
    cranos.call("/config", {"time_zone": "UTC"})
    base = Run(cranos)
    state = base.until(lambda seen: seen[-1]["n"] >= count, 120)
    assert state["started_from"] == "firmware" and base.seen[0]["n"] == 1, state["started_from"]
    state = base.take(cranos.store())
    assert state["shutdown_reason"] == "stored", state["store_error"]
    begin = time.monotonic()
    while (stored := cranos.call("/vm/uefi/stored"))["disk"] != "saved":
        assert stored["present"] and time.monotonic() < begin + 120, stored
        time.sleep(0.2)
    print(f"the copy is on the disk after {time.monotonic() - begin:.1f} s: {stored['about']}", flush=True)
    return base.seen[-1], cranos.call("/vm/uefi/stored?hash=1")


def goes_on(cranos: Cranos, last: dict, stored: dict) -> None:
    one = Run(cranos)
    state = one.until(lambda seen: len(seen) >= 1)
    assert state["started_from"] == "copy", state["copy_refused"]
    check_goes_on(last, one, "container after the power-off")
    assert cranos.call("/vm/uefi/stored?hash=1")["hash"] == stored["hash"], "the copy from the disk has other bytes"
    state = one.until(lambda seen: seen[-1]["n"] >= last["n"] + 15)
    check_steps(one.seen, "container after the power-off")
    assert "start" not in one.text and not state["debug_tail"], "the firmware ran in the container"
    cranos.stop()
    assert cranos.call("/vm/uefi/stored?hash=1")["hash"] == stored["hash"], "a container changed the copy"


def check_drive(computer: Computer) -> None:
    saved = computer.store()
    assert b"base:@windows" in saved and b"CRANSEAL" in saved, "the store has no copy of the guest"
    assert b"STORED_PROBE" not in saved and "STORED_PROBE".encode("utf-16le") not in saved, "a person can read the guest"
    key = computer.key()
    assert len(set(key)) > 8, "this is no key"
    for name, blob in (("drive", computer.data.read_bytes()), ("boot drive", computer.esp.read_bytes())):
        assert key not in blob, f"the {name} holds the key"
    assert key.hex() not in computer.log.lower(), "the log holds the key"


def stays_in_ram(cranos: Cranos) -> None:
    for _ in range(20):
        seen = cranos.call("/vm/uefi/stored")
        assert seen["present"] and seen["disk"] == "no copy", seen
        time.sleep(0.5)


def password_removes_the_copy(computer: Computer, cranos: Cranos) -> None:
    set_password(computer.person)
    computer.wait_for_log("no old memory of a program without copies is on the disk", 180)
    seen = cranos.call("/vm/uefi/stored")
    assert seen["present"] and seen["disk"] == "no copy", seen


def exercise(computer: Computer) -> None:
    with computer.on() as cranos:
        last, stored = store_and_save(cranos, 8)
    check_drive(computer)
    print("PASS the drive holds the guest only encrypted", flush=True)

    with computer.on() as cranos:
        goes_on(cranos, last, stored)
    print("PASS the guest goes on after a power-off", flush=True)

    computer.variables.rename(computer.tmp / "old.fd")
    with computer.on() as cranos:
        last, stored = store_and_save(cranos, 12)
    assert "this computer has no key for it" in computer.log, "the log does not name the reason"
    with computer.on() as cranos:
        goes_on(cranos, last, stored)
    print("PASS a computer without the key makes a new copy", flush=True)

    change_one_byte(computer.data)
    with computer.on() as cranos:
        last, stored = store_and_save(cranos, 5)
    assert "belongs to another state" in computer.log, "the log does not name the reason"
    print("PASS a changed disk makes a new copy", flush=True)

    before, key = computer.store(), computer.key()
    at = before.index(b"CRANSEAL")
    assert before.count(0, at, at + COPY) < COPY // 2, "the test looks at a wrong place"
    with computer.on() as cranos:
        goes_on(cranos, last, stored)
        password_removes_the_copy(computer, cranos)
        print("PASS a password removes the copy from the drive", flush=True)
        person = computer.person
        person.press(tag="lock:remove")
        person.type(PASSWORD + "\n")
        person.opened()
        person.control(tag="lock:set")
        stays_in_ram(cranos)
        goes_on(cranos, last, stored)
    after = computer.store()
    assert b"CRANSEAL" not in after, "the drive still has a copy"
    assert after.count(0, at, at + COPY) == COPY, "the drive still has blocks of the copy"
    print("PASS without the password the guest stays in the RAM until the next start", flush=True)

    with computer.on() as cranos:
        store_and_save(cranos, 5)
        password_removes_the_copy(computer, cranos)
    second = computer.key()
    assert second != key, "the old key is still valid"
    for old in key, second:
        assert old not in computer.esp.read_bytes() and old.hex() not in computer.log.lower(), "a key left the firmware"
    print("PASS the next start makes another key and a new copy", flush=True)

    with computer.on() as cranos:
        # Without a token a locked computer answers only its health.
        computer.person.type(PASSWORD + "\n")
        end = time.monotonic() + 15
        while computer.person.client.post_json("/input", dict(type="mouse", x=5, y=5))[0] == 423:
            assert time.monotonic() < end, "the password does not open the desktop"
            time.sleep(0.2)
        base = Run(cranos)
        base.until(lambda seen: seen[-1]["n"] >= 5, 120)
        base.take(cranos.store())
        stays_in_ram(cranos)
    assert b"CRANSEAL" not in computer.store(), "a copy went to the drive"
    assert computer.key() not in (key, second), "the second old key is still valid"
    print("PASS with a password no copy goes to the drive", flush=True)


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--efi", required=True, type=Path)
    args.add_argument("--ovmf", type=Path, default=Path("/cranos/OVMF.fd"))
    args.add_argument("--probe-efi", type=Path, help="a built uefi_stored_probe.efi")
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
        build_image(str(args.efi), str(esp), None)
        store.write_bytes(b"\1" * (STORE_MIB << 20))
        build_ext4_with_files(data, {"cranos_root/cranos/OVMF.fd": args.ovmf, f"cranos_root{IMAGE}": image,
                                     "cranos_root/cranos/snapshots.img": store})
        store.unlink()
        computer = Computer(tmp, esp, data)
        try:
            exercise(computer)
        finally:
            if args.capture:
                args.capture.mkdir(parents=True, exist_ok=True)
                (args.capture / "serial.log").write_text(computer.log)
    print("PASS stored UEFI guest on the disk")


if __name__ == "__main__":
    main()
