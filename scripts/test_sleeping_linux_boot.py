#!/usr/bin/env python3
"""A Linux system sleeps on the disk (hibernation). CranOS must not change a byte of that disk.

The journal of the partition holds changes, as it does under a system that sleeps. The memory of the
system is in a swap partition, and then in a swap file with its place in an EFI variable. The saved
memory of programs is on the same partition, so CranOS starts the storage service by itself. Both
programs must stay closed and give the reason. After Linux woke up and shut down, both start again.

The host needs KVM with nested AMD SVM.
"""
import argparse
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import time
import uuid

from test_pooled_vfs_boot import ovmf_paths, wait_storage_ready
from test_shared_partition_boot import BLOCK, FOLDER, LABELS, START, VOLUME, Test, build, check_files, extents

SWAP_FILE = "swapfile"
ASLEEP = "Linux is asleep on this disk. Start it and shut it down, then CranOS can write here."
SYSTEMD = uuid.UUID("8cf2644b-4b0b-428f-9387-6d876050dc67")


def add_variable(template, out, name, value):
    """Write an EFI variable into the store of the firmware."""
    store = bytearray(template.read_bytes())
    at = struct.unpack_from("<H", store, 48)[0] + 28
    while struct.unpack_from("<H", store, at)[0] == 0x55AA:
        at += (60 + sum(struct.unpack_from("<II", store, at + 36)) + 3) & ~3
    name, value = ((text + "\0").encode("utf-16-le") for text in (name, value))
    entry = struct.pack("<HBBI28xII16s", 0x55AA, 0x3F, 0, 7, len(name), len(value), SYSTEMD.bytes_le) + name + value
    assert set(store[at:at + len(entry) + 60]) == {0xFF}, "the store has no free place"
    store[at:at + len(entry)] = entry
    out.write_bytes(store)


def write_swap(path, at, name):
    """Write the first page of a swap space."""
    page = bytearray(BLOCK)
    struct.pack_into("<II", page, 1024, 1, 1000)
    page[1024 + 12:1024 + 28] = bytes(range(16))
    page[-10:] = name.ljust(10, b"\0")
    with path.open("r+b") as file:
        file.seek(at)
        file.write(page)


def differences(before, after):
    """Give the offset, the old value and the new value of each changed byte."""
    found, at = [], 0
    with before.open("rb") as old, after.open("rb") as new:
        while part := old.read(1 << 20):
            other = new.read(1 << 20)
            if part != other:
                found += [(at + n, a, b) for n, (a, b) in enumerate(zip(part, other, strict=True)) if a != b]
            at += len(part)
    return found


def leave_open(test, disk, **options):
    """Both programs run and the service has the volume. Then the computer goes off."""
    test.stores = True
    test.boot(**options)
    wait_storage_ready(test.d)
    test.wait("a volume for writing", 30, lambda: test.vfs("write", "note").get("ok"))
    assert test.eject().get("ok")
    for label in LABELS:
        test.start(label)
    # Linux writes a change after at most five seconds. No file gets lost, but the journal is not empty.
    time.sleep(7)
    test.lose_power()
    with disk.open("rb") as file:
        file.seek(START + 1024 + 0x60)
        assert file.read(1)[0] & 4, "the partition is unmounted"


def sleep(test, disk, what, **options):
    print(f"Linux sleeps in {what}", flush=True)
    before = disk.with_name("before.img")
    shutil.copyfile(disk, before)
    test.stores = False
    test.boot(**options)
    # The store of the saved memory starts it.
    test.wait("start of the service", 60, lambda: test.d.get("/storage/service")["state"] == "ready")
    test.check(ASLEEP in test.text(), f"{what}: no message")
    for label in LABELS:
        at = len(test.text())
        test.start(label, works=False)
        test.check(ASLEEP in test.text()[at:], f"{what}: {label} does not give the reason")
    reply = test.vfs("write", "new")
    test.check("error" in reply, f"{what}: a write into a file gives {reply}")
    ask = {"action": "files_change", "op": "access", "path": "/vol0/note"}
    reply = json.loads(test.d.client.post_json("/desktop", ask)[1])
    test.check(reply.get("reason") == ASLEEP, f"{what}: Files does not give the reason: {reply}")
    reply = test.vfs("read", "note")
    test.check(reply.get("ok"), f"{what}: the files are not readable: {reply}")
    test.eject()
    test.lose_power()
    changed = differences(before, disk)
    print(f"  {len(changed)} bytes of the disk changed", flush=True)
    # A bad bit in the memory of the host changes one bit of one byte. A write by CranOS changes more.
    for at, old, new in changed[:64]:
        print(f"    byte {at:#x}: {old:#04x} became {new:#04x}", flush=True)
    test.check(not changed, f"{what}: CranOS changed the disk")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "storage-kernel"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--work", type=Path, help="folder for the temporary disks")
    args = parser.parse_args()
    args.old_storage, args.without_store = None, False
    with tempfile.TemporaryDirectory(prefix="cranos-sleeping-linux-", dir=args.work) as directory:
        tmp = Path(directory)
        build(tmp, args, {SWAP_FILE: 16 * BLOCK})
        disk, swap, variables = tmp / "data.img", tmp / "swap.img", tmp / "variables.fd"
        swap.write_bytes(bytes(8 << 20))
        with disk.open("rb") as file:
            file.seek(START + 1024 + 104)
            identifier = uuid.UUID(bytes=file.read(16))
        page = extents(disk, SWAP_FILE)[0][1]
        add_variable(ovmf_paths()[1], variables, "HibernateLocation",
                     f'{{"uuid":"{identifier}","offset":{page},"kernelVersion":"6.18.1-arch1-1","osReleaseId":"arch"}}')
        test = Test(tmp, args.capture, True, False)
        try:
            write_swap(swap, 0, b"SWAPSPACE2")
            leave_open(test, disk, volumes=[swap])
            write_swap(swap, 0, b"S1SUSPEND")
            sleep(test, disk, "a swap partition", volumes=[swap])

            write_swap(swap, 0, b"SWAPSPACE2")
            leave_open(test, disk, volumes=[swap])
            write_swap(disk, START + page * BLOCK, b"S1SUSPEND")
            sleep(test, disk, "a swap file", variables=variables)

            print("Linux is awake again, but the EFI variable stays", flush=True)
            write_swap(disk, START + page * BLOCK, b"SWAPSPACE2")
            test.stores = True
            test.boot(variables=variables)
            for label in LABELS:
                test.use(label)
                test.use(label, continues=True)
            assert test.eject().get("ok")
            test.lose_power()
            # A power cut soon after a start can take its line, because Linux writes it later.
            check_files(test, tmp, lines=False)
        finally:
            if test.qemu.poll() is None:
                test.lose_power()
    assert not test.faults, "\n" + "\n".join(test.faults)
    print("PASS CranOS changes no disk with a sleeping Linux system")


if __name__ == "__main__":
    sys.exit(main())
