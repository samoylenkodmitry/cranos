#!/usr/bin/env python3
"""Plug USB sticks in and pull them out while CranOS runs.

driver  Read sticks byte by byte over the raw interface. Pull a stick and put another one into its
        port. Let a stick give errors, no answer, or late answers, and pull it during a read.
hub     Plug sticks, a keyboard and another hub into hubs that were empty at the start. Pull them out.
start   Start CranOS from a stick with a GPT, and from one with the older partition table.

The emulator shows the order of the requests. It does not show the speed or the faults of a real
stick, so the test does not replace a run on hardware.
"""
import argparse
import json
import os
from pathlib import Path
import re
import secrets
import socket
import struct
import tempfile
import threading
import time
import urllib.error

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from make_usb_image import build_image
from test_disk_faults_boot import Machine
from test_task_boot import probe

MIB = 1 << 20
SECTOR = 512
# A caller that cannot do other work waits so long for a stick.
PATIENCE = 3
CASES = ("driver", "hub", "start", "start-mbr")


class Sticks(Machine):
    """The ports of the computer. A stick is an image file or an address of a disk with faults."""

    def plug(self, name, image, port, bus="usb.0", **options):
        backend = ({"driver": "nbd", "server": {"type": "unix", "path": image.uri.removeprefix("nbd:unix:")}}
                   if isinstance(image, FaultDisk) else {"driver": "file", "filename": str(image)})
        self.call("blockdev-add", **{"node-name": name, "driver": "raw", "file": backend})
        self.call("device_add", driver="usb-storage", id=name, bus=bus, port=str(port), drive=name, **options)

    def pull(self, name):
        self.call("device_del", id=name)
        deadline = time.monotonic() + 10
        while f"ID: {name}\n" in self.text("info usb") + "\n":
            assert time.monotonic() < deadline, self.text("info usb")
            time.sleep(0.05)
        # The disk of a stick with an open request goes away after the request.
        for _ in range(200):
            try:
                return self.call("blockdev-del", **{"node-name": name})
            except AssertionError:
                time.sleep(0.05)
        raise AssertionError(f"QEMU still uses {name}")


class Disks:
    """The raw interface of CranOS. The numbers of the USB disks follow the NVMe disks."""

    def __init__(self, client, log, inside):
        self.client, self.log, self.inside = client, log, inside

    def number(self, port, before=0, timeout=10):
        """The number of the stick that opened at `port` after `before` lines."""
        deadline = time.monotonic() + timeout
        while True:
            text = self.text(before)
            if found := re.findall(rf"is usb(\d+) on port {port} ", text):
                return int(found[-1])
            assert time.monotonic() < deadline, text[-2000:]
            time.sleep(0.05)

    def text(self, before=0):
        return "\n".join(self.log.read_text(errors="replace").splitlines()[before:])

    def says(self, words, before, timeout=10):
        deadline = time.monotonic() + timeout
        while words not in self.text(before):
            assert time.monotonic() < deadline, (words, self.text(before)[-2000:])
            time.sleep(0.05)

    def lines(self):
        return len(self.log.read_text(errors="replace").splitlines())

    def read(self, number, at, size):
        """Returns the bytes, or `None` with an error of CranOS."""
        path = f"/disk/raw?disk={self.inside + number}&lba={at // SECTOR}&count={size // SECTOR}"
        try:
            return self.client.get(path)[0]
        except urllib.error.HTTPError as error:
            assert error.code == 400, error
            return None

    def same(self, number, image, piece=2 * MIB):
        expected = image.read_bytes()
        for at in range(0, len(expected), piece):
            part = expected[at:at + piece]
            assert self.read(number, at, len(part)) == part, (number, image.name, at)

    def answers(self, limit=0.5):
        start = time.monotonic()
        json.loads(self.client.get("/health")[0])
        took = time.monotonic() - start
        assert took < limit, f"the desktop answered after {took:.2f} s"


def driver(client, machine, disks, tmp):
    first, second, third = (tmp / f"{name}.img" for name in ("first", "second", "third"))
    for image, size in ((first, 24), (second, 24), (third, 8)):
        image.write_bytes(os.urandom(size * MIB))
    machine.plug("first", first, 1)
    one = disks.number(1)
    disks.same(one, first)
    # Parts that do not fit to the size of a transfer.
    whole = first.read_bytes()
    for at, size in ((SECTOR, SECTOR), (3 * SECTOR, 65 * 1024), (24 * MIB - SECTOR, SECTOR)):
        assert disks.read(one, at, size) == whole[at:at + size], (at, size)
    print("PASS a stick returns its bytes", flush=True)

    before = disks.lines()
    machine.plug("old", third, 1, bus="slow.0")
    disks.same(disks.number(1, before), third)
    machine.pull("old")
    print("PASS a stick at a USB 2 port returns its bytes", flush=True)

    before = disks.lines()
    machine.pull("first")
    machine.plug("second", second, 1)
    two = disks.number(1, before)
    assert disks.read(one, 0, 4096) is None, "a request reached the wrong stick"
    disks.same(two, second)
    before = disks.lines()
    machine.plug("first", first, 2)
    three = disks.number(2, before)
    machine.pull("second")
    assert disks.read(two, 0, 4096) is None and disks.read(one, 0, 4096) is None
    disks.same(three, first)
    machine.pull("first")
    print("PASS a number of a stick that is gone never names another stick", flush=True)

    faulty = FaultDisk(third, tmp / "third.sock")
    before = disks.lines()
    machine.plug("faulty", faulty, 1)
    four = disks.number(1, before)
    disks.same(four, third)
    faulty.fail = {"read"}
    assert disks.read(four, 0, 4096) is None
    faulty.fail = set()
    disks.same(four, third)
    print("PASS a stick works again after an error", flush=True)

    faulty.open.clear()
    start = time.monotonic()
    assert disks.read(four, 0, 4096) is None
    took = time.monotonic() - start
    assert took < PATIENCE + 1, took
    disks.answers()
    # Nobody waits for this stick a second time.
    start = time.monotonic()
    assert disks.read(four, 0, 4096) is None and time.monotonic() - start < 0.5
    faulty.open.set()
    deadline = time.monotonic() + 30
    while disks.read(four, 0, 4096) != third.read_bytes()[:4096]:
        assert time.monotonic() < deadline, "the stick did not come back"
        disks.answers()
        time.sleep(0.2)
    disks.same(four, third)
    print(f"PASS a stick without an answer stops the desktop once for {took:.1f} s and works again later", flush=True)

    # QEMU stops the whole computer at a pull until the disk answers its last request.
    faulty.hold["read"] = 1.5
    result = []
    reader = threading.Thread(target=lambda: result.append(disks.read(four, 1 * MIB, 4096)))
    reader.start()
    time.sleep(0.5)
    machine.call("device_del", id="faulty")
    start = time.monotonic()
    reader.join(10)
    assert result == [None] and time.monotonic() - start < 1, (result, time.monotonic() - start)
    disks.answers()
    before = disks.lines()
    machine.plug("second", second, 2)
    disks.same(disks.number(2, before), second)
    print("PASS a read ends when the stick is pulled, and the next stick works", flush=True)


def hub(client, machine, disks, tmp):
    """Port 1 has an empty hub from the start. Port 2 has a hub with a stick in its first port."""
    images = {name: tmp / f"{name}.img" for name in ("early", "first", "second", "third")}
    for name in ("first", "second", "third"):
        images[name].write_bytes(os.urandom(4 * MIB))
    early = disks.number("2.1")
    disks.same(early, images["early"])
    print("PASS a stick in a hub from the start returns its bytes", flush=True)

    before = disks.lines()
    machine.plug("first", images["first"], "1.2", bus="slow.0")
    first = disks.number("1.2", before)
    machine.plug("second", images["second"], "1.3", bus="slow.0")
    second = disks.number("1.3", before)
    for number, name in ((first, "first"), (second, "second"), (early, "early")):
        disks.same(number, images[name])
    disks.answers()
    print("PASS an empty hub takes two sticks later", flush=True)

    before = disks.lines()
    machine.pull("first")
    disks.says("Unplugged USB Mass Storage on port 1.2", before)
    assert disks.read(first, 0, 4096) is None
    machine.plug("third", images["third"], "1.2", bus="slow.0")
    third = disks.number("1.2", before)
    assert third not in (first, second, early) and disks.read(first, 0, 4096) is None
    for number, name in ((third, "third"), (second, "second"), (early, "early")):
        disks.same(number, images[name])
    print("PASS a pull in a hub leaves its other devices alone", flush=True)

    before = disks.lines()
    machine.call("device_add", driver="usb-kbd", id="keys", bus="slow.0", port="1.4")
    disks.says("on port 1.4 (", before)
    machine.call("device_del", id="keys")
    disks.says("Unplugged USB HID device(s) on port 1.4", before)
    disks.same(third, images["third"])
    print("PASS a keyboard comes and goes at the hub", flush=True)

    # A hub behind a hub. Its pull takes the stick away.
    before = disks.lines()
    machine.call("device_add", driver="usb-hub", id="inner", bus="slow.0", port="1.5")
    machine.plug("first", images["first"], "1.5.3", bus="slow.0")
    inner = disks.number("1.5.3", before)
    disks.same(inner, images["first"])
    machine.call("device_del", id="inner")
    disks.says("Unplugged USB Mass Storage on port 1.5", before)
    assert disks.read(inner, 0, 4096) is None
    disks.same(second, images["second"])
    disks.answers()
    print("PASS a hub behind a hub works, and its pull ends its devices", flush=True)

    # The hub at the computer goes away with all its devices and comes back.
    before = disks.lines()
    machine.call("device_del", id="dock")
    disks.says("Unplugged USB Mass Storage on port 1", before)
    assert disks.read(second, 0, 4096) is None and disks.read(third, 0, 4096) is None
    disks.same(early, images["early"])
    before = disks.lines()
    machine.call("device_add", driver="usb-hub", id="dock", bus="slow.0", port="1")
    machine.call("blockdev-add", **{"node-name": "again", "driver": "raw", "read-only": True,
                                    "file": {"driver": "file", "filename": str(images["early"]), "locking": "off"}})
    machine.call("device_add", driver="usb-storage", id="again", bus="slow.0", port="1.1", drive="again")
    disks.same(disks.number("1.1", before), images["early"])
    print("PASS a hub that comes back takes new devices", flush=True)


def with_old_table(image):
    """Replaces the GPT of a disk with one partition by a table in the first sector."""
    with open(image, "r+b") as disk:
        disk.seek(2 * SECTOR + 32)
        first, last = struct.unpack("<QQ", disk.read(16))
        size = disk.seek(0, os.SEEK_END) // SECTOR
        table = bytearray(SECTOR)
        table[446:462] = struct.pack("<BBBBBBBBII", 0x80, 0, 2, 0, 0xEF, 0xFF, 0xFF, 0xFF, first, last - first + 1)
        table[510:512] = b"\x55\xAA"
        disk.seek(0)
        disk.write(bytes(table) + bytes(33 * SECTOR))
        disk.seek((size - 33) * SECTOR)
        disk.write(bytes(33 * SECTOR))


def start_stick(client, machine, tmp):
    """CranOS started from the stick at port 1. Another stick is at port 2."""
    disks = Disks(client, tmp / "serial.log", 0)
    log = disks.log.read_text(errors="replace")
    assert "[CRANOS_READY]" in log and "nvme0p" not in log, log
    disks.same(disks.number(1), tmp / "esp.img")
    disks.same(disks.number(2), tmp / "other.img")
    print("PASS CranOS starts from a stick and reads it", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--case", choices=CASES, action="append", help="run only this case")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    for case in args.case or CASES:
        with tempfile.TemporaryDirectory(prefix="cranos-usb-") as folder:
            tmp = Path(folder)
            token = secrets.token_hex(32)
            build_image(str(args.efi), str(tmp / "esp.img"), None, token=token,
                        net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
            if case == "start-mbr":
                with_old_table(tmp / "esp.img")
            (tmp / "other.img").write_bytes(os.urandom(4 * MIB))
            endpoint = tmp / "usb.qmp"

            def run(port):
                client = CranosClient("127.0.0.1", port, token=token)
                sock = socket.socket(socket.AF_UNIX)
                sock.connect(str(endpoint))
                machine = Sticks(sock, sock.makefile("r"))
                if case in ("driver", "hub"):
                    {"driver": driver, "hub": hub}[case](client, machine, Disks(client, tmp / "serial.log", 1), tmp)
                else:
                    start_stick(client, machine, tmp)

            devices = ["-qmp", f"unix:{endpoint},server=on,wait=off", "-device", "qemu-xhci,id=usb,p2=8,p3=8"]
            if case in ("driver", "hub"):
                devices += ["-device", "qemu-xhci,id=slow,p2=4,p3=0"]
                boot = "nvme"
            else:
                devices += ["-drive", f"id=other,if=none,format=raw,file={tmp / 'other.img'}",
                            "-device", "usb-storage,bus=usb.0,port=2,drive=other"]
                boot = "usb-storage,bus=usb.0,port=1"
            if case == "hub":
                (tmp / "early.img").write_bytes(os.urandom(4 * MIB))
                devices += ["-device", "usb-hub,id=dock,bus=slow.0,port=1", "-device", "usb-hub,id=desk,bus=slow.0,port=2",
                            "-drive", f"id=early,if=none,format=raw,file={tmp / 'early.img'},file.locking=off",
                            "-device", "usb-storage,bus=slow.0,port=2.1,drive=early"]
            try:
                probe(tmp, tmp / "esp.img", cpus=4, console_token=token, exercise=run,
                      first_devices=devices, esp_device=boot)
            finally:
                (args.capture / f"{case}.log").write_bytes((tmp / "serial.log").read_bytes())


if __name__ == "__main__":
    main()
