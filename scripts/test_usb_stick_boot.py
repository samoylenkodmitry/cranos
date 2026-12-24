#!/usr/bin/env python3
"""Plug USB sticks in and pull them out while CranOS runs.

driver  Read sticks byte by byte over the raw interface. Pull a stick and put another one into its
        port. Let a stick give errors, no answer, or late answers, and pull it during a read.
slow    The storage service opens a stick that needs a long time for each request. The desktop must
        answer meanwhile.

The case `slow` needs KVM with nested AMD SVM, mkfs.exfat and a C compiler with a static libc.

The emulator shows the order of the requests. It does not show the speed or the faults of a real
stick, so the test does not replace a run on hardware.
"""
import argparse
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from make_usb_image import build_image
from test_disk_faults_boot import Machine
from test_file_ops_boot import WINDOWS, file_system, write_disk
from test_storage_faults_boot import BUILD
from test_task_boot import probe

MIB = 1 << 20
SECTOR = 512
# A caller that cannot do other work waits so long for a stick.
PATIENCE = 3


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
            text = "\n".join(self.log.read_text(errors="replace").splitlines()[before:])
            if found := re.findall(rf"is usb(\d+) on port {port} ", text):
                return int(found[-1])
            assert time.monotonic() < deadline, text[-2000:]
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

    machine.plug("old", third, 1, bus="slow.0")
    disks.same(disks.number(1, disks.lines() - 5), third)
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

    faulty.open.clear()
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
    faulty.open.set()
    print("PASS a read ends when the stick is pulled, and the next stick works", flush=True)


def slow(client, machine, tmp):
    """The storage service of CranOS opens the volume of the stick. Each answer takes 0.4 s."""
    (tmp / "disk.exfat").write_bytes(b"")
    subprocess.run(["truncate", "-s", "32M", tmp / "disk.exfat"], check=True)
    subprocess.run(["mkfs.exfat", "-n", "SLOW", tmp / "disk.exfat"], check=True, stdout=subprocess.DEVNULL)
    write_disk(tmp / "slow.img", [(tmp / "disk.exfat", WINDOWS)])
    faulty = FaultDisk(tmp / "slow.img", tmp / "slow.sock")
    machine.plug("slow", faulty, 1)
    log = tmp / "serial.log"
    wait_for(lambda: "is usb0 on port 1 " in log.read_text(errors="replace"), "no stick")
    client.post_json("/storage/service/start", {})
    wait_for(lambda: "[storage-service] launching" in log.read_text(errors="replace"), "no service")
    faulty.delay = 0.4
    longest, before = 0, faulty.delayed
    end = time.monotonic() + 60
    while (state := json.loads(client.get("/storage/service")[0]))["state"] != "ready":
        assert time.monotonic() < end, state
        start = time.monotonic()
        client.get("/health")
        longest = max(longest, time.monotonic() - start)
        time.sleep(0.02)
    requests = faulty.delayed - before
    faulty.delay = 0
    assert requests >= 5, f"the service read only {requests} times"
    assert any(part["vol"] == "exfat0" and part["owner"] == "storage_service" for part in state["partitions"]), state
    print(f"the service opened the stick with {requests} slow requests, longest stop {longest * 1000:.0f} ms", flush=True)
    assert longest < 0.2, "the desktop waited for the stick"
    print("PASS a slow stick does not stop the desktop", flush=True)


def wait_for(check, message, timeout=20):
    end = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < end, message
        time.sleep(0.02)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--kernel", type=Path, help="kernel of the storage guest, for the case `slow`")
    parser.add_argument("--case", choices=("driver", "slow"), action="append", help="run only this case")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    for case in args.case or (("driver", "slow") if args.kernel else ("driver",)):
        with tempfile.TemporaryDirectory(prefix="cranos-usb-") as folder:
            tmp = Path(folder)
            token = secrets.token_hex(32)
            extra, disk = [], None
            if case == "slow":
                (tmp / "person/boot").mkdir(parents=True)
                shutil.copyfile(args.kernel, tmp / "person/boot/vmlinuz-linux-lts")
                disk = tmp / "person.img"
                write_disk(disk, [file_system(tmp, tmp / "person", 192)])
                subprocess.run(["bash", BUILD, tmp / "storage.cpio"], check=True, stdout=subprocess.DEVNULL)
                extra = [("STORAGE.CPO", str(tmp / "storage.cpio"))]
            build_image(str(args.efi), str(tmp / "esp.img"), None, token=token, extra_esp_files=extra,
                        net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
            endpoint = tmp / "usb.qmp"

            def run(port):
                client = CranosClient("127.0.0.1", port, token=token)
                sock = socket.socket(socket.AF_UNIX)
                sock.connect(str(endpoint))
                machine = Sticks(sock, sock.makefile("r"))
                if case == "slow":
                    slow(client, machine, tmp)
                else:
                    driver(client, machine, Disks(client, tmp / "serial.log", 1), tmp)

            devices = ("-qmp", f"unix:{endpoint},server=on,wait=off", "-device", "qemu-xhci,id=usb,p2=8,p3=8",
                       "-device", "qemu-xhci,id=slow,p2=4,p3=0")
            try:
                probe(tmp, tmp / "esp.img", model_disk=disk, cpus=4, console_token=token, exercise=run, extra_devices=devices)
            finally:
                (args.capture / f"{case}.log").write_bytes((tmp / "serial.log").read_bytes())


if __name__ == "__main__":
    main()
