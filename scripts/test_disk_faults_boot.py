#!/usr/bin/env python3
"""Break the NVMe disk of the private files during a request, then use the same files again.

Each case boots a new machine with a disposable disk behind a PCIe slot:

read    a read never completes
write   a write never completes
slow    a read completes after 8 s
flush   a flush never completes
pause   a flush completes after 4 s, and the save succeeds
fatal   the controller loses bus master access and reports a fatal status
remove  the slot loses its power during a save, then the same disk returns
other   the disk leaves while it is idle, then another disk appears in the slot, then the right one

The desktop must answer during each fault. The request must end with an error. After the recovery the
saved file must be readable and a new save must work. The test needs KVM. A fault of a real drive can
look different. This test does not replace a run on hardware.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import hashlib
import json
from pathlib import Path
import shutil
import socket
import struct
import tempfile
import threading
import time

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from make_data_volume import create
from make_usb_image import build_image
from test_storage_boot import IO_ERROR, NEW, RESTORED
from test_task_boot import probe

NAMES = {NEW: "saved a new file", RESTORED: "read the saved file", IO_ERROR: "I/O error"}
TEXT = "Новый файл".encode()
APPS = ("ONE.ELF", "TWO.ELF", "THREE.ELF")
# The driver waits 5 s for a write and 10 s for a flush. A request can also wait 5 s for the recovery.
LIMIT = 17


class Monitor:
    """Sends commands to QEMU."""

    def __init__(self, sock, stream):
        self.sock = sock
        self.stream = stream
        assert "QMP" in json.loads(self.stream.readline())
        self.call("qmp_capabilities")

    def call(self, command, **args):
        request = {"execute": command, "arguments": args}
        self.sock.sendall(json.dumps(request).encode() + b"\n")
        while True:
            reply = json.loads(self.stream.readline())
            if "event" not in reply:
                assert "return" in reply, (command, reply)
                return reply["return"]

    def add_file(self, name, path):
        self.call("blockdev-add", **{"node-name": name, "driver": "raw",
                  "file": {"driver": "file", "filename": str(path)}})

    def attach(self, name, path):
        """Adds a namespace to the controller `files`."""
        self.add_file(name, path)
        self.call("device_add", driver="nvme-ns", bus="files", id=name, drive=name, nsid=1)


class Machine(Monitor):
    """Changes the disk and its slot from outside. No call uses the network of the guest."""

    def text(self, line):
        return self.call("human-monitor-command", **{"command-line": line}).strip()

    @contextlib.contextmanager
    def paused(self):
        """The processors stand still. QEMU also completes each held request at this point."""
        self.call("stop")
        try:
            yield
        finally:
            self.call("cont")

    def config(self, bdf, register, value=None):
        """Reads or writes a PCI register of a paused machine."""
        bus, dev, func = bdf
        before = self.text("i /w 0xcf8").split("=")[1]
        address = 1 << 31 | bus << 16 | dev << 11 | func << 8 | register
        self.text(f"o /w 0xcf8 {address:#x}")
        try:
            if value is None:
                return int(self.text("i /w 0xcfc").split("=")[1], 16)
            self.text(f"o /w 0xcfc {value:#x}")
        finally:
            self.text(f"o /w 0xcf8 {before}")

    def devices(self):
        found = {}

        def walk(devices):
            for device in devices:
                found[device["qdev_id"]] = (device["bus"], device["slot"], device["function"])
                walk(device.get("pci_bridge", {}).get("devices", []))

        for bus in self.call("query-pci"):
            walk(bus["devices"])
        return found

    def hold(self, kind):
        """Each request of this kind after the next one waits for hours."""
        rates = dict.fromkeys(("bps", "bps_rd", "bps_wr", "iops", "iops_rd", "iops_wr"), 0)
        if kind:
            rates["bps_rd" if kind == "read" else "bps_wr"] = 1
        self.call("block_set_io_throttle", device="files", **rates)

    def find_slot(self):
        root = self.devices()["bay"]
        with self.paused():
            at = self.config(root, 0x34) & 0xFF
            while (header := self.config(root, at)) & 0xFF != 0x10:
                at = header >> 8 & 0xFF
        self.slot = root, at + 0x18

    def slot_power(self, on):
        """The write of a held request ends before its flush. The disk leaves between the two."""
        with self.paused():
            # Slot Control: bit 10 switches the power off, bits 8 and 9 control the indicator.
            control = self.config(*self.slot) & 0xF8FF
            self.config(*self.slot, control | (0x100 if on else 0x700))

    def plug(self, name, path):
        self.add_file(name, path)
        serial = "FILES" if name == "same" else "OTHER"
        self.call("device_add", driver="nvme", id=f"disk-{name}", bus="bay", drive=name, serial=serial)
        self.slot_power(True)


class Watch(threading.Thread):
    """Asks the desktop for its state all the time. Keeps the longest wait."""

    def __init__(self, port):
        super().__init__(daemon=True)
        self.client = CranosClient("127.0.0.1", port)
        self.longest = 0
        self.answered = time.monotonic()
        self.error = None
        self.active = True
        self.start()

    def run(self):
        while self.active:
            asked = time.monotonic()
            try:
                self.client.get("/health", timeout=60)
            except OSError as error:
                self.error = error
            self.answered = time.monotonic()
            self.longest = max(self.longest, self.answered - asked)
            time.sleep(0.02)


class Test:
    def __init__(self, port, machine, tmp, emit=None):
        self.client = CranosClient("127.0.0.1", port)
        self.machine = machine
        machine.find_slot()
        self.log = tmp / "serial.log"
        self.emit = emit or (lambda msg: print(msg, flush=True))
        self.missing = []
        self.items = [item for item in self.app("list") if item["kind"] == "Process"]
        assert len(self.items) == len(APPS)

    def app(self, action, item=None):
        args = {"action": action}
        if item:
            args.update({key: item[key] for key in ("handle", "run", "surface")})
        body = {"name": "application", "args": args}
        result = json.loads(self.client.post_json("/tool", body, timeout=60)[1])["result"]
        assert not result.startswith("error:"), (action, result)
        return json.loads(result)

    def color(self, index):
        bmp = self.client.get("/screen.bmp?scale=4", timeout=45)[0]
        offset, _, width, height = struct.unpack_from("<IIii", bmp, 10)
        x, y = (205 + index * 50) // 4, (208 + index * 50) // 4
        row = height - 1 - y if height > 0 else y
        at = offset + row * ((width * 3 + 3) & ~3) + x * 3
        return bmp[at:at + 3]

    def open(self, index, *expected):
        """Runs one program. It saves its file, or it reads the file of an earlier run."""
        asked = time.monotonic()
        run = self.app("open", self.items[index])
        while not self.app("metrics", run)["presented"]:
            assert time.monotonic() - asked < LIMIT, "the request has no end"
            time.sleep(0.02)
        waited = time.monotonic() - asked
        shown = time.monotonic()
        while (color := self.color(index)) not in NAMES:
            assert time.monotonic() - shown < 5, color
            time.sleep(0.02)
        self.app("stop", run)
        self.emit(f"  {APPS[index]}: {NAMES[color]} after {waited:.1f} s")
        assert color in expected, NAMES[color]
        return waited

    def wait_for(self, line, seconds):
        end = time.monotonic() + seconds
        while line not in self.log.read_text(errors="replace"):
            if time.monotonic() > end:
                # The next request shows the effect. It gives a better message than this one.
                self.missing.append(line)
                return
            time.sleep(0.05)
        self.emit(f"  driver: {line}")

    def hold_next(self, kind):
        self.machine.hold(kind)
        # The first request after the change still completes.
        if kind == "write":
            self.open(2, NEW)
        else:
            self.client.get("/disk/raw?disk=1&lba=0&count=8", timeout=20)


def lost_command(test, kind):
    test.hold_next(kind)
    waited = test.open(1, IO_ERROR)
    assert waited > 4, "the disk did not hold the request"
    # The disk still holds the request. Only the reset ends it.
    test.wait_for("ready after a reset", 40)
    test.machine.hold(None)


def slow(test):
    test.hold_next("read")
    assert test.open(1, IO_ERROR) > 4, "the disk did not hold the request"
    time.sleep(3)
    test.machine.hold(None)
    test.wait_for("the lost command finished, no reset", 5)
    assert "controller reset" not in test.log.read_text(errors="replace")


def lost_flush(test, disk, watch):
    disk.hold["flush"] = None
    asked = time.monotonic()
    assert test.open(1, IO_ERROR) > 9, "the disk did not hold the flush"
    test.wait_for("timed out, sent an abort", 5)
    # The driver resets the controller 25 s after the abort. A real drive drops the flush then.
    # QEMU stands still until its disk answers.
    time.sleep(max(0, asked + 34 - time.monotonic()))
    while time.monotonic() - watch.answered < 0.3:
        assert time.monotonic() - asked < 60, "the driver does not reset the controller"
        time.sleep(0.02)
    disk.release.set()
    test.wait_for("controller reset", 5)
    test.wait_for("ready after a reset", 10)


def slow_flush(test, disk):
    disk.hold["flush"] = 4
    assert test.open(1, NEW) > 4, "the disk did not hold the flush"
    log = test.log.read_text(errors="replace")
    assert "timed out" not in log and "controller reset" not in log


def fatal(test):
    disk = test.machine.devices()["disk"]
    with test.machine.paused():
        command = test.machine.config(disk, 4) & 0xFFFF
        test.machine.config(disk, 4, command & ~4)
    waited = test.open(1, IO_ERROR)
    test.wait_for("ready after a reset", 10)
    test.open(1, NEW)
    assert waited < 2, "the driver waits for a controller with a fatal status"


def remove(test, data):
    test.hold_next("write")
    failed = []

    def save():
        try:
            failed.append(test.open(1, IO_ERROR))
        except BaseException as error:
            failed.append(error)

    save = threading.Thread(target=save)
    save.start()
    time.sleep(1)
    test.machine.slot_power(False)
    save.join()
    assert isinstance(failed[0], float), failed[0]
    test.wait_for("the disk was removed", 5)
    waited = test.open(1, IO_ERROR)
    time.sleep(1)
    test.machine.plug("same", data)
    test.wait_for("ready after a reset", 10)
    test.open(1, NEW, RESTORED)
    assert waited < 1, "a request waits for a removed disk"


def swap(test, data, other):
    test.machine.slot_power(False)
    test.wait_for("the disk was removed", 5)
    time.sleep(1)
    before = other.read_bytes()
    test.machine.plug("other", other)
    test.wait_for("failed: another disk is in the slot", 10)
    test.open(1, IO_ERROR)
    test.machine.slot_power(False)
    time.sleep(2)
    assert other.read_bytes() == before, "the driver wrote to another disk"
    test.machine.plug("same", data)
    # The driver tries a failed disk again after 5 s, then after 10 s.
    test.wait_for("ready after a reset", 30)


def run(case, args, tmp, emit=None):
    emit = emit or (lambda msg: print(msg, flush=True))
    data, other, endpoint = tmp / "data.img", tmp / "other.img", tmp / "monitor"
    volume = create(data)
    create(other)
    digest = hashlib.sha256(args.app.read_bytes()).hexdigest()
    manifest, grants = tmp / "APPS.TXT", tmp / "DATA.CFG"
    manifest.write_text("".join(f"{name} Files\n" for name in APPS))
    grants.write_text(volume + "\n" + "".join(f"{i} {name} {digest}\n" for i, name in enumerate(APPS)))
    files = [("APPS.TXT", str(manifest)), ("DATA.CFG", str(grants))]
    build_image(str(args.efi), str(tmp / "esp.img"), None,
                extra_esp_files=files + [(name, str(args.app)) for name in APPS],
                net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")

    # QEMU holds a read or a write by itself. It cannot hold a flush.
    disk = FaultDisk(data, tmp / "disk") if case in ("flush", "pause") else None

    def exercise(port):
        with socket.socket(socket.AF_UNIX) as sock:
            sock.settimeout(60)
            sock.connect(str(endpoint))
            with sock.makefile("rb") as stream:
                test = Test(port, Machine(sock, stream), tmp, emit=emit)
                test.open(0, NEW)
                watch = Watch(port)
                if case in ("read", "write"):
                    lost_command(test, case)
                elif case == "slow":
                    slow(test)
                elif case == "flush":
                    lost_flush(test, disk, watch)
                elif case == "pause":
                    slow_flush(test, disk)
                elif case == "fatal":
                    fatal(test)
                elif case == "remove":
                    remove(test, data)
                else:
                    swap(test, data, other)
                # The disk of the lost write may have the file. The driver never reported it as saved.
                test.open(1, NEW, RESTORED)
                test.open(1, RESTORED)
                test.open(0, RESTORED)
                assert not test.missing, f"the driver does not report: {test.missing}"
                watch.active = False
                emit(f"  the desktop answered within {watch.longest:.2f} s")
                assert watch.error is None and watch.longest < 1, (watch.error, watch.longest)

    devices = ("-qmp", f"unix:{endpoint},server=on,wait=off",
               # The slot follows the PCIe rules instead of the ACPI rules of QEMU.
               "-global", "ICH9-LPC.acpi-pci-hotplug-with-bridge-support=off",
               "-device", "pcie-root-port,id=bay,chassis=1,slot=1",
               "-drive", f"id=files,if=none,format=raw,file={disk.uri if disk else data}",
               "-device", "nvme,id=disk,bus=bay,drive=files,serial=FILES")
    try:
        probe(tmp, tmp / "esp.img", extra_devices=devices, exercise=exercise)
    finally:
        if disk is not None:
            disk.close()
        if (tmp / "serial.log").exists():
            shutil.copyfile(tmp / "serial.log", args.capture / f"{case}.log")
    assert data.read_bytes().count(TEXT) == (3 if case in ("write", "remove") else 2)


CASES = ("flush", "write", "read", "other", "slow", "pause", "remove", "fatal")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app", "capture"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--case", choices=CASES, action="append", help="run only this case")
    parser.add_argument("--jobs", type=int, default=3, help="number of fault cases to run concurrently")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    selected = args.case or CASES
    jobs = max(1, min(args.jobs, len(selected)))
    if jobs == 1:
        for case in selected:
            print("case", case, flush=True)
            with tempfile.TemporaryDirectory(prefix="cranos-disk-") as directory:
                run(case, args, Path(directory))
            print("PASS", case, flush=True)
    else:
        print_lock = threading.Lock()

        def run_case(case):
            lines = [f"case {case}"]
            try:
                with tempfile.TemporaryDirectory(prefix="cranos-disk-") as directory:
                    run(case, args, Path(directory), emit=lines.append)
                lines.append(f"PASS {case}")
            except BaseException:
                with print_lock:
                    for line in lines:
                        print(line, flush=True)
                raise
            with print_lock:
                for line in lines:
                    print(line, flush=True)

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for fut in [pool.submit(run_case, case) for case in selected]:
                fut.result()
