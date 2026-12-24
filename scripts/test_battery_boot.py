#!/usr/bin/env python3
"""Boot CranOS with the firmware names of a laptop battery and change the battery while it runs. Then
press the power button.

QEMU gets one more ACPI table. It names the registers of the controller in a window of memory. This
window is a file, so the test plays the controller. No program needs KVM here."""
import argparse
from pathlib import Path
import struct
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_driver_boot import qmp_exec
from test_rust_app import Desktop
from test_shell_boot import turns_off
from test_task_boot import probe

WINDOW = 0x2_0000_0000
SIZE = 128 << 20
PLUGGED, PRESENT = 1, 4
FIELDS = [("", 0x10 * 8), ("ADP_", 1), ("AFLT", 1), ("BAT0", 1), ("", 45), ("BDC0", 32), ("BFC0", 32),
          ("", 64), ("BST0", 32), ("BPR0", 32), ("BRC0", 32)]


def length(value):
    return bytes([value]) if value < 0x40 else bytes([0x40 | value & 15, value >> 4])


def firmware_table():
    region = b"\x5b\x80RAM_\x00\x0e" + struct.pack("<Q", WINDOW) + b"\x0b" + struct.pack("<H", 0x400)
    body = b"RAM_\x11" + b"".join((name.encode() or b"\0") + length(bits) for name, bits in FIELDS)
    fields = b"\x5b\x81" + length(len(body) + (1 if len(body) < 0x3f else 2)) + body
    code = region + fields
    head = b"SSDT" + struct.pack("<IBB6s8sI4sI", 36 + len(code), 2, 0, b"CRANOS", b"BATTERY ", 1, b"TEST", 1)
    table = bytearray(head + code)
    table[9] = -sum(table) & 0xff
    return bytes(table)


class Controller:
    def __init__(self, path):
        self.path = path
        with path.open("wb") as file:
            file.truncate(SIZE)

    def set(self, bits, state, rate, left):
        window = bytearray(0x32)
        for at, value in (0x10, bits), (0x16, 5000), (0x1a, 2500), (0x26, state), (0x2a, rate), (0x2e, left):
            struct.pack_into("<H", window, at, value)
        with self.path.open("r+b") as file:
            file.write(window)


def exercise(client, controller, qmp, log, capture):
    d = Desktop(client, capture)

    def supply(label, ready):
        end = time.monotonic() + 20
        while not ready(found := d.get("/health")["supply"]):
            assert time.monotonic() < end, (label, found)
            time.sleep(0.2)
        return found

    def checked():
        return d.get("/health")["memory_check"]["checked_mib"]

    def sentence(text):
        d.press(tag="bar:battery")
        d.control(tag="control:battery", label=text)
        d.screen(text.split(",")[0].lower().replace(" ", "-").replace(":", ""))
        d.press(tag="bar:battery")

    out = supply("on the battery", lambda now: now and now["flow"] == "out")
    assert out == dict(plugged=False, percent=50, flow="out", minutes=75, health_percent=50), out
    sentence("1:15 left")
    # The check of the memory begins 10 s after the start. It waits for the power supply.
    time.sleep(15)
    assert checked() == 0, checked()
    controller.set(PLUGGED | PRESENT, 2, 1000, 1250)
    supply("charging", lambda now: now["flow"] == "charging")
    sentence("Charging, 1:15 until full")
    end = time.monotonic() + 60
    while not checked():
        assert time.monotonic() < end, "the check of the memory does not start"
        time.sleep(0.5)
    print("PASS the check of the memory waits for the power supply", flush=True)
    controller.set(PLUGGED | PRESENT, 0, 0, 2500)
    assert supply("full", lambda now: now["flow"] == "rest")["percent"] == 100
    sentence("Full")
    # A discharge current is a negative number on some controllers.
    controller.set(PRESENT, 1, 0x10000 - 501, 200)
    assert supply("nearly empty", lambda now: now["flow"] == "out")["percent"] == 8
    warning = "The battery has 8 % left. Connect the power supply."
    d.control(label=warning)
    d.screen("warning")
    controller.set(PLUGGED, 0, 0, 0)
    assert supply("no battery", lambda now: now["percent"] is None)["plugged"] is True
    assert not d.controls(tag="bar:battery")
    print("PASS the desktop shows the battery and warns before it is empty", flush=True)

    # The button asks like the menu. It does not turn the computer off by itself.
    qmp_exec(qmp, "system_powerdown")
    d.control(tag="restart:confirm", label="Shut Down", reachable=True)
    d.screen("power-button")
    d.press(tag="restart:cancel")
    time.sleep(1)
    assert not d.controls(tag="restart:confirm")
    qmp_exec(qmp, "system_powerdown")
    point = d.center(d.control(tag="restart:confirm", clickable=True))
    turns_off(client, log, lambda: d.click(point))
    print("PASS the power button asks and then turns the computer off", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, required=True)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    if args.capture:
        args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        table, controller = tmp / "battery.aml", Controller(tmp / "controller")
        table.write_bytes(firmware_table())
        controller.set(PRESENT, 1, 1000, 1250)
        image, qmp = tmp / "esp.img", tmp / "power.qmp"
        build_image(str(args.efi), str(image), None,
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        probe(tmp, image, virtual_clock=True,
              extra_devices=("-m", "slots=1,maxmem=16G", "-acpitable", f"file={table}",
                             "-object", f"memory-backend-file,id=ec,size={SIZE},mem-path={controller.path},share=on",
                             "-device", f"pc-dimm,memdev=ec,addr={WINDOW:#x}",
                             "-qmp", f"unix:{qmp},server=on,wait=off"),
              exercise=lambda port: exercise(CranosClient("127.0.0.1", port), controller, qmp,
                                             tmp / "serial.log", args.capture))


if __name__ == "__main__":
    main()
