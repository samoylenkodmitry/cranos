#!/usr/bin/env python3
"""Check the record of the end of the firmware and the test that runs for one power-on.

Each start names the calls of ExitBootServices. The file EXITTEST asks for the test. The loader deletes the file and
stops the drivers of the firmware for the USB, NVMe, SATA and network controllers. CranOS must drive them after it.
The next start is a normal one. A disk that keeps the file must not start the test. Each start also has a second NVMe
disk without the boot partition. CranOS can show its desktop before this disk is ready, and it must then add the disk.
"""
import argparse
import re
import tempfile
from pathlib import Path

from cranos_ctl import CranosClient
from make_guest_volume import create_gpt
from make_usb_image import build_image
from test_boot_timing import record
from test_rust_app import Desktop
from test_task_boot import probe

FOLDER, FILE = "/EFI/cranos", "EXITTEST"
KINDS = {"USB", "NVMe", "SATA", "network"}
NETWORK = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"


def start(tmp, image, what, ask=False, **options):
    """Start CranOS once. Return the record and tell whether the file is on the disk."""
    names = []

    def exercise(port):
        desktop = Desktop(CranosClient("127.0.0.1", port), tmp)
        names.extend(entry["name"].upper() for entry in desktop.get(f"/esp/list?path={FOLDER}")["entries"])
        assert desktop.get("/health")["link_up"], "the network card does not work"
        if ask:
            assert desktop.post("/esp/write", dict(path=f"{FOLDER}/{FILE}", content="1", confirm=True))["ok"]

    probe(tmp, image, exercise=exercise, extra_devices=("-device", "qemu-xhci,id=usb", "-device", "usb-tablet,bus=usb.0"),
          volumes=[tmp / "second.img"], **options)
    log = (tmp / "serial.log").read_text(errors="replace")
    fields = record(log, "firmware-exit")
    print(f"{what}: {fields}", flush=True)
    assert int(fields["calls"]) >= 1 and all(int(us) > 0 for us in fields["us"].split(",")), fields
    disks = re.findall(r"\[nvme\] \S+ stopped after \d+ us, ready after \d+ us, gave its data after \d+ us", log)
    assert len(disks) == 2 and "2 NVMe controller(s), 2 namespace(s)" in log, disks
    assert "Mounted esp0 (nvme0p1," in log and "Mounted vol0 (nvme1p1," in log, "the disks have other names"
    assert re.search(r"\[xhci\] 1 active controller\(s\), 1 total HID", log), "CranOS does not drive the USB tablet"
    return fields, FILE in names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-exit-") as directory:
        tmp = Path(directory)
        image, wish = tmp / "boot.img", tmp / "wish"
        create_gpt(tmp / "second.img", [64])
        build_image(str(args.efi), str(image), None, net_cfg=NETWORK)
        fields, _ = start(tmp, image, "normal start", ask=True)
        assert not KINDS & fields.keys(), fields
        fields, stays = start(tmp, image, "start with the test")
        assert KINDS <= fields.keys() and not stays, (fields, stays)
        fields, _ = start(tmp, image, "start after the test")
        assert not KINDS & fields.keys(), fields

        wish.write_text("1")
        build_image(str(args.efi), str(image), None, net_cfg=NETWORK, extra_esp_files=[(FILE, str(wish))])
        fields, stays = start(tmp, image, "disk that keeps the file", esp_readonly=True)
        assert not KINDS & fields.keys() and stays, (fields, stays)
    print("PASS the firmware ends with a record, and its test runs for one power-on")


if __name__ == "__main__":
    main()
