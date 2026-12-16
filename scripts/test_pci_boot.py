#!/usr/bin/env python3
"""Exercise shared boot discovery with USB and Ethernet on a disposable Q35."""
import argparse
from pathlib import Path
import re
import tempfile

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_boot_timing import record
from test_rust_app import Desktop
from test_task_boot import probe


def run(efi, trace_reads, sata):
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        image = tmp / "boot.img"
        build_image(str(efi), str(image), None,
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        # The first xHCI shares a slot with the bridge. The second is behind it.
        devices = [
            "-device", "pcie-root-port,id=extra,chassis=1,addr=8.0,multifunction=on",
            "-device", "qemu-xhci,id=usb,addr=8.1",
            "-device", "usb-kbd,bus=usb.0",
            "-device", "qemu-xhci,id=second,bus=extra",
        ]
        log = tmp / "pci.trace"
        if trace_reads:
            devices.extend(["-trace", f"enable=pci_cfg_read,file={log}"])

        def check(port):
            client = Desktop(CranosClient("127.0.0.1", port), None)
            report = client.post("/tool", {"name": "pci_list", "args": {"all": True}})["result"]
            serial = (tmp / "serial.log").read_text(errors="replace")
            rows = re.findall(r"^  ([0-9a-f]{2}:[0-9a-f]{2}\.\d) ", report, re.MULTILINE)
            assert rows and len(set(rows)) == len(rows), report
            for address in ("00:08.1", "01:00.0"):
                assert address in rows and f"[xhci] Running {address} " in serial, report
            assert "[xhci] 2 active controller(s), 1 total HID device(s)" in serial
            assert "[xhci] Bound USB HID Keyboard" in serial
            assert "[Ethernet NIC]" in report, report
            if sata:
                assert "[NVMe SSD]" not in report, report
                assert "[ahci] Ready: 1 controller(s), 1 SATA drive(s)" in serial
            else:
                assert "[NVMe SSD]" in report, report
                assert "[fat32] Mounted esp0 (nvme0" in serial
            boot = record(serial, "BOOT_US")
            if trace_reads:
                # QEMU builds with the log trace backend report reads of absent
                # slots. Count the final slot of a complete segment-zero walk.
                reads = sum("empty ff:1f.0 @0x0 " in row for row in log.read_text().splitlines())
                assert reads == 1, f"expected one full PCI scan, observed {reads}"
            phases = [int(boot[name]) for name in ("i2c", "pci", "usb", "nvme")]
            assert phases == sorted(phases), boot
            print("PASS", "SATA" if sata else "NVMe", len(rows), "devices, two xHCI controllers, one keyboard and HTTP")

        probe(tmp, image, virtual_clock=True, exercise=check, extra_devices=devices,
              esp_device="ide-hd,bus=ide.0" if sata else "nvme")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--trace-reads", action="store_true",
                        help="check the full scan count with QEMU's pci_cfg_read log backend")
    args = parser.parse_args()
    # Removing NVMe must not remove other devices from the boot inventory.
    run(args.efi, args.trace_reads, sata=False)
    run(args.efi, args.trace_reads, sata=True)
