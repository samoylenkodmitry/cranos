#!/usr/bin/env python3
"""Replace a namespace of a running NVMe controller on disposable QEMU media.

The controller stays on the bus. Private files must reject another volume behind the same
namespace number. test_disk_faults_boot.py covers faults of the controller.
QEMU can remove a namespace since version 11. Exit code 77 reports an older version.
"""
import argparse
import hashlib
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile

from make_data_volume import create
from make_usb_image import build_image
from test_disk_faults_boot import Monitor
from test_storage_boot import IO_ERROR, MISSING_DISK, NEW, RESTORED, check
from test_task_boot import probe


def exercise(port, monitor, tmp, data, other):
    check(port, tmp, "new", [NEW])
    written = data.read_bytes()
    assert written.count("Новый файл".encode()) == 1

    monitor.call("device_del", id="volume")
    check(port, tmp, "removed", [IO_ERROR])
    untouched = other.read_bytes()
    monitor.attach("other", other)
    check(port, tmp, "wrong-volume", [MISSING_DISK])
    monitor.call("device_del", id="other")
    assert other.read_bytes() == untouched
    monitor.attach("original", data)
    check(port, tmp, "reattached", [RESTORED])
    assert data.read_bytes() == written


def run(args, tmp):
    data, other = tmp / "data.img", tmp / "other.img"
    uid = create(data)
    create(other)
    manifest, cfg = tmp / "APPS.TXT", tmp / "DATA.CFG"
    manifest.write_text("ONE.ELF Files\n")
    digest = hashlib.sha256(args.app.read_bytes()).hexdigest()
    cfg.write_text(f"{uid}\n0 ONE.ELF {digest}\n")
    image = tmp / "esp.img"
    files = [("APPS.TXT", str(manifest)), ("DATA.CFG", str(cfg)), ("ONE.ELF", str(args.app))]
    build_image(str(args.efi), str(image), None, extra_esp_files=files,
                net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
    endpoint = tmp / "monitor"

    def test(port):
        with socket.socket(socket.AF_UNIX) as sock:
            sock.settimeout(12)
            sock.connect(str(endpoint))
            with sock.makefile("rb") as stream:
                exercise(port, Monitor(sock, stream), tmp, data, other)

    probe(tmp, image, model_disk=data, nvme_monitor=endpoint, exercise=test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--app", required=True, type=Path)
    args = parser.parse_args()
    version = subprocess.check_output(["qemu-system-x86_64", "--version"], text=True).splitlines()[0]
    if int(re.search(r"version (\d+)", version)[1]) < 11:
        print(f"SKIP {version} cannot remove a namespace")
        sys.exit(77)
    with tempfile.TemporaryDirectory() as directory:
        run(args, Path(directory))
    print("PASS live namespace removal, rejected replacement and recovery")
