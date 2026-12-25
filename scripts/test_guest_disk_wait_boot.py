#!/usr/bin/env python3
"""A UEFI guest with a core of its own reads its disk, and the disk needs four seconds for one answer.

The desktop must go on in this time, and the guest must get its data. The host needs KVM with nested AMD SVM.
"""
import argparse
from pathlib import Path
import sys
import tempfile
import time

from fault_disk import FaultDisk
from make_usb_image import build_image
from test_task_boot import probe
from test_uefi_vm_boot import build_ext4_with_files, http_json

ANSWER_S = 4
PAUSE_MS = 100


def exercise(port, disk):
    def status():
        return http_json(port, "/vm/uefi/status", timeout=30)

    def wait(what, seconds, condition):
        end = time.monotonic() + seconds
        while not (found := condition(status())):
            assert time.monotonic() < end, f"{what}: {status()}"
            time.sleep(0.02)
        return found

    started = http_json(port, "/vm/uefi/boot", {
        "firmware": "vol0:/cranos/OVMF.fd", "disk": "vol1:/cranos/disk.img", "mem_mib": 1024, "max_ms": 60000,
        "window": True, "background": True, "title": "UEFI"}, timeout=30)
    assert started.get("started"), started
    before = wait("the guest runs", 30, lambda st: st["exits"] > 0 and st)
    assert before["own_core"], "the guest has no core of its own"
    assert before["nvme_reads"] == 0, "the guest read its disk before the test was ready"
    disk.hold["read"] = ANSWER_S
    http_json(port, "/desktop/pause", timeout=30)
    after = wait("a read of the guest", 60, lambda st: st["nvme_reads"] and st)
    pause = http_json(port, "/desktop/pause", timeout=30)["longest_us"] / 1000
    first = after["nvme_read_us"] / 1000
    print(f"first read of the guest: {first:.0f} ms, longest pause of the desktop: {pause:.0f} ms", flush=True)
    done = wait("more reads", 30, lambda st: st["nvme_reads"] > after["nvme_reads"] + 2 and st)
    each = (done["nvme_read_us"] - after["nvme_read_us"]) / (done["nvme_reads"] - after["nvme_reads"])
    print(f"{done['nvme_reads']} reads, {each:.0f} us for each later one", flush=True)
    print(f"{done['nvme_image_bytes']} bytes from the image, {done['nvme_image_bytes_again']} of them again, "
          f"{done['nvme_requests']} requests at {done['nvme_doorbells']} doorbells", flush=True)
    assert done["nvme_image_bytes"] >= 512 * done["nvme_reads"], "the status misses reads of the image"
    assert done["nvme_requests"] >= done["nvme_doorbells"] > 0, "the status misses doorbells"
    assert first >= ANSWER_S * 900, "the disk was not slow"
    assert "CranOS Virtual NVMe Disk" in done["serial_tail"] or not done["last_error"], done
    assert pause < PAUSE_MS, f"the desktop stood still for {pause:.0f} ms"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--efi", type=Path, required=True)
    parser.add_argument("--ovmf", type=Path, default=Path("/cranos/OVMF.fd"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-guest-disk-") as work:
        tmp = Path(work)
        build_image(str(args.efi), str(tmp / "esp.img"), None)
        (tmp / "guest.img").write_bytes(bytes(range(256)) * (64 << 12))
        build_ext4_with_files(tmp / "data.img", {"cranos_root/cranos/OVMF.fd": args.ovmf})
        build_ext4_with_files(tmp / "slow.img", {"cranos_root/cranos/disk.img": tmp / "guest.img"})
        disk = FaultDisk(tmp / "slow.img", tmp / "disk")
        try:
            probe(tmp, tmp / "esp.img", model_disk=tmp / "data.img", volumes=[disk.uri], memory_mib=6144, cpus=8,
                  exercise=lambda port: exercise(port, disk))
        except BaseException:
            print((tmp / "serial.log").read_text(errors="replace")[-5000:], flush=True)
            raise
    print("PASS a slow disk of a guest never stops the desktop", flush=True)


if __name__ == "__main__":
    sys.exit(main())
