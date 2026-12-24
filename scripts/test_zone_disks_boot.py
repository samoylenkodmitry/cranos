#!/usr/bin/env python3
"""The time zone comes from a Linux system on a Btrfs or XFS disk.

Only the storage service reads these disks. Many systems have their root in the subvolume `@` of a Btrfs
disk. The desktop asks for the city at the start. It learns the zone when the service runs, and the
question goes.

The host needs KVM with nested AMD SVM, mkfs.btrfs with --subvol and mkfs.xfs.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_local_time_boot import RTC, Clock
from test_pooled_vfs_boot import NET_CFG, build_data_disk, build_storage_initrd, start_qemu, wait_storage_ready
from test_settings_boot import wait


def tree(root, folder, zone):
    etc = root / folder / "etc"
    etc.mkdir(parents=True)
    (etc / "localtime").symlink_to(f"../usr/share/zoneinfo/{zone}")


def btrfs(tmp, name, zones):
    """`zones` has the zone for each subvolume. The empty name is the top of the disk."""
    root, disk = tmp / name, tmp / f"{name}.img"
    (root / "@home/person").mkdir(parents=True)
    for folder, zone in zones.items():
        tree(root, folder, zone)
    with disk.open("wb") as file:
        file.truncate(256 << 20)
    parts = [f"--subvol=rw:{folder}" for folder in ["@home", *filter(None, zones)]]
    subprocess.run(["mkfs.btrfs", "-q", "-f", "--rootdir", root, *parts, disk], check=True)
    return disk


def xfs(tmp, name, zone):
    root, disk = tmp / name, tmp / f"{name}.img"
    tree(root, "", zone)
    with disk.open("wb") as file:
        file.truncate(512 << 20)
    subprocess.run(["mkfs.xfs", "-q", "-f", "-p", root, disk], check=True)
    return disk


def zone_of(d):
    return d.get("/config")["time"]["found"]


def learns(d, zone, clock):
    """The clock shows UTC before the service runs."""
    d.shows(r"Thu Jul 1   2[123]:\d\d UTC")
    wait(d.question, "nothing asks for the city")
    assert zone_of(d) is None
    wait_storage_ready(d)
    wait(lambda: zone_of(d) == zone, lambda: d.get("/config")["time"])
    # CranOS keeps its first guess, so the next start does not read the Linux system.
    wait(lambda: d.get("/config")["time"]["zone"] == zone, lambda: d.get("/config")["time"])
    d.shows(clock)
    wait(lambda: not d.question(), "the question stays")


def learns_nothing(d):
    wait(d.question, "nothing asks for the city")
    volumes = [p["vol"] for p in wait_storage_ready(d)["partitions"] if p["fs"] == "btrfs"]
    assert volumes, d.get("/storage/service")
    # The answers of the disk come within this time in the other cases.
    try:
        wait(lambda: zone_of(d) is not None, "")
    except AssertionError:
        pass
    assert zone_of(d) is None, zone_of(d)
    d.shows(r"Thu Jul 1   2[123]:\d\d UTC")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "storage-kernel"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    if args.capture:
        args.capture.mkdir(parents=True, exist_ok=True)
    tokyo, delhi = r"Fri Jul 2   0[678]:\d\d", r"Fri Jul 2   0[345]:\d\d"
    with tempfile.TemporaryDirectory(prefix="cranos-zone-disks-") as directory:
        tmp = Path(directory)
        build_storage_initrd(tmp / "STORAGE.CPO")
        (tmp / "empty.img").write_bytes(bytes(4096))
        build_data_disk(tmp / "empty.img", tmp / "fresh.img", tmp / "stage", args.app_kernel, args.storage_kernel)
        for name, disk, check in (
            ("the subvolume @", btrfs(tmp, "arch", {"@": "Asia/Tokyo"}), lambda d: learns(d, "Asia/Tokyo", tokyo)),
            ("the top of a Btrfs disk", btrfs(tmp, "top", {"": "Asia/Kolkata"}), lambda d: learns(d, "Asia/Kolkata", delhi)),
            ("an XFS disk", xfs(tmp, "xfs", "Asia/Tokyo"), lambda d: learns(d, "Asia/Tokyo", tokyo)),
            ("two subvolumes with different zones", btrfs(tmp, "two", {"@": "Asia/Tokyo", "@old": "Asia/Kolkata"}),
             learns_nothing),
        ):
            build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG,
                        extra_esp_files=[("STORAGE.CPO", str(tmp / "STORAGE.CPO"))])
            # CranOS starts the service by itself for a disk that nobody unmounted.
            subprocess.run(["cp", "--sparse=always", tmp / "fresh.img", tmp / "data.img"], check=True)
            machine, port, log = start_qemu(tmp, tmp / "esp.img", tmp / "data.img", cpus=4, volumes=(disk,), more=RTC)
            try:
                check(Clock(CranosClient("127.0.0.1", port), args.capture or tmp))
                print(f"PASS {name}", flush=True)
            finally:
                if args.capture:
                    shutil.copyfile(log, args.capture / f"{disk.stem}.log")
                machine.terminate()
                try:
                    machine.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    machine.kill()
                    machine.wait()


if __name__ == "__main__":
    main()
