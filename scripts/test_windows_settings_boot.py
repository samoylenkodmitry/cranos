#!/usr/bin/env python3
"""CranOS writes the settings of a Windows container only into its changed blocks (#415 point 102).

The test makes a small disk with a volume of Windows and two settings files of its own. No file comes
from an installed Windows. The guest `scripts/uefi_settings_probe.rs` starts from this disk and counts
the texts of the settings on all its disks.

closed   The guest sees the agent as its program and as a service, the letter of the agent disk and no updates.
asleep   Windows sleeps on the disk. CranOS says why and starts nothing.
open     Windows did not close the disk. CranOS says why and starts nothing.
unsaved  A settings file waits for its last changes. CranOS says why and starts nothing.
empty    The disk has no Windows. CranOS says it and starts nothing.

The image stays the same in each case. The host needs KVM with nested AMD SVM, `OVMF.fd`, e2fsprogs,
ntfs-3g, ntfsprogs and the Rust target x86_64-unknown-uefi.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import time
import uuid

from make_usb_image import build_image
from test_file_ops_boot import WINDOWS, write_disk
from test_ntfs_boot import log_of, restart_page, tool
from test_stored_uefi_boot import Cranos
from test_task_boot import probe
from test_uefi_vm_boot import build_ext4_with_files

SCRIPTS = Path(__file__).resolve().parent
VOLUME_MIB = 64
NONE = 0xFFFFFFFF
LINE = re.compile(r"SETTINGS_PROBE disk=(\d+) mib=(\d+) shell=(\d+) explorer=(\d+) letter=(\d+) place=(\d+) "
                  r"update=(\d+) maintenance=(\d+) service=(\d+) agent=(\d+)")
CASES = {
    "asleep": "not fully shut down",
    "open": "did not close this disk",
    "unsaved": "did not write all its settings",
    "empty": "no Windows",
}


def settings_file(keys: dict, saved: bool = True) -> bytes:
    """A settings file of Windows. A key is a dict. A text and a number are values."""
    cells = bytearray(32)

    def add(content: bytes) -> int:
        at, size = len(cells), (len(content) + 4 + 7) // 8 * 8
        cells.extend(struct.pack("<i", -size) + content.ljust(size - 4, b"\0"))
        return at

    def add_key(name: str, content: dict, parent: int, rights: int) -> int:
        at = add(struct.pack("<2sHQIIIIIIIIIIIIIIIHH", b"nk", 0x20 if parent else 0x2C, 0, 0, parent, 0, 0, NONE,
                             NONE, 0, NONE, rights, NONE, 0, 0, 0, 0, 0, len(name), 0) + name.encode())
        values = []
        for key, value in content.items():
            if isinstance(value, dict):
                continue
            if isinstance(value, int):
                # A short value lies in its own record.
                kind, length, place = 4, 4 | 1 << 31, value
            else:
                data = (value + "\0").encode("utf-16-le")
                kind, length, place = 1, len(data), add(data)
            values.append(add(struct.pack("<2sHIIIHH", b"vk", len(key), length, place, kind, 1, 0) + key.encode()))
        names = sorted((key for key, child in content.items() if isinstance(child, dict)), key=str.upper)
        children = [(add_key(key, content[key], at, rights), key.encode()[:4].ljust(4, b"\0")) for key in names]
        if values:
            struct.pack_into("<II", cells, at + 4 + 36, len(values), add(struct.pack(f"<{len(values)}I", *values)))
        if children:
            table = add(struct.pack("<2sH", b"lf", len(children)) + b"".join(struct.pack("<I4s", *one) for one in children))
            struct.pack_into("<I", cells, at + 4 + 20, len(children))
            struct.pack_into("<I", cells, at + 4 + 28, table)
        return at

    rights = add(struct.pack("<2sHIIII", b"sk", 0, 32, 32, 1, 20) + b"\1\0\4\x80".ljust(20, b"\0"))
    root = add_key("ROOT", keys, 0, rights)
    size = (len(cells) + 2048 + 4095) // 4096 * 4096
    free = size - len(cells)
    cells.extend(struct.pack("<i", free).ljust(free, b"\0"))
    struct.pack_into("<4sII", cells, 0, b"hbin", 0, size)
    head = bytearray(4096)
    struct.pack_into("<4sIIQIIIIIII", head, 0, b"regf", 5, 5 if saved else 4, 0, 1, 5, 0, 1, root, size, 1)
    total = 0
    for word in struct.unpack("<127I", head[:508]):
        total ^= word
    struct.pack_into("<I", head, 508, total)
    return bytes(head + cells)


def windows_disk(tmp: Path, guest: Path, case: str) -> Path:
    volume, disk, files = tmp / f"{case}.part", tmp / f"{case}.img", tmp / case
    tool("truncate", "-s", f"{VOLUME_MIB}M", volume)
    tool("mkntfs", "-F", "-Q", "-q", volume)
    config = files / "Windows/System32/config"
    if case != "empty":
        config.mkdir(parents=True)
        winlogon = {"Winlogon": {"Shell": "explorer.exe", "Userinit": "userinit.exe"}, "Other": {}}
        (config / "SOFTWARE").write_bytes(settings_file(
            {"Microsoft": {"Windows NT": {"CurrentVersion": winlogon}}, "Policies": {}}, case != "unsaved"))
        (config / "SYSTEM").write_bytes(settings_file({
            "ControlSet002": {"Services": {}}, "MountedDevices": {}, "Select": {"Current": 2}}))
    else:
        files.mkdir()
        (files / "letter.txt").write_text("a disk for letters")
    if case == "asleep":
        (files / "hiberfil.sys").write_bytes(b"hibr".ljust(8192, b"\0"))
    # Only this process sees the mounted volume, so a normal user can do it.
    mount = tmp / "mount"
    mount.mkdir(exist_ok=True)
    tool("unshare", "-rm", "sh", "-ec", 'ntfs-3g "$1" "$2"; cp -r "$3"/. "$2"; umount "$2"', "sh", volume, mount, files)
    # The driver of Linux makes the log empty. Windows leaves this one.
    data = bytearray(volume.read_bytes())
    place, length = log_of(data)
    for page in range(2):
        data[place + page * 4096:place + (page + 1) * 4096] = restart_page(1 + page, length, case in ("open", "asleep"), (1, 1))
    volume.write_bytes(data)
    parts = [(volume, WINDOWS)]
    if case == "closed":
        # Only this guest starts. The others need no volume for the firmware.
        build_image(str(guest), str(tmp / "start.img"), None)
        whole = (tmp / "start.img").read_bytes()
        first, last = struct.unpack_from("<QQ", whole, 1024 + 32)
        (tmp / "start.part").write_bytes(whole[first * 512:(last + 1) * 512])
        parts.insert(0, (tmp / "start.part", uuid.UUID(bytes_le=whole[1024:1040])))
    write_disk(disk, parts)
    return disk


def start(cranos: Cranos, case: str) -> dict:
    reply = cranos.call("/vm/uefi/boot", {
        "firmware": "vol0:/cranos/OVMF.fd", "disk": f"vol0:/cranos/{case}.img", "mem_mib": 512, "max_ms": 0,
        "window": False, "background": True, "container": True, "network": "agent", "title": "Settings"})
    assert reply.get("ok"), reply
    end = time.monotonic() + 90
    while True:
        state = cranos.status()
        if "SETTINGS_PROBE disks=" in state["serial_tail"] or state["last_error"]:
            return state
        assert time.monotonic() < end and "failed" not in state["serial_tail"], state["serial_tail"]
        time.sleep(0.2)


def exercise(cranos: Cranos) -> None:
    for case, why in CASES.items():
        state = start(cranos, case)
        assert why in state["last_error"] and "SETTINGS_PROBE" not in state["serial_tail"], (case, state["last_error"])
        print(f"PASS {case}: {state['last_error']}", flush=True)
        cranos.ended()
    # A click on a program finds the same reason. No program waits for ever.
    reply = cranos.call("/vm/uefi/launch_app", {"exe": "tool.exe", "label": "Tool", "disk": "vol0:/cranos/asleep.img"})
    assert reply.get("ok"), reply
    end = time.monotonic() + 30
    while CASES["asleep"] not in (state := cranos.status())["windows"]:
        assert time.monotonic() < end and state["windows"] in ("nothing", "prepares"), state["windows"]
        time.sleep(0.2)
    cranos.ended()
    print(f"PASS a click on a program: {state['windows']}", flush=True)
    state = start(cranos, "closed")
    found = [tuple(map(int, line)) for line in LINE.findall(state["serial_tail"])]
    print(f"closed: {found}", flush=True)
    windows, agent = found
    # shell, explorer, letter, place, update, maintenance, service. The old place of `explorer.exe` is a free cell now.
    assert windows[2] == 1 and windows[4:9] == (1, 1, 1, 1, 1), windows
    assert agent[9] == 1, agent
    cranos.stop()
    print("PASS closed: the guest finds the settings and the disk with the agent", flush=True)


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--efi", required=True, type=Path)
    args.add_argument("--ovmf", type=Path, default=Path("/cranos/OVMF.fd"))
    args.add_argument("--probe-efi", type=Path, help="a built uefi_settings_probe.efi")
    args = args.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-settings-") as folder:
        tmp = Path(folder)
        guest = args.probe_efi or tmp / "probe.efi"
        if args.probe_efi is None:
            tool("rustc", "+nightly", "--edition", "2024", "--target", "x86_64-unknown-uefi", "-C", "opt-level=s",
                 "-C", "panic=abort", SCRIPTS / "uefi_settings_probe.rs", "-o", guest)
        images = {case: windows_disk(tmp, guest, case) for case in ["closed", *CASES]}
        data = tmp / "data.img"
        build_ext4_with_files(data, {"cranos_root/cranos/OVMF.fd": args.ovmf} | {
            f"cranos_root/cranos/{case}.img": image for case, image in images.items()})
        build_image(str(args.efi), str(tmp / "esp.img"), None)
        probe(tmp, tmp / "esp.img", model_disk=data, memory_mib=10240, exercise=lambda port: exercise(Cranos(port)))
        for case, image in images.items():
            after = tmp / "after.img"
            tool("debugfs", "-R", f"dump /cranos/{case}.img {after}", f"{data}?offset={1 << 20}")
            same = [hashlib.sha256(one.read_bytes()).digest() for one in (image, after)]
            assert same[0] == same[1], f"{case}: the image changed"
    print("PASS no image changed")


if __name__ == "__main__":
    main()
