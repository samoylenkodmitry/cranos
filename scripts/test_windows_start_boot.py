#!/usr/bin/env python3
"""Start an installed Windows as a guest of CranOS and wait for its desktop (#415 point 102).

The disk image can belong to a person. So the test keeps everything in the RAM of the test machine and
prints only numbers: no picture, no name of a file and no text of the guest. QEMU opens the image for
reading, and CranOS keeps the changes of the guest in the RAM. QEMU has no way out of the machine, and
the control port listens on 127.0.0.1 only. The test counts the packets that leave CranOS by their heads.

The desktop is ready when Ctrl+Esc opens the start menu and a second Ctrl+Esc closes it again. Neither
the picture of the start nor the sign-in screen does that.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen

from make_usb_image import build_image
from test_task_boot import probe
from test_uefi_network_boot import NET_CFG, dump_device, packets_of_guest
from test_uefi_vm_boot import build_ext4_with_files

RAM = Path("/dev/shm")
SCREENS = {
    "firmware": ("tianocore", "start boot option"),
    "repair": ("automatic repair", "diagnosing your pc", "recovery"),
    "stop error": ("ran into a problem", "stop code"),
    "update": ("working on updates", "getting windows ready", "don't turn off"),
    "greeting": ("welcome", "preparing windows"),
    "sign-in": ("password", "sign-in options", "enter your pin", "i forgot my pin"),
    "set-up page": ("finish setting up", "set up your", "remind me", "let's", "privacy settings"),
    "start menu": ("pinned", "recommended", "all apps", "type here to search"),
    "desktop": ("recycle bin",),
}
"""Words of an English Windows. The test prints only the kind on the left."""


class Guest:
    def __init__(self, port: int):
        self.port, self.begin = port, time.monotonic()

    def fetch(self, path: str, body: dict | None = None) -> bytes:
        data = json.dumps(body).encode() if body is not None else None
        request = Request(f"http://127.0.0.1:{self.port}{path}", data, {"Content-Type": "application/json"})
        with urlopen(request, timeout=60) as reply:
            return reply.read()

    def call(self, path: str, body: dict | None = None) -> dict:
        return json.loads(self.fetch(path, body))

    def screen(self) -> str:
        """The kind of the screen by the words on it. The words stay in this function."""
        words = subprocess.run(["tesseract", "stdin", "stdout"], input=self.fetch("/screen.bmp"),
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout.decode(errors="replace").lower()
        return "+".join(kind for kind, texts in SCREENS.items() if any(text in words for text in texts)) or "unknown"

    def picture(self) -> bytes:
        """Every pixel of the window of the guest as one byte."""
        bmp = self.fetch("/screen.bmp?scale=2")
        assert bmp[:2] == b"BM" and bmp[28:30] == b"\x18\x00"
        start = int.from_bytes(bmp[10:14], "little")
        width, height = (int.from_bytes(bmp[at:at + 4], "little", signed=True) for at in (18, 22))
        line = (width * 3 + 3) // 4 * 4
        rows = [bmp[start + y * line:start + y * line + width * 3] for y in range(abs(height))]
        if height > 0:
            rows.reverse()
        window = next(w for w in self.call("/desktop")["windows"] if w["app"] == "guest")
        x, y, w, h = (max(0, round(window[side] / 2)) for side in ("x", "y", "w", "h"))
        # The title of the window belongs to CranOS.
        return b"".join(row[x * 3:(x + w) * 3:3] for row in rows[y + 16:y + h])

    def start_menu(self) -> None:
        self.call("/input", {"type": "key", "code": "Escape", "ctrl": True})
        time.sleep(2.5)


def changed(one: bytes, two: bytes) -> float:
    """The part of the pixels that differ clearly, from 0 to 1."""
    if len(one) != len(two) or not one:
        return 1.0
    return sum(abs(a - b) > 12 for a, b in zip(one, two)) / len(one)


def has_desktop(guest: Guest) -> tuple[bool, str]:
    closed = guest.picture()
    guest.start_menu()
    menu, screen = guest.picture(), guest.screen()
    guest.start_menu()
    opened, back = changed(closed, menu), changed(closed, guest.picture())
    return opened > 0.08 and back < 0.02, f"{opened:.3f} opened, {back:.3f} stayed, screen={screen}"


def exercise(port: int, network: str, seconds: int, heads: Path) -> None:
    guest = Guest(port)
    guest.call("/config", {"time_zone": "UTC"})
    disk = max(guest.call("/config")["disks"], key=lambda one: one["size_mib"])["disk"]
    reply = guest.call("/vm/uefi/boot", {
        "firmware": "vol0:/cranos/OVMF.fd", "disk": f"disk:{disk}", "mem_mib": 4096, "max_ms": 0,
        "window": True, "background": True, "network": network, "agent": network == "agent", "title": "Windows"})
    assert reply.get("ok"), reply
    others = len(packets_of_guest(heads))
    begin, before, ready = time.monotonic(), b"", 0.0
    while time.monotonic() - begin < seconds:
        time.sleep(8)
        state = guest.call("/vm/uefi/status")
        now, picture = time.monotonic() - begin, guest.picture()
        agent = state.get("win_agent") or {}
        print(f"{now:6.1f} s running={state['running']} exits={state['exits']} halts={state['hlt_count']} "
              f"reads={state['nvme_reads']} writes={state['nvme_writes']} resets={state['warm_resets']} "
              f"disk_layer={state['cow_allocated_bytes'] >> 20} MiB dark={sum(p < 16 for p in picture) / max(len(picture), 1):.2f} "
              f"changed={changed(before, picture):.3f} screen={guest.screen()} agent={agent.get('connected')}", flush=True)
        before = picture
        assert state["running"], f"the guest ended: {state['shutdown_reason']!r} {state['last_error']!r}"
        if state["nvme_reads"] < 2000:
            continue
        found, seen = has_desktop(guest)
        print(f"         Ctrl+Esc: {seen}", flush=True)
        if found and not ready:
            ready = now
            print(f"desktop after {ready:.0f} s", flush=True)
        elif ready and now - ready > 60:
            assert found, "the desktop stopped to answer"
            break
    state = guest.call("/vm/uefi/status")
    guest.call("/vm/uefi/stop", {})
    left = len(packets_of_guest(heads)) - others
    assert left == 0, f"{left} packets of the guest left CranOS"
    assert ready, f"no desktop after {seconds} s"
    print(f"PASS Windows desktop after {ready:.0f} s, network {network}, no packet left CranOS, "
          f"{state['warm_resets']} restarts, "
          f"{state['cow_allocated_bytes'] >> 20} MiB changed on the disk")


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--efi", required=True, type=Path)
    args.add_argument("--ovmf", type=Path, default=Path("/cranos/OVMF.fd"))
    args.add_argument("--disk", required=True, type=Path, help="a disk image with an installed Windows")
    args.add_argument("--network", choices=("none", "agent"), default="none")
    args.add_argument("--seconds", type=int, default=1200)
    args = args.parse_args()
    # A stopped test removes its folder too.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    # The folder has the log of CranOS, so it is in the RAM and goes away with the test.
    with tempfile.TemporaryDirectory(prefix="cranos-windows-", dir=RAM) as folder:
        tmp = Path(folder)
        esp, data = tmp / "esp.img", tmp / "data.img"
        build_image(str(args.efi), str(esp), None, net_cfg=NET_CFG)
        build_ext4_with_files(data, {"cranos_root/cranos/OVMF.fd": args.ovmf})
        probe(tmp, esp, model_disk=data, memory_mib=12288, cpus=4,
              exercise=lambda port: exercise(port, args.network, args.seconds, tmp / "heads.pcap"),
              extra_devices=[*dump_device(tmp / "heads.pcap"),
                             "-drive", f"file={args.disk},format=raw,readonly=on,if=none,id=windows",
                             "-device", "nvme,drive=windows,serial=WINDOWS"])


if __name__ == "__main__":
    main()
