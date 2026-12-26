#!/usr/bin/env python3
"""Measure how long a packet needs to a sleeping UEFI guest and back (#415 point 133).

The guest `scripts/uefi_network_probe.rs` sleeps without a timer, and only its network card wakes it. The test
plays the DNS server of the network: it sends one packet to the guest and waits until the same packet comes
back. It does this in two ways:

* after a long pause, so the guest has no conversation and the desktop must see the packet;
* after a short pause, so the guest looks at the network card itself. A game or a call sends a packet each 16 to
  50 ms.

Then the guest gets nothing for some seconds. The test counts how often its processor runs in this time. No
packet leaves the computer. The host needs KVM with nested AMD SVM, `OVMF.fd`, e2fsprogs and the Rust target
x86_64-unknown-uefi.
"""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
import queue
import random
import socket
import statistics
import struct
import subprocess
import tempfile
import threading
import time
from urllib.request import Request, urlopen

from make_usb_image import build_image
from test_task_boot import probe
from test_uefi_network_boot import OWN_PORTS
from test_uefi_vm_boot import build_ext4_with_files

SCRIPTS = Path(__file__).resolve().parent
MARK = b"packet"
"""The beginning of each packet that the guest sends back. A number of four bytes follows."""
PAUSES = {"after a long pause": 0.5, "in a conversation": 0.03, "each 16 ms": 0.016, "each 50 ms": 0.05}
PACKETS = 40
QUIET_S = 5
MOST_RUNS = 40
"""In one second without any work for the guest."""


class Wire:
    """Stands between the network card of CranOS and the network of QEMU. The network gets only the packets of
    CranOS itself. The packets with the mark come here. The others of the guest end here."""

    ENDS = "from-card", "to-network", "to-card"

    def __init__(self, tmp: Path):
        self.marked: queue.Queue[tuple[float, bytes]] = queue.Queue()
        self.paths = [tmp / end for end in self.ENDS]
        self.doors = [socket.socket(socket.AF_UNIX) for _ in self.ENDS]
        for door, path in zip(self.doors, self.paths):
            door.bind(str(path))
            door.listen(1)
        threading.Thread(target=self.work, daemon=True).start()

    def devices(self) -> list[str]:
        ends = [part for end, path in zip(self.ENDS, self.paths) for part in ("-chardev", f"socket,id={end},path={path}")]
        # The way to the network begins at the last filter, so "pass" never gives a packet to "take".
        return ends + ["-object", "filter-redirector,id=pass,netdev=n,queue=rx,indev=to-network",
                       "-object", "filter-redirector,id=take,netdev=n,queue=rx,outdev=from-card",
                       "-object", "filter-redirector,id=give,netdev=n,queue=tx,indev=to-card"]

    def work(self) -> None:
        card, network, self.to_card = (door.accept()[0] for door in self.doors)
        rest = b""
        while data := card.recv(1 << 16):
            now = time.monotonic()
            rest += data
            while len(rest) >= 4 and len(rest) >= 4 + (size := struct.unpack(">I", rest[:4])[0]):
                packet, rest = rest[:4 + size], rest[4 + size:]
                frame = packet[4:]
                is_ip = frame[12:14] == b"\x08\x00"
                if is_ip and frame[23] == 17 and frame[42:42 + len(MARK)] == MARK:
                    self.marked.put((now, frame))
                elif frame[12:14] == b"\x08\x06" or is_ip and (frame[23], int.from_bytes(frame[34:36], "big")) in OWN_PORTS:
                    network.sendall(packet)

    def packet(self, timeout: float) -> tuple[float, bytes] | None:
        """The next packet with the mark and the time at which it left CranOS."""
        with contextlib.suppress(queue.Empty):
            return self.marked.get(timeout=timeout)

    def answer(self, frame: bytes, number: int) -> None:
        """Sends the number to the sender of this frame."""
        udp = frame[36:38] + frame[34:36] + struct.pack(">HH", 8 + len(MARK) + 4, 0) + MARK + struct.pack(">I", number)
        head = struct.pack(">BBHHHBBH", 0x45, 0, 20 + len(udp), number & 0xFFFF, 0, 64, 17, 0) + frame[30:34] + frame[26:30]
        total = sum(struct.unpack(">10H", head))
        while total > 0xFFFF:
            total = (total & 0xFFFF) + (total >> 16)
        head = head[:10] + struct.pack(">H", total ^ 0xFFFF) + head[12:]
        packet = (frame[6:12] + frame[:6] + b"\x08\x00" + head + udp).ljust(60, b"\0")
        self.to_card.sendall(struct.pack(">I", len(packet)) + packet)


def exercise(port: int, wire: Wire) -> None:
    def call(path: str, body: dict | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        request = Request(f"http://127.0.0.1:{port}{path}", data, {"Content-Type": "application/json"})
        with urlopen(request, timeout=60) as reply:
            return json.loads(reply.read())

    assert call("/vm/uefi/boot", {
        "firmware": "vol0:/cranos/OVMF.fd", "disk": "vol0:/cranos/network_probe.img", "mem_mib": 512, "max_ms": 0,
        "window": False, "background": True, "network": "full", "title": "Network guest"}).get("ok")
    first = wire.packet(180)
    state = call("/vm/uefi/status")
    assert first and state["running"], (state["serial_tail"][-400:], state["last_error"])
    asked = first[1]
    number, pick = 0, random.Random(1)
    for what, pause in PAUSES.items():
        times = []
        for _ in range(PACKETS):
            time.sleep(pause * pick.uniform(1, 1.3))
            number += 1
            begin = time.monotonic()
            wire.answer(asked, number)
            while (back := wire.packet(5)) and back[1][48:52] != struct.pack(">I", number):
                pass
            assert back, f"{what}: packet {number} did not come back"
            times.append((back[0] - begin) * 1000)
        times.sort()
        print(f"{what}: median {statistics.median(times):.2f} ms, nine of ten below {times[PACKETS * 9 // 10]:.2f} ms, "
              f"longest {times[-1]:.2f} ms", flush=True)
        assert statistics.median(times) < 8, "the guest gets its packets late"
    net = call("/api/net")
    print("the network card: " + ", ".join(f"{name} {net.get(name)}" for name in ("irq_mode", "rx_irqs", "irq_arms", "irq_wakes")), flush=True)
    time.sleep(1)
    before, begin = call("/vm/uefi/status"), time.monotonic()
    time.sleep(QUIET_S)
    after, passed = call("/vm/uefi/status"), time.monotonic() - begin
    assert after["running"], after["last_error"]
    if "core_waits" not in after:
        print("this CranOS does not count the runs of the processor", flush=True)
        return
    runs = (after["core_waits"]["count"] - before["core_waits"]["count"]) / passed
    print(f"without work: {runs:.0f} runs in a second, {after.get('unseen_events')} events without a wake", flush=True)
    assert runs < MOST_RUNS, "a guest without work runs too often"
    assert after["unseen_events"] == 0, "an event did not wake the guest"


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--efi", required=True, type=Path)
    args.add_argument("--ovmf", type=Path, default=Path("/cranos/OVMF.fd"))
    args.add_argument("--probe-efi", type=Path, help="a built uefi_network_probe.efi")
    args.add_argument("--card", default="e1000", choices=("e1000", "e1000e"),
                      help="the network card of the emulator. Only the e1000e has an interrupt for CranOS")
    args = args.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-packet-") as folder:
        tmp = Path(folder)
        guest, image, esp, data = (tmp / name for name in ("probe.efi", "probe.img", "esp.img", "data.img"))
        if args.probe_efi is None:
            subprocess.run(["rustc", "+nightly", "--edition", "2024", "--target", "x86_64-unknown-uefi",
                            "-C", "opt-level=s", "-C", "panic=abort",
                            str(SCRIPTS / "uefi_network_probe.rs"), "-o", str(guest)], check=True)
        build_image(str(args.probe_efi or guest), str(image), None)
        build_image(str(args.efi), str(esp), None, net_cfg="ntp=off")
        build_ext4_with_files(data, {"cranos_root/cranos/OVMF.fd": args.ovmf,
                                     "cranos_root/cranos/network_probe.img": image})
        wire = Wire(tmp)
        probe(tmp, esp, model_disk=data, exercise=lambda port: exercise(port, wire), cpus=8, memory_mib=6144,
              # The closed network of QEMU names no DNS server, and CranOS passes a question on only to a known one.
              allow_web=True, extra_devices=wire.devices(), card=args.card)
    print("PASS packets of a sleeping UEFI guest")


if __name__ == "__main__":
    main()
