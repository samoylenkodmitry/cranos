#!/usr/bin/env python3
"""Check what a UEFI guest can reach (#415 point 102).

The guest `scripts/uefi_network_probe.rs` sends DNS questions, a TCP connection, broadcasts, a multicast
and IPv6. QEMU writes the head of each packet of CranOS into a file, and the test counts the packets that
do not belong to CranOS itself:

* network "none": the guest finds no card.
* network "agent": CranOS answers the question for the gateway. No packet reaches QEMU.
* network "full": the packets reach QEMU. So the count works.

With the network "full" QEMU passes a question for example.com and one connection to 1.1.1.1 on. The host needs KVM with nested AMD SVM, `OVMF.fd`, e2fsprogs
and the Rust target x86_64-unknown-uefi.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from make_usb_image import build_image
from test_task_boot import probe
from test_uefi_vm_boot import build_ext4_with_files

SCRIPTS = Path(__file__).resolve().parent
NET_CFG = "ntp=off"
"""CranOS asks no time server."""
OWN_PORTS = {(17, 68), (17, 9999), (6, 8080)}
"""CranOS asks for its address, tells its log and answers at its control port."""
ROUTER_OF_QEMU = (b"\x52\x55", b"\x52\x56")
"""QEMU answers with the first one. Its router for IPv6 calls with the second one every few minutes."""
HEAD = 38
"""The addresses and the ports of a packet, without its content."""


def dump_device(path: Path) -> list[str]:
    return ["-object", f"filter-dump,id=heads,netdev=n,file={path},maxlen={HEAD}"]


def packets_of_guest(path: Path) -> list[bytes]:
    """The heads of the packets that left CranOS and do not belong to CranOS itself."""
    data, at, found = path.read_bytes(), 24, []
    while at + 16 <= len(data):
        kept = struct.unpack_from("<I", data, at + 8)[0]
        frame = data[at + 16:at + 16 + kept]
        at += 16 + kept
        if frame[6:8] in ROUTER_OF_QEMU or frame[12:14] == b"\x08\x06":
            continue
        own = frame[12:14] == b"\x08\x00" and (frame[23], int.from_bytes(frame[34:36], "big")) in OWN_PORTS
        if not own:
            found.append(frame)
    return found


def exercise(port: int, dump: Path) -> None:
    def call(path: str, body: dict | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        request = Request(f"http://127.0.0.1:{port}{path}", data, {"Content-Type": "application/json"})
        with urlopen(request, timeout=60) as reply:
            return json.loads(reply.read())

    def start(network: str) -> dict:
        return call("/vm/uefi/boot", {
            "firmware": "vol0:/cranos/OVMF.fd", "disk": "vol0:/cranos/network_probe.img", "mem_mib": 512,
            "max_ms": 0, "window": False, "background": True, "network": network, "agent": network == "agent", "title": "Network guest"})

    try:
        start("nothing")
    except HTTPError as error:
        assert error.code == 400, error
    else:
        raise AssertionError("CranOS took an unknown network")
    counts = {}
    for network in ("none", "agent", "full"):
        before = len(packets_of_guest(dump))
        assert start(network).get("ok")
        wanted = "no card" if network == "none" else "sent=(400|4[0-9]{2}|[5-9][0-9]{2}) "
        end = time.monotonic() + 90
        while not re.search(f"NETWORK_PROBE {wanted}", (state := call("/vm/uefi/status"))["serial_tail"]):
            assert state["running"] and time.monotonic() < end, (network, state["serial_tail"][-400:], state["last_error"])
            time.sleep(0.2)
        call("/vm/uefi/stop", {})
        while call("/vm/uefi/status")["running"]:
            time.sleep(0.1)
        time.sleep(1)
        heads = packets_of_guest(dump)[before:]
        counts[network] = len(heads)
        found = re.findall(r"NETWORK_PROBE .*", state["serial_tail"])[-1].strip()
        print(f"{network}: {found}, {counts[network]} packets left CranOS", flush=True)
        if network != "full":
            print("\n".join(sorted({head.hex(" ") for head in heads})), flush=True)
        if network != "none":
            sent, got, gateway, link = map(int, re.findall(r"=(\d+)", found))
            assert link and gateway >= sent // 8 - 1, "CranOS does not answer for the gateway"
            assert network == "full" or got == gateway, "somebody else answered the guest"
    assert counts["none"] == counts["agent"] == 0, "a packet of the guest left CranOS"
    assert counts["full"] >= 50, "the count finds no packets"


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--efi", required=True, type=Path)
    args.add_argument("--ovmf", type=Path, default=Path("/cranos/OVMF.fd"))
    args.add_argument("--probe-efi", type=Path, help="a built uefi_network_probe.efi")
    args = args.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-network-") as folder:
        tmp = Path(folder)
        guest, image, esp, data, dump = (tmp / name for name in (
            "probe.efi", "probe.img", "esp.img", "data.img", "heads.pcap"))
        if args.probe_efi is None:
            subprocess.run(["rustc", "+nightly", "--edition", "2024", "--target", "x86_64-unknown-uefi",
                            "-C", "opt-level=s", "-C", "panic=abort",
                            str(SCRIPTS / "uefi_network_probe.rs"), "-o", str(guest)], check=True)
        build_image(str(args.probe_efi or guest), str(image), None)
        build_image(str(args.efi), str(esp), None, net_cfg=NET_CFG)
        build_ext4_with_files(data, {"cranos_root/cranos/OVMF.fd": args.ovmf,
                                     "cranos_root/cranos/network_probe.img": image})
        probe(tmp, esp, model_disk=data, exercise=lambda port: exercise(port, dump), allow_web=True,
              extra_devices=dump_device(dump))
    print("PASS network of a UEFI guest")


if __name__ == "__main__":
    main()
