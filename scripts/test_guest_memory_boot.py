#!/usr/bin/env python3
"""Start UEFI guests when CranOS has too little memory (#415 point 102).

The guest `scripts/uefi_memory_probe.rs` takes all its memory, one half by the processor and one half by
reads from its disk. The test does this in one run of CranOS:

1. A guest that is larger than the free memory does not start. The message names both sizes.
2. Something else takes memory while a guest runs. The guest stands still, and the desktop asks the
   person. The guest goes on when the memory comes back, and each piece of its memory is right.
3. The person ends the guest that stands still.

The host needs KVM with nested AMD SVM, `OVMF.fd`, e2fsprogs and the Rust target x86_64-unknown-uefi.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen

from make_usb_image import build_image
from test_task_boot import probe
from test_uefi_vm_boot import build_ext4_with_files

SCRIPTS = Path(__file__).resolve().parent
IMAGE = "/cranos/memory_probe.img"
FIRST_BLOCK, BLOCKS = 1024, 64
MIB = 1 << 20
# The firmware, the picture and the room for the devices.
REST_MIB = 4 + 16 + 64
HOLD = "bench-cow-32m"


class Cranos:
    def __init__(self, port: int):
        self.port = port

    def call(self, path: str, body: dict | None = None, method: str | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        request = Request(f"http://127.0.0.1:{self.port}{path}", data, {"Content-Type": "application/json"}, method=method)
        with urlopen(request, timeout=60) as reply:
            return json.loads(reply.read().decode())

    def status(self) -> dict:
        return self.call("/vm/uefi/status")

    def free_mib(self) -> int:
        return self.call("/vm/snapshots")["free_bytes"] // MIB

    def start(self, mem_mib: int) -> None:
        reply = self.call("/vm/uefi/boot", {
            "firmware": "vol0:/cranos/OVMF.fd", "disk": f"vol0:{IMAGE}", "mem_mib": mem_mib,
            "max_ms": 0, "window": True, "background": True, "title": "Hungry guest"})
        assert reply.get("ok"), reply

    def labels(self) -> str:
        return " | ".join(one["label"] for one in self.call("/desktop/controls")["controls"])

    def until(self, what: str, wanted, timeout: float = 90):
        end = time.monotonic() + timeout
        while not (found := wanted()):
            assert time.monotonic() < end, f"{what} did not come: {self.status()['serial_tail'][-300:]!r}"
            time.sleep(0.1)
        return found


def filled(state: dict) -> int:
    assert "failed" not in state["serial_tail"] and "panic" not in state["serial_tail"], state["serial_tail"]
    return max(map(int, re.findall(r"MEMORY_PROBE filled=(\d+)", state["serial_tail"])), default=0)


def start_and_starve(cranos: Cranos, free: int) -> dict:
    """The guest needs the last of the free memory. Then CranOS gives 32 MiB of it to a copy."""
    cranos.start(free - REST_MIB)
    cranos.until("the guest", lambda: cranos.status()["running"])
    assert cranos.call("/vm/snapshot/bench", {"keep": True}).get("ok"), "CranOS made no copy"
    cranos.until("the end of the memory", lambda: cranos.status()["waits_for_memory"] or not cranos.status()["running"])
    state = cranos.status()
    assert state["running"], (state["shutdown_reason"], state["last_error"])
    return state


def exercise(cranos: Cranos) -> None:
    free = cranos.free_mib() & ~1
    print(f"{free} MiB are free", flush=True)

    cranos.start(free)
    text = cranos.until("the message", lambda: cranos.status()["last_error"])
    assert "it needs" in text and not cranos.status()["running"], text
    cranos.until("the message on the desktop", lambda: "Close another program." in cranos.labels())
    assert cranos.free_mib() >= free, "the refused start kept memory"
    print(f"PASS a guest that is too large does not start: {text}", flush=True)

    state = start_and_starve(cranos, free)
    at = filled(state)
    cranos.until("the question", lambda: "Hungry guest stands still" in cranos.labels())
    time.sleep(3)
    left = cranos.free_mib()
    for _ in range(20):
        state = cranos.status()
        assert state["running"] and state["waits_for_memory"] and cranos.free_mib() == left, (left, cranos.free_mib())
        time.sleep(0.1)
    print(f"PASS the guest stands still, {left} MiB are free", flush=True)
    cranos.call("/vm/snapshots", {"name": HOLD}, method="DELETE")
    done = cranos.until("the end of the guest", lambda: re.search(
        r"MEMORY_PROBE done=(\d+) wrong=(\d+)", cranos.status()["serial_tail"]))
    assert int(done[1]) > at and done[2] == "0", done[0]
    cranos.until("the end of the question", lambda: "stands still" not in cranos.labels())
    assert not cranos.status()["waits_for_memory"]
    print(f"PASS the guest goes on and has {int(done[1]) * 2} MiB of right memory", flush=True)
    cranos.call("/vm/uefi/stop", {})
    cranos.until("the free memory", lambda: cranos.free_mib() >= free)

    start_and_starve(cranos, free)
    cranos.until("the question", lambda: "Hungry guest stands still" in cranos.labels())
    [button] = [one for one in cranos.call("/desktop/controls")["controls"] if one["tag"].startswith("ended:open:")]
    assert button["label"] == "End It", button
    x, y = (round(button[side] + button[size] / 2) for side, size in ("xw", "yh"))
    cranos.call("/input", {"type": "mouse", "action": "click", "x": x, "y": y})
    cranos.until("the end by the person", lambda: not cranos.status()["running"])
    cranos.until("the end of the question", lambda: "stands still" not in cranos.labels())
    print("PASS the person ends a guest that stands still", flush=True)


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--efi", required=True, type=Path)
    args.add_argument("--ovmf", type=Path, default=Path("/cranos/OVMF.fd"))
    args.add_argument("--probe-efi", type=Path, help="a compiled uefi_memory_probe.rs")
    args.add_argument("--log", type=Path, help="keep the log of CranOS here")
    args = args.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-guest-memory-") as folder:
        tmp = Path(folder)
        guest = args.probe_efi or tmp / "probe.efi"
        if not args.probe_efi:
            subprocess.run(["rustc", "+nightly", "--edition", "2024", "--target", "x86_64-unknown-uefi",
                            "-C", "opt-level=s", "-C", "panic=abort",
                            str(SCRIPTS / "uefi_memory_probe.rs"), "-o", str(guest)], check=True)
        image, esp, data = tmp / "probe.img", tmp / "esp.img", tmp / "data.img"
        build_image(str(guest), str(image), None)
        with open(image, "r+b") as file:
            file.seek(FIRST_BLOCK * 512)
            assert not any(file.read(BLOCKS * 512)), "the blocks before the first partition are in use"
            file.seek(FIRST_BLOCK * 512)
            file.write(b"".join(struct.pack("<Q", 0xD15C_0000 + i).ljust(512, b"\0") for i in range(BLOCKS)))
        build_image(str(args.efi), str(esp), None)
        build_ext4_with_files(data, {"cranos_root/cranos/OVMF.fd": args.ovmf, f"cranos_root{IMAGE}": image})
        try:
            probe(tmp, esp, model_disk=data, memory_mib=3072, exercise=lambda port: exercise(Cranos(port)))
        finally:
            if args.log and (tmp / "serial.log").exists():
                shutil.copyfile(tmp / "serial.log", args.log)
    print("PASS guests without memory")


if __name__ == "__main__":
    main()
