#!/usr/bin/env python3
"""Start UEFI guests when CranOS has too little memory (#415 point 102).

The guest `scripts/uefi_memory_probe.rs` takes all its memory, one half by the processor and one half by
reads from its disk. The test does this in one run of CranOS:

1. A guest that is larger than the free memory does not start. The message names both sizes.
2. Something else takes memory while a guest runs. The guest stands still, and the desktop asks the
   person. The guest goes on when the memory comes back, and each piece of its memory is right.
3. The person ends the guest that stands still.

In a second run the picture of another computer has the window. A UEFI guest cannot get a window then, so
it does not start, and the desktop says why. It starts when the window is free.

With `--app-kernel` one more run starts a Linux program while a guest uses the memory. The program does
not start, and the message names both sizes. It starts when the memory is free again. This needs the
Arch Linux packages for the guest image.

The host needs KVM with nested AMD SVM, `OVMF.fd`, e2fsprogs and the Rust target x86_64-unknown-uefi.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import secrets
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen

from cranos_ctl import CranosClient
from linux_guest import start_entry
from make_usb_image import build_image
from test_home_files_boot import MEMORY, NET_CFG, build_guest
from test_pooled_vfs_boot import build_initrd, wait_present
from test_rust_app import Desktop
from test_task_boot import probe
from test_uefi_vm_boot import build_ext4_with_files

SCRIPTS = Path(__file__).resolve().parent
IMAGE = "/cranos/memory_probe.img"
FIRST_BLOCK, BLOCKS = 1024, 64
MIB = 1 << 20
# The firmware, the picture and the room for the devices.
REST_MIB = 4 + 16 + 64
HOLD = "bench-cow-32m"
TOKEN = secrets.token_hex(32)


class Cranos:
    def __init__(self, port: int, token: str = ""):
        self.port = port
        self.headers = {"Content-Type": "application/json"} | ({"Authorization": f"Bearer {token}"} if token else {})

    def call(self, path: str, body: dict | None = None, method: str | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        request = Request(f"http://127.0.0.1:{self.port}{path}", data, self.headers, method=method)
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
    # The desktop can take a block of 2 MiB between two starts.
    cranos.start(free - REST_MIB - 4)
    cranos.until("the guest", lambda: cranos.status()["running"])
    made = cranos.call("/vm/snapshot/bench", {"keep": True})
    sums = {name: made.get(name) for name in ("snap_frames_exact", "cleanup_exact")}
    print(f"the copy: {made.get('error', 'made')}, the sums of the used memory agree: {sums}", flush=True)
    # The sums compare the used memory before and after. The guest takes memory at the same time, so they can differ.
    # The part with two writers has such sums in its "ok" too. test_linux_snapshot_boot.py checks them without a guest.
    clones, race = made.get("clones", []), made.get("parallel_cow", {})
    assert len(clones) == 3 and all(clone.get("ok") for clone in clones), f"CranOS made no copy: {made}"
    once = ("same_cow_wins", "same_cow_losses", "same_demand_wins", "same_demand_losses")
    assert all(race.get(name) == 1 for name in once) and race.get("barrier_timeouts") == 0, f"two writers: {race}"
    assert race.get("span_detected") and race.get("span_private_kept"), f"a write over two blocks: {race}"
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
    cranos.until("the message on the desktop", lambda: "Quit a program that you do not use" in cranos.labels())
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


def start_without_a_window(cranos: Cranos) -> None:
    stream = subprocess.Popen([sys.executable, str(SCRIPTS / "mac_window_stream.py"), "--bind", "127.0.0.1",
                               "--port", "0", "--test-pattern", "640x360"], stdout=subprocess.PIPE, text=True)
    try:
        port = int(stream.stdout.readline().rsplit(":", 1)[1])
        cranos.call(f"/remote/connect?host=10.0.2.2&port={port}", {})
        cranos.call("/remote/pull?present=1", {})
        cranos.until("the picture of the other computer", lambda: cranos.call("/vm/window")["active"])
        cranos.start(256)
        text = cranos.until("the reason", lambda: cranos.status()["last_error"])
        state = cranos.status()
        assert "no other guest beside it" in text and not state["running"] and not state["exits"], state
        cranos.until("the message", lambda: "of another computer is open. Close it first." in cranos.labels())
        print(f"PASS a guest without a place for its window does not start: {text}", flush=True)
        cranos.call("/remote/disconnect", {})
        cranos.until("the end of the picture", lambda: not cranos.call("/vm/window")["active"])
        cranos.start(256)
        cranos.until("the guest", lambda: cranos.status()["exits"])
        assert cranos.call("/vm/window")["active"], "the guest has no window"
        print("PASS the guest starts when the window is free", flush=True)
    finally:
        stream.kill()
        stream.wait()


def linux_program(cranos: Cranos, capture: Path) -> None:
    desktop = Desktop(CranosClient("127.0.0.1", cranos.port, token=TOKEN), capture)
    free = cranos.free_mib() & ~1
    start_and_starve(cranos, free)

    def refusal() -> str | None:
        labels = [one["label"] for one in desktop.controls()]
        return next((one for one in labels if one.startswith("It needs ")), None) if "Notes cannot start" in labels else None

    text = start_entry(desktop, 0, wait=lambda: cranos.until("the message for the program", refusal, 20))
    assert re.match(r"It needs [\d.]+ [MG]B more memory\. Quit a program", text), text
    print(f"PASS a Linux program without memory does not start: {text}", flush=True)
    cranos.call("/vm/uefi/stop", {})
    # CranOS uses a part of the memory for its own work after the message.
    cranos.until("the free memory", lambda: cranos.free_mib() >= 1400)
    surface = start_entry(desktop, 0)
    wait_present(desktop, surface, max_rtt_ms=5000)
    print("PASS the program starts when the memory is free", flush=True)


def linux_files(tmp: Path, app_kernel: Path) -> dict[str, Path]:
    build_initrd(tmp / "CRANOSBL.CPO")
    build_guest(tmp / "guest.img", {"memory": MEMORY}, ("cat", "rm", "sleep"))
    (tmp / "LINUX.CFG").write_text("guest memory Notes\n")
    return {"cranos_root/cranos/guest.img": tmp / "guest.img", "cranos_root/cranos/vmlinuz-cranos-app": app_kernel}


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--efi", required=True, type=Path)
    args.add_argument("--ovmf", type=Path, default=Path("/cranos/OVMF.fd"))
    args.add_argument("--probe-efi", type=Path, help="a compiled uefi_memory_probe.rs")
    args.add_argument("--app-kernel", type=Path, help="the kernel for Linux programs, for the run with one")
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
        files = {"cranos_root/cranos/OVMF.fd": args.ovmf, f"cranos_root{IMAGE}": image}
        build_image(str(args.efi), str(esp), None)
        build_ext4_with_files(data, files)
        try:
            probe(tmp, esp, model_disk=data, memory_mib=3072, exercise=lambda port: exercise(Cranos(port)))
            probe(tmp, esp, model_disk=data, memory_mib=3072, allow_web=True,
                  exercise=lambda port: start_without_a_window(Cranos(port)))
            if args.app_kernel:
                build_ext4_with_files(data, files | linux_files(tmp, args.app_kernel))
                build_image(str(args.efi), str(esp), None, token=TOKEN, net_cfg=NET_CFG, extra_esp_files=[
                    (name, str(tmp / name)) for name in ("CRANOSBL.CPO", "LINUX.CFG")])
                # On a computer with two processors CranOS stores no Linux, so nothing else takes memory.
                probe(tmp, esp, model_disk=data, memory_mib=3072, console_token=TOKEN,
                      exercise=lambda port: linux_program(Cranos(port, TOKEN), tmp / "pictures"))
        finally:
            if args.log and (tmp / "serial.log").exists():
                shutil.copyfile(tmp / "serial.log", args.log)
    print("PASS guests without memory")


if __name__ == "__main__":
    main()
