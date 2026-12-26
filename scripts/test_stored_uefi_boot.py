#!/usr/bin/env python3
"""Store a halted UEFI guest and start containers from the copy (#415 point 102, step a).

The guest `scripts/uefi_stored_probe.rs` counts with a timer, writes the count into one block of its
disk and prints one line for each step. The test does this in one run of CranOS:

1. The guest starts from the firmware. CranOS stores it at a halt.
2. The first container goes on at the next count. No firmware runs. Its clocks go on. CranOS refuses
   to store this container, and the container keeps running.
3. The second container starts at the same count. It must not see the block of the first one.
   A reset inside this container starts the firmware and keeps the disk of the container.
4. The hashes of the stored copy stay the same.
5. Another memory size starts the firmware and keeps the copy.
6. One changed byte on the disk starts the firmware. CranOS names the reason and drops the copy.
7. A second guest never halts. CranOS stores it in the middle of its work, and two containers go on with
   the same values in all registers. CranOS looks at the first one 30 s after its start. The second one gets
   the pages that the first one changed before it runs.

The host needs KVM with nested AMD SVM, `OVMF.fd`, e2fsprogs and the Rust target x86_64-unknown-uefi.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from make_usb_image import build_image
from test_task_boot import probe
from test_uefi_vm_boot import build_ext4_with_files

SCRIPTS = Path(__file__).resolve().parent
IMAGE = "/cranos/stored_probe.img"
WORKING_IMAGE = "/cranos/working_probe.img"
BLOCK = 1000
FIELDS = "n born disk memory_wrong tsc hpet pm ref page clock".split()
# The guest can print the last number of a line at this moment. Such a line has no end yet.
LINE = re.compile("STORED_PROBE " + " ".join(rf"{name}=(\d+)" for name in FIELDS) + r"(?=[\r\n])")
STEP = 0.2
RESET_AT = 80


class Cranos:
    def __init__(self, port: int):
        self.port = port

    def call(self, path: str, body: dict | None = None, method: str | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json"}
        request = Request(f"http://127.0.0.1:{self.port}{path}", data, headers, method=method)
        with urlopen(request, timeout=60) as reply:
            return json.loads(reply.read().decode())

    def status(self) -> dict:
        return self.call("/vm/uefi/status")

    def start(self, mem_mib: int = 512, image: str = IMAGE, processors: int | None = None) -> float:
        """`processors`: a number for this guest alone. Without it the setting of CranOS counts."""
        begin = time.monotonic()
        number = {"processors": processors} if processors else {}
        reply = self.call("/vm/uefi/boot", {
            "firmware": "vol0:/cranos/OVMF.fd", "disk": image if ":" in image else f"vol0:{image}", "mem_mib": mem_mib,
            "max_ms": 0, "window": False, "background": True, "title": "Stored guest", **number})
        assert reply.get("ok"), reply
        return begin

    def ended(self, timeout: float = 20) -> dict:
        end = time.monotonic() + timeout
        while (state := self.status())["running"]:
            assert time.monotonic() < end, "the guest did not end"
            time.sleep(0.05)
        return state

    def stop(self) -> dict:
        self.call("/vm/uefi/stop", {})
        return self.ended()

    def guest_memory(self) -> int:
        return self.call("/vm/snapshots")["sparse_guest_ram_bytes"]

    def store(self) -> dict:
        """Stores the running guest. An older CranOS has no such call and only stops the guest."""
        try:
            self.call("/vm/uefi/store", {})
        except HTTPError as err:
            assert err.code == 404, err
            print("this CranOS cannot store a guest, so the test only stops it", flush=True)
            return self.stop()
        return self.ended()


def lines(state: dict) -> list[dict]:
    return [dict(zip(FIELDS, map(int, found))) for found in LINE.findall(state["serial_tail"])]


class Run:
    """One start of the guest with all lines that it printed. `after`: the stored guest of this container. CranOS can
    store it in the middle of a line, and the container prints the rest."""

    def __init__(self, cranos: Cranos, after: "Run | None" = None, **options):
        self.cranos, self.seen, self.text = cranos, [], ""
        self.half = after.text.rsplit("\n", 1)[-1] if after else ""
        self.begin = cranos.start(**options)
        self.first_line_after = None

    def take(self, state: dict) -> dict:
        assert "failed" not in state["serial_tail"] and "panic" not in state["serial_tail"], state["serial_tail"]
        assert not state["last_error"], state["last_error"]
        if not self.seen:
            state = state | {"serial_tail": self.half + state["serial_tail"]}
        for line in lines(state):
            if line not in self.seen:
                self.seen.append(line)
        if self.seen and self.first_line_after is None:
            self.first_line_after = time.monotonic() - self.begin
        self.text += state["serial_tail"]
        return state

    def until(self, wanted, timeout: float = 60) -> dict:
        end = time.monotonic() + timeout
        while not (self.seen and wanted(self.seen)):
            assert time.monotonic() < end, f"no such line. The last lines are {self.seen[-3:]}"
            state = self.take(self.cranos.status())
            assert state["running"], state
            time.sleep(0.05)
        return self.cranos.status()


def check_steps(seen: list[dict], what: str, in_time: bool = True) -> None:
    """The count, the block and all clocks go on from line to line. A busy core can make the steps late."""
    for one, two in zip(seen, seen[1:]):
        assert two["n"] == one["n"] + 1, f"{what}: the count jumped from {one['n']} to {two['n']}"
        assert two["disk"] == one["n"], f"{what}: the disk holds {two['disk']} at the count {two['n']}"
        assert two["memory_wrong"] == 0, f"{what}: the memory of the guest is wrong at {two['n']}"
    # A guest reads the clock from a page of CranOS too. The guest prints a while between the two readings.
    # On a busy core one print can take longer. A wrong clock would be late in most of the lines.
    apart = sorted(line["page"] - line["ref"] for line in seen)
    usual, most = (apart[-1], 100_000) if in_time else (apart[len(apart) // 2], 1_000_000)
    assert 0 <= apart[0] and usual < 100_000 and apart[-1] < most, f"{what}: the page shows another time {apart}"
    if len(seen) < 5:
        return
    first, last = seen[0], seen[-1]
    steps = last["n"] - first["n"]
    reference = (last["ref"] - first["ref"]) / 1e7
    # The ACPI timer has 24 bits and runs at 3.579545 MHz, so it begins again after 4.7 s.
    pm = sum((two["pm"] - one["pm"]) % (1 << 24) for one, two in zip(seen, seen[1:])) / 3_579_545
    print(f"{what}: {steps} steps took {reference:.2f} s, ACPI timer {pm:.2f} s", flush=True)
    late = reference - steps * STEP
    assert (abs(late) if in_time else -late) < 0.25 * steps * STEP + 0.3, f"{what}: the timer is wrong"
    assert abs(pm - reference) < 0.02 * reference + 0.05, f"{what}: the clocks do not agree"
    for name in ("tsc", "hpet"):
        rates = [(two[name] - one[name]) / (two["ref"] - one["ref"]) for one, two in zip(seen, seen[1:])]
        assert min(rates) > 0 and max(rates) < 1.1 * min(rates), f"{what}: {name} runs unevenly {rates}"


def check_goes_on(base: dict, container: Run, what: str, longest_step: float = 2) -> None:
    """The container continues where the stored guest stopped. The pause of the test does not count."""
    first = container.seen[0]
    print(f"{what}: first line after {container.first_line_after:.3f} s, count {first['n']}", flush=True)
    assert first["born"] == base["born"] and first["n"] > 1, f"{what}: the program began again: {first}"
    check_steps([base, first], what)
    pause = (first["ref"] - base["ref"]) / 1e7
    assert 0 < pause < longest_step, f"{what}: the clock of the guest jumped by {pause} s"
    for name in ("tsc", "hpet"):
        assert first[name] > base[name], f"{what}: {name} went back"
    behind = (int(time.time()) - first["clock"]) % 86400
    assert min(behind, 86400 - behind) < 30, f"{what}: the clock on the wall is wrong by {behind} s"


def change_one_byte(disk: Path) -> None:
    """Changes a byte of the image on the running disk, as another system does: the content and the times."""
    part = f"{disk}?offset={1 << 20}"

    def debugfs(command: str, *flags: str) -> str:
        done = subprocess.run(["debugfs", *flags, "-R", command, part], check=True, capture_output=True, text=True)
        return done.stdout.strip()

    size = int(re.search(r"Block size:\s+(\d+)", debugfs("stats -h")).group(1))
    # The first sector holds the partition table. Its first bytes are code that no UEFI system runs.
    block = int(debugfs(f"bmap {IMAGE} 0").split()[0])
    with open(disk, "r+b") as file:
        file.seek((1 << 20) + block * size)
        sector = file.read(512)
        assert sector[510:] == b"\x55\xaa", "this block is not the start of the image"
        file.seek(-512, 1)
        file.write(bytes([sector[0] ^ 0x5A]))
    before, now = debugfs(f"stat {IMAGE}"), int(time.time()) + 1
    for field in ("mtime", "ctime"):
        debugfs(f"set_inode_field {IMAGE} {field} @{now}", "-w")
    assert debugfs(f"stat {IMAGE}").count(f"{now:x}") == before.count(f"{now:x}") + 2, "the times did not change"


def exercise(cranos: Cranos, disk: Path) -> None:
    cranos.call("/config", {"time_zone": "UTC"})
    base = Run(cranos)
    base.until(lambda seen: seen[-1]["n"] >= 8)
    state = base.take(cranos.store())
    last = base.seen[-1]
    print(f"stored guest: first line after {base.first_line_after:.3f} s, last count {last['n']}, "
          f"it ended with {state['shutdown_reason']!r}", flush=True)
    time.sleep(5)

    one = Run(cranos, base)
    one.until(lambda seen: len(seen) >= 1)
    check_goes_on(last, one, "first container")
    check_steps(base.seen, "stored guest")
    stored = cranos.call("/vm/uefi/stored?hash=1")
    print(f"stored copy: {stored}", flush=True)
    state = one.until(lambda seen: seen[-1]["n"] >= last["n"] + 25)
    check_steps(one.seen, "first container")
    assert "start" not in one.text and not state["debug_tail"], "the firmware ran in the first container"
    assert state["started_from"] == "copy", state["started_from"]
    print(f"first container: {state['start_us']} us to the first entry, "
          f"{state['memory_copied_mib']} MiB of memory in {state['memory_copies']} copies", flush=True)
    # A container of a copy cannot become the copy, because its disk needs the layer of the old one.
    cranos.call("/vm/uefi/store", {})
    count = one.seen[-1]["n"]
    state = one.until(lambda seen: seen[-1]["n"] >= count + 5)
    print(f"store of a container: {state['store_error']!r}", flush=True)
    assert "came from a stored one" in state["store_error"], state["store_error"]
    check_steps(one.seen, "first container after the refused store")
    cranos.stop()
    memory = cranos.guest_memory()

    two = Run(cranos, base)
    two.until(lambda seen: len(seen) >= 1)
    check_goes_on(last, two, "second container")
    assert two.seen[0]["n"] == one.seen[0]["n"], "the two containers started at different places"
    assert two.seen[0]["disk"] == last["n"], "the second container sees the disk of the first one"
    assert cranos.call("/vm/uefi/stored?hash=1")["hash"] == stored["hash"], "a container changed the stored copy"
    print("second container: waits for its reset", flush=True)
    state = two.until(lambda seen: any(line["n"] == RESET_AT for line in seen) and seen[-1]["n"] < RESET_AT, 120)
    after = [line for line in two.seen if line["born"] != last["born"]]
    assert state["warm_resets"] == 1 and after[0]["n"] == 1, state["warm_resets"]
    assert after[0]["disk"] == RESET_AT, f"the reset lost the disk of the container: {after[0]}"
    cranos.stop()
    assert cranos.guest_memory() == memory, "the second container left memory behind"
    kept = cranos.call("/vm/uefi/stored?hash=1")
    assert kept["hash"] == stored["hash"] and kept["starts"] == 2, kept

    other = Run(cranos, mem_mib=640)
    state = other.until(lambda seen: len(seen) >= 2)
    assert state["started_from"] == "firmware" and other.seen[0]["n"] == 1, state["started_from"]
    print(f"another memory size: {state['copy_refused']!r}", flush=True)
    assert "RAM" in state["copy_refused"], state["copy_refused"]
    cranos.stop()
    assert cranos.call("/vm/uefi/stored")["present"], "another memory size must not drop the copy"

    change_one_byte(disk)
    changed = Run(cranos)
    state = changed.until(lambda seen: len(seen) >= 2)
    assert state["started_from"] == "firmware" and changed.seen[0]["n"] == 1, state["started_from"]
    print(f"one changed byte: {state['copy_refused']!r}", flush=True)
    assert "disk" in state["copy_refused"], state["copy_refused"]
    cranos.stop()
    assert not cranos.call("/vm/uefi/stored")["present"], "the copy of an older disk must go"
    assert cranos.guest_memory() == 0, "the dropped copy left memory behind"

    working = Run(cranos, image=WORKING_IMAGE)
    working.until(lambda seen: seen[-1]["n"] >= 8)
    before = cranos.status()["hlt_count"]
    working.until(lambda seen: seen[-1]["n"] >= 12)
    assert cranos.status()["hlt_count"] == before, "the guest halts, so this is no test of its work"
    state = working.take(cranos.store())
    assert state["shutdown_reason"] == "stored", state["store_error"]
    last = working.seen[-1]
    hash_before, copies = cranos.call("/vm/uefi/stored?hash=1")["hash"], []
    for what, seconds in (("first container of the working guest", 33), ("container with known pages", 5)):
        known = cranos.call("/vm/uefi/stored")["start_pages"]
        container = Run(cranos, working, image=WORKING_IMAGE)
        state = container.until(lambda seen: time.monotonic() > container.begin + seconds)
        assert state["started_from"] == "copy", state["copy_refused"]
        first = container.seen[0]
        assert (first["born"], first["n"], first["disk"]) == (last["born"], last["n"] + 1, last["n"]), (first, last)
        check_steps(container.seen, what)
        copies.append(state["memory_copies"])
        print(f"{what}: {known} known pages, {copies[-1]} copies", flush=True)
        cranos.stop()
    assert known, "CranOS did not learn the pages from the first container"
    assert cranos.call("/vm/uefi/stored?hash=1")["hash"] == hash_before, "a container changed the stored copy"


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--efi", required=True, type=Path)
    args.add_argument("--ovmf", type=Path, default=Path("/cranos/OVMF.fd"))
    args.add_argument("--probe-efi", type=Path, help="a built uefi_stored_probe.efi")
    args.add_argument("--log", type=Path, help="keep the serial log of CranOS here")
    args = args.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-stored-") as folder:
        tmp = Path(folder)
        guest = args.probe_efi or tmp / "probe.efi"
        if args.probe_efi is None:
            subprocess.run(["rustc", "+nightly", "--edition", "2024", "--target", "x86_64-unknown-uefi",
                            "-C", "opt-level=s", "-C", "panic=abort",
                            str(SCRIPTS / "uefi_stored_probe.rs"), "-o", str(guest)], check=True)
        image, esp, data = tmp / "probe.img", tmp / "esp.img", tmp / "data.img"
        build_image(str(guest), str(image), None)
        working = tmp / "working.img"
        shutil.copyfile(image, working)
        with open(working, "r+b") as file:
            file.seek((BLOCK + 1) * 512)
            file.write(b"WORK")
        build_image(str(args.efi), str(esp), None)
        build_ext4_with_files(data, {"cranos_root/cranos/OVMF.fd": args.ovmf, f"cranos_root{IMAGE}": image,
                                     f"cranos_root{WORKING_IMAGE}": working})
        try:
            probe(tmp, esp, model_disk=data, exercise=lambda port: exercise(Cranos(port), data))
        finally:
            if args.log and (tmp / "serial.log").exists():
                shutil.copyfile(tmp / "serial.log", args.log)
    print("PASS stored UEFI guest")


if __name__ == "__main__":
    main()
