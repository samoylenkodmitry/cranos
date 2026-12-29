#!/usr/bin/env python3
"""Run a UEFI guest with two processors, store it and start containers from the copy (#415 point 133).

The guest is `scripts/uefi_stored_probe.rs` with `scripts/uefi_second_processor.rs`. It stops itself when one
processor sees an old page, loses a write, a register or an interrupt, or when a clock goes back.

1. QEMU runs the guest without CranOS. This shows that the guest is right on a correct computer.
2. CranOS stores the guest while the second processor sleeps. The first container goes on. A reset inside the
   second container starts both processors again.
3. CranOS stores the guest while both processors work, and two containers go on.
4. The second processor starts and then never answers again. CranOS still stores the guest, starts containers,
   resets one of them and stops a guest.
5. The disk needs four seconds for one read of the first processor. The second one goes on in this time. CranOS
   stops and stores the guest during such a read.
6. Each processor rests for more than 100 ms without a timer until the other one wakes it. The interrupt comes at
   once, also in a container.
7. With `--setting` the number comes from the setting of the person. With fewer than five `--cpus` the computer has
   too few cores for two processors. The guest then gets one, and CranOS says so.

`--only-control` does only the first part. The host needs KVM with nested AMD SVM, `OVMF.fd`, e2fsprogs and
the Rust target x86_64-unknown-uefi.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from urllib.error import HTTPError

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from make_usb_image import build_image
from test_rust_app import Desktop
from test_stored_uefi_boot import BLOCK, RESET_AT, SCRIPTS, Cranos, Run, check_goes_on, check_steps
from test_task_boot import ovmf_paths, probe
from test_uefi_vm_boot import build_ext4_with_files

LINE = re.compile(r"SECOND n=(\d+) trip=(\d+) counted=(\d+) old_pages=0 wrong_words=0 wrong_before=0 "
                  r"wrong_registers=0 clock_back=0(?=[\r\n])")
IMAGES = {"sleeps": (b"", b"TWO"), "works": (b"WORK", b"TWO"), "dead": (b"", b"DEAD"), "spins": (b"", b"SPIN"),
          "waits": (b"", b"WAIT"), "rests": (b"", b"REST")}
ANSWER_S = 4
CORES_FOR_TWO = 4
# The first of the blocks that the guest reads one by one.
FAR = 400_000
RESTED = re.compile(r"SECOND rested=(\d+) first=(\d+) second=(\d+)(?=[\r\n])")
BESIDE = re.compile(r"SECOND beside=(\d+) read=(\d+) gap=(\d+) clocks=(\d+)(?=[\r\n])")


def too_few(cores: int) -> str:
    """What CranOS says about a computer with so many cores beside the core of the desktop."""
    name = ["no core", "one core"][cores] if cores < 2 else f"{cores} cores"
    return f"this computer has {name} for containers, so Windows gets one processor and not 2" if cores < CORES_FOR_TWO else ""


def check_both(text: str, what: str, steps: int) -> None:
    processors = {int(count) for count in re.findall(r"SECOND processors=(\d+)", text)}
    assert processors <= {2}, f"{what}: the guest has {processors} processors and not 2"
    found = {int(n): (int(trip), int(counted)) for n, trip, counted in LINE.findall(text)}
    assert len(found) >= steps, f"{what}: {len(found)} steps of both processors and not {steps}"
    trips, counts = zip(*found.values())
    print(f"{what}: {len(found)} steps of both processors, an interrupt and its answer took {min(trips)} to "
          f"{max(trips)} ticks, the second processor counted {min(counts)} to {max(counts)} times", flush=True)


def control(tmp: Path, image: Path, what: str) -> None:
    """The same guest on two processors of QEMU, without CranOS."""
    code, template = ovmf_paths()
    variables, log = tmp / "control.fd", tmp / "control.log"
    shutil.copyfile(template, variables)
    log.write_text("")
    process = subprocess.Popen([
        "qemu-system-x86_64", "-machine", "q35", "-enable-kvm", "-m", "512", "-smp", "2",
        "-cpu", "host,hv-time,hv-vpindex,hv-vapic", "-display", "none", "-monitor", "none", "-serial", f"file:{log}",
        "-drive", f"if=pflash,format=raw,readonly=on,file={code}",
        "-drive", f"if=pflash,format=raw,file={variables}",
        "-drive", f"id=disk,if=none,format=raw,file={image},snapshot=on", "-device", "nvme,drive=disk,serial=CONTROL"])
    try:
        # The sleeping guest resets the computer at this step and begins again.
        wanted = rf"SECOND n={RESET_AT} [^\n]*\n" + (r".*SECOND n=10 " if what == "sleeps" else "")
        end = time.monotonic() + 120
        while not re.search(wanted, text := log.read_text(errors="replace"), re.DOTALL):
            assert "failed" not in text and "panic" not in text, text[-2000:]
            assert process.poll() is None and time.monotonic() < end, text[-2000:]
            time.sleep(0.2)
    finally:
        process.kill()
        process.wait()
    check_both(text, f"control, the second processor {what}", RESET_AT)


def exercise(cranos: Cranos, image: str, works: bool, in_time: bool) -> None:
    what = "guest that works" if works else "guest that sleeps"
    # Two processors on one core take turns of 2 ms, and each step has many meetings of them.
    patience = 60 if in_time else 240
    cranos.call("/config", {"time_zone": "UTC"})
    base = Run(cranos, image=image, processors=2)
    base.until(lambda seen: seen[-1]["n"] >= 9)
    state = base.take(cranos.store())
    check_both(base.text, what, 8)
    assert state["shutdown_reason"] == "stored", state["store_error"]
    last, stored = base.seen[-1], cranos.call("/vm/uefi/stored?hash=1")
    print(f"{what}: stored copy {stored}", flush=True)

    one = Run(cranos, base, image=image)
    state = one.until(lambda seen: True)
    assert state["started_from"] == "copy", state["copy_refused"]
    check_goes_on(last, one, f"first container of the {what}", 2 if in_time else 5)
    state = one.until(lambda seen: seen[-1]["n"] >= last["n"] + 25, patience)
    check_steps(one.seen, f"first container of the {what}", in_time)
    check_both(one.text, f"first container of the {what}", 24)
    print(f"{state['memory_copies']} copies of memory, {state['memory_copied_mib']} MiB", flush=True)
    cranos.stop()

    # CranOS copies the pages that the first container changed before this one runs. Its later steps meet new ones.
    two = Run(cranos, base, image=image)
    two.until(lambda seen: seen[-1]["n"] >= last["n"] + 50, patience)
    check_steps(two.seen, f"second container of the {what}", in_time)
    check_both(two.text, f"second container of the {what}", 49)
    if not works:
        state = two.until(lambda seen: seen[-1]["born"] != last["born"] and seen[-1]["n"] >= 10, 2 * patience)
        assert state["warm_resets"] == 1, state["warm_resets"]
    cranos.stop()
    assert cranos.call("/vm/uefi/stored?hash=1")["hash"] == stored["hash"], "a container changed the stored copy"


def without_the_second(cranos: Cranos, image: str, what: str, in_time: bool) -> None:
    cranos.call("/config", {"time_zone": "UTC"})

    def goes_on(run: Run, count: int) -> dict:
        state = run.until(lambda seen: seen[-1]["n"] >= count, 120)
        check_steps(run.seen, what, in_time)
        return state

    def quick(begin: float, name: str) -> None:
        took = time.monotonic() - begin
        print(f"{what}: {name} took {took:.2f} s", flush=True)
        assert took < 5, f"{what}: {name} waits for the second processor"

    stops = Run(cranos, image=image, processors=2)
    goes_on(stops, 9)
    assert "SECOND lost=2" in stops.text, f"{what}: the guest does not have two processors"
    begin = time.monotonic()
    cranos.stop()
    quick(begin, "the stop")
    base = Run(cranos, image=image, processors=2)
    goes_on(base, 9)
    begin = time.monotonic()
    state = base.take(cranos.store())
    quick(begin, "the store")
    assert state["shutdown_reason"] == "stored", state["store_error"]
    one = Run(cranos, base, image=image)
    state = one.until(lambda seen: True)
    assert state["started_from"] == "copy", state["copy_refused"]
    check_goes_on(base.seen[-1], one, what, 2 if in_time else 5)
    goes_on(one, RESET_AT - 1)
    state = one.until(lambda seen: seen[-1]["born"] != base.seen[-1]["born"] and seen[-1]["n"] >= 9, 120)
    assert state["warm_resets"] == 1, state["warm_resets"]
    begin = time.monotonic()
    cranos.stop()
    quick(begin, "the stop of the container")


def beside_a_slow_disk(cranos: Cranos, image: str, disk: FaultDisk, in_time: bool) -> None:
    cranos.call("/config", {"time_zone": "UTC"})

    def started() -> Run:
        run = Run(cranos, image=image, processors=2)
        run.until(lambda seen: seen[-1]["n"] >= 6, 120)
        return run

    def reads(run: Run) -> list[tuple[float, float, int]]:
        """How long each read took, the longest stop of the second processor in it, and its reads of the clock."""
        found = {int(n): (int(read) / 1e7, int(gap) / 1e7, int(clocks)) for n, read, gap, clocks in BESIDE.findall(run.text)}
        return list(found.values())

    def hold(run: Run) -> None:
        """Returns in the middle of a read."""
        before = disk.count["read"]
        disk.slow["read"] = ANSWER_S
        end = time.monotonic() + 30
        while disk.count["read"] == before:
            assert time.monotonic() < end, "the guest reads no block"
            time.sleep(0.01)
        time.sleep(1)

    run = started()
    quick = reads(run)
    hold(run)
    run.until(lambda seen: sum(read > ANSWER_S * 0.9 for read, _, _ in reads(run)) >= 2, 120)
    slow = [one for one in reads(run) if one[0] > ANSWER_S * 0.9]
    for name, times in (("quick", quick), ("slow", slow)):
        print(f"{name} disk: a read took at most {max(read for read, _, _ in times) * 1000:.1f} ms, the second processor "
              f"stood still for at most {max(gap for _, gap, _ in times) * 1000:.1f} ms", flush=True)
    begin = time.monotonic()
    cranos.stop()
    print(f"the stop during a read took {time.monotonic() - begin:.2f} s", flush=True)
    disk.slow.clear()
    gap = max(gap for _, gap, _ in slow)
    # The read holds its core, so another processor on the same core waits.
    assert gap < (0.1 if in_time else ANSWER_S + 1), f"the second processor waited {gap:.2f} s for the read of the first one"

    base = started()
    hold(base)
    begin = time.monotonic()
    cranos.call("/vm/uefi/store", {})
    disk.slow.clear()
    state = base.take(cranos.ended(30))
    print(f"the store during a read took {time.monotonic() - begin:.2f} s", flush=True)
    assert state["shutdown_reason"] == "stored", state["store_error"]
    one = Run(cranos, base, image=image)
    state = one.until(lambda seen: seen[-1]["n"] >= base.seen[-1]["n"] + 5, 60)
    assert state["started_from"] == "copy", state["copy_refused"]
    check_steps([base.seen[-1], *one.seen], "container of the slow guest", False)
    cranos.stop()


def with_long_rests(cranos: Cranos, image: str, in_time: bool) -> None:
    cranos.call("/config", {"time_zone": "UTC"})

    def check(run: Run, state: dict, what: str) -> None:
        one, two = run.seen[0], run.seen[-1]
        ticks_ms = (two["tsc"] - one["tsc"]) / (two["ref"] - one["ref"]) * 1e4
        found = {int(n): (int(first), int(second)) for n, first, second in RESTED.findall(run.text)}
        assert len(found) >= 8, f"{what}: {len(found)} rests"
        first, second = (max(times) / ticks_ms for times in zip(*found.values()))
        print(f"{what}: {len(found)} rests of each processor, an interrupt woke the first one after at most {first:.2f} ms and "
              f"the second one after at most {second:.2f} ms, {state['unseen_events']} events woke nobody", flush=True)
        assert max(first, second) < (10 if in_time else 80), f"{what}: an interrupt did not wake a processor"
        assert state["unseen_events"] == 0, f"{what}: an event did not wake the guest"

    base = Run(cranos, image=image, processors=2)
    base.until(lambda seen: seen[-1]["n"] >= 9)
    state = base.take(cranos.store())
    assert state["shutdown_reason"] == "stored", state["store_error"]
    check(base, state, "guest with long rests")
    one = Run(cranos, base, image=image)
    state = one.until(lambda seen: seen[-1]["n"] >= base.seen[-1]["n"] + 20, 60)
    assert state["started_from"] == "copy", state["copy_refused"]
    check_steps(one.seen, "container with long rests", False)
    check(one, state, "container with long rests")
    cranos.stop()


def choose_two(cranos: Cranos, is_told: bool) -> None:
    """The person chooses the number in System Settings."""
    desktop = Desktop(CranosClient("127.0.0.1", cranos.port), None)
    desktop.post("/desktop", {"action": "open", "app": "triage"})
    desktop.press(tag="settings:apps")
    assert "Two" in desktop.control(tag="windows:processors")["label"], "Windows has another number without a choice"
    for name, count in (("One", 1), ("Four", 4), ("Two", 2)):
        desktop.press(tag="windows:processors")
        desktop.press(label=name)
        end = time.monotonic() + 10
        while cranos.call("/config")["windows"]["processors"] != count:
            assert time.monotonic() < end, "the choice does not count"
            time.sleep(0.1)
        time.sleep(0.5)
        assert name in desktop.control(tag="windows:processors")["label"]
    told = any("too few cores for two processors" in one["label"] for one in desktop.controls())
    assert told == is_told, "the settings do not say what this computer does"
    desktop.post("/desktop", {"action": "close", "app": "triage"})


def with_the_setting(cranos: Cranos, image: str, cores: int) -> None:
    """The person chooses two processors. A computer with too few cores for them gives Windows one of them."""
    count = 1 if too_few(cores) else 2
    for wrong in (0, 5, "two"):
        try:
            cranos.call("/config", {"windows_processors": wrong})
        except HTTPError as err:
            assert err.code == 400, err
        else:
            raise AssertionError(f"CranOS took {wrong!r} processors")
    cranos.call("/config", {"time_zone": "UTC"})
    choose_two(cranos, count == 1)
    for setting, expected in ((2, count), (1, 1), (None, count)):
        cranos.call("/config", {"windows_processors": setting})
        assert cranos.call("/config")["windows"]["processors"] == (setting or 2)
        run = Run(cranos, image=image)
        state = run.until(lambda seen: seen[-1]["n"] >= 9)
        check_steps(run.seen, f"guest with {expected} of {setting or 2} wanted processors")
        few = "" if setting == 1 else too_few(cores)
        found = {name: state["processors"][name] for name in ("count", "stored", "setting", "next", "too_few_cores")}
        assert found == {"count": expected, "stored": None, "setting": setting or 2, "next": expected, "too_few_cores": few}, found
        cranos.stop()
        assert cranos.status()["processors"]["count"] is None, "a stopped guest has processors"


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--efi", type=Path)
    args.add_argument("--probe-efi", type=Path, help="the built guest, without it the test builds the guest")
    args.add_argument("--ovmf", type=Path, default=Path("/cranos/OVMF.fd"))
    args.add_argument("--only-control", action="store_true")
    args.add_argument("--only", choices=IMAGES, action="append", help="do only this kind of guest")
    args.add_argument("--cpus", type=int, default=8, help="with 2 both processors share one core, and with 1 they share the "
                                                          "core of the desktop")
    args.add_argument("--setting", action="store_true", help="only the part with the setting of the person")
    args = args.parse_args()
    if args.setting:
        args.only = ["sleeps"]
    assert args.efi or args.only_control, "--efi names the CranOS under test"
    with tempfile.TemporaryDirectory(prefix="cranos-two-") as folder:
        tmp = Path(folder)
        guest = args.probe_efi or tmp / "probe.efi"
        if not args.probe_efi:
            subprocess.run(["rustc", "+nightly", "--edition", "2024", "--target", "x86_64-unknown-uefi",
                            "-C", "opt-level=s", "-C", "panic=abort",
                            str(SCRIPTS / "uefi_stored_probe.rs"), "-o", str(guest)], check=True)
        images = {}
        for name, words in IMAGES.items():
            if name not in (args.only or IMAGES):
                continue
            images[name] = tmp / f"{name}.img"
            build_image(str(guest), str(images[name]), None)
            with open(images[name], "r+b") as file:
                file.seek((BLOCK + 1) * 512)
                file.write(b"".join(word.ljust(8, b"\0") for word in words))
                for step in range(1, RESET_AT + 1) if name == "waits" else ():
                    # A block with zeros is a hole in the file. CranOS reads no disk for it.
                    file.seek((FAR + step * 1000) * 512)
                    file.write(b"\1" * 4096)
            if words[1] == b"TWO" and not args.setting:
                control(tmp, images[name], name)
                print(f"PASS the guest that {name} is right on two processors of QEMU", flush=True)
        if args.only_control:
            return
        esp, data = tmp / "esp.img", tmp / "data.img"
        build_image(str(args.efi), str(esp), None)
        files = {f"cranos_root/cranos/{name}.img": image for name, image in images.items() if name != "waits"}
        if args.setting:
            # System Settings shows the row of Windows only with this image.
            files["cranos_root/cranos/win11.img"] = images["sleeps"]
        build_ext4_with_files(data, {"cranos_root/cranos/OVMF.fd": args.ovmf} | files)
        in_time = args.cpus > 2
        for name in images:
            place, options = f"/cranos/{name}.img", {}
            if name == "waits":
                build_ext4_with_files(tmp / "slow.img", {f"cranos_root{place}": images[name]})
                disk = FaultDisk(tmp / "slow.img", tmp / "disk")
                place, options = f"vol1:{place}", {"volumes": [disk.uri]}

            def work(port: int) -> None:
                if args.setting:
                    with_the_setting(Cranos(port), place, args.cpus - 1)
                elif name == "waits":
                    beside_a_slow_disk(Cranos(port), place, disk, in_time)
                elif name == "rests":
                    with_long_rests(Cranos(port), place, in_time)
                elif IMAGES[name][1] == b"TWO":
                    exercise(Cranos(port), place, name == "works", in_time)
                else:
                    without_the_second(Cranos(port), place, name, in_time)

            probe(tmp, esp, model_disk=data, memory_mib=6144, cpus=args.cpus, exercise=work, **options)
            if args.setting and (why := too_few(args.cpus - 1)):
                assert why in (tmp / "serial.log").read_text(errors="replace"), "the log names no reason"
    print("PASS a stored UEFI guest with two processors")


if __name__ == "__main__":
    main()
