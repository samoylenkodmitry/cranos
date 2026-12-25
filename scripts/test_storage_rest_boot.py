#!/usr/bin/env python3
"""The storage service rests until its next request (#415 point 94).

rest    Nobody asks the service for 20 s. The test prints how often its guest stops for CranOS and the time of
        the first request after a rest. The journal of a volume must still reach the disk during a rest, because
        Linux does this by itself. Then a person ejects the disks, starts the service and ejects them again.
        Each eject meets a service that rests.
crash   The guest of the service ends during a rest. CranOS starts it again, and the next request works.
end     The service ends at the first request after a rest. The request fails at once.

`--no-check` prints the numbers of the case `rest` without a limit, to compare another EFI file. `--service`
takes a finished STORAGE.CPO, for example one of an earlier version.

The host needs KVM with nested AMD SVM and a C compiler with a static libc.
"""
import argparse
import json
from pathlib import Path
import secrets
import shutil
import statistics
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_storage_faults_boot import BUILD, next_start, start, vfs, wait_stopped
from test_task_boot import probe

# The service asks again soon for 0.1 s after a request.
QUIET = 1
CRASH_AFTER = 8
REQUESTS = 3


def status(client):
    state = json.loads(client.get("/vm/status")[0])
    return time.monotonic(), {**state["smp_exits"], **state["vcpu_pool"]}


def ask(client):
    began = time.monotonic()
    assert vfs(client, "stat", "/vol0/kept")["ok"]
    return (time.monotonic() - began) * 1000


def eject(client):
    time.sleep(QUIET)
    began = time.monotonic()
    reply = json.loads(client.post_json("/storage/service/stop", {}, timeout=60)[1])
    took = time.monotonic() - began
    assert reply["ok"], reply
    wait_stopped(client)
    print(f"  an eject during a rest took {took * 1000:.0f} ms", flush=True)
    assert took < 2, took


def rest(client, disk, check):
    start(client)
    assert vfs(client, "write", "/vol0/kept", "saved during the rest")["ok"]
    flushes = disk.count["flush"]
    time.sleep(8)
    print(f"  the journal sent {disk.count['flush'] - flushes} flushes during a rest", flush=True)
    assert disk.count["flush"] > flushes, "a written file did not reach the disk during a rest"
    began, before = status(client)
    time.sleep(20)
    ended, after = status(client)
    rates = {key: round((value - before.get(key, 0)) / (ended - began), 1) for key, value in after.items()}
    print(f"REST in a second: {json.dumps({key: value for key, value in rates.items() if value > 0})}", flush=True)
    # The path to the desktop takes a part of each time. An answer without the service shows it.
    empty = []
    for _ in range(60):
        began = time.monotonic()
        client.get("/storage/service")
        empty.append((time.monotonic() - began) * 1000)
        time.sleep(0.05)
    first = []
    for number in range(60):
        time.sleep(0.4 + number / 7919)
        first.append(ask(client))
    row = [ask(client) for _ in range(300)]
    for name, times in (("no request", empty), ("after a rest", first), ("in a row", row)):
        print(f"TIME {name}: median {statistics.median(times):.2f} ms, longest {max(times):.2f} ms", flush=True)
    if check:
        assert rates["vmmcall"] < 5 and rates["hlt"] < 40, rates
    eject(client)
    start(client)
    ask(client)
    eject(client)


def crash(client, _disk, _check):
    began = time.monotonic()
    first = start(client)
    assert vfs(client, "write", "/vol0/kept", "before the crash")["ok"]
    time.sleep(max(0, CRASH_AFTER + 2 - (time.monotonic() - began)))
    second = next_start(client, first)
    assert vfs(client, "read", "/vol0/kept")["text"] == "before the crash"
    print(f"  start {first} ended during a rest, start {second} answers", flush=True)
    assert second > first, (first, second)
    eject(client)


def end(client, _disk, _check):
    first = start(client)
    assert vfs(client, "write", "/vol0/kept", "before the end")["ok"]
    reply = {"ok": True}
    asked = 0
    while reply["ok"] and asked <= REQUESTS:
        time.sleep(QUIET)
        began = time.monotonic()
        reply = vfs(client, "stat", "/vol0/kept")
        asked += 1
    waited = time.monotonic() - began
    print(f"  request {asked} after a rest failed after {waited:.2f} s: {reply}", flush=True)
    assert not reply["ok"] and waited < 2, (waited, reply)
    assert next_start(client, first) > first
    assert vfs(client, "read", "/vol0/kept")["text"] == "before the end"


CASES = {"rest": (rest, ()), "crash": (crash, (f"-DSTORAGE_TEST_CRASH_ASLEEP={CRASH_AFTER}",)),
         "end": (end, (f"-DSTORAGE_TEST_EXIT_AFTER={REQUESTS}",))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("efi", "kernel", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--case", choices=CASES, help="run one case")
    parser.add_argument("--service", type=Path, help="a finished STORAGE.CPO for the case rest")
    parser.add_argument("--no-check", action="store_true", help="print the numbers of the case rest only")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    for case, (exercise, flags) in CASES.items():
        if args.case not in (None, case):
            continue
        with tempfile.TemporaryDirectory(prefix="cranos-rest-") as directory:
            tmp = Path(directory)
            service = tmp / "storage.cpio"
            if args.service and case == "rest":
                shutil.copyfile(args.service, service)
            else:
                subprocess.run(["bash", BUILD, service, *flags], check=True, stdout=subprocess.DEVNULL)
            (tmp / "files.img").write_bytes(b"\0" * (1 << 20))
            build_gpt_ext4_disk(str(tmp / "files.img"), str(tmp / "data.img"), str(tmp / "root"),
                                kernel=str(args.kernel))
            token = secrets.token_hex(32)
            build_image(str(args.efi), str(tmp / "esp.img"), None, token=token,
                        extra_esp_files=[("STORAGE.CPO", str(service))],
                        net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
            disk = FaultDisk(tmp / "data.img", tmp / "disk")
            try:
                probe(tmp, tmp / "esp.img", model_disk=disk.uri, cpus=4, console_token=token,
                      exercise=lambda port: exercise(CranosClient("127.0.0.1", port, token=token), disk,
                                                     not args.no_check))
            finally:
                shutil.copyfile(tmp / "serial.log", args.capture / f"{case}.log")
        print(f"PASS {case}", flush=True)


if __name__ == "__main__":
    main()
