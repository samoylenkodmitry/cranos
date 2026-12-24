#!/usr/bin/env python3
"""Take the request buffer of the storage guest away, end the guest inside a request, cut the power.

Linux can move a page of the buffer while the storage program is in a hypercall. The first boot does
that for every page of every frame. The second boot stops the guest while CranOS waits for a reply.
The third boot uses a disk with a write cache. The disk loses the cache after CranOS reports a clean
stop. In the fourth boot the disk reports an error for each flush, and the stop must report it. In
the fifth boot the disk writes so slowly that the stop gets no answer in time. The power goes away
when the storage guest has ended.

The host needs KVM with nested AMD SVM and a C compiler with a static libc. Pass the CranOS guest
kernel. Its virtio_mmio driver is built in.
"""
import argparse
import json
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_task_boot import probe

BUILD = Path(__file__).resolve().parent / "storage_service/build_storage_initrd.sh"
REQUESTS = 40


def vfs(client, action, path, text=""):
    code, reply = client.post_json("/storage/vfs", {"action": action, "path": path, "text": text})
    assert code == 200, (code, reply)
    return json.loads(reply)


def start(client):
    client.post_json("/storage/service/start", {})
    deadline = time.monotonic() + 60
    while (state := json.loads(client.get("/storage/service")[0]))["state"] != "ready":
        assert time.monotonic() < deadline, state
        time.sleep(0.5)
    return state["generation"]


def wait_stopped(client, seconds=10):
    deadline = time.monotonic() + seconds
    while (state := json.loads(client.get("/storage/service")[0]))["state"] != "stopped":
        assert time.monotonic() < deadline, state
        time.sleep(0.2)


def debugfs(image, command, *flags):
    # The first partition starts at 1 MiB.
    done = subprocess.run(["debugfs", *flags, "-R", command, f"{image}?offset=1048576"],
                          check=True, capture_output=True, text=True)
    return done.stdout


def read_ext4(image, path):
    return debugfs(image, f"cat {path}", "-c")


def owner(image, path):
    return re.search(r"User:\s*(\d+)\s+Group:\s*(\d+)", debugfs(image, f"stat {path}", "-c")).groups()


def lose_pages(client):
    start(client)
    for size in (0, 1, 4064, 4065, 20_000, 60_000):
        text = "".join(chr(97 + (i * i + size) % 26) for i in range(size))
        path = f"/vol0/size-{size}"
        written = vfs(client, "write", path, text)
        assert written["ok"] and written["written"] == size, (size, written)
        read = vfs(client, "read", path)
        assert read["ok"] and read["text"] == text, (size, read)
        print(f"  {size} bytes returned unchanged", flush=True)
    listing = vfs(client, "readdir", "/vol0")
    assert {"size-0", "size-60000"} <= {e["name"] for e in listing["entries"]}, listing


def stop_in_a_request(client):
    first = start(client)
    assert vfs(client, "write", "/vol0/kept", "before the stop")["ok"]
    for _ in range(REQUESTS + 1):
        asked = time.monotonic()
        reply = vfs(client, "stat", "/vol0/kept")
        if not reply["ok"]:
            break
    waited = time.monotonic() - asked
    print(f"  the request in the stopped guest failed after {waited:.2f} s: {reply}", flush=True)
    assert not reply["ok"] and waited < 2, (waited, reply)
    wait_stopped(client)
    second = start(client)
    assert second > first, (first, second)
    assert vfs(client, "read", "/vol0/kept")["text"] == "before the stop"


def restart(client, saved=True):
    reply = json.loads(client.post_json("/storage/service/stop", {}, timeout=60)[1])
    assert reply["ok"] == saved, reply
    if not saved:
        print(f"  the stop reported: {reply['error']}", flush=True)
        assert "vol0" in reply["error"], reply
    wait_stopped(client)
    start(client)


def lose_power(client, disk):
    start(client)
    text = "saved before the power cut " * 2000
    assert vfs(client, "write", "/vol0/kept", text)["ok"]
    before = disk.count["flush"]
    reply = json.loads(client.post_json("/storage/service/stop", {}, timeout=60)[1])
    lost = disk.cut_power()
    print(f"  the stop sent {disk.count['flush'] - before} flushes, the disk lost {lost} sectors", flush=True)
    assert reply["ok"], reply
    return text


def fail_flushes(client, disk):
    start(client)
    assert vfs(client, "write", "/vol0/early", "before the fault")["ok"]
    restart(client)
    disk.fail.add("flush")
    deadline = time.monotonic() + 10
    written = 0
    # Linux commits its journal once in a second. The volume accepts no write after a failed commit.
    while (reply := vfs(client, "write", "/vol0/late", f"write {written}"))["ok"]:
        written += 1
        assert time.monotonic() < deadline, f"{written} writes passed after a failed flush"
        time.sleep(0.2)
    print(f"  the disk refused a flush, then write {written} failed: {reply['error']}", flush=True)
    disk.fail.clear()
    restart(client, saved=False)
    assert vfs(client, "read", "/vol0/early")["text"] == "before the fault"
    assert vfs(client, "write", "/vol0/later", "after the fault")["ok"]
    restart(client)
    # Linux keeps this write in memory, so only the stop can report the fault.
    assert vfs(client, "write", "/vol0/last", "before the last stop")["ok"]
    disk.fail.add("flush")
    reply = json.loads(client.post_json("/storage/service/stop", {}, timeout=60)[1])
    print(f"  the stop with a write in memory reported: {reply}", flush=True)
    assert not reply["ok"] and "vol0" in reply["error"], reply
    disk.fail.clear()
    wait_stopped(client)
    start(client)
    assert vfs(client, "read", "/vol0/later")["text"] == "after the fault"


def stop_a_slow_disk(client, disk):
    start(client)
    text = "a file on a slow disk " * 2700
    for name in ("kept", *(f"part-{i}" for i in range(40))):
        assert vfs(client, "write", f"/vol0/{name}", text)["ok"]
    disk.delay = 1
    before, asked = disk.count["write"], time.monotonic()
    reply = json.loads(client.post_json("/storage/service/stop", {}, timeout=60)[1])
    waited = time.monotonic() - asked
    print(f"  the stop answered after {waited:.1f} s: {reply}", flush=True)
    # A second click must not end the guest in the middle of a write.
    again = json.loads(client.post_json("/storage/service/stop", {}, timeout=60)[1])
    # The number of writes differs from run to run. The stop goes on while the disk gets requests.
    done, last, noted = disk.delayed, time.monotonic(), asked
    while (state := json.loads(client.get("/storage/service")[0]))["state"] != "stopped":
        now = time.monotonic()
        if disk.delayed != done:
            done, last = disk.delayed, now
        if now - noted > 30:
            noted = now
            print(f"  {now - asked:.0f} s: {disk.count}", flush=True)
        # `request` in the state names the side that a request of the storage guest waits for.
        holds = f"the drive holds {disk.busy}, {disk.count}, {state}"
        assert now - last < 30, f"no request for 30 s after {now - asked:.0f} s, {holds}"
        assert now - asked < 600, f"no end after 600 s, {holds}"
        time.sleep(0.2)
    print(f"  the guest ended after {time.monotonic() - asked:.1f} s, {disk.count['write'] - before} writes and "
          f"{disk.delayed} requests, the disk lost {disk.cut_power()} sectors", flush=True)
    for name in ("kept", "part-39"):
        assert read_ext4(disk.image.name, f"/{name}") == text, f"the disk lost {name}"
    assert waited > 14 and not reply["ok"] and "still saves" in reply["error"], (waited, reply)
    assert reply["storage_service"]["state"] == "unmounting" and again["error"] == reply["error"], (reply, again)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("efi", "kernel", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--case", choices=("pages", "stop", "power", "flush", "slow"), help="run one case")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)

    def boot(case, exercise, *flags, faults=False):
        if args.case not in (None, case):
            return ""
        with tempfile.TemporaryDirectory(prefix="cranos-storage-") as directory:
            tmp = Path(directory)
            subprocess.run(["bash", BUILD, tmp / "storage.cpio", *flags], check=True, stdout=subprocess.DEVNULL)
            (tmp / "files.img").write_bytes(b"\0" * (1 << 20))
            build_gpt_ext4_disk(str(tmp / "files.img"), str(tmp / "data.img"), str(tmp / "root"),
                                kernel=str(args.kernel))
            for field, number in (("uid", "1234"), ("gid", "567")):
                debugfs(tmp / "data.img", f"set_inode_field <2> {field} {number}", "-w")
            token = secrets.token_hex(32)
            build_image(str(args.efi), str(tmp / "esp.img"), None, token=token,
                        extra_esp_files=[("STORAGE.CPO", str(tmp / "storage.cpio"))],
                        net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
            disk = FaultDisk(tmp / "data.img", tmp / "disk") if faults else None
            extra = (disk,) if faults else ()
            try:
                saved = probe(
                    tmp, tmp / "esp.img", model_disk=disk.uri if faults else tmp / "data.img", cpus=4,
                    console_token=token,
                    exercise=lambda port: exercise(CranosClient("127.0.0.1", port, token=token), *extra))
            finally:
                shutil.copyfile(tmp / "serial.log", args.capture / f"{case}.log")
            if saved:
                assert read_ext4(tmp / "data.img", "/kept") == saved, "the disk lost a saved file"
                assert owner(tmp / "data.img", "/kept") == ("1234", "567"), "the file does not belong to its folder's owner"
        return (args.capture / f"{case}.log").read_text(errors="replace")

    if log := boot("pages", lose_pages, "-DSTORAGE_TEST_FAULTS"):
        faults = [int(n) for n in re.findall(r"page fault (\d+) in a hypercall", log)]
        assert faults and faults[-1] >= 32, faults
        print(f"PASS the storage guest repeated at least {faults[-1]} hypercalls after a page fault")
    if boot("stop", stop_in_a_request, f"-DSTORAGE_TEST_EXIT_AFTER={REQUESTS}"):
        print("PASS a stopped storage guest fails its request at once and starts again")
    if boot("power", lose_power, faults=True):
        print("PASS a file survives a power cut after a clean stop of the storage guest and has the owner of its folder")
    if boot("flush", fail_flushes, faults=True):
        print("PASS a failed flush ends the writes of the storage guest, and the stop reports it")
    if boot("slow", stop_a_slow_disk, faults=True):
        print("PASS a slow disk gets all files after a stop without an answer in time")


if __name__ == "__main__":
    main()
