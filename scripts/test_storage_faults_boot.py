#!/usr/bin/env python3
"""Take the request buffer of the storage guest away, end the guest inside a request, cut the power.

Linux can move a page of the buffer while the storage program is in a hypercall. The first boot does
that for every page of every frame. The second boot stops the guest while CranOS waits for a reply.
The third boot uses a disk with a write cache. The disk loses the cache after CranOS reports a clean
stop. In the fourth boot the disk reports an error for each flush, and the stop must report it. In
the fifth boot the disk writes so slowly that the stop gets no answer in time. The power goes away
when the storage guest has ended. The case `text` looks at the disk after each flush, writes new texts and
fills the volume. The case `no-journal` looks at the disk after each answer.

The host needs KVM with nested AMD SVM and a C compiler with a static libc. Pass the CranOS guest
kernel. Its virtio_mmio driver is built in.
"""
import argparse
import json
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_rust_app import Desktop
from test_task_boot import probe

BUILD = Path(__file__).resolve().parent / "storage_service/build_storage_initrd.sh"
REQUESTS = 40
STUCK = "stuck-file"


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


def next_start(client, ended):
    """The start after the crash of this one. CranOS makes it by itself, but not again and again."""
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        state = json.loads(client.get("/storage/service")[0])
        if state["state"] == "ready" and state["generation"] > ended:
            return state["generation"]
        time.sleep(0.2)
    return start(client)


def debugfs(image, command, *flags, start=1 << 20):
    """The first partition starts at 1 MiB."""
    done = subprocess.run(["debugfs", *flags, "-R", command, f"{image}?offset={start}"],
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
    second = next_start(client, first)
    assert second > first, (first, second)
    assert vfs(client, "read", "/vol0/kept")["text"] == "before the stop"


def hang_in_a_request(client):
    first = start(client)
    assert vfs(client, "write", "/vol0/kept", "before the hang")["ok"]
    asked = time.monotonic()
    reply = vfs(client, "stat", f"/vol0/{STUCK}")
    waited = time.monotonic() - asked
    print(f"  the request that hangs failed after {waited:.2f} s: {reply}", flush=True)
    assert not reply["ok"], reply
    second = next_start(client, first)
    print(f"  the next service runs {time.monotonic() - asked:.2f} s after the request", flush=True)
    assert second > first, (first, second)
    # CranOS refuses the same request now, so the service goes on.
    asked = time.monotonic()
    reply = vfs(client, "stat", f"/vol0/{STUCK}")
    waited = time.monotonic() - asked
    print(f"  the same request again failed after {waited:.2f} s: {reply}", flush=True)
    assert not reply["ok"] and waited < 2, (waited, reply)
    # This text waited for its disk when the service ended.
    assert vfs(client, "read", "/vol0/kept")["text"] == "before the hang"
    assert json.loads(client.get("/storage/service")[0])["generation"] == second, "the service ended again"
    return "before the hang"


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


def after_power_cut(disk, names):
    """Return the state of the volume after a loss of power at this moment, and the text of each file that is there."""
    copy = Path(disk.image.name).with_name("after.img")
    # e2fsck repeats no journal of a partition inside an image. Linux repeats it at its next start.
    subprocess.run(["dd", f"if={disk.image.name}", f"of={copy}", "bs=1M", "skip=1", "conv=sparse"], check=True,
                   capture_output=True)
    done = subprocess.run(["e2fsck", "-fy", copy], capture_output=True, text=True)
    there = debugfs(copy, "ls -p /", start=0)
    found = {name: debugfs(copy, f"cat /{name}", start=0) for name in names if f"/{name}/" in there}
    copy.unlink()
    return done.returncode, done.stdout, found


def write_again(client, disk):
    """A file has its old or its new text after a loss of power and after a failed write."""
    path, texts, states = "/vol0/kept", ["an old line\n" * 500], []

    def look():
        states.append(after_power_cut(disk, ("kept", *(f"new-{n}" for n in range(1, len(texts))))))

    start(client)
    assert vfs(client, "write", path, texts[0])["ok"]
    restart(client)
    # A commit of the journal then often comes while the content is on its way.
    disk.slow, disk.after_flush = {"write": 0.3}, look
    for n in range(1, 11):
        texts.append(f"line of text {n}\n" * 3000)
        for name in (path, f"/vol0/new-{n}"):
            reply = vfs(client, "write", name, texts[n])
            assert reply["ok"] and reply["written"] == len(texts[n]), reply
        time.sleep(n * 0.17 % 1)
    # Linux commits its journal once in a second.
    time.sleep(5)
    disk.slow, disk.after_flush = {}, None
    wrong = []
    for at, (code, said, found) in enumerate(states):
        if code not in (0, 1):
            wrong.append(f"flush {at}: e2fsck {code}: {said}")
        for name, text in found.items():
            whole = text in texts if name == "kept" else text == texts[int(name[4:])]
            if not whole:
                wrong.append(f"flush {at}: {name} has {len(text)} bytes, {text.count(chr(0))} of them are zeros")
        if "kept" not in found:
            wrong.append(f"flush {at}: kept is gone")
    seen = len({found.get("kept") for _, _, found in states})
    print(f"  a loss of power after each of {len(states)} flushes shows {seen} texts, {len(wrong)} faults", flush=True)
    assert not wrong and seen > 3, (seen, wrong[:12])
    last = states[-1][2]
    assert last["kept"] == texts[-1] and f"new-{n}" in last, "the last text is not on the disk after 5 s"

    old, new = texts[0], texts[-1]
    for size in (1_000_000, 4_000):
        number = 0
        while (reply := vfs(client, "write", f"/vol0/fill-{size}-{number}", "x" * size))["ok"]:
            assert reply["written"] == size, reply
            number += 1
        print(f"  {number} files of {size} bytes, then: {reply['error']}", flush=True)
    reply = vfs(client, "write", path, old * 2)
    assert not reply["ok"] and vfs(client, "read", path)["text"] == new, reply
    names = [e["name"] for e in vfs(client, "readdir", "/vol0")["entries"]]
    assert not [name for name in names if name.startswith(".cran")], names
    assert vfs(client, "unlink", "/vol0/fill-1000000-0")["ok"] and vfs(client, "write", path, old)["ok"]
    assert json.loads(client.post_json("/storage/service/stop", {}, timeout=60)[1])["ok"]
    return old


def write_without_journal(client, disk):
    """A volume without a journal has each new text when the answer comes."""
    start(client)
    for n in range(1, 6):
        texts = {name: f"line {n} of {name}\n" * 3000 for name in ("kept", f"new-{n}")}
        for name, text in texts.items():
            assert vfs(client, "write", f"/vol0/{name}", text)["ok"]
            code, said, found = after_power_cut(disk, texts)
            assert code in (0, 1), (code, said)
            assert found.get(name) == text, f"text {n}: {name} has {len(found.get(name) or '')} of {len(text)} bytes"
    assert json.loads(client.post_json("/storage/service/stop", {}, timeout=60)[1])["ok"]
    return texts["kept"]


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
    # Reset desktop disk-wait counter before starting the slow eject.
    json.loads(client.get("/desktop/pause")[0])
    disk.delay = 1
    before, asked = disk.count["write"], time.monotonic()
    holder = {}

    def run_stop():
        holder["reply"] = json.loads(client.post_json("/storage/service/stop", {}, timeout=60)[1])
        holder["waited"] = time.monotonic() - asked

    worker = threading.Thread(target=run_stop, daemon=True)
    worker.start()
    polls = 0
    max_http_ms = 0.0
    while worker.is_alive():
        t0 = time.monotonic()
        controls = json.loads(client.get("/desktop/controls", timeout=5)[0])["controls"]
        dt_ms = (time.monotonic() - t0) * 1000.0
        assert isinstance(controls, list) and controls, controls
        polls += 1
        max_http_ms = max(max_http_ms, dt_ms)
        time.sleep(0.25)
    worker.join(timeout=5)
    reply = holder["reply"]
    waited = holder["waited"]
    disk_wait_ms = json.loads(client.get("/desktop/pause")[0])["disk_us"] / 1000.0
    print(f"  the stop answered after {waited:.1f} s ({polls} live UI polls, max_http={max_http_ms:.1f} ms, "
          f"max_disk_wait={disk_wait_ms:.1f} ms): {reply}", flush=True)
    assert polls >= 10, f"desktop froze during slow eject: only {polls} polls"
    assert disk_wait_ms < 50.0, f"desktop blocked on slow eject: disk_wait_ms={disk_wait_ms:.1f}"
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


def eject_beside_desktop(client, disk):
    """Verify UI Eject All, dropped HTTP caller, restart-during-eject fault, and queued-write timeout."""
    d = Desktop(client, None)

    def wait_for(label, check, timeout=30):
        deadline = time.monotonic() + timeout
        while not (val := check()):
            assert time.monotonic() < deadline, (label, json.loads(client.get("/storage/service")[0]))
            time.sleep(0.1)
        return val

    # 1. UI "Eject All" button on a slow disk keeps the desktop responsive and updates System Settings.
    start(client)
    ui_text = "saved through ui eject " * 1200
    for i in range(8):
        assert vfs(client, "write", f"/vol0/ui-{i}", ui_text)["ok"]
    d.post("/desktop", {"action": "open", "app": "triage", "x": 40, "y": 20, "w": 960, "h": 620})
    d.press(tag="settings:storage")
    wait_for("storage:stop button", lambda: d.controls(tag="storage:stop"))
    d.get("/desktop/pause")
    disk.delay = 0.25
    d.press(tag="storage:stop")
    saw_unmounting = False
    polls = 0
    max_http_ms = 0.0
    deadline = time.monotonic() + 45
    while True:
        t0 = time.monotonic()
        st = json.loads(client.get("/storage/service", timeout=5)[0])
        ctrls = d.controls()
        max_http_ms = max(max_http_ms, (time.monotonic() - t0) * 1000.0)
        assert ctrls, "empty controls during UI eject"
        polls += 1
        if st["state"] == "unmounting":
            saw_unmounting = True
        if st["state"] == "stopped":
            break
        assert time.monotonic() < deadline, st
        time.sleep(0.1)
    disk_wait_ms = d.get("/desktop/pause")["disk_us"] / 1000.0
    disk.delay = 0
    lost = disk.lose_cache()
    wait_for("storage:start button after stop", lambda: d.controls(tag="storage:start"), timeout=10)
    print(f"  UI Eject All: {polls} polls, saw_unmounting={saw_unmounting}, max_http={max_http_ms:.1f} ms, "
          f"max_disk_wait={disk_wait_ms:.1f} ms, lost_sectors={lost}", flush=True)
    assert saw_unmounting and polls >= 3, (saw_unmounting, polls)
    assert disk_wait_ms < 50.0, f"desktop blocked on UI eject: {disk_wait_ms:.1f} ms"
    assert lost == 0 and read_ext4(disk.image.name, "/ui-7") == ui_text, lost

    # 2. Dropped HTTP caller during slow POST /storage/service/stop completes cleanly.
    start(client)
    dropped_text = "dropped http caller survives " * 800
    for i in range(6):
        assert vfs(client, "write", f"/vol0/drop-{i}", dropped_text)["ok"]
    d.get("/desktop/pause")
    disk.delay = 0.25
    raw = socket.create_connection((client.host, client.port), timeout=5)
    auth = f"Authorization: Bearer {client.token}\r\n" if client.token else ""
    req = (
        f"POST /storage/service/stop HTTP/1.1\r\n"
        f"Host: {client.host}:{client.port}\r\n"
        f"{auth}"
        f"Content-Type: application/json\r\n"
        f"Content-Length: 2\r\n\r\n{{}}"
    )
    raw.sendall(req.encode("ascii"))
    wait_for("unmounting after raw HTTP stop",
             lambda: json.loads(client.get("/storage/service", timeout=5)[0])["state"] == "unmounting",
             timeout=10)
    raw.close()
    wait_stopped(client, seconds=45)
    disk_wait_ms = d.get("/desktop/pause")["disk_us"] / 1000.0
    disk.delay = 0
    lost = disk.lose_cache()
    print(f"  dropped HTTP stop completed cleanly (max_disk_wait={disk_wait_ms:.1f} ms, lost_sectors={lost})", flush=True)
    assert disk_wait_ms < 50.0, disk_wait_ms
    assert lost == 0 and read_ext4(disk.image.name, "/drop-5") == dropped_text, lost

    # 3. Restart during a pending manual eject waits for it and keeps a flush failure visible.
    start(client)
    assert vfs(client, "write", "/vol0/restart-fail", "must report flush failure during restart")["ok"]
    wait_for("storage:stop button for restart check", lambda: d.controls(tag="storage:stop"), timeout=10)
    disk.fail.add("flush")
    disk.open.clear()
    d.press(tag="storage:stop")
    wait_for("manual eject unmounting",
             lambda: json.loads(client.get("/storage/service", timeout=5)[0])["state"] == "unmounting",
             timeout=10)
    wait_for("storage guest held on disk", lambda: disk.held is not None, timeout=10)
    reboot_start = d.post("/reboot", {})
    assert reboot_start["ok"] is True, reboot_start
    assert d.get("/reboot")["active"] is True
    disk.open.set()
    panel_state = wait_for(
        "restart panel reports vol0 failure",
        lambda: (s := d.get("/reboot")) and s["active"] and any("vol0" in line for line in s["lines"]) and s,
        timeout=20,
    )
    wait_for("session-end:anyway button", lambda: d.controls(tag="session-end:anyway"), timeout=10)
    print(f"  restart during pending manual eject kept failure visible: {panel_state['lines']}", flush=True)
    cancel_status, cancel_text = client.post_json("/reboot", {"cancel": True})
    assert cancel_status == 200 and not json.loads(cancel_text)["active"], (cancel_status, cancel_text)
    disk.fail.clear()
    wait_stopped(client, seconds=15)

    # 4. Queued eject behind a slow Files write times out before receipt and keeps vol0 mounted.
    start(client)
    cold_text = "cold block kept mounted after busy eject\n"
    assert vfs(client, "write", "/vol0/cold-block.txt", cold_text)["ok"]
    d.post("/desktop", {"action": "close", "app": "triage"})
    d.post("/desktop", {"action": "open", "app": "files", "x": 40, "y": 20, "w": 940, "h": 560})
    d.press(tag="files:place:vol0")
    wait_for("big-write.bin in Files", lambda: d.controls(tag="files:item:big-write.bin"), timeout=15)
    bx, by = d.center(d.control(tag="files:item:big-write.bin", clickable=True))
    # 3.0 s per write stays under the 5 s NVMe command timeout while a 5 MiB OP_FSYNC (>=10 writes)
    # holds storage-service busy past the 15 s eject timeout so OP_SYNC_UNMOUNT is never received.
    disk.slow = {"write": 3.0}
    d.post("/input", {"type": "mouse", "action": "click", "x": bx, "y": by, "button": 1})
    wait_for("files:menu:duplicate", lambda: d.controls(tag="files:menu:duplicate"), timeout=10)
    d.press(tag="files:menu:duplicate")
    wait_for("Files duplicate write active on disk", lambda: disk.busy == "write", timeout=15)
    d.get("/desktop/pause")
    busy_holder = {}

    def run_busy_stop():
        busy_holder["reply"] = json.loads(client.post_json("/storage/service/stop", {}, timeout=60)[1])

    busy_thread = threading.Thread(target=run_busy_stop, daemon=True)
    busy_thread.start()
    busy_polls = 0
    try:
        while busy_thread.is_alive():
            assert d.controls(), "desktop froze during queued-write eject timeout"
            busy_polls += 1
            time.sleep(0.25)
        busy_thread.join(timeout=5)
    finally:
        disk.slow = {}
    busy_reply = busy_holder["reply"]
    disk_wait_ms = d.get("/desktop/pause")["disk_us"] / 1000.0
    print(f"  queued eject behind slow write: {busy_polls} polls, max_disk_wait={disk_wait_ms:.1f} ms, "
          f"reply={busy_reply}", flush=True)
    assert busy_polls >= 10, f"desktop froze during busy eject: {busy_polls} polls"
    assert disk_wait_ms < 50.0, disk_wait_ms
    assert not busy_reply["ok"] and "No disk is ejected" in busy_reply["error"], busy_reply
    assert busy_reply["storage_service"]["state"] == "ready", busy_reply
    vol0_part = next(p for p in busy_reply["storage_service"]["partitions"] if p["vol"] == "vol0")
    assert vol0_part["owner"] == "storage_service" and vol0_part["rw"] is True, vol0_part
    # Wait for the duplicate write to settle now that disk.slow is cleared, then confirm vol0 stays readable.
    deadline = time.monotonic() + 15
    while True:
        read_back = vfs(client, "read", "/vol0/cold-block.txt")
        if read_back["ok"]:
            break
        assert time.monotonic() < deadline, read_back
        time.sleep(0.2)
    assert read_back["text"] == cold_text, read_back
    # The read waited for the slow write. The desktop must go on meanwhile.
    read_wait_ms = d.get("/desktop/pause")["disk_us"] / 1000.0
    assert read_wait_ms < 50.0, read_wait_ms
    print(f"  vol0 remained mounted and readable after queued eject timed out before receipt, "
          f"max_disk_wait={read_wait_ms:.1f} ms", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("efi", "kernel", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--case", choices=("pages", "stop", "power", "text", "no-journal", "flush", "slow", "stuck", "eject_ui"), help="run one case")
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
            if case == "no-journal":
                subprocess.run(["tune2fs", "-O", "^has_journal", f"{tmp / 'data.img'}?offset=1048576"], check=True,
                               stdout=subprocess.DEVNULL)
            if case == "eject_ui":
                big = tmp / "big-write.bin"
                big.write_bytes(b"w" * (5 << 20))
                debugfs(tmp / "data.img", f"write {big} /big-write.bin", "-w")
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
    if boot("text", write_again, faults=True):
        print("PASS a file has its old or its new text after a loss of power and on a full volume")
    if boot("no-journal", write_without_journal, faults=True):
        print("PASS a volume without a journal has a new text before the answer")
    if boot("flush", fail_flushes, faults=True):
        print("PASS a failed flush ends the writes of the storage guest, and the stop reports it")
    if boot("slow", stop_a_slow_disk, faults=True):
        print("PASS a slow disk gets all files after a stop without an answer in time")
    if log := boot("stuck", hang_in_a_request, f'-DSTORAGE_TEST_STUCK_NAME="{STUCK}"'):
        assert re.search(rf"storage-svc: request \d+ for \S*vol0/{STUCK} stands still", log), "the log does not name the request"
        print("PASS a request that hangs for ever ends the storage guest, and the next one has all files")
    if boot("eject_ui", eject_beside_desktop, faults=True):
        print("PASS UI eject, dropped HTTP caller, restart-during-eject fault, and queued-write timeout keep desktop responsive")


if __name__ == "__main__":
    main()
