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
import contextlib
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import secrets
import signal
import struct
import subprocess
import sys
import tempfile
import time
import traceback
from urllib.request import Request, urlopen

from cranos_ctl import CranosClient
from linux_guest import start_entry, surfaces
from make_usb_image import build_image
from test_base_template_boot import build_multi_image_disk, wait_visible_app
from test_linux_base_boot import COLORS, checkpoint, make_program
from test_lock_boot import PASSWORD, Person, set_password
from test_guest_windows_boot import windows
from test_pooled_vfs_boot import build_initrd, build_storage_initrd
from test_program_look_boot import becomes, look
from test_rust_app import Desktop
from test_task_boot import probe
from test_uefi_network_boot import NET_CFG, dump_device, packets_of_guest
from test_uefi_vm_boot import build_ext4_with_files

RAM = Path("/dev/shm")
# The store in MiB. One copy of a Windows with 4 GiB of memory takes about 2300 MiB there.
ROOM_FOR_TWO = 6144
MARK = "CRANOS_WINDOWS_TEST"
PROGRAM = r"C:\Windows\System32\notepad.exe"
NEEDS_PASSWORD = "Editor cannot start: its saved memory needs the password. Type it at the lock screen first."
SCREENS = {
    "firmware": ("tianocore", "start boot option"),
    "repair": ("automatic repair", "diagnosing your pc", "recovery"),
    "stop error": ("ran into a problem", "stop code"),
    "devices": ("getting devices ready", "getting ready"),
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
        heads = {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get('CRANOS_TOKEN', '')}"}
        request = Request(f"http://127.0.0.1:{self.port}{path}", data, heads)
        with urlopen(request, timeout=60) as reply:
            return reply.read()

    def call(self, path: str, body: dict | None = None) -> dict:
        return json.loads(self.fetch(path, body))

    def screen(self) -> str:
        """The kind of the screen by the words on it. The words stay in this function."""
        words = subprocess.run(["tesseract", "stdin", "stdout"], input=self.fetch("/screen.bmp"),
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout.decode(errors="replace").lower()
        kinds = "+".join(kind for kind, texts in SCREENS.items() if any(text in words for text in texts))
        return f"{kinds or 'unknown'}/{len(re.findall('[a-z]{3,}', words))} words"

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


def say(text: str) -> None:
    """Prints a line of numbers. The log of CranOS can name windows, so `run` keeps only these lines."""
    print(f"{MARK} {text}", flush=True)


def watch(guest: Guest, seconds: int, ready) -> float:
    """Prints the state of the guest until `ready` finds what it wants."""
    before, kinds = b"", ""
    while (now := time.monotonic() - guest.begin) < seconds:
        time.sleep(8)
        state, picture = guest.call("/vm/uefi/status"), guest.picture()
        agent = state["win_agent"]
        say(f"{now:6.1f} s exits={state['exits']} halts={state['hlt_count']} "
            f"reads={state['nvme_reads']} writes={state['nvme_writes']} resets={state['warm_resets']} "
            f"disk_layer={state['cow_allocated_bytes'] >> 20} MiB "
            f"memory={guest.call('/vm/snapshots')['sparse_guest_ram_bytes'] >> 20} MiB "
            f"dark={sum(p < 16 for p in picture) / max(len(picture), 1):.2f} "
            f"changed={changed(before, picture):.3f} screen={guest.screen()} agent={agent['phase']} "
            f"stop_error={state['stop_error']!r}")
        if state.get("layer_kinds", "") != kinds:
            kinds = state["layer_kinds"]
            say(f"         {kinds}")
        before = picture
        assert state["running"], f"the guest ended: {state['shutdown_reason']!r} {state['last_error']!r}"
        if ready(state):
            return now
    raise AssertionError(f"not ready after {seconds} s")


def wait_ended(guest: Guest, seconds: int) -> dict:
    end = time.monotonic() + seconds
    while (state := guest.call("/vm/uefi/status"))["running"]:
        assert time.monotonic() < end, f"the guest did not end: {state['store_error']!r}"
        time.sleep(0.2)
    return state


def open_program(guest: Guest, disk: int) -> None:
    """Starts a container out of the copy and opens the editor of Windows at once. The time counts from
    the click to the first picture of the window."""
    start(guest, disk, "agent", True)
    reply = guest.call("/vm/uefi/launch_app", {"exe": PROGRAM, "label": "Editor"})
    assert reply.get("ok"), reply
    connected = 0.0
    while True:
        state = guest.call("/vm/uefi/status")
        agent, now = state["win_agent"], time.monotonic() - guest.begin
        assert state["running"], f"the container ended: {state['shutdown_reason']!r} {state['last_error']!r}"
        connected = connected or (now if agent["phase"] == "ready" else 0.0)
        if agent["mapped_windows"] and agent["frames_decoded"]:
            break
        assert not agent["launches_failed"], f"Windows did not start the program: {agent['last_launch_error']!r}"
        assert now < 300, f"no window: phase={agent['phase']} launches={agent['launches_sent']}"
        time.sleep(0.02)
    assert state["started_from"] == "copy", f"{state['started_from']} {state['copy_refused']!r}"
    say(f"first picture of the program after {now:.2f} s, agent connected after {connected:.2f} s, "
        f"first entry after {state['start_us'] / 1000:.0f} ms, {state['memory_copied_mib']} MiB of memory in {state['memory_copies']} copies")


def start(guest: Guest, disk: int, network: str, container: bool) -> None:
    reply = guest.call("/vm/uefi/boot", {
        "firmware": "vol0:/cranos/OVMF.fd", "disk": f"disk:{disk}", "mem_mib": 4096, "max_ms": 0,
        "window": True, "background": True, "network": network, "agent": network == "agent",
        "container": container, "title": "Windows"})
    assert reply.get("ok"), reply
    guest.begin = time.monotonic()


def wait_quiet(guest: Guest, seconds: int) -> None:
    """Waits until Windows finished the work after its start: it reads its disk less than 50 times in a second
    and its processor halts more than 10 times in a second."""
    last = []

    def quiet(state: dict) -> bool:
        last.append((time.monotonic(), state["nvme_reads"], state["hlt_count"]))
        (since, reads, halts), (now, *new) = last[max(len(last) - 4, 0)], last[-1]
        return len(last) > 3 and new[0] - reads < 50 * (now - since) and new[1] - halts > 10 * (now - since)

    begin = time.monotonic()
    watch(guest, begin - guest.begin + seconds, lambda state: quiet(state) or time.monotonic() - begin > seconds - 30)
    say(f"Windows works on for {time.monotonic() - begin:.0f} s, "
        f"{(last[-1][2] - last[0][2]) / (last[-1][0] - last[0][0] + 1):.0f} halts in a second")


def in_container(guest: Guest, disk: int, seconds: int, quiet: int) -> None:
    """The agent opens instead of the desktop. CranOS stores this Windows and opens a program in two copies."""
    start(guest, disk, "agent", True)
    ready = watch(guest, seconds, lambda state: state["win_agent"]["phase"] == "ready")
    say(f"the agent is ready after {ready:.0f} s")
    wait_quiet(guest, quiet)
    guest.call("/vm/uefi/store", {})
    begin = time.monotonic()
    state = wait_ended(guest, 60)
    stored = guest.call("/vm/uefi/stored")
    say(f"stored after {time.monotonic() - begin:.1f} s: {stored}")
    assert stored["present"], state["store_error"]
    for _ in range(2):
        open_program(guest, disk)
        end = time.monotonic() + 40
        watch(guest, 60, lambda state: time.monotonic() > end)
        guest.call("/vm/uefi/stop", {})
        wait_ended(guest, 30)


STEPS = "connected", "launches_sent", "launches_succeeded", "mapped_windows", "frames_decoded"


def click(guest: Guest, disk: int, seconds: int) -> dict:
    """Opens the editor like a click on its entry and waits for its first picture. The first click finds no
    stored Windows, so CranOS prepares one and the program waits."""
    guest.begin = time.monotonic()
    reply = guest.call("/vm/uefi/launch_app", {
        "exe": PROGRAM, "label": "Editor", "disk": f"disk:{disk}", "network": "agent"})
    assert reply.get("ok"), reply
    stored, told, steps = 0.0, 0.0, {}
    while True:
        state = guest.call("/vm/uefi/status")
        agent, now = state["win_agent"], time.monotonic() - guest.begin
        if state["windows"] == "ready":
            stored = stored or now
        else:
            assert state["windows"] in ("nothing", "prepares"), state["windows"]
        if state["started_from"] == "copy":
            for step in STEPS:
                if agent[step]:
                    steps.setdefault(step, now)
        if state["started_from"] == "copy" and agent["mapped_windows"] and agent["frames_decoded"]:
            break
        assert not agent["launches_failed"], f"Windows did not start the program: {agent['last_launch_error']!r}"
        assert now < seconds, f"no window: windows={state['windows']!r} phase={agent['phase']}"
        if now - told > 20:
            told = now
            say(f"{now:6.1f} s windows={state['windows']} phase={agent['phase']} halted={state['halted']} halts={state['hlt_count']} clock_reads={state['clock_reads']} "
                f"reads={state['nvme_reads']} disk_layer={state['cow_allocated_bytes'] >> 20} MiB "
                f"copy_refused={state['copy_refused']!r} store_error={state['store_error']!r} from={state['started_from']} "
                + " ".join(f"{step}={agent[step]}" for step in STEPS))
        # Each look takes time from the processor of Windows.
        time.sleep(0.02 if stored else 0.5)
    off = agent["clock_off_ms"]
    assert off is not None and abs(off) < 1000, f"the clock of Windows is {off} ms off, it was read {state['clock_reads']} times"
    windows = [one["app"] for one in guest.call("/desktop")["windows"] if one.get("open", True)]
    assert "guest" not in windows, "the desktop shows the screen of Windows"
    say(f"first picture of the program {now:.2f} s after the click, the stored Windows was there after {stored:.2f} s, "
        f"first entry after {state['start_us'] / 1000:.0f} ms, {state['memory_copied_mib']} MiB of memory in {state['memory_copies']} copies, the clock is {off} ms off")
    say("steps after the click: " + ", ".join(f"{step} {at:.2f} s" for step, at in steps.items()))
    # These lines hold numbers and no names. The newest record belongs to this start.
    lines = [line.split("[start] ", 1)[1] for line in guest.fetch("/logs").decode(errors="replace").splitlines() if "[start] " in line]
    first = max((nr for nr, line in enumerate(lines) if line.startswith("first picture after ")), default=0)
    record = lines[first:]
    for line in record:
        say(f"  {line}")
    kinds = [line[:20] for line in record]
    # Only a processor with a count of its cycles has the fourth line.
    assert kinds[:3] == ["first picture after ", "work of CranOS for t", "no processor worked "], f"record of the start: {kinds}"
    assert kinds[3:] in ([], ["the processors worke"]), f"record of the start: {kinds}"
    inside = int(record[0].split()[3])
    assert "told the system -" not in record[0] and now * 1000 - 1000 < inside < now * 1000 + 50, f"{inside} ms in the record, {now:.2f} s here"
    if state["elapsed_ms"]:
        rests = state["yield_wait_us"] / 10 / state["elapsed_ms"]
        say(f"the processor of Windows worked {100 - rests:.0f} % of {state['elapsed_ms'] / 1000:.1f} s, "
            f"{state['nvme_read_us'] / 1e6:.2f} s of it for {state['nvme_reads']} reads of the disk")
        if doorbells := state.get("nvme_doorbells"):
            say(f"{state['nvme_image_bytes'] >> 20} MiB came from the image, a program read {state['nvme_image_bytes_again'] >> 20} MiB "
                f"of them before, {state['nvme_requests'] / doorbells:.1f} open requests at a doorbell, at most {state['nvme_requests_most']}")
    return state | {"picture_s": now}


def stored(guest: Guest, more: str = "") -> dict:
    return guest.call("/vm/uefi/stored" + more)


def close_window(guest: Guest) -> None:
    def focused() -> list[bool]:
        return [window["focused"] for window in guest.call("/vm/window").get("v2_windows", [])]

    # A key goes to the window with the focus. The desktop gives it the focus in the next picture.
    end = time.monotonic() + 10
    while not any(focused()):
        assert time.monotonic() < end, "the window of the program has no focus"
        time.sleep(0.02)
    # Windows can lose a key that comes right after the first picture (point 124 of #415). A person
    # presses it again.
    for lost in range(4):
        before = guest.call("/vm/uefi/status")["win_agent"]["events_sent"]
        guest.call("/input", {"type": "key", "code": "F4", "alt": True})
        end = time.monotonic() + 8
        while (agent := guest.call("/vm/uefi/status")["win_agent"])["mapped_windows"] and time.monotonic() < end:
            time.sleep(0.2)
        if not agent["mapped_windows"]:
            return
        say(f"Alt+F4 number {lost + 1} was lost, Windows got {agent['events_sent'] - before} events, focus: {focused()}")
    raise AssertionError("the program did not close")


def close_program(guest: Guest) -> None:
    close_window(guest)
    wait_ended(guest, 120)


def prepares(state: dict) -> bool:
    return state["running"] and state["started_from"] == "firmware" and state["nvme_reads"] > 2000


def wait_second(guest: Guest, seconds: int, done) -> None:
    """Waits for CranOS. It prepares Windows again without a click, and the early copy stays usable."""
    begin, told = time.monotonic(), 0.0
    while not done(state := guest.call("/vm/uefi/status")):
        now = time.monotonic() - begin
        assert state["windows"] == "ready", state["windows"]
        assert now < seconds, f"the second preparation did not come so far: {state['shutdown_reason']!r}"
        if now - told > 30:
            told = now
            say(f"{now:6.1f} s running={state['running']} from={state['started_from']} phase={state['win_agent']['phase']} "
                f"halts={state['hlt_count']} reads={state['nvme_reads']}")
        time.sleep(1)


def with_early_click(guest: Guest, disk: int, seconds: int) -> None:
    """A person clicks before Windows is ready. The first copy is early. CranOS replaces it when no program is
    open. A click ends this work once, and the program opens from the early copy."""
    early = click(guest, disk, seconds)["picture_s"]
    assert stored(guest)["quiet"] is False, "the first copy is not early"
    close_program(guest)
    wait_second(guest, 120, prepares)
    again = click(guest, disk, 90)["picture_s"]
    assert stored(guest)["quiet"] is False and stored(guest)["starts"] == 2, stored(guest)
    say(f"a click in the second preparation: the program opened from the early copy after {again:.2f} s")
    close_program(guest)
    wait_second(guest, 1700, lambda state: stored(guest)["quiet"])
    before, times, copies = stored(guest, "?hash=1")["hash"], [], []
    for seconds in (0, 30):
        known = stored(guest)["start_pages"]
        first = click(guest, disk, 90)
        times.append(first["picture_s"])
        copies.append(first["memory_copies"])
        time.sleep(seconds)
        state = guest.call("/vm/uefi/status")
        say(f"{known} known pages, {seconds} s later the container has {state['memory_copied_mib']} MiB of its own in {state['memory_copies']} copies")
        close_program(guest)
    # 30 s after the first picture Windows changed about 450 MiB. With whole pieces of 2 MiB the container had 3800 MiB.
    # The first container of the quiet copy tells the pages that each container changes, so the second one stops less.
    assert known > 10000, "CranOS did not learn the pages from the first container"
    assert copies[1] < copies[0] / 3, "the known pages save no stops"
    assert state["memory_copied_mib"] < 1000, "a container copies much more than it changes"
    assert stored(guest, "?hash=1")["hash"] == before, "a container changed the stored copy"
    say(f"first picture from the early copy {again:.2f} s, from the quiet copy {times[0]:.2f} s and {times[1]:.2f} s, first click {early:.0f} s")
    assert max(times) < again / 2, "the quiet copy is not faster"
    time.sleep(40)
    assert not guest.call("/vm/uefi/status")["running"], "CranOS prepares Windows again after a quiet copy"


def places(err: Exception) -> str:
    return " ".join(f"{Path(at.filename).name}:{at.lineno}" for at in traceback.extract_tb(err.__traceback__))


@contextlib.contextmanager
def without_text():
    """An error of the desktop can hold the title of a window. Only its place leaves the test."""
    try:
        yield
    except AssertionError as err:
        raise AssertionError(f"at {places(err)}") from None


def first_password(guest: Guest, person: Person, log: Path) -> None:
    """The person sets a password. The copy with the key of the firmware goes away, and a new one comes."""
    before, begin = len(log.read_text(errors="replace")), time.monotonic()
    with without_text():
        set_password(person)
    say(f"the password is set after {time.monotonic() - begin:.0f} s")
    at = before
    for text in "no old memory of a program without copies is on the disk", "persisted 'base:@windows'":
        begin = time.monotonic()
        while (found := log.read_text(errors="replace").find(text, at)) < 0:
            assert time.monotonic() - begin < 300, f"the log has no line with {text!r}"
            time.sleep(0.5)
        at = found
        say(f"{text!r} after {time.monotonic() - begin:.0f} s")
    assert stored(guest)["disk"] == "saved", stored(guest)["disk"]


def before_password(guest: Guest, person: Person, disk: int) -> None:
    """The computer is locked. No Windows starts, and a click gets the reason. Then the person types the password."""
    def nothing_runs() -> None:
        state = guest.call("/vm/uefi/status")
        assert not state["running"] and state["windows"] == "nothing", f"{state['running']} {state['windows']!r}"

    # Without a password CranOS prepares Windows 20 seconds after its start.
    end = time.monotonic() + 40
    while time.monotonic() < end:
        nothing_runs()
        time.sleep(1)
    reply = guest.call("/vm/uefi/launch_app", {
        "exe": PROGRAM, "label": "Editor", "disk": f"disk:{disk}", "network": "agent"})
    assert reply.get("ok"), reply
    for _ in range(10):
        time.sleep(1)
        nothing_runs()
    with without_text():
        person.shows_only_the_lock()
        person.type(PASSWORD + "\n")
        person.opened()
        person.press(tag="bar:notices")
        end = time.monotonic() + 5
        while not any(NEEDS_PASSWORD in c["label"] for c in person.controls()):
            assert time.monotonic() < end, "no message"
            time.sleep(0.1)
        person.press(tag="bar:notices")
    say("no Windows started before the password, and the click before it got the reason")


def before_power_off(guest: Guest, disk: int, seconds: int, password) -> None:
    """Prepares Windows and waits until the quiet copy is on the disk."""
    click(guest, disk, seconds)
    close_program(guest)
    if not stored(guest)["quiet"]:
        wait_second(guest, 1700, lambda state: stored(guest)["quiet"])
    begin = time.monotonic()
    while (copy := stored(guest))["disk"] != "saved":
        assert time.monotonic() - begin < 300, f"the copy does not reach the disk: {copy['disk']}"
        time.sleep(0.5)
    say(f"the copy is on the disk {time.monotonic() - begin:.0f} s later, it has {copy['ram_bytes'] >> 20} MiB of memory "
        f"and {copy['disk_bytes'] >> 20} MiB of disk blocks")
    if password:
        password()
    click(guest, disk, 90)
    close_program(guest)
    power_off(guest)


def power_off(guest: Guest) -> None:
    guest.call("/poweroff", {})
    end = time.monotonic() + 90
    with contextlib.suppress(OSError):
        while time.monotonic() < end:
            guest.call("/health")
            time.sleep(0.5)
    assert time.monotonic() < end, "CranOS does not turn the computer off"


def after_power_off(guest: Guest, disk: int, password) -> None:
    """The first click comes at once. It must not wait for a start of Windows."""
    assert not stored(guest)["present"], "the RAM has a copy after a power-off"
    if password:
        password()
    first = click(guest, disk, 90)["picture_s"]
    close_program(guest)
    second = click(guest, disk, 90)["picture_s"]
    close_program(guest)
    say(f"first picture {first:.2f} s after the first click of this power-on, {second:.2f} s after the second click")


def processors(guest: Guest) -> dict:
    return guest.call("/vm/uefi/status")["processors"]


def quiet_copy_with_one(guest: Guest, disk: int, seconds: int) -> None:
    guest.call("/config", {"windows_processors": 1})
    click(guest, disk, seconds)
    close_program(guest)
    if not stored(guest)["quiet"]:
        wait_second(guest, 1700, lambda state: stored(guest)["quiet"])
    assert stored(guest)["processors"] == 1, stored(guest)


def opens_with(guest: Guest, disk: int, count: int) -> float:
    """A click opens the program from the stored copy, and the container has the processors of this copy."""
    picture = click(guest, disk, 90)["picture_s"]
    found = processors(guest)
    assert (found["count"], found["stored"]) == (count, count), found
    close_program(guest)
    return picture


def rests(guest: Guest, seconds: int, what: str) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        assert not guest.call("/vm/uefi/status")["running"], f"CranOS prepares Windows {what}"
        time.sleep(1)


def last_state_of_disk(guest: Guest) -> str:
    """CranOS wrote the copy or gave up."""
    begin = since = time.monotonic()
    while (now := time.monotonic()) - since < 20:
        assert now - begin < 300, "the save does not end"
        if stored(guest)["disk"] == "saving":
            since = now
        time.sleep(0.5)
    return stored(guest)["disk"]


def with_another_number(guest: Guest, disk: int, seconds: int) -> None:
    """The stored Windows has one processor, and the person chooses two. The old copy opens programs until the new one is
    complete. A click ends the preparation, and so does another choice."""
    quiet_copy_with_one(guest, disk, seconds)
    assert last_state_of_disk(guest) == "saved", "the copy with one processor is not on the disk"
    before, two = stored(guest, "?hash=1")["hash"], lambda state: prepares(state) and state["processors"]["count"] == 2
    guest.call("/config", {"windows_processors": 2})
    wait_second(guest, 120, two)
    picture = opens_with(guest, disk, 1)
    say(f"a click in the preparation: the program opened from the old copy after {picture:.2f} s, the preparation ended: {processors(guest)['preparation']!r}")
    wait_second(guest, 120, two)
    guest.call("/config", {"windows_processors": 1})
    wait_second(guest, 30, lambda state: not state["running"])
    rests(guest, 40, "again after the person took the choice back")
    copy, number = stored(guest, "?hash=1"), processors(guest)
    assert copy["hash"] == before and copy["quiet"] and copy["disk"] == "saved", copy
    assert (number["stored"], number["setting"], number["next"]) == (1, 1, 1), number
    say("two preparations did not end, and the copy with one processor is the same in the RAM and on the disk")
    guest.call("/config", {"windows_processors": 2})
    begin = time.monotonic()
    wait_second(guest, 1700, lambda state: state["processors"]["stored"] == 2)
    copy = stored(guest)
    assert copy["quiet"], copy
    say(f"the copy with two processors is there after {time.monotonic() - begin:.0f} s: {processors(guest)['preparation']!r}")
    assert last_state_of_disk(guest) == "saved", "the new copy is not on the disk"
    say(f"first picture from the copy with two processors after {opens_with(guest, disk, 2):.2f} s")
    rests(guest, 40, "again after a complete copy")
    power_off(guest)


def after_another_number(guest: Guest, disk: int) -> None:
    say(f"first picture after the power-off {opens_with(guest, disk, 2):.2f} s, the copy has two processors")
    assert processors(guest)["setting"] == 2, "the choice is lost"
    rests(guest, 60, "again after a power-off")


def without_the_other_number(guest: Guest, disk: int, seconds: int, cpus: int) -> None:
    """The person chooses two processors, and this computer cannot prepare such a Windows. The old copy goes on."""
    has_cores = cpus > 4
    if has_cores:
        guest.call("/config", {"windows_processors": 1})
        click(guest, disk, seconds)
        close_program(guest)
    else:
        quiet_copy_with_one(guest, disk, seconds)
    guest.call("/config", {"windows_processors": 2})
    if has_cores:
        wait_second(guest, 700, lambda state: "memory" in state["processors"]["preparation"])
    else:
        rests(guest, 60, "for two processors on a computer with too few cores")
        opens_with(guest, disk, 1)
        rests(guest, 40, "for two processors on a computer with too few cores")
    found = processors(guest)
    assert (found["stored"], found["setting"], found["next"]) == (1, 2, 2 if has_cores else 1), found
    assert bool(found["too_few_cores"]) != has_cores, found
    say(f"the preparation ended: {found['preparation']!r}, too few cores: {found['too_few_cores']!r}")
    say(f"the program opened from the old copy after {opens_with(guest, disk, 1):.2f} s")


def shows_its_edge(desktop: Desktop, host: int) -> None:
    """Windows gives a window an invisible strip that is black in a picture. A light window shows none of it."""
    bmp = desktop.screen("edge", settle=0)
    view = desktop.control(window_id=host, tag="guest:view")
    start, (width, height) = struct.unpack_from("<I", bmp, 10)[0], struct.unpack_from("<ii", bmp, 18)
    line = (width * 3 + 3) & ~3
    left, top, right, low = (round(view[a] + part) for a, part in (("x", 3), ("y", 3), ("x", view["w"] - 4), ("y", view["h"] - 4)))
    middle = [left + (right - left) * n // 20 for n in range(3, 18)], [top + (low - top) * n // 20 for n in range(3, 18)]
    for name, points in (("left", [(left, y) for y in middle[1]]), ("right", [(right, y) for y in middle[1]]),
                         ("lower", [(x, low) for x in middle[0]])):
        rows = [start + line * (height - 1 - y if height > 0 else y) + 3 * x for x, y in points]
        black = sum(max(bmp[at:at + 3]) < 8 for at in rows)
        assert black < len(rows) // 2, f"the {name} edge of the window is black"


def with_programs(guest: Guest, disk: int, seconds: int) -> None:
    """A person opens a program three times. Windows starts only once and nobody sees its screen. The program
    has the look of the desktop at its start and after each change."""
    desktop = Desktop(CranosClient("127.0.0.1", guest.port), None)
    for wanted in (("dark", "light"), ("dark",), ("light", "dark")):
        look(desktop, wanted[0])
        click(guest, disk, seconds)
        time.sleep(5)
        [host] = windows(desktop)
        becomes(desktop, host, "the Windows program", wanted[0], seconds=1)
        for other in wanted[1:]:
            look(desktop, other)
            began = time.monotonic()
            becomes(desktop, host, "the Windows program", other)
            say(f"the open Windows program is {other} {time.monotonic() - began:.1f} s after the desktop")
            if other == "light":
                shows_its_edge(desktop, host)
        close_window(guest)
        begin = time.monotonic()
        state = wait_ended(guest, 120)
        say(f"the container ended {time.monotonic() - begin:.0f} s after its last window: {state['shutdown_reason']!r}, "
            f"windows={state['windows']}")
        assert state["windows"] == "ready", state["windows"]


def beside_linux(guest: Guest, port: int, disk: int, seconds: int) -> None:
    """After an early click CranOS prepares Windows again, and nobody waits for it. A person opens a Linux program
    again and again in this time. The preparation stands still until the program has a window. The program is a
    temporary one, so each start is new."""
    desktop = Desktop(CranosClient("127.0.0.1", port), None)
    click(guest, disk, seconds)
    close_program(guest)
    wait_second(guest, 120, prepares)
    end = time.monotonic() + 120
    while checkpoint(desktop) is None:
        assert time.monotonic() < end, "CranOS did not prepare Linux"
        time.sleep(1)

    def open_linux() -> tuple[float, int, int]:
        """The time to the first picture, and the halts and the requests of Windows in this time."""
        before, begin = guest.call("/vm/uefi/status"), time.monotonic()
        surface = start_entry(desktop, 0)
        picture = wait_visible_app(desktop, surface, COLORS[0], "program", t0=begin, max_rtt_ms=5000, timeout_s=90)[1]
        after = guest.call("/vm/uefi/status")
        desktop.post("/desktop", dict(action="close", app="guest", surface_id=surface))
        end = time.monotonic() + 30
        while surface in surfaces(desktop.get("/vm/window")):
            assert time.monotonic() < end, "the program did not close"
            time.sleep(0.1)
        return picture / 1000, after["exits"] - before["exits"], after["nvme_reads"] - before["nvme_reads"]

    guest.call("/desktop/pause")
    times, begin = [], time.monotonic()
    while not stored(guest)["quiet"]:
        assert time.monotonic() - begin < seconds, "Windows was not ready"
        state = guest.call("/vm/uefi/status")
        if len(times) < 8 and prepares(state):
            assert state["in_pool"], "Windows takes the time of the desktop"
            times.append(open_linux())
            say(f"{time.monotonic() - begin:6.1f} s first picture after {times[-1][0]:.2f} s, Windows had {times[-1][1]} exits and {times[-1][2]} reads")
        time.sleep(8)
    state = guest.call("/vm/uefi/status")
    say(f"Windows ready after {time.monotonic() - begin:.0f} s: windows={state['windows']} end={state['shutdown_reason']!r} copy={stored(guest)}")
    assert len(times) >= 4, "Windows was ready too early for this test"
    say(f"the desktop with Windows: {guest.call('/desktop/pause')}")
    alone = [open_linux()[0] for _ in range(4)]
    say(f"the desktop without Windows: {guest.call('/desktop/pause')}")
    during = sorted(one[0] for one in times)[len(times) // 2]
    say(f"first picture during the preparation {during:.2f} s, longest {max(times)[0]:.2f} s, without it {sorted(alone)[2]:.2f} s, longest {max(alone):.2f} s")
    # Windows on the core of the desktop made this time twice as long.
    assert during < 1.5 * sorted(alone)[2] + 0.03, "the preparation of Windows makes a program slow"


def with_desktop(guest: Guest, disk: int, network: str, seconds: int) -> None:
    def found(state: dict) -> bool:
        if state["nvme_reads"] < 2000:
            return False
        ready, seen = has_desktop(guest)
        say(f"         Ctrl+Esc: {seen}")
        return ready

    start(guest, disk, network, False)
    ready = watch(guest, seconds, found)
    say(f"desktop after {ready:.0f} s")
    end = time.monotonic() + 60
    watch(guest, seconds + 120, lambda state: time.monotonic() > end)


def exercise(port: int, args: argparse.Namespace, tmp: Path, qmp: Path, again: bool) -> None:
    guest, heads = Guest(port), tmp / "heads.pcap"
    person = Person(CranosClient("127.0.0.1", port), None, qmp)
    guest.call("/config", {"time_zone": "UTC"})
    disk = max(guest.call("/config")["disks"], key=lambda one: one["size_mib"])["disk"]
    others = len(packets_of_guest(heads))
    try:
        if args.linux:
            beside_linux(guest, port, disk, args.seconds)
        elif args.two and args.power_off:
            if again:
                after_another_number(guest, disk)
            else:
                with_another_number(guest, disk, args.seconds)
        elif args.two:
            without_the_other_number(guest, disk, args.seconds, args.cpus)
        elif args.power_off:
            if again:
                after_power_off(guest, disk, args.password and (lambda: before_password(guest, person, disk)))
            else:
                before_power_off(guest, disk, args.seconds,
                                 args.password and (lambda: first_password(guest, person, tmp / "serial.log")))
        elif args.programs:
            (with_early_click if args.early else with_programs)(guest, disk, args.seconds)
        elif args.container:
            in_container(guest, disk, args.seconds, args.quiet)
        else:
            with_desktop(guest, disk, args.network, args.seconds)
    finally:
        with contextlib.suppress(OSError):
            guest.call("/vm/uefi/stop", {})
        say(f"{len(packets_of_guest(heads)) - others} packets of the guest left CranOS")
        if args.network == "none":
            # This guest has no card, so the packets come from CranOS. Their kind shows the part that sends.
            for head in packets_of_guest(heads)[others:]:
                say(f"packet kind={head[12:14].hex()} protocol={head[23]} ports={head[34:38].hex()}")
    assert len(packets_of_guest(heads)) == others, "a packet of the guest left CranOS"


def panic(log: Path) -> list[str]:
    """The place in the source of CranOS and the reason, when CranOS ended by a fault."""
    lines = log.read_text(errors="replace").splitlines() if log.exists() else []
    at = next((i for i, line in enumerate(lines) if "CRANOS RUST PANIC" in line), len(lines))
    return lines[at:at + 4]


def build_linux(tmp: Path, args: argparse.Namespace) -> None:
    """A computer with one small Linux program and the place for the stored Linux."""
    build_initrd(tmp / "CRANOSBL.CPO")
    build_storage_initrd(tmp / "STORAGE.CPO")
    (tmp / "LINUX.CFG").write_text("first first+vcpus=6 Calculator\n")
    build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG,
                extra_esp_files=[(name, str(tmp / name)) for name in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])
    store = tmp / "snapshots.img"
    with store.open("wb") as out:
        for _ in range(1024):
            out.write(b"\1" * (1 << 20))
    firmware = tmp / "OVMF.fd"
    firmware.write_bytes(args.ovmf.read_bytes())
    build_multi_image_disk([make_program(tmp, "first"), store, firmware], tmp / "data.img", tmp / "root", args.linux, args.linux)


def run(args: argparse.Namespace) -> None:
    # A stopped test removes its folder too.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    # The folder has the log of CranOS, so it is in the RAM and goes away with the test.
    with tempfile.TemporaryDirectory(prefix="cranos-windows-", dir=RAM) as folder:
        tmp = Path(folder)
        esp, data = tmp / "esp.img", tmp / "data.img"
        try:
            if args.linux:
                build_linux(tmp, args)
            else:
                build_image(str(args.efi), str(esp), None, net_cfg=NET_CFG, token=os.environ.get("CRANOS_TOKEN"))
                files = {"cranos_root/cranos/OVMF.fd": args.ovmf}
                if args.power_off:
                    files["cranos_root/cranos/snapshots.img"] = store = tmp / "store.img"
                    with open(store, "wb") as file:
                        for _ in range(args.store):
                            file.write(b"\1" * (1 << 20))
                build_ext4_with_files(data, files)
                (tmp / "store.img").unlink(missing_ok=True)
            for again in (False, True)[:1 + args.power_off]:
                qmp = tmp / f"keys-{again}.qmp"
                # Windows then does the work of the hours that it missed (point 102 of #415).
                clock = datetime.now(timezone.utc) + timedelta(hours=args.hours_later * again)
                probe(tmp, esp, model_disk=data, memory_mib=args.memory, cpus=args.cpus, keep_variables=True,
                      exercise=lambda port: exercise(port, args, tmp, qmp, again),
                      extra_devices=[*dump_device(tmp / "heads.pcap"), "-qmp", f"unix:{qmp},server=on,wait=off",
                                     "-drive", f"file={args.disk},format=raw,readonly=on,if=none,id=windows",
                                     "-device", "nvme,drive=windows,serial=WINDOWS",
                                     "-rtc", f"base={clock:%Y-%m-%dT%H:%M:%S}"])
                for line in (tmp / "serial.log").read_text(errors="replace").splitlines():
                    # These lines have numbers and no text of the guest.
                    if line.startswith(("[vm-snapshot-store]", "[store-key]")):
                        say(line)
                if args.two and args.power_off and not again:
                    case = "stays until the new one is complete" if args.store >= ROOM_FOR_TWO else "left first"
                    log = (tmp / "serial.log").read_text(errors="replace")
                    assert f"the older copy of 'base:@windows' {case}" in log, f"the log does not say that the older copy {case}"
                    saved = re.findall(r"persisted 'base:@windows' .*vcpus=(\d)", log)
                    assert saved == ["1", "2"], f"CranOS saved copies with {saved} processors"
                if args.two and args.cpus < 5:
                    few = f"[windows-base] this computer has {args.cpus - 1} cores for containers, so Windows gets one processor and not 2"
                    assert few in (tmp / "serial.log").read_text(errors="replace"), "the log does not name the number of cores"
        except AssertionError as err:
            say(f"FAIL {err}")
            raise
        except Exception as err:
            # Another error can hold a text of the guest.
            say(f"FAIL {type(err).__name__} at {places(err)}")
            for line in panic(tmp / "serial.log"):
                say(line)
            raise
    say("PASS")


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--efi", required=True, type=Path)
    args.add_argument("--ovmf", type=Path, default=Path("/cranos/OVMF.fd"))
    args.add_argument("--disk", required=True, type=Path, help="a disk image with an installed Windows")
    args.add_argument("--network", choices=("none", "agent"), default="none")
    args.add_argument("--container", action="store_true", help="open the agent and not the desktop")
    args.add_argument("--programs", action="store_true", help="open a program like a person does")
    args.add_argument("--early", action="store_true", help="with --programs: click before Windows is ready, and wait for the better copy")
    args.add_argument("--two", action="store_true", help="choose two processors for a stored Windows with one. With --power-off CranOS "
                      "prepares the new copy. With --programs it cannot do it, because of --cpus 4 or --memory 9984")
    args.add_argument("--linux", type=Path, metavar="KERNEL", help="open a Linux program while CranOS prepares Windows")
    args.add_argument("--power-off", action="store_true", help="open a program, turn the computer off and open it again")
    args.add_argument("--hours-later", type=float, default=0, help="with --power-off: the time between the power-off and the next start")
    args.add_argument("--password", action="store_true", help="with --power-off: set a password, so the next start is locked")
    args.add_argument("--store", type=int, default=4096, help="with --power-off: the size of the store on the disk in MiB")
    args.add_argument("--memory", type=int, default=20480, help="the memory of the emulator in MiB")
    args.add_argument("--cpus", type=int, help="the cores of the emulator. With one core the desktop core runs Windows")
    args.add_argument("--seconds", type=int, default=1500)
    args.add_argument("--quiet", type=int, default=60, help="how many seconds a started Windows gets to finish its work")
    args = args.parse_args()
    args.cpus = args.cpus or (8 if args.linux or args.two else 4)
    if os.environ.get(MARK):
        return run(args)
    if args.password:
        # A locked computer without a token answers nobody.
        os.environ["CRANOS_TOKEN"] = secrets.token_hex(16)
    # The log of CranOS can hold the title of a window, so only the lines of `say` leave this process.
    lines = subprocess.Popen([sys.executable, "-u", "-B", *sys.argv], env={**os.environ, MARK: "1"},
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    signal.signal(signal.SIGTERM, lambda *_: lines.terminate())
    for line in lines.stdout:
        if line.startswith(f"{MARK} "):
            print(line[len(MARK) + 1:], end="", flush=True)
    sys.exit(lines.wait())


if __name__ == "__main__":
    main()
