#!/usr/bin/env python3
"""Set a password on the lock screen, lock the desktop, start the computer again and leave it unused.

QEMU presses the keys, because the lock screen takes no key from the network. No program needs KVM
here."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import secrets
import struct
import tempfile
import time
from urllib.error import HTTPError
import zlib

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from make_usb_image import build_image
from test_driver_boot import qmp_exec, qmp_send_events
from test_rust_app import Desktop
from test_shell_boot import turns_off
from test_task_boot import probe

KEYS = {" ": "spc", "\n": "ret", "\x1b": "esc", "\b": "backspace", "-": "minus"}
PASSWORD = "Open sesame-1"


def key_file(password, rounds=1000):
    """The password file of a computer. The format is a contract with every later version."""
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, rounds)
    body = b"CRNLOCK1" + struct.pack("<I", rounds) + salt + digest
    return body + struct.pack("<I", zlib.crc32(body))


def settings(text):
    return b"CRNCFG01" + struct.pack("<I", zlib.crc32(text.encode())) + text.encode()


class Person(Desktop):
    """A person at the keyboard and the mouse of the computer."""

    def __init__(self, client, capture, qmp):
        super().__init__(client, capture)
        self.qmp = qmp

    def chord(self, *names):
        qmp_exec(self.qmp, "send-key", {"keys": [{"type": "qcode", "data": name} for name in names], "hold-time": 30})
        time.sleep(0.08)

    def type(self, text):
        for letter in text:
            name = KEYS.get(letter, letter.lower())
            self.chord(*(["shift", name] if letter.isupper() else [name]))

    def point(self, **want):
        """Click with the USB mouse. It starts at the top left corner, because it knows only steps."""
        x, y = self.center(self.control(clickable=True, **want))
        for dx, dy in (-5000, -5000), (int(x), int(y)):
            qmp_send_events(self.qmp, [{"type": "rel", "data": {"axis": axis, "value": value}}
                                       for axis, value in (("x", dx), ("y", dy))])
            time.sleep(2)
        for down in True, False:
            qmp_send_events(self.qmp, [{"type": "btn", "data": {"button": "left", "down": down}}])
            time.sleep(0.1)

    def says(self, tag, text):
        end = time.monotonic() + 15
        while not any(text in c["label"] for c in self.controls(tag=tag)):
            assert time.monotonic() < end, (text, self.controls())
            time.sleep(0.1)

    def shows_only_the_lock(self):
        found = self.controls()
        assert found and all(c["tag"].startswith("lock:") or not c["clickable"] for c in found), found
        return found

    def asks_for_city(self):
        return any("Choose your city" in c["label"] for c in self.controls())

    def opened(self, seconds=15):
        end = time.monotonic() + seconds
        while not self.controls(tag="dock:launcher"):
            assert time.monotonic() < end, self.controls()
            time.sleep(0.1)


def change_password(d, old, new):
    """An empty `new` removes the password."""
    d.post("/desktop", dict(action="open", app="triage"))
    d.press(tag="settings:lock")
    d.control(tag="lock:change")
    d.screen("lock-page")
    d.press(tag="lock:change" if new else "lock:remove")
    for text in [old, new, new, new] if new else [old]:
        d.type(text + "\n")
        time.sleep(1)
    d.opened()
    d.control(tag="lock:change" if new else "lock:set")


def set_password(d):
    d.press(tag="bar:system")
    # Without a password this opens the page in the settings.
    d.press(tag="menu:lock")
    d.press(tag="lock:set")
    d.says("lock:title", "Choose a password")
    d.shows_only_the_lock()
    status, answer = d.client.post_json("/input", dict(type="text", text="remote"))
    assert status == 400 and "only from this computer" in answer, (status, answer)
    assert not d.controls(tag="lock:password", label="••••••")
    d.type("one\n")
    d.says("lock:title", "again")
    d.type("two\n")
    d.says("lock:message", "different")
    for title in "again", "Unlock with the new password":
        d.type(PASSWORD + "\n")
        d.says("lock:title", title)
    d.screen("lock-set")
    d.type("wrong\n")
    d.says("lock:message", "not the new password")
    d.type(PASSWORD + "\n")
    d.opened()
    d.control(tag="lock:change")
    print("PASS a password needs two equal entries and one check at this computer", flush=True)


def number_at_the_bell(d):
    bell = d.control(tag="bar:notices")
    inside = lambda c: bell["x"] <= c["x"] < bell["x"] + bell["w"] and bell["y"] <= c["y"] < bell["y"] + bell["h"]
    return [c["label"] for c in d.controls() if inside(c) and c["label"].isdigit()]


def lock_and_open(d):
    # The bell also counts the question for the city until somebody opens the list.
    for shown in True, False:
        d.press(tag="bar:notices")
        end = time.monotonic() + 5
        while bool(d.controls(window="__notices")) != shown:
            assert time.monotonic() < end, d.controls()
            time.sleep(0.1)
    before = d.controls(tag="lock:change")
    d.chord("meta_l", "l")
    d.control(tag="lock:password")
    d.shows_only_the_lock()
    d.screen("locked")
    d.type("\x1b" + PASSWORD.lower() + "\n")
    d.says("lock:message", "Wrong password.")
    d.type(PASSWORD + "x\b\n")
    d.opened()
    # The window is at its old place.
    assert d.controls(tag="lock:change") == before
    for name in "LOCK.KEY", "LOCK.BAK", "LOCKTRY.DAT", "STORE.KEY", "STORE.BAK":
        for path in f"/esp/read?path=/esp/EFI/cranos/{name}", f"/fs?path=/esp/EFI/cranos/{name}":
            try:
                text = d.client.get(path)[0]
            except HTTPError:
                continue
            assert b"CRN" not in text and b"CRANKEY" not in text, (path, text)
    # A message of the desktop stays behind the lock screen. It can hold private text.
    message = dict(action="snap", app="system", zone="left")
    d.post("/desktop", message)
    end = time.monotonic() + 3
    while not d.controls(window="__toast", label="System Settings: Left Half"):
        assert time.monotonic() < end, "the desktop shows no message"
        time.sleep(0.1)
    assert number_at_the_bell(d) == [], "the bell counts a message that was on the desktop"
    d.chord("meta_l", "l")
    d.control(tag="lock:password")
    d.post("/desktop", message)
    time.sleep(1)
    found = d.shows_only_the_lock()
    assert not any("System Settings" in c["label"] for c in found), found
    d.screen("locked-message")
    d.type(PASSWORD + "\n")
    d.opened()
    # The bell counts the message that nobody saw.
    assert number_at_the_bell(d) == ["1"]
    d.chord("meta_l", "l")
    d.control(tag="lock:password")
    print("PASS the desktop locks and opens with all its windows", flush=True)


def guess(d):
    """The computer starts locked. A person tries passwords."""
    d.shows_only_the_lock()
    time.sleep(3)
    assert not d.asks_for_city(), "a question shows behind the lock screen"
    for _ in range(5):
        d.type("guess\n")
        d.says("lock:message", "Wrong password.")
        time.sleep(0.5)
    d.says("lock:message", "Try again in")
    d.screen("lock-wait")
    print("PASS the computer starts locked and waits after five wrong passwords", flush=True)


def open_after_wait(d, log):
    d.says("lock:message", "Try again in")
    d.type(PASSWORD + "\n")
    time.sleep(1)
    d.shows_only_the_lock()
    end = time.monotonic() + 45
    while any("Try again" in c["label"] for c in d.controls(tag="lock:message")):
        assert time.monotonic() < end
        time.sleep(0.5)
    # The typed letters stay in the field during the wait.
    assert not d.asks_for_city(), "a question shows behind the lock screen"
    d.get("/desktop/pause")
    d.type("\n")
    d.opened()
    print("PASS a new start gives no new attempt", flush=True)
    # This computer has one processor, so the desktop core also calculates the key for the saved memory.
    end = time.monotonic() + 60
    while not (made := re.findall(r"the password gave a key after (\d+) ms", log.read_text(errors="replace"))):
        assert time.monotonic() < end, "the password gave no key for the saved memory"
        time.sleep(0.2)
    pause = d.get("/desktop/pause")["longest_us"] / 1000
    assert pause < 100, f"the desktop stood still for {pause:.0f} ms"
    print(f"PASS one processor makes the key in {made[0]} ms, longest pause {pause:.1f} ms", flush=True)
    end = time.monotonic() + 5
    while not d.asks_for_city():
        assert time.monotonic() < end, "nothing asks for the city"
        time.sleep(0.1)
    d.screen("lock-question")
    print("PASS the question for the city waits for the open desktop", flush=True)
    d.press(tag="bar:system")
    d.press(tag="menu:lock")
    d.control(tag="lock:password")
    turns_off(d.client, log, lambda: d.point(tag="lock:shutdown"))
    print("PASS the lock screen turns the computer off", flush=True)


def without_token(d):
    """Nobody has a token for this computer, so the lock closes the network too."""
    assert json.loads(d.client.get("/health")[0])["status"] == "ok"
    status, answer = d.client.post_json("/input", dict(type="key", code="Enter"))
    assert status == 423 and "locked" in answer, (status, answer)
    for path in "/screen.bmp", "/desktop", "/desktop/controls", "/logs", "/fs?path=/esp":
        try:
            answer = d.client.get(path)[0]
        except HTTPError as error:
            assert error.code == 423, (path, error)
        else:
            raise AssertionError((path, answer[:200]))
    d.type(PASSWORD + "\n")
    end = time.monotonic() + 15
    while d.client.post_json("/input", dict(type="mouse", x=5, y=5))[0] == 423:
        assert time.monotonic() < end, "the password of the file does not open the desktop"
        time.sleep(0.2)
    d.opened()
    print("PASS a locked computer without a token answers nobody", flush=True)


def without_a_count(d, disk):
    """The disk takes no write. The right password opens the desktop after a wait."""
    disk.fail.add("write")
    refused = disk.count["write"]
    d.type(PASSWORD + "\n")
    began = time.monotonic()
    d.says("lock:message", "CranOS cannot save the number of attempts. Each attempt takes 30 seconds.")
    assert disk.count["write"] > refused, "no write reached the disk"
    d.screen("lock-unsaved")
    while time.monotonic() - began < 20:
        d.shows_only_the_lock()
        time.sleep(1)
    d.opened(120)
    print(f"PASS a disk that takes no write opens after {time.monotonic() - began:.0f} s", flush=True)


def damaged(d):
    d.says("lock:title", "This computer is locked")
    found = d.shows_only_the_lock()
    assert any("EFI/cranos/LOCK.KEY" in c["label"] for c in found), found
    assert not d.controls(tag="lock:password")
    d.screen("lock-damaged")
    print("PASS a damaged password file keeps the computer locked and names the way out", flush=True)


def unused(d):
    """The display turns off after one minute without a key. The desktop locks then."""
    d.type(PASSWORD + "\n")
    d.opened()
    began = time.monotonic()
    while not d.controls(tag="display:off"):
        assert time.monotonic() - began < 240, "the display stays on"
        time.sleep(1)
    took = time.monotonic() - began
    assert took > 50, took
    time.sleep(1)
    picture = d.client.get("/screen.bmp?scale=1", timeout=45)[0]
    start = struct.unpack_from("<I", picture, 10)[0]
    assert not any(picture[start:]), "the display is not black"
    # The person does not see the screen, so the first key goes nowhere. This one stays down for a while.
    for down in True, False:
        qmp_send_events(d.qmp, [{"type": "key", "data": {"key": {"type": "qcode", "data": "x"}, "down": down}}])
        time.sleep(3 if down else 1)
    d.control(tag="lock:password")
    assert not any("•" in c["label"] for c in d.controls()), d.controls()
    d.type(PASSWORD + "\n")
    d.opened()
    print(f"PASS the display turned off after {took:.0f} s and the desktop locked", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, required=True)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    if args.capture:
        args.capture.mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(16)

    def boot(tmp, image, token, exercise, cpus=2):
        # The socket of the last run is in the way.
        qmp = tmp / f"lock-{secrets.token_hex(4)}.qmp"
        probe(tmp, image, cpus=cpus, virtual_clock=True, fast_forward_idle=False, no_vnc=True,
              extra_devices=("-device", "qemu-xhci,id=xhci", "-device", "usb-mouse,bus=xhci.0",
                             "-qmp", f"unix:{qmp},server=on,wait=off"),
              exercise=lambda port: exercise(Person(CranosClient("127.0.0.1", port, token=token), args.capture, qmp)))

    def image_with(tmp, name, token, *files):
        listed = []
        for target, content in files:
            source = tmp / f"{name}-{Path(target).name}"
            source.write_bytes(content)
            listed.append((target, str(source)))
        image = tmp / f"{name}.img"
        build_image(str(args.efi), str(image), None, token=token, no_vnc=True, extra_esp_files=listed,
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        return image

    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        # Keep the pause-checked single-CPU key derivation sequence strictly solo.
        image = image_with(tmp, "own", token)
        boot(tmp, image, token, lambda d: (set_password(d), lock_and_open(d)))
        boot(tmp, image, token, guess)
        boot(tmp, image, token, lambda d: open_after_wait(d, tmp / "serial.log"), cpus=1)
        good = key_file(PASSWORD)
        broken = bytearray(good)
        broken[20] ^= 1

        def sub(name):
            path = tmp / name
            path.mkdir()
            return path

        def run_refuses():
            sub_tmp = sub("refuses")
            # The second start has no write from its first moment.
            disk = FaultDisk(image_with(sub_tmp, "refuses", token, ("LOCK.KEY", good)), sub_tmp / "disk")
            try:
                for _ in range(2):
                    boot(sub_tmp, disk.uri, token, lambda d: without_a_count(d, disk))
            finally:
                disk.close()

        def run_unused():
            sub_tmp = sub("unused")
            boot(sub_tmp, image_with(sub_tmp, "unused", token, ("LOCK.KEY", good),
                                     ("/CRANCFG.DAT", settings("idle.display_min=1\n"))), token, unused)

        def run_short():
            sub_tmp = sub("short")
            boot(sub_tmp, image_with(sub_tmp, "open", None, ("LOCK.KEY", good)), None, without_token)
            boot(sub_tmp, image_with(sub_tmp, "copy", token, ("LOCK.KEY", bytes(broken)),
                                     ("LOCK.BAK", good)), token, lambda d: (d.type(PASSWORD + "\n"), d.opened()))
            print("PASS the copy opens a computer with a damaged password file", flush=True)
            boot(sub_tmp, image_with(sub_tmp, "broken", token, ("LOCK.KEY", bytes(broken))), token, damaged)

        with ThreadPoolExecutor(max_workers=3) as pool:
            for fut in [pool.submit(fn) for fn in (run_refuses, run_unused, run_short)]:
                fut.result()


if __name__ == "__main__":
    main()
