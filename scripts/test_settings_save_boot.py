#!/usr/bin/env python3
"""Change settings on a boot disk that needs two seconds for each flush.

A person changes the volume 50 times with the pointer. The desktop must go on while the disk writes. The disk
gets the last volume. A restart directly after a change waits for the disk. A power cut in the middle of a change leaves
the old settings or the new ones. A disk that takes no file gives a message on the screen.

The test uses KVM and a disk image. The disk is a program on this machine.
"""
import argparse
from pathlib import Path
from statistics import median
import tempfile
import time

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from make_usb_image import build_image
from test_esp_power_boot import check_image
from test_rust_app import Desktop
from test_task_boot import probe

FLUSH_SECONDS = 2
CHANGES = 50
LONGEST_MS = 20
ROUNDS = 3


def wait(check, message, timeout=60):
    end = time.monotonic() + timeout
    while not (value := check()):
        assert time.monotonic() < end, message() if callable(message) else message
        time.sleep(0.05)
    return value


class Sound:
    """The page Sound of System Settings."""

    def __init__(self, port):
        self.d = Desktop(CranosClient("127.0.0.1", port), None)
        self.d.post("/desktop", dict(action="open", app="triage"))
        self.page("audio")
        self.slider = self.d.control(tag="sound:volume")
        self.longest = self.disk = 0

    def page(self, name):
        self.d.press(tag=f"settings:{name}")

    def tour(self):
        """Change the look twice and visit the pages of the settings."""
        for page in ("general", "appearance", "apps", "storage", "installer"):
            self.page(page)
            for look in ("light", "dark") if page == "appearance" else ():
                self.d.press(tag=f"look:{look}")
        self.page("audio")
        self.d.control(tag="sound:volume")

    def volume(self):
        return self.d.get("/audio")["volume_pct"]

    def saving(self):
        """Some settings are not on the disk yet."""
        reply = self.d.get("/desktop/pause")
        self.longest = max(self.longest, reply["longest_us"] / 1000)
        self.disk = max(self.disk, reply["disk_us"] / 1000)
        return reply["saving"]

    def pause(self):
        """The longest pass of the desktop core since the last call and its longest wait for a disk, in ms."""
        self.saving()
        pause = self.longest, self.disk
        self.longest = self.disk = 0
        return pause

    def change(self, start, end, count):
        """Click the slider at places from one part to another. 0 is its left end and 1 the right one."""
        left, width, y = self.slider["x"], self.slider["w"], round(self.slider["y"] + self.slider["h"] / 2)

        def mouse(action, part):
            x = round(left + width * (0.05 + 0.9 * part))
            self.d.post("/input", dict(type="mouse", action=action, x=x, y=y))

        seen = set()
        for step in range(1, count + 1):
            part = start + (end - start) * step / count
            mouse("down", part)
            mouse("up", part)
            seen.add(self.volume())
        time.sleep(0.2)
        return seen | {self.volume()}


def run(efi, tmp):
    image = tmp / "esp.img"
    build_image(str(efi), str(image), None)
    disk = FaultDisk(image, tmp / "disk")
    log = tmp / "serial.log"
    last = None

    def boot(exercise, **options):
        disk.powered, disk.writable, disk.fail, disk.slow = True, True, set(), {}
        probe(tmp, disk.uri, exercise=lambda port: exercise(Sound(port)), **options)
        disk.cut_power()
        check_image(image, tmp)

    def check_pause(sound, name, work):
        """The desktop never waits for the slow disk.

        It counts its waits for a disk. The picture and other programs on this computer make a pass longer. So
        the second check only finds a wait that the desktop does not count: such a pass has at least one flush.
        """
        rounds = []
        for slow in (False, True) * ROUNDS:
            disk.slow = {"flush": FLUSH_SECONDS} if slow else {}
            wait(lambda: not sound.saving(), lambda: f"still not saved: {disk.count}")
            time.sleep(1)
            sound.pause()
            work()
            assert not slow or sound.saving(), "the disk was too fast for this test"
            wait(lambda: not sound.saving(), lambda: f"still not saved: {disk.count}")
            rounds.append(sound.pause())
        fast, slow = rounds[::2], rounds[1::2]
        for kind, values in (("fast", fast), ("slow", slow)):
            print(f"  {name}, {kind} disk: longest waits for the disk {[round(wait, 1) for _, wait in values]} ms, "
                  f"longest passes {[round(longest, 1) for longest, _ in values]} ms", flush=True)
        waited = median(wait for _, wait in slow)
        assert waited < LONGEST_MS, (name, rounds)
        assert max(longest for longest, _ in slow) < FLUSH_SECONDS * 1000 / 2, (name, rounds)

    def change(sound):
        nonlocal last
        # The first use of a page takes longer.
        sound.tour()
        sound.change(0.9, 0.2, CHANGES)
        disk.slow = {"flush": FLUSH_SECONDS}
        flushes, start = disk.count["flush"], time.monotonic()
        seen = sound.change(0.2, 0.9, CHANGES)
        changed = time.monotonic() - start
        wait(lambda: not sound.saving(), lambda: f"still not saved: {disk.count}")
        flushes = disk.count["flush"] - flushes
        print(f"  {len(seen)} volumes in {changed:.1f} s, on the disk after {time.monotonic() - start:.1f} s with "
              f"{flushes} flushes of {FLUSH_SECONDS} s", flush=True)
        assert len(seen) > CHANGES // 2, seen
        # The first volume and the last one. Each change of a file with its backup needs four flushes.
        assert flushes <= 12, disk.count
        check_pause(sound, f"{CHANGES} volumes", lambda: sound.change(0.9, 0.1, CHANGES))
        check_pause(sound, "the pages of the settings", sound.tour)
        # The change and then the restart, without a pause.
        sound.change(0.1, 0.6, 3)
        last = sound.volume()
        assert sound.saving()
        start = time.monotonic()
        done = sound.d.client.end_session("/reboot", {})
        assert done["done"], done
        wait(lambda: "[reboot] DMA quiesced" in log.read_text(errors="replace"), "no restart")
        print(f"  the restart began {time.monotonic() - start:.1f} s after the last change", flush=True)

    def cut(sound):
        nonlocal last
        assert sound.volume() == last, (sound.volume(), last)
        print(f"  the next start has the last volume, {last} %", flush=True)
        disk.slow = {"flush": FLUSH_SECONDS}
        sound.change(0.6, 0.3, 3)
        last = {last, sound.volume()}
        assert len(last) == 2 and sound.saving()
        # The backup or the file is on its way.
        time.sleep(FLUSH_SECONDS * 2.5)
        assert sound.saving()
        disk.cut_power()

    def fail(sound):
        assert sound.volume() in last, (sound.volume(), last)
        print(f"  a power cut in a change left {sound.volume()} % of {sorted(last)}", flush=True)
        old = sound.volume()
        disk.fail = {"write"}
        sound.change(0.3, 0.8, 3)
        new = sound.volume()
        labels = lambda: [c["label"] for c in sound.d.controls()]
        text = wait(lambda: next((t for t in labels() if "will be lost" in t), None), lambda: f"no message: {labels()}")
        print(f"  the disk takes no file: {text!r}", flush=True)
        assert sound.volume() == new != old and not sound.saving()
        # The next change brings all settings to the disk again.
        disk.fail = set()
        code, reply = sound.d.client.post_json("/audio", {"volume_pct": 42})
        assert code == 200 and not sound.saving(), (code, reply)
        disk.fail = {"write"}
        code, reply = sound.d.client.post_json("/audio", {"volume_pct": 43})
        assert code == 400 and "did not take" in reply, (code, reply)

    def end(sound):
        assert sound.volume() == 42, sound.volume()

    for exercise in (change, cut, fail, end):
        boot(exercise)
        print(f"  [{exercise.__name__}] done", flush=True)
    disk.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--efi", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-settings-save-") as directory:
        run(args.efi, Path(directory))
    print("PASS the desktop goes on while a slow boot disk takes the settings", flush=True)
