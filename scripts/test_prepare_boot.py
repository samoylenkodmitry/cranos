#!/usr/bin/env python3
"""CranOS starts programs before a person needs them, under nested AMD SVM.

Nobody installed the programs of this test with CranOS, so none starts before somebody opened it once. Then
CranOS prepares all of them, and nothing of it is on the screen, in the sound or in the network. After a power off the first click continues each program. An older CranOS starts
it from the common Linux.

A program that starts Temporary by default gets a copy with a new home. The last two boots cut the power during the
session from this copy. The copy never serves a second start.
"""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from cranos_ctl import CranosClient
from linux_guest import start_entry, surfaces
from make_usb_image import build_image
from test_base_template_boot import build_multi_image_disk, wait_visible_app, write_xcalc_app
from test_close_copy_boot import wait_for
from test_linux_base_boot import GuestImage, make_program as make_common
from test_pooled_vfs_boot import NET_CFG, build_initrd, build_storage_initrd, start_qemu, wait_present, wait_storage_ready
from test_rust_app import Desktop

sys.path.insert(0, str(Path(__file__).resolve().parent / "linux_app"))

# This program asks the network from its start.
TALKS, HOME, WINE = "talks", "home", "wine"
COLORS = {TALKS: (255, 0, 135), HOME: (0, 224, 118)}
ROWS = [f"{TALKS} {TALKS}+web+vcpus=2 Talks", f"{HOME} {HOME}+home=dir:/vol0/homes/{HOME}+vcpus=2 With a home"]
WINE_ROW = f"{WINE} {WINE} Wine Notepad"


def slot(program, home):
    """The name of a copy, see `app_slot` in crates/cranos-runtime/src/vm_snapshot.rs."""
    key = f"{program}/{program}"
    return f"{key}~{hashlib.sha256(len(key).to_bytes(8, 'little') + (key + home).encode()).hexdigest()[:16]}"


NEXT_TEMPORARY = slot(HOME, "temporary")


class Record:
    """All packets that leave the emulated computer. The program asks for one name each second."""
    NAME = b"\x0cprepare-test\x07invalid\x00"

    def __init__(self, folder):
        self.path = folder / "packets.pcap"
        self.option = ("-object", f"filter-dump,id=record,netdev=n,file={self.path}")

    def count(self):
        return self.path.read_bytes().count(self.NAME)

    def body(self):
        """The part of the start script that sends the questions to the name server of the guest."""
        text = "".join(f"\\x{byte:02x}" for byte in b"\x12\x34\x01\0\0\x01" + bytes(6) + self.NAME + b"\0\x01\0\x01")
        return f"while sleep 1; do printf '{text}' 2>/dev/null >/dev/udp/10.77.0.1/53 || :; done &"


def make_program(tmp, name, body):
    root = tmp / name
    image = GuestImage(root)
    image.base(tmp)
    image.calculator()
    for tool in ("vfs_ro", "net"):
        source = Path(__file__).resolve().parent / f"linux_app/{tool}.c"
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", source, "-o", tmp / tool], check=True)
        image.binary(tmp / tool, tool)
    for mark in ("cran-vfs-ro-v1", "cran-vfs-daemon-v1"):
        image.write(f"etc/{mark}", "1\n")
    write_xcalc_app(root, name, "#%02x%02x%02x" % COLORS[name], "540x580+285+60", body)
    path = tmp / f"{name}.img"
    with path.open("wb") as out:
        out.truncate(512 << 20)
    subprocess.run(["mkfs.ext4", "-q", "-F", "-d", root, path], check=True)
    shutil.rmtree(root)
    return path


class Session:
    def __init__(self, port, log, capture):
        self.d, self.log = Desktop(CranosClient("127.0.0.1", port), capture), log

    def text(self):
        return self.log.read_text(errors="replace")

    def copies(self):
        """The prepared programs and those that a person closed, on the disk."""
        state = self.d.get("/vm/snapshots")
        slots = state["store"].get("slots", []) if not state["saving"] else []
        return {slot["app_key"].partition("/")[0]: slot.get("prepared", False) for slot in slots
                if slot["app_key"] != NEXT_TEMPORARY}

    def has_temporary(self):
        """CranOS prepared the next Temporary start, and the copy is on the disk."""
        self.nobody_sees()
        state = self.d.get("/vm/snapshots")
        return not state["saving"] and any(slot["app_key"] == NEXT_TEMPORARY and slot["prepared"]
                                           for slot in state["store"].get("slots", []))

    def uses_temporary(self, limit):
        """A Temporary start goes on with the copy. The copy leaves the disk before the program runs."""
        surface, ms, lines = self.click(HOME, temporary=True)
        assert f"forked 'app:{NEXT_TEMPORARY}'" in lines and "forked 'base:" not in lines, lines[-3000:]
        slots = [slot["app_key"] for slot in self.d.get("/vm/snapshots")["store"]["slots"]]
        assert NEXT_TEMPORARY not in slots, slots
        assert ms < limit, f"{HOME}: {ms:.0f} ms"
        print(f"PASS a Temporary start uses its prepared copy up, picture after {ms:.0f} ms", flush=True)
        return surface

    def new_temporary(self):
        surface, ms, lines = self.click(HOME, temporary=True)
        assert "forked 'base:" in lines and "forked 'app:" not in lines, lines[-3000:]
        print(f"PASS a Temporary start without a copy is new, picture after {ms:.0f} ms", flush=True)
        return surface

    def nobody_sees(self):
        window = self.d.get("/vm/window")
        assert not surfaces(window) and not window.get("v2_windows"), window
        said = [c["label"] for c in self.d.controls() if any(row.split(" ", 2)[2] in c["label"] for row in ROWS)]
        assert not said, said

    def prepared(self, names, seconds):
        def ready():
            self.nobody_sees()
            state = self.d.get("/vm/snapshots").get("prepare")
            assert state is not None, "this CranOS prepares no program"
            copies = self.copies()
            return all(copies.get(name) for name in names)

        try:
            wait_for(f"prepared {names}", ready, seconds, 0.3)
        except AssertionError:
            print(self.d.get("/vm/snapshots"), "\n", self.text()[-6000:])
            raise

    def click(self, name, temporary=False):
        """Open a program. Return its surface, its time to the first picture and the log lines."""
        at = self.log.stat().st_size
        began = time.monotonic()
        surface = start_entry(self.d, [*COLORS, WINE].index(name), saved=name == HOME and not temporary)
        if name == WINE:
            wait_present(self.d, surface, max_rtt_ms=3000, timeout_s=60)
            ms = (time.monotonic() - began) * 1000
        else:
            _, ms, _, _ = wait_visible_app(self.d, surface, COLORS[name], name, t0=began, max_rtt_ms=3000,
                                           timeout_s=60)
        return surface, ms, self.log.read_bytes()[at:].decode(errors="replace")

    def instant(self, name, limit):
        surface, ms, lines = self.click(name)
        assert "launching" not in lines and "forked 'base:" not in lines, lines[-3000:]
        assert f"forked 'app:{name}/" in lines, lines[-3000:]
        assert ms < limit, f"{name}: {ms:.0f} ms"
        print(f"PASS {name} continues after {ms:.0f} ms", flush=True)
        return surface

    def slots(self):
        state = self.d.get("/vm/snapshots")
        assert not state["saving"], state["saving"]
        return {slot["app_key"]: slot.get("prepared", False) for slot in state["store"]["slots"]}

    def leaves_copies(self, how):
        """A Temporary start of the program with a home uses no copy of it and leaves all of them."""
        before = self.slots()
        surface, ms, lines = self.click(HOME, temporary=True)
        assert "forked 'base:" in lines and "forked 'app:" not in lines, lines[-3000:]
        self.end(surface, how)
        time.sleep(3)
        assert self.slots() == before, (before, self.slots())
        return ms

    def end(self, surface, how):
        # The desktop closes only the window in front.
        self.d.post("/desktop", dict(action="focus", app="guest", surface_id=surface))
        wait_for("window in front", lambda: self.d.get("/vm/window")["surface_id"] == surface, 10)
        self.d.post("/desktop", dict(action=how, app="guest", surface_id=surface))
        if how == "quit":
            wait_for("question", lambda: self.press_force_quit() or surface not in self.open(), 20)
        wait_for("end", lambda: surface not in self.open(), 40)

    def press_force_quit(self):
        found = [c for c in self.d.controls(clickable=True) if c["label"] == "Force Quit"]
        if found:
            self.d.click(self.d.center(found[0]))
        return bool(found)

    def open(self):
        return surfaces(self.d.get("/vm/window"))


def first_boot(s, record, names):
    wait_for("common Linux", lambda: "base:@linux" in s.copies(), 120)
    end = time.monotonic() + 45
    while time.monotonic() < end:
        s.nobody_sees()
        time.sleep(1)
    assert "[prepare]" not in s.text(), s.text()[-2000:]
    print("PASS a program that nobody opened never starts", flush=True)
    for name in names:
        surface, ms, _ = s.click(name)
        print(f"first start of {name}: {ms:.0f} ms", flush=True)
        s.end(surface, "quit")
    asked = record.count()
    s.prepared(names, 240)
    ready = [line for line in s.text().splitlines() if "[prepare]" in line]
    print("\n".join(ready), flush=True)
    assert sum("is ready after" in line for line in ready) == len(names), ready
    assert record.count() == asked, (record.count(), asked)
    print("PASS CranOS prepared the programs. No window, no message, no packet", flush=True)


def second_boot(s, record, names, limit):
    asked = record.count()
    wait_for("open store", lambda: len(s.copies()) >= len(names), 60)
    # The programs of the last boot come back into the memory first.
    wait_for("loaded copies", lambda: s.d.get("/vm/snapshots")["count"] > len(names), 90)
    assert record.count() == asked, (record.count(), asked)
    if WINE in names:
        s.end(s.instant(WINE, limit), "quit")
    talks = s.instant(TALKS, limit)
    wait_for("packet after the click", lambda: record.count() > asked, 10)
    print("PASS the network works after the click", flush=True)
    home = s.instant(HOME, limit)

    # A copy of a program without a home is good for more than one start.
    s.end(talks, "quit")
    assert s.copies().get(TALKS), s.copies()
    talks = s.instant(TALKS, limit)
    # The home goes on after a start, so its copy is gone. CranOS makes the next one.
    assert HOME not in s.copies(), s.copies()
    s.end(home, "quit")
    wait_for(f"new copy of {HOME}", lambda: s.copies().get(HOME), 120, 0.3)
    print("PASS CranOS prepared the program again after Quit", flush=True)

    # A prepared copy runs with the settings of its own start.
    s.end(talks, "quit")
    s.d.post("/config/containers", dict(action="upsert", index=list(COLORS).index(TALKS), vcpus=3))
    talks, _, lines = s.click(TALKS)
    assert "forked 'base:" in lines and "forked 'app:" not in lines, lines[-3000:]
    print("PASS changed settings make a prepared copy worthless", flush=True)

    # The memory of a closed program belongs to the person.
    s.end(talks, "close")
    wait_for("kept program", lambda: s.copies().get(TALKS) is False, 60)
    s.end(s.instant(HOME, limit), "quit")
    wait_for("preparation", lambda: (s.d.get("/vm/snapshots")["prepare"]["now"] or {}).get("step") == "starts", 90)
    now = s.d.get("/vm/snapshots")["prepare"]["now"]
    assert now["app_key"].startswith(HOME), now
    surface, ms, lines = s.click(HOME)
    assert surface == now["surface"], (surface, now, lines[-2000:])
    assert "a person opened" in lines, lines[-2000:]
    print(f"PASS a click takes over a preparation, picture after {ms:.0f} ms", flush=True)
    assert s.copies().get(TALKS) is False, s.copies()

    # A program that starts Temporary by default leaves its saved home alone.
    def usual(mode):
        s.d.post("/config", dict(container_key=f"{HOME}/{HOME}", persistence=mode))

    def preparation():
        return s.d.get("/vm/snapshots")["prepare"]["now"]

    s.end(surface, "quit")
    wait_for("preparation", lambda: (preparation() or {}).get("step") == "starts", 90)
    usual("temporary")
    ends = "'With a home' ends. CranOS needs its place."
    wait_for("end of the preparation", lambda: ends in s.text(), 30)
    for _ in range(2):
        wait_for("copy for a Temporary start", s.has_temporary, 120, 0.3)
        assert not s.copies().get(HOME), s.copies()
        # The second start comes before CranOS makes the next copy.
        surface, other = s.uses_temporary(limit), s.new_temporary()
        s.end(surface, "quit")
        s.end(other, "quit")
    wait_for("copy for a Temporary start", s.has_temporary, 120, 0.3)
    usual("saved")
    s.prepared([HOME], 120)
    wait_for("end of the copy for a Temporary start", lambda: not s.has_temporary(), 60)
    print("PASS the copies of a program follow its usual mode", flush=True)

    # A Temporary start beside the saved home.
    for how in ("quit", "close"):
        ms = s.leaves_copies(how)
        print(f"PASS a Temporary start leaves the prepared copy, {how}, picture after {ms:.0f} ms", flush=True)
    s.end(s.instant(HOME, limit), "close")
    wait_for("kept program", lambda: s.copies().get(HOME) is False, 60)
    ms = s.leaves_copies("quit")
    print(f"PASS a Temporary start leaves the copy of a closed program, picture after {ms:.0f} ms", flush=True)
    s.end(s.instant(HOME, limit), "quit")
    wait_for("preparation", lambda: (preparation() or {}).get("step") == "starts", 90)
    hidden = preparation()["surface"]
    surface, ms, lines = s.click(HOME, temporary=True)
    assert surface != hidden and "a person opened" not in lines, (hidden, surface, lines[-2000:])
    s.end(surface, "quit")
    s.prepared([HOME], 120)
    surface = s.instant(HOME, limit)
    print(f"PASS a Temporary start does not take over a preparation, picture after {ms:.0f} ms", flush=True)

    # A preparation saves memory of the program, so the switch "Keep programs after a close" is for it too.
    def keeps(on):
        s.d.post("/config/containers", dict(action="upsert", index=list(COLORS).index(HOME), keep_memory=on))

    s.end(surface, "quit")
    s.prepared([HOME], 120)
    keeps(False)
    wait_for("end of the copy", lambda: HOME not in s.copies(), 30)
    starts = s.text().count("'With a home' starts")
    time.sleep(25)
    assert s.text().count("'With a home' starts") == starts and HOME not in s.copies(), s.copies()
    surface, _, lines = s.click(HOME)
    assert "forked 'base:" in lines and "forked 'app:" not in lines, lines[-3000:]
    s.end(surface, "quit")
    keeps(True)
    s.prepared([HOME], 120)
    surface = s.instant(HOME, limit)
    print("PASS CranOS prepares no program with the switch for saved memory off", flush=True)

    s.end(surface, "quit")
    usual("temporary")
    wait_for("copy for a Temporary start", s.has_temporary, 180, 0.3)
    keeps(False)
    wait_for("end of the copy for a Temporary start", lambda: not s.has_temporary(), 30)
    keeps(True)
    wait_for("copy for a Temporary start", s.has_temporary, 180, 0.3)
    print("PASS the switch for saved memory counts for the copy of a Temporary start", flush=True)


def third_boot(s, limit):
    wait_for("copy for a Temporary start", s.has_temporary, 60)
    wait_for("loaded copy", lambda: NEXT_TEMPORARY in str(s.d.get("/vm/snapshots")["snapshots"]), 90)
    s.uses_temporary(limit)
    # The power goes now.


def fourth_boot(s):
    wait_for("open store", lambda: s.copies(), 60)
    assert not s.has_temporary(), s.d.get("/vm/snapshots")
    s.end(s.new_temporary(), "quit")
    print("PASS a copy never serves a second start, also after a loss of power", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=float, default=1000, help="the longest time from the click to the picture in ms")
    parser.add_argument("--wine", action="store_true", help="also prepare Wine Notepad")
    for flag in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-prepare-") as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        record = Record(tmp)
        images = [make_program(tmp, TALKS, record.body()), make_program(tmp, HOME, "echo start >> $HOME/starts")]
        names, rows = list(COLORS), list(ROWS)
        if args.wine:
            images.append(make_common(tmp, WINE))
            names.append(WINE)
            rows.append(WINE_ROW)
        (tmp / "LINUX.CFG").write_text("".join(row + "\n" for row in rows))
        build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
            (name, str(tmp / name)) for name in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])
        store = tmp / "snapshots.img"
        with store.open("wb") as out:
            for _ in range(2048):
                out.write(b"\1" * (1 << 20))
        build_multi_image_disk(images + [store], tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel)
        for number, boot in enumerate([lambda s: first_boot(s, record, names),
                                       lambda s: second_boot(s, record, names, args.limit),
                                       lambda s: third_boot(s, args.limit), fourth_boot]):
            proc, port, log = start_qemu(tmp, tmp / "esp.img", tmp / "data.img", cpus=8, memory_mib=16384, network=True,
                                         more=record.option)
            try:
                session = Session(port, log, args.capture)
                wait_storage_ready(session.d)
                boot(session)
            finally:
                proc.terminate()
                proc.wait(timeout=20)
                shutil.copyfile(log, args.capture / f"boot{number}.log")


if __name__ == "__main__":
    main()
