#!/usr/bin/env python3
"""Turn CranOS off with "Save and Shut Down" or restart it. The open programs must come back.

Two programs show the typed text in the title of their window. A program that starts new has no text.
Notes has a home folder on another disk and writes a line there at each new start. Letters has no home.
Each case starts CranOS again with the same disks.

normal: both programs and a window of CranOS come back at their places, after a shutdown and after a
  restart. The check box in the question of a restart turns this off.
power: the power fails after the memory is on the disk and before the list is there. It also fails in
  the next start, after the list is empty. No program opens by itself. A click brings its old state back.
stale: the boot disk takes no write at the start, so the list stays there. A person opens a program. Its
  old state must not come back a second time.
full: the disk has no place for the memory. "Cancel" brings the programs back from the RAM. "Shut Down
  Anyway" starts them new.
room: the disk has a place for one program. The person reads which memory leaves it, also when this
  happens during a shutdown.
image: another image of the programs lies on the disk.
missing: the disk with the memory is not there, with both answers of the person.
layout: another CranOS has another GUEST_LAYOUT. It must run no copy. Give it with --other-layout.
older: the copies come from a CranOS without this number. The next one starts the closed programs new and
  says so. The home stays as it was. Give the old one with --older.
newer: another CranOS with the same number goes on with the copies. Give it with --newer.
early: the person closes a program again while it returns. Its memory must stay.

It needs the same tools as test_guest_windows_boot.py."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from linux_guest import start_entry
from make_usb_image import build_image
from test_close_boot import Person
from test_pooled_vfs_boot import build_storage_initrd
from test_ext4_boot import build_gpt_ext4_disk
from test_guest_windows_boot import START, add_files, build_desktop, wait_windows, windows
from test_shell_boot import turns_off
from test_task_boot import probe
from test_uefi_vm_boot import build_ext4_with_files

HERE = Path(__file__).resolve().parent
MIB = 1 << 20
BLOCK = 4096
# The first partition of the test disk begins here.
PARTITION = MIB
NAMES = {"notes": "Notes", "letters": "Letters"}
HOME = "/vol1/notes"
# The title of a program that started new.
NEW = "Typed"
IN_PLACES = {"Typed abc": (40, 60), "Typed xy": (420, 200)}
EMPTIED = "[reopen] the list on the disk is empty"
LISTED = "[reopen] the list on the disk: Ok"


class Desk(Person):
    """One start of CranOS."""

    def __init__(self, client, log_path, capture):
        super().__init__(client, log_path, capture)
        self.sessions = {}

    def log(self):
        return self.log_path.read_text(errors="replace")

    def told(self, text, timeout=60):
        self.wait(text, lambda: text in self.log(), timeout)

    def places(self):
        return {w["title"]: (w["x"], w["y"], w["w"], w["h"], w["maximized"]) for w in windows(self).values()}

    def shows(self, *titles, timeout=60):
        """Wait until the desktop has exactly these windows of programs."""
        wait_windows(self, titles, lambda ws: sorted(w["title"] for w in ws.values()) == sorted(titles), timeout)

    def stays(self, *titles, seconds=8):
        """No other window opens in this time."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            assert self.titles() == sorted(titles), (titles, windows(self))
            time.sleep(0.2)

    def open(self, name):
        self.sessions[name] = start_entry(self, list(NAMES).index(name), saved=name == "notes")

    def type(self, title, letters, at=None):
        """Type into the window with this title. Then move it."""
        host, bar = self.title_bar(title)
        self.click(bar)
        for letter in letters:
            self.key(letter)
        after = title + letters if title != NEW else f"{NEW} {letters}"
        self.wait(after, lambda: windows(self)[host]["title"] == after)
        if at:
            grip, w = self.control(tag="window:title", window_id=host), windows(self)[host]
            x, y = self.center(grip)
            to = x + at[0] - round(w["x"]), y + at[1] - round(w["y"])
            for action, point in (("down", (x, y)), ("move", to), ("move", to), ("up", to)):
                self.post("/input", dict(type="mouse", action=action, x=point[0], y=point[1]))
                time.sleep(0.1)

    def title_bar(self, title):
        [host] = [host for host, w in windows(self).items() if w["title"] == title]
        return host, self.center(self.control(tag="window:title", window_id=host))

    def close(self, name):
        """Close like the menu of the Dock. The program keeps its memory."""
        guest = dict(app="guest", surface_id=self.sessions.pop(name))
        # Only the program in front takes the order to close.
        self.post("/desktop", dict(guest, action="focus"))
        self.post("/desktop", dict(guest, action="close"))

    def saves(self, count):
        """The disk has this number of copies, and nothing waits for it."""
        self.wait("the copies", lambda: len(self.copies()) == count and not self.get("/vm/snapshots")["saving"], 60)

    def two_programs(self):
        self.open("notes")
        self.shows(NEW)
        self.type(NEW, "abc", IN_PLACES["Typed abc"])
        self.open("letters")
        self.shows(NEW, "Typed abc")
        self.type(NEW, "xy", IN_PLACES["Typed xy"])

    def ask(self, item):
        self.press(tag="bar:system")
        self.press(tag=f"menu:{item}")
        self.control(tag="restart:confirm", reachable=True)
        return self.controls(tag="restart:about")[0]["label"]

    def save_and_shut_down(self):
        about = self.ask("save-shutdown")
        assert about == "Open programs come back at the next start.", about
        self.press(tag="restart:confirm")

    def turns_off(self):
        turns_off(self.client, self.log_path, lambda: None)

    def new_starts(self):
        """The number of the new starts of Notes, from its home."""
        reply = self.post("/storage/vfs", dict(action="read", path=f"{HOME}/starts"))
        assert reply["ok"], reply
        return reply["text"].count("start")

    def copies(self):
        """The programs with a copy in the store. The store also holds templates."""
        slots = self.get("/vm/snapshots")["store"].get("slots", [])
        return [slot["app_key"] for slot in slots if not slot["app_key"].startswith("base:")]

    def reads(self, *texts):
        """The person can read each of these notices, one after the other."""
        seen = {}

        def all_gone():
            label, now = " ".join(c["label"] for c in self.controls(window="__toast")), time.monotonic()
            shown = [text for text in texts if text in label]
            for text in shown:
                seen.setdefault(text, [now, now])[1] = now
            return len(seen) == len(texts) and not shown
        self.wait(f"the notices {texts}", all_gone, 60)
        times = [last - first for first, last in seen.values()]
        assert list(seen) == list(texts) and min(times) > 2.5, (seen, times)

    def question(self, text):
        self.wait(text, lambda: any(text in c["label"] for c in self.controls()), 90)


class Computer:
    def __init__(self, tmp, args):
        self.tmp, self.args = tmp, args
        self.esp, self.disk, self.homes = tmp / "esp.img", tmp / "disk.img", tmp / "homes.img"
        self.starts = 0
        (tmp / "LINUX.CFG").write_text(f"desktop notes+home=dir:{HOME} Notes\ndesktop letters Letters\n")
        build_storage_initrd(tmp / "STORAGE.CPO")
        typing = START.replace("{arguments}", "typing")
        note = typing.replace("set -euo pipefail\n", 'set -euo pipefail\necho start >>"$HOME/starts"\n')
        assert note != typing
        self.image = build_desktop(tmp, args.bundle, [], scripts={"notes": note, "letters": typing}, own_tools=False)
        # A home folder needs the file service in the image.
        files, one = tmp / "vfs_ro", tmp / "one"
        subprocess.run(["cc", "-O2", "-static", HERE / "linux_app/vfs_ro.c", "-o", files], check=True)
        one.write_text("1\n")
        add_files(self.image, {"/vfs_ro": files, "/etc/cran-vfs-ro-v1": one, "/etc/cran-vfs-daemon-v1": one})
        (tmp / "diary").write_text("a file from before\n")
        build_ext4_with_files(self.homes, {"cranos_root/notes/diary": tmp / "diary"})
        # Every image of CranOS gets the same size, so one can take the place of another.
        self.size = max(efi.stat().st_size for efi in (args.efi, args.older, args.newer, args.other_layout) if efi)
        self.new_boot_disk(args.efi)
        self.build_disk(self.disk, 4096)

    def build_disk(self, disk, store_mib):
        store = self.tmp / "snapshots.img"
        others = {"cranos/vmlinuz-cranos-storage": self.args.storage_kernel}
        if store_mib:
            with store.open("wb") as file:
                for _ in range(store_mib):
                    file.write(b"\1" * MIB)
            others["cranos/snapshots.img"] = store
        build_gpt_ext4_disk(str(self.image), str(disk), str(self.tmp / "root"), kernel=str(self.args.kernel),
                            others=others)
        store.unlink(missing_ok=True)

    def padded(self, efi):
        data = efi.read_bytes()
        return data + bytes(self.size - len(data))

    def new_boot_disk(self, efi):
        padded = self.tmp / "cranos.efi"
        padded.write_bytes(self.padded(efi))
        build_image(str(padded), str(self.esp), None, extra_esp_files=[
            ("CRANOSBL.CPO", str(self.args.initrd)),
            *((name, str(self.tmp / name)) for name in ("LINUX.CFG", "STORAGE.CPO"))])
        self.efi_at = self.esp.read_bytes().index(padded.read_bytes())

    def install(self, efi):
        """Put another CranOS into the file of the first one. Every other file stays."""
        with self.esp.open("r+b") as file:
            file.seek(self.efi_at)
            file.write(self.padded(efi))

    def change_image(self):
        """Give the image of the programs another label. Its programs stay the same."""
        subprocess.run(["tune2fs", "-L", "another", self.image], check=True, capture_output=True)
        found = subprocess.run(["debugfs", "-R", "bmap /cranos/desktop.img 0", f"{self.disk}?offset={PARTITION}"],
                               check=True, capture_output=True, text=True).stdout
        with self.image.open("rb") as image, self.disk.open("r+b") as disk:
            disk.seek(PARTITION + int(found) * BLOCK)
            disk.write(image.read(BLOCK))

    def start(self, label, case, esp=None, disk=None, **machine):
        """Boot and run `case`. The computer loses its power after that."""
        self.starts += 1
        began = time.monotonic()
        log = self.tmp / "serial.log"
        disk = self.disk if disk is None else disk
        capture = self.args.capture
        try:
            result = probe(self.tmp, esp or self.esp, model_disk=disk or None, volumes=[self.homes], cpus=4,
                           memory_mib=8192, **machine,
                           exercise=lambda port: case(Desk(CranosClient("127.0.0.1", port), log, capture)))
        finally:
            shutil.copyfile(log, capture / f"{self.starts:02}-{label}.log")
        print(f"  {label}: {time.monotonic() - began:.0f} s", flush=True)
        return result

    def fault_disk(self, image):
        return FaultDisk(image, self.tmp / f"nbd-{self.starts}-{image.stem}")

    def save(self):
        """Start both programs, type into them, save and turn off."""
        def case(d):
            d.two_programs()
            d.save_and_shut_down()
            d.turns_off()
        self.start("save", case)


def same_places(d, places):
    now = d.places()
    return now.keys() == places.keys() and all(
        abs(a - b) <= 1 for title, place in places.items() for a, b in zip(now[title], place))


def normal(pc):
    places = {}

    def first(d):
        d.two_programs()
        d.post("/desktop", dict(action="open", app="files", x=700, y=90, w=520, h=400))
        d.ask("save-shutdown")
        d.screen("save-question")
        d.press(tag="restart:cancel")
        places.update(d.places())
        assert not any(place[4] for place in places.values()), places
        d.screen("save-before")
        d.save_and_shut_down()
        d.turns_off()

    def next_start(d):
        d.shows(*places)
        d.control(tag="window:close", owner="desktop:files", reachable=True)
        d.wait(f"the old places {places}", lambda: same_places(d, places), 10)
        d.screen("save-after")
        print("PASS two programs and Files come back at their places after Save and Shut Down", flush=True)
        d.type("Typed abc", "d")
        _, bar = d.title_bar("Typed xy")
        d.click(bar)
        d.click(bar)
        d.wait("a window that fills the desktop", lambda: d.places()["Typed xy"][4])
        about = d.ask("restart")
        assert about == "Open programs come back at the next start.", about
        d.screen("restart-question")
        d.press(tag="restart:confirm")
        d.told("Clean teardown and reboot")
        d.wait("the next start", lambda: d.log().count("[CRANOS_READY]") == 2, 90)
        d.shows("Typed abcd", "Typed xy")
        d.wait("a window that fills the desktop again", lambda: d.places()["Typed xy"][4])
        d.press(tag="window:zoom", window_id=d.title_bar("Typed xy")[0])
        before = {"Typed abcd": places["Typed abc"], "Typed xy": places["Typed xy"]}
        d.wait(f"the old places {before}", lambda: same_places(d, before), 10)
        print("PASS the programs come back after a restart. A maximized window returns to its old size", flush=True)
        d.ask("restart")
        d.press(tag="restart:reopen")
        d.wait("the old question", lambda: d.controls(tag="restart:about")[0]["label"].startswith("Open programs can"))
        d.screen("restart-off")
        d.press(tag="restart:confirm")
        d.wait("the third start", lambda: d.log().count("[CRANOS_READY]") == 3, 90)
        time.sleep(5)
        d.stays()
        d.ask("restart")
        assert d.controls(tag="restart:about")[0]["label"].startswith("Open programs can")
        d.press(tag="restart:reopen")
        d.press(tag="restart:cancel")
        print("PASS without the check mark no program comes back, and CranOS remembers the choice", flush=True)

    pc.start("first", first)
    pc.start("next", next_start, allow_reboot=True)


def by_hand(d, name, title, others=()):
    """No program opened by itself. A click brings this one back with its old state."""
    d.stays(*others)
    d.open(name)
    d.shows(title, *others)


def power(pc):
    esp, disk = pc.fault_disk(pc.esp), pc.fault_disk(pc.disk)

    def before_the_list(d):
        d.two_programs()
        d.ask("save-shutdown")
        time.sleep(3)
        esp.hold["write"] = None
        d.press(tag="restart:confirm")
        d.wait("the write of the list", lambda: "write" not in esp.hold, 60)
        began = time.monotonic()
        d.get("/health")
        assert time.monotonic() - began < 2, "the desktop waits for the disk"
        assert "[reopen] the list gets 2 program(s)" in d.log() and LISTED not in d.log(), d.log()[-3000:]
        assert d.log().count("persisted") >= 2, d.log()[-3000:]
        esp.cut_power()
        disk.cut_power()
        esp.release.set()

    def after(d):
        by_hand(d, "notes", "Typed abc")
        by_hand(d, "letters", "Typed xy", ["Typed abc"])
        d.save_and_shut_down()
        d.turns_off()

    pc.start("cut-1", before_the_list, esp=esp.uri, disk=disk.uri)
    esp.close(), disk.close()
    pc.start("after-1", after)
    print("PASS a loss of power before the list keeps the saved memory", flush=True)

    disk = pc.fault_disk(pc.disk)
    cut = threading.Event()

    def watch():
        log = pc.tmp / "serial.log"
        while not cut.is_set():
            if log.exists() and EMPTIED in log.read_text(errors="replace"):
                disk.cut_power()
                cut.set()
            time.sleep(0.005)

    # The log of the last start has the same line.
    (pc.tmp / "serial.log").unlink()
    threading.Thread(target=watch, daemon=True).start()
    pc.start("cut-2", lambda d: cut.wait(30) or d.wait("an empty list", cut.is_set), disk=disk.uri)
    disk.close()
    pc.start("after-2", lambda d: (by_hand(d, "notes", "Typed abc"), by_hand(d, "letters", "Typed xy", ["Typed abc"])))
    print("PASS a loss of power in the next start keeps the saved memory and opens nothing", flush=True)


def stale(pc):
    pc.save()
    esp = pc.fault_disk(pc.esp)
    esp.fail.add("write")

    def refused(d):
        d.told("CranOS cannot write to its boot disk, so it did not reopen your programs. "
               "Their memory is still saved.")
        d.screen("list-stays")
        # The tool that opens a program writes a file too. The old list stays on the disk.
        esp.fail.clear()
        by_hand(d, "notes", "Typed abc")
        d.type("Typed abc", "d")

    def after(d):
        d.told("Notes did not open, because its memory from the last shutdown is not there any more. "
               "Open Notes yourself.")
        d.shows("Typed xy")
        d.stays("Typed xy")
        d.open("notes")
        d.shows(NEW, "Typed xy")

    pc.start("refused", refused, esp=esp.uri)
    esp.close()
    pc.start("after-refused", after)
    print("PASS an old list does not bring the old state of a used program back", flush=True)


def full(pc):
    small = pc.tmp / "small.img"
    pc.build_disk(small, 64)

    def lost(d):
        for name in NAMES.values():
            d.question(f"The disk has no place for the memory of {name}. {name} starts new and loses its unsaved work.")

    def close_one(d):
        d.open("letters")
        d.shows(NEW)
        d.type(NEW, "xy")
        d.close("letters")
        d.told("The disk has no place for the memory of Letters. "
               "Open Letters and save your text before you restart the computer.")
        by_hand(d, "letters", "Typed xy")
        print("PASS the person reads after a close that only the RAM has the memory", flush=True)

    def case(d):
        d.two_programs()
        d.save_and_shut_down()
        lost(d)
        d.screen("full")
        d.key("Enter")
        d.shows("Typed abc", "Typed xy")
        print("PASS Enter cancels, and the programs come back from the RAM", flush=True)
        d.type("Typed abc", "d")
        d.save_and_shut_down()
        lost(d)
        d.press(tag="session-end:anyway")
        d.turns_off()

    pc.start("close", close_one, disk=small)
    pc.start("full", case, disk=small)
    pc.start("after-full", lambda d: (d.shows(NEW, NEW), d.stays(NEW, NEW)), disk=small)
    small.unlink()
    print("PASS Shut Down Anyway starts the programs new", flush=True)


GONE = "Text that you did not save in it before is gone."


def room(pc):
    """The store has a place for one of the two programs."""
    small = pc.tmp / "small.img"
    pc.build_disk(small, 320)

    def case(d):
        d.two_programs()
        d.close("notes")
        d.shows("Typed xy")
        d.saves(1)
        d.close("letters")
        d.told("The disk has no place for the memory of Notes. "
               "Open Notes and save your text before you restart the computer.")
        by_hand(d, "notes", "Typed abc")
        d.type("Typed abc", "d")
        d.save_and_shut_down()
        d.turns_off()

    def after(d):
        # The computer was already off when somebody could read this.
        d.told(f"Letters starts new next time, because the disk has no place for its memory. {GONE}")
        d.shows("Typed abcd")
        d.open("letters")
        d.shows(NEW, "Typed abcd")

    pc.start("room", case, disk=small)
    pc.start("after-room", after, disk=small)
    small.unlink()
    print("PASS the person reads about each memory that leaves the disk for another one", flush=True)


def refused(name):
    return f"{name} started new after a change of CranOS or of {name}. {GONE}"


def starts_new(d):
    """The programs come back, but not from their copies."""
    d.reads(*map(refused, NAMES.values()))
    d.shows(NEW, NEW)
    d.stays(NEW, NEW)


def image(pc):
    pc.save()
    pc.change_image()
    pc.start("image", starts_new)
    print("PASS a program of another image starts new and says so", flush=True)


def missing(pc):
    pc.save()

    def closes(d):
        d.question("Notes did not open")
        d.screen("missing")
        d.question("The disk with its memory is missing. Connect the disk, then open Notes.")
        d.press(tag="reopen:new")
        d.question("Start Notes new?")
        d.screen("missing-new")
        d.press(tag="reopen:cancel")
        d.question("Notes did not open")
        d.press(tag="reopen:close")
        d.question("Letters did not open")
        d.press(tag="reopen:close")
        d.wait("no question", lambda: not d.controls(tag="reopen:close"))

    pc.start("missing", closes, disk=False)
    pc.start("disk-again", lambda d: (by_hand(d, "notes", "Typed abc"), by_hand(d, "letters", "Typed xy", ["Typed abc"]),
                                      d.save_and_shut_down(), d.turns_off()))
    print("PASS Close keeps the memory on a missing disk", flush=True)

    other = pc.tmp / "other.img"
    pc.build_disk(other, 0)

    def news(d):
        for name in NAMES.values():
            d.question(f"{name} did not open")
            d.press(tag="reopen:new")
            d.question(f"Start {name} new?")
            d.press(tag="reopen:confirm")
        d.shows(NEW, NEW)

    pc.start("start-new", news, disk=other)
    other.unlink()
    print("PASS Start New opens the programs without their memory", flush=True)


def layout(pc):
    pc.save()
    pc.install(pc.args.other_layout)
    pc.start("layout", starts_new)
    print("PASS a copy with another number does not run", flush=True)


def closes(d):
    """Close both programs. Their copies go to the disk."""
    d.two_programs()
    d.close("notes")
    d.close("letters")
    d.shows()
    d.saves(2)
    assert d.new_starts() == 1
    d.post("/storage/service/stop", {})


def older(pc):
    pc.install(pc.args.older)
    pc.start("older", closes)
    pc.install(pc.args.efi)

    def refuses(d):
        d.stays()
        for name, others in (("notes", []), ("letters", [NEW])):
            d.open(name)
            d.shows(NEW, *others)
            d.told(refused(NAMES[name]))
        # The older CranOS could still use this copy. The next close replaces it. Notes changes its home
        # now, so its copy is gone.
        assert d.copies() == ["desktop/letters"], d.copies()
        assert d.new_starts() == 2
        diary = d.post("/storage/vfs", dict(action="read", path=f"{HOME}/diary"))
        assert diary["text"] == "a file from before\n", diary

    pc.start("this", refuses)
    print("PASS a copy without a number does not run, and the home stays", flush=True)


def newer(pc):
    pc.start("this", closes)
    pc.install(pc.args.newer)
    pc.start("newer", lambda d: (by_hand(d, "notes", "Typed abc"), by_hand(d, "letters", "Typed xy", ["Typed abc"]),
                                 d.type("Typed abc", "d")))
    print("PASS a copy goes on under another CranOS with the same number", flush=True)


def early(pc):
    disk = pc.fault_disk(pc.disk)

    def ends(d):
        d.wait("the end of the program", lambda: not d.get("/vm/window").get("sessions"), 60)
        d.saves(1)

    def case(d):
        d.open("notes")
        d.shows(NEW)
        d.type(NEW, "abc")
        d.close("notes")
        ends(d)
        disk.hold["write"] = None
        d.open("notes")
        d.wait("the removal of the copy", lambda: "write" not in disk.hold and not d.copies(), 60)
        d.close("notes")
        disk.release.set()
        ends(d)
        print("PASS a close while the copy leaves the store gives the memory back", flush=True)
        for wait in (0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6):
            d.open("notes")
            time.sleep(wait)
            d.close("notes")
            ends(d)
        by_hand(d, "notes", "Typed abc")
        assert d.new_starts() == 1
        print("PASS a close at each moment of the return keeps the memory", flush=True)

    pc.start("early", case, disk=disk.uri)
    disk.close()


CASES = {case.__name__: case
         for case in (normal, power, stale, full, room, image, missing, layout, older, newer, early)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ("efi", "kernel", "storage-kernel", "initrd", "bundle", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--other-layout", type=Path, help="this CranOS with another GUEST_LAYOUT")
    parser.add_argument("--older", type=Path, help="a CranOS from before GUEST_LAYOUT")
    parser.add_argument("--newer", type=Path, help="another CranOS with the same GUEST_LAYOUT")
    parser.add_argument("--case", action="append", choices=CASES, help="without it all cases run")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    given = dict(layout=args.other_layout, older=args.older, newer=args.newer)
    cases = args.case or [name for name in CASES if given.get(name, True)]
    for name in cases:
        print(f"--- {name}", flush=True)
        with tempfile.TemporaryDirectory(prefix="cranos-reopen-") as directory:
            CASES[name](Computer(Path(directory), args))
    print("PASS REOPEN", flush=True)


if __name__ == "__main__":
    main()
