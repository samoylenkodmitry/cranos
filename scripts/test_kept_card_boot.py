#!/usr/bin/env python3
"""Close programs that hold the graphics card and start them again.

The card of a closed program stays in the graphics service with its memory. The program goes on at the next
start. The service of this test draws with the processor (gpu_service/build_software.py), so the test says
nothing about the driver or the speed of a card.

1. A program that draws without a pause goes on three times. Another program gets nothing of its memory.
2. A person ends a waiting program in Settings.
3. No place is free for one more program. The program with the longest wait ends. A program that does not
   close stays open, and the next one ends.
4. The service ends. The programs start new, and the desktop says why.
5. An OpenGL program with its own home folder goes on.
6. A restart asks the waiting programs to close. They start new after it, without a message.
7. After a power cut the programs start new, and the desktop says why.

The host needs KVM with nested AMD SVM, the Vulkan headers and the kernel of the guests.
"""
import argparse
from pathlib import Path
import re
import shutil
import tempfile
import time

from cranos_ctl import CranosClient
from linux_guest import start_entry, surfaces
from make_usb_image import build_image
from test_close_copy_boot import wait_for
from test_guest_windows_boot import add_files, build_client
from test_pooled_vfs_boot import build_data_disk, build_storage_initrd
from test_rust_app import Desktop
from test_task_boot import probe

HERE = Path(__file__).resolve().parent
# The first program does not close on a request, like a program with an open question.
PROGRAMS = {"stays": "Stays", **{f"cube{n}": f"Cube {n}" for n in range(1, 10)}, "gears": "Gears"}
HOME = "/vol0/homes/gears"
# The program with the picture and the one with the memory check have a card connection each.
START = """#!/bin/bash
/mnt/card_memory &
exec vkcube --wsi wayland
"""
STAYS = "#!/bin/bash\nexec /mnt/card_memory stay\n"
# OpenGL works on top of Vulkan in a guest. The home counts the starts.
GEARS = """#!/bin/bash
/mnt/card_memory &
starts=0
[[ ! -f $HOME/starts ]] || read -r starts <"$HOME/starts"
echo $((starts + 1)) >"$HOME/starts"
exec eglgears_wayland
"""
WINDOW = {"stays": "run=", "gears": "eglgears"}
NEW = "CranOS could not keep the picture memory of {}. It starts new."


class Session:
    def __init__(self, port, log, capture):
        self.desktop = Desktop(CranosClient("127.0.0.1", port), capture)
        self.log = log

    def text(self):
        return self.log.read_text(errors="replace")

    def service(self):
        return self.desktop.get("/gpu/service/status")

    def kept(self):
        """The programs that wait with their card, the longest wait first."""
        return [re.match(r"cards/(\w+)\+venus", card["program"])[1] for card in self.service().get("kept", [])]

    def windows(self):
        return self.desktop.get("/vm/window").get("v2_windows", [])

    def check(self, run=None):
        """The run and the round of a memory check on the screen."""
        titles = [window["title"] for window in self.windows()]
        found = re.findall(r"run=(\w+) round=(\d+) bad=(\d+) foreign=(\d+)", " ".join(titles))
        assert all(bad == foreign == "0" for _, _, bad, foreign in found), titles
        return next(((own, int(number)) for own, number, _, _ in found if run in (None, own)), None)

    def start(self, name, seconds=120, known=()):
        """Start the program. Return its surface and its run. `known` are the runs of other open programs."""
        began = time.monotonic()
        surface = start_entry(self.desktop, list(PROGRAMS).index(name))

        def shown():
            state = self.desktop.get("/vm/window")
            assert surface in surfaces(state), f"the program ended: {self.text()[-3000:]}"
            titles = [w["title"] for w in state.get("v2_windows", []) if w["commit_seq"]]
            runs = [run for run in re.findall(r"run=(\w+)", " ".join(titles)) if run not in known]
            return runs and any(WINDOW.get(name, "vkcube") in title for title in titles) and runs[0]

        run = wait_for("picture and check of the memory", shown, seconds)
        after, first = time.monotonic() - began, self.check(run)[1]
        wait_for("next check of the memory", lambda: self.check(run)[1] > first + 1, 30)
        print(f"  {name}: a picture and the first check after {after:.2f} s, run {run}, round {first}", flush=True)
        return surface, run

    def gone(self, surface, seconds=30):
        wait_for("end of the program", lambda: surface not in surfaces(self.desktop.get("/vm/window")), seconds)

    def close(self, surface):
        # Only the program in front takes a close.
        self.desktop.post("/desktop", {"action": "focus", "app": "guest", "surface_id": surface})
        began = time.monotonic()
        self.desktop.post("/desktop", {"action": "close", "app": "guest", "surface_id": surface})
        self.gone(surface)
        print(f"  closed after {time.monotonic() - began:.2f} s, waiting: {self.kept()}", flush=True)

    def starts(self):
        return self.desktop.post("/storage/vfs", {"action": "read", "path": f"{HOME}/starts"})["text"].strip()

    def picture(self, title):
        return next(w["commit_seq"] for w in self.windows() if title in w["title"])

    def told(self, name):
        return self.text().count(NEW.format(PROGRAMS[name]))


def go_on(session):
    runs = {}
    surface, runs["cube1"] = session.start("cube1")
    time.sleep(3)
    for turn in range(3):
        session.close(surface)
        assert session.kept() == ["cube1"], session.service()
        surface, run = session.start("cube1", 20)
        assert run == runs["cube1"], f"a new run {run} after {runs['cube1']}"
        session.desktop.screen(f"again-{turn}")
    session.close(surface)
    print("PASS a program goes on with its card three times", flush=True)
    surface, runs["cube2"] = session.start("cube2")
    assert runs["cube2"] != runs["cube1"]
    session.close(surface)
    assert session.kept() == ["cube1", "cube2"], session.service()
    both = [session.start(name, 20) for name in ("cube1",)]
    both.append(session.start("cube2", 20, known=(runs["cube1"],)))
    assert [run for _, run in both] == [runs["cube1"], runs["cube2"]], (both, runs)
    for surface, _ in both:
        session.close(surface)
    print("PASS two programs wait and go on together with their own memory", flush=True)
    return runs


def end_in_settings(session, runs):
    d = session.desktop
    d.post("/desktop", {"action": "open", "app": "triage"})
    d.press(tag="settings:storage")
    d.screen("settings")
    waiting = session.kept()
    d.press(tag=f"card:end:{waiting.index('cube2')}")
    wait_for("end of the waiting program", lambda: session.kept() == ["cube1"], 40)
    wait_for("end of its guest", lambda: not surfaces(d.get("/vm/window")), 20)
    d.post("/desktop", {"action": "close", "app": "triage"})
    surface, run = session.start("cube2")
    assert run != runs["cube2"], "the ended program went on"
    session.close(surface)
    print("PASS a person ends a waiting program in Settings", flush=True)


def full_card(session):
    """Programs wait until a start needs a place. The first one does not close and must stay."""
    while kept := session.kept():
        session.close(session.start(kept[0], 20)[0])
        break
    surface, stays = session.start("stays")
    session.close(surface)
    runs = [stays]
    for name in ("cube1", "cube2"):
        surface, run = session.start(name, 20)
        session.close(surface)
        runs.append(run)
    order = session.kept()
    assert order == ["stays", "cube1", "cube2"], order
    number = 3
    while True:
        surface, run = session.start(f"cube{number}", known=runs)
        waiting = session.kept()
        if waiting[:1] != ["stays"]:
            break
        session.close(surface)
        runs.append(run)
        number += 1
        assert number < 10, waiting
    # The program without an answer is open on the screen. The next one made the place.
    assert "stays" not in waiting and "cube1" not in waiting and waiting[0] == "cube2", waiting
    assert session.check(stays), session.windows()
    left = surfaces(session.desktop.get("/vm/window"))
    assert len(left) == 2 and not session.check(runs[1]), (left, session.windows())
    session.desktop.screen("full")
    print(f"PASS program {number + 1} got a place. A program with a question stays open", flush=True)
    session.close(surface)
    for own in surfaces(session.desktop.get("/vm/window")):
        session.close(own)
    # CranOS has asked this program to end, so its close keeps nothing.
    wait_for("end of the program with the question", lambda: "stays" not in session.kept(), 5)
    print(f"  waiting: {session.kept()}", flush=True)


def lose_service(session):
    waiting = session.kept()
    assert waiting
    session.desktop.post("/gpu/service/stop", {"force": True})
    wait_for("end of all waiting programs", lambda: not session.kept(), 30)
    wait_for("message", lambda: all(session.told(name) for name in waiting), 10)
    left = [copy["name"] for copy in session.desktop.get("/vm/snapshots")["snapshots"] if "cube" in copy["name"]]
    assert not left, left
    surface, _ = session.start("cube1")
    session.close(surface)
    print("PASS the end of the service ends the waiting programs, and the desktop says so", flush=True)


def open_gl_and_home(session):
    surface, run = session.start("gears")
    assert session.starts() == "1"
    session.close(surface)
    assert "gears" in session.kept(), session.service()
    surface, again = session.start("gears", 20)
    seen = session.picture("eglgears")
    wait_for("new pictures of the OpenGL program", lambda: session.picture("eglgears") > seen + 20, 30)
    assert again == run and session.starts() == "1", (run, again, session.starts())
    session.desktop.screen("gears")
    session.close(surface)
    print("PASS an OpenGL program with a home goes on", flush=True)


def restart(session):
    d = session.desktop
    waiting = session.kept()
    assert "cube1" in waiting and "gears" in waiting, waiting
    told = session.told("cube1") + session.told("gears")
    d.press(tag="bar:system")
    d.press(tag="menu:restart")
    wait_for("question", lambda: d.controls(tag="restart:confirm", reachable=True), 5)
    assert not [c["label"] for c in d.controls() if "will start new" in c["label"]], d.controls()
    d.press(tag="restart:confirm")
    wait_for("restart", lambda: "[reboot] DMA quiesced" in session.text(), 90)
    assert session.told("cube1") + session.told("gears") == told
    for name in ("cube1", "gears"):
        assert f"wake 'cards/{name}+" in session.text(), session.text()[-3000:]
    print("PASS a restart wakes the waiting programs and asks them to close", flush=True)


def first_boot(session):
    runs = go_on(session)
    end_in_settings(session, runs)
    full_card(session)
    lose_service(session)
    open_gl_and_home(session)
    restart(session)


def second_boot(session):
    copies = session.desktop.get("/vm/snapshots")
    assert not re.search("cube|gears", str(copies["store"]["slots"])), copies["store"]
    runs = {}
    for name in ("cube1", "gears"):
        surface, runs[name] = session.start(name)
        session.close(surface)
    assert session.starts() == "2" and not session.told("gears"), session.starts()
    wait_for("copy on the disk", lambda: not session.desktop.get("/vm/snapshots")["saving"], 120)
    print("  the power fails while the program waits", flush=True)
    return runs


def third_boot(session, before):
    for name, number in (("cube1", "2"), ("gears", "3")):
        wait_for("message", lambda: session.told(name), 60)
        surface, run = session.start(name)
        assert run != before[name]
        session.close(surface)
        surface, again = session.start(name, 20)
        assert again == run and session.starts() == number, session.starts()
        session.close(surface)
    print("PASS after a power cut the program starts new, and the desktop says why", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "kernel", "initrd", "image", "service", "capture"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--work", type=Path, help="folder for the temporary disks")
    parser.add_argument("--store", type=int, default=3072, help="MiB for the memory of closed programs on the disk")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-card-", dir=args.work) as directory:
        tmp = Path(directory)
        checker = build_client(tmp, HERE / "test_card_memory.c", ("-lvulkan",))
        (tmp / "cube.sh").write_text(START)
        (tmp / "stays.sh").write_text(STAYS)
        (tmp / "gears.sh").write_text(GEARS)
        scripts = {"stays": "stays.sh", "gears": "gears.sh"}
        image = tmp / "cards.img"
        shutil.copyfile(args.image, image)
        add_files(image, {"/card_memory": checker, "/usr/bin/eglgears_wayland": Path("/usr/bin/eglgears_wayland"), **{
            f"/apps/{name}.sh": tmp / scripts.get(name, "cube.sh") for name in PROGRAMS}})
        (tmp / "more/cranos").mkdir(parents=True)
        (tmp / "more" / HOME.removeprefix("/vol0/")).mkdir(parents=True)
        shutil.copyfile(args.service, tmp / "more/cranos/software-gpu-service.img")
        store = tmp / "snapshots.img"
        with store.open("wb") as file:
            for _ in range(args.store):
                file.write(b"\1" * (1 << 20))
        build_data_disk(image, tmp / "data.img", tmp / "root", args.kernel, args.kernel, extra=tmp / "more", store=store)
        shutil.rmtree(tmp / "root")
        store.unlink()
        build_storage_initrd(tmp / "STORAGE.CPO")
        (tmp / "LINUX.CFG").write_text("".join(
            f"cards {name}+render=venus{f'+home=dir:{HOME}' if name == 'gears' else ''} {label}\n"
            for name, label in PROGRAMS.items()))
        build_image(str(args.efi), str(tmp / "esp.img"), None, extra_esp_files=[
            ("CRANOSBL.CPO", str(args.initrd)), ("LINUX.CFG", str(tmp / "LINUX.CFG")),
            ("STORAGE.CPO", str(tmp / "STORAGE.CPO"))])

        def boot(name, case, *more):
            print(f"--- {name}", flush=True)

            def exercise(port):
                session = Session(port, tmp / "serial.log", args.capture)
                try:
                    return case(session, *more)
                except BaseException:
                    (args.capture / f"{name}-state.txt").write_text(
                        f"{session.desktop.get('/vm/window')}\n{session.service()}\n")
                    session.desktop.screen(f"{name}-failed", settle=0)
                    raise

            try:
                return probe(tmp, tmp / "esp.img", model_disk=tmp / "data.img", memory_mib=16384, cpus=8,
                             exercise=exercise)
            finally:
                shutil.copyfile(tmp / "serial.log", args.capture / f"{name}.log")

        boot("first", first_boot)
        runs = boot("second", second_boot)
        boot("third", third_boot, runs)
    print("PASS KEPT CARD")


if __name__ == "__main__":
    main()
