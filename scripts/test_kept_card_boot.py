#!/usr/bin/env python3
"""Close programs that hold the graphics card and start them again.

The card of a closed program stays in the graphics service with its memory. The program goes on at the next
start. The service of this test draws with the processor (gpu_service/build_software.py), so the test says
nothing about the driver or the speed of a card.

1. A program that draws without a pause goes on three times. Another program gets nothing of its memory.
   The worker of the local model opens the card, computes and leaves beside waiting and open programs.
2. A person ends a waiting program in Settings.
3. No place is free for one more program. The program with the longest wait ends. A program that does not
   close stays open, and the next one ends.
4. The service ends. The programs start new, and the desktop says why.
5. Two programs that share one container wait and go on together. Quit keeps no card.
6. An OpenGL program with its own home folder goes on. A Temporary start of it gets another card, and the
   card of the saved session waits.
7. CranOS prepares programs in a quiet moment, and up to three of them wait with their card. A click goes on with
   the prepared program. The card of a closed program stays, also when its saved memory is worthless. The worker of
   the model, a program in full screen and a start without a free place end the prepared programs at once and
   without a message. A closed program stays then.
8. A person switches "Keep programs after a close" off. The card of the program ends without a message.
9. A restart asks the waiting programs to close. They start new after it, without a message.
10. After a power cut the programs start new, and the desktop says why.

The host needs KVM with nested AMD SVM, the Vulkan headers and a kernel of Arch Linux for the guests.
linux_app/render_initrd.sh makes the file for --initrd from the modules of the same kernel. The service does
not start without these modules.
"""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from linux_guest import start_entry, surfaces
from make_usb_image import build_image
from test_close_copy_boot import wait_for
from test_guest_notices_boot import press_setting
from test_guest_windows_boot import add_files, build_client
from test_pooled_vfs_boot import build_data_disk, build_storage_initrd
from test_rust_app import Desktop
from test_task_boot import probe

HERE = Path(__file__).resolve().parent
# The first program does not close on a request, like a program with an open question.
PROGRAMS = {"stays": "Stays", **{f"cube{n}": f"Cube {n}" for n in range(1, 10)}, "gears": "Gears",
            "wide": "Wide", "pair1": "Pair 1", "pair2": "Pair 2"}
HOME = "/vol0/homes/gears"
PAIR_HOME = "/vol0/homes/pair"
SAVED = ("gears", "pair1", "pair2")
# The program with the picture and the one with the memory check have a card connection each.
START = """#!/bin/bash
/mnt/card_memory &
exec vkcube --wsi wayland
"""
STAYS = "#!/bin/bash\nexec /mnt/card_memory stay\n"
WIDE = "#!/bin/bash\nexec /mnt/card_memory full\n"
# OpenGL works on top of Vulkan in a guest. The service of this test draws with the processor, and Mesa takes such
# a card only with LIBGL_ALWAYS_SOFTWARE. The home counts the starts.
GEARS = """#!/bin/bash
/mnt/card_memory &
starts=0
[[ ! -f $HOME/starts ]] || read -r starts <"$HOME/starts"
echo $((starts + 1)) >"$HOME/starts"
LIBGL_ALWAYS_SOFTWARE=1 exec eglgears_wayland
"""
WINDOW = {"stays": "run=", "wide": "run=", "gears": "eglgears"}
# The program reads 32 MiB of its card memory. This took 1144 ms in the emulator while the memory was uncached.
MOST_READ_MS = 100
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
        return self.waiting(False)

    def prepared(self):
        """The programs that CranOS prepared. Nobody used them yet."""
        return self.waiting(True)

    def waiting(self, prepared):
        return [re.match(r"cards/(\w+)", card["program"])[1] for card in self.service().get("kept", [])
                if card["prepared"] == prepared]

    def windows(self):
        return self.desktop.get("/vm/window").get("v2_windows", [])

    def runs(self):
        return set(re.findall(r"run=(\w+)", " ".join(window["title"] for window in self.windows())))

    def check(self, run=None):
        """The run and the round of a memory check on the screen."""
        titles = [window["title"] for window in self.windows()]
        found = re.findall(r"run=(\w+) round=(\d+) bad=(\d+) foreign=(\d+) read=(\d+)", " ".join(titles))
        assert all(bad == foreign == "0" for _, _, bad, foreign, _ in found), titles
        assert all(int(ms) < MOST_READ_MS for *_, ms in found), f"the memory of the card is not cached: {titles}"
        return next(((own, int(number)) for own, number, *_ in found if run in (None, own)), None)

    def start(self, name, seconds=120, known=(), temporary=False):
        """Start the program. Return its surface and its run. `known` are the runs of other open programs."""
        began = time.monotonic()
        # A Temporary start of a program without a home is the usual one.
        surface = start_entry(self.desktop, list(PROGRAMS).index(name), saved=name in SAVED and not temporary)

        def shown():
            state = self.desktop.get("/vm/window")
            assert surface in surfaces(state), f"the program ended: {self.text()[-3000:]}"
            titles = [w["title"] for w in state.get("v2_windows", []) if w["commit_seq"]]
            runs = [run for run in re.findall(r"run=(\w+)", " ".join(titles)) if run not in known]
            return runs and any(WINDOW.get(name, "vkcube") in title for title in titles) and runs[0]

        run = wait_for("picture and check of the memory", shown, seconds)
        after, first = time.monotonic() - began, self.check(run)[1]
        self.first = first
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

    def container(self, name):
        return self.desktop.get("/config")["catalog"][list(PROGRAMS).index(name)]

    def switch(self, name):
        """Change "Keep programs after a close" of this container like a person."""
        d = self.desktop
        kept = self.container(name)["keep_memory"]
        d.post("/desktop", {"action": "open", "app": "triage"})
        d.press(tag="settings:storage")
        time.sleep(0.5)
        press_setting(d, f"container:edit:{list(PROGRAMS).index(name)}")
        press_setting(d, "container:keep-memory")
        press_setting(d, "container:save")
        d.post("/desktop", {"action": "close", "app": "triage"})
        wait_for("change of the switch", lambda: self.container(name)["keep_memory"] != kept, 10)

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


def model_beside(session, runs):
    """The worker of the local model uses the same service. No program loses its card or its place."""
    def compute():
        answer = session.desktop.post("/vm/card_smoke", {})
        service = session.service()
        assert answer["ok"] and "window=" in answer["smoke"], answer
        assert not service["card_open"] and not service["card_lost"], service

    compute()
    assert session.kept() == ["cube1", "cube2"], session.service()
    surface, run = session.start("cube1", 20)
    assert run == runs["cube1"], f"a new run {run} after {runs['cube1']}"
    compute()
    before = session.check(run)[1]
    wait_for("next check beside the worker", lambda: session.check(run)[1] > before + 1, 30)
    session.close(surface)
    compute()
    # The program with the shorter wait stands last.
    assert session.kept() == ["cube2", "cube1"], session.service()
    for name in ("cube1", "cube2"):
        surface, run = session.start(name, 20)
        assert run == runs[name], f"a new run {run} after {runs[name]}"
        session.close(surface)
    print("PASS the worker of the model computes beside waiting and open programs", flush=True)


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


def shared_container(session):
    d, before = session.desktop, session.kept()
    surface, first = session.start("pair1")
    start_entry(d, list(PROGRAMS).index("pair2"), saved=True,
                wait=lambda: wait_for("second program of the container", lambda: len(session.runs()) == 2, 60))
    both = session.runs()
    assert first in both and surfaces(d.get("/vm/window")) == {surface}, (first, both)
    session.close(surface)
    assert session.kept() == before + ["zygote"], session.service()
    surface, _ = session.start("pair2", 20)
    wait_for("both programs", lambda: session.runs() == both, 20)
    for run in both:
        seen = session.check(run)[1]
        wait_for("next check of the memory", lambda: session.check(run)[1] > seen + 1, 30)
    session.desktop.screen("pair")
    d.post("/desktop", {"action": "quit", "app": "guest", "surface_id": surface})
    session.gone(surface)
    wait_for("end of the card", lambda: session.kept() == before, 20)
    print("PASS two programs of one container go on together with their memory on the card", flush=True)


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
    before = session.kept()
    surface, other = session.start("gears", temporary=True)
    assert other != run and session.kept() == before and session.starts() == "1", (run, other, session.kept())
    session.close(surface)
    assert session.kept() == before, (before, session.service())
    surface, again = session.start("gears", 20)
    assert again == run and session.starts() == "1", (run, again, session.starts())
    session.close(surface)
    print("PASS a Temporary start leaves the card of the saved session", flush=True)


def prepare(session):
    """CranOS wants a copy of each program that a person used. The last one comes first."""
    d, before = session.desktop, session.kept()
    assert before[-1] == "gears", before
    # The home is another one now, so the saved memory of the last program has no use any more.
    d.post("/storage/vfs", {"action": "write", "path": f"{HOME}/other", "text": "from the person"})
    began, told = len(session.text()), [session.told(name) for name in PROGRAMS]

    def three():
        wait_for("three prepared programs", lambda: len(session.prepared()) == 3, 240)
        return session.prepared()

    ready = three()
    time.sleep(25)
    names = re.findall(r"\[prepare\] '([^']+)' starts without a window", session.text()[began:])
    print(f"  prepared: {ready}, started: {names}, kept: {session.kept()}", flush=True)
    assert session.prepared() == ready and session.kept() == before and "Gears" not in names, session.service()
    # The card dies with the power, so a copy on the disk has no use.
    state = d.get("/vm/snapshots")
    for name in ready:
        assert any(f"{name}+" in copy["name"] for copy in state["snapshots"]), state
        assert f"{name}+" not in str(state["store"]["slots"]), state["store"]
    print("PASS three programs wait with their card before a person opens them", flush=True)

    # A program counts its rounds from its start. A new one begins with the first round. The preparation has time for
    # five to seven rounds, depending on the load of the host.
    surface, _ = session.start("pair2" if ready[0] == "zygote" else ready[0], 20)
    assert session.first > 3, session.first
    session.close(surface)
    before.append(ready[0])
    assert session.kept() == before, (before, session.service())
    print("PASS a click goes on with the prepared program and its card", flush=True)

    three()
    answer = d.post("/vm/card_smoke", {})
    assert answer["ok"] and not session.prepared() and session.kept() == before, (answer, session.service())
    print("PASS the prepared programs leave the card to the model", flush=True)

    three()
    surface, _ = session.start("wide")
    wait_for("end of the prepared programs", lambda: not session.prepared(), 5)
    assert session.kept() == before, (before, session.service())
    session.close(surface)
    before.append("wide")
    print("PASS a program in full screen gets the whole card", flush=True)

    ready = three()
    unused = [name for name in PROGRAMS if name.startswith("cube") and name not in ready + before]
    while session.prepared() == ready:
        name = unused.pop()
        surface, _ = session.start(name)
        assert session.kept() == before, (before, session.service())
        if session.prepared() == ready:
            session.close(surface)
            before.append(name)
    # The program that a person needs the least goes first, and only one of them.
    assert session.prepared() == ready[:2] and len(before) + 3 == 8, (ready, before, session.service())
    session.close(surface)
    before.append(name)
    assert session.kept() == before, (before, session.service())
    print("PASS a start without a free place ends one prepared program and no closed one", flush=True)

    text = session.text()[began:]
    assert "[kept-card] wake" not in text and told == [session.told(name) for name in PROGRAMS], text[-3000:]
    # The program has a new start, because its files changed. Its old card ends.
    surface, _ = session.start("gears")
    assert session.starts() == "2" and "gears" not in session.kept(), (session.starts(), session.service())
    session.close(surface)
    print("PASS nothing wakes a prepared program or tells about its end", flush=True)


def switch_off(session):
    waiting, told = session.kept(), session.told("cube1")
    assert "cube1" in waiting and "gears" in waiting, waiting
    session.switch("cube1")
    wait_for("end of the card", lambda: session.kept() == [name for name in waiting if name != "cube1"], 20)
    surface, run = session.start("cube1")
    session.close(surface)
    assert "cube1" not in session.kept(), session.service()
    session.switch("cube1")
    surface, new = session.start("cube1")
    session.close(surface)
    assert new != run and "cube1" in session.kept(), (run, new, session.service())
    assert session.told("cube1") == told
    print("PASS the switch for the saved memory also ends the card", flush=True)


def restart(session):
    d = session.desktop
    waiting = session.kept()
    # "zygote" has a shared container.
    assert {"cube1", "gears", "zygote"} <= set(waiting), waiting
    wait_for("a prepared program", session.prepared, 240)
    # The end of the session starts no prepared program.
    ready, woken = [name for name in session.prepared() if name not in waiting], session.text().count("[kept-card] wake")
    told = session.told("cube1") + session.told("gears")
    d.press(tag="bar:system")
    d.press(tag="menu:restart")
    wait_for("question", lambda: d.controls(tag="restart:confirm", reachable=True), 5)
    assert not [c["label"] for c in d.controls() if "will start new" in c["label"]], d.controls()
    d.press(tag="restart:confirm")
    wait_for("restart", lambda: "[reboot] DMA quiesced" in session.text(), 90)
    assert session.told("cube1") + session.told("gears") == told
    wakes = session.text().split("[kept-card] wake")[woken + 1:]
    for name in waiting:
        assert sum(wake.startswith(f" 'cards/{name}+") for wake in wakes) == 1, (name, wakes)
    assert ready and not [wake for wake in wakes if any(wake.startswith(f" 'cards/{name}+") for name in ready)], wakes
    print("PASS a restart wakes the waiting programs and asks them to close", flush=True)


def first_boot(session):
    runs = go_on(session)
    model_beside(session, runs)
    end_in_settings(session, runs)
    full_card(session)
    lose_service(session)
    shared_container(session)
    open_gl_and_home(session)
    prepare(session)
    switch_off(session)
    restart(session)


def second_boot(session):
    copies = session.desktop.get("/vm/snapshots")
    assert not re.search("cube|gears", str(copies["store"]["slots"])), copies["store"]
    runs = {}
    for name in ("cube1", "gears"):
        surface, runs[name] = session.start(name)
        session.close(surface)
    assert session.starts() == "3" and not session.told("gears"), session.starts()
    # The program with a home and without a session is the next one for a preparation.
    surface, _ = session.start("pair2")
    session.desktop.post("/desktop", {"action": "quit", "app": "guest", "surface_id": surface})
    session.gone(surface)
    wait_for("prepared program with a home", lambda: "zygote" in session.prepared(), 120)
    wait_for("copy on the disk", lambda: not session.desktop.get("/vm/snapshots")["saving"], 120)
    print(f"  the power fails while {session.kept()} and the prepared {session.prepared()} wait", flush=True)
    return runs


def third_boot(session, before):
    for name, number in (("cube1", "3"), ("gears", "4")):
        wait_for("message", lambda: session.told(name), 60)
        surface, run = session.start(name)
        assert run != before[name]
        session.close(surface)
        surface, again = session.start(name, 20)
        assert again == run and session.starts() == number, session.starts()
        session.close(surface)
    told = [name for name in PROGRAMS if session.told(name)]
    assert told == ["cube1", "gears"], told
    print("PASS after a power cut the program starts new, and the desktop says why", flush=True)


def options(text):
    parser = argparse.ArgumentParser(description=text, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "kernel", "initrd", "image", "service", "capture"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--work", type=Path, help="folder for the temporary disks")
    parser.add_argument("--store", type=int, default=3072, help="MiB for the memory of closed programs on the disk")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    return args


def build_disks(tmp, args, rows, homes, more_files=None):
    """`rows`: the options and the label of each program. `more_files`: other files of the image by their path."""
    checker = build_client(tmp, HERE / "test_card_memory.c", ("-lvulkan",))
    (tmp / "cube.sh").write_text(START)
    (tmp / "stays.sh").write_text(STAYS)
    (tmp / "wide.sh").write_text(WIDE)
    (tmp / "gears.sh").write_text(GEARS)
    # The programs of a shared container reach their home through this service.
    folders, mark = tmp / "vfs_ro", tmp / "mark"
    subprocess.run(["cc", "-O2", str(HERE / "linux_app/vfs_ro.c"), "-o", str(folders)], check=True)
    mark.write_text("1\n")
    scripts = {"stays": "stays.sh", "wide": "wide.sh", "gears": "gears.sh"}
    image = tmp / "cards.img"
    shutil.copyfile(args.image, image)
    add_files(image, {"/card_memory": checker, "/usr/bin/eglgears_wayland": Path("/usr/bin/eglgears_wayland"),
                      "/vfs_ro": folders, "/etc/cran-vfs-ro-v1": mark, "/etc/cran-vfs-daemon-v1": mark, **{
        f"/apps/{name}.sh": tmp / scripts.get(name, "cube.sh") for name in rows}, **(more_files or {})})
    (tmp / "more/cranos").mkdir(parents=True)
    for home in homes:
        (tmp / "more" / home.removeprefix("/vol0/")).mkdir(parents=True)
    shutil.copyfile(args.service, tmp / "more/cranos/software-gpu-service.img")
    store = tmp / "snapshots.img"
    with store.open("wb") as file:
        for _ in range(args.store):
            file.write(b"\1" * (1 << 20))
    build_data_disk(image, tmp / "data.img", tmp / "root", args.kernel, args.kernel, extra=tmp / "more", store=store)
    shutil.rmtree(tmp / "root")
    store.unlink()
    build_storage_initrd(tmp / "STORAGE.CPO")
    # The second program of the container takes the home of the first one.
    (tmp / "LINUX.CFG").write_text("".join(
        f"{'#group-home' + chr(10) if name == 'pair2' else ''}cards {name}+render=venus{more} {label}\n"
        for name, (more, label) in rows.items()))
    build_image(str(args.efi), str(tmp / "esp.img"), None, extra_esp_files=[
        ("CRANOSBL.CPO", str(args.initrd)), ("LINUX.CFG", str(tmp / "LINUX.CFG")),
        ("STORAGE.CPO", str(tmp / "STORAGE.CPO"))])


def boot(tmp, args, name, case, *more, **computer):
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
        return probe(tmp, tmp / "esp.img", model_disk=tmp / "data.img", memory_mib=16384, cpus=8, exercise=exercise,
                     **computer)
    finally:
        shutil.copyfile(tmp / "serial.log", args.capture / f"{name}.log")


def main():
    args = options(__doc__)
    more = {"gears": f"+home=dir:{HOME}", "pair1": f"+share=pair+home=dir:{PAIR_HOME}", "pair2": "+share=pair"}
    with tempfile.TemporaryDirectory(prefix="cranos-card-", dir=args.work) as directory:
        tmp = Path(directory)
        build_disks(tmp, args, {name: (more.get(name, ""), label) for name, label in PROGRAMS.items()}, (HOME, PAIR_HOME))
        boot(tmp, args, "first", first_boot)
        runs = boot(tmp, args, "second", second_boot)
        boot(tmp, args, "third", third_boot, runs)
    print("PASS KEPT CARD")


if __name__ == "__main__":
    main()
