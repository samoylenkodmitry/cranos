#!/usr/bin/env python3
"""Boot Linux programs, close them and quit them.

A close keeps the memory of a program, so all its windows come back. "Quit" forgets this memory. A
program that hangs ends after "Force Quit", also one of two programs in a guest. A program whose
memory CranOS cannot keep gets the close request and stays open while it asks. This also holds for a
program that uses the graphics card itself. An X11 program that takes no close request ends at once. A
guest of an older image ends after its last window. It needs the same tools as
test_guest_windows_boot.py."""
import time

from linux_guest import start_entry
from test_dock_boot import Dock
from test_guest_windows_boot import SHARED, START, run, wait_windows, windows
from test_rust_app import Desktop
from test_shell_boot import TEARDOWN, turns_off

THREE, KEEPS, OLD = range(3)
MUTE, ASKS = range(2)
HIDES, BARE = range(2)
FLAG = "#define SURFACE_META_RESTORES 16ULL"
OPENS_CARD = "9</dev/dri/card1"
NO_COPY = "CranOS cannot keep the memory, because the program '{}' in the container holds the graphics card"


def without_flag(source):
    """The display server of an older image does not say that each window comes back once."""
    assert source.count(FLAG) == 1
    return source.replace(FLAG, "#define SURFACE_META_RESTORES 0ULL")


def ignores_close(source):
    """The X11 bridge of an older image does not know the event of a close."""
    flag, event = "#define SURFACE_META_ASKS 8ULL", "            case 9:\n                if (!a)\n"
    assert source.count(flag) == source.count(event) == 1
    return source.replace(flag, "#define SURFACE_META_ASKS 0ULL").replace(event, event.replace("9", "99"))


class Person(Desktop):
    def __init__(self, client, log_path, capture):
        super().__init__(client, capture)
        self.log_path, self.dock = log_path, Dock(self)

    def wait(self, label, ready, timeout=30):
        end = time.monotonic() + timeout
        while not (found := ready()):
            log = self.log_path.read_text(errors="replace")[-1500:]
            assert time.monotonic() < end, (label, windows(self), log)
            time.sleep(0.1)
        return found

    def titles(self):
        return sorted(w["title"] for w in windows(self).values())

    def key(self, code):
        self.post("/input", dict(type="key", code=code))

    def panel(self, button):
        return [c for c in self.controls() if c["tag"].startswith(f"session-end:{button}")]

    def quit_menu(self):
        self.press(tag="bar:app")
        self.press(tag="menu:quit")

    def keep(self, *programs):
        """Only a program that a person keeps in the dock has one icon with "Quit" there."""
        self.post("/config", {"dock": [f"container:desktop/{program}" for program in programs]})

    def quit_dock(self, program):
        self.dock.menu(f"dock:container:desktop/{program}")
        self.dock.choose("item:quit")

    def force(self):
        self.wait("the question", lambda: self.panel("anyway"))
        assert [c["label"] for c in self.panel("anyway")] == ["Force Quit"]
        self.screen("force-quit")
        self.click(self.center(self.panel("anyway")[0]))


def exercise(client, log_path, capture):
    d = Person(client, log_path, capture)
    wait, titles, key, panel, quit_menu = d.wait, d.titles, d.key, d.panel, d.quit_menu

    def saved():
        return d.get("/vm/snapshots")["snapshots"]

    def close(session):
        d.post("/desktop", dict(action="close", app="guest", surface_id=session))

    def ends(session):
        wait("the program ends", lambda: session not in {
            s["surface_id"] for s in d.get("/vm/window").get("sessions", [])})

    # 1. All windows come back.
    session = start_entry(d, THREE)
    wait_windows(d, "three windows", lambda ws: len(ws) == 3)
    fresh = titles()
    key("a")
    wait("a key", lambda: titles() != fresh)
    before = titles()
    close(session)
    wait_windows(d, "the end", lambda ws: not ws)
    wait("the saved memory", saved)
    session = start_entry(d, THREE)
    wait_windows(d, "the windows again", lambda ws: len(ws) == 3)
    time.sleep(3)
    assert titles() == before, (before, titles())
    print("PASS a closed program comes back with all its windows", flush=True)

    # 2. "Quit" ends the program in order and forgets its memory. This also holds for a start at once,
    # while the old run still ends.
    quit_menu()
    wait_windows(d, "the end of all windows", lambda ws: not ws)
    old, session = session, start_entry(d, THREE)
    wait_windows(d, "three new windows", lambda ws: len(ws) == 3)
    assert titles() == fresh, titles()
    ends(old)
    assert not saved() and not panel("anyway"), (saved(), panel("anyway"))
    quit_menu()
    ends(session)
    session = start_entry(d, THREE)
    wait_windows(d, "three new windows again", lambda ws: len(ws) == 3)
    assert titles() == fresh, titles()
    quit_menu()
    ends(session)
    print("PASS a program that quits starts fresh", flush=True)

    def silent(button, *labels):
        """Answer the question about a program that does not answer."""
        wait("the question", lambda: panel("anyway"))
        assert tuple(panel(name)[0]["label"] for name in ("anyway", "cancel")) == labels, d.controls()
        d.screen("silent-" + labels[0].lower().replace(" ", "-"))
        d.click(d.center(panel(button)[0]))
        wait("no panel", lambda: not panel("anyway"))

    # 3. CranOS does not keep a program that hangs, because it would hang again at each start. "Wait" changes
    # nothing. "End" ends it, and the next start is fresh.
    session = start_entry(d, KEEPS)
    [window] = wait_windows(d, "one window", lambda ws: len(ws) == 1 and ws)
    fresh = titles()
    key("a")
    wait("a key", lambda: titles() != fresh)
    key("h")
    time.sleep(1)
    close(session)
    silent("cancel", "End", "Wait")
    time.sleep(1)
    assert list(windows(d)) == [window] and not saved(), (windows(d), saved())
    close(session)
    silent("anyway", "End", "Wait")
    ends(session)
    assert not saved(), saved()
    session = start_entry(d, KEEPS)
    wait_windows(d, "a new window", lambda ws: len(ws) == 1)
    assert titles() == fresh, titles()
    print("PASS a program that hangs is not kept, and it starts fresh", flush=True)

    # The program hangs after the copy. "Start New" ends it, forgets its memory and starts it again.
    key("a")
    wait("a key", lambda: titles() != fresh)
    key("j")
    time.sleep(1)
    close(session)
    wait_windows(d, "the end", lambda ws: not ws)
    wait("the saved memory", saved)
    session = start_entry(d, KEEPS)
    wait_windows(d, "the window again", lambda ws: len(ws) == 1)
    assert titles() != fresh, titles()
    silent("anyway", "Start New", "Wait")
    ends(session)
    wait_windows(d, "a new window", lambda ws: len(ws) == 1)
    wait("the title of a new start", lambda: titles() == fresh)
    assert not saved(), saved()
    session = d.get("/vm/window")["surface_id"]
    key("a")
    wait("a key", lambda: titles() != fresh)
    print("PASS a kept program that hangs after its start starts new", flush=True)

    # "Force Quit" helps as before.
    key("h")
    time.sleep(1)
    quit_menu()
    d.force()
    ends(session)
    assert not saved(), saved()
    session = start_entry(d, KEEPS)
    wait_windows(d, "a new window", lambda ws: len(ws) == 1)
    key("a")
    wait("a key", lambda: titles() != fresh)
    print("PASS Force Quit ends a program that hangs and it starts fresh", flush=True)

    # 4. "Cancel" keeps the program. The dock has the same "Quit".
    d.keep("keep")
    d.quit_dock("keep")
    wait("the question", lambda: panel("cancel"))
    d.click(d.center(panel("cancel")[0]))
    wait("no panel", lambda: not panel("cancel"))
    before = titles()
    key("a")
    wait("a key after Cancel", lambda: titles() != before)
    d.quit_dock("keep")
    key("q")
    ends(session)
    print("PASS Cancel keeps the program, and it can quit later", flush=True)

    # 5. CranOS cannot keep the memory of this program. A close must not lose its work.
    session = start_entry(d, OLD)
    wait_windows(d, "the window of the older image", lambda ws: len(ws) == 1)
    close(session)
    time.sleep(4)
    before = titles()
    assert len(before) == 1, "the program ended without a question"
    key("a")
    wait("a key after the close", lambda: titles() != before)
    key("q")
    ends(session)
    assert not saved(), saved()
    print("PASS a program without saved memory can ask before it ends", flush=True)


def shared_guest(client, log_path, capture):
    """One of two programs in a guest hangs. The other one goes on."""
    d = Person(client, log_path, capture)

    def spawn(program):
        reply = d.post("/zygote/spawn", {"group": "pair", "program": program, "label": program.title()})
        assert reply["ok"], reply

    def ready():
        return any(g["ready"] for g in d.get("/zygote/status")["groups"])

    d.post("/zygote/warm", {"group": "pair", "image": "desktop", "venus": False, "web": False})
    d.wait("the shared guest", ready, timeout=60)
    spawn("fine")
    [fine] = wait_windows(d, "the first program", lambda ws: len(ws) == 1 and ws)
    d.keep("fine", "stuck")
    for quits in (d.quit_menu, lambda: d.quit_dock("stuck")):
        spawn("stuck")
        both = wait_windows(d, "both programs", lambda ws: len(ws) == 2 and ws)
        [stuck] = both.keys() - {fine}
        wait_windows(d, "the new window in front", lambda ws: ws[stuck]["focused"])
        d.key("h")
        time.sleep(1)
        quits()
        d.force()
        wait_windows(d, "the end of the program that hangs", lambda ws: list(ws) == [fine])
        d.wait("no panel", lambda: not d.panel("anyway"))
        d.press(tag="dock:container:desktop/fine")
        before = d.titles()
        d.key("a")
        d.wait("a key for the other program", lambda: d.titles() != before)
    print("PASS Force Quit ends one of two programs in a guest", flush=True)


def without_request(client, log_path, capture):
    """X11 programs that cannot show a question, because they do not know the close request."""
    d = Person(client, log_path, capture)

    def sessions():
        return {s["surface_id"] for s in d.get("/vm/window").get("sessions", [])}

    def starts(program):
        session = start_entry(d, program)
        d.wait("a picture", lambda: d.get("/vm/window")["frames"], timeout=60)
        time.sleep(1)
        return session

    session = starts(MUTE)
    began = time.monotonic()
    d.quit_menu()
    d.wait("the end of the program", lambda: session not in sessions())
    took = time.monotonic() - began
    assert took < 7, f"the program ended after {took:.0f} s"
    assert "Force Quit" not in str(d.controls()), d.controls()
    print("PASS an X11 program without the close request quits at once", flush=True)

    # One of its two windows takes the request, so the program can have a question.
    session = starts(ASKS)
    d.quit_menu()
    time.sleep(5)
    assert session in sessions(), "the program ended without a question"
    d.force()
    d.wait("the end of the program", lambda: session not in sessions())
    print("PASS an X11 program with one window that takes the request stays open", flush=True)

    starts(MUTE)
    d.press(tag="bar:system")
    d.press(tag="menu:shutdown")
    turns_off(client, log_path, lambda: d.press(tag="restart:confirm"))
    print("PASS an X11 program without the close request does not hold a shutdown", flush=True)


def without_window(client, log_path, capture):
    """A program goes on without a window. Its memory would come back without a window at each start."""
    d = Person(client, log_path, capture)

    def sessions():
        return {s["surface_id"] for s in d.get("/vm/window").get("sessions", [])}

    def saved():
        return d.get("/vm/snapshots")["snapshots"]

    def starts(program):
        session = start_entry(d, program)
        d.wait("a picture", lambda: d.get("/vm/window")["frames"], timeout=60)
        time.sleep(1)
        return session

    def closes(session):
        d.post("/desktop", dict(action="close", app="guest", surface_id=session))
        d.wait("the end of the guest", lambda: session not in sessions())

    session = starts(HIDES)
    d.key("a")
    time.sleep(2)
    assert session in sessions(), "the guest ended without its program"
    closes(session)
    assert not saved() and not d.panel("anyway"), (saved(), d.panel("anyway"))
    print("PASS CranOS keeps no memory of a program without a window", flush=True)

    for program, label in ((HIDES, "with a window"), (BARE, "with a window without a frame")):
        closes(starts(program))
        d.wait("the saved memory", saved)
        session = start_entry(d, program)
        time.sleep(5)
        d.quit_menu()
        d.wait("the end after a quit", lambda: session not in sessions())
        assert not saved(), saved()
        print(f"PASS CranOS keeps the memory of a program {label}", flush=True)


def older_image(client, log_path, capture):
    """The last window of a program is gone, and nothing in its guest ends the guest."""
    d = Person(client, log_path, capture)

    def sessions():
        return {s["surface_id"] for s in d.get("/vm/window").get("sessions", [])}

    session = start_entry(d, 0)
    wait_windows(d, "the window", lambda ws: len(ws) == 1)
    d.post("/desktop", dict(action="close", app="guest", surface_id=session))
    time.sleep(12)
    assert len(windows(d)) == 1 and session in sessions(), "the program ended without a question"
    d.key("q")
    wait_windows(d, "the end of the program", lambda ws: not ws)
    began = time.monotonic()
    d.wait("the end of the guest", lambda: session not in sessions(), timeout=20)
    took = time.monotonic() - began
    assert "[guest-app] 'Keeps old' failed" not in log_path.read_text(errors="replace"), "an error ended it"
    print(f"PASS the guest of an older image ends {took:.1f} s after its last window", flush=True)


def uses_the_card(client, log_path, capture):
    """CranOS learns only after the close that it cannot copy the memory of this program."""
    d = Person(client, log_path, capture)
    session = start_entry(d, 0)
    wait_windows(d, "the window", lambda ws: len(ws) == 1)
    fresh = d.titles()
    d.key("a")
    d.wait("a key", lambda: d.titles() != fresh)
    before = d.titles()
    d.post("/desktop", dict(action="close", app="guest", surface_id=session))
    line = f"[close] Holds: {NO_COPY.format('twins')}"
    d.wait("the reason in the log", lambda: line in log_path.read_text(errors="replace"))
    d.wait("the question", lambda: d.panel("anyway"))
    assert d.titles() == before, ("the unsaved work is gone", before, d.titles())
    d.screen("asks")
    d.click(d.center(d.panel("cancel")[0]))
    d.wait("no panel", lambda: not d.panel("cancel"))
    d.key("a")
    d.wait("a key after the close", lambda: d.titles() != before)
    d.key("q")
    wait_windows(d, "the end of the program", lambda ws: not ws)
    assert not d.get("/vm/snapshots")["snapshots"]
    print("PASS a program that holds the graphics card asks before it ends", flush=True)
    leaves_the_card_alone(d, 1)


def leaves_the_card_alone(d, index):
    """The display server stays in the container, so it must not count as a user of the card."""
    session = start_entry(d, index)
    wait_windows(d, "the window", lambda ws: len(ws) == 1)
    fresh = d.titles()
    d.key("a")
    d.wait("a key", lambda: d.titles() != fresh)
    before = d.titles()
    d.post("/desktop", dict(action="close", app="guest", surface_id=session))
    wait_windows(d, "the end of the program", lambda ws: not ws)
    d.wait("the copy", lambda: d.get("/vm/snapshots")["snapshots"])
    start_entry(d, index)
    wait_windows(d, "the window again", lambda ws: len(ws) == 1)
    assert d.titles() == before, ("the program starts fresh", before, d.titles())
    print("PASS a program keeps its memory on a computer with a graphics card", flush=True)


def uses_the_card_at_a_restart(client, log_path, capture):
    """CranOS cannot ask this program, so a restart waits for the person. This disk has no place for a copy
    of the memory, so CranOS does not try one."""
    d = Person(client, log_path, capture)

    def pictures():
        return d.get("/vm/window")["frames"]

    start_entry(d, 0)
    d.wait("a picture", pictures, timeout=60)
    time.sleep(1)
    reply = d.post("/reboot", {"entry": "0007"})
    assert reply["waiting_for"] == ["Holds"], reply
    time.sleep(10)
    state = d.get("/reboot")
    assert state["active"] and state["waiting_for"] == ["Holds"], state
    assert "CranOS cannot ask it to save its work" in str(state["lines"]), state
    assert TEARDOWN not in log_path.read_text(errors="replace"), "CranOS restarts without a question"
    d.screen("restart")
    d.post("/reboot", {"cancel": True})
    before = pictures()
    d.key("a")
    d.wait("a picture after the restart", lambda: pictures() > before)
    print("PASS a restart waits for a program that holds the graphics card", flush=True)


if __name__ == "__main__":
    run(__doc__, [("twins", "Three"), ("keep", "Keeps"), ("keep-old", "Keeps old")], exercise,
        old_server=without_flag)
    run(__doc__, [("keep-old", "Keeps old")], older_image, old_server=without_flag, bridge_source=ignores_close)
    # A shared guest needs two processors of its own.
    run(__doc__, [("fine+share=pair", "Fine"), ("stuck+share=pair", "Stuck")], shared_guest,
        {"fine": SHARED.replace("{arguments}", "own"), "stuck": SHARED.replace("{arguments}", "keep")}, cpus=4)
    paint = "guest_windows/paint.c"
    run(__doc__, [("mute", "Mute"), ("asks", "Asks")], without_request, allow_reboot=True,
        x11_programs={"mute": (paint, "1", "mute"), "asks": (paint, "2", "asks")})
    run(__doc__, [("hides", "Hides"), ("bare", "Bare")], without_window,
        x11_programs={"hides": (paint, "1", "hides"), "bare": (paint, "2", "bare")})
    run(__doc__, [("held", "Holds"), ("free", "Free")], uses_the_card, card=True,
        scripts={"held": START.replace("{arguments}", f"keep {OPENS_CARD}"),
                 "free": START.replace("{arguments}", "keep")})
    # An older X11 bridge has no close request, so only a restart can keep the memory.
    run(__doc__, [("held", "Holds")], uses_the_card_at_a_restart, bridge_source=ignores_close, card=True,
        x11_programs={"held": (paint, "1", OPENS_CARD)}, allow_reboot=True)
