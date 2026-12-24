#!/usr/bin/env python3
"""Boot Linux programs, close them and quit them.

A close keeps the memory of a program, so all its windows come back. "Quit" forgets this memory. A
program that hangs ends after "Force Quit". A program whose memory CranOS cannot keep gets the close
request and stays open while it asks. It needs the same tools as test_guest_windows_boot.py."""
import time

from linux_guest import start_entry
from test_guest_windows_boot import run, wait_windows, windows
from test_rust_app import Desktop

THREE, KEEPS, OLD = range(3)
FLAG = "#define SURFACE_META_RESTORES 16ULL"


def without_flag(source):
    """The display server of an older image does not say that each window comes back once."""
    assert source.count(FLAG) == 1
    return source.replace(FLAG, "#define SURFACE_META_RESTORES 0ULL")


def exercise(client, log_path, capture):
    d = Desktop(client, capture)

    def wait(label, ready, timeout=30):
        end = time.monotonic() + timeout
        while not (found := ready()):
            assert time.monotonic() < end, (label, windows(d), log_path.read_text(errors="replace")[-1500:])
            time.sleep(0.1)
        return found

    def titles():
        return sorted(w["title"] for w in windows(d).values())

    def saved():
        return d.get("/vm/snapshots")["snapshots"]

    def key(code):
        d.post("/input", dict(type="key", code=code))

    def close(session):
        d.post("/desktop", dict(action="close", app="guest", surface_id=session))

    def ends(session):
        wait("the program ends", lambda: session not in {
            s["surface_id"] for s in d.get("/vm/window").get("sessions", [])})

    def panel(button):
        return [c for c in d.controls() if c["tag"].startswith(f"session-end:{button}")]

    def quit_menu():
        d.press(tag="bar:app")
        d.press(tag="menu:quit")

    # 1. All windows come back.
    session = start_entry(d, THREE)
    wait_windows(d, "three windows", lambda ws: len(ws) == 3)
    fresh = titles()
    # A program without a first picture ends after 34 s. The pictures of its own windows count too.
    for _ in range(60):
        time.sleep(1)
        assert titles() == fresh, (titles(), log_path.read_text(errors="replace")[-1500:])
    print("PASS a program with own windows stays open", flush=True)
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

    # 2. "Quit" ends the program in order and forgets its memory.
    quit_menu()
    ends(session)
    assert not saved() and not panel("anyway"), (saved(), panel("anyway"))
    session = start_entry(d, THREE)
    wait_windows(d, "three new windows", lambda ws: len(ws) == 3)
    assert titles() == fresh, titles()
    quit_menu()
    ends(session)
    print("PASS a program that quits starts fresh", flush=True)

    # 3. A program that hangs hangs again after a close. "Force Quit" helps.
    session = start_entry(d, KEEPS)
    wait_windows(d, "one window", lambda ws: len(ws) == 1)
    fresh = titles()
    key("h")
    time.sleep(1)
    close(session)
    wait_windows(d, "the end", lambda ws: not ws)
    wait("the saved memory", saved)
    session = start_entry(d, KEEPS)
    wait_windows(d, "the window again", lambda ws: len(ws) == 1)
    key("a")
    time.sleep(2)
    assert titles() == fresh, ("it takes keys again", titles())
    quit_menu()
    wait("the question", lambda: panel("anyway"))
    assert [c["label"] for c in panel("anyway")] == ["Force Quit"]
    d.screen("force-quit")
    d.click(d.center(panel("anyway")[0]))
    ends(session)
    assert not saved(), saved()
    session = start_entry(d, KEEPS)
    wait_windows(d, "a new window", lambda ws: len(ws) == 1)
    key("a")
    wait("a key", lambda: titles() != fresh)
    print("PASS Force Quit ends a program that hangs and it starts fresh", flush=True)

    # 4. "Cancel" keeps the program.
    quit_menu()
    wait("the question", lambda: panel("cancel"))
    d.click(d.center(panel("cancel")[0]))
    wait("no panel", lambda: not panel("cancel"))
    before = titles()
    key("a")
    wait("a key after Cancel", lambda: titles() != before)
    key("q")
    ends(session)
    print("PASS Cancel keeps the program", flush=True)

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


if __name__ == "__main__":
    run(__doc__, [("twins", "Three"), ("keep", "Keeps"), ("keep-old", "Keeps old")], exercise,
        old_server=without_flag)
