#!/usr/bin/env python3
"""Leave the computer alone until its display turns off. The programs go on.

A key that turns the display on reaches no program. A close and a start work behind the black picture.
A full screen program keeps the display on.
It needs the same tools as test_guest_windows_boot.py."""
import time

from linux_guest import start_entry
from test_guest_windows_boot import run, wait_windows, windows
from test_lock_boot import settings
from test_rust_app import Desktop


def exercise(client, log_path, capture):
    d = Desktop(client, capture)

    def wait(label, ready, timeout=30):
        end = time.monotonic() + timeout
        while not (found := ready()):
            assert time.monotonic() < end, (label, windows(d), log_path.read_text(errors="replace")[-1500:])
            time.sleep(0.2)
        return found

    def is_dark():
        return bool(d.controls(tag="display:off"))

    def titles():
        return sorted(w["title"] for w in windows(d).values())

    def key(code):
        d.post("/input", dict(type="key", code=code))

    session = start_entry(d, 0, saved=True)
    wait_windows(d, "three windows", lambda ws: len(ws) == 3)
    before = titles()
    wait("the dark display", is_dark, timeout=240)
    key("a")
    wait("the picture", lambda: not is_dark())
    time.sleep(1)
    assert titles() == before, ("the first key went to a program", titles())
    key("a")
    wait("the second key", lambda: titles() != before)
    print("PASS the first key only turns the display on", flush=True)

    before = titles()
    wait("the dark display again", is_dark, timeout=240)
    d.post("/desktop", dict(action="close", app="guest", surface_id=session))
    wait("the saved memory", lambda: d.get("/vm/snapshots")["snapshots"])
    wait_windows(d, "the end", lambda ws: not ws)
    assert is_dark(), "a close turns the display on"
    start_entry(d, 0, saved=True)
    wait_windows(d, "the windows again", lambda ws: len(ws) == 3)
    assert titles() == before and is_dark(), (before, titles())
    print("PASS a memory copy and a start work while the display is off", flush=True)

    key("a")
    wait("the picture again", lambda: not is_dark())
    start_entry(d, 1)
    host = wait_windows(d, "the window for a film", lambda ws: [i for i, w in ws.items() if "Own" in w["title"]])[0]
    key("f")
    wait_windows(d, "full screen", lambda ws: ws[host]["fullscreen"])
    end = time.monotonic() + 90
    while time.monotonic() < end:
        assert not is_dark(), "the display turned off during a full screen program"
        time.sleep(1)
    key("Escape")
    wait_windows(d, "the small window", lambda ws: not ws[host]["fullscreen"])
    wait("the dark display after the film", is_dark, timeout=240)
    print("PASS a full screen program keeps the display on", flush=True)


if __name__ == "__main__":
    run(__doc__, [("twins", "Three"), ("own-bar", "Film")], exercise, settings=settings("idle.display_min=1\n"))
