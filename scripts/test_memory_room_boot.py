#!/usr/bin/env python3
"""Open Linux programs on a computer with 4 GiB until the memory is not enough for one more.

The refused program starts nothing and ends nothing. A panel names the missing memory and shows the
open programs. Then each open program takes 200 MiB more, and all of them still work. The person quits
programs in the list until the refused one starts. It needs the same tools as test_guest_windows_boot.py."""
import re
import time

from linux_guest import start_entry
from test_close_boot import Person
from test_guest_windows_boot import START, run, windows

# More than the start of all programs until the refusal.
REST = 150
GROWS = START.replace("{arguments}", "own").replace("\n", f"""
(sleep {REST}; for ((i = 0; i < 200; i++)); do printf '%1048576s' ''; done | tail -c 200M | sleep 1000) &
""", 1)
REFUSED = "Grows cannot start"


class Memory(Person):
    def sessions(self):
        return {s["surface_id"] for s in self.get("/vm/window").get("sessions", [])}

    def refusal(self):
        """The text of the panel for a program that did not start."""
        labels = [c["label"] for c in self.controls()]
        return next((label for label in labels if label.startswith("It needs ")), None) if REFUSED in labels else None

    def free_mib(self):
        return self.get("/vm/snapshots")["free_bytes"] >> 20

    def shows_programs(self):
        """Click "Show Open Programs". The panel goes away."""
        self.click(self.center(next(c for c in self.controls(clickable=True) if c["tag"].startswith("ended:open:"))))
        self.wait("no panel", lambda: not self.refusal())

    def open_one(self):
        """Start the program. Return its session, or None for a refusal."""
        def drawn():
            return sum(w["picture_w"] > 0 for w in windows(self).values())
        known, before = self.sessions(), drawn()

        def answer():
            return self.refusal() or drawn() > before and self.sessions() - known
        found = start_entry(self, 0, wait=lambda: self.wait("a window or a panel", answer, 60))
        return None if isinstance(found, str) else found.pop()


def exercise(client, log_path, capture):
    d = Memory(client, log_path, capture)
    began = time.monotonic()
    running = []
    while (session := d.open_one()) is not None:
        running.append(session)
        print(f"program {len(running)} after {time.monotonic() - began:.0f} s, {d.free_mib()} MiB are free", flush=True)
        assert len(running) < 32, "no refusal"
    text = d.refusal()
    d.screen("refused")
    print(f"program {len(running) + 1}: {text}", flush=True)
    assert re.match(r"It needs [\d.]+ [MG]B more memory\. Quit a program", text), text
    assert len(running) >= 2 and d.sessions() == set(running), (running, d.sessions())
    assert time.monotonic() - began < REST, "the first program grew before the refusal"
    print(f"PASS the desktop refuses program {len(running) + 1} and ends nothing", flush=True)

    d.shows_programs()
    for session in running:
        d.wait("the open programs", lambda: d.controls(tag=f"guest:resume:{session}"))
    assert not d.refusal(), d.refusal()
    d.screen("open-programs")
    print("PASS the panel shows the open programs", flush=True)

    before = d.free_mib()
    time.sleep(REST + 30)
    log = log_path.read_text(errors="replace")
    print(f"{before} MiB were free, {d.free_mib()} MiB are free after the growth", flush=True)
    assert d.free_mib() < before - 150 * len(running), "the programs did not grow"
    assert d.sessions() == set(running), (running, d.sessions(), log[-1500:])
    print(f"PASS {len(running)} programs grow at the same time and none ends", flush=True)

    # A small program gives less memory back than a new one can need, so one Quit is not always enough.
    ended = 0
    while (session := d.open_one()) is None:
        print(f"after {ended} ended programs: {d.refusal()}", flush=True)
        assert ended < 3 and len(running) > 1, "the memory of the ended programs does not come back"
        assert d.sessions() == set(running), (running, d.sessions())
        d.shows_programs()
        gone = running.pop(0)
        d.click(d.center(d.control(tag=f"guest:quit:{gone}", clickable=True)))
        d.wait("the end of one program", lambda: gone not in d.sessions())
        ended += 1
    assert ended, "the refusal went away without the end of a program"
    assert d.sessions() == {*running, session}, d.sessions()
    print(f"PASS the refused program starts after the end of {ended} others", flush=True)


if __name__ == "__main__":
    run(__doc__, [("grows", "Grows")], exercise, {"grows": GROWS}, cpus=4, memory_mib=4096)
