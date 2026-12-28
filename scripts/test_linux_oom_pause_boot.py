#!/usr/bin/env python3
"""A Linux program stands still while CranOS has no free memory, and it goes on later (#415 point 114).

Another program holds most of the memory. The program under test then fills more memory than CranOS has:

memory  Its processor writes the memory.
disk    Its disk writes the memory, because the program reads a large file.

The desktop has to name the program, and both programs stay open. Then a click on "Quit" ends the other program, which
needs new memory for its end. The first one goes on, checks each sector of its memory and opens a second window when all
of them are right. A last run ends the program that stands still with "End It".

Requires nested AMD SVM KVM and the same Linux guest tools as `test_memory_room_boot.py`.
"""

from __future__ import annotations

import subprocess
import time

from linux_guest import start_entry
from test_close_boot import Person
from test_guest_windows_boot import HERE, START, add_files, run, windows

MEMORY_MIB, FILE_MIB, HELD_MIB, END_MIB = 900, 850, 850, 12
# CranOS starts a program only when it has memory for the open ones too, so both programs wait before they take memory.
HOLDS_AFTER, FILLS_AFTER = 10, 14
# A second window says that the memory is right. Without it the program ends.
HUNGRY = START.replace("{arguments}", "own").replace("\n", """
(sleep {rest}; if /mnt/hungry {work}; then WAYLAND_DISPLAY=twins-0 exec /mnt/twins own; else kill -9 "$(cat /tmp/cranos-wl.pid)"; fi) &
""", 1)
PROGRAMS = {
    "memory": HUNGRY.replace("{rest}", str(FILLS_AFTER)).replace("{work}", f"anon {MEMORY_MIB} 5"),
    "disk": HUNGRY.replace("{rest}", str(FILLS_AFTER)).replace("{work}", "file /mnt/large 5"),
    # It needs new memory for its end, like a program that saves its files, while the other program takes all of it.
    "holds": HUNGRY.replace("{rest}", str(HOLDS_AFTER)).replace("{work}", f"anon {HELD_MIB} 1000")
    + f"/mnt/hungry anon {END_MIB}\n",
}
LABELS = {"memory": "Fills memory", "disk": "Reads a file", "holds": "Holds memory"}


def change(image, tmp):
    """Add the program and a large file with known content."""
    hungry, large = tmp / "hungry", tmp / "large"
    subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-static", HERE / "guest_memory/hungry.c", "-o", hungry],
                   check=True)
    subprocess.run([hungry, "make", large, str(FILE_MIB)], check=True)
    subprocess.run(["truncate", "-s", f"+{FILE_MIB + 100}M", image], check=True)
    subprocess.run(["e2fsck", "-fp", image], capture_output=True)
    subprocess.run(["resize2fs", image], check=True, capture_output=True)
    add_files(image, {"/hungry": hungry, "/large": large})


class Memory(Person):
    def sessions(self) -> set[int]:
        return {s["surface_id"] for s in self.get("/vm/window").get("sessions", [])}

    def free_mib(self) -> int:
        return self.get("/vm/snapshots")["free_bytes"] >> 20

    def drawn(self) -> int:
        return sum(w["picture_w"] > 0 for w in windows(self).values())

    def standing(self) -> list[str]:
        return [c["label"] for c in self.controls() if "stands still" in c["label"]]

    def open(self, name: str) -> int:
        known, before = self.sessions(), self.drawn()
        found = start_entry(self, list(PROGRAMS).index(name), wait=lambda: self.wait(
            f"window of {name}", lambda: self.drawn() > before and self.sessions() - known, 60))
        return found.pop()

    def end(self, name: str, session: int) -> None:
        self.quit_dock(name)
        panel = f"{LABELS[name]} stands still"
        # The program can stand still before its end too. It then gets memory from the reserve.
        self.wait("memory for the end of the program", lambda: panel not in self.standing(), 5)

        def ended():
            assert panel not in self.standing(), "the program has no memory for its end"
            return session not in self.sessions()
        self.wait("the end of the program", ended, 60)

    def open_until_full(self, name: str) -> tuple[int, int]:
        holds, hungry = self.open("holds"), self.open(name)
        print(f"{name}: {self.free_mib()} MiB are free after the start", flush=True)

        def full():
            assert hungry in self.sessions(), f"the program ended with {self.free_mib()} MiB of free memory"
            return self.standing()
        self.wait("the panel", lambda: f"{LABELS[name]} stands still" in full(), 90)
        return holds, hungry


def exercise(client, log_path, capture) -> None:
    d = Memory(client, log_path, capture)
    d.keep(*PROGRAMS)
    for name in ("memory", "disk"):
        holds, hungry = d.open_until_full(name)
        d.screen(f"{name}-stands-still")
        time.sleep(5)
        assert {holds, hungry} <= d.sessions() and d.standing(), (d.sessions(), d.standing())
        print(f"PASS {name}: the program stands still, {d.free_mib()} MiB are free", flush=True)
        before = d.drawn()
        d.end("holds", holds)
        d.wait("the end of the panel", lambda: not d.standing(), 30)

        def goes_on():
            assert hungry in d.sessions(), "the program found wrong memory or did not go on"
            return d.drawn() == before
        d.wait("the check of the memory", goes_on, 90)
        print(f"PASS {name}: the program goes on and its memory is right, {d.free_mib()} MiB are free", flush=True)
        d.end(name, hungry)

    holds, hungry = d.open_until_full("memory")
    panel = next(c["window"] for c in d.controls() if c["label"] == f"{LABELS['memory']} stands still")
    [button] = [c for c in d.controls(clickable=True) if c["window"] == panel and c["label"] == "End It"]
    d.click(d.center(button))
    d.wait("the end by the person", lambda: hungry not in d.sessions(), 60)
    d.wait("the end of the panel", lambda: not d.standing(), 30)
    time.sleep(2)
    assert not any("ended" in c["label"].lower() for c in d.controls()), "a panel says that the program ended by itself"
    assert holds in d.sessions(), "the other program ended too"
    d.end("holds", holds)
    print("PASS the person ends a program that stands still", flush=True)


if __name__ == "__main__":
    run(__doc__, list(LABELS.items()), exercise, PROGRAMS, change=change, cpus=4, memory_mib=3072)
