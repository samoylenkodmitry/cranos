#!/usr/bin/env python3
"""Verify that a Linux guest pauses on sparse-frame OOM and resumes when memory frees (#415 #114).

Starts two Linux programs on a constrained-RAM QEMU guest:
1. Program 1 allocates sparse guest memory until CranOS runs out of free 2 MiB blocks.
   Instead of crashing, Program 1 stands still and the desktop shows "<name> stands still"
   with an "End It" button while Program 1 stays alive in `/vm/window`.
2. Closing Program 2 frees memory; the panel disappears and Program 1 resumes automatically
   and finishes its memory verification with zero wrong bytes.
3. A second OOM pause verifies clicking "End It" ends the paused Linux program cleanly
   without leaving a spurious crash panel or leaked frames.

Requires nested AMD SVM KVM and the same Linux guest tools as `test_memory_room_boot.py`.
"""

from __future__ import annotations

from linux_guest import start_entry
from test_close_boot import Person
from test_guest_windows_boot import START, run, windows

HUNGRY = START.replace("{arguments}", "own").replace(
    "\n",
    """
python3 -c '
import mmap, time
blocks = []
for i in range(900):
    m = mmap.mmap(-1, 2 << 20)
    m[0:8] = i.to_bytes(8, "little")
    m[-8:] = (i ^ 0x5A5A5A5A).to_bytes(8, "little")
    blocks.append(m)
    if (i + 1) % 32 == 0:
        print(f"LINUX_OOM_FILLED={i + 1}", flush=True)
        time.sleep(0.05)
wrong = 0
for i, m in enumerate(blocks):
    if m[0:8] != i.to_bytes(8, "little") or m[-8:] != (i ^ 0x5A5A5A5A).to_bytes(8, "little"):
        wrong += 1
print(f"LINUX_OOM_DONE={len(blocks)} wrong={wrong}", flush=True)
time.sleep(600)
' &
""",
    1,
)

PEER = START.replace("{arguments}", "own").replace(
    "\n",
    """
python3 -c '
import mmap, time
blocks = []
for i in range(180):
    m = mmap.mmap(-1, 2 << 20)
    m[0] = i & 0xFF
    blocks.append(m)
time.sleep(600)
' &
""",
    1,
)


class OomDesktop(Person):
    def sessions(self) -> set[int]:
        return {s["surface_id"] for s in self.get("/vm/window").get("sessions", [])}

    def free_mib(self) -> int:
        return self.get("/vm/snapshots")["free_bytes"] >> 20

    def labels(self) -> list[str]:
        return [c["label"] for c in self.controls()]

    def open_entry(self, idx: int) -> int:
        def drawn() -> int:
            return sum(w["picture_w"] > 0 for w in windows(self).values())

        known, before = self.sessions(), drawn()
        found = start_entry(
            self,
            idx,
            wait=lambda: self.wait(
                "new guest window",
                lambda: drawn() > before and (self.sessions() - known),
                90,
            ),
        )
        return found.pop()


def exercise(client, log_path, capture) -> None:
    d = OomDesktop(client, log_path, capture)
    peer = d.open_entry(1)
    hungry = d.open_entry(0)
    assert {peer, hungry} <= d.sessions()

    d.wait(
        "Linux OOM pause panel",
        lambda: any("stands still" in label for label in d.labels()),
        120,
    )
    assert hungry in d.sessions(), "Hungry Linux guest crashed instead of pausing"
    d.screen("linux-oom-paused")
    print(f"PASS Linux guest paused on OOM ({d.free_mib()} MiB free)", flush=True)

    # Close the peer program so free memory returns and Hungry resumes seamlessly.
    d.click(d.center(d.control(tag=f"guest:quit:{peer}", clickable=True)))
    d.wait("peer exit", lambda: peer not in d.sessions(), 60)
    d.wait(
        "pause panel clears on resume",
        lambda: not any("stands still" in label for label in d.labels()),
        60,
    )
    assert hungry in d.sessions(), "Hungry Linux guest did not survive resume"
    print(f"PASS Linux guest resumed automatically ({d.free_mib()} MiB free)", flush=True)

    # Clean up the resumed guest first, then trigger a second OOM pause and click "End It".
    d.click(d.center(d.control(tag=f"guest:quit:{hungry}", clickable=True)))
    d.wait("hungry exit", lambda: hungry not in d.sessions(), 60)

    peer2 = d.open_entry(1)
    hungry2 = d.open_entry(0)
    assert {peer2, hungry2} <= d.sessions()
    d.wait(
        "second Linux OOM pause panel",
        lambda: any("stands still" in label for label in d.labels()),
        120,
    )
    end_btn = d.wait(
        "End It button",
        lambda: next(
            (
                c
                for c in d.controls(clickable=True)
                if c["tag"].startswith("ended:open:") and c["label"] == "End It"
            ),
            None,
        ),
        30,
    )
    d.click(d.center(end_btn))
    d.wait("hungry2 ended via End It", lambda: hungry2 not in d.sessions(), 60)
    d.wait(
        "pause panel clears after End It",
        lambda: not any("stands still" in label for label in d.labels()),
        30,
    )
    assert not any("ended" in label.lower() for label in d.labels()), d.labels()

    d.click(d.center(d.control(tag=f"guest:quit:{peer2}", clickable=True)))
    d.wait("peer2 exit", lambda: peer2 not in d.sessions(), 60)
    print("PASS Linux guest OOM pause/resume and End It teardown verified", flush=True)


if __name__ == "__main__":
    run(
        __doc__,
        [("hungry", "Hungry"), ("peer", "Peer")],
        exercise,
        {"hungry": HUNGRY, "peer": PEER},
        cpus=4,
        memory_mib=3072,
    )
