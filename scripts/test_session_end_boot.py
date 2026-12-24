#!/usr/bin/env python3
"""Boot two Linux programs and end the session.

One program ends after a request. The other one stays open, like a program that asks about unsaved
work. A restart must name it, on the computer and in `cranos_ctl.py`, and Cancel must keep it. The power goes off only after a click on the
panel. It needs the same tools as test_guest_windows_boot.py."""
import json
from pathlib import Path
import subprocess
import sys
import time

from linux_guest import close_programs, start_entry
from test_guest_windows_boot import run, wait_windows, windows
from test_rust_app import Desktop
from test_shell_boot import TEARDOWN, turns_off

ENDS, KEEPS = "Ends", "Keeps"


def exercise(client, log_path, capture):
    d = Desktop(client, capture)

    def wait(label, ready, timeout=30):
        end = time.monotonic() + timeout
        while not (found := ready()):
            assert time.monotonic() < end, (label, d.get("/reboot"), log_path.read_text(errors="replace")[-1500:])
            time.sleep(0.1)
        return found

    def no_restart():
        assert TEARDOWN not in log_path.read_text(errors="replace"), "CranOS restarts without a question"

    def takes_a_key():
        """The window of the program that stays open still works."""
        host, window = next((h, w) for h, w in windows(d).items() if w["title"].startswith("Own keys"))
        keys = int(window["title"].split()[2])
        d.click(d.center(d.control(window_id=host, tag="window:title")))
        d.post("/input", dict(type="key", code="a"))
        wait_windows(d, "a key", lambda ws: ws[host]["title"].startswith(f"Own keys {keys + 1} "))

    def panel(name):
        """Wait for the panel that names a program. Its text says why the program still runs."""
        return wait(f"{name} on the panel", lambda: next(
            (c["label"] for c in d.controls() if c["owner"] == "shell" and f"{name} has not closed" in c["label"]),
            None))

    start_entry(d, 1)
    wait_windows(d, "the program that stays open", lambda ws: len(ws) == 1)
    start_entry(d, 0)
    wait_windows(d, "both programs", lambda ws: len(ws) == 4)

    # 1. A remote caller learns the names. It can cancel.
    tool = subprocess.Popen(
        [sys.executable, "-B", Path(__file__).with_name("cranos_ctl.py"), "--host", client.host, "--port",
         str(client.port), "reboot", "--entry", "0007"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    said = tool.stderr.readline()
    assert said.startswith("CranOS waits for: ") and ENDS in said and KEEPS in said, said
    state = wait("the first program ends", lambda: (
        (s := d.get("/reboot"))["waiting_for"] == [KEEPS] and s))
    assert state["active"] and 0 < state["seconds_left"] <= 75, state
    said = tool.stderr.readline()
    assert said.startswith(f"CranOS waits for: {KEEPS}. It keeps running if"), said
    print("PASS the program without work ended and the restart waits for the other one:", state["lines"], flush=True)
    panel(KEEPS)
    d.screen("remote")
    status, text = client.post_json("/reboot", {"cancel": True})
    state = json.loads(text)
    assert status == 200 and not state["active"] and state["outcome"] == "cancelled", state
    assert tool.wait(10) == 1 and "CranOS still runs" in tool.stderr.read(), tool.returncode
    wait("the panel is gone", lambda: not d.controls(tag="session-end:cancel"))
    takes_a_key()
    no_restart()
    print("PASS a remote cancel keeps the program", flush=True)

    # 2. The menu asks. Then the panel names the program. No program starts now.
    d.press(tag="bar:system")
    d.press(tag="menu:restart")
    close_programs(d)
    d.press(tag="restart:confirm")
    panel(KEEPS)
    assert d.control(tag="session-end:anyway")["label"] == "Restart Anyway"
    d.screen("panel")
    before = len(d.get("/vm/window")["sessions"])
    try:
        start_entry(d, 0)
    except AssertionError as error:
        print("a start during the restart:", str(error)[:160], flush=True)
    assert len(d.get("/vm/window")["sessions"]) == before, "a program started during the restart"
    d.press(tag="session-end:cancel")
    takes_a_key()
    no_restart()
    start_entry(d, 0)
    wait_windows(d, "both programs again", lambda ws: len(ws) == 4)
    print("PASS Cancel keeps the program and another one can start", flush=True)

    # 3. The power goes off after the click only.
    d.press(tag="bar:system")
    d.press(tag="menu:shutdown")
    d.press(tag="restart:confirm")
    panel(KEEPS)
    time.sleep(12)
    assert d.get("/reboot")["active"], "the power goes off without an answer"
    d.screen("shut-down")
    point = d.center(d.control(tag="session-end:anyway", label="Shut Down Anyway"))
    turns_off(client, log_path, lambda: d.click(point))
    print("PASS Shut Down Anyway ends the program and turns the computer off", flush=True)


if __name__ == "__main__":
    run(__doc__, [("twins", ENDS), ("keep", KEEPS)], exercise, allow_reboot=True)
