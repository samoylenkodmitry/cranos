#!/usr/bin/env python3
"""Restart while programs stay open. The panel must lead the person to the right answer.

A program with a question comes to the front, also from behind a window of CranOS. The panel does not
cover it. A program that hangs has a line that says so. A program that cannot take a request gets the
signal to end after a click only. This is the case for two X11 programs in a shared guest whose image
has an older X11 bridge. The same image with the tools of the EFI needs no click. This last part needs an
EFI with guest tools. It needs the same tools as test_guest_windows_boot.py."""
import time

from linux_guest import close_programs, start_entry
from test_close_boot import Person
from test_guest_windows_boot import run, wait_windows
from test_shell_boot import turns_off

FLAG = "#define SURFACE_META_ASKS 8ULL"
SUMS = "#!/bin/bash\nexec /usr/bin/xcalc -geometry 300x340+{x}+60\n"
NAMES = "The container of Sums and Taxes"


def older_bridge(source):
    """The X11 bridge of an older image knows no close request."""
    assert source.count(FLAG) == 1
    return source.replace(FLAG, "#define SURFACE_META_ASKS 0ULL")


class Desk(Person):
    def end(self, goal="restart"):
        self.press(tag="bar:system")
        self.press(tag=f"menu:{goal}")
        close_programs(self)
        self.press(tag="restart:confirm")

    def settings_in_front(self, **place):
        self.post("/desktop", dict(action="open", app="system", **place))
        self.control(tag="window:close", owner="desktop:system", reachable=True)

    def line(self, text, timeout=30):
        """Wait for a text on the panel."""
        def found():
            return [c for c in self.controls() if c["owner"] == "shell" and text in c["label"]]
        return self.wait(text, found, timeout)[0]

    def cancel(self):
        self.press(tag="session-end:cancel")
        self.wait("no panel", lambda: not self.controls(tag="session-end:cancel"))


def question(client, log_path, capture):
    d = Desk(client, log_path, capture)
    start_entry(d, 0)
    [host] = wait_windows(d, "the program", lambda ws: len(ws) == 1 and ws)

    def in_front():
        return d.controls(window_id=host, tag="window:title", reachable=True)

    # 1. Settings hide the window of the program.
    d.settings_in_front(x=20, y=10, w=1000, h=700)
    assert not in_front()
    d.end()
    d.line("Keeps has not closed yet")
    d.wait("the program in front", in_front, timeout=6)
    d.screen("in-front")
    print("PASS a program that stays open comes to the front", flush=True)

    # 2. The person looks at another window first.
    d.settings_in_front()
    time.sleep(5)
    assert not in_front(), "the window comes back again and again"
    assert d.control(tag="session-end:show")["label"] == "Show Keeps"
    d.press(tag="session-end:show")
    d.wait("the program in front again", in_front, timeout=3)
    d.cancel()
    print("PASS the panel shows the program again", flush=True)

    # 3. The window is at the place of the panel.
    x, y = d.center(d.control(window_id=host, tag="window:title"))
    right = d.control(tag="bar:clock")["x"] - 200
    for action, at in (("down", x), ("move", (x + right) / 2), ("move", right), ("up", right)):
        d.post("/input", dict(type="mouse", action=action, x=round(at), y=round(y)))
        time.sleep(0.1)
    title = d.control(window_id=host, tag="window:title")
    d.end()
    d.line("Keeps has not closed yet")
    time.sleep(5)
    button = d.control(tag="session-end:anyway")
    assert button["x"] + button["w"] < title["x"] or button["x"] > title["x"] + title["w"], (button, title)
    d.screen("beside")
    d.cancel()
    print("PASS the panel leaves the window free", flush=True)

    # 4. The program hangs. It draws nothing more.
    d.click(d.center(d.control(window_id=host, tag="window:title")))
    d.key("h")
    time.sleep(1)
    d.end("shutdown")
    d.line("Keeps has not closed yet")
    d.line("Keeps does not answer")
    d.screen("hangs")
    point = d.center(d.control(tag="session-end:anyway", label="Shut Down Anyway"))
    turns_off(client, log_path, lambda: d.click(point))
    print("PASS the panel names a program that hangs, and Shut Down Anyway ends it", flush=True)


def two_sums(client, log_path, capture):
    d = Desk(client, log_path, capture)
    d.post("/zygote/warm", {"group": "pair", "image": "desktop", "venus": False, "web": False})
    d.wait("the shared guest", lambda: any(g["ready"] for g in d.get("/zygote/status")["groups"]), timeout=60)
    for program in "sums", "taxes":
        reply = d.post("/zygote/spawn", {"group": "pair", "program": program, "label": program.title(), "x11": True})
        assert reply["ok"], reply
    d.wait("both programs", lambda: len(running(d)) == 2)
    d.wait("a picture", lambda: d.get("/vm/window")["frames"], timeout=60)
    time.sleep(3)
    return d


def running(d):
    return [a["program"] for g in d.get("/zygote/status")["groups"] for a in g["apps"] if a["state"] == "running"]


def signal_only(client, log_path, capture):
    d = two_sums(client, log_path, capture)

    def in_front():
        return d.controls(owner="desktop:guest", tag="window:close", reachable=True)

    d.wait("the common window", in_front)
    d.settings_in_front(x=20, y=10, w=1500, h=900)
    assert not in_front()
    d.end()
    d.line(f"{NAMES} still runs. CranOS cannot ask it to save its work.")
    d.wait("the programs in front", in_front, timeout=6)
    d.screen("signal")
    assert sorted(running(d)) == ["sums", "taxes"], "a program ended without a click"
    d.cancel()
    d.end("shutdown")
    d.line(NAMES)
    assert "[session] Ask" not in log_path.read_text(errors="replace"), "the log says that CranOS asked"
    point = d.center(d.control(tag="session-end:anyway", label="Shut Down Anyway"))
    turns_off(client, log_path, lambda: d.click(point))
    print("PASS two programs of an older image end after a click, and the panel names both", flush=True)


def renewed(client, log_path, capture):
    d = two_sums(client, log_path, capture)
    d.press(tag="bar:system")
    d.press(tag="menu:shutdown")
    turns_off(client, log_path, lambda: d.press(tag="restart:confirm"))
    print("PASS the same image with the tools of the EFI closes its programs without a click", flush=True)


def run_shared(exercise, own_tools):
    programs = [("sums+share=pair", "Sums"), ("taxes+share=pair", "Taxes")]
    scripts = {"sums": SUMS.format(x=40), "taxes": SUMS.format(x=500)}
    run(__doc__, programs, exercise, scripts, bridge_source=older_bridge, x11=True, own_tools=own_tools,
        allow_reboot=True, cpus=4)


if __name__ == "__main__":
    run(__doc__, [("keep", "Keeps")], question, allow_reboot=True)
    run_shared(signal_only, True)
    run_shared(renewed, False)
