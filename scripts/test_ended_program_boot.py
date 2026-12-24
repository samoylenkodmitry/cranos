#!/usr/bin/env python3
"""Boot Linux programs that end by themselves.

The desktop tells a person which program ended. The panel stays until a click, and "Open Again"
starts the program. Another message tells that a program ended before its first window. A program
that a person closes or quits gives no message, also after "Force Quit". It needs the same tools as
test_guest_windows_boot.py."""
import time

from linux_guest import start_entry
from test_close_boot import Person
from test_guest_windows_boot import SHARED, run, wait_windows

KEEPS, BROKEN = range(2)
NO_WINDOW = "closed before its window opened"
BROKEN_START = "#!/bin/bash\necho 'a library is missing'\nexit 3\n"


class Ends(Person):
    def panels(self):
        """The titles of the panels for programs that ended."""
        return [c["label"] for c in self.controls() if c["label"].endswith("ended without a warning")]

    def toast(self):
        return " ".join(c["label"] for c in self.controls(window="__toast"))

    def button(self, name):
        [button] = [c for c in self.controls(clickable=True) if c["tag"].startswith(f"ended:{name}:")]
        self.click(self.center(button))

    def shows(self, label, *names):
        want = [f"{name} ended without a warning" for name in names]
        self.wait("the panel", self.panels)
        self.screen(label)
        assert self.panels() == want, self.panels()
        assert NO_WINDOW not in self.toast(), self.toast()

    def stays_quiet(self, label, name):
        """No message names the program in the next seconds."""
        end = time.monotonic() + 4
        while time.monotonic() < end:
            assert not self.panels() and name not in self.toast(), (label, self.panels(), self.toast())
            time.sleep(0.2)

    def types(self, label):
        before = self.titles()
        self.key("a")
        self.wait(label, lambda: self.titles() != before)


def exercise(client, log_path, capture):
    d = Ends(client, log_path, capture)

    def start():
        session = start_entry(d, KEEPS)
        wait_windows(d, "one window", lambda ws: len(ws) == 1)
        d.types("a key")
        return session

    def gone(session):
        d.wait("the empty window goes away", lambda: session not in {
            s["surface_id"] for s in d.get("/vm/window").get("sessions", [])})

    # 1. The display of the guest dies, and later the program itself.
    for key, what in ("w", "guest"), ("c", "program"):
        session = start()
        fresh = d.titles()
        d.key(key)
        d.shows(f"ended-{what}", "Keeps")
        gone(session)
        time.sleep(12)
        assert d.panels(), "the panel went away without a click"
        d.button("open")
        wait_windows(d, "the program again", lambda ws: len(ws) == 1)
        assert not d.panels(), d.panels()
        d.types("a key after Open Again")
        assert d.titles() == fresh, ("not a fresh start", d.titles(), fresh)
        d.key(key)
        d.shows(f"ended-{what}-again", "Keeps")
        d.button("close")
        d.wait("no panel", lambda: not d.panels())
        assert not d.titles(), d.titles()
        print(f"PASS the desktop shows the end of a {what} and opens it again", flush=True)

    # 2. A program ends before its first window.
    start_entry(d, BROKEN)
    d.wait("the message", d.toast)
    d.screen("no-window")
    assert f"Broken {NO_WINDOW}" in d.toast() and not d.panels(), (d.toast(), d.panels())
    d.wait("no message", lambda: not d.toast())
    print("PASS the desktop tells that a program had no window", flush=True)

    # 3. A wish of the person is no crash.
    session = start()
    d.quit_menu()
    d.key("q")
    gone(session)
    d.stays_quiet("quit", "Keeps")
    session = start()
    d.key("h")
    d.quit_menu()
    d.force()
    gone(session)
    d.stays_quiet("force quit", "Keeps")
    session = start()
    d.post("/desktop", dict(action="close", app="guest", surface_id=session))
    gone(session)
    d.stays_quiet("close", "Keeps")
    print("PASS a program that a person ends gives no message", flush=True)


def shared_guest(client, log_path, capture):
    """One of two programs in a guest ends. The other one goes on."""
    d = Ends(client, log_path, capture)

    def spawn(program):
        reply = d.post("/zygote/spawn", {"group": "pair", "program": program, "label": program.title()})
        assert reply["ok"], reply

    d.post("/zygote/warm", {"group": "pair", "image": "desktop", "venus": False, "web": False})
    d.wait("the shared guest", lambda: any(g["ready"] for g in d.get("/zygote/status")["groups"]), timeout=60)
    spawn("fine")
    [fine] = wait_windows(d, "the first program", lambda ws: len(ws) == 1 and ws)

    def both():
        both = wait_windows(d, "both programs", lambda ws: len(ws) == 2 and ws)
        [stuck] = both.keys() - {fine}
        wait_windows(d, "the new window in front", lambda ws: ws[stuck]["focused"])

    def alone():
        wait_windows(d, "the end of the other program", lambda ws: list(ws) == [fine])

    d.keep("fine", "stuck")
    spawn("stuck")
    both()
    d.key("c")
    d.shows("ended-one-of-two", "Stuck")
    alone()
    d.press(tag="dock:container:desktop/fine")
    d.types("a key for the other program")
    d.button("open")
    # The desktop starts it with X11 in the same guest, and this image has no Xwayland.
    d.wait("the start in the same guest", lambda: "Stuck did not start: Xwayland" in d.toast())
    assert len(d.get("/vm/window")["sessions"]) == 1 and not d.panels(), d.panels()
    d.wait("no message", lambda: not d.toast())
    spawn("stuck")
    both()
    d.key("h")
    d.quit_menu()
    d.force()
    alone()
    d.stays_quiet("force quit of one program", "Stuck")
    print("PASS the desktop shows the end of one of two programs in a guest", flush=True)

    spawn("early")
    d.wait("the message", d.toast)
    assert f"Early {NO_WINDOW}" in d.toast() and not d.panels(), (d.toast(), d.panels())
    alone()
    print("PASS the desktop tells that one of two programs had no window", flush=True)


if __name__ == "__main__":
    run(__doc__, [("keep", "Keeps"), ("broken", "Broken")], exercise, {"broken": BROKEN_START})
    # A shared guest needs two processors of its own.
    run(__doc__, [("fine+share=pair", "Fine"), ("stuck+share=pair", "Stuck"), ("early+share=pair", "Early")],
        shared_guest, {"fine": SHARED.replace("{arguments}", "own"),
                       "stuck": SHARED.replace("{arguments}", "keep"), "early": BROKEN_START}, cpus=4)
