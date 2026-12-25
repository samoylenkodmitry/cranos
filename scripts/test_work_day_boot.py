#!/usr/bin/env python3
"""Use CranOS for one day as a person does: install programs, work, restart and continue.

first  starts CranOS with an empty disk. It shows what a new user reads before the first program.
day    installs a browser, a second program in the same container and a package from the AUR. Then it
       types, copies, downloads, opens files, plays a sound, restarts and ends programs.
full   starts from the disks of the case install and saves files until the disk is full.
cold   starts from the disks of the case install. It opens and closes one program, installs one more and
       turns the computer off.
       After the next power on it starts each installed program once. A start must fork a stored
       container or a kept program. A cold start of Linux is a failure.
many   starts many programs. The person must see the reason when CranOS cannot run one more.
old    starts one program of each --old image two times. Take images that an older CranOS made. A new
       CranOS must start them without a new install. Their homes are on an NTFS disk, as on a computer
       with Windows. A browser also starts with a very small window that its profile saved.

The test clicks and types. It reads the web page from the screen. A failed step does not stop the
others. The table at the end lists each step and each fault that a person would notice.
The host needs KVM with nested AMD SVM, internet access and about 24 GiB of free memory. Pass the
pkgbuilder.img from linux_app/build_pkgbuilder.py and the two kernels of a CranOS install.
"""
import argparse
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time

from audio_capture import RATE, level, tail
from day_steps import NO_ANSWER, NotRun, Page, Steps, connect, folder_support, program_blocks, wait_for
from linux_guest import surfaces
from make_usb_image import build_image
from test_disk_faults_boot import Monitor
from test_file_ops_boot import WINDOWS, write_disk
from test_ext4_boot import build_gpt_ext4_disk
from test_shell_boot import turns_off
from test_task_boot import probe

HERE = Path(__file__).resolve().parent
READY = "[CRANOS_READY]"
TYPED = "It's 5 o'clock: \"A+B\" ~50% (done)?!"
NOTE = "The quick brown walrus reads the boot order.\n"
DOCS = "/vol0/docs"
SHIFTED = dict(zip('~!@#$%^&*()_+{}|:"<>?', "`1234567890-=[]\\;',./"))
QCODES = {" ": "spc", "`": "grave_accent", "-": "minus", "=": "equal", "[": "bracket_left", "]": "bracket_right",
          "\\": "backslash", ";": "semicolon", "'": "apostrophe", ",": "comma", ".": "dot", "/": "slash"}


class Person:
    """Clicks, types and looks at the screen."""

    def __init__(self, port, args, folder, log, token, monitor=None):
        self.d = connect(port, None, token=token)
        self.args, self.log, self.monitor = args, log, monitor
        self.steps = Steps(self.d, folder, log)
        self.page = Page(self.d)
        self.said = []

    # The screen

    def labels(self):
        return [c["label"] for c in self.d.controls() if c["label"]]

    def message(self):
        """The text of the message at the top right. It leaves the screen after a few seconds."""
        found = [c["label"] for c in self.d.controls(window="__toast") if c["label"] not in ("", "CranOS")]
        for text in found:
            if text not in self.said:
                self.said.append(text)
                self.steps.note(f"message: {text}")
        return " ".join(found)

    def catalog(self):
        return self.d.get("/config")["catalog"]

    def sessions(self):
        return surfaces(self.d.get("/vm/window"))

    # The hands

    def launcher(self, words, tag):
        """Open the launcher, type a word and press a result."""
        self.d.press(tag="dock:launcher")
        self.d.control(tag="launcher:search")
        self.text(words)
        self.d.press(tag=tag)

    def text(self, text):
        # One request takes at most 256 characters.
        for at in range(0, len(text), 200):
            self.d.post("/input", dict(type="text", text=text[at:at + 200]))
            time.sleep(0.3)

    def key(self, code, **held):
        self.d.post("/input", dict(type="key", code=code, **held))

    def with_ctrl(self, key):
        """Hold Ctrl on the emulated keyboard and press a key, like a person."""
        self.monitor.call("send-key", keys=[{"type": "qcode", "data": name} for name in ("ctrl", key)])
        time.sleep(0.5)  # The keys stay down for 0.1 s.

    def keyboard(self, text):
        """Press the keys of a US keyboard on the emulated hardware."""
        for char in text:
            base = SHIFTED.get(char, char.lower())
            keys = [QCODES.get(base, base)]
            if char in SHIFTED or char.isupper():
                keys.insert(0, "shift")
            self.monitor.call("send-key", keys=[{"type": "qcode", "data": key} for key in keys])
            time.sleep(0.15)

    def open_folder(self, *names):
        """Open the Files window and go down from the Linux disk. Return the number of clicks."""
        self.d.press(tag="dock:files")
        time.sleep(0.5)
        if not self.d.controls(tag="files:place:vol0", clickable=True):
            self.d.press(tag="dock:files")  # Files was in front, so the first click hid it.
        self.d.press(tag="files:place:vol0")
        for name in names:
            row = self.d.control(tag=f"files:item:{name}", clickable=True)
            for _ in range(2):
                point = self.d.center(row)
                self.d.post("/input", dict(type="mouse", action="click", x=point[0], y=point[1]))
            wait_for(f"folder {name}", lambda: any(c["label"] == name for c in self.d.controls()
                                                   if c["tag"].startswith("files:path:")), 20)
        return 2 + 2 * len(names)

    def open_downloads(self, program):
        """Open the downloads of a program from the sidebar of Files. Return the number of clicks."""
        self.d.press(tag="dock:files")
        rows = wait_for("the downloads in the sidebar", lambda: [
            c for c in self.d.controls(clickable=True)
            if c["tag"].startswith("files:downloads:") and program in c["label"]], 20)
        self.d.click(self.d.center(rows[0]))
        return 2

    def open_with(self, name, program):
        """Open a file of the current folder in a program from the menu Open With."""
        self.d.press(tag=f"files:item:{name}")
        self.d.press(tag="files:open-with")
        rows = wait_for("menu", lambda: [c for c in self.d.controls(clickable=True)
                                         if c["tag"].startswith("files:with:")], 10)
        found = [c for c in rows if program.lower() in c["label"].lower()]
        assert found, (f"{program} is not in the menu", [c["label"] for c in rows])
        self.steps.picture("the menu Open With")
        self.d.click(self.d.center(found[0]))

    # Longer work

    def select(self, package):
        """Select a package of the installer. The installer can select the best match itself."""
        row = wait_for(package, lambda: self.d.controls(tag=f"installer:get:{package}"), 30)[0]
        if row["enabled"]:
            self.d.press(tag=row["tag"])

    def install(self, package, aur=False, into=None):
        """Install one package with the installer window. Return its row in the catalog."""
        d, steps = self.d, self.steps
        known = {(e["image"], e["program"]) for e in self.catalog()}
        self.launcher("install", "launcher:installer")
        d.press(tag="installer:query")
        # An empty field shows its hint. Remove the words of the search before this one.
        old = d.control(tag="installer:query")["label"]
        if not old.startswith("Search "):
            # The click put the cursor at the end. The key End would scroll the page.
            for _ in old:
                self.key("Backspace")
        self.text(package)
        wait_for("name in the field", lambda: d.control(tag="installer:query")["label"] == package, 10)
        slowest = self.search()
        steps.number(f"longest wait for an answer during the search for {package}", round(slowest, 2), "s")
        if slowest > 1:
            steps.fault(f"the desktop did not answer for {slowest:.1f} s during a package search")
        steps.picture("results")
        self.select(package)
        target = into or "New container"
        shown = d.control(tag="installer:target")["label"]
        if target.lower() not in shown.lower():
            if not into:
                steps.fault(f"the container of the install before stays the choice for {package}: {shown}")
            d.press(tag="installer:target")
            rows = wait_for("containers", lambda: [c for c in d.controls(clickable=True)
                                                   if c["tag"].startswith("choice:")], 10)
            steps.note(f"containers: {[c['label'] for c in rows]}")
            found = [c for c in rows if target.lower() in c["label"].lower()]
            assert found, f"no container {target} in the list"
            d.click(d.center(found[0]))
        # The emulator has no graphics card for a guest. A container that exists keeps its own choice.
        if not into and not self.args.gpu and d.control(tag="installer:option:gpu")["toggled"]:
            d.press(tag="installer:option:gpu")
        steps.picture("choices")
        began = time.monotonic()
        self.said = []
        d.press(tag="installer:install")
        for attempt in range(6):
            time.sleep(3)
            text = self.message()
            state = d.get("/apps/install/status")
            if state["installing"]:
                break
            if "Install again" in text or "Install again" in str(state["error"]):
                if attempt == 0:
                    steps.fault("the installer asks for a second click because a service starts first")
                time.sleep(5)
                d.press(tag="installer:install")
        else:
            raise AssertionError(f"the install does not start: {state['error']} {self.said}")
        steps.picture("installing")
        seen = [None]
        while (state := d.get("/apps/install/status"))["installing"]:
            assert time.monotonic() - began < self.args.timeout, state
            self.message()
            time.sleep(1)
            if (state["active_install"] or {}).get("stage") not in seen:
                seen.append(state["active_install"]["stage"])
                steps.picture(f"stage {seen[-1]}")
        steps.note(f"stages: {seen}")
        steps.number(f"install of {package}", round(time.monotonic() - began), "s")
        time.sleep(1)
        self.message()
        steps.picture("done")
        assert not state["error"], state["error"]
        fresh = [e for e in self.catalog() if (e["image"], e["program"]) not in known]
        assert fresh, ("no new program in the launcher", state["status"])
        return fresh[0]

    def search(self):
        """Press Search. Return the longest time without an answer of the desktop."""
        point = self.d.center(self.d.control(tag="installer:search", clickable=True))
        self.d.post("/input", dict(type="mouse", action="click", x=point[0], y=point[1]))
        slowest, end = 0, time.monotonic() + 15
        while time.monotonic() < end:
            at = time.monotonic()
            try:
                self.d.client.get("/health", timeout=30)
            except NO_ANSWER:
                pass
            slowest = max(slowest, time.monotonic() - at)
            time.sleep(0.05)
        return slowest

    def index(self, entry):
        return next(i for i, e in enumerate(self.catalog())
                    if (e["image"], e["program"]) == (entry["image"], entry["program"]))

    def start(self, entry):
        """Start a program from the launcher. Return its surface after the first picture.

        A second program of the same container comes into the window of the first one. A program that came back
        with its container only comes to the front."""
        known, frames = self.sessions(), self.d.get("/vm/window").get("frames") or 0
        runs = entry["label"] in self.running()
        at = len(self.log.read_text(errors="replace"))
        self.launcher(entry["label"], f"launcher:container:{self.index(entry)}")
        began = time.monotonic()

        def drawn():
            text = self.message()
            # The message of the program before this one can still be there.
            failed = entry["label"] in text and any(
                words in text for words in ("could not", "did not start", "closed unexpectedly"))
            assert not failed, text
            state = self.d.get("/vm/window")
            if state.get("surface_id") in surfaces(state) - known:
                return state["surface_id"] if state["presented"] else None
            in_front = self.d.control(tag="bar:app")["label"] == entry["label"]
            return state["surface_id"] if in_front and (runs or state["frames"] > frames) else None

        surface = wait_for(f"picture of {entry['label']}", drawn, 120, 0.05)
        self.start_log = self.log.read_text(errors="replace")[at:]  # From the click to the first picture.
        self.steps.number(f"start of {entry['label']}", round(time.monotonic() - began, 1), "s")
        time.sleep(6)
        self.steps.picture(entry["label"])
        return surface

    def running(self):
        """The names of the programs in shared containers."""
        return {app["label"] for group in self.d.get("/zygote/status")["groups"] for app in group["apps"]
                if app["state"] == "running"}

    def front(self, surface=None):
        """Show the window of the Linux programs with one session. The default is the last one."""
        now = self.d.get("/vm/window")["surface_id"]
        surface = surface or now
        self.d.post("/desktop", dict(action="open" if surface == now else "focus", app="guest", surface_id=surface))
        wait_for("session in front", lambda: self.d.get("/vm/window")["surface_id"] == surface, 10)

    def show_page(self):
        """Bring the test page to the front. A step before can leave another window there."""
        if self.page.look():
            return
        for surface in sorted(self.sessions(), reverse=True):
            self.front(surface)
            try:
                return self.page.wait("test page in this window", seconds=5)
            except AssertionError:
                pass
        raise AssertionError(f"no window shows the test page, programs: {len(self.sessions())}")

    def end(self, surface, seconds=30):
        self.front(surface)
        self.d.press(tag="window:close", owner="desktop:guest")
        at = time.monotonic()
        wait_for("end of the program", lambda: surface not in self.sessions(), seconds)
        return time.monotonic() - at

    def end_all(self):
        for surface in self.sessions():
            self.end(surface)

    def vfs(self, action, path, **more):
        """Use the file interface of the storage service. It reports an error with the status 200."""
        reply = self.d.post("/storage/vfs", {"action": action, "path": path, **more})
        assert reply["ok"], (action, path, reply["error"])
        return reply

    def folder(self, path):
        """Return the names and sizes of a folder. A folder that is not there yet is empty."""
        reply = self.d.post("/storage/vfs", {"action": "readdir", "path": path})
        if not reply["ok"] and "readdir status" not in reply["error"]:
            raise LookupError(f"{path}: {reply['error']}")
        return {e["name"]: e["size"] for e in reply.get("entries", [])}

    def restart(self):
        d, boots = self.d, self.log.read_text(errors="replace").count(READY)
        d.press(tag="bar:system")
        self.steps.picture("system menu")
        d.press(tag="menu:restart")
        point = d.center(d.control(tag="restart:confirm", clickable=True))
        self.steps.picture("question")

        def click(point):
            try:
                d.client.post_json("/input", dict(type="mouse", action="click", x=point[0], y=point[1]), timeout=5)
            except NO_ANSWER:
                pass  # CranOS can stop before it answers.

        def started():
            return self.log.read_text(errors="replace").count(READY) > boots

        click(point)
        at = time.monotonic()
        while not started() and time.monotonic() - at < 45:
            time.sleep(0.5)
        if not started():
            # A person looks at the program that the message names. Then the person insists.
            texts = [text for text in self.labels() if any(word in text for word in ("closed", "asks", "saves"))]
            self.steps.fault(f"the restart still waits after 45 s: {texts}")
            for surface in self.sessions():
                self.front(surface)
                time.sleep(1)
                self.steps.picture(f"what program {surface} shows")
            click(d.center(d.control(tag="session-end:anyway", clickable=True)))
        wait_for("restart", started, 180, 0.5)
        wait_for("desktop", lambda: d.get("/desktop"), 90, 0.5)
        self.steps.number("restart until the desktop answers", round(time.monotonic() - at, 1), "s")


def leads(d):
    """Look into the list of messages for the way to the first program."""
    d.press(tag="bar:notices")
    texts = [c["label"] for c in d.controls(window="__notices")]
    d.press(tag="bar:notices")
    return any("Choose your first program" in text for text in texts)


def first_start(p):
    steps, d = p.steps, p.d
    with steps("first look at the desktop"):
        time.sleep(3)
        steps.picture("desktop")
        shown = p.labels()
        steps.note(f"texts: {shown}")
        wait_for("message about the first program", lambda: leads(d), 30, 1)  # CranOS still looks at the disks.
    with steps("the system menu can switch the computer off"):
        d.press(tag="bar:system")
        rows = [c["label"] for c in d.controls(clickable=True) if c["tag"].startswith("menu:")]
        steps.note(f"menu: {rows}")
        steps.picture("menu")
        p.key("Escape")
        assert any(word in row for row in rows for word in ("Shut Down", "Power Off", "Turn Off")), rows
    with steps("the launcher offers a program"):
        d.press(tag="dock:launcher")
        time.sleep(1)
        steps.picture("launcher")
        steps.note(f"programs: {[c['label'] for c in d.controls() if c['tag'].startswith('launcher:')]}")
        p.key("Escape")
    with steps("the installer tells before the click that it cannot install"):
        p.launcher("install", "launcher:installer")
        time.sleep(1)
        steps.picture("installer")
        p.select("keepassxc")
        time.sleep(1)
        steps.picture("details")
        button = next(iter(d.controls(tag="installer:install")), None)
        told = [text for text in p.labels() if any(word in text.lower() for word in (
            "one more file", "no longer on the disk", "pkgbuilder", "cannot"))]
        steps.note(f"texts about it: {told}, button: {button and button['enabled']}")
        if button and button["enabled"]:
            d.press(tag="installer:install")
            answer = wait_for("answer of the installer",
                              lambda: d.get("/apps/install/status")["error"] or p.message(), 30)
            steps.picture("answer")
            assert told, f"the page offers Install and says only after the click: {answer}"
        assert told, "the page does not say why the button is off"


def installs(p):
    """Install the programs, or take them from the disks of the case install. Return their rows."""
    steps, d, args, kept = p.steps, p.d, p.args, p.kept.get("rows", [None] * 3)
    browser = second = aur = None
    lost = [row["key"] for row in filter(None, kept) if row["key"] not in [e["key"] for e in p.catalog()]]
    assert not lost, f"the kept disks have programs that the launcher does not show: {lost}"

    with steps("the installer offers the graphics card"):
        def builder():
            found = d.get("/apps/install/status")["builder_capabilities"]
            return found if found["presence"] == "ready" else None

        assert wait_for("look at pkgbuilder.img", builder, 60)["venus"], "it has no Venus driver"
    with steps("install a browser"):
        if p.catalog():
            time.sleep(15)
            assert not leads(d), "CranOS asks for the first program although programs are there"
        browser = kept[0] or p.install(args.browser)
        steps.note(f"row: {browser}")
        assert not leads(d), "CranOS asks for the first program after its install"
    with steps("install a second program into the same container", needs=["install a browser"]):
        if not args.second:
            raise NotRun("no --second package")
        steps.ready()
        second = kept[1] or p.install(args.second, into=browser["label"])
        steps.note(f"row: {second}")
        homes = [e.get("home_dir") for e in (browser, second)]
        # An install by an older CranOS keeps its two homes.
        if homes[0] != homes[1] and not kept[1]:
            steps.fault(f"two programs of one container have two homes, so they share no files: {homes}")
    with steps("install a package from the AUR"):
        if not args.aur:
            raise NotRun("no --aur package")
        aur = kept[2] or p.install(args.aur, aur=True)
        steps.note(f"row: {aur}")
    asks = None
    with steps("install a program that asks a question at its first start"):
        if not args.asks:
            raise NotRun("no --asks package")
        asks = (kept[3] if len(kept) > 3 else None) or p.install(args.asks)
        steps.note(f"row: {asks}")
    return browser, second, aur, asks


def restart_with_question(p, entry):
    """The first question of a program is open. The person restarts, then closes the program by its red button."""
    steps, d, boots = p.steps, p.d, p.log.read_text(errors="replace").count(READY)
    surface = p.start(entry)
    steps.picture("first question")
    d.press(tag="bar:system")
    d.press(tag="menu:restart")
    d.press(tag="restart:confirm")
    began = time.monotonic()

    def started():
        return p.log.read_text(errors="replace").count(READY) > boots

    def ended_or_waits():
        return started() or d.controls(tag="session-end:anyway")

    wait_for("restart or a message about the program", ended_or_waits, 30)
    if not started():
        steps.note(f"after {time.monotonic() - began:.0f} s: {[text for text in p.labels() if entry['label'] in text]}")
        steps.picture("the restart waits")
        p.front(surface)
        d.press(tag="window:close", owner="desktop:guest")
        time.sleep(2)
        if not started():
            steps.picture("after the red button")
    try:
        wait_for("restart after the red button", started, 40, 0.5)
    except AssertionError:
        waits = [text for text in p.labels() if entry["label"] in text]
        surfaces_left = len(p.sessions())
        steps.picture("no restart")
        for left in p.sessions():
            d.post("/desktop", dict(action="close", app="guest", surface_id=left))
        raise AssertionError(f"no restart, programs: {surfaces_left}, the screen says {waits}") from None
    wait_for("desktop", lambda: d.get("/desktop"), 90, 0.5)
    d.client.post_json("/storage/service/start", {}, timeout=60)
    wait_for("storage service", lambda: d.get("/storage/service")["state"] == "ready", 90)


def day(p, record):
    steps, d, args = p.steps, p.d, p.args
    browser, second, aur, asks = installs(p)

    with steps("start the second program and the AUR program",
               needs=["install a second program into the same container"]):
        steps.ready()
        for entry in filter(None, (second, aur)):
            p.start(entry)
            steps.note(f"messages: {p.said}")
        steps.picture("two programs")
        p.end_all()

    with steps("open a page of the disk in the browser", needs=["install a browser"]):
        steps.ready()
        p.open_folder("docs")
        for attempt in range(3):
            began = time.monotonic()
            p.open_with("work-day.html", browser["label"])
            try:
                p.page.wait("test page in the browser", seconds=120)
                break
            except AssertionError:
                # The steps after this one need a page. A person would also start the browser again.
                steps.fault(f"the browser shows no page within 120 s after start {attempt + 1}")
                steps.picture(f"no page, start {attempt + 1}")
                p.key("F5")
                time.sleep(15)
                steps.picture(f"after F5, start {attempt + 1}")
                p.open_folder("docs")
                p.open_with("note.txt", browser["label"])
                time.sleep(15)
                steps.picture(f"after a text file, start {attempt + 1}")
                p.end_all()
                p.open_folder("docs")
        else:
            raise AssertionError("no test page in the browser after three starts")
        steps.number("time until the page", round(time.monotonic() - began, 1), "s")
        steps.number("starts until the page", attempt + 1)
        steps.picture("page")
        # The browser can show the page and take no input yet. The steps after this one measure other things.
        began = time.monotonic()
        clicks = p.page.wait("test page")["clicks"]
        p.page.click("text")
        p.page.wait("answer to a click", lambda s: s["clicks"] > clicks, 300)
        waited = round(time.monotonic() - began, 1)
        steps.number("time from the page to its first answer", waited, "s")
        if waited > 5:
            steps.fault(f"the page takes no click for {waited} s")
    page = ["open a page of the disk in the browser"]
    with steps("type with Shift and punctuation", needs=page):
        steps.ready()
        p.show_page()
        p.page.click("text")
        p.keyboard(TYPED)
        steps.note(p.page.wait("typed text", lambda s: len(s["text"]) >= len(TYPED), 20)["text"])
        assert p.page.look()["text"] == TYPED, p.page.look()["text"]
    with steps("copy from the browser to a window of CranOS", needs=page):
        steps.ready()
        p.show_page()
        p.page.click("copy")
        p.page.wait("copy", lambda s: s["copied"], 10)
        entry = wait_for("text in the clipboard", lambda: [e for e in d.get("/clipboard")["entries"]
                                                           if "Copied in the browser" in e["preview"]], 10)[0]
        steps.note(f"clipboard: {entry['preview']} from {entry['source']}")
        p.launcher("install", "launcher:installer")
        d.press(tag="installer:query")
        p.with_ctrl("v")
        shown = wait_for("pasted text",
                         lambda: "Copied in the browser" in d.control(tag="installer:query")["label"], 10)
        assert shown
        d.press(tag="window:close", owner="desktop:system")
    with steps("copy from CranOS to the browser", needs=page):
        steps.ready()
        p.show_page()
        d.post("/clipboard", {"text": "From CranOS: 100% & more"})
        p.front()
        steps.picture("before the paste")
        d.press(tag="guest:paste")
        steps.note("one click on Paste Clip in the title bar allows it")
        p.page.click("text")
        p.with_ctrl("v")
        p.page.wait("pasted text", lambda s: "From CranOS: 100% & more" in s["text"], 15)
    with steps("sign in", needs=page):
        steps.ready()
        p.show_page()
        # The kept disk can hold the login of an earlier run.
        old = p.page.wait("test page")["stored"]
        p.page.click("sign")
        steps.login = p.page.wait("login", lambda s: s["stored"] not in ("", old), 10)["stored"]

    home = "/vol0/cranos/homes/" + (browser["image"] if browser else "")
    if browser and browser.get("home_dir"):
        home = "/" + browser["home_dir"].strip("/")
    with steps("download a file", needs=page):
        steps.ready()
        p.show_page()
        p.page.click("save")
        size = wait_for("the file in Downloads", lambda: p.folder(home + "/Downloads").get("work-day.txt"), 30)
        steps.note(f"{home}/Downloads/work-day.txt, {size} B")
        assert size == 14 * 8000, size
        age = time.time() - p.vfs("stat", home + "/Downloads/work-day.txt")["mtime"]
        if abs(age) > 3600:
            steps.fault(f"the date of the new file is {age / 86400:.0f} days ago")
    with steps("find the download in Files", needs=["download a file"]):
        steps.ready()
        clicks = p.open_downloads(browser["label"])
        d.press(tag="files:item:work-day.txt")
        wait_for("preview", lambda: any("Work day file" in text for text in p.labels()), 10)
        steps.picture("found")
        steps.number("clicks from the desktop to the download", clicks + 1)
    with steps("open the download in the running browser", needs=["download a file"]):
        steps.ready()
        p.said = []
        p.open_with("work-day.txt", browser["label"])
        for _ in range(10):
            time.sleep(1)
            p.message()
        steps.picture("second file")
        refused = [text for text in p.said if "did not open" in text]
        assert not refused, refused
        wait_for("second file", lambda: not p.page.look(), 30)
        p.front()
        p.with_ctrl("w")  # The next steps need the first page in front.
        p.page.wait("first page after the end of the second one")

    with steps("close the browser and open a file with it", needs=["type with Shift and punctuation"]):
        steps.ready()
        p.show_page()
        p.end(d.get("/vm/window")["surface_id"])
        p.open_folder("docs")
        p.open_with("work-day.html", browser["label"])
        # The browser comes back with its old page and the typed text. The file must open as a new page.
        p.page.wait("a new page for the file", lambda s: not s["text"], 60)
    with steps("close the browser and start it from the launcher", needs=["install a browser"]):
        steps.ready()
        p.end_all()
        surface = p.start(browser)
        running = [c["label"] for c in d.controls(clickable=True) if c["tag"].startswith("dock:")]
        steps.note(f"dock: {running}")
        if not any(browser["label"].split()[0] in text for text in running):
            steps.fault("the dock shows no icon with the name of the running program")
    with steps("open the download in another program", needs=["download a file", "install a package from the AUR"]):
        steps.ready()
        known = p.sessions()
        p.open_downloads(browser["label"])
        p.open_with("work-day.txt", aur["label"])
        surface = wait_for("other program", lambda: next(iter(p.sessions() - known), None), 120)
        time.sleep(10)
        steps.picture("the other program shows the file")
        p.end(surface)
    with steps("read a file of the computer in a Linux program with a mount"):
        entry = next((e for e in p.catalog() if e["program"] == "mounted"), None)
        if not entry:
            raise NotRun("needs --image with the test programs")
        p.start(entry)
        p.key("F5")  # CranOS logs the output of a session only at its end.
        found = wait_for("report", lambda: re.search(r"REPORT mount=\[(.*)\]", p.log.read_text(errors="replace")), 30)
        assert found[1] == NOTE.strip(), found[1]
    with steps("sound of the browser during file saves", needs=page):
        steps.ready()
        p.open_folder("docs")
        p.open_with("work-day.html", browser["label"])
        p.page.wait("test page", seconds=120)
        d.post("/audio", {"volume_pct": 100, "muted": False})
        before = d.get("/audio")
        p.page.click("tone")

        def loud():
            return max(level(side, 960, 0, len(side)) for side in tail(record)) > 2000

        wait_for("tone", loud, 30)
        silent, saves, end = 0, 0, time.monotonic() + args.sound
        while time.monotonic() < end:
            if saves % 8:
                p.vfs("write", DOCS + "/save.txt", text="x" * 50000)
            else:
                p.page.click("save", check=False)
            saves += 1
            silent += not loud()
            time.sleep(0.5)
        after = d.get("/audio")
        steps.note(f"{saves} saves, {silent} quiet samples, underruns {before['underruns']} to {after['underruns']}, "
                   f"restarts {before['output_restarts']} to {after['output_restarts']}")
        steps.note(f"load {os.getloadavg()[0]:.1f}")
        assert after["output_restarts"] == before["output_restarts"], "the sound output started again"
        assert silent == 0, f"the sound was away at {silent} of {saves} moments"

    with steps("restart while a program asks its first question",
               needs=["install a program that asks a question at its first start"]):
        steps.ready()
        p.end_all()
        restart_with_question(p, asks)
    with steps("change a setting"):
        old = d.get("/config")["desktop"]["appearance"]
        p.launcher("dark", "launcher:settings:appearance")
        d.press(tag="look:light" if old == "dark" else "look:dark")
        steps.look = wait_for("change", lambda: (now := d.get("/config")["desktop"]["appearance"]) != old and now, 10)

    with steps("restart from the menu"):
        p.restart()
        d.client.post_json("/storage/service/start", {}, timeout=60)
        wait_for("storage service", lambda: d.get("/storage/service")["state"] == "ready", 90)
        steps.picture("after")
    again = ["restart from the menu"]
    with steps("the settings and the programs are there after the restart", needs=again):
        steps.ready()
        assert d.get("/config")["desktop"]["appearance"] == steps.look, "the appearance changed back"
        rows = {(e["image"], e["program"]) for e in p.catalog()}
        missing = [e["label"] for e in (browser, second, aur) if e and (e["image"], e["program"]) not in rows]
        assert not missing, missing
        dock = [c["label"] for c in d.controls(clickable=True) if c["tag"].startswith("dock:")]
        steps.note(f"dock: {dock}")
    with steps("the browser knows the login after the restart", needs=["sign in", *again]):
        steps.ready()
        p.open_folder("docs")
        p.open_with("work-day.html", browser["label"])
        stored = p.page.wait("test page after the restart", seconds=120)["stored"]
        assert stored == steps.login, f"stored: {stored or 'nothing'}"
        size = p.folder(home + "/Downloads").get("work-day.txt")
        assert size == 14 * 8000, f"the download has {size} B"
    with steps("quit the browser with its own key", needs=again):
        steps.ready()
        p.show_page()
        surface, others = d.get("/vm/window")["surface_id"], p.running() - {browser["label"]}
        p.with_ctrl("q")
        began = time.monotonic()
        time.sleep(3)
        steps.picture("after Ctrl and Q")

        def ended():
            return browser["label"] not in p.running() if others else surface not in p.sessions()

        if not ended():
            # Firefox asks when it has more than one tab. The button to quit has the focus.
            steps.note("the browser asks before it quits")
            p.key("Enter")
            began = time.monotonic()
        wait_for("end of the browser", ended, 30)
        steps.number("the browser ended after", round(time.monotonic() - began, 1), "s")
        if others:
            # The other programs of the container go on. One of them gets the window and the keys.
            assert p.running() == others and surface in p.sessions(), p.running()
            wait_for("another program in front", lambda: d.control(tag="bar:app")["label"] in others, 10)
            steps.picture("the program that stays")
        told = [text for text in p.labels() if "ended without a warning" in text]
        assert not told, told
    with steps("start the other programs again", needs=again):
        steps.ready()
        for entry in filter(None, (second, aur)):
            p.start(entry)
        p.end_all()

    hurt(p, browser, home)


def hurt(p, browser, home):
    """A program that hangs and a guest that dies."""
    steps, d, args = p.steps, p.d, p.args

    def test_program(name):
        found = [e for e in p.catalog() if e["program"] == name]
        if not found:
            raise NotRun("needs --image with the test programs")
        return found[0]

    with steps("close a program that hangs and start it again"):
        entry = test_program("refuses")
        surface = p.start(entry)
        p.said = []
        p.text("Keep me")
        wait_for("typed text", lambda: program_blocks(d)[0] == 7, 10)
        p.key("F6")
        d.press(tag="window:close", owner="desktop:guest")
        time.sleep(0.5)
        steps.picture("after the click")
        asked = [text for text in p.labels() if "Force" in text or "unsaved" in text.lower() or "not respond" in text]
        at = time.monotonic()
        while surface in p.sessions():
            assert time.monotonic() - at < 60, "the program stays"
            p.message()
            time.sleep(0.2)
        steps.note(f"it ended after {time.monotonic() - at:.1f} s, question: {asked}, messages: {p.said}")
        surface = p.start(entry)
        typed = program_blocks(d)[0]
        p.text("!")
        time.sleep(2)
        steps.picture("the second start")
        now = program_blocks(d)[0]
        steps.note(f"characters after the second start: {typed}, after one more key: {now}")
        if typed and now == typed:
            steps.fault("a program that hangs comes back hanging after Close and a new start")
        elif not typed and not asked and not p.said:
            steps.fault("CranOS ends a program that did not answer and says nothing about lost work")
        p.end(surface)
    with steps("a guest that dies tells the person"):
        p.said = []
        surface = p.start(test_program("crash"))
        end = time.monotonic() + 40
        while surface in p.sessions():
            assert time.monotonic() < end, "the guest did not die"
            p.message()
            time.sleep(0.2)
        for _ in range(10):
            p.message()
            time.sleep(0.3)
        steps.picture("after the end")
        time.sleep(6)
        steps.note(f"messages: {p.said}")
        told = [text for text in p.labels() if "ended without a warning" in text]
        assert told, "the window is gone and no text on the screen says why"
        steps.note(f"text on the screen: {told}")
        d.click(d.center(next(c for c in d.controls(clickable=True) if c["tag"].startswith("ended:open:"))))
        wait_for("the program again", p.sessions, 60)
        p.end_all()


def old_programs(p):
    """Start the programs of older images. A new CranOS brings its own start scripts for them."""
    steps, d = p.steps, p.d

    def start(entry, height=150):
        p.start(entry)
        state = d.get("/vm/window")
        # A program in the common window has no windows of its own in the list.
        sizes = [(w["w"], w["h"]) for w in state.get("v2_windows", [])] or [(state["width"], state["height"])]
        steps.note(f"windows: {sizes}")
        assert max(h for _, h in sizes) >= height, "a person cannot use a window of this size"

    def has_memory(entry):
        name = f"app:{entry['image']}/{entry['program']}"
        return any(found.partition("~")[0] == name for found in stored(p))

    for path, program, _ in p.args.old:
        first = f"start {program} of the image {path.stem}"
        with steps(first):
            entry = next(e for e in p.catalog() if (e["image"], e["program"]) == (path.stem, program))
            steps.note(f"home: {entry['home_dir']}")
            start(entry)
            time.sleep(15)  # A browser makes its profile now.
            steps.picture("later")
            p.end_all()
        with steps(f"start {program} from its kept memory", needs=[first]):
            steps.ready()
            wait_for("kept memory", lambda: has_memory(entry), 60)
            start(entry)
            # The copy is good for one start, so the list can have a new one already.
            source = container_source(p.start_log, entry["image"])
            assert source == "kept program", f"the program came from: {source}"
            p.end_all()
        if program == "firefox":
            with steps(f"start {program} with a small saved window", needs=[first]):
                steps.ready()
                save_size(p, "/" + entry["home_dir"].strip("/"), 500, 120)
                start(entry, height=300)
                p.end_all()


def quiet(p, seconds=100, limit=1500):
    """Wait until CranOS makes no container and writes no memory for some time. A person leaves the computer."""
    marks = ("[linux-base]", "[base-pool]", "[warm-pool]", "[vm-snapshot-s", "[guest-boot-ms]")

    def work():
        saved = p.d.get("/vm/snapshots")
        return (sum(line.startswith(marks) for line in p.log.read_text(errors="replace").splitlines()),
                len(saved["saving"]), saved["loading_percent"])

    began = changed = time.monotonic()
    last = work()
    while time.monotonic() - changed < seconds:
        assert time.monotonic() - began < limit, f"CranOS still works after {limit} s: {last}"
        time.sleep(2)
        if (now := work()) != last:
            last, changed = now, time.monotonic()
    p.steps.note(f"quiet after {changed - began:.0f} s")


def container_source(log, image):
    """Read in the log of one start where its container came from. The value is None without a mark.

    A start of Linux makes the start cold, also when the program came from a copy after it."""
    if "[guest-boot-ms] role=app" in log or re.search(r"\[guest-smp\] .* launching .* guest", log):
        return "cold"
    forks = re.findall(r"\[vm-snapshot\] forked '(base|app):([^'/~]+)", log)
    # One stored container can serve each image. The memory of a program belongs to its own image.
    return next(("stored container" if kind == "base" else "kept program" for kind, name in forks
                 if kind == "base" or name == image), None)


def stored(p):
    return [s["name"] for s in p.d.get("/vm/snapshots")["snapshots"]]


def before_power_off(p):
    """Open and close one of the installed programs. Install one more. Nobody opens the others."""
    steps, d = p.steps, p.d
    rows = [row for row in p.kept["rows"] if row]
    with steps("open and close one program"):
        quiet(p)
        p.start(rows[-1])
        p.kept["opened"] = [rows[-1]["label"]]
        p.end_all()
        quiet(p)
    with steps("install a program after the stored container was made"):
        if not p.args.late:
            raise NotRun("no --late package")
        copies = [name for name in stored(p) if name.startswith("base:")]
        steps.note(f"stored containers before the install: {copies}")
        p.kept["rows"].append(p.install(p.args.late))
        if not copies:
            steps.fault("no stored container is there, so the next power on does not show whether an install spoils it")
    with steps("turn the computer off"):
        d.press(tag="bar:system")
        d.press(tag="menu:shutdown")
        point = d.center(d.control(tag="restart:confirm", clickable=True))
        steps.picture("question")
        turns_off(d.client, p.log, lambda: d.click(point))


def after_power_on(p):
    """Start each installed program once. The log names the source of its container."""
    steps, starts = p.steps, {}
    # A person starts no service. CranOS must read its stored containers by itself.
    with steps("turn the computer on"):
        quiet(p)
        steps.note(f"stored: {stored(p)}")
    for entry in [row for row in p.kept["rows"] if row]:
        with steps(f"first start of {entry['label']} after the power on", needs=["turn the computer on"]):
            steps.ready()
            quiet(p, 15)  # CranOS writes the memory of the program before this one.
            p.start(entry)
            source, seconds = container_source(p.start_log, entry["image"]), steps.numbers[f"start of {entry['label']}"]
            if source == "kept program" and entry["label"] not in p.kept["opened"]:
                source = "prepared after the install, never opened by a person"
            starts[entry["label"]] = f"{source}, {seconds} s, load {os.getloadavg()[0]:.0f}"
            steps.note(f"{entry['label']}: {starts[entry['label']]}")
            p.end_all()
            assert source, "the log does not name the source of the container"
            assert source != "cold", f"Linux started for this click, {seconds} s to the first window"
    steps.numbers["first starts after the power on"] = starts


def emulator_seconds():
    """The processor time of the emulator. A real computer has no such number."""
    ticks = 0
    for pid in subprocess.run(["pgrep", "-P", str(os.getpid()), "qemu"], capture_output=True, text=True).stdout.split():
        fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
        ticks += int(fields[11]) + int(fields[12])
    return ticks / os.sysconf("SC_CLK_TCK")


def waiting(p, number, seconds=60):
    """Nobody touches the computer. Measure what the open programs cost."""
    d = p.d
    time.sleep(20)
    d.get("/desktop/pause")
    before, used, began = d.get("/vm/status"), emulator_seconds(), time.monotonic()
    time.sleep(seconds)
    passed, used = time.monotonic() - began, emulator_seconds() - used
    after = d.get("/vm/status")
    name = f"{number} waiting programs"
    pool = {key: after["vcpu_pool"][key] - before["vcpu_pool"].get(key, 0) for key in after["vcpu_pool"]}
    for key, what in ("guest_us", "in the programs"), ("look_us", "for looks at them"):
        if key in pool:
            p.steps.number(f"{name}, core time {what}", round(pool[key] / passed / 1e4, 2), "% of one core")
    if used:
        # The idle cores of CranOS do not sleep in an emulator, so this number is large without a program too.
        p.steps.note(f"{name}: the emulator uses {100 * used / passed:.0f} % of one core")
    p.steps.note(f"{name}, processors in a second: {({k: round(v / passed) for k, v in pool.items() if v > 0})}")
    p.steps.number(f"{name}, longest pause of the desktop", d.get("/desktop/pause")["longest_us"] / 1000, "ms")
    p.steps.number(f"{name}, memory", after["vm_arena_used_bytes"] >> 20, "MiB")
    rates = {key: round((value - before["smp_exits"][key]) / passed) for key, value in after["smp_exits"].items()}
    p.steps.note(f"{name}, exits of the guests in a second: {({k: v for k, v in rates.items() if v})}")


def many_programs(p):
    """Start one program after the other. The first click without a window must give a message."""
    steps, d = p.steps, p.d
    entries = [e for e in p.catalog() if e["program"].startswith("many")]
    assert entries, "the disk has no programs for this case, start it without --keep"
    refused = None

    def no_memory():
        """The panel for a program that did not start, because the memory belongs to the open ones."""
        return next((text for text in p.labels() if text.startswith("It needs ")), None)

    with steps("start more programs than CranOS can run"):
        waiting(p, 0)
        for number, entry in enumerate(entries, 1):
            known, p.said, began = p.sessions(), [], time.monotonic()
            p.launcher(entry["label"], f"launcher:container:{p.index(entry)}")

            def seen():
                return bool(p.message()) or no_memory() or p.sessions() - known
            try:
                wait_for("window or message", seen, 20)
            except AssertionError:
                steps.picture(f"after click {number}")
                raise AssertionError(f"the click on program {number} does nothing that a person can see") from None
            shown = time.monotonic() - began
            time.sleep(6)  # A start waits up to 5 s for memory before the refusal comes.
            if no_memory() or not p.sessions() - known:
                p.message()
                steps.picture(f"message for program {number}")
                refused = entry
                break
            steps.note(f"program {number}: window after {shown:.1f} s")
            assert p.sessions() - known, f"program {number} ended at once"
            if number in (1, 3):
                waiting(p, number)
        waiting(p, number - bool(refused))
        steps.number("programs at one time", number - bool(refused))
        if refused:
            steps.note(f"the reason: {no_memory() or p.said}")
            assert no_memory() or any("too many programs" in text for text in p.said), p.said
    with steps("close one program and start the refused one", needs=["start more programs than CranOS can run"]):
        if not refused:
            raise NotRun(f"all {len(entries)} programs run. Use a larger --programs")
        steps.ready()
        # A small program can give less memory back than the refused one needs.
        for _ in range(3 if no_memory() else 1):
            p.end(d.get("/vm/window")["surface_id"])
        p.start(refused)


def save_size(p, home, width, height):
    """Change the size of the main window in the profile of Firefox. Firefox opens with it."""
    bases = [home + base for base in ("/.mozilla/firefox", "/config/mozilla/firefox")]
    found = [f"{base}/{name}" for base in bases for name in p.folder(base) if name.endswith(".default-release")]
    assert len(found) == 1, (found, [sorted(p.folder(base)) for base in (home, *bases)])
    path = found[0] + "/xulstore.json"
    text = json.dumps({"chrome://browser/content/browser.xhtml": {"main-window": {
        "screenX": "0", "screenY": "0", "width": str(width), "height": str(height), "sizemode": "normal"}}})
    p.vfs("write", path, text=text)
    p.steps.note(f"{path}: {width} x {height}")


def full_disk(p):
    """Save more in the browser than the disk can hold. The old files must stay as they are."""
    steps, d = p.steps, p.d
    browser = installs(p)[0]
    downloads = browser["home_dir"] + "/Downloads"

    def free():
        return p.vfs("statfs", "/vol0/")["free_mib"]

    with steps("save files until the disk is full", needs=["install a browser"]):
        steps.ready()
        p.start(browser)
        p.end_all()
        p.open_folder("docs")
        p.open_with("work-day.html", browser["label"])
        p.page.wait("test page", seconds=300)
        p.page.click("save")
        wait_for("small file", lambda: p.folder(downloads).get("work-day.txt") == 14 * 8000, 60)
        room = free()
        steps.note(f"free: {room} MiB")
        p.said, began, before = [], time.monotonic(), room
        for count in range(1, 20):
            p.page.click("big")
            low, moved = free(), time.monotonic()
            # A save can be slow. It stands still when the free space stays the same for a minute.
            while time.monotonic() - moved < 60 and before - low < 250 and low > 32:
                time.sleep(1)
                p.message()
                if (now := free()) < low:
                    low, moved = now, time.monotonic()
            if count == 1:
                steps.number("a file of 256 MiB takes", round(time.monotonic() - began, 1), "s")
                steps.picture("first file")
            if low <= 32 or before - low < 250:
                break
            before = low
        time.sleep(10)
        steps.note(f"free after {count} files: {free()} MiB")
        steps.picture("full")
        p.message()
        # A preview in the Files window can hold these words too.
        said = [text for text in p.said + p.labels() if len(text) < 200]
        if not any("full" in text.lower() or "space" in text.lower() for text in said):
            steps.fault("CranOS shows no message about a full disk")
        steps.note(f"messages: {p.said}")
        names = p.folder(downloads)
        assert names.get("work-day.txt") == 14 * 8000, f"an old file is damaged: {names}"
        assert free() <= 32, "the disk did not become full"
    with steps("the browser works while the disk is full", needs=["save files until the disk is full"]):
        steps.ready()
        p.key("F5")
        p.page.wait("page after F5", seconds=60)
    with steps("the browser starts while the disk is full", needs=["save files until the disk is full"]):
        steps.ready()
        p.end_all()
        p.start(browser)


def add_files(disk, files, folders):
    """Write into the first partition of a disk image. It starts at 1 MiB."""
    commands = [f"mkdir {folder}" for folder in folders]
    for path, source in files.items():
        # A kept disk can have an older copy. The command rm reports a missing file on the error output.
        commands += [f"rm {path}", f"write {source} {path}", f"sif {path} mode 0100644"]
    subprocess.run(["debugfs", "-w", "-f", "-", f"{disk}?offset={1 << 20}"], input="\n".join(commands) + "\n",
                   text=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for path, source in files.items():
        found = subprocess.run(["debugfs", "-R", f"stat {path}", f"{disk}?offset={1 << 20}"], check=True,
                               capture_output=True, text=True).stdout
        assert f"Size: {Path(source).stat().st_size}" in found, (path, found)


def clean(disk):
    """Replay the journal of the first partition. The end of an emulator is a power cut for its disks."""
    with open(disk, "rb") as file:
        file.seek(2 * 512 + 32)  # The first entry of the GPT holds the first and the last sector.
        first, last = struct.unpack("<QQ", file.read(16))
    part, whole = disk.with_name("part.img"), disk.with_name("whole.img")

    def copy(source, target, skip, seek, count):
        subprocess.run(["dd", f"if={source}", f"of={target}", "bs=1M", "conv=sparse,notrunc", "status=none",
                        "iflag=skip_bytes,count_bytes,fullblock", "oflag=seek_bytes",
                        f"skip={skip}", f"seek={seek}", f"count={count}"], check=True)

    start, end = first * 512, (last + 1) * 512
    size = disk.stat().st_size
    copy(disk, part, start, 0, end - start)
    with open(part, "r+b") as file:
        file.truncate(end - start)
    done = subprocess.run(["e2fsck", "-fy", part], capture_output=True, text=True)
    assert done.returncode in (0, 1), done.stdout[-600:]
    copy(disk, whole, 0, 0, start)
    copy(part, whole, 0, start, end - start)
    copy(disk, whole, end, end, size - end)
    with open(whole, "r+b") as file:
        file.truncate(size)
    whole.rename(disk)
    part.unlink()


def windows_disk(tmp):
    """Make a second drive with one NTFS volume, or return None without mkntfs."""
    if not shutil.which("mkntfs"):
        return None
    part, disk = tmp / "windows.part", tmp / "windows.img"
    subprocess.run(["truncate", "-s", "3G", part], check=True)
    subprocess.run(["mkntfs", "-F", "-Q", "-q", part], check=True, stdout=subprocess.DEVNULL)
    write_disk(disk, [(part, WINDOWS)])
    return disk


def fill(disk, room):
    """Reserve blocks of the first partition until `room` MiB stay free."""
    def ask(command, *options):
        return subprocess.run(["debugfs", *options, "-R", command, f"{disk}?offset={1 << 20}"], check=True,
                              capture_output=True, text=True).stdout

    stats = ask("stats")
    free, size = (int(re.search(rf"{name}:\s+(\d+)", stats)[1]) for name in ("Free blocks", "Block size"))
    # One file of ext4 holds at most 16 TiB. The tables of the file need a few blocks too.
    count = free - (room << 20) // size
    assert count > 0, f"only {free * size >> 20} MiB are free"
    empty = Path(disk).with_name("empty")
    empty.touch()
    ask(f"write {empty} filler", "-w")
    ask(f"fallocate filler 0 {count - 1}", "-w")
    ask(f"sif filler size {count * size}", "-w")


def test_image(tmp, source, many=0):
    """Put a program that never ends and a program that kills its guest into a copy of the image."""
    image = tmp / "desktop.img"
    subprocess.run(["cp", "--sparse=always", source, image], check=True)
    for name, flags in (("test_unsaved", ["-lX11"]), ("test_tone", ["-lasound", "-lm"])):
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", HERE / f"{name}.c", *flags, "-o", tmp / name],
                       check=True)
    (tmp / "refuses.sh").write_text("exec /mnt/test_unsaved refuse\n")
    (tmp / "mounted.sh").write_text(
        'echo "REPORT mount=[$(cat /host/docs/note.txt 2>&1)]" >&2\nexec /mnt/test_unsaved\n')
    (tmp / "crash.sh").write_text("/mnt/test_tone 480 left crash 12 &\nexec /mnt/test_unsaved\n")
    names = ["refuses", "crash", "mounted", *(f"many{number}" for number in range(1, many + 1))]
    for name in names[3:]:
        (tmp / f"{name}.sh").write_text("exec /mnt/test_unsaved\n")
    commands = folder_support(tmp)
    commands += [f"write {name} /{name}\nsif /{name} mode 0100755" for name in ("test_unsaved", "test_tone")]
    commands += ["sif /test_tone mode 0104755", "sif /test_tone uid 0"]
    commands += [f"write {name}.sh /apps/{name}.sh\nsif /apps/{name}.sh mode 0100755"
                 for name in names]
    subprocess.run(["debugfs", "-w", "-f", "-", image], cwd=tmp, input="\n".join(commands) + "\n", text=True,
                   check=True, stdout=subprocess.DEVNULL)
    return image


def boot(case, args):
    folder = args.capture / case
    with tempfile.TemporaryDirectory(prefix="cranos-day-", dir=args.work) as directory:
        tmp = Path(directory)
        # The storage service has its own kernel. The other one cannot open NTFS.
        kernels = {"/cranos/vmlinuz-cranos-app": args.kernel, "/cranos/vmlinuz-cranos-storage": args.storage_kernel}
        catalog, files, folders = "", dict(kernels), ["/docs"]
        windows = windows_disk(tmp) if case == "old" else None
        seed = tmp / "pkgbuilder.img"
        if case == "first":
            seed = tmp / "empty.txt"
            seed.write_text("\n")
        elif case == "old":
            # The programs start without a new pkgbuilder.img beside them.
            seed = tmp / "room.img"
            subprocess.run(["truncate", "-s", f"{args.room}G", seed], check=True)
            files.update({f"/cranos/{path.name}": path for path, _, _ in args.old})
            # The first volume with NTFS is the small one at the end of the test disk.
            homes = "/ntfs1/homes" if windows else "/vol0/homes"
            catalog = "".join(f"{path.stem} {program}{options}+home=dir:{homes}/{path.stem}-{program} Old {program}\n"
                              for path, program, options in args.old)
        elif case == "many":
            seed = tmp / "room.img"
            subprocess.run(["truncate", "-s", "2G", seed], check=True)
            files["/cranos/desktop.img"] = test_image(tmp, args.image, many=args.programs)
            catalog = "".join(f"desktop many{number}+ram=512{args.row} Program {number}\n"
                              for number in range(1, args.programs + 1))
        else:
            subprocess.run(["cp", "--sparse=always", args.builder, seed], check=True)
            # The hole at the end takes no blocks. It leaves room for the new images on the volume.
            subprocess.run(["truncate", "-s", f"+{args.room}G", seed], check=True)
            catalog = "pkgbuilder pkgbuilder+web+ram=8192+vcpus=4 Arch Package Builder\n"
            files["/docs/work-day.html"] = HERE / "work_day_page.html"
            (tmp / "note.txt").write_text(NOTE)
            files["/docs/note.txt"] = tmp / "note.txt"
            if args.image:
                files["/cranos/desktop.img"] = test_image(tmp, args.image)
                catalog += ("desktop refuses+home=dir:/vol0/homes/refuses Refuses\n"
                            "desktop crash+audio+home=dir:/vol0/homes/crash Crash\n"
                            "desktop mounted+mount=docs=/vol0/docs:ro+home=dir:/vol0/homes/mounted Mounted\n")
        disk, esp = tmp / "data.img", tmp / "esp.img"
        build_gpt_ext4_disk(str(seed), str(disk), str(tmp / "root"), kernel=str(args.kernel))
        add_files(disk, files, folders)
        # The kept disk holds the programs. The EFI is always the one under test.
        kept = {}
        if case not in ("first", "old") and args.keep and (args.keep / "kept.json").exists():
            kept = json.loads((args.keep / "kept.json").read_text())
            catalog = kept["catalog"]
            subprocess.run(["cp", "--sparse=always", args.keep / disk.name, disk], check=True)
            clean(disk)
            add_files(disk, {"/docs/work-day.html": HERE / "work_day_page.html", **kernels}, [])
        if case == "full":
            fill(disk, 450)
        (tmp / "LINUX.CFG").write_text(catalog)
        extra = [("CRANOSBL.CPO", str(args.initrd)), ("STORAGE.CPO", str(args.storage_initrd))]
        if catalog:
            extra.append(("LINUX.CFG", str(tmp / "LINUX.CFG")))
        token = secrets.token_hex(32)
        build_image(str(args.efi), str(esp), None, token=token, no_vnc=True, extra_esp_files=extra,
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        endpoint, record = tmp / "monitor", folder / "sound.wav"
        folder.mkdir(parents=True, exist_ok=True)

        if case == "cold" and not kept:
            raise SystemExit("the case cold needs the disks of the case install in --keep")
        turns = {"cold": [before_power_off, after_power_on]}.get(case, [None])
        steps = None

        def exercise(port, turn):
            with socket.socket(socket.AF_UNIX) as sock:
                sock.settimeout(60)
                sock.connect(str(endpoint))
                with sock.makefile("rb") as stream:
                    person = Person(port, args, folder, tmp / "serial.log", token, Monitor(sock, stream))
                    person.kept = kept
                    if steps:  # The same table goes on after a power off.
                        steps.desktop, person.steps = person.d, steps
                    if turn:
                        turn(person)
                    elif case == "install":
                        kept.update(rows=installs(person))
                        kept["catalog"] = person.d.client.get("/esp/read?path=/EFI/CRANOS/LINUX.CFG")[0].decode()
                        time.sleep(40)  # The end of the emulator is a power cut for the disks.
                    elif case == "day":
                        day(person, record)
                    else:
                        {"first": first_start, "full": full_disk, "old": old_programs, "many": many_programs}[case](person)
                    if case == "old" and not windows:
                        person.steps.not_tested("a home on NTFS, because this computer has no mkntfs")
                    return person.steps

        try:
            for number, turn in enumerate(turns):
                endpoint.unlink(missing_ok=True)
                steps = probe(tmp, esp, model_disk=disk, volumes=[windows] if windows else [],
                              memory_mib=8192 if case == "first" else 20480, cpus=8,
                              allow_web=True, allow_reboot=True, console_token=token, no_vnc=True, audio_capture=record,
                              extra_devices=["-qmp", f"unix:{endpoint},server=on,wait=off"],
                              exercise=lambda port, turn=turn: exercise(port, turn))
                if number + 1 < len(turns):
                    shutil.copyfile(tmp / "serial.log", folder / f"serial-{number + 1}.log")
            return steps
        finally:
            shutil.copyfile(tmp / "serial.log", folder / "serial.log")
            if case == "install" and kept:
                args.keep.mkdir(parents=True, exist_ok=True)
                subprocess.run(["cp", "--sparse=always", disk, args.keep], check=True)
                (args.keep / "kept.json").write_text(json.dumps(kept))


def old_image(text):
    image, _, program = text.rpartition(":")
    program, plus, options = program.partition("+")
    return Path(image).resolve(strict=True), program, plus + options


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "kernel", "storage-kernel", "initrd", "storage-initrd", "capture"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--builder", type=Path, help="pkgbuilder.img, for the case day")
    parser.add_argument("--image", type=Path,
                        help="desktop.img from linux_app/build.py --audio, for the hanging program")
    parser.add_argument("--case", choices=("first", "install", "day", "full", "cold", "many", "old"), action="append",
                        help="the default is first and day. The case install keeps the disks for later days")
    parser.add_argument("--keep", type=Path,
                        help="folder with the disks of the case install. A second install adds the missing programs")
    parser.add_argument("--old", action="append", default=[], metavar="IMAGE:PROGRAM[+OPTIONS]", type=old_image,
                        help="for the case old, with the options of its row in LINUX.CFG, such as disk.img:firefox+web")
    parser.add_argument("--browser", default="firefox")
    parser.add_argument("--second", default="keepassxc")
    parser.add_argument("--aur", default="google-chrome", help="an empty text skips the AUR")
    parser.add_argument("--asks", default="vlc", help="program with a question at its first start, an empty text skips it")
    parser.add_argument("--late", default="galculator",
                        help="program for an install after the first stored container, an empty text skips it")
    parser.add_argument("--row", default="", metavar="OPTIONS",
                        help="more options for each program of the case many, such as +web")
    parser.add_argument("--programs", type=int, default=15, help="number of the programs in the case many")
    parser.add_argument("--gpu", action="store_true", help="keep the graphics card on for the new programs")
    parser.add_argument("--room", type=int, default=12, help="GiB of free space on the data disk")
    parser.add_argument("--sound", type=int, default=75, help="seconds of sound during the file saves")
    parser.add_argument("--timeout", type=int, default=1500, help="seconds for one install")
    parser.add_argument("--work", type=Path, help="folder for the temporary disks")
    args = parser.parse_args()
    cases = args.case or ["first", "day"]
    if not {"first", "old", "many"} >= set(cases) and not args.builder:
        parser.error("the other cases than first, many and old need --builder")
    if "many" in cases and not args.image:
        parser.error("the case many needs --image")
    if {"install", "full", "cold"} & set(cases) and not args.keep:
        parser.error("the cases install, full and cold need --keep")
    if "old" in cases and not args.old:
        parser.error("the case old needs --old")
    results = [boot(case, args) for case in cases]
    last = results[-1]
    if {"day", "install"} & set(cases):
        if not args.gpu:
            last.not_tested("a program with the graphics card, because the emulator has none and the installer got no for it")
        if "chrome" in args.aur:
            last.not_tested(f"pages in {args.aur}, because it asks a person to accept its terms first")
    if "cold" not in cases and {"day", "install"} & set(cases):
        last.not_tested("the first click after a power on, see --case cold")
    if {"day", "install"} & set(cases) and "many" not in cases:
        last.not_tested("more programs than CranOS can run, see --case many")
    if {"day", "install"} & set(cases) and "old" not in cases:
        last.not_tested("programs and homes from an older CranOS, see --case old")
    print("\n".join(steps.table() for steps in results), flush=True)
    failed = [name for steps in results for name in steps.failed()]
    print(json.dumps({"failed": failed, "faults": sum(len(steps.faults) for steps in results)}))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
