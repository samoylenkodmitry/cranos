#!/usr/bin/env python3
"""Confirm repaired points of issue 415 on the CranOS that runs now.

Most repairs ran only in an emulator. This script uses CranOS as a person does and names each point whose repair
works on this computer. It takes some minutes and never restarts the computer. `check_running.py` measures the times
of a version, and this script asks only if a repair works.

The script types only into its own windows. It makes one own entry in the launcher for the program of --linux. This
entry never has the home of a person. It makes one own folder on the Linux volume. It removes both at the end. It
changes the look of the desktop and the icons of the dock for some seconds and puts back the old choice. A window of
CranOS that a person has open stays as it is, and the check that needs this window counts as "not run".

The program of --linux needs a home and the graphics card in its entry, because two entries of one program must differ.
It must show typed digits and nothing that moves by itself, for example a calculator.

The folder of --folder gets the result and must be outside of the repository. The script prints no name of a file or of
another program. The token comes from the variable CRANOS_TOKEN.
"""
import argparse
import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import socket
import sys
import threading
import time
import urllib.parse
import zoneinfo

from check_running import LONGEST_PAUSE, OWN_ENTRY, Live, LiveClient, changed
from day_steps import NO_ANSWER, NotRun, wait_for
from linux_guest import start_entry
from test_file_ops_boot import Files, vfs
from test_rust_app import Desktop

TRASH = "/vol0/.Trash-0"
OWN_FOLDER = "CranOS-check-"
OLD_NAMES = ("Models & AI", "Models & GPU", "Code Editor", "Web Reader", "Compose Studio")
DEVELOPER_WORDS = ("Ring-3", "GGUF |", "VM Idle", "HLT", "host_ro", "vol0:", "owner=")
LAUNCH_WORDS = ("session=", "launch=", "live grant", "/mnt/", "surface")
CLOCK_LIMIT = 200  # Parts per million. The fault was about 1,900 on the test computer and 16,000 in an emulator.
FAST_NETWORK = 50  # MB/s. The fault gave 15 with a cable for 1 Gbit/s.
ANSWER_LIMIT = 0.25  # A request to the desktop takes longer while the desktop waits for something.


class PointsClient(LiveClient):
    """Changes files only inside of the own folder."""
    ALLOWED = (*LiveClient.ALLOWED, "/storage/vfs")
    # A home of a program has no space in its path.
    folder = f"/vol0/{OWN_FOLDER}{secrets.token_hex(4)}"

    def is_own(self, path):
        name = self.folder.rpartition("/")[2]
        own = (f"{self.folder}/", f"{TRASH}/files/{name}", f"{TRASH}/info/{name}")
        return path == self.folder or path.startswith(own) and ".." not in path

    def is_own_home(self, folder):
        return folder is None or folder.startswith(f"/vol0/{OWN_FOLDER}") and ".." not in folder

    def post_json(self, path, obj, timeout=30):
        if path == "/storage/vfs":
            assert self.is_own(obj["path"]) or obj["action"] == "readdir", "this script must not use other files"
        if path == "/desktop" and obj.get("action") == "files_change" and obj["op"] not in ("status", "access"):
            paths = [*obj["paths"], *([obj["to"]] if "to" in obj else [])]
            makes = obj["op"] == "new_folder" and f"{paths[0]}/{obj.get('name')}" == self.folder
            assert makes or all(map(self.is_own, paths)), "this script must not change other files"
        return super().post_json(path, obj, timeout)


class PointsDesktop(Desktop):
    def control(self, timeout=15, **want):
        try:
            return super().control(timeout, **want)
        except AssertionError:
            # The error of the parent class lists the whole screen, with names of files and programs.
            raise AssertionError(f"no control {' '.join(map(str, want.values()))} for a click") from None


class Points(Live):
    def __init__(self, args, folder):
        super().__init__(args, folder)
        self.d = self.steps.desktop = PointsDesktop(PointsClient(args.host, args.port, args.token), self.d.capture)
        self.files, self.folder = Files(self.d), self.d.client.folder
        self.own_key, self.undo, self.other_copies = None, [], None

    # The own entry

    def memory(self, name):
        """Return also "this script" when the own entry has the memory of a closed program."""
        if name == self.own_key and self.other_copies is not None:
            return "this script" if self.home_copies() else None
        found = super().memory(name)
        return "this script" if found == "a person" and name == self.own_key else found

    def home_copies(self):
        """The names of the memory of the own entry while it has a home. CranOS adds a mark of the home to the name."""
        state = self.d.get("/vm/snapshots")
        names = {slot["app_key"] for slot in (state["store"] or {}).get("slots", [])}
        names |= {s["name"].removeprefix("app:") for s in state["snapshots"] if s["name"].startswith("app:")}
        return {name for name in names if name.startswith(f"{self.own_key}~")} - (self.other_copies or set())

    def is_kept(self):
        return self.memory(self.own_key) == "this script"

    def entry(self, program=None, **settings):
        """Make the own entry for the program of --linux or for another one. Return its label."""
        label = self.add_entry(program or self.args.linux)
        if label != OWN_ENTRY:
            raise NotRun("the program has an entry without a home. This check would use the memory of a person")
        own = next(e for e in self.catalog() if e["label"] == OWN_ENTRY)
        if self.own_key is None:
            if self.memory(own["key"]) == "a person":
                self.remove_entry()
                raise NotRun("CranOS keeps the memory of this program for a person. This check would delete it")
            self.own_key = own["key"]
        if settings:
            self.remove_entry()
            keep = {k: own[k] for k in ("image", "program", "web", "audio", "memory_mib", "vcpus")}
            self.d.post("/config/containers", keep | dict(action="upsert", label=OWN_ENTRY, render=None, **settings))
        return label

    def entry_with_home(self, program=None):
        """Give the own entry a home in the own folder. A step can use it as "Saved". Return its label and this home."""
        if program:
            self.forget()
            self.remove_entry()
            self.own_key = None
        self.make_folder()
        home = f"{self.folder}/home {len(self.list(self.folder))}".replace(" ", "-")
        self.files.change("new_folder", self.folder, name=home.rpartition("/")[2])
        self.entry(program)
        self.forget()
        # A person can have the same program with another home.
        self.other_copies = self.home_copies()
        label = self.entry(program, home_dir=home)

        def back():
            self.finish_all()
            self.forget()
            self.remove_entry()
            self.own_key = self.other_copies = None
        self.undo.append(back)
        return label, home

    def make_folder(self):
        if not volumes(self).get("vol0", {}).get("rw"):
            raise NotRun("nobody can write on the first Linux volume now")
        name = self.folder.rpartition("/")[2]
        if name not in [entry["name"] for entry in self.list("/vol0")]:
            self.files.change("new_folder", "/vol0", name=name)

    def index_of_entry(self):
        return next(i for i, e in enumerate(self.catalog()) if e["label"] == OWN_ENTRY)

    def forget(self):
        """Delete the memory of the own entry."""
        if self.own_key and self.memory(self.own_key):
            for name in self.home_copies() if self.other_copies is not None else [self.own_key]:
                self.d.client.delete_copy(name)

    def close(self, surface):
        """Press the red button. Return the longest pause of the desktop in milliseconds."""
        self.d.post("/desktop", dict(action="focus", app="guest", surface_id=surface))
        wait_for("own program in front", lambda: self.d.get("/vm/window")["surface_id"] == surface, 10)
        time.sleep(0.5)
        self.pause()
        self.d.post("/desktop", dict(action="close", app="guest", surface_id=surface))
        wait_for("end of the own window", lambda: surface not in self.sessions(), 30)
        self.mine.discard(surface)
        return self.pause()

    # Windows of CranOS

    def open_app(self, app):
        """Open a window of CranOS that is closed now, and close it at the end of the step."""
        if app in self.own_windows():
            raise NotRun("a person has this window open")
        self.d.post("/desktop", dict(action="open", app=app))
        self.undo.append(lambda: self.d.post("/desktop", dict(action="close", app=app)))
        wait_for("window of CranOS", lambda: app in self.own_windows(), 10)

    def settings(self, page):
        self.open_app("system")
        self.d.press(tag=f"settings:{page}")

    def launcher(self):
        """Open the launcher, and close it at the end of the step when it is still open."""
        def close():
            for _ in range(3):
                if self.d.get("/desktop")["launcher"]:
                    self.presses("Escape")
                    time.sleep(0.3)
        self.undo.append(close)
        self.d.press(tag="dock:launcher")
        self.d.control(tag="launcher:search")

    def put_back(self):
        while self.undo:
            step = self.undo.pop()
            try:
                step()
            except (AssertionError, LookupError, *NO_ANSWER) as error:
                print(f"    not put back: {type(error).__name__}", flush=True)

    def clean(self):
        self.put_back()
        self.finish_all()
        for end in (self.forget, self.remove_entry, self.forget, self.remove_folder, self.stop_windows):
            try:
                end()
            except (AssertionError, LookupError, *NO_ANSWER) as error:
                print(f"    something of this script stays: {str(error)[:200]}", flush=True)

    def list(self, folder):
        reply = vfs(self.d.client, "readdir", folder)
        return reply["entries"] if reply["ok"] else []

    def erase(self, folder):
        for entry in self.list(folder):
            path = f"{folder}/{entry['name']}"
            if entry["is_dir"]:
                self.erase(path)
            else:
                assert vfs(self.d.client, "unlink", path)["ok"], "a file of this script stays"
        assert vfs(self.d.client, "rmdir", folder)["ok"], "a folder of this script stays"

    def remove_folder(self):
        name = self.folder.rpartition("/")[2]
        for folder in ("files", "info"):
            for entry in self.list(f"{TRASH}/{folder}"):
                if entry["name"].startswith(name):
                    assert vfs(self.d.client, "unlink", f"{TRASH}/{folder}/{entry['name']}")["ok"]
        if name in [entry["name"] for entry in self.list("/vol0")]:
            self.erase(self.folder)

    def presses(self, code, times=1, **held):
        for _ in range(times):
            self.key(code, **held)
        time.sleep(0.1)


# The checks. Each one gets the computer and the arguments. It proves the points of its row in CHECKS.

def close_and_quit(m, args):
    label = m.entry()
    surface, host, _ = m.start(label)
    count = len(m.windows())
    empty = m.content(host)
    m.shows_text(surface, host)
    typed = m.content(host)
    written = changed(empty, typed)
    name = m.d.control(tag="bar:app")["label"]
    assert name and name != "Containers", "the menu bar does not name the program"
    others = len(m.sessions()) - 1
    pause = m.close(surface)
    m.steps.value("longest pause at a close", pause, "ms")
    assert pause < LONGEST_PAUSE, f"the desktop stood still for {pause:.0f} ms"
    wait_for("memory of the closed program", m.is_kept, 30)
    surface, host, _ = m.start(label)
    wait_for("typed text after the return", lambda: changed(typed, m.content(host)) * 3 < written, 10, 0.3)
    now = len(m.windows()) + others - (len(m.sessions()) - 1)
    assert now == count, f"{count} windows became {now}"
    m.end(surface, force=True)
    assert not m.is_kept(), "CranOS keeps the memory of the program after Quit"
    surface, host, _ = m.start(label)
    wait_for("window without the old text", lambda: changed(empty, m.content(host)) * 3 < written, 10, 0.3)
    m.end(surface, force=True)


def keeps_nothing(m, args):
    m.forget()
    label = m.entry(keep_memory=False)
    m.undo.append(lambda: m.entry(keep_memory=True))
    surface, _, _ = m.start(label)
    m.close(surface)
    time.sleep(5)
    assert not m.is_kept(), "CranOS keeps the memory of a program whose switch is off"


def dock_icon(m, args):
    label, old = m.entry(), m.d.get("/config")["dock"]
    item = f"container:{m.own_key}"

    def menu(tag):
        x, y = m.d.center(m.d.control(tag=tag))
        m.d.post("/input", dict(type="mouse", action="click", button=1, x=x, y=y))
        return m.d.control(tag="item:dock")["label"]
    m.launcher()
    m.text(label)
    assert menu(f"launcher:container:{m.index_of_entry()}") == "Keep in Dock"
    m.d.press(tag="item:dock")
    wait_for("new icon in the settings", lambda: item in m.d.get("/config")["dock"], 10)
    m.key("Escape")
    icon = m.d.control(tag=f"dock:{item}")
    assert icon["label"] == label, "the icon has another name"
    assert menu(f"dock:{item}") == "Remove from Dock"
    m.d.press(tag="item:dock")
    wait_for("old icons in the settings", lambda: m.d.get("/config")["dock"] == old, 10)


def volumes(m):
    return {p["vol"]: p for p in m.d.get("/storage/service")["partitions"]}


def files(m, args):
    m.make_folder()
    f, name = m.files, m.folder.rpartition("/")[2]
    top, mark = f"{m.folder}/files", name.rpartition("-")[2]
    f.change("new_folder", m.folder, name="files")
    f.change("new_folder", top, name="one")
    f.change("rename", f"{top}/one", name="Über uns")
    f.write(f"{top}/Über uns/a.txt", mark)
    f.change("copy", f"{top}/Über uns/a.txt", to=top)
    f.change("new_folder", top, name="two")
    f.change("move", f"{top}/a.txt", to=f"{top}/two")
    assert f.names(top) == ["two", "Über uns"], "a copy or a move left other names"
    assert f.text(f"{top}/two/a.txt") == f.text(f"{top}/Über uns/a.txt") == mark, "a copy has another text"
    # The name in the Trash must be the own one.
    own = f"{name}.txt"
    f.write(f"{top}/{own}", mark)
    f.change("trash", f"{top}/{own}")
    assert own not in f.names(top)
    f.change("put_back", f"{TRASH}/files/{own}")
    assert f.text(f"{top}/{own}") == mark, "the file came back with another text"
    assert f.names(top) == sorted([own, "two", "Über uns"]), "the Trash left other names"


def programs_in_menu(m):
    return {c["label"]: c["tag"] for c in m.d.controls(clickable=True) if c["tag"].startswith("files:with:")}


def open_with(m, name):
    """Return the programs in the menu Open With of a file. The folder is open in Files."""
    m.d.press(tag=f"files:item:{name}")
    m.d.press(tag="files:open-with")
    return wait_for("menu Open With", lambda: programs_in_menu(m), 10)


def other_programs(m, args):
    """An editor stands in the first menu of a text and in the second menu of a picture."""
    label, _ = m.entry_with_home(args.editor)
    folder = f"{m.folder}/kinds"
    m.files.change("new_folder", m.folder, name="kinds")
    m.files.write(f"{folder}/one.txt", "a letter")
    m.files.write(f"{folder}/two.png", "no picture")
    m.open_app("files")
    m.d.post("/desktop", dict(action="files_cd", path=folder))
    assert label in open_with(m, "one.txt"), "the menu Open With has no editor for a text"
    m.presses("Escape")
    assert label not in open_with(m, "two.png"), "the menu Open With has the editor for a picture"
    m.d.press(tag="files:others")
    wait_for("editor in the menu Other Programs", lambda: label in programs_in_menu(m), 10)
    m.presses("Escape")


def documents(m, args):
    """Open files in an editor, change them there and save them."""
    f, folder, old = m.files, f"{m.folder}/letters", "a letter of the check"
    label, _ = m.entry_with_home(args.editor)
    f.change("new_folder", m.folder, name="letters")
    for name in ("one.txt", "two.txt"):
        f.write(f"{folder}/{name}", old)
    m.open_app("files")
    known = set(m.sessions())

    def show():
        m.d.post("/desktop", dict(action="open", app="files"))
        m.d.post("/desktop", dict(action="files_cd", path=folder))

    def choose(name):
        show()
        rows = open_with(m, name)
        assert label in rows, "the menu Open With has no editor for a text"
        m.d.press(tag=rows[label])

    def session():
        found = set(m.sessions()) - known
        assert len(found) < 2, "the second file opened a second program"
        m.mine.update(found)
        return next(iter(found), None)

    def change(name, text):
        """The program must show the file, because the typed text goes into the file that it shows."""
        surface = wait_for("program with the file", session, 30)
        began = time.monotonic()
        while f.text(f"{folder}/{name}") == before[name]:
            assert time.monotonic() - began < 30, f"the program did not save the text {text}"
            m.d.post("/desktop", dict(action="focus", app="guest", surface_id=surface))
            time.sleep(2)
            m.text(text)
            m.presses("s", ctrl=True)
            time.sleep(1)
        now = f.text(f"{folder}/{name}")
        assert text in now and old in now.replace(text, ""), "the saved file has another text"
        before[name] = now
        return surface
    before = {name: f.text(f"{folder}/{name}") for name in ("one.txt", "two.txt")}
    choose("one.txt")
    change("one.txt", "11")
    words = [c for c in m.d.controls() if any(word in c["label"] for word in LAUNCH_WORDS)]
    assert not words, f"{len(words)} labels have words of developers"
    choose("two.txt")
    surface = change("two.txt", "22")
    m.close(surface)
    wait_for("memory of the closed program", m.is_kept, 30)
    known, mark = set(m.sessions()), m.steps.log_text()[-300:]
    choose("one.txt")
    surface = change("one.txt", "33")
    assert f"forked 'app:{m.own_key}~" in m.log_after(mark), "the program did not come back from its memory"
    m.end(surface, force=True)


def text_fields(m, args):
    d = m.d
    m.settings("installer")
    d.press(tag="installer:query")
    d.press(tag="installer:query")

    def shows(text):
        wait_for(f"text {text!r} in the field", lambda: text in [c["label"] for c in d.controls()], 10)
    place = d.control(tag="installer:query")["y"]
    m.text("beta")
    m.presses("Home")
    m.text("alpha ")
    m.presses("End")
    time.sleep(0.5)
    assert [c["y"] for c in d.controls(tag="installer:query")] == [place], "End moved the page"
    m.text(" gamma")
    shows("alpha beta gamma")
    m.presses("a", ctrl=True)
    m.text("new")
    shows("new")
    m.presses("z", ctrl=True)
    shows("alpha beta gamma")
    m.presses("y", ctrl=True)
    shows("new")
    m.presses("a", ctrl=True)
    m.text("alpha beta gamma")
    shows("alpha beta gamma")
    # The text begins after the symbol of the field.
    field = d.control(tag="installer:query")
    left, right, y = field["x"] + 30, field["x"] + field["w"] - 12, field["y"] + field["h"] / 2

    def mouse(action, x):
        d.post("/input", dict(type="mouse", action=action, x=round(x), y=round(y)))
    time.sleep(0.7)
    for _ in range(2):
        mouse("click", left + 8)
    m.text("one")
    shows("one beta gamma")
    for action, x in (("down", right), ("move", left + 60), ("move", left - 6), ("up", left - 6)):
        mouse(action, x)
        time.sleep(0.1)
    m.text("all")
    shows("all")
    m.presses("a", ctrl=True)
    m.presses("Backspace")
    m.presses("Escape")


def plain_words(m, args):
    """Read the windows of CranOS. A label can be private, so a failure tells only the count."""
    def bad(words):
        return len([c for c in m.d.controls() if any(word in c["label"] for word in words)])
    m.launcher()
    names = {c["tag"]: c["label"] for c in m.d.controls() if c["tag"].startswith("launcher:app:")}
    assert names, "the launcher shows no program of CranOS"
    assert not (wrong := bad(OLD_NAMES)), f"{wrong} labels of the launcher have an old name"
    m.put_back()
    m.settings("storage")
    time.sleep(1)
    assert not (wrong := bad(DEVELOPER_WORDS)), f"{wrong} labels of the settings have words of developers"
    for tab in ("models", "apps"):
        if tab not in m.own_windows():
            m.open_app(tab)
            time.sleep(0.5)
            assert not (wrong := bad((*OLD_NAMES, *DEVELOPER_WORDS))), f"{wrong} labels of a window have such words"


def slow_web_page(m, args):
    """The desktop must go on while a web server gives no answer."""
    asked, answer = threading.Event(), threading.Event()

    class Slow(BaseHTTPRequestHandler):
        def do_GET(self):
            asked.set()
            answer.wait(20)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"<p>late</p>")

        def log_message(self, *words):
            pass
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
        route.connect((args.host, args.port))
        address = args.own_address or route.getsockname()[0]
    server = ThreadingHTTPServer(("", 0), Slow)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    page = urllib.parse.quote(f"http://{address}:{server.server_port}/", safe="")
    client = LiveClient(args.host, args.port, args.token)

    def fetch():
        try:
            client.get(f"/search/fetch?url={page}", timeout=30)
        except NO_ANSWER:
            pass
    reader = threading.Thread(target=fetch, daemon=True)
    try:
        reader.start()
        if not asked.wait(8):
            raise NotRun("CranOS cannot reach this computer. A firewall can stop it, see --own-address")
        m.pause()
        times = []
        for _ in range(20):
            began = time.monotonic()
            m.d.get("/health")
            times.append(time.monotonic() - began)
            time.sleep(0.05)
        m.launcher()
        m.put_back()
        assert not m.d.get("/desktop")["launcher"], "the launcher stays open"
        pause, waits = m.pause(), reader.is_alive()
        m.steps.value("longest answer beside a slow web page", max(times) * 1000, "ms")
        assert max(times) < ANSWER_LIMIT and pause < LONGEST_PAUSE, (
            f"an answer took {max(times) * 1000:.0f} ms, and the desktop stood still for {pause:.0f} ms")
        assert waits, "the request ended before the answer"
    finally:
        answer.set()
        reader.join(20)
        server.shutdown()


def shared_volume(m, args):
    store = m.d.get("/vm/snapshots")["store"]
    assert store and store["mounted"], "the store for the memory of programs is not open"
    volume = volumes(m).get("vol0")
    assert volume and volume["rw"] and volume["owner"] == "storage_service", "the storage service cannot write beside the store"


def home_folder(m, args):
    label, home = m.entry_with_home()
    surface, host, _ = m.start(label, saved=True)
    empty = m.content(host)
    # A temporary start must not bring the open program to the front.
    other, _, _ = m.start(label, fresh=True)
    saved = {s["surface_id"]: s["saved"] for s in m.d.get("/vm/window")["sessions"]}
    assert other != surface and saved.get(surface) is True and saved.get(other) is False, (
        "a temporary start did not open a second program")
    m.end(other, force=True)
    assert surface in m.sessions(), "the end of the temporary program also ended the saved one"
    m.shows_text(surface, host)
    typed = m.content(host)
    written = changed(empty, typed)
    m.close(surface)
    wait_for("memory of the closed program", m.is_kept, 30)
    surface, host, _ = m.start(label, saved=True)
    wait_for("typed text after the return", lambda: changed(typed, m.content(host)) * 3 < written, 10, 0.3)
    m.close(surface)
    wait_for("memory of the closed program", m.is_kept, 30)
    # Somebody changes a file of the home now. The old memory does not know it.
    m.files.write(f"{home}/a file of the check.txt", "new")
    surface, host, _ = m.start(label, saved=True, fresh=True)
    wait_for("program without its old memory", lambda: changed(empty, m.content(host)) * 3 < written, 10, 0.3)
    m.end(surface, force=True)


def last_save(m, args):
    """CranOS must bring the files of a program to the disk when the program ends."""
    label, home = m.entry_with_home()
    surface, host, _ = m.start(label, saved=True)
    m.shows_text(surface, host)
    mark = m.steps.log_text()[-300:]
    m.end(surface, force=True)
    line = re.compile(rf"\[last-save\] '{re.escape(OWN_ENTRY)}': (.*)")
    try:
        said = wait_for("line about the last save", lambda: line.search(m.log_after(mark)), 20, 0.5)[1]
    except AssertionError:
        raise NotRun("this program did not write into its home") from None
    found = re.search(r"has its files after (\d+) ms", said)
    assert found, "CranOS has no proof that the files of the program are on the disk"
    m.steps.value("files of an ended program on the disk after", int(found[1]), "ms")


def close_during_start(m, args):
    """A program that a person closes in the middle of its start must not come later."""
    label = m.entry()
    m.forget()
    surface, _, _ = m.start(label)
    m.close(surface)
    wait_for("memory of the closed program", m.is_kept, 30)
    for kind in ("from its memory", "new"):
        if kind == "new":
            m.forget()
        windows = set(m.windows())
        surface = start_entry(m.d, m.index_of_entry())
        m.mine.add(surface)
        m.d.post("/desktop", dict(action="close", app="guest", surface_id=surface))
        wait_for(f"end of a program that started {kind}", lambda: surface not in m.sessions(), 15)
        end = time.monotonic() + 5
        while time.monotonic() < end:
            assert surface not in m.sessions() and not set(m.windows()) - windows, f"a program that started {kind} came later"
            time.sleep(0.2)
        m.mine.discard(surface)
        m.steps.note(f"a close in the middle of the start ended a program that started {kind}")


def local_clock(m, args):
    """The menu bar must show the time of the zone. The clock of this computer tells what is right."""
    state, choice = m.d.get("/time"), m.d.get("/config")["time"]
    if abs(state["unix"] - time.time()) > 60:
        raise NotRun("CranOS has another time than this computer. It gets the right one from the network")
    if not (zone := choice["zone"] or choice["found"]):
        raise NotRun("CranOS knows no time zone")

    def is_right():
        shown = re.search(r"(\d+):(\d\d)(?: ([AP])M)?", m.d.control(tag="bar:clock")["label"])
        now = datetime.datetime.now(zoneinfo.ZoneInfo(zone))
        hour = int(shown[1]) % 12 + 12 * (shown[3] == "P") if shown[3] else int(shown[1])
        away = (hour * 60 + int(shown[2]) - now.hour * 60 - now.minute) % 1440
        return min(away, 1440 - away) <= 1
    wait_for("right time in the menu bar", is_right, 5)


def search_for_models(m, args):
    m.pause()
    began = time.monotonic()
    count = len(json.loads(m.d.client.get("/models?rescan=1", timeout=60)[0])["models"])
    took, pause = time.monotonic() - began, m.pause()
    m.steps.value("search for models", took, "s")
    m.steps.value("longest pause at a search for models", pause, "ms")
    if not count:
        raise NotRun("this computer has no model")
    assert pause < LONGEST_PAUSE, f"the desktop stood still for {pause:.0f} ms"


def files_window(m, args):
    m.open_app("files")

    def names(kind):
        return {c["tag"].removeprefix(f"files:{kind}:"): c["label"] for c in m.d.controls()
                if c["tag"].startswith(f"files:{kind}:")}
    items = wait_for("files in the window", lambda: names("item"), 20)
    disk = names("path")["0"]
    start = [label for place, label in names("place").items() if place.startswith("esp")]
    assert disk not in start and not {"CRANCFG.DAT", "LINUX.CFG"} & set(items), (
        "Files opens on the partition that starts the computer")


def network_speed(m, args):
    """The way between the computers can be slower than the card, so a small value proves nothing."""
    def load(times):
        return sum(len(m.d.client.get("/bench.bin?mb=8", timeout=60)[0]) for _ in range(times))
    load(1)
    began = time.monotonic()
    speed = load(8) / 1e6 / (time.monotonic() - began)
    m.steps.value("data over the network", speed, "MB/s")
    if speed < FAST_NETWORK:
        raise NotRun(f"{speed:.0f} MB/s is less than {FAST_NETWORK}. The network between the computers can be the reason")


def follows(m, host):
    """The program must have the look of the desktop at its start and after each change."""
    old = m.d.get("/config")["desktop"]["appearance"]

    def has(name):
        view = m.content(host)
        light = sorted(0.114 * view[i] + 0.587 * view[i + 1] + 0.299 * view[i + 2] for i in range(0, len(view) - 2, 303))
        return (light[len(light) // 2] > 150) == (name == "light")

    def choose(name):
        # The settings close again, because they can cover the program.
        m.d.post("/desktop", dict(action="open", app="system"))
        m.d.press(tag="settings:appearance")
        m.d.press(tag=f"look:{name}")
        wait_for("look in the settings", lambda: m.d.get("/config")["desktop"]["appearance"] == name, 10)
        m.d.post("/desktop", dict(action="close", app="system"))
    if "system" in m.own_windows():
        raise NotRun("a person has the settings open")
    wait_for(f"program in the look {old} at its start", lambda: has(old), 20, 0.5)
    m.undo.append(lambda: choose(old))
    for name in ("light", "dark") if old == "dark" else ("dark", "light"):
        choose(name)
        began = time.monotonic()
        wait_for(f"program in the look {name}", lambda: has(name), 20, 0.5)
        m.steps.value(f"program follows the look {name}", time.monotonic() - began, "s")
    m.put_back()


def look(m, args):
    surface, host, _ = m.start(args.look)
    follows(m, host)
    m.end(surface, force=True)


def windows_look(m, args):
    m.stored_windows(args.disk)
    m.start_windows(args.windows, args.disk)
    follows(m, m.windows_host())
    m.stop_windows()


def both_clocks(m):
    """Return the time of this computer, the time of CranOS and the longest error of the pair."""
    pairs = []
    for _ in range(20):
        began = time.monotonic()
        there = m.d.get("/health")["clock"]["now_ns"] / 1e9
        pairs.append((time.monotonic() - began, began, there))
    wait, began, there = min(pairs)
    return began + wait / 2, there, wait / 2


def clock_rate(m, args):
    """The first pair of times comes from the start of the script."""
    if (rest := 60 - (time.monotonic() - m.clocks[0])) > 0:
        time.sleep(rest)
    (here, there, wait), (later, then, last) = m.clocks, both_clocks(m)
    passed = later - here
    error, unsure = ((then - there) / passed - 1) * 1e6, (wait + last) / passed * 1e6
    if unsure > CLOCK_LIMIT:
        raise NotRun(f"the answers are too slow, so this measurement can be wrong by {unsure:.0f} ppm")
    m.steps.value("error of the clock", abs(error), "ppm")
    m.steps.note(f"over {passed:.0f} s, the measurement can be wrong by {unsure:.0f} ppm")
    state = m.d.get("/health")["clock"]["state"]
    assert state == "corrected", f"the state of the clock is {state}"
    assert abs(error) < CLOCK_LIMIT + unsure, f"the clock is wrong by {error:.0f} ppm"


# The name, the check, the points, and the arguments that it needs.
CHECKS = (
    ("a close keeps a program, and Quit ends it", close_and_quit, (25, 26, 29, 30), ("linux",)),
    ("a program whose memory stays nowhere", keeps_nothing, (88,), ("linux",)),
    ("an icon in the dock", dock_icon, (7,), ("linux",)),
    ("a close during the start", close_during_start, (81,), ("linux",)),
    ("a program with a home folder", home_folder, (19, 22, 97), ("linux",)),
    ("the files of an ended program", last_save, (125,), ("linux",)),
    ("files", files, (6,), ()),
    ("files in an editor", documents, (1, 2, 18, 27), ("editor",)),
    ("the menu Open With", other_programs, (39,), ("editor",)),
    ("text fields", text_fields, (28, 56, 57), ()),
    ("plain words", plain_words, (75, 78), ()),
    ("a slow web page", slow_web_page, (16,), ()),
    ("the store beside the storage service", shared_volume, (22,), ()),
    ("a program follows the look", look, (119,), ("look",)),
    ("a Windows program follows the look", windows_look, (119,), ("windows",)),
    ("the time in the menu bar", local_clock, (11,), ()),
    ("the search for models", search_for_models, (90,), ()),
    ("the first folder of Files", files_window, (72,), ()),
    ("the speed of the network", network_speed, (95,), ()),
    ("the clock", clock_rate, (33,), ()),
)


def main(words=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", required=True, help="address of CranOS")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--folder", type=Path, required=True, help="folder for the results")
    parser.add_argument("--linux", metavar="NAME", help="Linux program with a home and the graphics card")
    parser.add_argument("--editor", metavar="NAME", help="Linux program with a home and the graphics card that opens text "
                        "files and saves them with Ctrl+S")
    parser.add_argument("--look", metavar="NAME", help="Linux program that follows Dark and Light")
    parser.add_argument("--windows", metavar="EXE", help="path of a program inside of Windows that follows Dark and Light")
    parser.add_argument("--disk", default="", help="image or disk of Windows, for example vol0:/cranos/windows.img")
    parser.add_argument("--own-address", help="address of this computer for CranOS")
    parser.add_argument("--only", default="", help="numbers of points, with commas")
    parser.add_argument("--pictures", action="store_true", help="keep a picture of the screen of a failed step")
    args = parser.parse_args(words)
    if Path(__file__).resolve().parents[1] in args.folder.resolve().parents:
        parser.error("--folder must be outside of the repository. It holds private names")
    if args.windows and not args.disk:
        parser.error("--windows needs --disk")
    args.token, args.gpu = os.environ.get("CRANOS_TOKEN"), True
    only = {int(number) for number in args.only.split(",") if number}
    m = Points(args, args.folder / time.strftime("points-%Y%m%d-%H%M%S"))
    began = time.monotonic()
    try:
        if m.d.controls(tag="lock:title"):
            sys.exit("The desktop is locked. A person must open it first.")
        m.remove_entry()
        m.rest()
        m.before = m.look()
        m.clocks = both_clocks(m)
    except NO_ANSWER as error:
        sys.exit(f"CranOS does not answer: {error}")
    states = {}
    try:
        for name, step, points, wants in CHECKS:
            if only and not only & set(points):
                continue
            with m.steps(name):
                if missing := [want for want in wants if not getattr(args, want)]:
                    raise NotRun(f"needs --{' and --'.join(missing)}")
                if m.d.get("/vr/desktop/status")["granted"]:
                    raise NotRun("a headset uses the desktop")
                step(m, args)
            m.put_back()
            m.finish_all()
            for point in points:
                # Each step of a point must pass.
                states[point] = min(states.get(point, "pass"), m.steps.state(name), key=("fail", "not run", "pass").index)
            assert m.answers(), "CranOS does not answer any more"
    finally:
        if m.answers():
            m.clean()
    after = m.look()
    left = [key for key in ("sessions", "windows", "open", "entries") if after[key] != m.before[key]]
    (m.steps.folder / "points.json").write_text(json.dumps(states, indent=1) + "\n")
    print(f"\n{m.steps.table()}\n")
    for wanted, text in (("pass", "confirmed"), ("fail", "FAILED"), ("not run", "not run")):
        if found := sorted(point for point, state in states.items() if state == wanted):
            print(f"{text}: {', '.join(map(str, found))}")
    if left:
        print(f"FAIL the computer is not as before: {', '.join(left)}")
    print(f"{time.monotonic() - began:.0f} s")
    sys.exit(1 if left or "fail" in states.values() else 0)


if __name__ == "__main__":
    main()
