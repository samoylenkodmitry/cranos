#!/usr/bin/env python3
"""Check the CranOS that runs now in a few minutes. Compare its times with an earlier version.

The script starts a Linux program, a Windows program and the model, uses them and ends them. It ends only what it
started. It needs no preparation and no root, and it never restarts the computer. `check_hardware_day.py` installs
programs and takes much longer.

A step without its argument, or beside something that a person uses, counts as "not run". Name it with --need to
make this a failure. The Linux program opens in a temporary session, so it changes no home. It must show typed
text. The Windows program must draw after an arrow key.

A start from anything but the stored system is a failure. A time is worse when each new value lies outside of the
old ones and the middle value moved by more than the limit of LIMITS. This needs three values on both sides. The
exit code is 1 after a failure and 2 when only a time got worse.

CranOS starts a used program before the next click and keeps its memory. --prepare names a program for a measurement
of this click. A program with a home gets a second entry without one in the launcher for some minutes, so no home of a
person changes.

The folder gets the numbers of each run and must be outside of the repository. A failed step also keeps the names of
the open windows and the end of the log there. The script stores a picture of the screen only with --pictures.
The token comes from the variable CRANOS_TOKEN.
"""
import argparse
from contextlib import contextmanager
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import statistics
import sys
import threading
import time

from check_hardware_day import Machine, SafeClient
from cranos_ctl import CranosClient
from day_steps import NO_ANSWER, NotRun, Picture, Steps, wait_for
from linux_guest import live_bytes, start_entry
from test_work_day_boot import container_source

HOT, WARM = 100, 92  # The script stops at the first temperature and waits a minute for the second one.
LONGEST_PAUSE = 100  # A person sees a desktop that stands still for more milliseconds.
TEXT = "123454321"  # A calculator and an editor show it.
QUESTIONS = ("Explain in one paragraph what a page table does.",
             "Explain in one paragraph how a disk finds a file.",
             "Explain in one paragraph why a computer has a cache.")
LONG_QUESTION = "Write a long text about the history of computers. Use many paragraphs."
ERRORS = re.compile(r"PANIC|CPU EXCEPTION|compute timeout|card lost|\[snap-abort\]")
# The unit, the direction of a better value, and by how much and by which part the middle value may get worse.
LIMITS = {"ms": ("low", 50, 0.5), "s": ("low", 0.2, 0.25), "tokens/s": ("high", 2, 0.15), "MiB": ("low", 64, 0.1)}
PARTS = ("linux", "windows", "model", "prepare")
OWN_ENTRY = "CranOS check"  # The label in the launcher.
PREPARE_TIME = 150  # CranOS waits 10 s for a quiet computer, starts the program and stores its memory.
PREPARE_HEAT = 94  # CranOS prepares nothing from 95 C on and goes on below this temperature.
PREPARE_WAIT = 600  # The longest wait for a cooler processor and for the preparation of other programs.
QUIET = 3  # The check begins after this time without a new program and without a preparation.
START_STEPS = re.compile(r"\[start\] (first picture after (\d+) ms: .* processors worked \d+ ms.*)")
START_STOPS = re.compile(r"\[start\] (work of CranOS for the stops of the guest: .*)")
START_WAITS = re.compile(r"\[start\] (no processor worked for \d+ ms.*)")
START_ENDS = re.compile(r"\[start\] (these \d+ waits by their end: .*)")
START_SIZES = re.compile(r"\[start\] (\d+ requests to the image: .*)")
HOT_CARD = re.compile(r"\[power\] graphics card \d+ C, work of the model")


class LiveClient(SafeClient):
    ALLOWED = ("/input", "/desktop", "/vr/desktop/grant", "/vr/desktop/revoke", "/vr/menu/request",
               "/vm/uefi/launch_app", "/vm/uefi/stop", "/models/load", "/models/unload", "/config/containers")

    def __init__(self, *args):
        super().__init__(*args)
        self.requests = []

    def _request(self, method, path, *args, **options):
        began = time.monotonic()
        try:
            return super()._request(method, path, *args, **options)
        finally:
            self.requests.append((time.monotonic() - began, path.partition("?")[0]))

    def post_json(self, path, obj, timeout=30):
        own = path != "/config/containers" or obj.get("action") == "remove" or (
            obj.get("label") == OWN_ENTRY and "index" not in obj and self.is_own_home(obj.get("home_dir")))
        assert own, "this script must not change an entry of a person"
        return super().post_json(path, obj, timeout)

    def is_own_home(self, folder):
        """The own entry has no home, so it cannot change the home of a person."""
        return folder is None

    def delete_copy(self, key):
        """Delete the memory of the own entry."""
        CranosClient.delete(self, "/vm/snapshots", dict(name=f"app:{key}"))

    def get(self, path, timeout=20, headers=None):
        assert path.partition("?")[0] not in ("/reboot", "/poweroff"), f"this script must not ask for {path}"
        return super().get(path, timeout, headers)

    def ask(self, question, tokens, seen=lambda count: False):
        """Send a question to the model. `seen` gets the number of parts so far and returns True to stop."""
        body = dict(messages=[dict(role="user", content=question)], max_tokens=tokens, stream=True, greedy=True,
                    enable_thinking=False, stream_options=dict(include_usage=True))
        link = http.client.HTTPConnection(self.host, self.port, timeout=60)
        began, times, text, used = time.monotonic(), [], "", None
        try:
            link.request("POST", "/v1/chat/completions", json.dumps(body), self._headers(
                {"Content-Type": "application/json"}, keep_alive=False))
            reply = link.getresponse()
            assert reply.status == 200, (reply.status, reply.read()[:300])
            for line in reply:
                if not line.startswith(b"data:") or b"[DONE]" in line:
                    continue
                part = json.loads(line[5:])
                assert "error" not in part, part["error"]
                used = (part.get("usage") or {}).get("completion_tokens", used)
                more = "".join((c.get("delta") or {}).get("content") or "" for c in part.get("choices") or [])
                if more:
                    times.append(time.monotonic())
                    text += more
                    if seen(len(times)):
                        break
        finally:
            link.close()
        assert times, "the model gave no answer"
        speed = used / (times[-1] - times[0]) if used and len(times) > 1 else None
        return dict(first=times[0] - began, speed=speed, words=len(text.split()))


class LiveSteps(Steps):
    """Keeps no picture of the screen unless a person asks for it, and all values of a repeated number."""

    def __init__(self, desktop, folder, pictures):
        super().__init__(desktop, folder)
        self.pictures = pictures

    def picture(self, label):
        return super().picture(label) if self.pictures else "no picture"

    def value(self, name, value, unit):
        self.numbers.setdefault(name, {"unit": unit, "values": []})["values"].append(round(value, 3))
        self.note(f"{name}: {value:.3g} {unit}")


class Live(Machine):
    def __init__(self, args, folder):
        super().__init__(args, None, folder.name)
        self.d.client = LiveClient(args.host, args.port, args.token)
        self.steps = LiveSteps(self.d, folder, args.pictures)
        self.windows_runs = self.model_runs = False
        self.before, self.not_ours, self.other_windows, self.inside = None, set(), set(), None
        self.own_copy = None

    def answers(self):
        try:
            return bool(self.d.client.get("/health", timeout=10))
        except NO_ANSWER:
            return False

    def cool(self):
        """Give each measurement a similar temperature. A hot computer lowers its speed."""
        end = time.monotonic() + 60
        # An emulator has no sensor.
        while (now := self.d.get("/health").get("cpu_c") or 0) > WARM and time.monotonic() < end:
            time.sleep(2)
        if now >= HOT:
            raise NotRun(f"the processor has {now} C")

    # Linux programs

    def memory(self, name):
        """Return "a person" or "CranOS" when a copy of the memory of a program exists, or None.

        CranOS makes a copy for the first click. It also keeps the memory of a program that a person closed."""
        state = self.d.get("/vm/snapshots")
        stored = {slot["app_key"]: slot.get("prepared") for slot in (state["store"] or {}).get("slots", [])}
        if stored.get(name):
            return "CranOS"
        return "a person" if name in stored or f"app:{name}" in {s["name"] for s in state["snapshots"]} else None

    def is_preparing(self, name):
        now = self.d.get("/vm/snapshots")["prepare"]["now"]
        return bool(now) and now["app_key"] == name

    def wait_for_preparation(self, name):
        """The limit counts only the time in which CranOS can prepare this program."""
        began = last = time.monotonic()
        waited, hot, other = 0.0, 0.0, 0.0

        def prepared():
            nonlocal last, waited, hot, other
            passed, last = time.monotonic() - last, time.monotonic()
            now = self.d.get("/vm/snapshots")["prepare"]["now"]
            if (self.d.get("/health").get("cpu_c") or 0) >= PREPARE_HEAT:
                hot += passed
            elif now and now["app_key"] != name:
                other += passed
            else:
                waited += passed
            return waited > PREPARE_TIME or self.memory(name) == "CranOS" and not self.is_preparing(name)
        try:
            wait_for("preparation of the program", prepared, PREPARE_WAIT, 1)
        except AssertionError:
            if max(hot, other) > waited:
                raise NotRun(f"CranOS had no time for the preparation: the processor was too hot for {hot:.0f} s, and "
                             f"CranOS prepared other programs for {other:.0f} s") from None
            raise
        assert self.memory(name) == "CranOS", f"no preparation of the program after {waited:.0f} s"
        self.steps.note(f"CranOS prepared the program in {time.monotonic() - began:.0f} s")

    def add_entry(self, label):
        """Give a program an own entry without a home. Return its label.

        CranOS prepares a program for its entry in the launcher. The entry of a person can have a home, and a start
        from its prepared memory would change this home. Two entries of one program must draw in different ways, so
        the own one draws without the graphics card."""
        entry = next((e for e in self.catalog() if e["label"] == label and e.get("kind") != "windows"), None)
        assert entry, f"no program has the name {label}"
        same = [e for e in self.catalog() if (e["image"], e["program"]) == (entry["image"], entry["program"])]
        if bare := [e["label"] for e in same if not e["has_home"]]:
            return bare[0]
        if not entry["render"]:
            raise NotRun("this program has a home and draws without the graphics card, so it can have no second entry")
        settings = {k: entry[k] for k in ("image", "program", "web", "audio", "memory_mib", "vcpus")}
        self.d.post("/config/containers", settings | dict(
            action="upsert", label=OWN_ENTRY, render=None))
        return OWN_ENTRY

    def remove_entry(self):
        """Remove the own entry and its memory. An earlier run can have left the entry."""
        def removed():
            found = [(i, e) for i, e in enumerate(self.catalog()) if e["label"] == OWN_ENTRY and self.d.client.is_own_home(e["home_dir"]) and not (
                         e["has_home"] and e["home_dir"] is None)]
            for index, entry in found[:1]:
                self.own_copy = entry["key"]
                # CranOS keeps the entry of a program that still ends.
                return self.d.client.post_json("/config/containers", dict(action="remove", index=index))[0] == 200
            return True
        wait_for("removal of the own entry", removed, 30, 0.5)
        if self.own_copy:
            # CranOS can prepare the program at this moment.
            wait_for("end of the preparation", lambda: not self.is_preparing(self.own_copy), 60)
            if self.memory(self.own_copy) == "CranOS":
                self.d.client.delete_copy(self.own_copy)
            self.own_copy = None

    def start(self, label, saved=False, fresh=False):
        """Start a program in a temporary session. Return its surface, its window and the seconds to its picture.

        `saved` uses the home of the own entry. `fresh` means that CranOS must not use the old memory."""
        catalog = self.catalog()
        found = [i for i, e in enumerate(catalog) if e["label"] == label and e.get("kind") != "windows"]
        assert len(found) == 1, f"{len(found)} programs have the name {label}"
        entry = catalog[found[0]]
        # A temporary session has no home, so a program without a home has the same name for its memory.
        copy = None if fresh else self.memory(entry["key"])
        if copy == "a person":
            raise NotRun("CranOS keeps the memory of this program for a person. This check would delete it")
        if self.d.get("/vr/desktop/status")["granted"]:
            raise NotRun("a headset uses the desktop")
        sessions = self.sessions()
        mark, known, began = self.steps.log_text()[-300:], set(self.windows()), time.monotonic()
        before = len(self.d.client.requests)
        try:
            surface = start_entry(self.d, found[0], saved=saved)
        except AssertionError:
            # A slow start can still open its session. The programs of a person are seldom temporary.
            late = wait_for("session of the program", lambda: [
                s["surface_id"] for s in self.d.get("/vm/window")["sessions"]
                if s["surface_id"] not in sessions and s["saved"] == saved], 60)
            self.mine.update(late)
            raise AssertionError("the program had no session after 10 s") from None
        self.mine.add(surface)

        def drawn():
            fresh = [host for host, w in self.windows().items() if host not in known and w["commit_seq"]]
            state = self.d.get("/vm/window")
            return fresh or (state["surface_id"] == surface and state["presented"] and [None])

        host = wait_for("picture of the program", drawn, 60, 0.02)[0]
        seconds = time.monotonic() - began
        # The seconds hold these requests. One slow answer is enough to make a start look slow.
        requests = self.d.client.requests[before:]
        longest, path = max(requests)
        self.steps.value("longest request during a start", longest * 1000, "ms")
        self.steps.note(f"{len(requests)} requests took {sum(took for took, _ in requests) * 1000:.0f} ms of the "
                        f"{seconds * 1000:.0f} ms, the longest one asked for {path}")
        log = self.log_after(mark)
        # `/vm/status` counts the stops of all guests together, also of the storage service.
        for more in (START_STOPS, START_WAITS, START_ENDS, START_SIZES):
            if found := more.search(log):
                self.steps.note(found[1])
        # The seconds also hold the answers of the network interface, and a desktop at rest answers later.
        steps = START_STEPS.search(log)
        self.inside = steps and int(steps[2]) / 1000
        if steps:
            self.steps.note(steps[1])
        source = container_source(log, entry["image"])
        if source == "kept program" and not copy:
            self.not_ours.add(surface)
        assert source == ("kept program" if copy else "stored container"), f"the start came from: {source}"
        self.kind = "prepared Linux program" if copy else "Linux program"
        return surface, host, seconds

    def content(self, host):
        """Return the pixels of a program window. The rest of the screen stays out."""
        want = dict(window_id=host) if host else {}
        found = self.d.controls(tag="guest:view", **want)
        assert found, "the program has no view on the screen"
        x, y, width, height = (max(0, round(found[0][key])) for key in ("x", "y", "w", "h"))
        screen = Picture(self.d.client.get("/screen.bmp?scale=1", timeout=45)[0])
        width, height = min(width, screen.width - x), min(height, screen.height - y)
        return b"".join(screen.row(y + i, x, width) for i in range(height))

    def shows_text(self, surface, host):
        """Type into the own window. A blinking cursor alone must not count."""
        def in_front():
            state = self.d.get("/vm/window")
            return self.windows()[host]["focused"] if host else state["surface_id"] == surface and state["focused"]
        if not in_front():
            self.d.post("/desktop", dict(action="focus", app="guest", surface_id=surface))
            wait_for("own window in front", in_front, 10)
        rest = [self.content(host)]
        for _ in range(3):
            time.sleep(0.4)
            rest.append(self.content(host))
        blinks = max(changed(rest[0], other) for other in rest[1:])
        assert in_front(), "another window came to the front"
        self.text(TEXT)

        def typed():
            # The text stays. A window that only blinks returns to one of the pictures from before.
            now = self.content(host)
            return min(changed(old, now) for old in rest) > 2 * blinks + 60
        wait_for("typed text in the window", typed, 10, 0.2)

    def end(self, surface, force=False):
        """Quit the own program. `force` gives up its text when it asks about this text."""
        began, tag = time.monotonic(), f"session-end:anyway:{surface}"
        self.d.post("/desktop", dict(action="focus", app="guest", surface_id=surface))
        self.d.post("/desktop", dict(action="quit", app="guest", surface_id=surface))

        def ended():
            if surface not in self.sessions():
                return True
            # The button comes after 8 s.
            if force and (found := self.d.controls(tag=tag, clickable=True, reachable=True, enabled=True)):
                self.d.click(self.d.center(found[0]))
            return False
        wait_for("end of the own program", ended, 30)
        self.mine.discard(surface)
        return time.monotonic() - began

    # Windows programs

    def uefi(self):
        return self.d.get("/vm/uefi/status")

    def stored_windows(self, disk):
        """Return the state of the stored Windows, when a start with `disk` can use it."""
        stored = self.d.get("/vm/uefi/stored")
        if not stored["present"]:
            raise NotRun("there is no stored Windows")
        # CranOS replaces its copy after a start with another disk.
        if f"{disk} " not in stored["about"]:
            raise NotRun("the stored Windows belongs to another disk than --disk")
        return stored

    def start_windows(self, exe, disk):
        if self.uefi()["running"]:
            raise NotRun("a Windows program runs")
        mark, self.other_windows, began = self.steps.log_text()[-300:], set(self.windows()), time.monotonic()
        self.windows_runs = True
        reply = self.d.post("/vm/uefi/launch_app", dict(exe=exe, label="Check", disk=disk))
        assert reply["ok"], reply

        def drawn():
            state = self.uefi()
            assert not state["copy_refused"], state["copy_refused"]
            assert not state["last_error"] or state["running"], state["last_error"]
            # The status keeps the numbers of the container before this one until the new one runs.
            fresh = state["running"] and state["elapsed_ms"] < (time.monotonic() - began) * 1000 + 500
            return fresh and state["win_agent"]["frames_decoded"] and state

        state = wait_for("picture of the Windows program", drawn, 90, 0.02)
        seconds = time.monotonic() - began
        assert state["started_from"] == "copy", f"the start came from: {state['started_from']}"
        self.steps.note({key: state.get(key) for key in ("in_pool", "nvme_reads", "nvme_read_us", "unseen_events", "processors")})
        log = self.log_after(mark)
        for line in (START_STEPS, START_STOPS, START_WAITS, START_ENDS):
            if found := line.search(log):
                self.steps.note(found[1])
        assert not state.get("unseen_events"), "an interrupt woke no processor"
        wait_for("Windows program in front", self.windows_in_front, 10)
        return seconds

    def windows_host(self):
        """Return the window in front when it belongs to the Windows program."""
        return next((host for host, w in self.windows().items() if host not in self.other_windows and w["focused"]), None)

    def windows_in_front(self):
        return self.windows_host() is not None

    def windows_draws(self):
        """An arrow key must bring more pictures than the same time without a key."""
        def pictures(key):
            before = self.uefi()["win_agent"]["frames_decoded"]
            for _ in range(4):
                if key:
                    assert self.windows_in_front(), "another window came to the front"
                    self.key("ArrowRight")
                time.sleep(0.5)
            return self.uefi()["win_agent"]["frames_decoded"] - before
        rest, used = pictures(False), pictures(True)
        self.steps.note(f"{rest} pictures at rest, {used} after four keys")
        assert used > rest, "the Windows program does not draw after an arrow key"

    def stop_windows(self):
        """Stop the own container. It stays when a person started another program in it."""
        if not self.windows_runs:
            return
        state = self.uefi()
        if state["running"]:
            programs = state["win_agent"].get("launches_succeeded") or 0
            assert programs <= 1, f"the container has {programs} programs, so it stays open"
            self.d.post("/vm/uefi/stop", {})
            wait_for("end of the Windows container", lambda: not self.uefi()["running"], 60)
        self.windows_runs = False

    # The model

    def load_model(self, name, backend):
        state = self.d.get("/health")
        if state["model"] or state["loading"]:
            raise NotRun("a person uses the model")
        began = time.monotonic()
        self.model_runs = True
        reply = self.d.post("/models/load", dict(name=name, backend=backend, fallback="fail", open_chat=False))
        assert reply.get("ok", True), reply
        state = wait_for("the model", lambda: (s := self.d.get("/health"))["model"] and not s["loading"] and s, 180)
        found = (state["inference"] or {}).get("backend")
        assert found == backend, f"the model runs on: {found}"
        return time.monotonic() - began

    def unload_model(self):
        if self.model_runs:
            self.d.post("/models/unload", {})
            wait_for("end of the model", lambda: not self.d.get("/health")["model"], 60)
            self.model_runs = False

    def pause(self):
        """Return the longest pause of the desktop in milliseconds since the last call."""
        return self.d.get("/desktop/pause")["longest_us"] / 1000

    def smooth(self, name):
        longest = self.pause()
        self.steps.value(name, longest, "ms")
        assert longest < LONGEST_PAUSE, f"the desktop stood still for {longest:.0f} ms"

    def rest(self):
        """Wait for the work that CranOS began before this check. After a power-on it brings back programs and prepares
        some of them. A measurement beside this work shows a wrong number."""
        seen = [None, 0.0]

        def quiet():
            now = (sorted(self.sessions()), [w["commit_seq"] > 0 for w in self.windows().values()])
            if now != seen[0] or self.d.get("/vm/snapshots")["prepare"]["now"]:
                seen[:] = now, time.monotonic()
            return time.monotonic() - seen[1] > QUIET
        wait_for("end of the work from before this check", quiet, 180, 0.5)

    def lost(self):
        """Return what ended since the last call, although this script did not open it."""
        now = dict(sessions=self.sessions(), open=self.own_windows())
        gone = {key: sorted(set(self.others[key]) - set(now[key])) for key in now}
        self.others = {key: set(self.others[key]) & set(now[key]) for key in now}
        return {key: names for key, names in gone.items() if names}

    def look(self):
        """What must be the same again at the end."""
        return dict(sessions=sorted(self.sessions()), windows=self.uefi()["running"], open=self.own_windows(),
                    entries=len(self.catalog()),
                    model=self.d.get("/health")["model"], memory=live_bytes(self.d) >> 20)

    def clean(self):
        for end in (self.finish_all, self.remove_entry, self.stop_windows, self.unload_model, self.close_windows):
            try:
                end()
            except (AssertionError, LookupError, *NO_ANSWER) as error:
                print(f"    something of this script stays open: {error}", flush=True)

    def finish(self, surface):
        if surface in self.not_ours:
            # The memory of a person came back. Only a close keeps it.
            super().finish(surface)
        elif surface in self.sessions():
            self.end(surface, force=True)
        self.mine.discard(surface)

    def own_windows(self):
        """The open windows of CranOS itself."""
        return sorted(w["app"] for w in self.d.get("/desktop")["windows"] if w["open"])

    def close_windows(self):
        """A question through the network opens the chat. The end of a model opens the list of the models."""
        for app in set(self.own_windows()) - set(self.before["open"]) if self.before else ():
            if app in ("chat", "models"):
                self.d.post("/desktop", dict(action="close", app=app))


def changed(old, new):
    return sum(old[i:i + 3] != new[i:i + 3] for i in range(0, min(len(old), len(new)), 3))


def crash_record(m):
    """Return a short name of the last crash record, or None."""
    text = m.d.client.get("/boot/last_crash")[0].decode(errors="replace")
    if text.startswith("no recorded"):
        return None
    return f"{text.splitlines()[0][:60]} {hashlib.sha256(text.encode()).hexdigest()[:12]}"


# The steps. Each one gets the machine and the arguments.

def start_of_the_computer(m, args):
    d, steps = m.d, m.steps
    state = d.get("/health")
    steps.note(f"{state['os']}, up for {state['uptime_s']} s, {state['cpu_c']} C")
    times = d.get("/boot/trace")["milestones"]
    for name, key in (("first picture of the desktop", "first_desktop_frame_us"), ("desktop is ready", "ready_us"),
                      ("stored systems are ready", "snapshot_ready_us")):
        if times.get(key):
            steps.value(name, times[key] / 1000, "ms")
    steps.crash = crash_record(m)
    assert steps.crash in (None, m.known_crash), f"CranOS crashed since the last check: {steps.crash}"


def stored_systems(m, args):
    copies = m.d.get("/vm/snapshots")
    names = [slot["app_key"] for slot in (copies["store"] or {}).get("slots", [])]
    assert not copies["prepare"]["now"], f"CranOS prepares {copies['prepare']['now']}"
    assert "base:@linux" in names, "there is no stored Linux"
    windows = m.d.get("/vm/uefi/stored")
    m.steps.note(f"stored Windows: {'yes' if windows['present'] else 'no'}")
    if "windows" in args.need:
        assert windows["present"], "there is no stored Windows"


def linux_program(m, args):
    steps = m.steps
    for number in range(args.starts + 1):
        m.cool()
        surface, host, seconds = m.start(args.linux)
        # The first start reads the program from the disk.
        name = f"{m.kind}, {'later' if number else 'first'} start"
        steps.value(name, seconds, "s")
        if m.inside:
            steps.value(f"{name}, by the log of CranOS", m.inside, "s")
        if number < args.starts:
            steps.value("end of a Linux program", m.end(surface), "s")
    m.shows_text(surface, host)
    m.end(surface, force=True)


def prepared_program(m, args):
    """Open a program that CranOS started before the click."""
    label = m.add_entry(args.prepare)
    key = next(e["key"] for e in m.catalog() if e["label"] == label)
    if m.memory(key) != "CranOS":
        # CranOS prepares only programs that a person opened.
        m.end(m.start(label)[0])
    m.wait_for_preparation(key)
    for number in range(args.starts):
        m.cool()
        surface, host, seconds = m.start(label)
        assert m.kind.startswith("prepared"), "the start did not use the prepared memory"
        m.steps.value(f"{m.kind}, click", seconds, "s")
        if m.inside:
            m.steps.value(f"{m.kind}, click, by the log of CranOS", m.inside, "s")
        if number < args.starts - 1:
            m.end(surface)
    m.shows_text(surface, host)
    m.end(surface, force=True)
    m.remove_entry()


def windows_program(m, args):
    steps = m.steps
    stored = m.stored_windows(args.disk)
    # An older CranOS names no number and has one processor for Windows.
    count = stored.get("processors", 1)
    steps.note(f"processors of the stored Windows: {count}")
    if args.processors not in (None, count):
        raise NotRun(f"the stored Windows has another number of processors: {count}")
    # A start now would end the preparation of the new copy.
    if args.processors is None and m.uefi().get("processors", {}).get("next", count) != count:
        raise NotRun("CranOS prepares Windows with another number of processors")
    for number in range(args.starts + 1):
        m.cool()
        seconds = m.start_windows(args.windows, args.disk)
        running = m.uefi().get("processors", {}).get("count", count)
        assert running == count, f"the container has another number of processors than its copy: {running}"
        steps.value("Windows program, later start" if number else "Windows program, first start", seconds, "s")
        if number == args.starts:
            m.windows_draws()
        m.stop_windows()


def ask(m, question, tokens):
    """Ask the model. A pause for a hot graphics card says nothing about the version, so its numbers do not count."""
    mark = m.steps.log_text()[-300:]
    answer = m.d.client.ask(question, tokens)
    answer["paused"] = bool(HOT_CARD.search(m.log_after(mark)))
    if answer["paused"]:
        m.steps.note(f"the model waited for a cooler graphics card, first word after {answer['first']:.3g} s")
    return answer


def model(m, args):
    d, steps = m.d, m.steps
    m.cool()
    steps.value("load of the model", m.load_model(args.model, args.backend), "s")
    for question in QUESTIONS:
        m.cool()
        answer = ask(m, question, 160)
        if not answer["paused"]:
            steps.value("first word of an answer", answer["first"], "s")
        if answer["speed"] and not answer["paused"]:
            steps.value("speed of an answer", answer["speed"], "tokens/s")
        assert answer["words"] >= 10, f"the answer has {answer['words']} words"
    d.client.ask(LONG_QUESTION, 400, seen=lambda count: count >= 10)
    answer = d.client.ask(QUESTIONS[0], 40)
    assert answer["words"] >= 5, "no answer to the question after a stopped one"


@contextmanager
def writing_model(m):
    """The model writes a long answer. `state["count"]` is the number of its parts so far."""
    state = dict(count=0, stop=False)
    m.cool()

    def seen(count):
        state["count"] = count
        return state["stop"]

    def ask():
        try:
            state["answer"] = m.d.client.ask(LONG_QUESTION, 2000, seen)
        except (AssertionError, *NO_ANSWER) as error:
            state["error"] = error
    writer = threading.Thread(target=ask, daemon=True)
    writer.start()
    try:
        wait_for("begin of the answer", lambda: state["count"] > 5 or state.get("error"), 60)
        yield state
    finally:
        state["stop"] = True
        writer.join(60)


def goes_on(m, state, mark):
    """The model must write while the program is open. `mark` is the end of the log from before the program."""
    at = state["count"]
    time.sleep(2)
    if state["count"] == at and HOT_CARD.search(m.log_after(mark)):
        m.steps.note("the model waited for a cooler graphics card")
        wait_for("word of the model after the pause", lambda: state["count"] > at or "error" in state, 60)
    assert "error" not in state, state["error"]
    assert "answer" not in state, "the answer ended before the program was open"
    assert state["count"] > at, "the model stopped while the program was open"


def model_first(m, args):
    """The model writes while a person starts a program."""
    with writing_model(m) as state:
        m.pause()
        mark = m.steps.log_text()[-300:]
        surface, _, seconds = m.start(args.card or args.linux)
        m.steps.value(f"{m.kind} beside the model", seconds, "s")
        goes_on(m, state, mark)
        m.smooth("longest pause, model first")
        m.end(surface)


def windows_beside_model(m, args):
    """The model writes while a person starts a Windows program."""
    for _ in range(args.starts):
        with writing_model(m) as state:
            mark = m.steps.log_text()[-300:]
            m.steps.value("Windows program beside the model", m.start_windows(args.windows, args.disk), "s")
            goes_on(m, state, mark)
            m.stop_windows()


def program_first(m, args):
    """A program is open when the model starts. Both must work after it."""
    m.unload_model()
    m.cool()
    surface, host, _ = m.start(args.card or args.linux)
    m.pause()
    m.load_model(args.model, args.backend)
    answer = ask(m, QUESTIONS[1], 160)
    assert answer["words"] >= 10, f"the answer has {answer['words']} words"
    if answer["speed"] and not answer["paused"]:
        m.steps.value("speed beside an open program", answer["speed"], "tokens/s")
    m.smooth("longest pause, program first")
    m.shows_text(surface, host)
    m.end(surface, force=True)


def end_of_the_check(m, args):
    m.unload_model()
    m.close_windows()
    time.sleep(3)
    after = m.look()
    memory = after.pop("memory") - m.before["memory"]
    m.steps.value("memory that did not come back", max(0, memory), "MiB")
    if cache := m.d.get("/vm/snapshots").get("storage_service_bytes"):
        m.steps.note(f"the storage service uses {cache >> 20} MiB, most of it for files that it read")
    assert after == {key: m.before[key] for key in after}, (m.before, after)
    assert memory < 256, f"{memory} MiB did not come back"
    if not after["sessions"]:
        card = m.d.get("/gpu/service/status")
        left = {key: card.get(key) for key in ("active_spans", "pending_unmaps") if card.get(key)}
        assert not left, f"the graphics service still holds memory of a program: {left}"
    bad = [line for line in m.log_after(m.log_mark).splitlines() if ERRORS.search(line)]
    # A line can have a private name. The folder keeps the log.
    assert not bad, f"{len(bad)} errors in the log, the first one: {ERRORS.search(bad[0])[0]}"
    m.steps.note(f"{m.d.get('/health')['cpu_c']} C at the end")


STEPS = (
    ("start of the computer", start_of_the_computer, (), ()),
    ("stored systems", stored_systems, (), ()),
    ("a Linux program", linux_program, ("linux",), ()),
    ("a prepared Linux program", prepared_program, ("prepare",), ("stored systems",)),
    # A start without a stored Windows would write a new one.
    ("a Windows program", windows_program, ("windows",), ("stored systems",)),
    ("the model", model, ("model",), ()),
    ("a program starts beside the model", model_first, ("linux", "model"), ("a Linux program", "the model")),
    ("a Windows program beside the model", windows_beside_model, ("windows", "model"), ("a Windows program", "the model")),
    ("the model starts beside a program", program_first, ("linux", "model"), ("a Linux program", "the model")),
    ("everything ends", end_of_the_check, (), ()),
)


def worse(old, new):
    """Compare two numbers of the same name. Return True when the new one is worse than the limit."""
    direction, least, part = LIMITS[new["unit"]]
    sign = 1 if direction == "low" else -1
    before, now = ([sign * value for value in number["values"]] for number in (old, new))
    limit = max(least, part * abs(statistics.median(before)))
    return min(now) > max(before) and statistics.median(now) - statistics.median(before) > limit


def is_sure(old, new):
    """One value alone can be a chance. It changes no exit code."""
    return min(len(old["values"]), len(new["values"])) >= 3


def compare(old, new):
    """Return the lines of the table and the names of the numbers that got worse."""
    lines, bad = [], []
    for name, number in new.items():
        before = old.get(name)
        if before and before["unit"] != number["unit"]:
            before = None
        verdict = ""
        if before and worse(before, number):
            verdict = "WORSE" if is_sure(before, number) else "worse, too few values"
            bad += [name] * is_sure(before, number)
        shown = [f"{statistics.median(n['values']):.4g}" if n else "-" for n in (before, number)]
        spread = f"{min(number['values']):.4g} to {max(number['values']):.4g}" if len(number["values"]) > 1 else ""
        lines.append(f"{name:<34} {shown[0]:>8} {shown[1]:>8} {number['unit']:<9} {spread:<18}"
                     f"{verdict}".rstrip())
    return lines, bad


def runs(folder):
    """Return the earlier runs, the last one first."""
    found = []
    for path in sorted(folder.glob("*/run.json"), reverse=True):
        found.append(json.loads(path.read_text()) | {"folder": path.parent.name})
    return found


def earlier(old, version, wanted):
    """Choose the run to compare with: the last one of another version, or of the version that a person names."""
    fits = [run for run in old if (run["version"] == wanted if wanted else run["version"] != version)]
    if wanted and not fits:
        sys.exit(f"The folder has no run of the version {wanted}. It has: {sorted({run['version'] for run in old})}")
    return fits[0] if fits else None


def check(m, args):
    m.remove_entry()
    m.log_mark = m.steps.log_text()[-300:]
    m.rest()
    m.before = m.look()
    m.others = {key: set(m.before[key]) for key in ("sessions", "open")}
    for name, step, wants, needs in STEPS:
        with m.steps(name, needs):
            missing = [want for want in wants if not getattr(args, want)]
            if missing:
                raise NotRun(f"needs --{' and --'.join(missing)}")
            m.steps.ready()
            step(m, args)
        if m.steps.state(name) != "pass" and not m.answers():
            m.steps.rows[-1].update(state="fail", reason="CranOS does not answer any more")
            print("FAIL CranOS does not answer any more", flush=True)
            return
        # The last step fails for it. This line tells the time.
        if m.answers() and (gone := m.lost()):
            print(f"    something that this script did not open ended: {gone}", flush=True)
        if m.steps.state(name) != "pass":
            m.clean()


def failures(steps, needed):
    """Return the failed steps. A needed part that did not run is a failure too."""
    failed = steps.failed()
    for name, _, wants, _ in STEPS:
        if steps.state(name) == "not run" and wants and set(wants) <= set(needed):
            failed.append(name)
    return failed


def main(words=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", required=True, help="address of CranOS")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--folder", type=Path, required=True, help="folder for the numbers of all runs")
    parser.add_argument("--linux", metavar="NAME", help="name of a Linux program in the launcher")
    parser.add_argument("--prepare", metavar="NAME", help="Linux program that CranOS prepares before the click. It "
                        "needs an entry without a home or with the graphics card")
    parser.add_argument("--windows", metavar="EXE", help="path of a program inside of Windows")
    parser.add_argument("--disk", default="", help="image or disk of Windows, for example vol0:/cranos/windows.img")
    parser.add_argument("--processors", type=int, choices=(1, 2), help="the stored Windows must have this number of processors")
    parser.add_argument("--model", metavar="FILE", help="name of a model")
    parser.add_argument("--backend", default="gpu", choices=("gpu", "cpu"))
    parser.add_argument("--card", metavar="NAME", help="Linux program that uses the graphics card and opens "
                        "beside the model. The default is the program of --linux")
    parser.add_argument("--starts", type=int, default=3, help="later starts of each program, for the middle value")
    parser.add_argument("--need", default="", help=f"parts that must run, with commas: {','.join(PARTS)}")
    parser.add_argument("--version", help="name of this version, for example its commit. The default is its hash")
    parser.add_argument("--against", metavar="VERSION", help="compare with this version")
    parser.add_argument("--pictures", action="store_true", help="keep a picture of the screen of a failed step")
    args = parser.parse_args(words)
    args.need = [part for part in args.need.split(",") if part]
    if args.windows and not args.disk:
        parser.error("--windows needs --disk")
    if args.processors and not args.windows:
        parser.error("--processors needs --windows")
    if unknown := set(args.need) - set(PARTS):
        parser.error(f"--need does not know {', '.join(sorted(unknown))}")
    if missing := [part for part in args.need if not getattr(args, part)]:
        parser.error(f"--need {','.join(missing)} also needs --{' and --'.join(missing)}")
    if Path(__file__).resolve().parents[1] in args.folder.resolve().parents:
        parser.error("--folder must be outside of the repository. It holds private names")
    args.token, args.gpu = os.environ.get("CRANOS_TOKEN"), True
    old = runs(args.folder)
    folder = args.folder / time.strftime("%Y%m%d-%H%M%S")
    m = Live(args, folder)
    began = time.monotonic()
    try:
        # The time of a build names only its day.
        version = args.version or m.d.get("/boot/slots")["active_kernel_sha256"][:12]
    except NO_ANSWER as error:
        sys.exit(f"CranOS does not answer: {error}")
    if not version.strip("0"):
        sys.exit("CranOS does not know its own hash. Name this version with --version, for example with its commit")
    against = earlier(old, version, args.against)
    m.known_crash = next((run["crash"] for run in old), None) if old else crash_record(m)
    m.steps.crash = m.known_crash
    try:
        check(m, args)
    finally:
        if m.answers():
            m.clean()
    failed = failures(m.steps, args.need)
    (folder / "run.json").write_text(json.dumps(
        dict(version=version, crash=m.steps.crash, failed=failed, numbers=m.steps.numbers), indent=1) + "\n")
    lines, bad = compare(against["numbers"] if against else {}, m.steps.numbers)
    print(f"\n{m.steps.table()}\n\nbefore: {against['version'] if against else 'no other version'}, now: {version}")
    print(f"{'':<34} {'before':>8} {'now':>8}")
    print("\n".join(lines))
    print(f"\n{time.monotonic() - began:.0f} s")
    if failed:
        print(f"FAIL {', '.join(failed)}")
    if bad:
        print(f"WORSE {', '.join(bad)}")
    if not failed and not bad:
        print("PASS")
    sys.exit(1 if failed else 2 if bad else 0)


if __name__ == "__main__":
    main()
