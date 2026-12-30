#!/usr/bin/env python3
"""Run check_running.py against a small imitation of CranOS, also with faults.

The imitation answers the requests of the script and nothing else. It has a program of a person from the start. This
program must be open at the end of each run. The test needs no emulator and takes less than a minute.
"""
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import struct
import sys
import tempfile
import threading
import time

import check_running as c

WIDTH, HEIGHT, OWNER = 160, 100, 1
LINUX, EXE, MODEL = "Calculator", "C:\\calc.exe", "small.gguf"
ALL = ["--linux", LINUX, "--windows", EXE, "--disk", "vol0:/w.img", "--model", MODEL]


class Fake:
    """The state of the computer. Each fault is a name in `faults`."""

    def __init__(self, *faults, version="a1", delay=0.0):
        self.faults, self.version, self.delay = faults, version, delay
        self.log, self.sent, self.wrong = "boot\n", [], []
        self.programs = {OWNER: dict(host=100, text="", focused=True, asks=False, began=0)}
        self.next, self.model, self.windows = 2, None, None
        self.open, self.frames, self.dead = {"files"}, 0, False
        home = "home" in faults
        self.rows = [dict(label=LINUX, image="tools", program="calc", kind="linux", has_home=home, home_dir=None, web=False,
                          audio=True, render="venus" if home and "software" not in faults else None, memory_mib=0, vcpus=0,
                          key="tools/calc+venus" if home else "tools/calc")]
        # CranOS prepares a program that somebody opened. `quiet` is the time of the last request.
        self.used, self.copy, self.quiet = False, False, time.monotonic()
        if "left over" in faults:
            self.rows.append(self.rows[0] | dict(label=c.OWN_ENTRY, has_home=False, render=None, key="tools/calc"))
            self.copy = True
        # CranOS prepares a program of the person when the check begins.
        self.busy = time.monotonic() + ("busy" in faults)
        if "owner windows" in faults:
            self.windows = dict(began=0, own=False)
        if "owner model" in faults:
            self.model = "large.gguf"

    def start(self):
        assert time.monotonic() > self.busy, "a start beside a preparation"
        surface, self.next = self.next, self.next + 1
        for program in self.programs.values():
            program["focused"] = False
        self.programs[surface] = dict(host=100 + surface, text="", focused=True, asks=False, began=time.monotonic())
        cold = "cold" in self.faults
        self.used = True
        copy = "app:tools/calc" if {"prepared", "comes back"} & set(self.faults) or self.copy else "base:@linux"
        self.log += "[guest-boot-ms] role=app\n" if cold else f"[vm-snapshot] forked '{copy}'\n"
        self.log += (f"[start] first picture after {surface} ms: guest runs 1, first read 3, window 4, "
                     "5 reads with 20 KiB took 2 ms, processors worked 7 ms\n"
                     "[start] work of CranOS for the stops of the guest: device 9 in 1.2 ms, cpuid 40 in 0.1 ms\n"
                     "[start] no processor worked for 3 ms: 3 ms from 1 until device 5\n"
                     f"[start] these {surface} waits by their end: device 5: {surface} in 3.1 ms\n"
                     "[start] 5 requests to the image: 5 up to 4 KiB with 20 KiB\n")
        if "panic" in self.faults:
            self.log += "KERNEL PANIC\n"

    def stored(self):
        slots = [] if "nothing stored" in self.faults else [dict(app_key="base:@linux", prepared=False)]
        if self.used and not self.bare():
            self.used = False
        if self.used and "refuses" not in self.faults and self.heat() < 95 and time.monotonic() - self.quiet > 0.3:
            self.copy = True
        if self.copy:
            slots.append(dict(app_key="tools/calc", prepared=True))
        elif "kept" in self.faults or "prepared" in self.faults:
            slots.append(dict(app_key="tools/calc", prepared="prepared" in self.faults))
        return slots + [dict(app_key="tools/calc~home", prepared=False)]

    def heat(self):
        """The processor gets hot after the first start. With "cools" it is cold again a second later."""
        hot = self.used and not self.copy and ("hot" in self.faults or
                                               "cools" in self.faults and time.monotonic() - self.quiet < 1)
        return 96 if hot else 70

    def bare(self):
        return any(not row["has_home"] for row in self.rows)

    def opened(self, item):
        return "late" not in self.faults or time.monotonic() - item["began"] > 11

    def drawn(self, item):
        return time.monotonic() - item["began"] > self.delay

    def screen(self):
        """The window of the front program covers the screen. A cursor blinks in it."""
        front = next((p for p in self.programs.values() if p["focused"]), None)
        blink = int(time.monotonic() * 20) % 2
        rows = []
        for y in range(HEIGHT):
            row = bytearray(b"\xff" * (3 * WIDTH))
            if front and 10 <= y < 20:
                shown = 0 if "deaf" in self.faults else len(front["text"])
                row[0:24 * shown] = b"\0" * (24 * shown)
                row[24 * shown:24 * shown + 6] = bytes([255 * blink]) * 6
            rows.append(bytes(row))
        data = b"".join(reversed(rows))
        return struct.pack("<2sIIIIiiHHIIiiII", b"BM", 54 + len(data), 0, 54, 40, WIDTH, HEIGHT, 1, 24, 0, len(data),
                           0, 0, 0, 0) + data

    def get(self, path):
        windows = self.windows
        running = bool(windows) and self.drawn(windows)
        own = bool(windows) and windows["own"]
        rows = [dict(host_id=p["host"], commit_seq=int(self.drawn(p)), focused=p["focused"] and not own)
                for p in self.programs.values()]
        if own:
            rows.append(dict(host_id=windows["host"], commit_seq=1, focused=True))
        front = next((s for s, p in self.programs.items() if p["focused"] and self.opened(p)), OWNER)
        # Each start reads files, and the storage service keeps them. An older CranOS does not tell this.
        cache = 0 if "older" in self.faults else min(self.next - 2, 3) * (300 << 20)
        lost = (self.next - 2) * (300 << 20) if "loses memory" in self.faults else 0
        return {
            "/health": lambda: dict(os="CranOS", uptime_s=60, cpu_c=self.heat(), model=self.model, loading=False,
                                    inference=dict(backend="cpu" if "no card" in self.faults else "gpu")),
            "/boot/slots": lambda: dict(active_kernel_sha256=self.version and f"{self.version:0<64}"),
            "/boot/trace": lambda: dict(milestones=dict(first_desktop_frame_us=200000, ready_us=900000)),
            "/vm/snapshots": lambda: ({} if "older" in self.faults else dict(storage_service_bytes=cache)) | dict(
                store=dict(slots=self.stored()), prepare=dict(
                    now=dict(app_key="tools/other", step="starts") if time.monotonic() < self.busy else
                    dict(app_key="tools/calc", step="starts") if self.used and not self.copy and self.heat() < 95
                    else None),
                snapshots=[dict(name="app:tools/calc")] if "kept in memory" in self.faults else [],
                vm_arena_used_bytes=(len(self.programs) << 27) + cache + lost, snapshot_bytes=0,
                sparse_guest_ram_bytes=0),
            "/vm/uefi/stored": lambda: dict(present=True, about="9 MiB changed on the disk vol0:/w.img 1-2") | (
                {} if "older" in self.faults else dict(processors=1 + ("two processors" in self.faults))),
            "/vm/uefi/status": lambda: dict(
                running=running, started_from="firmware" if "refused" in self.faults else "copy",
                copy_refused="other processor" if "refused" in self.faults else "", last_error="",
                elapsed_ms=(time.monotonic() - windows["began"]) * 1000 if windows else 0, in_pool=True,
                unseen_events=0, win_agent=dict(frames_decoded=1 + self.frames, launches_succeeded=1)) | (
                    {} if "older" in self.faults else dict(processors=dict(
                        count=1 + ("two processors" in self.faults) + ("other number" in self.faults),
                        next=1 + bool({"two processors", "new number"} & set(self.faults))))),
            "/vm/window": lambda: dict(active=True, surface_id=front, presented=0, focused=True, v2_windows=rows,
                                       sessions=[dict(surface_id=s, saved=s == OWNER) for s, p in self.programs.items()
                                                 if s == OWNER or self.opened(p)]),
            "/config": lambda: dict(catalog=self.rows),
            "/vr/desktop/status": lambda: dict(granted=False),
            "/desktop": lambda: dict(windows=[dict(app=app, open=app in self.open)
                                            for app in ("chat", "files", "models")]),
            "/desktop/controls": lambda: dict(controls=self.controls()),
            "/desktop/pause": lambda: dict(longest_us=400000 if "stands still" in self.faults else 20000),
            "/gpu/service/status": lambda: dict(active_spans=0, pending_unmaps=0),
        }[path]()

    def controls(self):
        base = dict(x=0, y=0, w=WIDTH, h=HEIGHT, label="", clickable=True, reachable=True, enabled=True)
        found = [base | dict(tag="guest:view", window_id=p["host"]) for p in self.programs.values() if p["focused"]]
        return found + [base | dict(tag=f"session-end:anyway:{s}", window_id=0, x=s, w=1, h=1)
                        for s, p in self.programs.items() if p["asks"]]

    def post(self, path, body):
        if path == "/vr/menu/request":
            self.start()
            row = self.rows[int(body["subject"].partition(":")[2])]
            return dict(notice=f"Starting {row['label']} (Temporary)")
        if path == "/config/containers":
            if body["action"] == "remove":
                assert self.rows[body["index"]]["label"] == c.OWN_ENTRY, "the script removed an entry of the person"
                del self.rows[body["index"]]
            else:
                assert body["render"] != self.rows[0]["render"], "duplicate Linux entry"
                self.rows.append(dict(kind="linux", has_home=False, home_dir=None, key="tools/calc") | body)
            return dict(ok=True)
        if path == "/vr/desktop/grant" or path == "/vr/desktop/revoke":
            return dict(ok=True)
        if path == "/desktop":
            return self.desktop(body)
        if path == "/input":
            return self.input(body)
        if path == "/vm/uefi/launch_app":
            assert body["disk"] == "vol0:/w.img", "a start with another disk"
            assert not self.windows, "a second Windows program"
            self.windows = dict(began=time.monotonic(), own=True, host=900 + self.next)
            self.next += 1
            return dict(ok=True)
        if path == "/vm/uefi/stop":
            assert self.windows["own"], "the script stopped the Windows program of the person"
            self.windows, self.frames = None, 0
            return dict(ok=True)
        if path == "/models/load":
            self.model = body["name"]
            return dict(ok=True)
        if path == "/models/unload":
            assert self.model == MODEL, "the script unloaded the model of the person"
            self.model = None
            self.open.add("models")
            return dict(ok=True)
        raise AssertionError(f"unknown request {path}")

    def desktop(self, body):
        if body["app"] != "guest":
            assert body["app"] != "files", "the script closed a window of the person"
            self.open.discard(body["app"])
            return dict(ok=True)
        surface = body["surface_id"]
        assert surface != OWNER or body["action"] == "focus", "the script closed the program of the person"
        program = self.programs[surface]
        if body["action"] == "focus":
            for other in self.programs.values():
                other["focused"] = other is program
        elif body["action"] == "quit" and "comes back" in self.faults:
            raise AssertionError("the script deleted the memory of the person")
        elif body["action"] == "quit" and program["text"]:
            program["asks"] = True
        elif "stays open" not in self.faults:
            del self.programs[surface]
            if "person closes" in self.faults:
                self.open.discard("files")
        return dict(ok=True)

    def input(self, body):
        front = next((p for p in self.programs.values() if p["focused"]), None)
        if body["type"] == "text":
            assert front is not self.programs[OWNER], "the script typed into the window of the person"
            front["text"] += body["text"]
        elif body["type"] == "key":
            assert self.windows and self.windows["own"], "a key without the own Windows program"
            self.frames += "deaf windows" not in self.faults
        elif body.get("action") == "click":
            for surface, program in list(self.programs.items()):
                if program["asks"] and abs(body["x"] - surface) <= 1:
                    del self.programs[surface]
        return dict(ok=True)


def serve(fake):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, data, code=200):
            data = data if isinstance(data, bytes) else json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def work(self, function, *args):
            if fake.dead:
                self.close_connection = True
                return
            try:
                self.reply(function(*args))
            except (AssertionError, KeyError) as error:
                fake.wrong.append(f"{self.path}: {error!r}")
                self.reply(b"{}", 500)

        def do_GET(self):
            path = self.path.partition("?")[0]
            plain = {"/logs": lambda: fake.log.encode(), "/screen.bmp": fake.screen,
                     "/boot/last_crash": lambda: b"slot=A\n" if "crash" in fake.faults else b"no recorded crash\n"}
            self.work(plain[path] if path in plain else lambda: fake.get(path))

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fake.sent.append(self.path)
            fake.quiet = time.monotonic()
            if fake.sent.count("/vr/menu/request") == 2 and "dies" in fake.faults:
                fake.dead = True
            if self.path == "/v1/chat/completions" and not fake.dead:
                self.write_answer(body)
            else:
                self.work(fake.post, self.path, body)

        def do_DELETE(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body == dict(name="app:tools/calc") and fake.copy, body
            fake.copy = False
            self.reply(b"{}")

        def write_answer(self, body):
            fake.open.add("chat")
            self.send_response(200)
            self.end_headers()
            try:
                hot, stops = "hot card" in fake.faults, "stops" in fake.faults
                stops_for_windows = "stops for Windows" in fake.faults
                for _ in range(min(body["max_tokens"], 40) if body["max_tokens"] < 1000 else 4000):
                    if (hot or stops) and body["max_tokens"] >= 1000 and len(fake.programs) > 1:
                        fake.log += "[power] graphics card 88 C, work of the model waits\n" * hot
                        WAIT(1.5)
                        fake.log += "[power] graphics card 85 C, work of the model goes on\n" * hot
                        hot = stops = False
                    if stops_for_windows and body["max_tokens"] >= 1000 and fake.windows:
                        WAIT(1.5)
                        stops_for_windows = False
                    part = dict(choices=[dict(delta=dict(content="word "))], usage=None)
                    self.wfile.write(f"data: {json.dumps(part)}\n\n".encode())
                    self.wfile.flush()
                    WAIT(0.002)
                end = dict(choices=[], usage=dict(completion_tokens=40))
                self.wfile.write(f"data: {json.dumps(end)}\n\ndata: [DONE]\n\n".encode())
            except OSError:
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


WAIT, READY = time.sleep, c.wait_for


def run(folder, fake, *words):
    """Return the exit code and the output of one run."""
    server, out = serve(fake), io.StringIO()
    try:
        with redirect_stdout(out):
            c.main(["--host", "127.0.0.1", "--port", str(server.server_port), "--folder", str(folder), *words])
    except SystemExit as end:
        code = end.code
    finally:
        server.shutdown()
        server.server_close()
    assert not fake.wrong, (fake.wrong, out.getvalue())
    if not fake.dead:
        assert OWNER in fake.programs, "the program of the person is gone"
        left = set(fake.programs) - {OWNER}
        assert not left or "stays open" in fake.faults, f"open programs: {left}"
        assert not fake.windows or not fake.windows["own"], "the own Windows program is open"
        assert fake.model in (None, "large.gguf") and fake.open == (set() if "person closes" in fake.faults else {"files"}), (fake.model, fake.open)
        assert [row["label"] for row in fake.rows] == [LINUX], "the launcher has another entry"
        assert fake.bare() or not fake.copy, "a copy without a program"
    WAIT(1.05)  # The folder of a run has the name of its second.
    return code, out.getvalue()


def states(folder):
    last = max(folder.glob("*/result.json"))
    return {row["name"]: (row["state"], row.get("reason", "")) for row in json.loads(last.read_text())["steps"]}


def hurry():
    """The imitation answers at once, so the waits of the script need no real time."""
    time.sleep = lambda seconds: WAIT(min(seconds, 0.06))
    c.QUIET = 0.1
    c.wait_for = lambda what, ready, seconds=30, pause=0.1: READY(what, ready, min(seconds, 4), pause)


def compares():
    old = dict(unit="s", values=[1.0, 1.1, 1.2])
    for new, bad in (([1.5, 1.6, 1.7], True), ([1.15, 1.6, 1.7], False), ([1.21, 1.25, 1.3], False), ([0.5], False)):
        assert c.worse(old, dict(unit="s", values=new)) == bad, new
    fast = dict(unit="tokens/s", values=[128, 130, 129])
    assert c.worse(fast, dict(unit="tokens/s", values=[90, 95, 92]))
    assert not c.worse(fast, dict(unit="tokens/s", values=[120, 121, 122]))
    return "rule of the comparison"


def refuses():
    client = c.LiveClient("127.0.0.1", 9, None)
    for call in (lambda: client.get("/reboot"), lambda: client.get("/poweroff?now=1"),
                 lambda: client.post_json("/reboot", {}), lambda: client.post_json("/vm/snapshots", {}),
                 lambda: client.post_json("/input", dict(type="reboot")), lambda: client.delete("/vm/snapshots"),
                 lambda: client.post_json("/config/containers", dict(action="upsert", index=0, label=c.OWN_ENTRY)),
                 lambda: client.post_json("/config/containers", dict(action="upsert", label="Mail"))):
        try:
            call()
        except AssertionError:
            continue
        raise AssertionError("the client sent a request that it must refuse")
    for words in (["--need", "linux"], ["--need", "sound"], ["--windows", EXE], ["--processors", "2"], ["--need", "prepare"]):
        try:
            c.main(["--host", "x", "--folder", tempfile.gettempdir(), *words])
        except SystemExit as end:
            assert end.code == 2
    return "refused requests and arguments"


def sources():
    """CranOS can prepare another program during a start."""
    prepares = ("[prepare] 'Another' starts without a window\n[guest-restore-ms] role=app\n"
                "[vm-snapshot] forked 'base:@linux' (7 vcpus)\n")
    for start, source in ((prepares, None), ("[vm-snapshot] forked 'app:tools/calc' (7 vcpus)\n", "kept program"),
                          ("[vm-snapshot] forked 'base:@linux' (7 vcpus)\n", "stored container"),
                          ("[guest-boot-ms] role=app\n", "cold")):
        for log in (start, start + prepares, prepares + start):
            assert c.container_source(log, "tools") == source, log
    return "a preparation beside a start"


def slow_answer():
    """One answer gets slow, and CranOS starts as fast as before. The table must show it."""
    with tempfile.TemporaryDirectory() as name:
        folder, words = Path(name), ("--linux", LINUX, "--need", "linux", "--starts", "3")
        code, out = run(folder, Fake(version="a1"), *words)
        assert code == 0, out
        fake = Fake(version="b2")
        answer = fake.get
        fake.get = lambda path: (path == "/config" and WAIT(0.4), answer(path))[1]
        code, out = run(folder, fake, *words)
        assert code == 2 and "longest request during a start" in out.rpartition("WORSE ")[2], out
        assert "the longest one asked for /config\n" in out, out
    return "a slow answer"


def versions():
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        code, out = run(folder, Fake(version="a1"), *ALL, "--need", "linux,windows,model")
        assert code == 0 and "PASS" in out, out
        found = states(folder)
        assert found.pop("a prepared Linux program") == ("not run", "needs --prepare"), out
        assert all(state == "pass" for state, _ in found.values()), out
        assert "guest runs 1, first read 3" in out and "stops of the guest: device 9 in 1.2 ms, cpuid 40 in 0.1 ms\n" in out, out
        assert "no processor worked for 3 ms: 3 ms from 1 until device 5\n" in out, out
        assert re.search(r"these (\d+) waits by their end: device 5: \1 in 3\.1 ms\n", out), out
        assert "5 requests to the image: 5 up to 4 KiB with 20 KiB\n" in out, out
        assert not list(folder.glob("*/*.png")), "a picture without --pictures"
        code, out = run(folder, Fake(version="b2"), *ALL)
        assert code == 0 and "before: a10000000000, now: b20000000000" in out, out
        # A slow version is a warning, also against a version that a person names.
        code, out = run(folder, Fake(version="c3", delay=0.8), *ALL, "--against", "a10000000000")
        worse = next(line for line in out.splitlines() if line.startswith("WORSE"))
        assert code == 2 and "Linux program, later start" in worse and "first start" not in worse, out
        assert "worse, too few values" in out, out
        # A version without a hash needs a name.
        code, out = run(folder, Fake(version=""), *ALL)
        assert "--version" in str(code), code
        code, out = run(folder, Fake(version=""), "--version", "d4", "--linux", LINUX)
        assert code == 0 and "now: d4" in out, out
        code, out = run(folder, Fake("crash", version="c3"), "--linux", LINUX)
        assert code == 1 and states(folder)["start of the computer"][0] == "fail", out
        code, out = run(folder, Fake("crash", version="c3"), "--linux", LINUX)
        assert states(folder)["start of the computer"][0] == "pass", ("an old crash counts twice", out)
        for fault, words in (("older", []), ("older", ["--processors", "1"]), ("two processors", []),
                             ("two processors", ["--processors", "2"]), ("new number", ["--processors", "1"])):
            code, out = run(folder, Fake(fault, version="e5"), *ALL, *words)
            assert states(folder)["a Windows program"][0] == "pass", (fault, words, out)
        code, out = run(folder, Fake("hot card", version="c3"), *ALL)
        assert code == 0 and "waited for a cooler graphics card" in out, out
        for faults in ((), ("home",), ("home", "left over"), ("home", "cools")):
            code, out = run(folder, Fake(*faults, version="f6"), "--prepare", LINUX, "--need", "prepare")
            assert code == 0 and "prepared Linux program, click" in out, (faults, out)
        code, out = run(folder, Fake("busy", version="c3"), "--linux", LINUX)
        assert code == 0, out
        code, out = run(folder, Fake("prepared", version="c3"), "--linux", LINUX)
        assert code == 0 and "prepared Linux program, later start" in out, out
    return "good runs, a slow version and a new crash"


FAULTS = (
    ("cold", ALL, "a Linux program", "fail", "came from: cold"),
    ("kept", ["--linux", LINUX], "a Linux program", "not run", "for a person"),
    ("kept in memory", ["--linux", LINUX], "a Linux program", "not run", "for a person"),
    ("comes back", ["--linux", LINUX], "a Linux program", "fail", "came from: kept program"),
    ("other disk", [*ALL, "--disk", "vol0:/x.img"], "a Windows program", "not run", "another disk"),
    ("late", ["--linux", LINUX], "a Linux program", "fail", "no session after 10 s"),
    ("home software", ["--prepare", LINUX], "a prepared Linux program", "not run", "no second entry"),
    ("home hot", ["--prepare", LINUX], "a prepared Linux program", "not run", "the processor was too hot for"),
    ("home refuses", ["--prepare", LINUX], "a prepared Linux program", "fail", "preparation of the program"),
    ("deaf", ALL, "a Linux program", "fail", "typed text"),
    ("stays open", ALL, "a Linux program", "fail", "end of the own program"),
    ("nothing stored", ALL, "stored systems", "fail", "no stored Linux"),
    ("refused", ALL, "a Windows program", "fail", "other processor"),
    ("deaf windows", ALL, "a Windows program", "fail", "does not draw"),
    ("owner windows", ALL, "a Windows program", "not run", "a Windows program runs"),
    ("new number", ALL, "a Windows program", "not run", "CranOS prepares Windows with another number"),
    ("two processors", [*ALL, "--processors", "1"], "a Windows program", "not run", "another number of processors: 2"),
    ("other number", ALL, "a Windows program", "fail", "than its copy: 2"),
    ("owner model", ALL, "the model", "not run", "a person uses the model"),
    ("no card", ALL, "the model", "fail", "runs on: cpu"),
    ("stops", ALL, "a program starts beside the model", "fail", "the model stopped"),
    ("stops for Windows", ALL, "a Windows program beside the model", "fail", "the model stopped"),
    ("stands still", ALL, "a program starts beside the model", "fail", "stood still"),
    ("panic", ["--linux", LINUX], "everything ends", "fail", "PANIC"),
    ("person closes", ["--linux", LINUX], "everything ends", "fail", "files"),
    ("loses memory", ["--linux", LINUX], "everything ends", "fail", "MiB did not come back"),
    ("dies", ALL, "a Linux program", "fail", ""),
)


def finds(fault, words, step, state, reason):
    parts = fault.split() if fault.startswith("home") else [fault]
    with tempfile.TemporaryDirectory() as name:
        folder, fake = Path(name), Fake(*parts)
        code, out = run(folder, fake, *words)
        found = states(folder)[step]
        assert found[0] == state and reason in found[1], (fault, found, out)
        assert code == (0 if state == "not run" else 1), (fault, code, out)
        assert fault != "dies" or "does not answer any more" in out, out
        if fault == "person closes":
            text = "something that this script did not open ended: {'open': ['files']}"
            assert out.index("--- a Linux program") < out.index(text) < out.index("--- the model"), out
        if fault.startswith("kept"):
            assert "/vr/menu/request" not in fake.sent, "a start that continues the program of the person"
        if fault == "nothing stored":
            assert "/vm/uefi/launch_app" not in fake.sent, "a start of Windows without a stored system"
        if state == "not run":
            need = {"home": "prepare", "kept": "linux"}.get(fault.split()[0], "model" if "model" in fault else "windows")
            code, out = run(folder, Fake(*parts), *words, "--need", need)
            assert code == 1, ("a needed part did not run", out)
    return f"{fault}: {step}, {state}"


def main():
    with ProcessPoolExecutor(4, initializer=hurry) as pool:
        jobs = [pool.submit(job) for job in (compares, refuses, sources, slow_answer, versions)]
        jobs += [pool.submit(finds, *fault) for fault in FAULTS]
        for job in jobs:
            print("PASS", job.result(), flush=True)


if __name__ == "__main__":
    main()
