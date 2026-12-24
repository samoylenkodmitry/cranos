#!/usr/bin/env python3
"""Exercise compiled Rust apps on an idle CranOS desktop with a Linux builder."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

from cranos_ctl import CranosClient

SOURCE = """Start: running = true;
Pause: running = false;
Reset: running = false; ms = 0; count = 0;"""


class Desktop:
    def __init__(self, client, capture):
        self.client = client
        self.capture = capture

    def post(self, path, body):
        status, text = self.client.post_json(path, body, timeout=180)
        assert status == 200, (path, status, text)
        return json.loads(text)

    def get(self, path):
        return json.loads(self.client.get(path)[0])

    def app(self, action, name="", fail=False, **args):
        reply = self.post("/tool", {"name": "rust_app", "args": dict(action=action, name=name, **args)})
        result = reply["result"]
        if action != "query":
            print(action, result[:550], flush=True)
        assert result.startswith("error:") == fail, result
        if fail or action == "remove":
            return result
        return json.loads(result)

    def screen(self, label, *, scale=1, settle=0.25):
        if settle:
            time.sleep(settle)
        bmp = self.client.get(f"/screen.bmp?scale={scale}", timeout=45)[0]
        if self.capture:
            (self.capture / f"{label}.bmp").write_bytes(bmp)
        assert bmp[:2] == b"BM" and bmp[28:30] == b"\x18\x00"
        return bmp

    def controls(self, **want):
        """List the labelled controls on the screen, front to back.

        Each key in `want` is a field of `GET /desktop/controls`, such as
        `window`, `tag`, `label` or `clickable`.
        """
        found = self.get("/desktop/controls")["controls"]
        return [c for c in found if all(c[key] == value for key, value in want.items())]

    def control(self, timeout=15, **want):
        """Wait for one named control that a click can reach."""
        end = time.monotonic() + timeout
        while True:
            found = self.controls(**want)
            ready = [c for c in found if c["reachable"] and c["enabled"]]
            if ready:
                assert len(ready) == 1, (want, ready)
                return ready[0]
            if time.monotonic() >= end:
                raise AssertionError((want, found or self.controls(clickable=True)))
            time.sleep(0.05)

    @staticmethod
    def center(control):
        return round(control["x"] + control["w"] / 2), round(control["y"] + control["h"] / 2)

    def banner(self, text):
        """The tags of the banners with this text. A click on one leads to its program or setting."""
        shown = {c["window"] for c in self.controls() if c["window"].startswith("__notice_") and text in c["label"]}
        return [c["tag"] for c in self.controls(clickable=True)
                if c["window"] in shown and c["tag"].startswith("notice:banner:")]

    def press(self, timeout=15, **want):
        """Click a named control with the real pointer. Return its screen position."""
        point = self.center(self.control(timeout, clickable=True, **want))
        self.click(point)
        return point

    def read_settings(self):
        """Every text of a page of System Settings. The list of the controls has only those on the screen.

        The page stands at its start again after the call. A click on a page that still
        moves can miss."""
        row = self.control(tag="settings:general")
        left, top = row["x"] + row["w"], row["y"]
        at = dict(type="mouse", action="wheel", x=round(left + 100), y=round(top + 200))

        def page():
            found = [c for c in self.controls(owner="desktop:system") if c["x"] >= left and c["y"] >= top]
            return [(c["label"], round(c["y"])) for c in found]

        def turn(delta):
            self.post("/input", dict(at, delta=delta))
            time.sleep(0.3)
            return page()

        seen = page()
        start, last, same = seen[0], seen, 0
        while same < 2:
            now = turn(-3)
            same = same + 1 if now == last else 0
            last = now
            seen += now
        end = time.monotonic() + 15
        while (now := page())[:1] != [start]:
            assert time.monotonic() < end, ("the page does not return to its start", start, now)
            # A page goes some points past its start and returns by itself.
            if start[0] not in [label for label, y in now if y >= start[1]]:
                turn(12)
            time.sleep(0.1)
        return list(dict.fromkeys(label for label, _ in seen))

    def view(self, surface):
        """Return the screen rectangle of the content of a native app window."""
        found = self.controls(tag="app:view", owner=f"app:{surface}")
        assert len(found) == 1, (surface, found)
        return tuple(round(found[0][key]) for key in ("x", "y", "w", "h"))

    def buttons(self, label, number):
        """Return the screen position of each action button of the front Rust app, in order."""
        self.screen(label)
        front = next(c["window"] for c in self.controls(clickable=True)
                     if c["window"].startswith("Rust / "))
        rows = {}
        for c in self.controls(window=front, clickable=True, reachable=True):
            rows.setdefault(round(c["y"]), []).append(c)
        actions = rows[max(rows)]
        print("buttons", [c["label"] for c in actions], flush=True)
        assert len(actions) == number, (label, number, actions)
        return [self.center(c) for c in actions]

    def click(self, point):
        x, y = point
        self.post("/input", dict(type="mouse", action="click", x=x, y=y))
        time.sleep(0.15)


def check(client, capture=None):
    d = Desktop(client, capture)
    app = d.app
    name = "Trial"
    assert not app("list"), "use an empty Rust app registry"
    model = d.get("/health")["model"]
    first = app("build", name, source=SOURCE)
    assert first["surface"] and not first["running"] and first["ms"] == 0
    start, pause, reset = d.buttons("created", 3)
    d.click(start)
    running = app("query", name)
    assert running["running"] and running["ms"] > 0, running
    with ThreadPoolExecutor(max_workers=1) as pool:
        build = pool.submit(app, "append", name, source="Lap: count += 1;", counter="Laps")
        deadline = time.monotonic() + 30
        while d.get("/vm/status")["vm_arena_used_bytes"] == 0:
            assert not build.done() and time.monotonic() < deadline, "builder did not start"
        d.click(pause)
        paused = app("query", name)
        assert not paused["running"] and paused["ms"] > running["ms"], paused
        assert paused["build_id"] == first["build_id"], paused
        second = build.result()
    assert second["build_id"] != first["build_id"] and second["instance"] == first["instance"]
    assert second["ms"] == paused["ms"] and not second["running"], (paused, second)
    start, pause, reset, lap = d.buttons("extended", 4)
    d.click(lap)
    saved = app("query", name)
    assert saved["count"] == 1 and saved["ms"] == paused["ms"], saved
    bad = app("build", name, fail=True, source="Bad: missing_symbol();")
    assert "missing_symbol" in bad, bad
    assert app("query", name) == saved
    rejected = app("build", name, fail=True, source="Bad: count = 2000000;")
    assert "outside bounds" in rejected
    assert app("query", name) == saved
    # The first model-generated stopwatch had exactly this partial reset.
    partial = app("build", name, fail=True, source="Reset: running=false; ms=0;")
    assert "Reset left state behind" in partial
    assert app("query", name) == saved
    d.click(lap)
    after = app("query", name)
    assert after["count"] == 2 and after["ms"] == saved["ms"]
    d.screen("retained")
    d.click(start)
    time.sleep(0.55)
    d.click(pause)
    elapsed = app("query", name)
    assert not elapsed["running"] and elapsed["ms"] >= saved["ms"] + 500, elapsed
    assert app("close", name)["surface"] == 0
    assert app("open", name)["ms"] == elapsed["ms"]
    assert app("undo", name)["build_id"] == first["build_id"]
    assert app("undo", name)["count"] == 2
    _, _, reset, _ = d.buttons("restored", 4)
    d.click(reset)
    zero = app("query", name)
    assert not zero["ms"] and not zero["count"] and not zero["running"], zero
    app("remove", name)
    assert not app("list")
    assert d.get("/vm/status")["vm_arena_used_bytes"] == 0
    assert d.get("/health")["model"] == model
    print("PASS Rust compilation, input during build, rollback, undo and reset")


def check_chat(client, capture=None):
    """Use plain requests in native Chat. All edits must come from the model."""
    d = Desktop(client, capture)

    def logs():
        return client.get("/logs")[0].decode(errors="replace")

    def prompt(message, label):
        marker = "[chat] User: " + message
        assert marker not in logs(), "start with a fresh chat"
        assert d.post("/desktop", {"action": "focus", "app": "chat"})["focused"] == "Chat"
        print("Chat", message, flush=True)
        d.post("/input", {"type": "text", "text": message + "\n"})
        deadline = time.monotonic() + 170
        while time.monotonic() < deadline:
            time.sleep(0.5)
            log = logs()
            if marker in log and "[llm] Done:" in log.split(marker)[-1]:
                break
        else:
            raise AssertionError(log[-1000:])
        transcript = log.split(marker)[-1]
        if capture:
            (capture / f"{label}.log").write_text(log)
        print(transcript[-2200:], flush=True)
        assert "[tool] rust_app(" in transcript and "[rust_app] verified" in transcript, transcript
        apps = d.app("list")
        assert len(apps) == 1
        app = apps[0]
        assert app["surface"] and not app["fault"]
        labels = [line.split(":", 1)[0].lower() for line in app["source"].splitlines()]
        points = d.buttons(label, len(labels))
        return app, dict(zip(labels, points))

    model = d.get("/health")["model"]
    assert model and not d.app("list")
    initial, buttons = prompt("Create a stopwatch with start, pause and reset buttons.", "stopwatch")
    name = initial["name"]
    assert not initial["ms"] and not initial["running"]
    d.click(buttons["start"])
    time.sleep(2)
    d.click(buttons["pause"])
    paused = d.app("query", name)
    print("Paused", paused, flush=True)
    assert paused["ms"] >= 1900 and not paused["running"]
    edited, buttons = prompt("Add a lap counter. Keep the elapsed time.", "laps")
    assert edited["instance"] == initial["instance"] and edited["build_id"] != initial["build_id"]
    assert edited["ms"] == paused["ms"] and not edited["running"] and edited["count"] == 0
    d.click(buttons["start"])
    lap = next(point for key, point in buttons.items() if "lap" in key)
    d.click(lap)
    d.click(lap)
    d.click(buttons["pause"])
    saved = d.app("query", name)
    print("Two laps", saved, flush=True)
    assert saved["ms"] > paused["ms"] and saved["count"] == 2 and not saved["running"]
    d.screen("two-laps")
    assert d.get("/vm/status")["vm_arena_used_bytes"] == 0
    assert d.get("/health")["model"] == model
    d.click(buttons["reset"])
    zero = d.app("query", name)
    assert not zero["ms"] and not zero["count"] and not zero["running"], zero
    print("PASS native model generated buttons, preserved elapsed time and counted two laps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--chat", action="store_true", help="Drive two turns in native chat")
    args = parser.parse_args()
    if args.capture:
        args.capture.mkdir()
    run = check_chat if args.chat else check
    run(CranosClient(args.host, args.port), args.capture)
