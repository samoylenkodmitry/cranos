#!/usr/bin/env python3
"""Exercise compiled Rust apps on an idle CranOS desktop with a Linux builder."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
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

    def buttons(self, label, number):
        # Locate the rendered first control in the BGR image. Verify each
        # additional button has a background in the same row before clicking.
        # The hover tint changes the fill of a button under the pointer.
        self.post("/input", dict(type="mouse", action="move", x=4, y=4))
        bmp = self.screen(label)
        offset, _, width, height = struct.unpack_from("<IIii", bmp, 10)
        pitch = (width * 3 + 3) & ~3
        mint = bytes((189, 224, 87))
        slate = bytes((95, 64, 42))
        rows = []
        for y in range(abs(height)):
            start = offset + pitch * (height - 1 - y if height > 0 else y)
            row = bmp[start:start + width * 3]
            x = row.find(mint * 70)
            if x >= 0 and row.count(slate * 70) >= number - 1:
                rows.append((x // 3, y))
        assert len(rows) >= 3, (label, number, rows)
        x = min(pos for pos, _ in rows)
        y = (rows[0][1] + rows[-1][1]) // 2
        print("buttons", x, y, number, flush=True)
        return [(x + 54 + i * 121, y) for i in range(number)]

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
