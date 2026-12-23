#!/usr/bin/env python3
"""Run save and restore on separate CranOS boots. This test leaves the timer saved."""
import argparse
import json
from pathlib import Path
import time

from cranos_ctl import CranosClient
from test_application import application
from test_rust_app import Desktop, SOURCE, check_chat


def record(d, name, capture):
    a = d.app("query", name)
    assert a["saved"] and a["undo_build_id"] and a["count"] == 2
    assert not a["running"] and a["ms"] > 0 and not a["fault"], a
    (capture / "saved.json").write_text(json.dumps(a, indent=2))
    print("PASS saved", a, flush=True)


def save(client, capture, chat=False):
    d = Desktop(client, capture)
    assert not d.app("list")
    if chat:
        check_chat(client, capture)
        a, = d.app("list")
        name = a["name"]
    else:
        name = "Timer"
        d.app("build", name, source=SOURCE)
        assert d.app("save", name)["saved"]
        a = d.app("append", name, source="Lap: count+=1;", counter="Laps")
    points = d.buttons("ready", 4)
    buttons = {line.split(":", 1)[0].lower(): p for line, p in zip(a["source"].splitlines(), points)}
    d.click(buttons["start"])
    time.sleep(1.2)
    lap = next(p for k, p in buttons.items() if "lap" in k)
    d.click(lap)
    d.click(lap)
    d.click(buttons["pause"])
    before = d.app("query", name)
    if chat:
        text = "Save this stopwatch and put it in my launcher."
        d.post("/desktop", {"action": "focus", "app": "chat"})
        d.post("/input", {"type": "text", "text": text + "\n"})
        deadline = time.monotonic() + 150
        while time.monotonic() < deadline:
            time.sleep(0.5)
            log = client.get("/logs")[0].decode(errors="replace")
            turn = log.split("[chat] User: " + text)
            if len(turn) > 1 and "[llm] Done:" in turn[-1]:
                break
        else:
            raise AssertionError("save request did not finish")
        (capture / "save-chat.log").write_text(log)
        print(turn[-1][-1000:])
        assert "[tool] rust_app(" in turn[-1]
    saved = d.app("query", name)
    assert saved["saved"] and saved["ms"] == before["ms"] and saved["count"] == 2, saved
    d.screen("saved")
    record(d, name, capture)
    if not chat:
        assert "missing_symbol" in d.app("build", name, fail=True, source="Bad: missing_symbol();")
        assert d.app("query", name) == saved


def restore(client, capture):
    d = Desktop(client, capture)
    expected = json.loads((capture / "saved.json").read_text())
    expected.setdefault("draft", False)
    name = expected["name"]
    assert not d.get("/health")["model"]
    assert d.get("/vm/status")["vm_arena_used_bytes"] == 0
    restored = d.app("query", name)
    print("restored", restored, flush=True)
    assert restored == dict(expected, surface=0), (expected, restored)
    assert d.post("/desktop", dict(action="launcher"))["launcher"]
    d.screen("launcher")
    d.press(tag=f"launcher:run:{application(d, name)['handle']}")
    assert not d.get("/desktop")["launcher"]
    opened = d.app("query", name)
    assert opened["surface"] and opened["ms"] == expected["ms"], opened
    d.buttons("reopened", 4)
    previous = d.app("undo", name)
    assert previous["build_id"] == expected["undo_build_id"] and previous["count"] == 2
    assert previous["ms"] == expected["ms"]
    d.buttons("undo", 3)
    current = d.app("undo", name)
    assert current["build_id"] == expected["build_id"] and current["ms"] == expected["ms"]
    d.buttons("redo", 4)
    assert not d.get("/health")["model"] and not d.get("/vm/status")["vm_arena_used_bytes"]
    log = client.get("/logs")[0].decode(errors="replace")
    (capture / "restore.log").write_text(log)
    assert "[rust_app] restored " in log and "[rust_app] verified build=" not in log
    print("PASS launcher without inference, preserved data, undo and redo")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("phase", choices=["save", "restore"])
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--chat", action="store_true")
    args = parser.parse_args()
    client = CranosClient(args.host)
    if args.phase == "save":
        args.capture.mkdir()
        save(client, args.capture, args.chat)
    else:
        restore(client, args.capture)
