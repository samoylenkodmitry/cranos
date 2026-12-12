#!/usr/bin/env python3
"""Drive native CranOS chat on an idle test node. This reloads the active model.

Start with a fresh tool-capable chat and an empty task registry. The model chooses
the task name. The client only uses the task tool to observe the registry.
"""
import argparse
import json
from pathlib import Path
import re
import time

from cranos_ctl import CranosClient


START = ("Monitor GPU temperature every second in the background. "
         "Keep the last minute of raw readings and the peak. No window yet.")
SHOW = ("Show the last minute of my existing GPU temperature monitor as a line graph. "
        "What peak did it record?")


def check(client, capture=None, edits=False):
    def get(path):
        return json.loads(client.get(path)[0])

    def post(path, body):
        status, text = client.post_json(path, body, timeout=180)
        assert status == 200, (path, status, text)
        return json.loads(text)

    def tasks():
        return post("/tool", {"name": "task", "args": {"action": "list"}})["result"]

    def snapshot(visible, bars=False):
        report = tasks()
        print(report, flush=True)
        view, smoothing = ("5 bars", "mean(5)") if bars else ("1 line", "off")
        assert len(report.splitlines()) == 1 and f"source='gpu_c 1000 60 {view}'" in report, report
        assert f"smoothing={smoothing}" in report, report
        if bars:
            assert re.search(r"plotted_average=\d+\.\d{2} ", report), report
        else:
            assert "plotted_average=" not in report, report
        assert f"visible={str(visible).lower()} pinned=false" in report, report
        fields = dict(re.findall(r"(\w+)=(\d+)", report))
        return report.split()[0], {k: int(v) for k, v in fields.items()}

    def logs():
        return client.get("/logs")[0].decode(errors="replace")

    def actions(transcript):
        return [json.loads(line.split("[tool] task(", 1)[1].split(") -> ", 1)[0])
                for line in transcript.splitlines() if "[tool] task(" in line]

    def prompt(text, label):
        desktop = post("/desktop", {"action": "focus", "app": "chat"})
        assert desktop["focused"] == "Chat", desktop
        print("Chat:", text, flush=True)
        marker = "[chat] User: " + text
        assert marker not in logs(), "start with a fresh boot"
        assert len(text) < 126
        post("/input", {"type": "text", "text": text + "\n"})
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            time.sleep(0.5)
            data = logs()
            if marker in data and "[llm] Done:" in data.split(marker)[-1]:
                break
        else:
            raise AssertionError(f"Chat did not finish: {logs()[-1200:]}")
        transcript = data.split(marker)[-1]
        print(transcript, flush=True)
        # The physical desktop omits the window diagnostics available in QEMU.
        # Verify the native 24-bit BGR capture against the plot background and
        # trace colors in TaskWindows, separately from the registry flag.
        frame = client.get("/screen.bmp?scale=1", timeout=45)[0]
        if capture:
            (capture / f"{label}.log").write_text(data)
            (capture / f"{label}.bmp").write_bytes(frame)
        assert frame.startswith(b"BM") and frame[28:30] == b"\x18\x00"
        plot = frame.count(bytes((30, 17, 9)) * 100)
        trace = frame.count(bytes((184, 211, 66)))
        if label == "bars":
            # Filled bars cover much of the plot background.
            assert trace > 1000, (label, trace)
        elif label in ("graph", "undo", "reopen"):
            assert plot >= 100 and trace > 16, (label, plot, trace)
        else:
            assert plot < 100 and trace < 1000, (label, plot, trace)
        assert re.search(r"\[llm\] Done:.*tools=[1-9]", transcript), transcript
        return transcript

    info = get("/health")
    models = get("/models")
    assert info["os"].startswith("CranOS") and info["inference"]["supports_tools"]
    assert info["model"] == models["active"] and tasks() == "no tasks"
    print("Model:", info["model"], info["inference"], flush=True)
    # Two quantizations can have the same model title. Resolve the actual
    # boot path before clearing chat or unloading any weights.
    paths = re.findall(r"\[llm\] Streaming (.+?) \(\d+ MiB\)", logs())
    assert paths, "a configured disk model is required"
    path = paths[-1]
    assert any(m["path"] == path for m in models["models"])
    first = prompt(START, "background")
    name, initial = snapshot(False)
    assert any(call.get("action") == "run" and call.get("id") == name for call in actions(first))

    unload = post("/models/unload", {})
    assert unload["unloaded"]
    assert get("/health")["inference"] is None
    time.sleep(3.2)
    same, offline = snapshot(False)
    assert same == name and offline["instance"] == initial["instance"]
    assert offline["peak"] >= initial["peak"]
    assert get("/health")["inference"] is None
    available = [m for m in get("/models")["models"] if m["path"] == path]
    assert len(available) == 1
    start = time.monotonic()
    loaded = post(f"/models/load?index={available[0]['index']}", {})
    elapsed = time.monotonic() - start
    print(f"Reload took {elapsed:.2f}s", flush=True)
    assert loaded["model"] == info["model"]
    same, restored = snapshot(False)
    assert same == name and restored["instance"] == initial["instance"]
    second = prompt(SHOW, "graph")
    same, final = snapshot(True)
    assert same == name and final["instance"] == initial["instance"]
    assert final["peak"] >= restored["peak"] >= offline["peak"]
    assert any(call.get("action") == "open" and call.get("id") == name for call in actions(second))
    assert offline["readings"] >= initial["readings"] + 2
    delta = restored["readings"] - offline["readings"]
    print(f"Sensor recorded {delta} readings during reload")
    assert delta >= int(elapsed) - 2, restored
    print("PASS native chat started and reopened the same sampler across model unload")
    if not edits:
        return

    # Exercise the distinction between lifetime reads and a full rolling window.
    deadline = time.monotonic() + 75
    while final["readings"] <= 60:
        assert time.monotonic() < deadline, final
        time.sleep(2)
        same, final = snapshot(True)
        assert same == name and final["instance"] == initial["instance"]
    for label, action, text in [
        ("bars", "run", "Change the GPU graph to bars with a five-sample moving average. Keep history. Report both the raw value and average."),
        ("undo", "undo", "Undo that edit. Keep the same sampler and the same window."),
        ("hidden", "close", "Hide this graph. Leave the temperature monitor running."),
        ("peak", "query", "What is the peak GPU temperature so far? Query it without opening the window."),
        ("reopen", "open", "Show the existing GPU graph again."),
    ]:
        turn = prompt(text, label)
        assert any(c.get("action") == action and c.get("id") == name for c in actions(turn)), turn
        same, current = snapshot(label not in ("hidden", "peak"), bars=label == "bars")
        assert same == name and current["instance"] == initial["instance"]
        assert 0 < current["valid"] <= current["samples"] == 60 < current["readings"]
        assert current["peak"] >= final["peak"] and current["readings"] >= final["readings"]
        final = current
    print("PASS native edit, undo, hidden query and reopen on the original sampler")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("--capture", type=Path, help="Save logs and screenshots in a new directory")
    parser.add_argument("--edits", action="store_true", help="Fill the window and test edits in chat")
    args = parser.parse_args()
    if args.capture:
        args.capture.mkdir()
    check(CranosClient(args.host), args.capture, args.edits)
