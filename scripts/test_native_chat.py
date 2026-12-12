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
         "Keep the last minute and remember the peak. No window yet.")
SHOW = ("Show the last minute of my existing GPU temperature monitor as a line graph. "
        "What peak did it record?")


def check(client, capture=None):
    def get(path):
        return json.loads(client.get(path)[0])

    def post(path, body):
        status, text = client.post_json(path, body, timeout=180)
        assert status == 200, (path, status, text)
        return json.loads(text)

    def tasks():
        return post("/tool", {"name": "task", "args": {"action": "list"}})["result"]

    def snapshot(visible):
        report = tasks()
        print(report, flush=True)
        assert len(report.splitlines()) == 1 and "source='gpu_c 1000 60 1 line'" in report, report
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
        plot = frame.count(bytes((30, 17, 9)) * 100) >= 100
        assert plot == (label == "graph"), label
        if plot:
            assert frame.count(bytes((184, 211, 66))) > 16, "no visible trace"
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
    assert delta >= max(0, int(elapsed) - 2), restored
    print("PASS native chat started and reopened the same sampler across model unload")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("--capture", type=Path, help="Save logs and screenshots in a new directory")
    args = parser.parse_args()
    if args.capture:
        args.capture.mkdir()
    check(CranosClient(args.host), args.capture)
