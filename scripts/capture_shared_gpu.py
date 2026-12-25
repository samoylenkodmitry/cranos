#!/usr/bin/env python3
"""Measure a moving Venus window during one streamed reply on a physical CranOS test machine.

Start the app and load the model in either order. Use a disposable chat session.
The probe starts a fresh conversation. It prints only counters, never the reply.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import time

from cranos_ctl import CranosClient


def sample(client):
    def get(path):
        return json.loads(client.get(path, timeout=5)[0])

    start = time.monotonic()
    health = get("/health")
    inference = health.get("inference") or {}
    backend = inference.get("backend")
    if (backend not in ("gpu", "hybrid") or not health["gpu_llm"]
            or inference.get("fallback_reason") or health["loading"]):
        raise ValueError("the offline model needs an active GPU backend")
    service = get("/gpu/service/status")
    if (not service["ready"] or not service["alive"] or not service["card_open"]
            or service["card_lost"] or service["stopping"]):
        raise ValueError("the graphics service needs a live compute channel")
    window = get("/vm/window")
    if not window["active"] or window["saved"]:
        raise ValueError("focus a running Venus window")
    identity = window["instance"], window["surface_id"]
    matches = [row for row in service["display_clients"]
               if (row["instance"], row["surface_id"]) == identity]
    if len(matches) != 1:
        raise ValueError("the focused window needs its own Venus client")
    display = matches[0]
    identity += (display["generation"],)
    if window.get("v2_windows"):
        # A V2 window has its own commit counter. Its host ID alone does
        # not identify a container. Avoid attributing a sibling's commits.
        # has_frame clears when the desktop takes the pending frame.
        visible = [w for w in window["v2_windows"] if w["focused"] and not w["minimized"]
                   and w["picture_w"] > 0 and w["picture_h"] > 0 and w["commit_seq"] > 0]
        if len(visible) != 1 or len(window["sessions"]) != 1:
            raise ValueError("focus one V2 window in a single test session")
        identity += (visible[0]["host_id"], visible[0]["launch_id"])
        fence, = [f for f in service["fence_clients"] if f["generation"] == display["generation"]]
        counters = dict(commits=visible[0]["commit_seq"], retired=fence["retired"])
    else:
        if not window["focused"]:
            raise ValueError("focus a running Venus window")
        counters = dict(frames=window["frames"], presented=window["presented"],
                        copies=display["copies"], imports=window["venus_imports"])
    return dict(start=start, end=time.monotonic(), backend=backend,
                identity=identity, model=health["model"], **counters)


def stream(client, limit):
    request = dict(messages=[dict(role="user", content="Write a long story about a lighthouse keeper, at least 900 words.")],
                   clear=True, enable_thinking=False, greedy=True, max_tokens=limit,
                   stream=True, stream_options=dict(include_usage=True))
    headers = {"Content-Type": "application/json"}
    if client.token:
        headers["Authorization"] = f"Bearer {client.token}"
    conn = http.client.HTTPConnection(client.host, client.port, timeout=60)
    try:
        started = time.monotonic()
        conn.request("POST", "/v1/chat/completions", json.dumps(request), headers)
        with conn.getresponse() as reply:
            if reply.status != 200 or reply.headers.get_content_type() != "text/event-stream":
                raise RuntimeError(f"expected a chat stream, HTTP {reply.status}")
            events = []
            tokens = 0
            for line in reply:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    if len(events) < 2 or tokens < 2:
                        raise ValueError("missing streamed text or token count")
                    return started, events, tokens
                chunk = json.loads(data)
                if chunk.get("usage"):
                    tokens = chunk["usage"]["completion_tokens"]
                for choice in chunk["choices"]:
                    if choice["delta"].get("content"):
                        events.append(time.monotonic())
            raise ValueError("incomplete chat stream")
    finally:
        conn.close()


def measure(samples, started, events, tokens):
    # Count only whole observations inside the reply. A new frame during
    # model load or after the last text chunk does not count.
    active = [s for s in samples if events[0] < s["start"] and s["end"] < events[-1]]
    if len(active) < 2:
        raise ValueError("the reply ended before two complete samples")
    if len({(s["identity"], s["model"], s["backend"]) for s in samples}) != 1:
        raise ValueError("the window, driver client or model changed")
    keys = ("commits", "retired") if "commits" in active[0] else ("frames", "presented", "copies", "imports")
    for a, b in zip(samples, samples[1:]):
        if any(b[k] < a[k] for k in keys):
            raise ValueError("a window or driver counter reset")
    first, last = active[0], active[-1]
    delta = {k: last[k] - first[k] for k in keys}
    if min(delta.values()) < 1:
        raise ValueError(f"no simultaneous Venus output and presentation: {delta}")
    if not any(first["end"] < t < last["start"] for t in events):
        raise ValueError("no text arrived between samples")
    return dict(backend=first["backend"], completion_tokens=tokens,
                first_text_ms=round(1000 * (events[0] - started), 1),
                reply_s=round(events[-1] - started, 3), samples=len(active),
                interval_s=round(last["end"] - first["start"], 3), **delta)


def run(client, limit):
    samples = [sample(client)]
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(stream, client, limit)
        while not future.done():
            time.sleep(0.15)
            samples.append(sample(client))
        return measure(samples, *future.result())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--tokens", type=int, default=256)
    args = parser.parse_args()
    connection = CranosClient(args.host, args.port)
    try:
        print(json.dumps(run(connection, args.tokens)))
    finally:
        connection.close()
