#!/usr/bin/env python3
"""Measure moving Venus windows during one streamed reply on a physical CranOS test machine.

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
    return sample_windows(client, ())[0]


def sample_windows(client, surfaces):
    """Use the same time interval for all windows so their progress overlaps the same text."""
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
    points = venus_windows(client, service, surfaces)
    end = time.monotonic()
    return [dict(start=start, end=end, backend=backend, model=health["model"],
                 gpu_cooling=inference.get("gpu_cooling"), **p) for p in points]


def venus_windows(client, service, surfaces):
    """Read presentation counters even when the model's compute channel is closed."""
    window = json.loads(client.get("/vm/window", timeout=5)[0])
    if not window["active"]:
        raise ValueError("start a Venus window")

    if surfaces:
        if len(set(surfaces)) != len(surfaces):
            raise ValueError("choose distinct session surfaces")
        managed = json.loads(client.get("/desktop", timeout=5)[0])["managed_windows"]
        points = []
        for surface in surfaces:
            session, = [s for s in window["sessions"] if s["surface_id"] == surface]
            owners = [(w["host_id"], w["launch_id"]) for w in managed
                      if w["session_surface"] == surface and not w["hidden_by_recovery"]]
            points.append(window_counters(service, window, session, owners))
        generations = {p["identity"][2] for p in points}
        hosts = {p["identity"][3] for p in points}
        if len(generations) != len(points) or len(hosts) != len(points):
            raise ValueError("each surface needs a separate window and graphics client")
    else:
        points = [window_counters(service, window, window, None)]

    return points


def window_counters(service, window, session, owners):
    if session["saved"]:
        raise ValueError("use a temporary session for the probe")
    identity = session["instance"], session["surface_id"]
    matches = [row for row in service["display_clients"]
               if (row["instance"], row["surface_id"]) == identity]
    if len(matches) != 1:
        raise ValueError("the window needs its own Venus client")
    display = matches[0]
    identity += (display["generation"],)
    if window.get("v2_windows"):
        # has_frame clears when the desktop takes the pending frame.
        visible = [w for w in window["v2_windows"] if not w["minimized"]
                   and w["picture_w"] > 0 and w["picture_h"] > 0 and w["commit_seq"] > 0]
        if owners is None:
            if len(window["sessions"]) != 1:
                raise ValueError("select --surface when multiple sessions are open")
            visible = [w for w in visible if w["focused"]]
        else:
            visible = [w for w in visible if (w["host_id"], w["launch_id"]) in owners]
        if len(visible) != 1:
            raise ValueError("each selected session needs one visible V2 window")
        identity += (visible[0]["host_id"], visible[0]["launch_id"])
        fence, = [f for f in service["fence_clients"] if f["generation"] == display["generation"]]
        return dict(identity=identity, commits=visible[0]["commit_seq"], retired=fence["retired"])
    if owners is not None or not window["focused"]:
        raise ValueError("select V2 surfaces or focus a single Venus window")
    return dict(identity=identity, frames=window["frames"], presented=window["presented"],
                copies=display["copies"], imports=window["venus_imports"])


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
    # Never include a gap in telemetry or a counter jump across a change of state.
    # Each release is inside the reply, so another text chunk follows it.
    if any(isinstance(s.get("gpu_cooling"), bool) for s in active):
        hot = [s.get("gpu_cooling") is True for s in active]
        pairs = [(a, b) for a, b in zip(active, active[1:]) if a.get("gpu_cooling") is True]
        during = {k: sum(b[k] - a[k] for a, b in pairs if b.get("gpu_cooling") is True)
                  for k in keys}
        delta["cooling"] = dict(samples=sum(hot),
                                resumes=sum(b.get("gpu_cooling") is False for _, b in pairs),
                                **during)
    return dict(backend=first["backend"], completion_tokens=tokens,
                first_text_ms=round(1000 * (events[0] - started), 1),
                reply_s=round(events[-1] - started, 3), samples=len(active),
                interval_s=round(last["end"] - first["start"], 3), **delta)


def run(client, limit, surfaces=()):
    samples = [sample_windows(client, surfaces)]
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(stream, client, limit)
        while not future.done():
            time.sleep(0.15)
            samples.append(sample_windows(client, surfaces))
        reply = future.result()
    reports = [measure(series, *reply) for series in zip(*samples, strict=True)]
    if not surfaces:
        return reports[0]
    return dict(zip(surfaces, reports, strict=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--surface", action="append", type=int, default=[],
                        help="V2 session surface ID from /vm/window. Repeat for concurrent windows.")
    args = parser.parse_args()
    connection = CranosClient(args.host, args.port)
    try:
        print(json.dumps(run(connection, args.tokens, args.surface)))
    finally:
        connection.close()
