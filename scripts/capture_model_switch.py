#!/usr/bin/env python3
"""Check GPU model changes on a physical CranOS desktop.

Use an idle test machine with two models from GET /models. Start a moving
temporary Venus window for each --surface (session surface ID from /vm/window).
The probe starts fresh conversations. It leaves the windows open. Each result
covers a streamed answer and the subsequent unload, including deferred cleanup.
Each read of /desktop/pause resets the maximum. Give this probe exclusive use
of that counter. The reply limit is 150 ms. The unload limit is 50 ms.
"""
import argparse
import json
import time

from capture_shared_gpu import run, sample_windows, venus_windows
from cranos_ctl import CranosClient


def get(client, path):
    return json.loads(client.get(path, timeout=6)[0])


def post(client, path, body, timeout=15):
    status, data = client.post_json(path, body, timeout=timeout)
    if status != 200:
        raise RuntimeError(f"{path} failed (HTTP {status})")
    result = json.loads(data)
    if not result.get("ok"):
        raise RuntimeError(f"CranOS rejected {path}")
    return result


def service_status(client):
    service = get(client, "/gpu/service/status")
    if not service["alive"] or not service["ready"] or service["stopping"] or service["card_lost"]:
        raise ValueError("lost GPU service or compute channel")
    return service


def require_idle(client):
    health = get(client, "/health")
    if health["model"] or health["loading"] or health["gpu_llm"]:
        raise ValueError("the probe needs an unloaded model")


def progress(before, after):
    changes = []
    for a, b in zip(before, after, strict=True):
        if a["identity"] != b["identity"]:
            raise ValueError("a window or GPU client changed")
        delta = {key: b[key] - a[key] for key in ("commits", "retired")}
        if min(delta.values()) <= 0:
            raise ValueError("a window stopped presenting or retiring fences")
        changes.append(delta)
    return changes


def unload(client, surfaces, before, max_pause_us):
    # Each read resets the desktop's maximum. Measure past the HTTP response
    # until the compute channel closes, including the next desktop pass.
    get(client, "/desktop/pause")
    start = time.monotonic()
    if not post(client, "/models/unload", {})["unloaded"]:
        raise ValueError("model unload was rejected")
    ack_ms = round(1000 * (time.monotonic() - start), 1)
    while service_status(client)["card_open"]:
        if time.monotonic() - start > 45:
            raise TimeoutError("compute channel still open after unload")
        time.sleep(0.1)
    closed_ms = round(1000 * (time.monotonic() - start), 1)
    time.sleep(0.3)
    require_idle(client)
    service = service_status(client)
    if service["card_open"]:
        raise ValueError("compute channel reopened")
    after = venus_windows(client, service, surfaces)
    pause = get(client, "/desktop/pause")["longest_us"]
    if pause >= max_pause_us:
        raise ValueError(f"desktop paused for {pause} us during unload (ack {ack_ms} ms)")
    return dict(ack_ms=ack_ms, closed_ms=closed_ms, longest_us=pause,
                windows=progress(before, after)), after


def capture(client, indices, surfaces, tokens=128, max_pause_us=50_000, max_reply_pause_us=150_000):
    if not surfaces or len(set(indices)) < 2:
        raise ValueError("choose a moving V2 surface and two different models")
    require_idle(client)
    available = {row["index"] for row in get(client, "/models")["models"]}
    if not set(indices) <= available:
        raise ValueError("unknown model index")
    last = None
    for index in indices:
        require_idle(client)
        previous = venus_windows(client, service_status(client), surfaces)
        if last and [p["identity"] for p in previous] != [p["identity"] for p in last]:
            raise ValueError("a window or GPU client changed between models")
        body = dict(index=str(index), backend="gpu", fallback="fail", open_chat=False)
        loaded = post(client, "/models/load", body, timeout=255)
        if loaded["index"] != index:
            raise ValueError("unexpected model index")
        try:
            start = sample_windows(client, surfaces)
            if any(p["model"] != loaded["model"] for p in start):
                raise ValueError("unexpected active model")
            during_load = progress(previous, start)
            get(client, "/desktop/pause")
            answer = run(client, tokens, surfaces)
            reply_pause = get(client, "/desktop/pause")
            # A successful upload can still fault on the first prompt.
            end = sample_windows(client, surfaces)
            if any(p["model"] != loaded["model"] for p in end):
                raise ValueError("the model changed during the reply")
            progress(start, end)
        except Exception:
            # Never remove a replacement model after a failed observation.
            health = get(client, "/health")
            if not health["loading"] and health["model"] == loaded["model"]:
                post(client, "/models/unload", {})
            raise
        release, last = unload(client, surfaces, end, max_pause_us)
        if reply_pause["longest_us"] >= max_reply_pause_us:
            raise ValueError(f"desktop paused for {reply_pause['longest_us']} us during reply "
                             f"(model {index}, unload {release['longest_us']} us)")
        yield dict(index=index, load=during_load, reply=answer, reply_pause=reply_pause, unload=release)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("indices", type=int, nargs="+")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--surface", type=int, action="append", required=True)
    parser.add_argument("--tokens", type=int, default=128)
    args = parser.parse_args()
    connection = CranosClient(args.host, args.port)
    try:
        for row in capture(connection, args.indices, args.surface, args.tokens):
            print(json.dumps(row), flush=True)
    finally:
        connection.close()
