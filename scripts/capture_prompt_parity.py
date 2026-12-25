#!/usr/bin/env python3
"""Compare fresh greedy replies on CPU and shared GPU beside moving Venus windows.

Use an idle physical test desktop with no active model. Supply a model index
from /models and temporary V2 surface IDs from /vm/window. The probe starts
new conversations. Only --trace keeps reply text, token IDs and driver logs.
The before and after readings bracket each request. The kernel reports its
worker pool once per model on the first expert cache miss.
"""
import argparse
from contextlib import contextmanager, nullcontext
from itertools import zip_longest
import json
import os
import re
import time

from capture_model_switch import get, post, progress, require_idle, service_status
from capture_shared_gpu import venus_windows
from cranos_ctl import CranosClient


PROMPTS = (
    "What is 7 plus 8? Give just the number.",
    "Name three colors.",
    "Write the integers from 11 to 25 in ascending order, separated by commas. No other text.",
)
DONE = re.compile(r"\[llm\] Done: (\d+) tok \| ctx=(\d+) \| TTFT=(\d+)ms .*?"
                  r"gpu=(true|false) \| (\w+)=(\d+)/(\d+)")


def difference(a, b):
    return next((i for i, (x, y) in enumerate(zip_longest(a, b)) if x != y), None)


def completion(data):
    choice, = data["choices"]
    ids = choice.get("token_ids")
    text = choice["message"]["content"]
    if (not isinstance(ids, list) or not ids or len(ids) != data["usage"]["completion_tokens"]
            or any(type(i) is not int or i < 0 for i in ids) or not isinstance(text, str) or not text):
        raise ValueError("expected text and one ID per generated token")
    return ids, text


def new_logs(previous, current):
    # The kernel returns the tail of a ring. Never attribute an old Done line
    # to a prompt if the two reads no longer overlap.
    current = current.lstrip("\ufffd")
    offset = 0
    while not current.startswith(previous[offset:]):
        offset = previous.find(current[:64], offset + 1)
        if offset < 0 or len(previous) - offset < 64:
            raise ValueError("kernel log rolled past the prompt start")
    return current[len(previous) - offset:]


def driver_lines(log):
    return [line for line in log.splitlines()
            if line.startswith(("[nvgpu-qwen4]", "[nvgpu-dflash2]", "[q4-cache]"))]


def worker_pool(lines):
    # Older kernels report only the requested and actual counts plus the miss size.
    fields = {"requested", "actual", "phys", "unreserved", "reserved_mask",
              "cpu_c", "cpu_mhz", "b_tok", "miss_cnt"}
    for line in lines:
        if line.startswith("[nvgpu-qwen4] cpu miss worker pool:"):
            pairs = re.findall(r"\b(\w+)=(0x[0-9a-fA-F]+|[0-9]+)(?=\s|$)", line)
            sample = {name: int(value, 16 if value.startswith("0x") else 10)
                      for name, value in pairs if name in fields}
            if "requested" in sample and "actual" in sample:
                return sample
    return None


def diagnostics(previous, current, count, gpu):
    new = new_logs(previous, current)
    matches = DONE.findall(new)
    if len(matches) != 1:
        raise ValueError("expected one new completion in the kernel log")
    n, ctx, ttft, active, engine, accepted, drafted = matches[0]
    if int(n) != count or (active == "true") != gpu:
        raise ValueError("kernel and chat response disagree on execution")
    lines = driver_lines(new)
    lines.append(new[new.index("[llm] Done:"):].splitlines()[0])
    return dict(ctx=int(ctx), ttft_ms=int(ttft), engine=engine, worker_pool=worker_pool(lines),
                accepted=int(accepted), drafted=int(drafted)), lines


def flags(config):
    return {k: config[k] for k in ("dflash", "mtp")}


def configure(client, values):
    require_idle(client)
    status, body = client.post_json("/gpu/config", values, timeout=10)
    if status != 200 or flags(json.loads(body)) != values:
        raise ValueError("draft settings were not applied")


def same_model(health, name, ready):
    return (not health["loading"] and health["model"] == name
            and health["milestones"]["model_ready_ms"] == ready)


@contextmanager
def model(client, index, gpu):
    require_idle(client)
    body = dict(index=str(index), backend="gpu" if gpu else "cpu", fallback="fail", open_chat=False)
    loaded = post(client, "/models/load", body, timeout=255)
    if loaded["index"] != index:
        raise ValueError("wrong model index")
    name = loaded["model"]
    ready = get(client, "/health")["milestones"]["model_ready_ms"]
    if ready is None:
        raise ValueError("no model activation timestamp")
    try:
        yield name, ready
    finally:
        if not same_model(get(client, "/health"), name, ready):
            raise ValueError("the probe no longer owns this model")
        # A failed window sample must not leave the probe's model loaded.
        post(client, "/models/unload", {})
        deadline = time.monotonic() + 45
        while service_status(client)["card_open"]:
            if time.monotonic() > deadline:
                raise TimeoutError("compute channel did not close")
            time.sleep(0.1)
        require_idle(client)


def snapshot(client, surfaces, identity, gpu):
    health = get(client, "/health")
    info = health["inference"] or {}
    expected = ("gpu", "hybrid") if gpu else ("cpu",)
    service = service_status(client)
    if (not same_model(health, *identity) or info.get("backend") not in expected
            or health["gpu_llm"] != gpu or (gpu and (info.get("fallback_reason") or not service["card_open"]))):
        raise ValueError("model or compute backend changed")
    windows = venus_windows(client, service, surfaces)
    counters = {k: service[k] for k in ("active_spans", "pending_unmaps", "card_open", "card_lost")}
    telemetry = service.get("gpu_telemetry") or {}
    counters.update({k: telemetry.get(k) for k in ("vram_used_mib", "age_ms")})
    return windows, dict(backend=info["backend"], gpu_c=health.get("gpu_c"),
                         cpu_c=health.get("cpu_c"), cpu_mhz=health.get("cpu_mhz"),
                         gpu_cooling=info.get("gpu_cooling"), **counters)


def measure(client, surfaces, identity, gpu, prompt, owners, config):
    start, state = snapshot(client, surfaces, identity, gpu)
    if [p["identity"] for p in start] != owners:
        raise ValueError("window or graphics client changed between prompts")
    body = dict(messages=[dict(role="user", content=prompt)], max_tokens=48, clear=True,
                stream=False, return_token_ids=True, greedy=True, enable_thinking=False)
    previous = client.get("/logs", timeout=6)[0].decode(errors="replace")
    get(client, "/desktop/pause")
    t = time.monotonic()
    status, data = client.post_json("/v1/chat/completions", body, timeout=180)
    elapsed = round((time.monotonic() - t) * 1000, 2)
    pause = get(client, "/desktop/pause")
    if status != 200:
        raise RuntimeError(f"completion failed (HTTP {status})")
    ids, text = completion(json.loads(data))
    end, final = snapshot(client, surfaces, identity, gpu)
    current = client.get("/logs", timeout=6)[0].decode(errors="replace")
    metrics, lines = diagnostics(previous, current, len(ids), gpu)
    cfg = get(client, "/gpu/config")
    if flags(cfg) != config:
        raise ValueError("draft settings changed during the prompt")
    report = dict(wall_ms=elapsed, longest_us=pause["longest_us"], disk_us=pause["disk_us"],
                  windows=progress(start, end), before=state, after=final,
                  completion_tokens=len(ids), cache=cfg["status"], **config, **metrics)
    return report, dict(ids=ids, text=text, logs=lines)


def capture(client, index, surfaces, source=None, interlude=None, trace=None, emit=print):
    require_idle(client)
    available = {row["index"] for row in get(client, "/models")["models"]}
    if not surfaces or any(i not in available for i in (index, source, interlude) if i is not None):
        raise ValueError("choose a moving surface and valid model indices")
    baseline = venus_windows(client, service_status(client), surfaces)
    owners = [p["identity"] for p in baseline]
    original = flags(get(client, "/gpu/config"))
    cpu, draft = {}, {}
    passed = True

    def run(label, selected, gpu, config, compare):
        nonlocal passed
        if trace:
            before = client.get("/logs", timeout=6)[0].decode(errors="replace")
        with model(client, selected, gpu) as identity:
            if trace:
                after = client.get("/logs", timeout=6)[0].decode(errors="replace")
                setup = driver_lines(new_logs(before, after))
            for n, prompt in enumerate(PROMPTS if compare else PROMPTS[:1]):
                row, raw = measure(client, surfaces, identity, gpu, prompt, owners, config)
                row.update(case=label, index=selected, prompt=n + 1)
                if label == "cpu":
                    cpu[n] = raw
                elif compare:
                    row["first_cpu_mismatch"] = difference(cpu[n]["ids"], raw["ids"])
                    row["cpu_text_matches"] = cpu[n]["text"] == raw["text"]
                    passed &= row["first_cpu_mismatch"] is None and row["cpu_text_matches"]
                    if config["dflash"]:
                        draft[n] = raw["ids"]
                    else:
                        row["first_draft_mismatch"] = difference(draft[n], raw["ids"])
                passed &= row["longest_us"] < 150_000
                if trace:
                    if n == 0:
                        raw["load_logs"] = setup
                    print(json.dumps(row | raw), file=trace, flush=True)
                emit(json.dumps(row), flush=True)

    run("cpu", index, False, original, True)
    try:
        for enabled in (True, False):
            cfg = dict(dflash=enabled, mtp=enabled)
            configure(client, cfg)
            if source is not None:
                run("prior", source, True, cfg, False)
            if interlude is not None:
                run("interlude", interlude, False, cfg, False)
            run("gpu", index, True, cfg, True)
    finally:
        if flags(get(client, "/gpu/config")) != original:
            configure(client, original)
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("index", type=int)
    parser.add_argument("--surface", type=int, action="append", required=True)
    parser.add_argument("--source", type=int, help="GPU model to run before each GPU comparison")
    parser.add_argument("--interlude", type=int, help="CPU model to run just before the target GPU model")
    parser.add_argument("--trace", help="New private JSONL file for full replies and driver diagnostics")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    client = CranosClient(args.host, args.port)
    try:
        with (open(args.trace, "x", opener=lambda path, mode: os.open(path, mode, 0o600))
              if args.trace else nullcontext()) as output:
            if not capture(client, args.index, args.surface, args.source, args.interlude, output):
                raise SystemExit("a reply differed or a desktop pause reached 150 ms")
    finally:
        client.close()
