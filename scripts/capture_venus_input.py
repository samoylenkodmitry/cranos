#!/usr/bin/env python3
"""Measure real key delivery to a dedicated gpubusy guest under CranOS."""
import argparse
import json
import math
from pathlib import Path
import struct
import time

from cranos_ctl import CranosClient


CYAN = bytes.fromhex("ffff00")  # 24-bit BGR
MAGENTA = bytes.fromhex("ff00ff")


def colour(bmp):
    # Raw byte searches confuse cyan with a one-byte shift of magenta.
    offset, header, width, height, planes, bits, compression = struct.unpack_from("<IIiiHHI", bmp, 10)
    pitch = (3 * width + 3) & ~3
    if (bmp[:2] != b"BM" or header < 40 or offset < 14 + header or width <= 0 or
            not height or planes != 1 or bits != 24 or compression or
            len(bmp) < offset + abs(height) * pitch):
        raise ValueError("expected uncompressed 24-bit desktop bitmap")
    a = b = 0
    for row in range(abs(height)):
        start = offset + row * pitch
        pixels = bmp[start:start + width * 3]
        for blue, green, red in zip(pixels[::3], pixels[1::3], pixels[2::3]):
            if blue == 255:
                a += green == 255 and red == 0
                b += green == 0 and red == 255
    if a > 5000 and b < 100:
        return 0
    if b > 5000 and a < 100:
        return 1
    return None


def sessions(window, count):
    entries = window.get("sessions", [])
    if (len(entries) != count or not window["active"] or window["saved"] or window["menu"]
            or not window["focused"] or window["web"] is not None or
            [s["focused"] for s in entries] != [False] * (count - 1) + [True]):
        raise ValueError("expected focused temporary guest and no menu or network")
    ids = [(s["instance"], s["surface_id"]) for s in entries]
    if (len(set(i for i, _ in ids)) != count or len(set(s for _, s in ids)) != count
            or ids[-1] != (window["instance"], window["surface_id"])):
        raise ValueError("guest identity mismatch")
    return ids


def sample(before, after, count, upper_us):
    if sessions(before, count) != sessions(after, count):
        raise ValueError("focus or guest changed during input")
    frames = [b["frames"] - a["frames"] for a, b in zip(before["sessions"], after["sessions"])]
    if min(frames) < 0 or not frames[-1] or after["presented"] <= before["presented"]:
        raise ValueError("frame reset or no new presentation")
    if (after["input_frames"] != before["input_frames"] + 1 or
            after["consumed"] <= before["consumed"] or after["queued"] or
            after["dropped"] != before["dropped"] or after["rejected"] != before["rejected"]):
        raise ValueError("missing, lost or competing input")
    first = after["input_to_present_us"]
    if not 0 < first <= upper_us:
        raise ValueError("inconsistent input timing")
    return dict(first_present_us=first, colour_upper_us=upper_us, frames=frames)


def summarize(samples):
    if not samples:
        raise ValueError("empty trace")
    # A single key can return faster than a peer frame. Demand progress
    # from both workloads in every pair of adjacent observations.
    for a, b in zip(samples, samples[1:]):
        if any(x + y == 0 for x, y in zip(a["frames"], b["frames"])):
            raise ValueError("background guest stalled during input")
    result = {}
    for metric in ("first_present_us", "colour_upper_us"):
        series = sorted(s[metric] for s in samples)
        result[metric] = {f"p{p}": series[math.ceil(p * len(series) / 100) - 1]
                          for p in (50, 95, 100)}
    return result


def measure(client, count, keys, path):
    if count not in (1, 2) or not 2 <= keys <= 100:
        raise ValueError("use one or two guests and 2 to 100 keys")

    def status():
        return json.loads(client.get("/vm/window", timeout=5)[0])

    def service():
        gpu = json.loads(client.get("/gpu/service/status", timeout=5)[0])
        if not gpu["ready"] or not gpu["alive"] or gpu["clients"] != count:
            raise ValueError("expected one Venus client per active guest")

    def screen():
        return client.get("/screen.bmp?scale=4", timeout=5)[0]

    path.mkdir(mode=0o700)
    service()
    anchor = status()
    ids = sessions(anchor, count)
    initial = screen()
    state = colour(initial)
    if state is None:
        raise ValueError("busy canvas missing")
    (path / "initial.bmp").write_bytes(initial)
    time.sleep(2)
    before = status()
    if sessions(before, count) != ids or any(
            b["frames"] < a["frames"] + 2 for a, b in zip(anchor["sessions"], before["sessions"])):
        raise ValueError("each guest must be rendering before the first key")
    samples = []
    for i in range(keys):
        if sessions(before, count) != ids or before["queued"] or colour(screen()) != state:
            raise ValueError("guest changed before input")
        start = time.monotonic_ns()
        code, _ = client.post_json("/input", dict(type="text", text="x"), timeout=5)
        if code != 200:
            raise RuntimeError(f"input rejected ({code})")
        while True:
            bmp = screen()
            elapsed = (time.monotonic_ns() - start) // 1000
            if elapsed > 5_000_000:
                raise TimeoutError("no colour response within five seconds")
            if colour(bmp) == 1 - state:
                break
        state = 1 - state
        after = status()
        item = sample(before, after, count, elapsed)
        print(i, item, flush=True)
        samples.append(item)
        (path / f"key-{i:02d}.bmp").write_bytes(bmp)
        before = after
    service()
    result = dict(sessions=ids, samples=samples, summary=summarize(samples))
    (path / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    return result["summary"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("capture", type=Path)
    parser.add_argument("--guests", type=int, choices=[1, 2], default=2)
    parser.add_argument("--keys", type=int, default=20)
    args = parser.parse_args()
    print(measure(CranosClient(args.host), args.guests, args.keys, args.capture))
