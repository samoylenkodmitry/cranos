#!/usr/bin/env python3
"""Compare the desktop of the GPU compositor with the CPU compositor on a running CranOS.

The machine needs an NVIDIA card. The two windows of the test lie above each other and reach under
the dock. Set CRANOS_TOKEN when the machine uses a token.
"""
import argparse
from pathlib import Path
import time

from cranos_ctl import CranosClient
from test_rust_app import Desktop

SETTLE = 1.5


def pixels(bmp):
    """Return the size and the BGR rows of a screenshot, from top to bottom."""
    start, width, height = (int.from_bytes(bmp[at:at + 4], "little", signed=True) for at in (10, 18, 22))
    stride = (width * 3 + 3) // 4 * 4
    rows = [bmp[start + y * stride:start + y * stride + width * 3] for y in range(abs(height))]
    return width, rows[::-1] if height > 0 else rows


def differences(cpu, gpu, skip, limit):
    """Return the largest difference, the number of pixels above `limit` and the box around them."""
    width, a = pixels(cpu)
    other, b = pixels(gpu)
    assert (width, len(a)) == (other, len(b)), "the screenshots have two sizes"
    worst, count, box = 0, 0, None
    for y, (left, right) in enumerate(zip(a, b)):
        if left == right:
            continue
        for at in [i for i in range(width * 3) if left[i] != right[i]]:
            x = at // 3
            if any(x0 <= x < x1 and y0 <= y < y1 for x0, y0, x1, y1 in skip):
                continue
            step = abs(left[at] - right[at])
            worst = max(worst, step)
            if step > limit:
                count += 1
                x0, y0, x1, y1 = box or (x, y, x, y)
                box = min(x0, x), min(y0, y), max(x1, x), max(y1, y)
    return worst, count, box


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=3, help="allowed difference of one color value")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    d = Desktop(CranosClient(args.host, args.port), args.capture)
    assert d.get("/gpu/compositor")["gpu_attached"], "no GPU is attached"

    def backend(name):
        d.post(f"/gpu/compositor?backend={name}", {})
        time.sleep(SETTLE)

    def move(x, y, action="move"):
        d.post("/input", dict(type="mouse", action=action, x=round(x), y=round(y)))

    def compare(label):
        shots = {}
        for name in ("cpu", "gpu"):
            backend(name)
            shots[name] = d.screen(f"{label}-{name}")
        # The pointer has its own plane. The clock can change between the two pictures.
        width = pixels(shots["cpu"])[0]
        worst, count, box = differences(shots["cpu"], shots["gpu"],
                                        [(width - 700, 0, width, 30), (0, 296, 40, 340)], args.limit)
        print(f"{label}: largest difference {worst}, {count} color values above {args.limit}, area {box}",
              flush=True)
        return count

    failed = 0
    try:
        for app, place in (("files", dict(x=120, y=120, w=900, h=600)),
                           ("terminal", dict(x=420, y=300, w=760, h=460))):
            d.post("/desktop", dict(action="open", app=app, **place))
        move(4, 300)
        time.sleep(SETTLE)
        failed += compare("two-windows")
        grip = d.center(d.control(tag="window:title", window="Terminal"))
        backend("gpu")
        before = d.get("/gpu/compositor")
        move(*grip, "down")
        for step in range(1, 61):
            move(grip[0] + 4 * step, grip[1] + 6 * step)
            time.sleep(0.03)
        move(grip[0] + 240, grip[1] + 360, "up")
        time.sleep(0.5)
        after = d.get("/gpu/compositor")
        frames = after["gpu_frames"] - before["gpu_frames"]
        # The desktop measures its GPU frames from the start on. The move has no times of its own.
        print(f"window move: {frames} GPU frames, {after['uploads'] - before['uploads']} uploads; "
              f"all {after['gpu_frames']} GPU frames since the start: mean {after['gpu_avg_us']} us, "
              f"p99 {after['gpu_p99_us']} us", flush=True)
        assert after["backend"] == "gpu_textured_quad" and frames, after
        move(4, 300)
        failed += compare("window-under-the-dock")
    finally:
        backend("gpu")
        for app in ("terminal", "files"):
            d.post("/desktop", dict(action="close", app=app))
    assert not failed, "the GPU picture differs from the CPU picture"
    print("PASS the GPU desktop has the shadows and the dock of the CPU desktop")


if __name__ == "__main__":
    main()
