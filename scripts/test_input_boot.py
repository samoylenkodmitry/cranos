#!/usr/bin/env python3
"""Edit two native text fields and resize one process window."""
import argparse
import json
from pathlib import Path
import struct
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_rust_app import Desktop
from test_task_boot import probe


def field(bmp, view):
    off, _, width, height = struct.unpack_from("<IIii", bmp, 10)
    pitch = (width * 3 + 3) & ~3
    x, y = view[0] + 16, view[1] + 12
    rows = []
    for row in range(y, y + 36):
        pos = off + (height - 1 - row if height > 0 else row) * pitch + x * 3
        rows.append(bmp[pos:pos + 3 * 150])
    # Compare the ink of the glyphs. The pointer and blinking caret can
    # change independently of the document.
    data = b"".join(rows)
    return {(i // 3 % 150, i // (150 * 3)) for i in range(0, len(data), 3)
            if min(data[i:i + 3]) > 155}


def check(port, capture):
    d = Desktop(CranosClient("127.0.0.1", port), capture)

    def app(action, item=None):
        args = {"action": action}
        if item:
            args.update({key: item[key] for key in ("handle", "run", "surface")})
        result = d.post("/tool", {"name": "application", "args": args})["result"]
        assert not result.startswith("error:"), result
        return json.loads(result)

    def settled(item):
        end = time.monotonic() + 20
        time.sleep(0.12)
        while time.monotonic() < end:
            stats = app("metrics", item)
            if stats["published"] and not stats["pending"]:
                print("metrics", stats, flush=True)
                return stats
            time.sleep(0.02)
        raise AssertionError(stats)

    def inside(item, x, y):
        left, top, _, _ = d.view(item["surface"])
        return left + x, top + y

    def capture_field(item, label):
        d.post("/input", dict(type="mouse", action="move", x=20, y=20))
        settled(item)
        return field(d.screen(label), d.view(item["surface"]))

    def edit(item, label, payload):
        d.post("/input", payload)
        return capture_field(item, label)

    first, second = [a for a in app("list") if a["kind"] == "Process"]
    assert first["name"] == second["name"]
    a = app("open", first)
    settled(a)
    d.click(inside(a, 75, 38))
    empty = capture_field(a, "empty")
    typed = edit(a, "typed", dict(type="text", text="AbЖ"))
    assert len(typed - empty) > 300
    assert len([x for x, _ in typed if x > 36]) > 120, "missing multibyte character"
    changed = edit(a, "extra", dict(type="text", text="W"))
    restored = edit(a, "backspace", dict(type="key", code="Backspace"))
    assert len(changed - typed) > 130
    assert len(typed ^ restored) < 65
    print("PASS text and Backspace", len(typed), len(changed), len(restored), flush=True)

    b = app("open", second)
    settled(b)
    d.click(inside(b, 76, 35))
    settled(b)
    other = edit(b, "other", dict(type="text", text="XY"))
    app("stop", b)
    d.click(inside(a, 193, 38))
    back = capture_field(a, "original")
    assert len(other) > 120 and len(other ^ typed) > 150
    assert len(typed ^ back) < 65, "keyboard input reached the wrong process"
    print("PASS same-title focus isolation", flush=True)
    before = settled(a)
    left, top, width, height = d.view(a["surface"])
    grip = left + width - 8, top + height - 8
    for action, dx, dy in [("down", 0, 0), ("move", 50, 30), ("move", 113, 66), ("up", 113, 66)]:
        x, y = grip[0] + dx, grip[1] + dy
        d.post("/input", dict(type="mouse", action=action, x=x, y=y))
        time.sleep(0.15)
    after = settled(a)
    enlarged = capture_field(a, "enlarged")
    assert after["width"] > before["width"] + 80 and after["height"] > before["height"] + 40
    assert len(back ^ enlarged) < 65, "resize lost the field contents"
    hidden = app("close", a)
    d.post("/input", dict(type="text", text="Z"))
    reopened = app("open", hidden)
    assert reopened["run"] == a["run"] and reopened["surface"] != a["surface"]
    final = settled(reopened)
    assert (final["width"], final["height"]) == (after["width"], after["height"])
    assert len(enlarged ^ capture_field(reopened, "reopened")) < 65
    app("stop", reopened)
    print("PASS resize and view recreation", before["width"], before["height"],
          after["width"], after["height"], flush=True)


def run(args):
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        image = tmp / "esp.img"
        manifest = tmp / "APPS.TXT"
        manifest.write_text("A.ELF Input\nB.ELF Input\n")
        files = [("APPS.TXT", str(manifest)), ("A.ELF", str(args.app)), ("B.ELF", str(args.app))]
        build_image(str(args.efi), str(image), None, extra_esp_files=files,
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        probe(tmp, image, virtual_clock=True, exercise=lambda port: check(port, args.capture))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("efi", "app", "capture"):
        p.add_argument("--" + option, required=True, type=Path)
    args = p.parse_args()
    args.capture.mkdir(exist_ok=True)
    run(args)
