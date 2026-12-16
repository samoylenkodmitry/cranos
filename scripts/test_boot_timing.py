#!/usr/bin/env python3
"""Check boot milestones against the rendered launcher and a native process."""
import argparse
import json
from math import ceil
import os
from pathlib import Path
from statistics import median
import struct
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_rust_app import Desktop
from test_task_boot import probe

PHASES = ("entry cpu memory smp barriers ps2 i2c pci usb nvme esp sandbox catalog "
          "diagnostics ui ui_tests frame dispatch sata volumes discovery audio network archives ready").split()


def record(text, name):
    lines = [s for s in text.splitlines() if s.startswith(f"[{name}] ")]
    assert len(lines) == 1, (name, lines)
    return dict(pair.split("=", 1) for pair in lines[0].split()[1:])


def launcher_pixels(bmp):
    # Below the title bar and away from the pointer. The launcher covers
    # this part of the wallpaper in the initial model-free desktop.
    offset, _, width, height = struct.unpack_from("<IIii", bmp, 10)
    pitch = (width * 3 + 3) & ~3
    rows = []
    for y in range(72, 232, 2):
        start = offset + (height - 1 - y if height > 0 else y) * pitch + 32 * 3
        rows.append(bmp[start:start + 240 * 3])
    return b"".join(rows)


def check(port, log):
    d = Desktop(CranosClient("127.0.0.1", port), None)
    initial = launcher_pixels(d.screen("desktop"))
    text = log.read_text(errors="replace")
    assert "[sandbox] exchange verified owner=exclusive fault=discarded pages=clean" in text
    assert "[sandbox] Ring-3 W^X hardware isolation verified" not in text
    assert "[selftest]" not in text
    boot = record(text, "BOOT_US")
    assert boot["clock"] in ("pit", "crystal", "base_mhz"), boot
    assert int(boot["loader"]) > 0 and int(boot["hz"]) > 0
    times = [int(boot[key]) for key in PHASES]
    assert sorted(times) == times and times[-1] > 0, boot
    assert "[BOOT_INPUT_US]" not in text
    d.click((40, 18))
    opened = launcher_pixels(d.screen("open"))
    assert sum(a != b for a, b in zip(initial, opened)) > len(initial) // 2
    assert '"__launcher"@(' in log.read_text(errors="replace")
    d.click((40, 18))
    closed = launcher_pixels(d.screen("closed"))
    assert closed == initial
    reply = record(log.read_text(errors="replace"), "BOOT_INPUT_US")
    assert 0 < int(reply["dispatch_to_frame"]) <= int(reply["max_dispatch_gap"])

    def app(action, item=None):
        args = {"action": action}
        if item:
            args.update({k: item[k] for k in ("handle", "run", "surface")})
        return json.loads(d.post("/tool", {"name": "application", "args": args})["result"])

    item, = [a for a in app("list") if a["kind"] == "Process"]
    active = app("open", item)
    deadline = time.monotonic() + 30
    while True:
        m = app("metrics", active)
        if m["presented"]:
            break
        assert m["open_to_frame_ns"] is None and time.monotonic() < deadline, m
        time.sleep(0.02)
    assert m["open_to_frame_ns"] >= m["load_ns"] > 0, m
    assert app("metrics", active)["open_to_frame_ns"] == m["open_to_frame_ns"]
    app("stop", active)
    sample = {key: int(boot[key]) for key in ("loader", "frame", "dispatch")}
    sample.update({k: int(v) for k, v in reply.items()})
    sample["open_to_frame"] = m["open_to_frame_ns"] // 1000
    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, required=True)
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    samples = []
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        manifest = tmp / "APPS.TXT"
        manifest.write_text("PACE.ELF Frames\n")
        image = tmp / "boot.img"
        for _ in range(args.runs):
            build_image(str(args.efi), str(image), None,
                        extra_esp_files=[("APPS.TXT", str(manifest)), ("PACE.ELF", str(args.app))],
                        net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
            samples.append(probe(tmp, image, virtual_clock=True,
                                 exercise=lambda port: check(port, tmp / "serial.log")))
    clock = "KVM" if os.access("/dev/kvm", os.R_OK | os.W_OK) else "TCG virtual clock"
    print(f"PASS {len(samples)} fresh QEMU boots ({clock}), times in microseconds")
    for key in samples[0]:
        values = sorted(s[key] for s in samples)
        print(key, "median", median(values), "p95", values[ceil(len(values) * .95) - 1])


if __name__ == "__main__":
    main()
