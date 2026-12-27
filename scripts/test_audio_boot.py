#!/usr/bin/env python3
"""Record native application playback on an emulated Intel HDA device."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile
import time
import wave

from cranos_ctl import CranosClient
from make_data_volume import create
from make_usb_image import build_image
from test_rust_app import Desktop
from test_task_boot import probe


def exercise(port, capture, phase):
    d = Desktop(CranosClient("127.0.0.1", port), capture)

    def app(action, item=None):
        args = {"action": action}
        if item:
            args.update({key: item[key] for key in ("handle", "run", "surface")})
        result = d.post("/tool", {"name": "application", "args": args})["result"]
        assert not result.startswith("error:"), result
        return json.loads(result)

    def presented(run):
        end = time.monotonic() + 10
        while not app("metrics", run)["published"]:
            assert time.monotonic() < end, "no playback acknowledgement"

    def check_pixels(data, label, bgr, item, column):
        left, top, _, _ = d.view(item["surface"])
        x, y = left + column, top + 100
        off, _, width, height = struct.unpack_from("<IIii", data, 10)
        pitch = (width * 3 + 3) & ~3
        row = height - 1 - y if height > 0 else y
        start = off + row * pitch + x * 3
        assert data[start:start + 36] == bgr * 12, (label, x, data[start:start + 36].hex())

    def color(label, bgr, item):
        check_pixels(d.screen(label), label, bgr, item, 160)

    first, second, revoked = [a for a in app("list") if a["kind"] == "Process"]
    if phase == "denied":
        denied = app("open", revoked)
        presented(denied)
        color("denied", bytes.fromhex("0000ff"), denied)
        app("stop", denied)
        return
    run = app("open", first)
    # Only the first installation has a file grant. Its initial read can
    # finish after the second process has already requested playback.
    presented(run)
    if phase == "streams":
        time.sleep(0.4)
        other = app("open", second)
        presented(other)
        time.sleep(2.8)  # cross the 512 KiB DMA wrap and the first file save
        app("stop", other)
        time.sleep(0.6)
        app("stop", run)
        time.sleep(0.4)
        restored = app("open", first)
        presented(restored)
        time.sleep(0.5)
        app("stop", restored)
        time.sleep(0.4)
        # A failure of the recording needs the cause of each gap. The end of a stream counts too.
        for gap in d.get("/audio")["gaps"]:
            print(f"gap {json.dumps(gap)}", flush=True)
        return
    if phase == "unavailable":
        color("unavailable", bytes.fromhex("00ffff"), run)
    if phase == "cut":
        time.sleep(0.20)
        app("stop", run)
        time.sleep(1.35)
        return
    if phase == "busy":
        other = app("open", second)
        presented(other)
        data = d.screen("busy")
        # Use a strip unique to each window. Their titles and center overlap. The shadow of
        # the window in front starts 36 pixels to its left, at column 14 of the owner.
        check_pixels(data, "owner", bytes.fromhex("00ff00"), run, 2)
        check_pixels(data, "busy", bytes.fromhex("ff0000"), other, 220)
        app("stop", other)
        time.sleep(1.4)
    if phase == "change":
        color("note", bytes.fromhex("00ff00"), run)
        left, top, _, _ = d.view(run["surface"])
        d.click((left + 128, top + 53))
        time.sleep(0.5)
    if phase == "restart":
        color("restart", bytes.fromhex("00ff00"), run)
        time.sleep(1.4)
    app("stop", run)


def amplitude(samples, frequency):
    # Goertzel recurrence for one frequency in the captured PCM stream.
    a = b = 0.0
    coeff = 2 * math.cos(math.tau * frequency / 48000)
    for sample in samples:
        a, b = sample + coeff * a - b, a
    return math.sqrt(max(0, a * a + b * b - coeff * a * b)) / len(samples)


def inspect(path):
    # QEMU can leave both sizes unset when the harness sends SIGTERM.
    # Accept that one known header only and preserve the recorded samples.
    data = bytearray(path.read_bytes())
    if data[:12] == b"RIFF\0\0\0\0WAVE" and data[36:44] == b"data\0\0\0\0":
        assert data[12:20] == b"fmt \x10\0\0\0" and len(data) % 4 == 0
        struct.pack_into("<I", data, 4, len(data) - 8)
        struct.pack_into("<I", data, 40, len(data) - 44)
        path.write_bytes(data)
    with wave.open(str(path)) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (48000, 2, 2)
        raw = wav.readframes(wav.getnframes())
        left = [v[0] for v in struct.iter_unpack("<hh", raw)]
    active = [i for i, v in enumerate(left) if abs(v) > 10]
    if path.stem == "streams":
        assert active, "no stream audio"
        # Use 50 ms windows. Reject an interrupted first stream during disk
        # I/O or ring wrap. Check the actual stop and restart at the sink.
        levels = [tuple(amplitude(left[i:i + 2400], hz) for hz in (480, 960, 1200))
                  for i in range(active[0], len(left) - 2399, 2400)]
        mixed = [i for i, (a, b, _) in enumerate(levels) if min(a, b) > 1000]
        restored = [i for i, (_, _, c) in enumerate(levels) if c > 1000]
        assert len(mixed) >= 48 and len(restored) >= 6, (mixed, restored)
        assert all(a > 900 and b < 300 for a, b, _ in levels[:5]), levels[:5]
        weak = {i: levels[i][:2] for i in range(mixed[0] + 1, mixed[-1]) if min(levels[i][:2]) <= 900}
        assert not weak, f"level of 480 and 960 Hz in blocks of 50 ms after {active[0] / 48000:.2f} s: {weak}"
        solo = levels[mixed[-1]+2:mixed[-1]+8]
        assert len(solo) == 6 and all(a > 1000 and b < 200 for a, b, _ in solo), solo
        assert any(max(row) < 10 for row in levels[mixed[-1]:restored[0]])
        assert all(max(a, b) < 200 for a, b, _ in levels[restored[0]:restored[-1]])
        assert len(left) - active[-1] > 4800, "audible after exit"
        print(f"PASS mixed 480 and 960 Hz for {len(mixed)*50} ms, solo 480 Hz, silence, saved 1200 Hz")
        return
    if path.stem == "denied":
        assert not active, len(active)
        print("PASS denied installation produced no signal")
        return
    assert active, path.name
    signal = left[active[0]:active[-1] + 1]
    duration = len(signal) / 48000

    def verify(samples, hz):
        assert len(samples) == 6000, len(samples)
        peak = amplitude(samples, hz)
        noise = max(amplitude(samples, hz + delta) for delta in (-40, 40))
        assert peak > max(100, 3 * noise), (path.name, hz, peak, noise)
        if hz == 880:
            assert amplitude(samples, 440) < peak / 8, "original note still present"
        print(f"PASS {path.stem} {hz} Hz, amplitude {peak:.1f}, duration {duration:.3f} s")

    verify(signal[1000:7000], 880 if path.stem == "restart" else 440)
    if path.stem == "cut":
        # Waiting beyond the natural duration after Stop catches orphaned DMA.
        assert 0.15 < duration < 0.65, duration
    elif path.stem == "change":
        verify(signal[-8000:-2000], 880)
    else:
        assert 1.10 < duration < 1.35, duration


def run(args):
    if not os.access("/dev/kvm", os.R_OK | os.W_OK):
        raise RuntimeError("The cancellation test compares guest playback to host time and requires KVM")
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        data = tmp / "private.img"
        uid = create(data)
        manifest, cfg, policy = [tmp / name for name in ("APPS.TXT", "DATA.CFG", "AUDIO.CFG")]
        names = ["ONE.ELF", "TWO.ELF", "THREE.ELF"]
        manifest.write_text("".join(f"{name} Music\n" for name in names))
        digest = hashlib.sha256(args.app.read_bytes()).hexdigest()
        cfg.write_text(f"{uid}\n0 ONE.ELF {digest}\n")
        policy.write_text(f"ONE.ELF {digest}\nTWO.ELF {digest}\nTHREE.ELF {'0'*64}\n")
        files = [(p.name, str(p)) for p in (manifest, cfg, policy)]
        files += [(name, str(args.app)) for name in names]
        image = tmp / "esp.img"
        build_image(str(args.efi), str(image), None, extra_esp_files=files,
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        if args.stream:
            path = args.capture / "streams.wav"
            # The save takes about a second on this disk. The queue of a program holds 160 ms of sound.
            probe(tmp, image, model_disk=data, audio_capture=path, disk_bps=262144,
                  exercise=lambda port: exercise(port, args.capture, "streams"))
            inspect(path)
            return
        probe(tmp, image, model_disk=data,
              exercise=lambda port: exercise(port, args.capture, "unavailable"))
        print("PASS missing audio device")
        for phase in ("cut", "busy", "denied", "change", "restart"):
            path = args.capture / (phase + ".wav")
            probe(tmp, image, model_disk=data, audio_capture=path,
                  exercise=lambda port: exercise(port, args.capture, phase))
            inspect(path)
        print("PASS playback ownership, cancellation and restored pitch")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("efi", "app", "capture"):
        p.add_argument("--" + option, required=True, type=Path)
    p.add_argument("--stream", action="store_true", help="test the stream probe instead of MusicPlayer")
    args = p.parse_args()
    args.capture.mkdir(exist_ok=True)
    run(args)
