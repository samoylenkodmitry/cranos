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


def exercise(port, capture, phase, audio_path=None):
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

    def wait_for(what, ready, seconds=10):
        end = time.monotonic() + seconds
        while not ready():
            assert time.monotonic() < end, (what, d.get("/audio/status"))
            time.sleep(0.05)

    def wav_frames():
        assert audio_path is not None
        return max(0, audio_path.stat().st_size - 44) // 4

    def wav_tail(frames=12000):
        assert audio_path is not None
        with audio_path.open("rb") as f:
            total = max(0, audio_path.stat().st_size - 44) // 4
            take = min(total, frames)
            f.seek(44 + 4 * (total - take))
            raw = f.read(4 * take)
        return [v[0] for v in struct.iter_unpack("<hh", raw)]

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
        wait_for("idle after streams", lambda: d.get("/audio/status")["output"] == "idle", 5)
        st = d.get("/audio/status")
        assert st["active_sources"] == 0 and st["active_streams"] == [], st
        assert st["out_peak_pct"] == 0 and st["post_exit_silent"], st
        assert st["exit_flushes"] >= 2 and st["frames_mixed"] > 128000, st
        # A failure of the recording needs the cause of each gap. The end of a stream counts too.
        for gap in st["gaps"]:
            print(f"gap {json.dumps(gap)}", flush=True)
        return
    if phase == "disconnect_restart":
        d.post("/audio", {"volume_pct": 100})
        time.sleep(0.35)
        other = app("open", second)
        presented(other)
        # 1. Sustained dual-stream past MAX_FRAMES (1.25 s) AND 512 KiB DMA wrap (2.73 s)
        #    concurrently with the ~1 s slow-disk WRITE_LATER file save, checking 0 underruns.
        time.sleep(3.1)
        st_play = d.get("/audio/status")
        assert st_play["output"] == "playing", st_play
        assert st_play["active_sources"] == 2 and len(st_play["active_streams"]) == 2, st_play
        assert st_play["frames_mixed"] > 128000, st_play
        assert st_play["underruns"] == 0, st_play
        assert st_play["causes"] == {"device_empty": 0, "late_alone": 0, "late_in_mix": 0}, st_play
        assert st_play["dropped_frames"] == 0, st_play
        tail_before = wav_tail(12000)
        assert amplitude(tail_before, 480) > 1000 and amplitude(tail_before, 960) > 1000, (
            amplitude(tail_before, 480), amplitude(tail_before, 960))
        print(
            f"PASS sustained stream+save: frames_mixed={st_play['frames_mixed']} "
            f"underruns={st_play['underruns']} active_sources={st_play['active_sources']}",
            flush=True,
        )

        # 2. Mid-stream output disconnect -> clean teardown, zero hang, desktop stays responsive.
        disc = d.post("/audio/output/disconnect", {})
        assert disc["output"] == "lost" and not disc["speakers_active"], disc
        assert disc["output_disconnects"] == 1 and disc["out_peak_pct"] == 0, disc
        frames_at_disc = wav_frames()
        client_frames_before = app("metrics", run)["frames"]
        for i in range(8):
            health = d.get("/health")
            assert health["status"] == "ok", health
            d.post("/input", {"type": "mouse", "action": "move", "x": 200 + i * 20, "y": 240})
            time.sleep(0.1)
        st_disc = d.get("/audio/status")
        assert st_disc["output"] == "lost" and not st_disc["speakers_active"], st_disc
        assert wav_frames() == frames_at_disc, (wav_frames(), frames_at_disc)
        client_frames_after = app("metrics", run)["frames"]
        assert client_frames_after > client_frames_before + 10, (client_frames_before, client_frames_after)
        assert all(s["queued_frames"] <= 7680 for s in st_disc["active_streams"]), st_disc
        print(
            f"PASS mid-stream disconnect: output=lost, wav_frozen={frames_at_disc}, "
            f"client_frames=+{client_frames_after - client_frames_before}",
            flush=True,
        )

        # 3. Output restart -> re-init HDA controller/codec/DMA and resume live non-silent tones.
        restarted = d.post("/audio/output/restart", {})
        assert restarted["output_restarts"] >= 1 and restarted["speakers_active"], restarted
        start_frames = wav_frames()
        wait_for("resumed audio frames", lambda: wav_frames() >= start_frames + 36000, 6)
        wait_for(
            "resumed dual tones",
            lambda: (
                amplitude(wav_tail(12000), 480) > 1000
                and amplitude(wav_tail(12000), 960) > 1000
            ),
            4,
        )
        st_resumed = d.get("/audio/status")
        assert st_resumed["output"] == "playing" and st_resumed["speakers_active"], st_resumed
        assert st_resumed["output_restarts"] >= 1, st_resumed
        assert st_resumed["frames_mixed"] > st_play["frames_mixed"], st_resumed
        print(
            f"PASS output restart #1: restarts={st_resumed['output_restarts']} "
            f"frames_mixed={st_resumed['frames_mixed']} underruns={st_resumed['underruns']}",
            flush=True,
        )

        # 4. Second disconnect/restart via POST /audio {"output_action": ...} to verify multi-cycle recovery.
        disc2 = d.post("/audio", {"output_action": "disconnect"})
        assert disc2["output"] == "lost" and disc2["output_disconnects"] == 2, disc2
        time.sleep(0.25)
        rest2 = d.post("/audio", {"output_action": "restart"})
        assert rest2["output_restarts"] >= 2 and rest2["speakers_active"], rest2
        start_frames2 = wav_frames()
        wait_for("resumed audio frames #2", lambda: wav_frames() >= start_frames2 + 24000, 6)
        wait_for(
            "resumed dual tones #2",
            lambda: (
                amplitude(wav_tail(12000), 480) > 1000
                and amplitude(wav_tail(12000), 960) > 1000
            ),
            4,
        )
        print(
            f"PASS output restart #2: disconnects={rest2['output_disconnects']} "
            f"restarts={rest2['output_restarts']}",
            flush=True,
        )

        # 5. Stop second process -> solo 480 Hz continues; then stop first -> exact digital silence.
        app("stop", other)
        wait_for("solo stream", lambda: d.get("/audio/status")["active_sources"] == 1, 3)
        time.sleep(0.35)
        solo_tail = wav_tail(12000)
        assert amplitude(solo_tail, 480) > 1000 and amplitude(solo_tail, 960) < 250, (
            amplitude(solo_tail, 480), amplitude(solo_tail, 960))

        app("stop", run)
        wait_for("idle after stop", lambda: d.get("/audio/status")["output"] == "idle", 5)
        st_idle = d.get("/audio/status")
        assert st_idle["active_sources"] == 0 and st_idle["active_streams"] == [], st_idle
        assert st_idle["out_peak_pct"] == 0 and st_idle["post_exit_silent"], st_idle
        assert st_idle["exit_flushes"] >= 1 and st_idle["silence_frames_after_exit"] > 0, st_idle
        idle_frames = wav_frames()
        time.sleep(0.5)
        assert wav_frames() == idle_frames, "DMA continued running after process exit"
        silent_tail = wav_tail(4800)
        rms = math.sqrt(sum(s * s for s in silent_tail) / len(silent_tail))
        assert max(abs(s) for s in silent_tail) == 0 and rms == 0.0, (
            max(abs(s) for s in silent_tail), rms)
        print(
            f"PASS silence after exit #1: active_sources=0 exit_flushes={st_idle['exit_flushes']} "
            f"silence_frames={st_idle['silence_frames_after_exit']} tail_rms={rms:.1f}",
            flush=True,
        )

        # 6. Re-open first process to verify concurrent WRITE_LATER persisted 1200 Hz pitch,
        #    then stop and verify exact digital silence again.
        restored = app("open", first)
        presented(restored)
        wait_for("persisted 1200 Hz tone", lambda: amplitude(wav_tail(12000), 1200) > 1000, 4)
        app("stop", restored)
        wait_for("idle after restored", lambda: d.get("/audio/status")["output"] == "idle", 5)
        st_final = d.get("/audio/status")
        assert st_final["active_sources"] == 0 and st_final["active_streams"] == [], st_final
        assert st_final["out_peak_pct"] == 0 and st_final["post_exit_silent"], st_final
        assert st_final["exit_flushes"] >= 2 and st_final["silence_frames_after_exit"] > 0, st_final
        final_frames = wav_frames()
        time.sleep(0.4)
        assert wav_frames() == final_frames, "DMA continued running after final exit"
        final_tail = wav_tail(4800)
        final_rms = math.sqrt(sum(s * s for s in final_tail) / len(final_tail))
        assert max(abs(s) for s in final_tail) == 0 and final_rms == 0.0, (
            max(abs(s) for s in final_tail), final_rms)
        print(
            f"PASS persisted 1200 Hz + exact silence after exit #2: "
            f"exit_flushes={st_final['exit_flushes']} tail_rms={final_rms:.1f}",
            flush=True,
        )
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
        tail_after_exit = left[-4800:]
        assert max(abs(s) for s in tail_after_exit) == 0, "non-zero sample in post-exit tail"
        print(f"PASS mixed 480 and 960 Hz for {len(mixed)*50} ms, solo 480 Hz, silence, saved 1200 Hz")
        return
    if path.stem == "disconnect_restart":
        assert active, "no disconnect_restart audio"
        assert len(left) - active[-1] >= 4800, "audible after final exit"
        tail_after_exit = left[-4800:]
        rms = math.sqrt(sum(s * s for s in tail_after_exit) / len(tail_after_exit))
        assert max(abs(s) for s in tail_after_exit) == 0 and rms == 0.0, (
            max(abs(s) for s in tail_after_exit), rms)
        print(
            f"PASS disconnect_restart WAV verified: total_frames={len(left)} "
            f"silent_tail_frames={len(left) - active[-1] - 1} tail_rms={rms:.1f}",
            flush=True,
        )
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
        if args.disconnect_restart:
            path = args.capture / "disconnect_restart.wav"
            probe(tmp, image, model_disk=data, audio_capture=path, disk_bps=262144,
                  exercise=lambda port: exercise(port, args.capture, "disconnect_restart", path))
            inspect(path)
            return
        if args.stream:
            path = args.capture / "streams.wav"
            # The save takes about a second on this disk. The queue of a program holds 160 ms of sound.
            probe(tmp, image, model_disk=data, audio_capture=path, disk_bps=262144,
                  exercise=lambda port: exercise(port, args.capture, "streams", path))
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
    p.add_argument(
        "--disconnect-restart",
        action="store_true",
        help="verify sustained stream during save with 0 underruns, output disconnect/restart recovery, and exact silence after exit",
    )
    args = p.parse_args()
    args.capture.mkdir(exist_ok=True)
    run(args)
