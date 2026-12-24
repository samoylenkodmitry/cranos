#!/usr/bin/env python3
"""Record two Linux guests that play different tones on one emulated output.

The host needs KVM with nested AMD SVM and ALSA development files. The image
comes from scripts/linux_app/build.py with --calculator and --audio.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from audio_capture import RATE, defects, level, load, spans, tail
from cranos_ctl import CranosClient
from linux_guest import start_entry, surfaces
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_rust_app import Desktop
from test_task_boot import probe

LOW, HIGH = 480, 960  # The first guest plays on the left channel, the others on the right one.
CALCULATOR = "exec /usr/bin/xcalc -geometry 540x580+285+60"
APPS = {
    "low": f"/mnt/tone {LOW} left &\n{CALCULATOR}",
    "high": f"/mnt/tone {HIGH} right &\n{CALCULATOR}",
    "crash": f"/mnt/tone {HIGH} right crash 6 &\n{CALCULATOR}",
    "memory": 'cd "$HOME"\nexec /mnt/close_memory 1024',
    # Each other program of the guest works without a pause. The sound process needs a CPU in time.
    "busy": f"/mnt/tone {LOW} left &\n"
            f"for i in {{1..12}}; do while :; do :; done & done\n{CALCULATOR}",
    "web": "export CRANOS_OPEN_URL=file:///mnt/tone.html\nexec bash /mnt/apps/chrome.sh",
}
PAGE = f"""<title>Tone</title><body style="background:#246">
<script>
// Chrome starts audio after a click.
document.onpointerdown = () => {{
    document.onpointerdown = null;
    const audio = new AudioContext({{sampleRate: {RATE}}});
    const tone = new OscillatorNode(audio, {{frequency: {HIGH}}});
    const gain = new GainNode(audio, {{gain: 0.25}});
    tone.connect(gain).connect(new StereoPannerNode(audio, {{pan: 1}})).connect(audio.destination);
    tone.start();
}};
</script>
"""
CLIP, LAP = 60000 / RATE, 512 * 1024 / 4 / RATE  # Seconds of the longest clip and of the DMA buffer.


def fixture(tmp, source, bridge):
    # Never edit the original installation.
    image = tmp / "desktop.img"
    subprocess.run(["cp", "--sparse=always", source, image], check=True)
    subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", Path(__file__).with_name("test_tone.c"),
                    "-lasound", "-lm", "-o", tmp / "tone"], check=True)
    subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", Path(__file__).with_name("test_close_memory.c"),
                    "-lX11", "-o", tmp / "close_memory"], check=True)
    (tmp / "tone.html").write_text(PAGE)
    commands = ["write tone /tone", "sif /tone mode 0104755", "sif /tone uid 0",
                "write close_memory /close_memory", "sif /close_memory mode 0100755",
                "write tone.html /tone.html", "sif /tone.html mode 0100644"]
    if bridge:
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", bridge, "-lasound", "-o", tmp / "bridge"], check=True)
        (tmp / "own").write_text("1\n")
        commands += ["rm /vr_audio", "write bridge /vr_audio", "sif /vr_audio mode 0100755", "write own /etc/cran-own-tools"]
    for name, command in APPS.items():
        (tmp / f"{name}.sh").write_text(command + "\n")
        commands += [f"write {name}.sh /apps/{name}.sh", f"sif /apps/{name}.sh mode 0100755"]
    subprocess.run(["debugfs", "-w", "-f", "-", image], cwd=tmp, input="\n".join(commands) + "\n",
                   text=True, check=True, stdout=subprocess.DEVNULL)
    return image


def exercise(port, args, record):
    d = Desktop(CranosClient("127.0.0.1", port), args.capture)
    names = list(APPS)
    seen = 0

    def note(text):
        nonlocal seen
        state = d.get("/audio")
        streams = [(s["id"], s.get("underruns"), s.get("dropped_frames")) for s in state["active_streams"]]
        print(f"{text}: output {state.get('output')}, underruns {state['underruns']}, "
              f"streams (id, underruns, dropped) {streams}, causes {state['causes']}, "
              f"the device took {state['start_ahead_frames']} frames in advance", flush=True)
        for gap in state["gaps"]:
            if gap["number"] > seen:
                print(f"gap {json.dumps(gap)}", flush=True)
        seen = state["gaps"][-1]["number"] if state["gaps"] else 0
        for counted in (state, *state["active_streams"]):
            assert sum(counted["causes"].values()) == counted["underruns"], state
        return state

    def tones():
        return [level(samples, hz, 0, len(samples)) > 4000 for samples, hz in zip(tail(record), (LOW, HIGH))]

    def sounds(low, high, seconds=60):
        end = time.monotonic() + seconds
        while (heard := tones()) != [low, high]:
            assert time.monotonic() < end, (heard, d.get("/audio"))
            time.sleep(.05)

    def close(surface):
        d.post("/desktop", {"action": "close", "app": "guest", "surface_id": surface})

    d.post("/audio", {"volume_pct": 100})
    low = start_entry(d, names.index("low"))
    sounds(True, False)
    # The launch of a guest blocks the desktop core, which also serves the disk of the first
    # guest. A guest that waits for its disk sends no audio. Let its program finish the start.
    time.sleep(3)
    note("one guest")
    other = start_entry(d, names.index("web" if args.chrome else "high"))
    if args.chrome:
        end = time.monotonic() + 60
        while not tones()[1]:
            assert time.monotonic() < end, "Chrome plays no tone"
            # The page takes the click after Chrome shows the window.
            d.click((900, 560))
            time.sleep(1)
    sounds(True, True)
    note("two guests")
    count, longest, began = 0, 0, time.monotonic()
    while time.monotonic() - began < LAP + 1:
        at = time.monotonic()
        d.post("/esp/write", {"path": "/esp/SAVE.TXT", "content": chr(65 + count % 26) * 60000, "confirm": True})
        longest = max(longest, time.monotonic() - at)
        count += 1
    # A late guest has gaps. A lost one stays silent.
    sounds(True, True, 10)
    note(f"{count} file saves in {time.monotonic() - began:.1f} s, the longest took {longest * 1000:.0f} ms")
    close(other)
    sounds(True, False)
    time.sleep(3)
    note("the other guest stopped")
    start_entry(d, names.index("crash"))
    sounds(True, True)
    note("second run")
    end = time.monotonic() + 30
    while len(surfaces(d.get("/vm/window"))) > 1:
        assert time.monotonic() < end, "the guest did not reset"
        time.sleep(.1)
    sounds(True, False)
    time.sleep(3)
    state = note("the other guest crashed")
    survivor = state["active_streams"][0]
    close(low)
    end = time.monotonic() + 5
    while (state := d.get("/audio"))["active_streams"] or state.get("output", "idle") != "idle":
        assert time.monotonic() < end, state
        time.sleep(.05)
    size = record.stat().st_size
    time.sleep(1)
    assert record.stat().st_size == size, "the output runs after the last exit"
    note("the last guest stopped")
    return survivor


def check(path, survivor):
    left, right = load(path)
    (first, last), = spans(left)
    others = spans(right)
    gaps = [(at, quiet) for at, quiet in defects(left, RATE // LOW, first, last)]
    for name, samples, hz, start, end in [("left", left, LOW, first, last), *(("right", right, HIGH, *o) for o in others)]:
        print(name, f"{start / RATE:.3f} to {end / RATE:.3f} s, breaks (s, silent ms)",
              [(round(at / RATE, 3), round(quiet * 1000 / RATE, 1)) for at, quiet in defects(samples, RATE // hz, start, end)])
    print(f"the first guest had {survivor.get('underruns')} underruns and "
          f"{sum(quiet > 0 for _, quiet in gaps)} audible gaps")
    assert len(others) == 2, others
    assert min(end - start for start, end in others) / RATE > max(CLIP, LAP), others
    assert last > others[1][1] + 2 * RATE, "the survivor stopped with the other guest"
    for _, end in others:
        near = [quiet for at, quiet in gaps if end - RATE // 5 < at < end + 2 * RATE]
        assert sum(near) < RATE // 20, f"the end of the other guest silenced the survivor for {near} samples"
    assert max((quiet for _, quiet in gaps), default=0) < RATE // 10, gaps
    # Each start of the other guest can cost one gap. It must restore the lead, not lead to more gaps.
    assert sum(quiet > 0 for _, quiet in gaps) <= 3, gaps


def busy(port, args, record):
    """Play a tone for a minute in a guest with more busy programs than CPUs."""
    d = Desktop(CranosClient("127.0.0.1", port), args.capture)
    d.post("/audio", {"volume_pct": 100})
    silent = d.get("/vm/status")["smp_exits"]["vmmcall"]
    surface = start_entry(d, list(APPS).index("busy"))
    end = time.monotonic() + 60
    while level(tail(record)[0], LOW, 0, RATE // 4) < 4000:
        assert time.monotonic() < end, d.get("/audio")
        time.sleep(.05)
    began, waiting = time.monotonic(), []
    while time.monotonic() - began < 60:
        state = d.get("/audio")
        waiting.append(state["active_streams"][0]["queued_frames"] * 1000 // RATE)
        time.sleep(.5)
    calls = d.get("/vm/status")["smp_exits"]["vmmcall"] - silent
    print(f"causes {state['causes']}, dropped {state['dropped_frames']}, {calls} calls of the guest, "
          f"ms in the queue {waiting}", flush=True)
    for gap in state["gaps"]:
        print(f"gap {json.dumps(gap)}", flush=True)
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": surface})
    end = time.monotonic() + 20
    while (after := d.get("/audio"))["active_streams"]:
        assert time.monotonic() < end, after
        time.sleep(.1)
    return state


def check_busy(path, state):
    left, _ = load(path)
    first, last = spans(left)[0]
    breaks = defects(left, RATE // LOW, first, last)
    print(f"{(last - first) / RATE:.1f} s of sound, breaks (s, silent ms)",
          [(round(at / RATE, 3), round(quiet * 1000 / RATE, 1)) for at, quiet in breaks])
    assert (last - first) / RATE > 55, "the tone ended early"
    # The start can find the guest busy with its own files.
    late = [at for at, _ in breaks if at > first + 5 * RATE]
    assert not late, f"{len(late)} breaks in the tone of a busy guest"
    assert state["dropped_frames"] == 0, state


def native(port, args, record, log):
    """A native program plays while a Linux program starts and closes four times. Then a program with
    1 GiB of memory starts, CranOS copies this memory with all idle cores, and the program closes.

    Return the parts of the record, the turns of the idle core before, with and after the sound, and the
    causes of the gaps of the native program."""
    d = Desktop(CranosClient("127.0.0.1", port), args.capture)

    def app(action, item=None):
        body = {"action": action, **({k: item[k] for k in ("handle", "run", "surface")} if item else {})}
        result = d.post("/tool", {"name": "application", "args": body})["result"]
        assert not result.startswith("error:"), result
        return json.loads(result)

    def turns(seconds):
        """Return how often the idle core woke up for the sound."""
        before = d.get("/audio")["spare_core"]["turns"]
        time.sleep(seconds)
        return d.get("/audio")["spare_core"]["turns"] - before

    parts = []

    def part(name):
        """Name the part of the record that ends now."""
        time.sleep(2)
        parts.append((name, record.stat().st_size // 4 - RATE))

    d.post("/audio", {"volume_pct": 100})
    silent = turns(5)
    program = next(item for item in app("list") if item["kind"] == "Process")
    run = app("open", program)
    time.sleep(3)
    loud = turns(5)
    for name in ["low"] * 4 + ["memory"]:
        surface = start_entry(d, list(APPS).index(name))
        end = time.monotonic() + 60
        while not (window := d.get("/vm/window"))["presented"] or window["surface_id"] != surface:
            assert time.monotonic() < end, ("no picture", window)
            time.sleep(.2)
        time.sleep(5)
        if name == "memory":
            part("start of a program with 1 GiB")
            assert d.post("/vm/snapshot/app", {"surface_id": surface, "exit": False})["ok"]
            while not (copies := [copy["footprint_mib"] for copy in d.get("/vm/snapshots")["snapshots"]
                                  if name in copy["name"]]):
                assert time.monotonic() < end, "no copy of the memory"
                time.sleep(.2)
            print(f"a copy of the running program with {copies} MiB", flush=True)
            assert max(copies) >= 1024
            part("copy of its memory while it runs")
        d.post("/desktop", {"action": "close", "app": "guest", "surface_id": surface})
        end = time.monotonic() + 20
        while surface in surfaces(d.get("/vm/window")):
            assert time.monotonic() < end, "the Linux program stays open"
            time.sleep(.2)
        part(f"close of {name}")
        state = d.get("/audio")
        print(f"{name}: longest pause {d.get('/desktop/pause')['longest_us'] / 1000:.0f} ms, "
              f"causes {state['causes']}, idle core {state['spare_core']}", flush=True)
    for gap in state["gaps"]:
        print(f"gap {json.dumps(gap)}", flush=True)
    causes, = (stream["causes"] for stream in state["active_streams"] if stream["kind"] == "native")
    app("stop", run)
    time.sleep(1)
    after = turns(5)
    # The device plays while the computer restarts.
    app("open", program)
    time.sleep(1)
    d.post("/reboot", {})
    end = time.monotonic() + 60
    while log.read_text(errors="replace").count("[smp] Online") < 2:
        assert time.monotonic() < end, "no second start"
        time.sleep(1)
    return parts, (silent, loud, after), causes


def boot(args, exercise, devices=(), files=(), **options):
    """Run the exercise against a CranOS that has all test programs installed."""
    with tempfile.TemporaryDirectory(dir=args.work) as directory:
        tmp = Path(directory)
        image = fixture(tmp, args.image, args.bridge)
        build_gpt_ext4_disk(str(image), str(tmp / "data.img"), str(tmp / "root"), kernel=args.kernel)
        rows = "".join(f"desktop {name}+audio{'+ram=2048' * (name == 'memory')} {name.title()} tone\n" for name in APPS)
        (tmp / "LINUX.CFG").write_text(rows)
        build_image(str(args.efi), str(tmp / "esp.img"), None,
                    extra_esp_files=[("LINUX.CFG", str(tmp / "LINUX.CFG")), ("CRANOSBL.CPO", str(args.initrd)), *files],
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        record = args.capture / "guests.wav"
        try:
            return probe(tmp, tmp / "esp.img", model_disk=tmp / "data.img", memory_mib=10240, cpus=args.cpus,
                         audio_capture=record, extra_devices=[item.format(tmp=tmp) for item in devices],
                         exercise=lambda port: exercise(port, tmp, record), **options)
        finally:
            shutil.copy(tmp / "serial.log", args.capture / "guests.log")


def arguments(description):
    p = argparse.ArgumentParser(description=description)
    for option in ("efi", "image", "initrd", "capture"):
        p.add_argument("--" + option, required=True, type=Path)
    p.add_argument("--kernel", required=True, help="Linux kernel of the guests")
    p.add_argument("--bridge", type=Path, metavar="VR_AUDIO_C",
                   help="use this source of the sound process and the scripts of the image, not the ones of the EFI")
    p.add_argument("--work", type=Path, help="folder for the temporary disks")
    p.add_argument("--cpus", type=int, default=8,
                   help="cores of the computer. A Linux program takes all of 4 cores, so none is idle for the sound")
    return p


if __name__ == "__main__":
    p = arguments(__doc__)
    p.add_argument("--chrome", action="store_true", help="play the second tone with Web Audio in Chrome")
    p.add_argument("--busy-host", action="store_true",
                   help="check only that each tone plays until its end. Other work on the host causes gaps")
    p.add_argument("--native", type=Path, metavar="STREAM_ELF",
                   help="play this native program during the start of a Linux program instead")
    p.add_argument("--busy-guest", action="store_true",
                   help="play one tone in a guest whose other programs need all of its CPUs")
    args = p.parse_args()
    args.capture.mkdir(exist_ok=True)
    if args.busy_guest:
        state = boot(args, lambda port, tmp, record: busy(port, args, record))
        check_busy(args.capture / "guests.wav", state)
        print("PASS a tone without a break in a busy guest")
        raise SystemExit
    if args.native:
        with tempfile.TemporaryDirectory() as directory:
            apps, policy = Path(directory, "APPS.TXT"), Path(directory, "AUDIO.CFG")
            apps.write_text("TWO.ELF Music\n")
            policy.write_text(f"TWO.ELF {hashlib.sha256(args.native.read_bytes()).hexdigest()}\n")
            files = [("TWO.ELF", str(args.native)), (apps.name, str(apps)), (policy.name, str(policy))]
            parts, turns, causes = boot(
                args, lambda port, tmp, record: native(port, args, record, tmp / "serial.log"),
                files=files, allow_reboot=True)
        # The Linux program plays on the left channel only. The native tone has 960 Hz.
        _, right = load(args.capture / "guests.wav")
        first = next(i for i, value in enumerate(right) if abs(value) > 64)
        heard = 0
        for name, last in parts:
            gaps = [round(quiet * 1000 / RATE, 1) for _, quiet in defects(right, 50, first, last) if quiet]
            print(f"{(last - first) / RATE:.0f} s until the end of the {name}: silent ms {gaps}")
            heard += len(gaps)
            first = last
        print(f"causes of the gaps of the native program: {causes}")
        print("turns of the idle core in 5 s: {} before the sound, {} with it, {} after it".format(*turns))
        # The program itself runs on the desktop core. It has up to 160 ms of samples in its queue. A longer
        # pause of the desktop core still gives a gap, but then the program was late.
        assert causes["device_empty"] == 0, "nobody moved the samples of the native program into the device"
        assert heard <= sum(causes.values()), "the record has gaps that nobody counted"
        assert turns[0] == turns[2] == 0 and turns[1] > 100, "the idle core works only while sound plays"
        print("PASS a native program during five starts of a Linux program, a copy of 1 GiB, and a restart during a tone")
        raise SystemExit
    survivor = boot(args, lambda port, tmp, record: exercise(port, args, record))
    if not args.busy_host:
        check(args.capture / "guests.wav", survivor)
    print("PASS two guests, a file save, a stop, a crash and silence after the last exit")
