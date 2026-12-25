#!/usr/bin/env python3
"""Take the emulated output away during playback and give it back. The test needs KVM."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import struct
import tempfile
import time

from audio_capture import RATE, level, tail
from cranos_ctl import CranosClient
from make_data_volume import create
from make_usb_image import build_image
from test_rust_app import Desktop
from test_task_boot import probe

HZ = 480  # The tone of stream.elf.
GCAP, GCTL, ICW, ICS = 0x00, 0x08, 0x60, 0x68
WINDOWS = (0xE0000000, 0xB0000000)  # The firmware maps the PCI configuration space to one of them.
SLOT_CONTROL, POWER_ON, POWER_OFF = 0x18, 0x0100, 0x0500
FAULTS = ("stream", "codec", "controller", "power")


class Machine:
    """Change device registers from outside of CranOS through the debug port of QEMU."""

    def __init__(self, path):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(10)
        self.sock.connect(str(path))
        self.ask("?")
        assert self.ask("Qqemu.PhyMemMode:1") == "OK"
        self.run()

    def packet(self, text):
        self.sock.sendall(b"$" + text.encode() + b"#%02x" % (sum(text.encode()) & 255))

    def ask(self, text):
        self.packet(text)
        data = b""
        while True:
            data += self.sock.recv(4096)
            start = data.find(b"$")
            end = data.find(b"#", start)
            if start >= 0 and end >= 0 and len(data) >= end + 3:
                self.sock.sendall(b"+")
                return data[start + 1:end].decode()

    def run(self):
        self.packet("c")
        assert self.sock.recv(1) == b"+"

    def stopped(self, action):
        self.sock.sendall(b"\x03")
        data = b""
        while b"#" not in data or len(data) < data.index(b"#") + 3:
            data += self.sock.recv(4096)
        self.sock.sendall(b"+")
        try:
            return action()
        finally:
            self.run()

    def read(self, address, size=4):
        return self.stopped(lambda: int.from_bytes(bytes.fromhex(self.ask(f"m{address:x},{size:x}")), "little"))

    def write(self, *changes):
        """Write (address, value, size) entries while the machine stands still."""
        def apply():
            for address, value, size in changes:
                assert self.ask(f"M{address:x},{size:x}:{value.to_bytes(size, 'little').hex()}") == "OK"
        self.stopped(apply)


def exercise(port, args, tmp, record):
    d = Desktop(CranosClient("127.0.0.1", port), args.capture)
    machine = Machine(tmp / "gdb")

    def app(action, item=None):
        call = {"action": action}
        if item:
            call.update({key: item[key] for key in ("handle", "run", "surface")})
        result = d.post("/tool", {"name": "application", "args": call})["result"]
        assert not result.startswith("error:"), result
        return json.loads(result)

    def wait(what, ready, seconds=10):
        end = time.monotonic() + seconds
        while not ready():
            assert time.monotonic() < end, (what, d.get("/audio"))
            time.sleep(.05)

    def recorded():
        # QEMU writes samples only while the stream runs.
        return record.stat().st_size // 4

    def plays(what):
        start = recorded()
        wait(what, lambda: recorded() > start + RATE)
        # A busy computer can interrupt the tone for a moment.
        wait(f"the full tone {what}", lambda: level(tail(record)[0], HZ, 0, RATE // 4) > 4000, 3)
        state = d.get("/audio")
        assert state["output"] == "playing" and len(state["active_streams"]) == 1, state
        return state

    def config(bus, dev, func=0):
        return ecam + (bus << 20 | dev << 15 | func << 12)

    # The device sits alone behind a port, which can switch its power.
    bus, dev, func = (int(part, 16) for part in d.get("/audio")["hda_summary"].split()[0].replace(".", ":").split(":"))
    ecam = next(base for base in WINDOWS if machine.read(base + (bus << 20)) == 0x26688086)
    port = next(config(0, slot) for slot in range(32) if machine.read(config(0, slot) + 0x19, 1) == bus)
    capability = machine.read(port + 0x34, 1)
    while machine.read(port + capability, 1) != 0x10:
        capability = machine.read(port + capability + 1, 1)
    slot = port + capability + SLOT_CONTROL
    registers = machine.read(config(bus, dev, func) + 0x10) & ~0xF
    stream = registers + 0x80 + 0x20 * (machine.read(registers + GCAP, 2) >> 8 & 15)
    faults = {
        "stream": [(stream, 0, 1)],
        # Take the converter off the stream.
        "codec": [(registers + ICW, 0x00270600, 4), (registers + ICS, 1, 2)],
        "controller": [(registers + GCTL, 0, 4)],
        # The device answers no access and returns with an empty configuration.
        "power": [(slot, POWER_OFF, 2)],
    }

    def absent():
        assert machine.read(config(bus, dev, func)) == 0xFFFFFFFF
        wait("lost", lambda: d.get("/audio").get("output") == "lost")
        frames = app("metrics", run)["frames"]
        queued = set()
        for _ in range(30):
            time.sleep(.1)
            state = d.get("/audio")
            assert state["output"] == "lost" and not state["speakers_active"], state
            queued.add(state["active_streams"][0]["queued_frames"])
        frames = app("metrics", run)["frames"] - frames
        # The client continues and its queue empties in real time.
        assert frames > 60 and len(queued) > 5 and max(queued) <= 7680, (frames, queued)
        print(f"PASS three seconds without a device, {frames} client frames, "
              f"{min(queued)} to {max(queued)} queued samples", flush=True)
        machine.write((slot, POWER_ON, 2))

    d.post("/audio", {"volume_pct": 100})
    run = app("open", next(a for a in app("list") if a["kind"] == "Process"))
    state = plays("before a fault")
    for name in args.fault or FAULTS:
        # An output that worked for five seconds starts again without a pause.
        time.sleep(6)
        restarts = state.get("output_restarts", 0)
        machine.write(*faults[name])
        at = time.monotonic()
        if name == "power":
            absent()
            at = time.monotonic()
        state = plays(name)
        assert state["output_restarts"] > restarts, state
        print(f"PASS {name}: one second of tone after {time.monotonic() - at:.2f} s, "
              f"restarts {state['output_restarts']}, underruns {state['underruns']}", flush=True)
    for pause in () if args.fault else (.5, 1):
        # The last restoration is about one second old.
        machine.write(*faults["stream"])
        at = time.monotonic()
        state = plays("another loss")
        took = time.monotonic() - at
        assert took >= 1 + pause, (pause, took)
        print(f"PASS another loss: one second of tone after {took:.2f} s", flush=True)
    app("stop", run)
    wait("idle", lambda: d.get("/audio")["output"] == "idle")
    end = recorded()
    time.sleep(1)
    assert recorded() == end, "the output runs after the exit"
    print("PASS silence after the exit", flush=True)


def run(args):
    if not os.access("/dev/kvm", os.R_OK | os.W_OK):
        raise RuntimeError("The test compares playback to host time and requires KVM")
    with tempfile.TemporaryDirectory(dir=args.work) as directory:
        tmp = Path(directory)
        data = tmp / "private.img"
        uid = create(data)
        digest = hashlib.sha256(args.app.read_bytes()).hexdigest()
        (tmp / "APPS.TXT").write_text("ONE.ELF Tone\n")
        (tmp / "DATA.CFG").write_text(f"{uid}\n0 ONE.ELF {digest}\n")
        (tmp / "AUDIO.CFG").write_text(f"ONE.ELF {digest}\n")
        files = [(name, str(tmp / name)) for name in ("APPS.TXT", "DATA.CFG", "AUDIO.CFG")]
        build_image(str(args.efi), str(tmp / "esp.img"), None, extra_esp_files=[*files, ("ONE.ELF", str(args.app))],
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        record = tmp / "loss.wav"
        devices = ["-device", "pcie-root-port,id=plug,chassis=1",
                   "-audiodev", f"wav,id=record,out.frequency={RATE},path={record}",
                   "-device", "intel-hda,id=sound,bus=plug", "-device", "hda-output,audiodev=record,bus=sound.0",
                   "-gdb", f"unix:{tmp}/gdb,server=on,wait=off"]
        try:
            probe(tmp, tmp / "esp.img", model_disk=data, extra_devices=devices,
                  exercise=lambda port: exercise(port, args, tmp, record))
        finally:
            shutil.copy(record, args.capture / "loss.wav")
            shutil.copy(tmp / "serial.log", args.capture / "loss.log")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("efi", "app", "capture"):
        p.add_argument("--" + option, required=True, type=Path)
    p.add_argument("--fault", action="append", choices=FAULTS, help="run only this fault")
    p.add_argument("--work", type=Path, help="folder for the temporary disks")
    args = p.parse_args()
    args.capture.mkdir(exist_ok=True)
    run(args)
