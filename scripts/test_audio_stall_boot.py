#!/usr/bin/env python3
"""Stop all virtual CPUs for short times while a Linux guest plays. The tone must come back each time.

The debug port of QEMU stops the CPUs. Their time counter runs on, so the guest sees the same jump
as after a long disk wait or on an overloaded host. The options and the image are those of
test_audio_guests_boot.py.
"""
import time

from audio_capture import RATE, level, tail
from cranos_ctl import CranosClient
from linux_guest import start_entry
from test_audio_guests_boot import APPS, LOW, arguments, boot
from test_audio_loss_boot import Machine
from test_rust_app import Desktop

# ALSA ends a blocked read after 100 ms. Only some of the stalls hit the bridge in that state.
ROUNDS = [*[(.12, 10)] * 10, *[(.2, 10)] * 5, *[(2, 1)] * 3]


def exercise(port, tmp, record):
    d = Desktop(CranosClient("127.0.0.1", port), record.parent)
    d.post("/audio", {"volume_pct": 100})

    def plays(seconds):
        """Return the time until a quarter of a second of new tone."""
        start = time.monotonic()
        while time.monotonic() < start + seconds:
            # QEMU writes samples only while the stream runs.
            size = record.stat().st_size
            while record.stat().st_size < size + RATE and time.monotonic() < start + seconds:
                time.sleep(.02)
            left, _ = tail(record)
            if record.stat().st_size >= size + RATE and level(left, LOW, 0, len(left)) > 4000:
                return time.monotonic() - start
        raise AssertionError(("no tone", d.get("/audio")))

    start_entry(d, list(APPS).index("low"))
    plays(60)
    time.sleep(3)
    machine = Machine(tmp / "gdb")
    stalls = 0
    for length, count in ROUNDS:
        for _ in range(count):
            machine.stopped(lambda: time.sleep(length))
            time.sleep(.2)
        stalls += count
        print(f"{stalls} stalls, the last {count} of {length} s: tone after {plays(5):.2f} s, "
              f"underruns {d.get('/audio')['underruns']}", flush=True)
    print(f"PASS the tone came back after {stalls} stalls")


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    args.capture.mkdir(exist_ok=True)
    boot(args, exercise, devices=["-gdb", "unix:{tmp}/gdb,server=on,wait=off"])
