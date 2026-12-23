"""Read the recording of an emulated output and find each defect of a periodic signal in it."""
from array import array
import math
import struct
import sys
import wave

RATE = 48000


def load(path):
    """Return the left and the right samples. QEMU leaves both sizes unset when it ends on SIGTERM."""
    data = bytearray(path.read_bytes())
    if data[:12] == b"RIFF\0\0\0\0WAVE" and data[36:44] == b"data\0\0\0\0":
        assert data[12:20] == b"fmt \x10\0\0\0" and len(data) % 4 == 0
        struct.pack_into("<I", data, 4, len(data) - 8)
        struct.pack_into("<I", data, 40, len(data) - 44)
        path.write_bytes(data)
    with wave.open(str(path)) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (RATE, 2, 2)
        pcm = array("h", wav.readframes(wav.getnframes()))
    if sys.byteorder == "big":
        pcm.byteswap()
    return pcm[::2], pcm[1::2]


def tail(path, frames=RATE // 4):
    """Return the last samples of both channels while QEMU still writes the file."""
    with path.open("rb") as file:
        size = max(0, path.stat().st_size - 44) // 4
        frames = min(size, frames)
        file.seek(44 + 4 * (size - frames))
        pcm = array("h", file.read(4 * frames))
    if sys.byteorder == "big":
        pcm.byteswap()
    return pcm[::2], pcm[1::2]


def spans(samples, quiet=RATE // 2):
    """Return the (first, last) sample of each part with sound. A shorter silence is a defect."""
    found = []
    for i, value in enumerate(samples):
        if abs(value) > 64:
            if not found or i - found[-1][1] > quiet:
                found.append([i, i])
            found[-1][1] = i
    return [tuple(span) for span in found]


def defects(samples, period, first, last, tolerance=24):
    """Return the (sample, silent frames) of each break in a periodic signal between two samples.

    Each sample equals the sample one period earlier. A silent, lost or repeated
    part breaks this rule, unless its length is a multiple of the period.
    """
    found = []
    end = first - 2 * period
    quiet = 0
    for i in range(first + period, last + 1):
        quiet = quiet + 1 if abs(samples[i]) <= 1 else 0
        if abs(samples[i] - samples[i - period]) > tolerance:
            if i - end > 2 * period + quiet:
                found.append([i, 0])
            end = i
        if quiet > 2 and found and i - end <= quiet:
            found[-1][1] = max(found[-1][1], quiet)
    return [tuple(item) for item in found]


def level(samples, hz, first, last):
    """Return the amplitude of one frequency."""
    a = b = 0.0
    turn = 2 * math.cos(math.tau * hz / RATE)
    for value in samples[first:last]:
        a, b = value + turn * a - b, a
    return 2 * math.sqrt(max(0, a * a + b * b - turn * a * b)) / max(1, last - first)
