#!/usr/bin/env python3
"""Check the reader of audio recordings with known defects."""
from array import array
import math
from pathlib import Path
import struct
import tempfile
import unittest

from audio_capture import RATE, defects, level, load, spans, tail

PERIOD = 100
SINE = array("h", (round(8000 * math.sin(math.tau * n / PERIOD)) for n in range(2 * RATE)))


class Capture(unittest.TestCase):
    def found(self, samples):
        return defects(samples, PERIOD, 0, len(samples) - 1)

    def test_silence_loss_and_repetition(self):
        self.assertEqual(self.found(SINE), [])
        for frames in (240, 1000, 9000):
            at, quiet = self.found(SINE[:30010] + array("h", bytes(2 * frames)) + SINE[30010:])[0]
            self.assertEqual((at, quiet), (30010, frames))
        for changed in (SINE[:30000] + SINE[30240:], SINE[:30000] + SINE[29760:]):
            (at, quiet), = self.found(changed)
            self.assertTrue(30000 <= at <= 30010 and quiet == 0)

    def test_parts_and_levels(self):
        pause = array("h", bytes(2 * RATE))
        self.assertEqual(len(spans(SINE + pause + SINE)), 2)
        self.assertAlmostEqual(level(SINE, 480, 0, RATE), 8000, delta=1)
        self.assertLess(level(SINE, 960, 0, RATE), 1)

    def test_unfinished_file(self):
        pcm = array("h", (value for left in SINE[:RATE] for value in (left, -left)))
        header = struct.pack("<4sI8sIHHIIHH4sI", b"RIFF", 0, b"WAVEfmt ", 16, 1, 2, RATE, RATE * 4, 4, 16, b"data", 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "part.wav"
            path.write_bytes(header)
            self.assertEqual(len(tail(path)[0]), 0)
            path.write_bytes(header + pcm.tobytes())
            left, right = tail(path, 480)
            self.assertEqual((left, right), (SINE[RATE - 480:RATE], array("h", (-v for v in left))))
            self.assertEqual(load(path)[0], SINE[:RATE])


if __name__ == "__main__":
    unittest.main()
