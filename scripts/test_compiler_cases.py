"""Check the differential test without booting a guest or installing a compiler."""
import unittest
from unittest.mock import patch

import test_native_differential as cases

HASH = "a" * 64
VALUE = "abcdef0123456789"
REPORT = f"""build_id=3 exit_status=0 backend=native layout=standalone worker_allocated_after=0 arena_bytes_after=0
out_files (1):
  app.elf (123 bytes, kind=elf) sha256={HASH}
output:
CRANOS_LD_OK out=out/app.elf bytes=123
CRANOS_LD_EXEC rc=0 fault=0 stdout={VALUE} stderr="""


class DifferentialTests(unittest.TestCase):
    def test_distinct_replayable_sources(self):
        self.assertEqual(cases.COUNT, 1000)
        sources = [cases.program(i) for i in range(cases.COUNT)]
        self.assertEqual(len(set(sources)), cases.COUNT)
        self.assertEqual(cases.program(999), sources[-1])
        for i in (-1, cases.COUNT):
            with self.assertRaises(ValueError):
                cases.program(i)

    def test_exact_output_and_clean_exit(self):
        self.assertEqual(cases.verify(REPORT, VALUE), HASH)
        for bad in (
            REPORT.replace(VALUE, VALUE[::-1]),
            REPORT.replace("stderr=", "stderr=panic"),
            REPORT.replace("fault=0", "fault=6"),
            REPORT.replace("exit_status=0", "exit_status=1"),
            REPORT.replace("arena_bytes_after=0", "arena_bytes_after=8"),
            REPORT.replace(HASH, HASH[:-1]),
            REPORT + "\n" + REPORT,
        ):
            with self.subTest(report=bad), self.assertRaises(AssertionError):
                cases.verify(bad, VALUE)

    def test_clean_builds_must_agree(self):
        source = cases.program(0)
        wrote = f"wrote {len(cases.NATIVE + source)} bytes"
        with patch.object(cases, "call_tool", side_effect=[wrote, REPORT, REPORT, REPORT]):
            self.assertEqual(cases.compile_case(None, source, VALUE, 3), HASH)
        other = REPORT.replace(HASH, "b" * 64)
        with patch.object(cases, "call_tool", side_effect=[wrote, REPORT, REPORT, other]):
            with self.assertRaisesRegex(AssertionError, "ELF hashes differ"):
                cases.compile_case(None, source, VALUE, 3)
        with patch.object(cases, "call_tool", return_value="error: full") as failed:
            with self.assertRaisesRegex(AssertionError, "full"):
                cases.compile_case(None, source, VALUE, 3)
            failed.assert_called_once()


if __name__ == "__main__":
    unittest.main()
