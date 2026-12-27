"""Check the differential test without booting a guest or installing a compiler."""
from pathlib import Path
import tempfile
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

COMPILE_ONLY_REPORT = f"""build_id=4 exit_status=0 backend=native layout=standalone worker_allocated_after=0 arena_bytes_after=0
out_files (1):
  app.elf (123 bytes, kind=elf) sha256={HASH}
output:
CRANOS_LD_OK out=out/app.elf bytes=123"""


class DifferentialTests(unittest.TestCase):
    def test_distinct_replayable_sources_across_20_families(self):
        self.assertEqual(cases.COUNT, 1000)
        self.assertEqual(len(cases.FAMILIES), 20)
        self.assertEqual(len(cases.COMPILE_FAIL_CASES), 5)
        sources = [cases.program(i) for i in range(cases.COUNT)]
        self.assertEqual(len(set(sources)), cases.COUNT)
        self.assertEqual(cases.program(999), sources[-1])
        # Verify new language families are genuinely represented across the 1,000 corpus.
        corpus_joined = "\n".join(sources[:20])
        for construct in ("BTreeMap", "&dyn Mix", "binary_search", "const fn make_lut", "checked_div", "'outer:"):
            self.assertIn(construct, corpus_joined)
        for i in (-1, cases.COUNT):
            with self.assertRaises(ValueError):
                cases.program(i)

    def test_exact_output_and_clean_exit(self):
        self.assertEqual(cases.verify(REPORT, VALUE), HASH)
        self.assertEqual(cases.verify_compile_only(COMPILE_ONLY_REPORT), HASH)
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

    def test_compile_fail_diagnostic_verifier(self):
        good = "error: native rustc failed: error[E0308]: mismatched types\nworker_allocated_after=0 arena_bytes_after=0"
        cases.verify_compile_fail(good, "E0308")
        for bad in (
            good.replace("E0308", "E0382"),
            good.replace("error:", "ok:"),
            good.replace("arena_bytes_after=0", "arena_bytes_after=4096"),
            good + "\nCRANOS_LD_OK",
        ):
            with self.subTest(report=bad), self.assertRaises(AssertionError):
                cases.verify_compile_fail(bad, "E0308")

    def test_determinism_and_abab_benchmark_helpers(self):
        bench_src = cases.benchmark_source()
        self.assertIn("BTreeMap", bench_src)
        self.assertIn("const fn make_lut", bench_src)
        wrote = f"wrote {len((cases.NATIVE + bench_src).encode())} bytes"
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            with (
                patch.object(cases, "reference", return_value=VALUE),
                patch.object(cases, "call_tool", side_effect=[wrote, REPORT, REPORT, REPORT]),
            ):
                sha, out = cases.run_determinism_check(tmp, None, 3, 0.0)
                self.assertEqual((sha, out), (HASH, VALUE))

            # Drift on 3rd clean build fails closed.
            drifted = REPORT.replace(HASH, "c" * 64)
            with (
                patch.object(cases, "reference", return_value=VALUE),
                patch.object(cases, "call_tool", side_effect=[wrote, REPORT, REPORT, drifted]),
                self.assertRaisesRegex(AssertionError, "drifted"),
            ):
                cases.run_determinism_check(tmp, None, 3, 0.0)

            # Paired ABAB benchmark accepts <= 1.5x and fails closed when ratio > 1.5x.
            with (
                patch.object(cases, "reference_compile_only_timed", return_value=(100.0, VALUE)),
                patch.object(
                    cases,
                    "call_tool",
                    side_effect=[wrote, REPORT, COMPILE_ONLY_REPORT, COMPILE_ONLY_REPORT],
                ),
                patch.object(cases.time, "monotonic", side_effect=[0.0, 0.12, 1.0, 1.12]),
            ):
                res = cases.run_abab_benchmark(tmp, None, 1, 1.5, True)
                self.assertTrue(res["within_target"])
                self.assertEqual(res["ratio_permille"], 1200)
                self.assertEqual(res["artifact_sha256"], HASH)

            with (
                patch.object(cases, "reference_compile_only_timed", return_value=(100.0, VALUE)),
                patch.object(
                    cases,
                    "call_tool",
                    side_effect=[wrote, REPORT, COMPILE_ONLY_REPORT, COMPILE_ONLY_REPORT],
                ),
                patch.object(cases.time, "monotonic", side_effect=[0.0, 0.20, 1.0, 1.20]),
                self.assertRaisesRegex(AssertionError, "exceeds 1.50x"),
            ):
                cases.run_abab_benchmark(tmp, None, 1, 1.5, True)


if __name__ == "__main__":
    unittest.main()
