#!/usr/bin/env python3
"""Host checks for the private rustc registry format and the worker reply."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from build_macro_worker import parse_build_script_stdout, prepare, registrar
from test_macro_worker_boot import decode, encode


ROOT = "hash ab stable_crate_id StableCrateId(42)\nproc_macro true\n"
HARNESS = """
const _: () = {
    extern crate proc_macro;
    #[rustc_proc_macro_decls]
    #[used]
    #[allow(deprecated)]
    static _DECLS: &[proc_macro::bridge::client::Client] =
        &[proc_macro::bridge::client::Client::expand2(offset),
          proc_macro::bridge::client::Client::expand1(twice)];
};
"""


class MacroWorker(unittest.TestCase):
    def test_preserve_order_and_arity(self):
        decls = registrar(ROOT, HARNESS)
        self.assertIn('__rustc_proc_macro_decls_0000002a__', decls)
        self.assertIn('[("offset", true), ("twice", false)]', decls)

    def test_reject_unknown_compiler_output(self):
        for root, expanded in [
            (ROOT.replace("true", "false"), HARNESS),
            (ROOT, HARNESS.replace("expand2", "expand3")),
            (ROOT, HARNESS.replace("expand2(offset)", "other")),
            (ROOT, HARNESS.replace("offset", "twice")),
            (ROOT, HARNESS.replace("#[rustc_proc_macro_decls]", "")),
            (ROOT, HARNESS[:-5]),
        ]:
            with self.subTest(expanded=expanded), self.assertRaises(ValueError):
                registrar(root, expanded)

    def test_reject_changed_source_before_staging(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            with patch("subprocess.check_output", return_value=b"wrong source"):
                with self.assertRaisesRegex(ValueError, "Rust source differs"):
                    prepare(None, work)
            self.assertFalse(list(work.iterdir()))

    def test_lengths_are_bytes(self):
        self.assertEqual(encode("attr", "Y", "α"), "CRNMAC1\nattr\n2\nαY")
        self.assertEqual(decode("CRNMAC1\n2\nα"), "α")
        self.assertEqual(decode("CRNMAC1\n0\n"), "")
        self.assertEqual(len(decode("CRNMAC1\n16384\n" + "a" * 16384)), 16384)
        for frame in ("CRNMAC1\n1\nα", "CRNMAC1\n0\ntail", "CRNMAC2\n1\nX",
                      "CRNMAC1\n2\nX", "CRNMAC1\n01\nA", "CRNMAC1\n16385\n" + "x" * 16385):
            with self.subTest(length=len(frame)), self.assertRaises(ValueError):
                decode(frame)


    def test_parse_build_script_stdout(self):
        flags, env = parse_build_script_stdout(
            "cargo::rustc-cfg=wrap_proc_macro\n"
            "cargo:rustc-check-cfg=cfg(wrap_proc_macro)\n"
            "cargo::rustc-env=CFG_FOO=bar=baz\n"
            "cargo:rerun-if-changed=build.rs\n"
            "ignored plain stdout\n"
        )
        self.assertEqual(
            flags,
            ["--cfg", "wrap_proc_macro", "--check-cfg", "cfg(wrap_proc_macro)"],
        )
        self.assertEqual(env, {"CFG_FOO": "bar=baz"})
        for bad in (
            "cargo:rustc-link-lib=z\n",
            "cargo::rustc-link-search=/usr/lib\n",
            "cargo:rustc-link-arg=-foo\n",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_build_script_stdout(bad)


if __name__ == "__main__":
    unittest.main()
