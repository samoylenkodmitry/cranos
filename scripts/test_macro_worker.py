#!/usr/bin/env python3
"""Host checks for the private rustc registry format and the worker reply."""
import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from build_macro_worker import (
    PINNED_COMMIT,
    parse_build_script_stdout,
    prepare,
    registrar,
    verify_rustc_metadata_section,
    write_rustc_metadata_obj,
)
from test_macro_worker_boot import MAX_MACRO_REPLY, decode, encode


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
            with patch("subprocess.check_output", return_value=b"wrong source") as curl:
                with self.assertRaisesRegex(ValueError, "Rust source differs"):
                    prepare(None, work)
                curl.assert_called_once()
            self.assertFalse(list(work.iterdir()))

    def test_source_outage_then_verified_cache_hit(self):
        source = b"// pinned lexer\n"
        digest = hashlib.sha256(source).hexdigest()
        rel = "compiler/rustc_lexer/src/lib.rs"
        failure = subprocess.CalledProcessError(22, "curl")
        with tempfile.TemporaryDirectory() as tmp, patch("build_macro_worker.SOURCES", {rel: digest}):
            work = Path(tmp)
            cache = work / "cache"
            with patch("subprocess.check_output", side_effect=[failure, source]) as curl:
                prepare(None, work, cache)
                first, second = (call.args[0] for call in curl.call_args_list)
                self.assertEqual(first[-1], f"https://raw.githubusercontent.com/rust-lang/rust/{PINNED_COMMIT}/{rel}")
                self.assertEqual(second[-1], f"https://api.github.com/repos/rust-lang/rust/contents/{rel}?ref={PINNED_COMMIT}")
            lexer = work / "rustc_lexer.rs"
            lexer.unlink()
            with patch("subprocess.check_output") as curl:
                prepare(None, work, cache)
                self.assertEqual(lexer.read_bytes(), source)
                lexer.unlink()
                (cache / digest).write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "Rust source differs"):
                    prepare(None, work, cache)
                self.assertFalse(lexer.exists())
                with self.assertRaises(FileNotFoundError):
                    prepare(work / "missing-checkout", work)
                curl.assert_not_called()

    def test_failed_or_changed_fallback_never_populates_cache(self):
        error = subprocess.CalledProcessError(22, "curl")
        for second, expected in [(error, subprocess.CalledProcessError), (b"wrong", ValueError)]:
            with self.subTest(second=second), tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                with patch("subprocess.check_output", side_effect=[error, second]) as curl:
                    with self.assertRaises(expected):
                        prepare(None, work, work / "cache")
                    self.assertEqual(curl.call_count, 2)
                self.assertFalse(any(p.is_file() for p in work.rglob("*")))

    def test_lengths_are_bytes(self):
        self.assertEqual(encode("attr", "Y", "α"), "CRNMAC1\nattr\n2\nαY")
        self.assertEqual(encode("#0", "Y", ""), "CRNMAC1\n#0\n0\nY")
        self.assertEqual(decode("CRNMAC1\n2\nα"), "α")
        self.assertEqual(decode("CRNMAC1\n0\n"), "")
        self.assertEqual(
            len(decode(f"CRNMAC1\n{MAX_MACRO_REPLY}\n" + "a" * MAX_MACRO_REPLY)),
            MAX_MACRO_REPLY,
        )
        for frame in (
            "CRNMAC1\n1\nα",
            "CRNMAC1\n0\ntail",
            "CRNMAC2\n1\nX",
            "CRNMAC1\n2\nX",
            "CRNMAC1\n01\nA",
            f"CRNMAC1\n{MAX_MACRO_REPLY + 1}\n" + "x" * (MAX_MACRO_REPLY + 1),
        ):
            with self.subTest(length=len(frame)), self.assertRaises(ValueError):
                decode(frame)

    def test_write_rustc_metadata_obj(self):
        import struct
        with tempfile.TemporaryDirectory() as tmp:
            rmeta = Path(tmp) / "libmacros.rmeta"
            obj = Path(tmp) / "rustc_meta.o"
            payload = b"rust\x00\x00\x00\x0b" + b"payload-bytes-123"
            rmeta.write_bytes(payload)
            write_rustc_metadata_obj(rmeta, obj)
            raw = obj.read_bytes()
            self.assertEqual(raw[:4], b"\x7fELF")
            e_type, e_machine = struct.unpack_from("<HH", raw, 16)
            self.assertEqual((e_type, e_machine), (1, 62))
            e_shoff = struct.unpack_from("<Q", raw, 40)[0]
            sh_name, sh_type, sh_flags, sh_addr, sh_off, sh_sz = struct.unpack_from(
                "<IIQQQQ", raw, e_shoff + 64
            )
            self.assertEqual((sh_name, sh_type, sh_flags, sh_addr), (1, 1, 0, 0))
            expected = payload[:8] + struct.pack("<Q", len(payload)) + payload
            self.assertEqual(raw[sh_off:sh_off + sh_sz], expected)
            bad = Path(tmp) / "bad.rmeta"
            bad.write_bytes(b"nope1234")
            with self.assertRaises(ValueError):
                write_rustc_metadata_obj(bad, obj)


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

    def test_verify_rustc_metadata_section(self):
        import struct

        def make_exec(sh_flags=0, p_flags=5, rustc_body=None, include_rustc=True):
            payload = b"rust\x00\x00\x00\x0b" + b"proc-macro-meta-123"
            packed = (
                rustc_body
                if rustc_body is not None
                else (payload[:8] + struct.pack("<Q", len(payload)) + payload)
            )
            shstr = b"\x00.rustc\x00.shstrtab\x00" if include_rustc else b"\x00.shstrtab\x00"
            phoff = 64
            phdr = struct.pack("<IIQQQQQQ", 1, p_flags, 0, 0x8000200000, 0x8000200000, 64, 64, 4096)
            data_off = phoff + len(phdr)
            rustc_off = data_off
            shstr_off = rustc_off + (len(packed) if include_rustc else 0)
            raw_end = shstr_off + len(shstr)
            pad = (-raw_end) & 7
            shoff = raw_end + pad
            shnum = 3 if include_rustc else 2
            shstrndx = shnum - 1
            ehdr = struct.pack(
                "<16sHHIQQQIHHHHHH",
                b"\x7fELF\x02\x01\x01" + b"\x00" * 9,
                2, 62, 1, 0x8000200000, phoff, shoff, 0, 64, 56, 1, 64, shnum, shstrndx,
            )
            sh_null = b"\x00" * 64
            if include_rustc:
                sh_rustc = struct.pack("<IIQQQQIIQQ", 1, 1, sh_flags, 0, rustc_off, len(packed), 0, 0, 1, 0)
                sh_strtab = struct.pack("<IIQQQQIIQQ", 8, 3, 0, 0, shstr_off, len(shstr), 0, 0, 1, 0)
                return ehdr + phdr + packed + shstr + (b"\x00" * pad) + sh_null + sh_rustc + sh_strtab
            sh_strtab = struct.pack("<IIQQQQIIQQ", 1, 3, 0, 0, shstr_off, len(shstr), 0, 0, 1, 0)
            return ehdr + phdr + shstr + (b"\x00" * pad) + sh_null + sh_strtab

        with tempfile.TemporaryDirectory() as tmp:
            ok = Path(tmp) / "ok.elf"
            ok.write_bytes(make_exec())
            self.assertGreater(verify_rustc_metadata_section(ok), 24)
            for label, blob in [
                ("wx_segment", make_exec(p_flags=7)),
                ("alloc_rustc", make_exec(sh_flags=2)),
                ("missing_rustc", make_exec(include_rustc=False)),
                ("bad_magic", make_exec(rustc_body=b"nope" + b"\x00" * 32)),
            ]:
                bad = Path(tmp) / f"{label}.elf"
                bad.write_bytes(blob)
                with self.subTest(label=label), self.assertRaises(ValueError):
                    verify_rustc_metadata_section(bad)


if __name__ == "__main__":
    unittest.main()
