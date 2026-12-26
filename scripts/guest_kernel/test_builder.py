"""Fast offline checks for the build of the guest kernel and its test."""
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import build
from test_boot import Probe


class BuilderTest(unittest.TestCase):
    fragment = build.CONFIG.read_text()

    def test_command_line(self):
        command = re.search(r'^CONFIG_CMDLINE="(.+)"$', self.fragment, re.M)[1]
        # A container and the storage service have other devices. CranOS names them at each start.
        self.assertNotIn("virtio_mmio", command)
        for param in ("index=0", "id=Loopback", "pcm_substreams=1"):
            self.assertIn(f"snd_aloop.{param}", command.split())

    def test_config_drift(self):
        resolved = self.fragment + "\nCONFIG_MITIGATION_RETPOLINE=y\nCONFIG_MITIGATION_PAGE_TABLE_ISOLATION=y"
        build.check_config(resolved, self.fragment)
        for key in ("VIRTIO_MMIO_CMDLINE_DEVICES", "DEBUG_FS", "TUN", "X86_X2APIC", "MITIGATION_RETPOLINE"):
            setting = f"CONFIG_{key}=y"
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                build.check_config(resolved.replace(setting, ""), self.fragment)
        for key in ("PCI=y", "MODULES=y", "HID=m", "CMDLINE_OVERRIDE=y"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key.split("=")[0]):
                build.check_config(resolved + f"\nCONFIG_{key}", self.fragment)

    def test_module_index_requires_builtins(self):
        with tempfile.TemporaryDirectory() as tmp, patch("build.subprocess.run") as run, \
                patch("build.subprocess.check_output", return_value="(builtin)\n") as info:
            obj = Path(tmp)
            for name in ("modules.builtin", "modules.builtin.modinfo"):
                (obj / name).write_bytes(b"sample")
            output = obj / "new"
            build.module_index(obj, output)
            run.assert_called_once_with(["depmod", "-b", output, build.RELEASE], check=True)
            self.assertIn("snd-aloop", [call.args[0][-1] for call in info.call_args_list])
            info.return_value = "/lib/modules/other/virtio_mmio.ko"
            with self.assertRaisesRegex(ValueError, "virtio_mmio"):
                build.module_index(obj, obj / "bad")

    def test_bad_archive_rejected_before_unpack(self):
        with tempfile.TemporaryDirectory() as tmp, patch("build.subprocess.run") as run:
            archive = Path(tmp) / build.ARCHIVE
            archive.write_bytes(b"damaged archive")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                build.build(Path(tmp) / "result", archive, 1)
            run.assert_not_called()
            self.assertEqual(list(Path(tmp).iterdir()), [archive])

    def test_checkouts_share_a_result_until_the_sources_change(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", XDG_CACHE_HOME=tmp), \
                patch("build.build") as run:
            archives = []

            def fake(output, archive, _jobs):
                archives.append(archive)
                (output / "source").mkdir(parents=True)
                (output / "source" / build.ARCHIVE).touch()

            run.side_effect = fake
            first = build.cached(1)
            self.assertEqual(build.cached(1), first)
            config = Path(tmp) / "linux.config"
            config.write_text(self.fragment + "# changed\n")
            with patch("build.CONFIG", config):
                self.assertNotEqual(build.cached(1), first)
            change = Path(tmp) / "new.patch"
            change.write_text("a patch\n")
            with patch("build.PATCHES", [*build.PATCHES, change]):
                self.assertNotEqual(build.cached(1), first)
            # The later builds do not load the archive again.
            self.assertEqual(len(archives), 3)
            self.assertIsNone(archives[0])
            self.assertTrue(all(path.name == build.ARCHIVE for path in archives[1:]))

    def test_leave_existing_output_intact(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            (output / "bzImage").write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                build.build(output, None, 1)
            self.assertEqual((output / "bzImage").read_bytes(), b"keep")
            with self.assertRaises(ValueError):
                build.build(output / "other", None, 0)


class ProbeTest(unittest.TestCase):
    def test_chrome_requires_both_paint_records(self):
        probe = Probe(True, False)
        self.assertIsNone(probe.feed(b"console\r\nPROBE-IN", 1))
        self.assertIsNone(probe.feed(b"IT 4\r\nPROBE-READY 9\r\n", 13))
        self.assertIsNone(probe.feed(b"PROBE-PAINT\n", 27))
        self.assertIsNone(probe.feed(b"other PROBE-CHANGED\nPROBE-CHANG", 40))
        self.assertEqual(probe.feed(b"ED\r\n", 53),
                         {"init_ms": 13, "ready_ms": 13, "paint_ms": 27, "changed_ms": 53})

    def test_audio_requires_stereo_after_both_paints(self):
        prelude = b"PROBE-INIT 2\nPROBE-READY 8\nPROBE-PAINT\nPROBE-CHANGED\n"
        probe = Probe(False, False, audio=True)
        self.assertIsNone(probe.feed(prelude + b"PROBE-AU", 51))
        self.assertEqual(probe.feed(b"DIO\r\n", 1051)["audio_ms"], 1051)
        for record in (b"PROBE-AUDIO-extra", b"PROBE-FAIL missing audio support", b"PROBE-CHANGED"):
            with self.subTest(record=record), self.assertRaises(ValueError):
                Probe(False, False, audio=True).feed(prelude + record + b"\n", 2)
        with self.assertRaises(ValueError):
            Probe(False, False, audio=True).feed(b"PROBE-INIT 2\nPROBE-READY 8\nPROBE-AUDIO\n", 1)

    def test_reject_false_success(self):
        for record in (b"PROBE-CHANGED", b"PROBE-PAINT.extra", b"Kernel panic",
                       b"PROBE-FAIL launcher status=1"):
            probe = Probe(True, False)
            probe.feed(b"PROBE-INIT 0\nPROBE-READY 1\n", 1)
            with self.subTest(record=record), self.assertRaises(ValueError):
                probe.feed(record + b"\n", 2)

    def test_invalid_requires_specific_failure(self):
        for record in (b"PROBE-FAIL ext4", b"PROBE-FAIL application image", b"PROBE-READY 1"):
            with self.subTest(record=record), self.assertRaises(ValueError):
                Probe(False, True).feed(b"PROBE-INIT 0\n" + record + b"\n", 1)
        self.assertEqual(Probe(False, True).feed(
            b"PROBE-INIT 0\nPROBE-FAIL missing app marker (No such file or directory)\n", 5),
            {"rejected_ms": 5})


if __name__ == "__main__":
    unittest.main()
