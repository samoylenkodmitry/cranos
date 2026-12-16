#!/usr/bin/env python3
"""Cross-check the Python publisher against the Rust reader without a network."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from pack_source_store import ROOT, git_inputs, pack


class SourceStore(unittest.TestCase):
    def test_git_resources_come_from_the_locked_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            checkout = base / "checkout"
            package = checkout / "apps/editor"
            package.mkdir(parents=True)
            vendor = base / "vendor"
            packages = vendor / "crates/packages"
            (packages / "editor-1.0.0").mkdir(parents=True)
            (packages / "other-1.0.0").mkdir()

            def git(*args):
                return subprocess.check_output(
                    ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                     "-c", "commit.gpgsign=false", *args], cwd=checkout, text=True).strip()

            git("init", "-q")
            resource = checkout / "guide.md"
            resource.write_bytes(b"from commit")
            (checkout / "link").symlink_to("guide.md")
            (package / "Cargo.toml").touch()
            git("add", ".")
            git("commit", "-qm", "initial")
            commit = git("rev-parse", "HEAD")
            resource.write_bytes(b"private cache edit")
            paths = ["../../guide.md"]
            graph = {
                "metadata": {"cranos": {"git-inputs": {"editor": paths}}},
                "packages": [{"name": "editor", "version": "1.0.0",
                              "source": f"git+file:///fixture#{commit}",
                              "manifest_path": str(package / "Cargo.toml")}],
            }
            git_inputs(vendor, graph)
            output = vendor / "crates/guide.md"
            self.assertEqual(output.read_bytes(), b"from commit")
            output.write_bytes(b"already in use")
            with self.assertRaisesRegex(ValueError, "conflicting"):
                git_inputs(vendor, graph)
            self.assertEqual(output.read_bytes(), b"already in use")
            for bad in ["../../link", "../../missing", "../../../../outside",
                        "../other-1.0.0/file", "../Cargo.toml"]:
                paths[:] = [bad]
                with self.assertRaisesRegex(ValueError, "shared input"):
                    git_inputs(vendor, graph)

    def test_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src, store, dest = (base / name for name in ("src", "store", "out"))
            src.mkdir()
            script = src / "executable"
            script.write_bytes(b"same")
            script.chmod(0o755)
            (src / "read me").write_bytes(b"same")
            (src / "empty").touch()
            pin = pack(src, store)
            objects = store / "objects"
            self.assertEqual(len(list(objects.iterdir())), 3)
            self.assertEqual(pack(src, store), pin)
            script.write_bytes(b"changed")
            second = pack(src, store)
            self.assertNotEqual(second, pin)
            self.assertEqual(len(list(objects.iterdir())), 5)

            def unpack(key, directory, success):
                cmd = ["cargo", "+" + os.getenv("CRANOS_TEST_CHANNEL", "nightly"),
                       "run", "--offline", "-q", "-p", "cranos-runtime", "--example",
                       "unpack_source_store", "--", store, key, directory]
                run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(run.returncode == 0, success, run.stderr)

            unpack(pin, dest, True)
            self.assertEqual((dest / "executable").read_bytes(), b"same")
            self.assertTrue(os.access(dest / "executable", os.X_OK))
            self.assertFalse(os.access(dest / "read me", os.X_OK))
            unpack(second, dest, False)
            self.assertEqual((dest / "executable").read_bytes(), b"same")
            changed = objects / hashlib.sha256(b"changed").hexdigest()
            changed.write_bytes(b"damaged")
            failed = base / "failed"
            unpack(second, failed, False)
            self.assertFalse(failed.exists())
            self.assertFalse(list(base.glob(".cranos-checkout-*")))
            with self.assertRaisesRegex(ValueError, "damaged object"):
                pack(src, store)
            unpack(pin, base / "old", True)

    def test_no_links_or_recursive_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "tree"
            src.mkdir()
            (src / "link").symlink_to("missing")
            with self.assertRaisesRegex(ValueError, "unsupported path"):
                pack(src, Path(tmp) / "store")
            with self.assertRaisesRegex(ValueError, "outside"):
                pack(src, src / "store")


if __name__ == "__main__":
    unittest.main()
