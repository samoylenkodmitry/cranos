"""Host checks for opt-in Linux storage. Never open an existing file for writing."""
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

from make_guest_volume import create, create_gpt
from linux_app.build import Image, bind_homes


class Volume(unittest.TestCase):
    @unittest.skipUnless(shutil.which("debugfs") and shutil.which("mkfs.ext4"), "requires e2fsprogs")
    def test_home_fixture_permissions_inside_ext4(self):
        from test_linux_homes import fixture

        with tempfile.TemporaryDirectory() as folder:
            private = Path(folder)
            apps = private / "tree/apps"
            apps.mkdir(parents=True, mode=0o755)
            for name in ("wine.sh", "calc.sh"):
                (apps / name).touch()
            # The fixture keeps the Chrome launcher of the image.
            shutil.copyfile(Path(__file__).with_name("linux_app") / "chrome.sh", apps / "chrome.sh")
            source = private / "source.img"
            subprocess.run(["mkfs.ext4", "-q", "-F", "-d", apps.parent, source, "16M"], check=True)
            for wine, expected in (
                (True, {"/apps/wine.sh": "0644"}),
                (False, {"/apps/chrome.sh": "0644", "/chrome.sh": "0644", "/apps/calc.sh": "0644",
                         "/storage.html": "0644", "/origin": "0755"}),
            ):
                with self.subTest(wine=wine), tempfile.TemporaryDirectory(dir=private) as stage:
                    old = os.umask(0o077)
                    try:
                        disk = fixture(Path(stage), source, wine)
                    finally:
                        os.umask(old)
                    self.assertEqual(disk.stat().st_mode & 0o077, 0)
                    for path, mode in expected.items():
                        report = subprocess.check_output(["debugfs", "-R", f"stat {path}", disk],
                                                         text=True, env={**os.environ, "LC_ALL": "C"})
                        self.assertRegex(report, rf"Mode:\s+{mode}\b", path)

    def test_private_host_umask_does_not_hide_guest_configuration(self):
        with tempfile.TemporaryDirectory() as folder:
            private = Path(folder)
            tree = private / "tree"
            old = os.umask(0o077)
            try:
                image = Image(tree)
                image.write("etc/resolv.conf", "nameserver 10.77.0.1\n")
                image.write("etc/fonts/fonts.conf", "font fixture")
                source = private / "keys"
                source.write_text("fixture")
                image.put(source, "etc/xdg/xfce4/keys.xml")
            finally:
                os.umask(old)
            self.assertEqual(private.stat().st_mode & 0o077, 0)
            for name in ("etc", "etc/fonts", "etc/xdg", "etc/xdg/xfce4"):
                self.assertEqual((tree / name).stat().st_mode & 0o777, 0o755)
            for name in ("etc/resolv.conf", "etc/fonts/fonts.conf", "etc/xdg/xfce4/keys.xml"):
                self.assertEqual((tree / name).stat().st_mode & 0o777, 0o644)

    def test_binding_does_not_change_other_entries(self):
        catalog = "desktop chrome+web Chrome\ndesktop shared+ram=2048 Group\n"
        uid = "10" * 16
        self.assertEqual(bind_homes(catalog, []), catalog)
        self.assertEqual(bind_homes(catalog, ["shared=" + uid]),
                         catalog.replace("2048 ", f"2048+home={uid} "))
        for bad in (["chrome=abc"], ["other=" + uid], ["chrome=" + "0" * 32],
                    ["chrome=" + uid, "shared=" + uid], ["shared=" + uid] * 2):
            with self.assertRaises(ValueError):
                bind_homes(catalog, bad)

    def test_format_and_exclusive_creation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "home.img"
            identity = create(path, 64)
            self.assertEqual(path.stat().st_size, 4096 + (64 << 20))
            self.assertEqual(path.stat().st_mode & 0o077, 0)
            with path.open("rb") as f:
                page = f.read(4096)
                f.seek(4096 + 1024 + 56)
                self.assertEqual(f.read(2), b"\x53\xef")
            self.assertEqual(page, struct.pack("<8s16sQ", b"CRANVOL1",
                                               bytes.fromhex(identity), 64 << 20).ljust(4096, b"\0"))
            for attempt in (path, Path(folder) / "link"):
                if attempt != path:
                    attempt.symlink_to(path)
                with self.assertRaises(FileExistsError):
                    create(attempt, 128)
            with path.open("rb") as f:
                self.assertEqual(f.read(4096), page)
            self.assertEqual(path.stat().st_size, 4096 + (64 << 20))

    def test_invalid_sizes_do_not_create_a_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "home.img"
            for mib in (-1, 0, 63, 65537):
                with self.assertRaises(ValueError):
                    create(path, mib)
            self.assertFalse(path.exists())

    def test_gpt_disk_roundtrips_through_runtime_and_rejects_corrupt_backup(self):
        repo_root = Path(__file__).resolve().parents[1]
        has_mkfs = shutil.which("mkfs.ext4") is not None
        for sector_size in (512, 4096):
            with self.subTest(sector_size=sector_size), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / f"gpt_{sector_size}.img"
                vols = create_gpt(
                    path,
                    [64, 128],
                    neighbor_mib=2,
                    sector_size=sector_size,
                    format_fs=has_mkfs,
                )
                self.assertEqual(len(vols), 2)
                self.assertEqual(path.stat().st_mode & 0o077, 0)
                with self.assertRaises(FileExistsError):
                    create_gpt(path, [64], sector_size=sector_size, format_fs=False)

                res = subprocess.run(
                    [
                        "cargo", "+nightly", "run", "-q", "-p", "cranos-runtime",
                        "--example", "gpt_volume_check", "--", str(path), str(sector_size),
                    ],
                    cwd=repo_root,
                    text=True,
                    capture_output=True,
                    check=True,
                )
                lines = res.stdout.strip().splitlines()
                self.assertEqual(len(lines), 2, lines)
                for idx, (vol_id, byte_start, _) in enumerate(vols):
                    expected_cap = (64 if idx == 0 else 128) << 20
                    self.assertEqual(lines[idx], f"{idx + 2} {vol_id} {byte_start} {expected_cap}")
                    if has_mkfs:
                        with path.open("rb") as f:
                            f.seek(byte_start + 4096 + 1024 + 56)
                            self.assertEqual(f.read(2), b"\x53\xef")

                # Flip one byte in the backup GPT header -> runtime parser must reject.
                with path.open("r+b") as f:
                    f.seek(-sector_size + 56, os.SEEK_END)
                    orig = f.read(1)
                    f.seek(-sector_size + 56, os.SEEK_END)
                    f.write(bytes([orig[0] ^ 0xFF]))
                bad = subprocess.run(
                    [
                        "cargo", "+nightly", "run", "-q", "-p", "cranos-runtime",
                        "--example", "gpt_volume_check", "--", str(path), str(sector_size),
                    ],
                    cwd=repo_root,
                    text=True,
                    capture_output=True,
                )
                self.assertNotEqual(bad.returncode, 0)

        with tempfile.TemporaryDirectory() as folder:
            too_many = Path(folder) / "too-many.img"
            with self.assertRaises(ValueError):
                create_gpt(too_many, [64] * 128, neighbor_mib=1, format_fs=False)
            self.assertFalse(too_many.exists())


if __name__ == "__main__":
    unittest.main()
