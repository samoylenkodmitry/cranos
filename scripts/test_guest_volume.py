"""Host checks for opt-in Linux storage. Never open an existing file for writing."""
import os
from pathlib import Path
import struct
import tempfile
import unittest

from make_guest_volume import create
from linux_app.build import Image, bind_homes


class Volume(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
