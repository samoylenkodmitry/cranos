"""Private image export tests with synthetic package and library files."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zlib import crc32

from steam_client import INDEX, WEBHELPER, install, install_game


class Export(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "source"
        self.out = Path(tmp.name) / "guest"
        index = self.root / INDEX
        index.parent.mkdir(parents=True)
        index.with_suffix(".manifest").write_bytes(b"manifest")
        rows = ["public\\html\\,-1;0;0"]
        for name in [Path("steam.exe"), Path("SteamUI.dll"), WEBHELPER]:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            data = name.name.encode()
            path.write_bytes(data)
            rows.append(f"{name},{len(data)};0;{crc32(data)}")
        index.write_text("\n".join(rows))
        (self.root / "config").mkdir()
        (self.root / "config/loginusers.vdf").write_bytes(b"private")
        (self.root / "ssfn123456").write_bytes(b"private")

    def test_export_keeps_empty_directories_and_excludes_local_state(self):
        helper = self.root / WEBHELPER
        helper.rename(helper.with_suffix(".basalt-original.exe"))
        helper.write_bytes(b"adapter")
        install(self.root, self.out)
        self.assertEqual((self.out / WEBHELPER).read_bytes(), b"steamwebhelper.exe")
        self.assertTrue((self.out / "public/html").is_dir())
        self.assertFalse((self.out / "config").exists())
        self.assertFalse((self.out / "ssfn123456").exists())
        with self.assertRaises(ValueError):
            install(self.root, self.out)

    def test_partial_update_and_indirect_files_leave_no_export(self):
        exe = self.root / "steam.exe"
        exe.write_bytes(b"steam.???")
        with self.assertRaises(ValueError):
            install(self.root, self.out)
        self.assertFalse(self.out.exists())
        exe.unlink()
        exe.symlink_to(self.root / "config/loginusers.vdf")
        with self.assertRaises(ValueError):
            install(self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_reject_unexpected_paths(self):
        index = self.root / INDEX
        for name in ["../escape", "/outside", "C:/escape", "config/loginusers.vdf", "userdata/test", "ssfn1"]:
            index.write_text(f"{name},-1;0;0")
            with self.assertRaises(ValueError):
                install(self.root, self.out)
            self.assertFalse(self.out.exists())

    def test_library_stages_one_game_without_account_or_launch_options(self):
        files = self.root / "common/Example"
        files.mkdir(parents=True)
        (files / "Example.exe").write_bytes(b"example")
        manifest = self.root / "appmanifest_42.acf"
        manifest.write_text('''"AppState"
{
"appid" "42"
"Universe" "1"
"name" "Example"
"StateFlags" "4"
"installdir" "Example"
"LastOwner" "private"
"UserConfig" { "LaunchOptions" "private" }
"SizeOnDisk" "7"
"buildid" "999"
"InstalledDepots" { "43" { "manifest" "123" "size" "7" } }
}
''')
        link = files / "unexpected"
        link.symlink_to(self.root / "config")
        with self.assertRaises(ValueError):
            install_game(manifest, self.out)
        link.unlink()
        install_game(manifest, self.out)
        apps = self.out / "steamapps"
        content = (apps / manifest.name).read_text()
        self.assertNotIn("private", content)
        self.assertIn("InstalledDepots", content)
        self.assertEqual((apps / "common/Example/Example.exe").read_bytes(), b"example")


if __name__ == "__main__":
    unittest.main()
