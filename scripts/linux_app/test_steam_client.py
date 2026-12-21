"""Private image export and Steam OpenXR launch tests."""
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zlib import crc32

from steam_client import INDEX, WEBHELPER, install, install_game

HERE = Path(__file__).resolve().parent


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

    def test_library_stages_multiple_games_and_rejects_duplicates_or_case_collisions(self):
        def make_game(lib_root, appid, installdir, payload):
            files = lib_root / "common" / installdir
            files.mkdir(parents=True)
            (files / "game.bin").write_bytes(payload)
            manifest = lib_root / f"appmanifest_{appid}.acf"
            manifest.write_text(
                f'''"AppState"
{{
"appid" "{appid}"
"Universe" "1"
"name" "{installdir}"
"StateFlags" "4"
"installdir" "{installdir}"
"SizeOnDisk" "{len(payload)}"
"buildid" "100"
"InstalledDepots" {{ "{appid}1" {{ "manifest" "123" "size" "{len(payload)}" }} }}
}}
''',
                encoding="utf-8",
            )
            return manifest

        steamvr = make_game(self.root, 250820, "SteamVR", b"vr")
        beat_saber = make_game(self.root, 620980, "Beat Saber", b"saber")
        install_game(steamvr, self.out)
        install_game(beat_saber, self.out)
        apps = self.out / "steamapps"
        self.assertEqual((apps / "common/SteamVR/game.bin").read_bytes(), b"vr")
        self.assertEqual((apps / "common/Beat Saber/game.bin").read_bytes(), b"saber")
        self.assertTrue((apps / "appmanifest_250820.acf").is_file())
        self.assertTrue((apps / "appmanifest_620980.acf").is_file())
        with self.assertRaises(ValueError):
            install_game(steamvr, self.out)
        colliding = make_game(self.root / "second_lib", 999999, "steamvr", b"dup")
        with self.assertRaises(ValueError):
            install_game(colliding, self.out)

    def test_unity_openvr_game_requires_openvr_api_dll_under_plugins(self):
        game_dir = self.root / "common/Beat Saber"
        data_dir = game_dir / "Beat Saber_Data"
        data_dir.mkdir(parents=True)
        (game_dir / "Beat Saber.exe").write_bytes(b"MZ")
        (data_dir / "boot.config").write_text(
            "vr-enabled=1\nvr-device-list=OpenVR,Oculus\n",
            encoding="utf-8",
        )
        manifest = self.root / "appmanifest_620980.acf"
        manifest.write_text(
            '''"AppState"
{
"appid" "620980"
"Universe" "1"
"name" "Beat Saber"
"StateFlags" "4"
"installdir" "Beat Saber"
"SizeOnDisk" "1024"
"buildid" "100"
"InstalledDepots" { "620981" { "manifest" "123" "size" "1024" } }
}
''',
            encoding="utf-8",
        )
        # Missing Beat Saber_Data/Plugins/.../openvr_api.dll must fail closed before staging.
        with self.assertRaisesRegex(ValueError, "openvr_api.dll"):
            install_game(manifest, self.out)
        self.assertFalse((self.out / "steamapps/common/Beat Saber").exists())

        # Restoring Plugins/x86_64/openvr_api.dll allows staging cleanly.
        plugin = data_dir / "Plugins/x86_64/openvr_api.dll"
        plugin.parent.mkdir(parents=True)
        plugin.write_bytes(b"MZ-openvr")
        install_game(manifest, self.out)
        self.assertEqual(
            (self.out / "steamapps/common/Beat Saber/Beat Saber_Data/Plugins/x86_64/openvr_api.dll").read_bytes(),
            b"MZ-openvr",
        )


class SteamOpenXrRuntime(unittest.TestCase):
    def test_steam_sh_delegates_to_native_rust_cranvr_launcher(self):
        steam_sh = (HERE / "steam.sh").read_text(encoding="utf-8")
        with TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            probe_out = root / "host_probe.json"
            fake_host = bin_dir / "cranvr-nvenc-host"
            fake_host.write_text(
                f"#!/bin/bash\n"
                f"exec '{sys.executable}' - '{probe_out}' \"$@\" <<'PY'\n"
                f"import json, os, sys\n"
                f"out = sys.argv[1]\n"
                f"open(out, 'w', encoding='utf-8').write(json.dumps({{\n"
                f"    'argv': sys.argv[2:],\n"
                f"    'openvr': os.environ.get('CRANVR_OPENVR'),\n"
                f"    'appid': os.environ.get('CRANVR_LAUNCH_APPID'),\n"
                f"    'installdir': os.environ.get('CRANVR_LAUNCH_INSTALLDIR'),\n"
                f"    'exe': os.environ.get('CRANVR_LAUNCH_EXE'),\n"
                f"}}))\n"
                f"PY\n",
                encoding="utf-8",
            )
            fake_host.chmod(0o755)
            script = root / "steam.sh"
            script.write_text(
                steam_sh.replace("/usr/bin/cranvr-nvenc-host", str(fake_host)),
                encoding="utf-8",
            )
            script.chmod(0o755)
            env = {
                "PATH": f"{bin_dir}:/usr/bin:/bin",
                "WINEPREFIX": str(root / "prefix"),
                "CRANVR_OPENVR": "opencomposite",
                "CRANVR_LAUNCH_APPID": "620980",
                "CRANVR_LAUNCH_INSTALLDIR": "Beat Saber",
                "CRANVR_LAUNCH_EXE": "Beat Saber.exe",
            }
            res = subprocess.run(
                ["bash", str(script), "--extra-flag", "demo"],
                text=True,
                capture_output=True,
                env=env,
                timeout=8,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            probe = json.loads(probe_out.read_text(encoding="utf-8"))
            self.assertEqual(probe["argv"], ["launch", "--extra-flag", "demo"])
            self.assertEqual(probe["openvr"], "opencomposite")
            self.assertEqual(probe["appid"], "620980")
            self.assertEqual(probe["installdir"], "Beat Saber")
            self.assertEqual(probe["exe"], "Beat Saber.exe")

    def test_steam_sh_desktop_fallback_when_cranvr_host_absent(self):
        steam_sh = (HERE / "steam.sh").read_text(encoding="utf-8")
        with TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            prefix = root / "prefix"
            (prefix / "drive_c/Program Files (x86)/Steam").mkdir(parents=True)
            probe_out = root / "wine_probe.json"
            fake_wine = bin_dir / "wine"
            fake_wine.write_text(
                f"#!/bin/bash\n"
                f"exec '{sys.executable}' - '{probe_out}' \"$@\" <<'PY'\n"
                f"import json, sys\n"
                f"open(sys.argv[1], 'w', encoding='utf-8').write(json.dumps(sys.argv[2:]))\n"
                f"PY\n",
                encoding="utf-8",
            )
            fake_wine.chmod(0o755)
            script = root / "steam.sh"
            script.write_text(
                steam_sh.replace("/usr/bin/cranvr-nvenc-host", str(root / "missing-host")),
                encoding="utf-8",
            )
            script.chmod(0o755)
            env = {
                "PATH": f"{bin_dir}:/usr/bin:/bin",
                "WINEPREFIX": str(prefix),
                "CRANOS_VENUS": "1",
                "CRANOS_X11_GEOMETRY": "1280x720",
            }
            res = subprocess.run(
                ["bash", str(script), "-applaunch", "620980"],
                text=True,
                capture_output=True,
                env=env,
                timeout=8,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            argv = json.loads(probe_out.read_text(encoding="utf-8"))
            self.assertEqual(argv[:3], ["explorer.exe", "/desktop=Games,1280x720", "steam.exe"])
            self.assertIn("-cef-disable-gpu", argv)
            self.assertEqual(argv[-2:], ["-applaunch", "620980"])


if __name__ == "__main__":
    unittest.main()
