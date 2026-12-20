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
    def test_opencomposite_locks_vrpath_against_steam_overwrite_and_prefers_app_user(self):
        steam_sh = (HERE / "steam.sh").read_text(encoding="utf-8")
        with TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            prefix = root / "prefix"
            steam_dir = prefix / "drive_c/Program Files (x86)/Steam"
            (steam_dir / "steamapps/common/SteamVR").mkdir(parents=True)
            (steam_dir / "steamapps/common/SteamVR/steamxr_win64.json").write_text("{}", encoding="utf-8")
            (steam_dir / "config").mkdir(parents=True)
            (prefix / "drive_c/cranvr/steamvr").mkdir(parents=True)
            (prefix / "drive_c/cranvr/steamvr/driver.vrdrivermanifest").write_text("{}", encoding="utf-8")
            (prefix / "drive_c/cranvr/opencomposite/bin").mkdir(parents=True)
            (prefix / "drive_c/cranvr/opencomposite/bin/vrclient_x64.dll").write_bytes(b"MZ")
            (prefix / "drive_c/cranvr/basalt").mkdir(parents=True)
            (prefix / "drive_c/cranvr/basalt/basalt_openxr.dll").write_bytes(b"MZ")
            (prefix / "drive_c/cranvr/basalt/basalt_openxr.json").write_text("{}", encoding="utf-8")
            # Alphabetically earlier unrelated user folder must not hijack the uid-1000 'app' profile.
            (prefix / "drive_c/users/alice").mkdir(parents=True)
            (prefix / "drive_c/users/app").mkdir(parents=True)

            sock_file = root / "slots.sock"
            ctrl_file = root / "control.txt"
            probe_out = root / "wine_probe.json"
            vrpath = prefix / "drive_c/users/app/AppData/Local/openvr/openvrpaths.vrpath"
            openvr_dir = vrpath.parent

            fake_host = bin_dir / "cranvr-nvenc-host"
            fake_host.write_text(
                f"#!/bin/bash\n"
                f"exec '{sys.executable}' -c 'import os,socket,sys,time\n"
                f"if os.path.exists(sys.argv[1]): os.unlink(sys.argv[1])\n"
                f"s=socket.socket(socket.AF_UNIX); s.bind(sys.argv[1]); s.listen(1)\n"
                f"open(sys.argv[2],\"w\").write(\"12345 token\\n\"); time.sleep(30)' '{sock_file}' '{ctrl_file}'\n",
                encoding="utf-8",
            )
            fake_host.chmod(0o755)
            fake_wine = bin_dir / "wine"
            fake_wine.write_text(
                f"#!/bin/bash\n"
                f"if [[ $1 == explorer.exe && ${{PROBE_VRPATH_LOCK:-0}} == 1 ]]; then\n"
                f"  '{sys.executable}' - '{vrpath}' '{probe_out}' <<'PY'\n"
                f"import json, os, stat, sys\n"
                f"from pathlib import Path\n"
                f"vp = Path(sys.argv[1])\n"
                f"out = Path(sys.argv[2])\n"
                f"dir_mode = stat.S_IMODE(vp.parent.stat().st_mode)\n"
                f"file_mode = stat.S_IMODE(vp.stat().st_mode)\n"
                f"overwrite_blocked = False\n"
                f"rename_blocked = False\n"
                f"if os.geteuid() != 0:\n"
                f"    try:\n"
                f"        vp.write_text('steamvr', encoding='utf-8')\n"
                f"    except PermissionError:\n"
                f"        overwrite_blocked = True\n"
                f"    try:\n"
                f"        tmp = vp.with_suffix('.tmp')\n"
                f"        tmp.write_text('steamvr', encoding='utf-8')\n"
                f"        tmp.replace(vp)\n"
                f"    except PermissionError:\n"
                f"        rename_blocked = True\n"
                f"else:\n"
                f"    overwrite_blocked = True\n"
                f"    rename_blocked = True\n"
                f"out.write_text(json.dumps({{\n"
                f"    'dir_mode': dir_mode,\n"
                f"    'file_mode': file_mode,\n"
                f"    'overwrite_blocked': overwrite_blocked,\n"
                f"    'rename_blocked': rename_blocked,\n"
                f"    'runtime': json.loads(vp.read_text(encoding='utf-8'))['runtime'],\n"
                f"}}), encoding='utf-8')\n"
                f"PY\n"
                f"fi\n"
                f"exit 0\n",
                encoding="utf-8",
            )
            fake_wine.chmod(0o755)
            fake_ws = bin_dir / "wineserver"
            fake_ws.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
            fake_ws.chmod(0o755)

            script = root / "steam.sh"
            script.write_text(steam_sh.replace("/usr/bin/cranvr-nvenc-host", str(fake_host)), encoding="utf-8")
            script.chmod(0o755)

            for tool in ("bash", "chmod", "sleep", "rm", "mkdir"):
                src = Path("/bin") / tool
                if not src.exists():
                    src = Path("/usr/bin") / tool
                if src.exists() and not (bin_dir / tool).exists():
                    (bin_dir / tool).symlink_to(src)

            env = {
                "PATH": str(bin_dir),
                "WINEPREFIX": str(prefix),
                "CRANOS_VENUS": "1",
                "CRANOS_NVENC_DEVICE": "/dev/null",
                "CRANOS_VR_PORT": "9950",
                "CRANVR_SLOT_SOCKET": str(sock_file),
                "CRANVR_CONTROL_FILE": str(ctrl_file),
                "CRANVR_OPENVR": "opencomposite",
            }
            res = subprocess.run(
                ["bash", str(script)],
                text=True,
                capture_output=True,
                env=dict(env, PROBE_VRPATH_LOCK="1"),
                timeout=8,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertFalse((prefix / "drive_c/users/alice/AppData/Local/openvr/openvrpaths.vrpath").exists())
            probe = json.loads(probe_out.read_text(encoding="utf-8"))
            self.assertEqual(probe["file_mode"], 0o444, probe)
            self.assertEqual(probe["dir_mode"], 0o555, probe)
            self.assertTrue(probe["overwrite_blocked"], probe)
            self.assertTrue(probe["rename_blocked"], probe)
            self.assertEqual(probe["runtime"], [r"C:\cranvr\opencomposite"], probe)
            # Cleanup restores owner write permission on exit.
            self.assertTrue(bool(stat.S_IMODE(openvr_dir.stat().st_mode) & 0o200))
            self.assertTrue(bool(stat.S_IMODE(vrpath.stat().st_mode) & 0o200))

            # Even if a hard-killed OpenComposite session left vrpath read-only, switching to SteamVR self-heals.
            vrpath.chmod(0o444)
            openvr_dir.chmod(0o555)
            res_svr = subprocess.run(
                ["bash", str(script)],
                text=True,
                capture_output=True,
                env=dict(env, CRANVR_OPENVR="steamvr"),
                timeout=8,
            )
            self.assertEqual(res_svr.returncode, 0, res_svr.stderr)
            parsed_svr = json.loads(vrpath.read_text(encoding="utf-8"))
            self.assertEqual(
                parsed_svr["runtime"],
                [r"C:\Program Files (x86)\Steam\steamapps\common\SteamVR"],
            )
            self.assertEqual(parsed_svr["external_drivers"], [r"C:\cranvr\steamvr"])

    def test_direct_vr_launch_waits_for_fresh_steam_logon_without_wc(self):
        steam_sh = (HERE / "steam.sh").read_text(encoding="utf-8")
        with TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            prefix = root / "prefix"
            steam_dir = prefix / "drive_c/Program Files (x86)/Steam"
            logs_dir = steam_dir / "logs"
            logs_dir.mkdir(parents=True)
            game_dir = steam_dir / "steamapps/common/Beat Saber"
            (game_dir / "Beat Saber_Data").mkdir(parents=True)
            game_exe = game_dir / "Beat Saber.exe"
            game_exe.write_bytes(b"MZ")
            (prefix / "drive_c/cranvr/opencomposite/bin").mkdir(parents=True)
            (prefix / "drive_c/cranvr/opencomposite/bin/vrclient_x64.dll").write_bytes(b"MZ")
            (prefix / "drive_c/cranvr/basalt").mkdir(parents=True)
            (prefix / "drive_c/cranvr/basalt/basalt_openxr.dll").write_bytes(b"MZ")
            (prefix / "drive_c/cranvr/basalt/basalt_openxr.json").write_text("{}", encoding="utf-8")
            (prefix / "drive_c/users/app").mkdir(parents=True)

            # Pre-seed stale session logs containing a prior OK logon; steam.sh must ignore them
            # even when `wc` is absent from PATH (matching minimal guest images).
            conn_log = logs_dir / "connection_log.txt"
            conn_log.write_text(
                "[old] RecvMsgClientLogOnResponse() : [U:1:999] 'OK'\n",
                encoding="utf-8",
            )

            sock_file = root / "slots.sock"
            ctrl_file = root / "control.txt"
            probe_out = root / "game_probe.json"
            fake_host = bin_dir / "cranvr-nvenc-host"
            fake_host.write_text(
                f"#!/bin/bash\n"
                f"exec '{sys.executable}' -c 'import os,socket,sys,time\n"
                f"if os.path.exists(sys.argv[1]): os.unlink(sys.argv[1])\n"
                f"s=socket.socket(socket.AF_UNIX); s.bind(sys.argv[1]); s.listen(1)\n"
                f"open(sys.argv[2],\"w\").write(\"12345 token\\n\"); time.sleep(30)' '{sock_file}' '{ctrl_file}'\n",
                encoding="utf-8",
            )
            fake_host.chmod(0o755)
            fake_wine = bin_dir / "wine"
            fake_wine.write_text(
                f"#!/bin/bash\n"
                f"if [[ $1 == *steam.exe && $2 == -silent ]]; then\n"
                f"  printf '[new] CCMInterface::SetSteamID( [U:1:123456] )\\n' >> '{conn_log}'\n"
                f"  sleep 0.6\n"
                f"  printf \"%s\\n\" \"[new] RecvMsgClientLogOnResponse() : [U:1:123456] 'OK'\" >> '{conn_log}'\n"
                f"  exit 0\n"
                f"fi\n"
                f"if [[ $1 == *'Beat Saber.exe' ]]; then\n"
                f"  '{sys.executable}' - '{conn_log}' '{probe_out}' \"$@\" <<'PY'\n"
                f"import json, os, sys\n"
                f"conn = open(sys.argv[1], encoding='utf-8').read()\n"
                f"out = sys.argv[2]\n"
                f"args = sys.argv[3:]\n"
                f"open(out, 'w', encoding='utf-8').write(json.dumps({{\n"
                f"    'args': args,\n"
                f"    'seen_new_ok': '[new] RecvMsgClientLogOnResponse()' in conn,\n"
                f"    'steam_app_id': os.environ.get('SteamAppId'),\n"
                f"    'steam_game_id': os.environ.get('SteamGameId'),\n"
                f"    'cranvr_game': os.environ.get('CRANVR_GAME'),\n"
                f"    'overrides': os.environ.get('WINEDLLOVERRIDES'),\n"
                f"    'dxvk_slots': os.environ.get('CRANVR_DXVK_SLOTS'),\n"
                f"}}))\n"
                f"PY\n"
                f"fi\n"
                f"exit 0\n",
                encoding="utf-8",
            )
            fake_wine.chmod(0o755)
            fake_ws = bin_dir / "wineserver"
            fake_ws.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
            fake_ws.chmod(0o755)

            script = root / "steam.sh"
            script.write_text(steam_sh.replace("/usr/bin/cranvr-nvenc-host", str(fake_host)), encoding="utf-8")
            script.chmod(0o755)

            for tool in ("bash", "chmod", "sleep", "rm", "mkdir", "tail"):
                src = Path("/bin") / tool
                if not src.exists():
                    src = Path("/usr/bin") / tool
                if src.exists() and not (bin_dir / tool).exists():
                    (bin_dir / tool).symlink_to(src)

            env = {
                "PATH": str(bin_dir),
                "WINEPREFIX": str(prefix),
                "CRANOS_VENUS": "1",
                "CRANOS_NVENC_DEVICE": "/dev/null",
                "CRANOS_VR_PORT": "9950",
                "CRANVR_SLOT_SOCKET": str(sock_file),
                "CRANVR_CONTROL_FILE": str(ctrl_file),
                "CRANVR_OPENVR": "opencomposite",
                "CRANVR_LAUNCH_APPID": "620980",
                "CRANVR_LAUNCH_INSTALLDIR": "Beat Saber",
                "CRANVR_LAUNCH_EXE": "Beat Saber.exe",
            }
            res = subprocess.run(["bash", str(script)], text=True, capture_output=True, env=env, timeout=15)
            self.assertEqual(res.returncode, 0, res.stderr)
            probe = json.loads(probe_out.read_text(encoding="utf-8"))
            self.assertTrue(probe["seen_new_ok"], probe)
            self.assertEqual(probe["steam_app_id"], "620980", probe)
            self.assertEqual(probe["steam_game_id"], "620980", probe)
            self.assertEqual(probe["cranvr_game"], "Beat Saber.exe", probe)
            self.assertEqual(probe["dxvk_slots"], "1", probe)
            self.assertIn("gameoverlayrenderer64=d", probe["overrides"] or "", probe)
            self.assertIn("-screen-fullscreen", probe["args"], probe)
            self.assertNotIn("explorer.exe", probe["args"][0], probe)


if __name__ == "__main__":
    unittest.main()
