#!/usr/bin/env python3
"""Verify NVENC HVC device discovery and network fail-closed checks in scripts/linux_app/launch.sh."""
import contextlib
import io
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
LAUNCH_SH = (HERE / "launch.sh").read_text(encoding="utf-8")
NVENC_BLOCK = LAUNCH_SH[
    LAUNCH_SH.index("if [[ ${CRANOS_NVENC:-0}") : LAUNCH_SH.index("if [[ ${CRANOS_WEB:-0}")
]
NET_BLOCK = LAUNCH_SH[
    LAUNCH_SH.index("if [[ ${CRANOS_WEB:-0}") : LAUNCH_SH.index("session=(")
]


def run_net_block(root: Path, env_prefix: str) -> subprocess.CompletedProcess[str]:
    script = NET_BLOCK.replace("/mnt/net", f"{root}/mnt/net")
    return subprocess.run(
        ["bash", "-c", f"set -euo pipefail; {env_prefix}; {script}"],
        text=True,
        capture_output=True,
        env={"PATH": "/usr/bin:/bin"},
        timeout=5,
    )


def run_nvenc_block(root: Path, *, bus=False) -> subprocess.CompletedProcess[str]:
    script = re.sub(r"/(dev|sys)/(?=hvc|class/tty|class/virtio-ports|\$)", f"{root}/\\1/", NVENC_BLOCK)
    script = script.replace("/proc/iomem", str(root / "iomem")).replace(
        "/sys/kernel/debug", str(root / "debug"))
    prelude = (
        "set -euo pipefail; "
        "mount() { :; }; umount() { :; }; "
        f"CRANOS_VR_BUS={int(bus)}; "
        "chown() { :; }; chmod() { :; }; "
        "CRANOS_NVENC=1; "
    )
    return subprocess.run(
        ["bash", "-c", prelude + script + '\nprintf "%s\\n" "${CRANOS_NVENC_DEVICE:-}" "${CRANOS_VR_BUS_DEVICE:-}"'],
        text=True,
        capture_output=True,
        start_new_session=True,
        timeout=5,
    )


class ImageCatalogTests(unittest.TestCase):
    HOME = "ab" * 16

    def catalog(self, *modes, extra=()):
        # Exercise the builder on every host without copying installed packages.
        sys.path.insert(0, str(HERE))
        try:
            from build import parse_args
        finally:
            sys.path.pop(0)
        _, text = parse_args([
            "--out", "unused", "--web", "test", "--steam", ".", "--vcpus", "6", "--ram", "6144",
            "--home", "steam=" + self.HOME, "--vr-peer", "192.168.1.42",
            "--cranvr-nvenc-host", sys.executable, "--cranvr-vk-layer", ".",
            *modes, *extra,
        ])
        parsed = subprocess.run(
            ["cargo", "+nightly", "run", "-q", "-p", "cranos-runtime", "--example", "linux_catalog"],
            cwd=HERE.parents[1], input=text, text=True, capture_output=True, check=True,
        )
        scripts = [script for script in parsed.stdout.split("#!/usr/bin/bash\n")
                   if script.endswith("/mnt/launch.sh steam\n")]
        return text.splitlines(), scripts

    def test_guest_modules_stay_in_the_matching_release(self):
        from build import Image, parse_args
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            modules = root / "guest"
            tree = modules / "lib/modules/6.18-lts"
            tree.mkdir(parents=True)
            driver = tree / "tun.ko"
            driver.write_bytes(b"guest")
            image = Image(root / "app", modules)
            with patch("build.subprocess.check_output", return_value=str(driver)) as info:
                image.module("6.18-lts", "tun")
                self.assertEqual((root / "app/tun.ko").read_bytes(), b"guest")
                info.assert_called_once_with(
                    ["modinfo", "-b", str(modules), "-k", "6.18-lts", "-F", "filename", "tun"], text=True)
                info.return_value = "(builtin)"
                image.module("6.18-lts", "snd-aloop")
                self.assertFalse((root / "app/snd-aloop.ko").exists())
                (tree.parent / "6.19").symlink_to(root)
                for release in ("../other", "6.19", "6.20"):
                    with self.subTest(release=release), self.assertRaises(ValueError):
                        image.module(release, "tun")
                info.return_value = str(root / "host.ko")
                with self.assertRaisesRegex(ValueError, "outside"):
                    image.module("6.18-lts", "tun")
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(["--out", "unused", "--modules-root", td, "--direct-gpu", "6.18-lts"])

    def test_audio_modules_require_an_audio_consumer(self):
        sys.path.insert(0, str(HERE))
        try:
            from build import audio_release, parse_args
        finally:
            sys.path.pop(0)
        # An installed encoder alone never used to require snd-aloop.
        base = ["--out", "unused", "--web", "test", "--cranvr-nvenc-host", sys.executable]
        args, _ = parse_args(base)
        self.assertIsNone(audio_release(args))
        for flags in (["--audio", "test"], ["--wine", "test"], ["--steam", "."]):
            args, _ = parse_args(base + flags)
            self.assertEqual(audio_release(args), "test")

    def test_speaker_grant_skips_headset_entries(self):
        rows, scripts = self.catalog("--venus", ".", extra=("--audio", "test"))
        self.assertTrue(any(row.startswith("desktop chrome+") and "+audio" in row for row in rows))
        self.assertTrue(scripts)
        self.assertTrue(all("CRANOS_AUDIO" not in script for script in scripts))
        self.assertFalse(any("+audio" in row and "+vr=" in row for row in rows))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.catalog("--venus", ".", extra=("--audio", "different"))

    def test_gpu_catalog_matches_runtime(self):
        for flags, expected in (
            (("--direct-gpu",), ["direct"]),
            (("--venus", "."), ["venus"]),
            (("--direct-gpu", "--venus", "."), ["direct", "venus"]),
        ):
            with self.subTest(flags=flags):
                rows, scripts = self.catalog(*flags)
                steam = [row for row in rows if row.startswith("desktop steam+")]
                self.assertEqual(len(steam), len(expected))
                self.assertEqual(len(scripts), len(expected))
                for mode, row, script in zip(expected, steam, scripts):
                    self.assertIn("+ram=6144+vcpus=6", row)
                    self.assertIn("+render=" + mode, row)
                    self.assertIn("+home=" + self.HOME, row)
                    self.assertIn("export CRANOS_HOME=1", script)
                    self.assertIn("export CRANOS_VR_PORT=9950", script)
                    self.assertIn("export CRANOS_VR_UDP_PORTS=50000-50063", script)
                    self.assertEqual("export CRANOS_DIRECT_GPU=1" in script, mode == "direct")
                    self.assertEqual("export CRANOS_NVENC=1" in script, mode == "venus")
                self.assertFalse(any("+vr=" in r or "+home=" in r for r in rows if r not in steam))

    def test_vr_bus_grant_is_independent_of_steam_web_access(self):
        sys.path.insert(0, str(HERE))
        try:
            from build import parse_args
        finally:
            sys.path.pop(0)
        for online in (False, True):
            _, catalog = parse_args([
                "--out", "unused", "--steam", ".", "--venus", ".", "--vr-bus",
                "--cranvr-nvenc-host", sys.executable, "--share", "chrome,steam",
                "--web" if online else "--wine", "test",
            ])
            for row in catalog.splitlines():
                spec = row.split()[1]
                self.assertEqual("+nvenc+vrbus" in spec, spec.startswith(("steam+", "shared+")))
                self.assertEqual("+web" in spec, online and spec.startswith(("steam+", "chrome+")))
                self.assertNotIn("+vr=", spec)

    def test_openxr_direct_and_steamvr_share_home_in_catalog_roundtrip(self):
        # 1. --vr-peer path via self.catalog() (already passes --vr-peer and --home steam=...).
        rows, scripts = self.catalog(
            "--venus", ".", "--no-chrome",
            extra=("--openxr-direct", ".", "--steamvr-driver", "."),
        )
        steam_rows = [r for r in rows if r.split()[1].startswith("steam+")]
        self.assertEqual(len(steam_rows), 2, rows)
        self.assertTrue(any("+openvr=opencomposite" in r and "+home=" + self.HOME in r for r in steam_rows), steam_rows)
        self.assertTrue(any("+openvr=steamvr" in r and "+home=" + self.HOME in r for r in steam_rows), steam_rows)
        self.assertEqual(len(scripts), 2, scripts)
        self.assertTrue(any("export CRANVR_OPENVR=opencomposite\n" in s for s in scripts), scripts)
        self.assertTrue(any("export CRANVR_OPENVR=steamvr\n" in s for s in scripts), scripts)

        # 2. --vr-bus path with shared --home steam=... also roundtrips through cranos-runtime.
        sys.path.insert(0, str(HERE))
        try:
            from build import parse_args
        finally:
            sys.path.pop(0)
        _, vrbus_text = parse_args([
            "--out", "unused", "--web", "test", "--steam", ".", "--venus", ".", "--no-chrome",
            "--vcpus", "6", "--ram", "6144", "--vr-bus",
            "--cranvr-nvenc-host", sys.executable, "--cranvr-vk-layer", ".",
            "--openxr-direct", ".", "--steamvr-driver", ".", "--home", "steam=" + self.HOME,
        ])
        parsed = subprocess.run(
            ["cargo", "+nightly", "run", "-q", "-p", "cranos-runtime", "--example", "linux_catalog"],
            cwd=HERE.parents[1], input=vrbus_text, text=True, capture_output=True, check=True,
        )
        bus_scripts = [s for s in parsed.stdout.split("#!/usr/bin/bash\n") if s.endswith("/mnt/launch.sh steam\n")]
        self.assertEqual(len(bus_scripts), 2, bus_scripts)
        self.assertTrue(any("export CRANOS_VR_BUS=1\n" in s and "export CRANVR_OPENVR=opencomposite\n" in s for s in bus_scripts))
        self.assertTrue(any("export CRANOS_VR_BUS=1\n" in s and "export CRANVR_OPENVR=steamvr\n" in s for s in bus_scripts))

    def test_invalid_image_options_fail_before_staging(self):
        for flags, message in (
            (["--vr-bus"], "--vr-bus needs --venus"),
            (["--vr-bus", "--venus", "."], "--vr-bus needs --steam"),
            (["--vr-bus", "--vr-peer", "192.168.1.42"], "excludes --vr-peer"),
            (["--direct-gpu"], "guest kernel release"),
            (["--direct-gpu", "one", "--wine", "two"], "same kernel release"),
            (["--direct-gpu", "one", "--lavapipe", "."], "--lavapipe"),
            (["--direct-gpu", "one", "--venus-check"], "--venus-check needs --venus"),
            (["--direct-gpu", "one", "--nvenc-probe"], "--nvenc-probe needs --venus"),
            (["--direct-gpu", "one", "--vr-peer", "192.168.1.42"], "needs --cranvr-nvenc-host"),
            (["--nvenc-worker", sys.executable], "needs --direct-gpu"),
            (["--direct-gpu", "one", "--nvenc-worker", "."], "executable file"),
            (["--wineserver", sys.executable], "needs --wine or --steam"),
            (["--wine", "one", "--wineserver", "."], "executable file"),
            (["--ram", "257"], "even number"),
            (["--ram", "8194"], "even number"),
            (["--vcpus", "0"], "invalid choice"),
            (["--vcpus", "9"], "invalid choice"),
        ):
            with self.subTest(flags=flags):
                result = subprocess.run(
                    [sys.executable, str(HERE / "build.py"), "--out", "unused", *flags],
                    text=True, capture_output=True, timeout=5,
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(message, result.stderr)

    def test_six_and_eight_entry_catalog_roundtrip_and_limits(self):
        sys.path.insert(0, str(HERE))
        try:
            import build
        finally:
            sys.path.pop(0)
        # Six entries (2 Chrome + Calc + Wine + 2 Steam) roundtrip through build.py and cranos-runtime.
        rows6, scripts6 = self.catalog("--direct-gpu", "--venus", ".", extra=("--calculator",))
        self.assertEqual(len(rows6), 6)
        self.assertEqual(len(scripts6), 2)
        # Eight entries (add VenusCheck + NVENC probe) also roundtrip through the runtime parser.
        rows8, _ = self.catalog(
            "--direct-gpu", "--venus", ".",
            extra=("--calculator", "--venus-check", "--nvenc-probe"),
        )
        self.assertEqual(len(rows8), 8)
        # Max-entry (32) and over-limit (33) enforcement in the runtime parser.
        max_cat = "".join(f"img{i} app{i} App {i}\n" for i in range(build.MAX_CATALOG_ENTRIES))
        ok_max = subprocess.run(
            ["cargo", "+nightly", "run", "-q", "-p", "cranos-runtime", "--example", "linux_catalog"],
            cwd=HERE.parents[1], input=max_cat, text=True, capture_output=True,
        )
        self.assertEqual(ok_max.returncode, 0, ok_max.stderr)
        over_cat = max_cat + "over extra Overflow\n"
        bad_max = subprocess.run(
            ["cargo", "+nightly", "run", "-q", "-p", "cranos-runtime", "--example", "linux_catalog"],
            cwd=HERE.parents[1], input=over_cat, text=True, capture_output=True,
        )
        self.assertNotEqual(bad_max.returncode, 0)
        # Byte-limit enforcement in both builder and runtime parser.
        oversized = ("one a A\n" * 1) + (" " * (build.MAX_CATALOG_BYTES - 7))
        self.assertEqual(len(oversized.encode("utf-8")), build.MAX_CATALOG_BYTES + 1)
        bad_bytes = subprocess.run(
            ["cargo", "+nightly", "run", "-q", "-p", "cranos-runtime", "--example", "linux_catalog"],
            cwd=HERE.parents[1], input=oversized, text=True, capture_output=True,
        )
        self.assertNotEqual(bad_bytes.returncode, 0)
        orig_entries = build.MAX_CATALOG_ENTRIES
        orig_limit = build.MAX_CATALOG_BYTES
        try:
            build.MAX_CATALOG_ENTRIES = 1
            import io
            from contextlib import redirect_stderr
            err = io.StringIO()
            with redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                build.parse_args(["--out", "unused", "--calculator"])
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn("exceeds 1 entries", err.getvalue())
            build.MAX_CATALOG_ENTRIES = orig_entries
            build.MAX_CATALOG_BYTES = 16
            err = io.StringIO()
            with redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                build.parse_args(["--out", "unused", "--calculator"])
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn("exceeds 16 bytes", err.getvalue())
        finally:
            build.MAX_CATALOG_ENTRIES = orig_entries
            build.MAX_CATALOG_BYTES = orig_limit
        # Duplicate label and duplicate target rejection in the runtime parser.
        for dup in (
            "desktop a Same\ndesktop b Same\n",
            "desktop a+render=venus First\ndesktop a+render=venus Second\n",
        ):
            bad_dup = subprocess.run(
                ["cargo", "+nightly", "run", "-q", "-p", "cranos-runtime", "--example", "linux_catalog"],
                cwd=HERE.parents[1], input=dup, text=True, capture_output=True,
            )
            self.assertNotEqual(bad_dup.returncode, 0, dup)

    def test_chrome_uses_the_selected_wayland_renderer(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "etc").mkdir()
            chrome = (HERE / "chrome.sh").read_text().replace("/mnt/", td + "/")
            chrome = chrome.replace("/dev/dri/renderD128", "/dev/null")
            chrome = chrome.replace("/opt/google/chrome/chrome", "echo")
            for mode, wayland, core, opaque in (
                ("CRANOS_DIRECT_GPU", True, True, True),
                ("CRANOS_VENUS", True, True, True),
                ("CRANOS_VENUS", True, True, False),
                ("CRANOS_VENUS", False, True, True),
                ("CRANOS_VENUS", True, False, True),
            ):
                with self.subTest(mode=mode, wayland=wayland, core=core, opaque=opaque):
                    marker = root / "etc/cran-venus-core"
                    if core:
                        marker.touch()
                    else:
                        marker.unlink(missing_ok=True)
                    result = subprocess.run(
                        ["bash", "-c", chrome], text=True, capture_output=True, check=True,
                        env={"HOME": td, "CRANOS_WAYLAND": str(int(wayland)), mode: "1",
                             "CRANOS_VENUS_OPAQUE_FD": str(int(opaque))},
                    )
                    args = result.stdout.split()
                    self.assertIn("--ozone-platform=wayland" if wayland else "--ozone-platform=x11", args)
                    self.assertIn("--use-angle=vulkan", args)
                    venus_window = mode == "CRANOS_VENUS" and wayland
                    self.assertEqual("--double-buffer-compositing" in args, venus_window)
                    interop = venus_window and core and opaque
                    self.assertEqual("ForceEnableWebGpuInterop" in result.stdout, interop)
                    self.assertEqual("--use-webgpu-adapter=opengles" in args,
                                     mode == "CRANOS_VENUS" and not interop)
                    for forbidden in (
                        "--disable-extensions",
                        "--disable-default-apps",
                        "--disable-component-update",
                    ):
                        self.assertNotIn(forbidden, args)

    def test_both_renderers_start_steam_from_one_tree(self):
        _, scripts = self.catalog("--direct-gpu", "--venus", ".",
                                  extra=("--wineserver", sys.executable, "--nvenc-worker", sys.executable))
        direct, venus = scripts
        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            root = Path(td)
            for directory in ("bin", "mnt/apps", "dev/dri", "sys/class/tty", "tmp/.X11-unix",
                              "prefix/drive_c/Program Files (x86)/Steam"):
                (root / directory).mkdir(parents=True)
            for device in ("nvidiactl", "nvidia0", "nvidia-modeset", "nvidia-uvm", "dri/renderD128", "hvc0"):
                (root / "dev" / device).symlink_to("/dev/null")
            (root / "mnt/apps/steam.x11").touch()

            def install(file, body):
                path = root / file
                path.write_text(body)
                path.chmod(0o755)

            def guest_paths(body):
                return re.sub(r"/(?:mnt/|sys/class/|dev/(?=nvidia|hvc|dri|\$)|tmp/|usr/bin/)",
                              lambda m: str(root) + m[0].replace("/usr/bin/", "/bin/"), body)

            # Real Unix sockets let the compositor observe the encoder at process startup.
            server = f"#!{sys.executable}\n" + r'''
import os, socket, sys, time
from pathlib import Path
name = Path(sys.argv[0]).name
env = os.environ
tmp = Path(env["HOME"]) / "tmp"
if name == "cranos_nvenc_worker":
    target = sys.argv[2]
elif name == "wl_headless":
    target = tmp / "xwayland-0"
    (tmp / "display").write_text(env["VK_DRIVER_FILES"] + " " + env.get("CRANOS_NVENC_SOCKET", ""))
elif name == "Xwayland":
    target = tmp / ".X11-unix/X0"
else:
    target = sys.argv[sys.argv.index("--slot-socket") + 1]
    (tmp / "host").write_text(" ".join(sys.argv[1:]))
    Path(sys.argv[sys.argv.index("--control-file") + 1]).write_text("ready")
s = socket.socket(socket.AF_UNIX)
s.bind(str(target))
s.listen(1)
time.sleep(12)
'''
            for program in ("bin/cranos_nvenc_worker", "bin/cranvr-nvenc-host", "bin/Xwayland", "mnt/wl_headless"):
                install(program, server)
            install("bin/wine", '#!/bin/bash\ntest "$CRANVR_VK_LAYER" = 1 && touch "$HOME/tmp/started"\n')
            install("bin/wineserver", "#!/bin/bash\nexit 0\n")
            install("mnt/x11", "#!/bin/bash\nexec sleep 12\n")
            (root / "bin/bash").symlink_to("/bin/bash")
            install("mnt/apps/steam.sh", guest_paths((HERE / "steam.sh").read_text()))
            session = (HERE / "session.sh").read_text().replace('test "$UID" = 1000', ':')
            # macOS ships Bash 3 without wait -n.
            session = session.replace('wait -n ', 'wait "$client" || rc=$? # ') if sys.platform == "darwin" else session
            install("mnt/session.sh", guest_paths(session))
            gpu = LAUNCH_SH[LAUNCH_SH.index("if [[ ${CRANOS_DIRECT_GPU:-0}"):LAUNCH_SH.index("if [[ ${CRANOS_WEB:-0}")]
            env = {"HOME": td, "PATH": f"{td}/bin:/usr/bin:/bin", "XDG_RUNTIME_DIR": td + "/tmp",
                   "WINEPREFIX": td + "/prefix", "DISPLAY": ":0"}

            def launch(script):
                exports = "\n".join(line for line in script.splitlines() if line.startswith("export "))
                body = ("set -eu; chown() { :; }; chmod() { :; }; mknod() { exit 90; };\n"
                        + exports + "\n" + guest_paths(gpu)
                        + '\ntrap \'kill ${nvenc_worker_pid:-} 2>/dev/null || true\' EXIT\n'
                        + 'bash "$HOME/mnt/session.sh" "$HOME/mnt/apps/steam.sh"\n')
                return subprocess.run(["bash", "-c", body], env=env, text=True, capture_output=True, timeout=8)

            tmp = root / "tmp"
            for mode, script in (("direct", direct), ("venus", venus)):
                with self.subTest(mode=mode):
                    result = launch(script)
                    self.assertEqual(result.returncode, 0, (result.stderr, result.stdout))
                    self.assertTrue((tmp / "started").is_file())
                    driver = "nvidia" if mode == "direct" else "virtio"
                    socket_name = str(tmp / "cranos-nvenc.sock") if mode == "direct" else ""
                    self.assertEqual((tmp / "display").read_text(),
                                     f"/usr/share/vulkan/icd.d/{driver}_icd.json {socket_name}")
                    backend = f"--nvenc-socket {socket_name}" if mode == "direct" else f"--cranos-nvenc-device {td}/dev/hvc0"
                    self.assertTrue((tmp / "host").read_text().startswith(backend + " "))
                    for path in tmp.rglob("*"):
                        if not path.is_dir():
                            path.unlink()
            install("bin/cranos_nvenc_worker", "#!/bin/bash\nexit 1\n")
            self.assertEqual(launch(direct).returncode, 78)
            self.assertFalse((tmp / "display").exists())
            self.assertFalse((tmp / "started").exists())


class DisplayStartupTests(unittest.TestCase):
    def test_venus_session_uses_only_current_device_capabilities(self):
        session = (HERE / "session.sh").read_text().replace('test "$UID" = 1000', ':')
        session = session.replace("/dev/dri/renderD128", "/dev/null").replace("/usr/bin/bash", "/bin/bash")
        if sys.platform == "darwin":
            session = session.replace('wait -n ', 'wait "$client" || rc=$? # ')
        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            root = Path(td)
            (root / "etc").mkdir()
            (root / "etc/cran-venus-core").touch()
            compositor = root / "wl_headless"
            compositor.write_text(f"#!{sys.executable}\n" + """
import os, socket, time
from pathlib import Path
if os.environ["EXCHANGE"] == "1":
    Path(os.environ["CRANOS_WL_OPAQUE_FD_FILE"]).touch()
s = socket.socket(socket.AF_UNIX)
s.bind(os.environ["WAYLAND_DISPLAY"])
time.sleep(10)
""")
            compositor.chmod(0o755)
            session = session.replace("/mnt/", td + "/").replace("/tmp/output", td + "/output")
            for name, exchange in (("shared.sh", "1"), ("chrome.sh", "0")):
                # The second session must ignore the first session's positive marker.
                client = root / name
                client.write_text('echo "$CRANOS_VENUS_OPAQUE_FD"\n')
                result = subprocess.run(
                    ["bash", "-c", session, "session", str(client)], check=True,
                    env={"HOME": td, "XDG_RUNTIME_DIR": td, "EXCHANGE": exchange,
                         "CRANOS_VENUS": "1", "CRANOS_WAYLAND": "1"},
                    text=True, capture_output=True, timeout=6)
                self.assertEqual(result.stdout.strip(), exchange)

    def test_display_needs_a_live_process_and_socket(self):
        session = (HERE / "session.sh").read_text(encoding="utf-8")
        start = session.index("wait_for_display() {")
        gate = session[start:session.index("\n}", start) + 2]

        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            path = Path(td) / "display"

            def check(pid, expected, sleeps):
                script = (
                    "set -eu; count=0; sleep() { count=$((count+1)); }\n"
                    + gate + '\nrc=0; wait_for_display ' + pid + ' "$1" || rc=$?; echo "$rc $count"'
                )
                result = subprocess.run(["bash", "-c", script, "test", str(path)],
                                        capture_output=True, text=True, timeout=3, check=True)
                self.assertEqual(result.stdout.strip(), f"{expected} {sleeps}")

            check("$$", 1, 100)
            path.touch()
            check("$$", 1, 100)
            path.unlink()
            with socket.socket(socket.AF_UNIX) as display:
                display.bind(str(path))
                check("$$", 0, 0)
                check("9999999", 1, 0)


class LaunchNvencDiscoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # In a session without a controlling TTY, /dev/tty is a real character device whose open
        # fails (like unbacked hvc1..hvc7 returning ENODEV) while /dev/null opens cleanly.
        probe = subprocess.run(
            [
                "bash",
                "-c",
                "[[ -c /dev/tty && -c /dev/null ]] && ( : < /dev/null ) && ! ( : < /dev/tty ) 2>/dev/null",
            ],
            start_new_session=True,
            timeout=5,
        )
        if probe.returncode != 0:
            raise unittest.SkipTest("session lacks unopenable /dev/tty fixture support")

    def _make_hvc_tree(
        self,
        root: Path,
        nodes: dict[int, tuple[bool, str | None]],
    ) -> None:
        (root / "dev").mkdir()
        (root / "sys/class/tty").mkdir(parents=True)
        for idx, (live, addr_dir) in nodes.items():
            (root / f"dev/hvc{idx}").symlink_to("/dev/null" if live else "/dev/tty")
            tty_dir = root / f"sys/class/tty/hvc{idx}"
            tty_dir.mkdir()
            if addr_dir is not None:
                target = root / "sys/devices/platform" / addr_dir / f"virtio{idx}"
                target.mkdir(parents=True, exist_ok=True)
                (tty_dir / "device").symlink_to(target)

    def test_linux_618_eight_nodes_single_live_selects_live_device(self) -> None:
        for live_idx in (0, 4):
            with self.subTest(live_idx=live_idx), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                nodes = {i: (i == live_idx, None) for i in range(8)}
                self._make_hvc_tree(root, nodes)
                res = run_nvenc_block(root)
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertEqual(res.stdout.strip(), str(root / f"dev/hvc{live_idx}"))

    def test_linux_618_eight_nodes_zero_or_multiple_live_fail_closed(self) -> None:
        for live_set in (set(), {0, 3}, {0, 1, 2}):
            with self.subTest(live_set=live_set), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                nodes = {i: (i in live_set, None) for i in range(8)}
                self._make_hvc_tree(root, nodes)
                res = run_nvenc_block(root)
                self.assertEqual(res.returncode, 76, (res.stdout, res.stderr))

    def test_address_match_disambiguates_multiple_live_nodes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_hvc_tree(
                root,
                {
                    0: (True, "d0000000.virtio_mmio"),
                    1: (True, "d0005000.virtio_mmio"),
                    2: (False, None),
                },
            )
            res = run_nvenc_block(root)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(res.stdout.strip(), str(root / "dev/hvc1"))

    def test_dead_address_match_is_ignored_and_duplicate_live_match_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_hvc_tree(
                root,
                {
                    0: (False, "d0005000.virtio_mmio"),
                    1: (True, "d0005000.virtio_mmio"),
                },
            )
            res = run_nvenc_block(root)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(res.stdout.strip(), str(root / "dev/hvc1"))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_hvc_tree(
                root,
                {
                    0: (True, "d0005000.virtio_mmio"),
                    1: (True, "d0005000.virtio_mmio"),
                },
            )
            res = run_nvenc_block(root)
            self.assertEqual(res.returncode, 76, (res.stdout, res.stderr))

    def test_missing_dev_nodes_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "dev").mkdir()
            (root / "sys/class/tty").mkdir(parents=True)
            res = run_nvenc_block(root)
            self.assertEqual(res.returncode, 76, (res.stdout, res.stderr))

    def test_vr_bus_matches_console_roles_and_never_selects_a_single_live_tty(self):
        for addresses, ok in (
            (["d0006000", "other", "d0005000"], True),
            (["d0006000", "d0006000", "d0005000"], False),
            (["d0005000"], False),
            (["d0006000"], False),
            ([None, None], False),
        ):
            with self.subTest(addresses=addresses), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                self._make_hvc_tree(root, dict(enumerate((True, a) for a in addresses)))
                res = run_nvenc_block(root, bus=True)
                self.assertEqual(res.returncode, 0 if ok else 76, res.stderr)
                if ok:
                    self.assertEqual(res.stdout.split(), [str(root / "dev/hvc2"), str(root / "dev/hvc0")])
                self.assertEqual(run_net_block(root, "CRANOS_VR_BUS=1").returncode, 0)

    def test_parentless_ttys_resolve_from_platform_resources_in_either_order(self):
        for terminals in ((1, 2), (2, 1), (1, 1), (3, 2)):
            with self.subTest(terminals=terminals), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                self._make_hvc_tree(root, {i: (i < 2, None) for i in range(8)})
                (root / "iomem").write_text(
                    "  d0005000-d0005fff : virtio-mmio.4\n"
                    "    d0005000-d0005fff : virtio-mmio.4 virtio-mmio.4\n"
                    "  d0006000-d0006fff : virtio-mmio.5\n")
                ports = root / "sys/class/virtio-ports"
                debug = root / "debug/virtio-ports"
                ports.mkdir()
                debug.mkdir(parents=True)
                for index, terminal in enumerate(terminals):
                    name = f"vport{index}p0"
                    device = root / f"virtio-mmio.{index+4}/virtio{index}/virtio-ports/{name}"
                    device.mkdir(parents=True)
                    (ports / name).symlink_to(device)
                    (debug / name).write_text(f"is_console: yes\nconsole_vtermno: {terminal}\n")
                res = run_nvenc_block(root, bus=True)
                if set(terminals) == {1, 2}:
                    self.assertEqual(res.returncode, 0, res.stderr)
                    self.assertEqual(res.stdout.split(), [str(root / f"dev/hvc{n-1}") for n in terminals])
                else:
                    self.assertEqual(res.returncode, 76, res.stderr)

    def test_vr_network_guard_requires_executable_net_helper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "mnt").mkdir()
            for env_prefix, expected in (
                ("CRANOS_WEB=1", 77),
                ("CRANOS_VR_PORT=9950", 77),
                ("CRANOS_WEB=0", 0),
            ):
                with self.subTest(env_prefix=env_prefix):
                    res = run_net_block(root, env_prefix)
                    self.assertEqual(res.returncode, expected, (res.stdout, res.stderr))

    def test_vr_network_brings_up_usb0_alongside_or_without_cran0(self) -> None:
        # Case 1: dual-interface helper delayed between usb0 and cran0 registration must wait
        # for CRANOS_NET_READY and configure both cran0 (with default route) and usb0.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "mnt").mkdir()
            (root / "sys/class/net").mkdir(parents=True)
            ready_file = root / "net.ready"
            net_stub = root / "mnt/net"
            net_stub.write_text(
                f"#!/bin/sh\n"
                f"mkdir -p '{root}/sys/class/net/usb0'\n"
                f"sleep 0.15\n"
                f"mkdir -p '{root}/sys/class/net/cran0'\n"
                f": > \"$CRANOS_NET_READY\"\n"
                f"exec sleep 5\n",
                encoding="utf-8",
            )
            net_stub.chmod(0o755)
            script = (
                NET_BLOCK.replace("/mnt/net", f"{root}/mnt/net")
                .replace("/sys/class/net", f"{root}/sys/class/net")
            )
            prelude = (
                "set -euo pipefail; "
                "ip() { printf '%s\\n' \"$*\"; }; "
                "trap 'kill \"${network:-}\" 2>/dev/null || true' EXIT; "
                f"CRANOS_NET_READY='{ready_file}'; "
                "CRANOS_VR_PORT=9950; "
            )
            res = subprocess.run(
                ["bash", "-c", prelude + script],
                text=True,
                capture_output=True,
                env={"PATH": "/usr/bin:/bin"},
                timeout=5,
            )
            self.assertEqual(res.returncode, 0, (res.stdout, res.stderr))
            lines = res.stdout.splitlines()
            self.assertIn("addr add 10.77.0.2/30 dev cran0", lines)
            self.assertIn("link set cran0 up", lines)
            self.assertIn("route add default dev cran0", lines)
            self.assertIn("link set usb0 up", lines)

        # Case 2: USB-only helper publishes readiness with usb0 only.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "mnt").mkdir()
            (root / "sys/class/net").mkdir(parents=True)
            ready_file = root / "net.ready"
            net_stub = root / "mnt/net"
            net_stub.write_text(
                f"#!/bin/sh\n"
                f"mkdir -p '{root}/sys/class/net/usb0'\n"
                f": > \"$CRANOS_NET_READY\"\n"
                f"exec sleep 5\n",
                encoding="utf-8",
            )
            net_stub.chmod(0o755)
            script = (
                NET_BLOCK.replace("/mnt/net", f"{root}/mnt/net")
                .replace("/sys/class/net", f"{root}/sys/class/net")
            )
            prelude = (
                "set -euo pipefail; "
                "ip() { printf '%s\\n' \"$*\"; }; "
                "trap 'kill \"${network:-}\" 2>/dev/null || true' EXIT; "
                f"CRANOS_NET_READY='{ready_file}'; "
                "CRANOS_VR_PORT=9950; "
            )
            res = subprocess.run(
                ["bash", "-c", prelude + script],
                text=True,
                capture_output=True,
                env={"PATH": "/usr/bin:/bin"},
                timeout=5,
            )
            self.assertEqual(res.returncode, 0, (res.stdout, res.stderr))
            lines = res.stdout.splitlines()
            self.assertIn("link set usb0 up", lines)
            self.assertNotIn("link set cran0 up", lines)

        # Case 3: legacy helper creates only cran0 and never writes CRANOS_NET_READY.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "mnt").mkdir()
            (root / "sys/class/net").mkdir(parents=True)
            ready_file = root / "net.ready"
            net_stub = root / "mnt/net"
            net_stub.write_text(
                f"#!/bin/sh\n"
                f"mkdir -p '{root}/sys/class/net/cran0'\n"
                f"exec sleep 5\n",
                encoding="utf-8",
            )
            net_stub.chmod(0o755)
            script = (
                NET_BLOCK.replace("/mnt/net", f"{root}/mnt/net")
                .replace("/sys/class/net", f"{root}/sys/class/net")
            )
            prelude = (
                "set -euo pipefail; "
                "ip() { printf '%s\\n' \"$*\"; }; "
                "trap 'kill \"${network:-}\" 2>/dev/null || true' EXIT; "
                f"CRANOS_NET_READY='{ready_file}'; "
                "CRANOS_WEB=1; "
            )
            res = subprocess.run(
                ["bash", "-c", prelude + script],
                text=True,
                capture_output=True,
                env={"PATH": "/usr/bin:/bin"},
                timeout=5,
            )
            self.assertEqual(res.returncode, 0, (res.stdout, res.stderr))
            lines = res.stdout.splitlines()
            self.assertIn("link set cran0 up", lines)
            self.assertNotIn("link set usb0 up", lines)

        # Case 4: helper stays alive but creates neither cran0 nor usb0 -> must fail closed.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "mnt").mkdir()
            (root / "sys/class/net").mkdir(parents=True)
            ready_file = root / "net.ready"
            net_stub = root / "mnt/net"
            net_stub.write_text("#!/bin/sh\nexec sleep 10\n", encoding="utf-8")
            net_stub.chmod(0o755)
            script = (
                NET_BLOCK.replace("/mnt/net", f"{root}/mnt/net")
                .replace("/sys/class/net", f"{root}/sys/class/net")
                .replace("sleep .03", "sleep .005")
            )
            prelude = (
                "set -euo pipefail; "
                "ip() { printf '%s\\n' \"$*\"; }; "
                "trap 'kill \"${network:-}\" 2>/dev/null || true' EXIT; "
                f"CRANOS_NET_READY='{ready_file}'; "
                "CRANOS_VR_PORT=9950; "
            )
            res = subprocess.run(
                ["bash", "-c", prelude + script],
                text=True,
                capture_output=True,
                env={"PATH": "/usr/bin:/bin"},
                timeout=5,
            )
            self.assertEqual(res.returncode, 11, (res.stdout, res.stderr))

        # Case 5: helper creates usb0 but stalls without publishing CRANOS_NET_READY -> fail closed.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "mnt").mkdir()
            (root / "sys/class/net").mkdir(parents=True)
            ready_file = root / "net.ready"
            net_stub = root / "mnt/net"
            net_stub.write_text(
                f"#!/bin/sh\nmkdir -p '{root}/sys/class/net/usb0'\nexec sleep 10\n",
                encoding="utf-8",
            )
            net_stub.chmod(0o755)
            script = (
                NET_BLOCK.replace("/mnt/net", f"{root}/mnt/net")
                .replace("/sys/class/net", f"{root}/sys/class/net")
                .replace("sleep .03", "sleep .005")
            )
            prelude = (
                "set -euo pipefail; "
                "ip() { printf '%s\\n' \"$*\"; }; "
                "trap 'kill \"${network:-}\" 2>/dev/null || true' EXIT; "
                f"CRANOS_NET_READY='{ready_file}'; "
                "CRANOS_VR_PORT=9950; "
            )
            res = subprocess.run(
                ["bash", "-c", prelude + script],
                text=True,
                capture_output=True,
                env={"PATH": "/usr/bin:/bin"},
                timeout=5,
            )
            self.assertEqual(res.returncode, 11, (res.stdout, res.stderr))

    def test_build_py_vr_layer_and_driver_flag_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dummy = Path(td) / "dummy"
            dummy.mkdir()
            dummy_bin = Path(td) / "dummy_host"
            dummy_bin.write_bytes(b"")
            dummy_file = Path(td) / "wtsapi32.dll"
            dummy_file.write_bytes(b"MZ")
            for extra, msg in (
                (["--cranvr-vk-layer", str(dummy)], "--cranvr-vk-layer needs --venus"),
                (["--steamvr-driver", str(dummy)], "--steamvr-driver needs --wine or --steam"),
                (["--vr-peer", "192.168.1.42"], "--vr-peer needs --venus"),
                (["--venus", str(dummy), "--vr-peer", "192.168.1.42"], "--vr-peer needs --cranvr-nvenc-host"),
                (
                    ["--venus", str(dummy), "--cranvr-nvenc-host", str(dummy_bin), "--vr-peer", "192.168.1.42"],
                    "--vr-peer needs --wine or --steam",
                ),
                (
                    [
                        "--venus", str(dummy), "--cranvr-nvenc-host", str(dummy_bin),
                        "--wine", "6.18.0-test", "--vr-peer", "8.8.8.8",
                    ],
                    "VR peer must be a unicast RFC1918 LAN IPv4 address",
                ),
                (["--wine-wts-dll", str(dummy_file)], "--wine-wts-dll needs --wine or --steam"),
                (
                    ["--wine", "6.18.0-test", "--wine-wts-dll", str(Path(td) / "missing.dll")],
                    "missing --wine-wts-dll file",
                ),
            ):
                with self.subTest(extra=extra):
                    res = subprocess.run(
                        ["python3", str(HERE / "build.py"), "--out", str(Path(td) / "out.img"), *extra],
                        text=True,
                        capture_output=True,
                        timeout=5,
                    )
                    self.assertNotEqual(res.returncode, 0)
                    self.assertIn(msg, res.stderr)

    def _packaged_path(self, bin_dir: Path) -> str:
        # Expose only tools actually packaged by build.py (no seq, no full host /usr/bin).
        for tool in ("bash", "chmod", "sleep", "rm", "mkdir"):
            src = Path("/bin") / tool
            if not src.exists():
                src = Path("/usr/bin") / tool
            if src.exists() and not (bin_dir / tool).exists():
                (bin_dir / tool).symlink_to(src)
        return str(bin_dir)

    def test_steam_sh_launches_cranvr_nvenc_host_and_exports_vr_env(self) -> None:
        steam_sh = (HERE / "steam.sh").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            prefix = root / "prefix"
            (prefix / "drive_c/Program Files (x86)/Steam").mkdir(parents=True)
            log_file = root / "calls.log"
            sock_file = root / "slots.sock"
            ctrl_file = root / "control.txt"

            fake_host = bin_dir / "cranvr-nvenc-host"
            fake_host.write_text(
                f"#!/bin/bash\n"
                f"printf 'HOST:%s\\n' \"$*\" >> '{log_file}'\n"
                f"sleep 0.2\n"
                f"exec '{sys.executable}' -c 'import socket,sys,time; s=socket.socket(socket.AF_UNIX); s.bind(sys.argv[1]); s.listen(1); open(sys.argv[2],\"w\").write(\"12345 token\\n\"); time.sleep(30)' '{sock_file}' '{ctrl_file}'\n",
                encoding="utf-8",
            )
            fake_host.chmod(0o755)

            fake_wine = bin_dir / "wine"
            fake_wine.write_text(
                f"#!/bin/bash\n"
                f"printf 'WINE:layer=%s sock=%s ctrl=%s debug=%s config=%s\\n' "
                f"\"${{CRANVR_VK_LAYER:-}}\" \"${{CRANVR_SLOT_SOCKET:-}}\" "
                f"\"${{BASALT_CONTROL:-}}\" \"${{DXVK_DEBUG:-}}\" \"${{DXVK_CONFIG:-}}\" >> '{log_file}'\n",
                encoding="utf-8",
            )
            fake_wine.chmod(0o755)

            fake_ws = bin_dir / "wineserver"
            fake_ws.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
            fake_ws.chmod(0o755)

            patched = steam_sh.replace("/usr/bin/cranvr-nvenc-host", str(fake_host))
            script = root / "steam.sh"
            script.write_text(patched, encoding="utf-8")
            profile = "[vrserver.exe];dxvk.enableDebugUtils=True"
            existing = "dxgi.syncInterval=2;[other.exe];dxvk.enableDebugUtils=False"
            long_config = "dxgi.syncInterval=2;" * 12
            for extra, debug, config in (
                ({}, "", profile),
                ({"CRANOS_VR_BUS_DEVICE": "/dev/zero"}, "", profile),
                ({"DXVK_CONFIG": existing}, "", existing + ";" + profile),
                ({"DXVK_DEBUG": "capture"}, "capture", profile),
                ({"DXVK_CONFIG": long_config}, "markers", long_config),
            ):
                sock_file.unlink(missing_ok=True)
                ctrl_file.unlink(missing_ok=True)
                log_file.unlink(missing_ok=True)
                res = subprocess.run(
                    ["bash", str(script)],
                    text=True,
                    capture_output=True,
                    env={
                        **extra,
                        "PATH": self._packaged_path(bin_dir),
                        "WINEPREFIX": str(prefix),
                        "CRANOS_VENUS": "1",
                        "CRANOS_NVENC_DEVICE": "/dev/null",
                        **({} if "CRANOS_VR_BUS_DEVICE" in extra else {"CRANOS_VR_PORT": "9950"}),
                        "CRANVR_SLOT_SOCKET": str(sock_file),
                        "CRANVR_CONTROL_FILE": str(ctrl_file),
                        "CRANVR_EYE_HEIGHT": "1094",
                    },
                    timeout=8,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                lines = log_file.read_text(encoding="utf-8").splitlines()
                transport = "--cranos-vr-bus /dev/zero" if "CRANOS_VR_BUS_DEVICE" in extra else "--port 9950"
                self.assertTrue(
                    any(
                        f"HOST:--cranos-nvenc-device /dev/null --drm-node /dev/dri/renderD128 "
                        f"--slot-socket {sock_file} --control-file {ctrl_file} "
                        f"{transport} --fps 90 --eye-width 1024 --mbps 80 --eye-height 1094" in line
                        for line in lines
                    ),
                    lines,
                )
                expected_ctrl = "Z:" + str(ctrl_file).replace("/", "\\")
                self.assertIn(
                    f"WINE:layer=1 sock={sock_file} ctrl={expected_ctrl} debug={debug} config={config}",
                    lines,
                )

    def test_steam_sh_launches_cranvr_nvenc_host_with_direct_gpu_socket(self) -> None:
        steam_sh = (HERE / "steam.sh").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            prefix = root / "prefix"
            (prefix / "drive_c/Program Files (x86)/Steam").mkdir(parents=True)
            log_file = root / "calls.log"
            sock_file = root / "slots.sock"
            ctrl_file = root / "control.txt"
            nvenc_sock = root / "cranos-nvenc.sock"

            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(str(nvenc_sock))
            srv.listen(1)
            try:
                fake_host = bin_dir / "cranvr-nvenc-host"
                fake_host.write_text(
                    f"#!/bin/bash\n"
                    f"printf 'HOST:%s\\n' \"$*\" >> '{log_file}'\n"
                    f"exec '{sys.executable}' -c 'import socket,sys,time; s=socket.socket(socket.AF_UNIX); s.bind(sys.argv[1]); s.listen(1); open(sys.argv[2],\"w\").write(\"12345 token\\n\"); time.sleep(30)' '{sock_file}' '{ctrl_file}'\n",
                    encoding="utf-8",
                )
                fake_host.chmod(0o755)
                fake_wine = bin_dir / "wine"
                fake_wine.write_text(
                    f"#!/bin/bash\nprintf 'WINE:direct=%s\\n' \"${{CRANOS_DIRECT_GPU:-}}\" >> '{log_file}'\n",
                    encoding="utf-8",
                )
                fake_wine.chmod(0o755)
                fake_ws = bin_dir / "wineserver"
                fake_ws.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
                fake_ws.chmod(0o755)

                patched = steam_sh.replace("/usr/bin/cranvr-nvenc-host", str(fake_host))
                script = root / "steam.sh"
                script.write_text(patched, encoding="utf-8")
                res = subprocess.run(
                    ["bash", str(script)],
                    text=True,
                    capture_output=True,
                    env={
                        "PATH": self._packaged_path(bin_dir),
                        "WINEPREFIX": str(prefix),
                        "CRANOS_DIRECT_GPU": "1",
                        "CRANOS_NVENC_SOCKET": str(nvenc_sock),
                        "CRANOS_VR_PORT": "9950",
                        "CRANVR_FPS": "120",
                        "CRANVR_SLOT_SOCKET": str(sock_file),
                        "CRANVR_CONTROL_FILE": str(ctrl_file),
                    },
                    timeout=8,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                lines = log_file.read_text(encoding="utf-8").splitlines()
                self.assertTrue(
                    any(
                        f"HOST:--nvenc-socket {nvenc_sock} --slot-socket {sock_file} "
                        f"--control-file {ctrl_file} --port 9950 --fps 120" in line
                        for line in lines
                    ),
                    lines,
                )
                self.assertIn("WINE:direct=1", lines)
            finally:
                srv.close()

    def test_steam_sh_registers_steamvr_driver_and_unblocks_safe_mode(self) -> None:
        steam_sh = (HERE / "steam.sh").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            prefix = root / "prefix"
            steam_dir = prefix / "drive_c/Program Files (x86)/Steam"
            (steam_dir / "steamapps/common/SteamVR").mkdir(parents=True)
            (steam_dir / "config").mkdir(parents=True)
            (prefix / "drive_c/cranvr/steamvr").mkdir(parents=True)
            (prefix / "drive_c/cranvr/steamvr/driver.vrdrivermanifest").write_text("{}", encoding="utf-8")
            (prefix / "drive_c/users/Default").mkdir(parents=True)
            (prefix / "drive_c/users/Public").mkdir(parents=True)
            vrsettings = steam_dir / "config/steamvr.vrsettings"
            vrsettings.write_text(
                '{\r\n'
                '   "driver_other" : {\r\n'
                '      "blocked_by_safe_mode" : true\r\n'
                '   },\r\n'
                '   "driver_cranvr" : {\r\n'
                '      "enable" : true,\r\n'
                '      "blocked_by_safe_mode" : true\r\n'
                '   }\r\n'
                '}\r\n',
                encoding="utf-8",
            )
            sock_file = root / "slots.sock"
            ctrl_file = root / "control.txt"
            fake_host = bin_dir / "cranvr-nvenc-host"
            fake_host.write_text(
                f"#!/bin/bash\n"
                f"exec '{sys.executable}' -c 'import socket,sys,time; s=socket.socket(socket.AF_UNIX); s.bind(sys.argv[1]); s.listen(1); open(sys.argv[2],\"w\").write(\"12345 token\\n\"); time.sleep(30)' '{sock_file}' '{ctrl_file}'\n",
                encoding="utf-8",
            )
            fake_host.chmod(0o755)
            fake_wine = bin_dir / "wine"
            fake_wine.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
            fake_wine.chmod(0o755)
            fake_ws = bin_dir / "wineserver"
            fake_ws.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
            fake_ws.chmod(0o755)

            script = root / "steam.sh"
            script.write_text(steam_sh.replace("/usr/bin/cranvr-nvenc-host", str(fake_host)), encoding="utf-8")
            res = subprocess.run(
                ["bash", str(script)],
                text=True,
                capture_output=True,
                env={
                    "PATH": self._packaged_path(bin_dir),
                    "WINEPREFIX": str(prefix),
                    "CRANOS_VENUS": "1",
                    "CRANOS_NVENC_DEVICE": "/dev/null",
                    "CRANOS_VR_PORT": "9950",
                    "CRANVR_SLOT_SOCKET": str(sock_file),
                    "CRANVR_CONTROL_FILE": str(ctrl_file),
                },
                timeout=8,
            )
            self.assertEqual(res.returncode, 0, res.stderr)

            vrpath = prefix / "drive_c/users/app/AppData/Local/openvr/openvrpaths.vrpath"
            self.assertTrue(vrpath.is_file(), "openvrpaths.vrpath must be created for app user")
            self.assertFalse(
                (prefix / "drive_c/users/Default/AppData/Local/openvr/openvrpaths.vrpath").exists(),
                "openvrpaths.vrpath must not be written under Default when app dir does not exist yet",
            )
            parsed_path = json.loads(vrpath.read_text(encoding="utf-8"))
            self.assertEqual(parsed_path["jsonid"], "vrpathreg")
            self.assertEqual(parsed_path["version"], 1)
            self.assertEqual(parsed_path["external_drivers"], [r"C:\cranvr\steamvr"])
            self.assertEqual(
                parsed_path["runtime"],
                [r"C:\Program Files (x86)\Steam\steamapps\common\SteamVR"],
            )
            self.assertEqual(parsed_path["config"], [r"C:\Program Files (x86)\Steam\config"])
            self.assertEqual(parsed_path["log"], [r"C:\Program Files (x86)\Steam\logs"])

            parsed_settings = json.loads(vrsettings.read_text(encoding="utf-8"))
            self.assertFalse(parsed_settings["driver_cranvr"]["blocked_by_safe_mode"])
            self.assertTrue(parsed_settings["driver_cranvr"]["enable"])
            self.assertTrue(
                parsed_settings["driver_other"]["blocked_by_safe_mode"],
                "unrelated driver safe-mode state must remain untouched",
            )

            # Also verify compact single-line JSON with escaped quotes inside driver_cranvr.
            vrsettings.write_text(
                '{"driver_other":{"blocked_by_safe_mode":true},"driver_cranvr":{"note":"a}\\"b","blocked_by_safe_mode":true}}',
                encoding="utf-8",
            )
            res2 = subprocess.run(
                ["bash", str(script)],
                text=True,
                capture_output=True,
                env={
                    "PATH": self._packaged_path(bin_dir),
                    "WINEPREFIX": str(prefix),
                    "CRANOS_VENUS": "1",
                    "CRANOS_NVENC_DEVICE": "/dev/null",
                    "CRANOS_VR_PORT": "9950",
                    "CRANVR_SLOT_SOCKET": str(sock_file),
                    "CRANVR_CONTROL_FILE": str(ctrl_file),
                },
                timeout=8,
            )
            self.assertEqual(res2.returncode, 0, res2.stderr)
            parsed_compact = json.loads(vrsettings.read_text(encoding="utf-8"))
            self.assertFalse(parsed_compact["driver_cranvr"]["blocked_by_safe_mode"])
            self.assertEqual(parsed_compact["driver_cranvr"]["note"], 'a}"b')
            self.assertTrue(parsed_compact["driver_other"]["blocked_by_safe_mode"])

    def test_steam_sh_skips_vrpath_when_steamvr_not_installed(self) -> None:
        steam_sh = (HERE / "steam.sh").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            prefix = root / "prefix"
            (prefix / "drive_c/Program Files (x86)/Steam").mkdir(parents=True)
            (prefix / "drive_c/cranvr/steamvr").mkdir(parents=True)
            (prefix / "drive_c/cranvr/steamvr/driver.vrdrivermanifest").write_text("{}", encoding="utf-8")
            (prefix / "drive_c/users/app").mkdir(parents=True)
            sock_file = root / "slots.sock"
            ctrl_file = root / "control.txt"
            fake_host = bin_dir / "cranvr-nvenc-host"
            fake_host.write_text(
                f"#!/bin/bash\n"
                f"exec '{sys.executable}' -c 'import socket,sys,time; s=socket.socket(socket.AF_UNIX); s.bind(sys.argv[1]); s.listen(1); open(sys.argv[2],\"w\").write(\"12345 token\\n\"); time.sleep(30)' '{sock_file}' '{ctrl_file}'\n",
                encoding="utf-8",
            )
            fake_host.chmod(0o755)
            fake_wine = bin_dir / "wine"
            fake_wine.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
            fake_wine.chmod(0o755)
            fake_ws = bin_dir / "wineserver"
            fake_ws.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
            fake_ws.chmod(0o755)

            script = root / "steam.sh"
            script.write_text(steam_sh.replace("/usr/bin/cranvr-nvenc-host", str(fake_host)), encoding="utf-8")
            res = subprocess.run(
                ["bash", str(script)],
                text=True,
                capture_output=True,
                env={
                    "PATH": self._packaged_path(bin_dir),
                    "WINEPREFIX": str(prefix),
                    "CRANOS_VENUS": "1",
                    "CRANOS_NVENC_DEVICE": "/dev/null",
                    "CRANOS_VR_PORT": "9950",
                    "CRANVR_SLOT_SOCKET": str(sock_file),
                    "CRANVR_CONTROL_FILE": str(ctrl_file),
                },
                timeout=8,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            vrpath = prefix / "drive_c/users/app/AppData/Local/openvr/openvrpaths.vrpath"
            self.assertFalse(vrpath.exists(), "must not register missing SteamVR runtime")

    def test_steam_sh_selects_openxr_direct_or_steamvr_and_fails_closed(self) -> None:
        steam_sh = (HERE / "steam.sh").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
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
            (prefix / "drive_c/users/app").mkdir(parents=True)

            sock_file = root / "slots.sock"
            ctrl_file = root / "control.txt"
            wine_log = root / "wine.log"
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
                f"printf 'ARGS=%s|DXVK_SLOTS=%s|XR_JSON=%s|DXVK_CONFIG=%s\\n' \"$*\" \"${{CRANVR_DXVK_SLOTS:-}}\" \"${{XR_RUNTIME_JSON:-}}\" \"${{DXVK_CONFIG:-}}\" >> '{wine_log}'\n"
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

            base_env = {
                "PATH": self._packaged_path(bin_dir),
                "WINEPREFIX": str(prefix),
                "CRANOS_VENUS": "1",
                "CRANOS_NVENC_DEVICE": "/dev/null",
                "CRANOS_VR_PORT": "9950",
                "CRANVR_SLOT_SOCKET": str(sock_file),
                "CRANVR_CONTROL_FILE": str(ctrl_file),
            }

            # 1. Default auto selects Direct OpenXR / OpenComposite when installed.
            res = subprocess.run(["bash", str(script)], text=True, capture_output=True, env=base_env, timeout=8)
            self.assertEqual(res.returncode, 0, res.stderr)
            vrpath = prefix / "drive_c/users/app/AppData/Local/openvr/openvrpaths.vrpath"
            parsed = json.loads(vrpath.read_text(encoding="utf-8"))
            self.assertEqual(parsed["runtime"], [r"C:\cranvr\opencomposite"])
            self.assertNotIn("external_drivers", parsed)
            lines = wine_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2, lines)
            self.assertIn(r"reg add HKLM\SOFTWARE\Khronos\OpenXR\1", lines[0])
            self.assertIn(r"C:\cranvr\basalt\basalt_openxr.json", lines[0])
            self.assertIn("DXVK_SLOTS=1", lines[1])
            self.assertIn(r"XR_JSON=C:\cranvr\basalt\basalt_openxr.json", lines[1])
            self.assertIn("DXVK_CONFIG=dxvk.enableDebugUtils=True", lines[1])
            self.assertNotIn("[vrserver.exe]", lines[1])

            # 2. Unrelated or 32-bit sections/headers in system.reg must NOT match the 64-bit Khronos key.
            for decoy_reg in (
                '[Software\\\\Unrelated] 12345\n'
                '"ActiveRuntime"="C:\\\\cranvr\\\\basalt\\\\basalt_openxr.json"\n',
                '[Software\\\\Wow6432Node\\\\Khronos\\\\OpenXR\\\\1] 12345\n'
                '"ActiveRuntime"="C:\\\\cranvr\\\\basalt\\\\basalt_openxr.json"\n',
                'WINE REGISTRY Version 2\n'
                '#arch=win32\n\n'
                '[Software\\\\Khronos\\\\OpenXR\\\\1] 12345\n'
                '"ActiveRuntime"="C:\\\\cranvr\\\\basalt\\\\basalt_openxr.json"\n',
                '[Software\\\\Khronos\\\\OpenXR\\\\1] 12345\n'
                '#arch=win32\n'
                '"ActiveRuntime"="C:\\\\cranvr\\\\basalt\\\\basalt_openxr.json"\n',
            ):
                wine_log.unlink(missing_ok=True)
                (prefix / "system.reg").write_text(decoy_reg, encoding="utf-8")
                # Direct mode must still run wine reg add for the 64-bit Khronos key.
                res_decoy_oxr = subprocess.run(
                    ["bash", str(script)], text=True, capture_output=True,
                    env=dict(base_env, CRANVR_OPENVR="opencomposite"), timeout=8,
                )
                self.assertEqual(res_decoy_oxr.returncode, 0, res_decoy_oxr.stderr)
                decoy_oxr_lines = wine_log.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(decoy_oxr_lines), 2, (decoy_reg, decoy_oxr_lines))
                self.assertIn(r"reg add HKLM\SOFTWARE\Khronos\OpenXR\1", decoy_oxr_lines[0])
                # SteamVR mode must NOT overwrite an unrelated 64-bit Khronos key.
                wine_log.unlink()
                res_decoy_svr = subprocess.run(
                    ["bash", str(script)], text=True, capture_output=True,
                    env=dict(base_env, CRANVR_OPENVR="steamvr"), timeout=8,
                )
                self.assertEqual(res_decoy_svr.returncode, 0, res_decoy_svr.stderr)
                decoy_svr_lines = wine_log.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(decoy_svr_lines), 1, (decoy_reg, decoy_svr_lines))
                self.assertIn("explorer.exe", decoy_svr_lines[0])

            # 3. Cached 64-bit ActiveRuntime (with header #arch=win64) skips redundant wine reg add (without grep).
            wine_log.unlink()
            (prefix / "system.reg").write_text(
                'WINE REGISTRY Version 2\n'
                '#arch=win64\n\n'
                '[Software\\\\Khronos\\\\OpenXR\\\\1] 1734340000\n'
                '"ActiveRuntime"="C:\\\\cranvr\\\\basalt\\\\basalt_openxr.json"\n',
                encoding="utf-8",
            )
            res2 = subprocess.run(["bash", str(script)], text=True, capture_output=True, env=base_env, timeout=8)
            self.assertEqual(res2.returncode, 0, res2.stderr)
            lines2 = wine_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines2), 1, lines2)
            self.assertIn("explorer.exe", lines2[0])

            # 4. CRANVR_OPENVR=steamvr selects SteamVR explicitly and restores OpenXR ActiveRuntime.
            wine_log.unlink()
            steamvr_env = dict(base_env, CRANVR_OPENVR="steamvr")
            res3 = subprocess.run(["bash", str(script)], text=True, capture_output=True, env=steamvr_env, timeout=8)
            self.assertEqual(res3.returncode, 0, res3.stderr)
            parsed3 = json.loads(vrpath.read_text(encoding="utf-8"))
            self.assertEqual(
                parsed3["runtime"],
                [r"C:\Program Files (x86)\Steam\steamapps\common\SteamVR"],
            )
            self.assertEqual(parsed3["external_drivers"], [r"C:\cranvr\steamvr"])
            lines3 = wine_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines3), 2, lines3)
            self.assertIn("steamxr_win64.json", lines3[0])
            self.assertIn("DXVK_SLOTS=|", lines3[1])
            self.assertIn("XR_JSON=|", lines3[1])
            self.assertIn("DXVK_CONFIG=[vrserver.exe];dxvk.enableDebugUtils=True", lines3[1])

            # 5. If steamxr_win64.json is absent, SteamVR mode deletes stale basalt ActiveRuntime and propagates failure.
            wine_log.unlink()
            (steam_dir / "steamapps/common/SteamVR/steamxr_win64.json").unlink()
            res3b = subprocess.run(["bash", str(script)], text=True, capture_output=True, env=steamvr_env, timeout=8)
            self.assertEqual(res3b.returncode, 0, res3b.stderr)
            lines3b = wine_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines3b), 2, lines3b)
            self.assertIn(r"reg delete HKLM\SOFTWARE\Khronos\OpenXR\1 /v ActiveRuntime /f", lines3b[0])

            wine_log.unlink()
            fake_wine.write_text(
                f"#!/bin/bash\n"
                f"printf 'ARGS=%s\\n' \"$*\" >> '{wine_log}'\n"
                f"if [[ $1 == reg && $2 == delete ]]; then exit 42; fi\n"
                f"exit 0\n",
                encoding="utf-8",
            )
            res3c = subprocess.run(["bash", str(script)], text=True, capture_output=True, env=steamvr_env, timeout=8)
            self.assertEqual(res3c.returncode, 42, (res3c.stdout, res3c.stderr))
            lines3c = wine_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines3c), 1, lines3c)
            fake_wine.write_text(
                f"#!/bin/bash\n"
                f"printf 'ARGS=%s|DXVK_SLOTS=%s|XR_JSON=%s|DXVK_CONFIG=%s\\n' \"$*\" \"${{CRANVR_DXVK_SLOTS:-}}\" \"${{XR_RUNTIME_JSON:-}}\" \"${{DXVK_CONFIG:-}}\" >> '{wine_log}'\n"
                f"exit 0\n",
                encoding="utf-8",
            )

            # 6. Explicit CRANVR_OPENVR without valid encoder/transport/host fails closed (78),
            #    while ordinary non-VR Steam launch (CRANVR_OPENVR unset) still succeeds.
            for bad_transport in (
                dict(base_env, CRANOS_NVENC_DEVICE="", CRANVR_OPENVR="steamvr"),
                dict(base_env, CRANOS_VR_PORT="", CRANVR_OPENVR="opencomposite"),
            ):
                wine_log.unlink(missing_ok=True)
                res_notrans = subprocess.run(["bash", str(script)], text=True, capture_output=True, env=bad_transport, timeout=8)
                self.assertEqual(res_notrans.returncode, 78, (bad_transport, res_notrans.stdout, res_notrans.stderr))
                self.assertFalse(wine_log.exists())
            fake_host.chmod(0o644)
            try:
                wine_log.unlink(missing_ok=True)
                res_nohost = subprocess.run(["bash", str(script)], text=True, capture_output=True, env=steamvr_env, timeout=8)
                self.assertEqual(res_nohost.returncode, 78, (res_nohost.stdout, res_nohost.stderr))
                self.assertFalse(wine_log.exists())
            finally:
                fake_host.chmod(0o755)
            non_vr_env = {
                "PATH": self._packaged_path(bin_dir),
                "WINEPREFIX": str(prefix),
            }
            wine_log.unlink(missing_ok=True)
            res_plain = subprocess.run(["bash", str(script)], text=True, capture_output=True, env=non_vr_env, timeout=8)
            self.assertEqual(res_plain.returncode, 0, res_plain.stderr)
            self.assertIn("explorer.exe", wine_log.read_text(encoding="utf-8"))

            # 7. Invalid CRANVR_OPENVR and missing explicit runtimes fail closed (78).
            wine_log.unlink()
            bad_env = dict(base_env, CRANVR_OPENVR="bogus")
            res4 = subprocess.run(["bash", str(script)], text=True, capture_output=True, env=bad_env, timeout=8)
            self.assertEqual(res4.returncode, 78, (res4.stdout, res4.stderr))
            self.assertFalse(wine_log.exists())

            (prefix / "drive_c/cranvr/basalt/basalt_openxr.dll").unlink()
            strict_env = dict(base_env, CRANVR_OPENVR="opencomposite")
            res5 = subprocess.run(["bash", str(script)], text=True, capture_output=True, env=strict_env, timeout=8)
            self.assertEqual(res5.returncode, 78, (res5.stdout, res5.stderr))
            self.assertFalse(wine_log.exists())

            (prefix / "drive_c/cranvr/steamvr/driver.vrdrivermanifest").unlink()
            res6 = subprocess.run(["bash", str(script)], text=True, capture_output=True, env=steamvr_env, timeout=8)
            self.assertEqual(res6.returncode, 78, (res6.stdout, res6.stderr))
            self.assertFalse(wine_log.exists())

    def test_build_py_install_openxr_direct_lays_out_basalt_and_opencomposite(self) -> None:
        sys.path.insert(0, str(HERE))
        try:
            import build as build_mod
        finally:
            sys.path.remove(str(HERE))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            src.mkdir()
            (src / "basalt_openxr.dll").write_bytes(b"MZbasalt")
            (src / "basalt_openxr.json").write_text('{"runtime":{"library_path":"./basalt_openxr.dll"}}', encoding="utf-8")
            (src / "vrclient_x64.dll").write_bytes(b"MZoc")
            img_root = root / "img"
            img_root.mkdir()
            image = build_mod.Image(img_root)
            image.install_openxr_direct(src)
            self.assertEqual((img_root / "prefix/drive_c/cranvr/basalt/basalt_openxr.dll").read_bytes(), b"MZbasalt")
            self.assertTrue((img_root / "prefix/drive_c/cranvr/basalt/basalt_openxr.json").is_file())
            self.assertEqual((img_root / "prefix/drive_c/cranvr/opencomposite/bin/vrclient_x64.dll").read_bytes(), b"MZoc")
            self.assertEqual((img_root / "prefix/drive_c/cranvr/opencomposite/bin/version.txt").read_text(encoding="utf-8"), "")
            (src / "vrclient_x64.dll").unlink()
            with self.assertRaises(ValueError):
                image.install_openxr_direct(src)

    def test_steam_sh_fails_closed_when_cranvr_nvenc_host_exits_or_stalls(self) -> None:
        steam_sh = (HERE / "steam.sh").read_text(encoding="utf-8")
        for mode, host_body, polls in (
            ("early_exit", "#!/bin/bash\nexit 1\n", "3"),
            ("never_ready", "#!/bin/bash\nexec sleep 30\n", "3"),
            ("invalid_polls", "#!/bin/bash\nexit 0\n", "abc"),
        ):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                bin_dir = root / "bin"
                bin_dir.mkdir()
                prefix = root / "prefix"
                (prefix / "drive_c/Program Files (x86)/Steam").mkdir(parents=True)
                wine_marker = root / "wine_ran"
                preserved_file = root / "keep_me.txt"
                preserved_file.write_text("keep", encoding="utf-8")

                fake_host = bin_dir / "cranvr-nvenc-host"
                fake_host.write_text(host_body, encoding="utf-8")
                fake_host.chmod(0o755)

                fake_wine = bin_dir / "wine"
                fake_wine.write_text(f"#!/bin/bash\n: > '{wine_marker}'\n", encoding="utf-8")
                fake_wine.chmod(0o755)

                patched = steam_sh.replace("/usr/bin/cranvr-nvenc-host", str(fake_host))
                script = root / "steam.sh"
                script.write_text(patched, encoding="utf-8")
                res = subprocess.run(
                    ["bash", str(script)],
                    text=True,
                    capture_output=True,
                    env={
                        "PATH": self._packaged_path(bin_dir),
                        "WINEPREFIX": str(prefix),
                        "CRANOS_VENUS": "1",
                        "CRANOS_NVENC_DEVICE": "/dev/null",
                        "CRANOS_VR_PORT": "9950",
                        "CRANVR_SLOT_SOCKET": str(root / "missing.sock"),
                        "CRANVR_CONTROL_FILE": str(preserved_file),
                        "CRANVR_READY_POLLS": polls,
                    },
                    timeout=5,
                )
                self.assertEqual(res.returncode, 78, (res.stdout, res.stderr))
                self.assertFalse(wine_marker.exists(), "Wine must not start when VR host is not ready")
                self.assertTrue(preserved_file.exists(), "must not delete overridden control file")

    def test_build_py_normalize_vr_peer_matches_guest_net_rules(self) -> None:
        sys.path.insert(0, str(HERE))
        try:
            import build as build_mod
        finally:
            sys.path.remove(str(HERE))
        self.assertEqual(
            build_mod.normalize_vr_peer("192.168.1.42"),
            "192.168.1.42:9950:50000-50063",
        )
        self.assertEqual(
            build_mod.normalize_vr_peer("10.0.1.5:9950"),
            "10.0.1.5:9950",
        )
        self.assertEqual(
            build_mod.normalize_vr_peer("172.16.4.8:9950:9951-9966"),
            "172.16.4.8:9950:9951-9966",
        )
        for bad in (
            "8.8.8.8",
            "10.77.0.1",
            "10.77.0.2",
            "192.168.1.0",
            "192.168.1.255",
            "192.168.1.42:5900",
            "192.168.1.42:8080",
            "192.168.1.42:32768",
            "192.168.1.42:9950:8070-8090",
            "192.168.1.42:9950:32760-32770",
            "192.168.1.42:9950:50000-50064",
            "192.168.1.42:9950:50010-50005",
            "192.168.1.42:abc",
            "192.168.1.42:9950²",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_mod.normalize_vr_peer(bad)

    def test_steam_sh_wires_vr_audio_helper_only_when_capture_device_exists(self) -> None:
        steam_sh = (HERE / "steam.sh").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            prefix = root / "prefix"
            (prefix / "drive_c/Program Files (x86)/Steam").mkdir(parents=True)
            log_file = root / "calls.log"
            sock_file = root / "slots.sock"
            ctrl_file = root / "control.txt"
            audio_sock = root / "audio.sock"

            fake_host = bin_dir / "cranvr-nvenc-host"
            fake_host.write_text(
                f"#!/bin/bash\n"
                f"printf 'HOST:%s\\n' \"$*\" >> '{log_file}'\n"
                f"exec '{sys.executable}' -c 'import socket,sys,time; s=socket.socket(socket.AF_UNIX); s.bind(sys.argv[1]); s.listen(1); open(sys.argv[2],\"w\").write(\"12345 token\\n\"); time.sleep(30)' '{sock_file}' '{ctrl_file}'\n",
                encoding="utf-8",
            )
            fake_host.chmod(0o755)
            fake_audio = bin_dir / "vr_audio"
            fake_audio.write_text(
                f"#!/bin/bash\n"
                f"printf 'AUDIO:%s\\n' \"$*\" >> '{log_file}'\n"
                f"exec sleep 30\n",
                encoding="utf-8",
            )
            fake_audio.chmod(0o755)
            fake_wine = bin_dir / "wine"
            fake_wine.write_text("#!/bin/bash\nsleep 0.2\nexit 0\n", encoding="utf-8")
            fake_wine.chmod(0o755)
            fake_ws = bin_dir / "wineserver"
            fake_ws.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
            fake_ws.chmod(0o755)

            script = root / "steam.sh"
            script.write_text(steam_sh.replace("/usr/bin/cranvr-nvenc-host", str(fake_host)), encoding="utf-8")
            res = subprocess.run(
                ["bash", str(script)],
                text=True,
                capture_output=True,
                env={
                    "PATH": self._packaged_path(bin_dir),
                    "WINEPREFIX": str(prefix),
                    "CRANOS_VENUS": "1",
                    "CRANOS_NVENC_DEVICE": "/dev/null",
                    "CRANOS_VR_PORT": "9950",
                    "CRANVR_SLOT_SOCKET": str(sock_file),
                    "CRANVR_CONTROL_FILE": str(ctrl_file),
                    "CRANVR_AUDIO_BIN": str(fake_audio),
                    "CRANVR_AUDIO_CAPTURE_DEV": "/dev/null",
                    "CRANVR_AUDIO_SOCKET": str(audio_sock),
                },
                timeout=8,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            lines = log_file.read_text(encoding="utf-8").splitlines()
            self.assertTrue(any(f"--audio-socket {audio_sock}" in line for line in lines), lines)
            self.assertIn(f"AUDIO:{audio_sock} hw:Loopback,1,0", lines)

    def test_session_sh_appends_wtsapi32_override_when_marker_present(self) -> None:
        session_sh = (HERE / "session.sh").read_text(encoding="utf-8")
        snippet = session_sh[
            session_sh.index("if [[ -n ${WINEPREFIX:-} && -f /mnt/etc/cran-wts-override") : session_sh.index(
                "if [[ ( ${CRANOS_VENUS:-0}"
            )
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "mnt/etc").mkdir(parents=True)
            (root / "mnt/etc/cran-wts-override").write_text("1\n", encoding="utf-8")
            patched = snippet.replace("/mnt/etc/cran-wts-override", f"{root}/mnt/etc/cran-wts-override")
            res = subprocess.run(
                ["bash", "-c", f"set -euo pipefail; {patched}\nprintf '%s\\n' \"$WINEDLLOVERRIDES\""],
                text=True,
                capture_output=True,
                env={"PATH": "/usr/bin:/bin", "WINEPREFIX": str(root / "pfx"), "WINEDLLOVERRIDES": "mscoree,mshtml="},
                timeout=5,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(res.stdout.strip(), "mscoree,mshtml=;wtsapi32=n,b")

    def test_steam_sh_passes_cef_disable_gpu_and_xwayland_size_under_venus(self) -> None:
        steam_sh = (HERE / "steam.sh").read_text(encoding="utf-8")
        for label, extra_env, expected_size in (
            ("standalone_x11", {}, "1120x700"),
            ("mixed_group_x11_geometry", {"CRANOS_X11_GEOMETRY": "1024x640"}, "1024x640"),
            ("wayland_fallback", {"CRANOS_WAYLAND": "1"}, "1024x640"),
        ):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                bin_dir = root / "bin"
                bin_dir.mkdir()
                prefix = root / "prefix"
                (prefix / "drive_c/Program Files (x86)/Steam").mkdir(parents=True)
                log_file = root / "wine.log"

                fake_wine = bin_dir / "wine"
                fake_wine.write_text(
                    f"#!/bin/bash\n"
                    '[[ -z ${DXVK_CONFIG:-}${DXVK_DEBUG:-}${CRANVR_VK_LAYER:-} ]] || exit 20\n'
                    f"printf '%s\\n' \"$*\" >> '{log_file}'\n",
                    encoding="utf-8",
                )
                fake_wine.chmod(0o755)
                fake_ws = bin_dir / "wineserver"
                fake_ws.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
                fake_ws.chmod(0o755)

                script = root / "steam.sh"
                script.write_text(steam_sh, encoding="utf-8")
                env = {
                    "PATH": self._packaged_path(bin_dir),
                    "WINEPREFIX": str(prefix),
                    "CRANOS_VENUS": "1",
                    **extra_env,
                }
                res = subprocess.run(
                    ["bash", str(script)],
                    text=True,
                    capture_output=True,
                    env=env,
                    timeout=8,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                args = log_file.read_text(encoding="utf-8").strip()
                self.assertIn(f"/desktop=Games,{expected_size}", args)
                self.assertIn("-cef-disable-gpu", args)

    def test_session_sh_isolates_xwayland_socket_from_winewayland_autoprobe(self) -> None:
        session_sh = (HERE / "session.sh").read_text(encoding="utf-8")
        wayland_branch = session_sh[: session_sh.index("# The fallback X server")]
        self.assertIn("wl_socket=cranos-group-0", wayland_branch)
        self.assertIn("export WAYLAND_DISPLAY=$wl_socket", wayland_branch)
        self.assertIn('--socket "$wl_socket"', wayland_branch)

        fallback = session_sh[session_sh.index("# The fallback X server") :]
        self.assertIn("unset CRANOS_WAYLAND WAYLAND_DISPLAY", fallback)
        self.assertIn("--socket xwayland-0", fallback)
        self.assertIn("WAYLAND_DISPLAY=xwayland-0 Xwayland :0 -shm", fallback)
        self.assertNotIn("wayland-0", fallback.replace("xwayland-0", ""))
        # Direct VR game launches bypass steam.x11 so DXVK renders on native Wayland + Venus.
        self.assertIn("cranvr_launch.env", wayland_branch)
        self.assertIn("CRANVR_LAUNCH_APPID", wayland_branch)

    def test_mixed_group_chrome_steam_isolates_wayland_socket_and_x11_geometry(self) -> None:
        shared_sh = (HERE / "shared.sh").read_text(encoding="utf-8")
        steam_sh = (HERE / "steam.sh").read_text(encoding="utf-8")
        self.assertIn("x11_geometry=1024x640", shared_sh)
        self.assertIn('Xwayland :0 -shm -geometry "$x11_geometry"', shared_sh)
        self.assertIn(
            'unset WAYLAND_DISPLAY CRANOS_WAYLAND; CRANOS_X11_GEOMETRY=$x11_geometry DISPLAY=:0 GDK_BACKEND=x11 exec bash "/mnt/apps/$name.sh"',
            shared_sh,
        )

        # shared.sh uses Bash 4+ associative arrays (`declare -A`) inside the Linux guest.
        bash_bin = None
        for cand in ("/opt/homebrew/bin/bash", "/usr/local/bin/bash", "/bin/bash", "bash"):
            try:
                ver = subprocess.run(
                    [cand, "-c", 'printf "%s" "${BASH_VERSINFO[0]}"'],
                    text=True,
                    capture_output=True,
                    timeout=2,
                )
            except OSError:
                continue
            if ver.returncode == 0 and ver.stdout.isdigit() and int(ver.stdout) >= 4:
                bash_bin = cand
                break
        if bash_bin is None:
            return

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            mnt = root / "mnt"
            (mnt / "etc").mkdir(parents=True)
            (mnt / "apps").mkdir(parents=True)
            (mnt / "etc/cran-group").write_text("chrome steam\n", encoding="utf-8")
            (mnt / "apps/steam.x11").write_text("", encoding="utf-8")

            prefix = root / "prefix"
            (prefix / "drive_c/Program Files (x86)/Steam").mkdir(parents=True)
            log_file = root / "mixed.log"
            x0_sock = root / "X0"

            (mnt / "apps/chrome.sh").write_text(
                f"#!/bin/bash\nprintf 'CHROME:wl=%s cw=%s disp=%s\\n' "
                f"\"${{WAYLAND_DISPLAY:-}}\" \"${{CRANOS_WAYLAND:-}}\" \"${{DISPLAY:-}}\" >> '{log_file}'\n",
                encoding="utf-8",
            )
            (mnt / "apps/steam.sh").write_text(steam_sh, encoding="utf-8")

            fake_xw = bin_dir / "Xwayland"
            fake_xw.write_text(
                f"#!/bin/bash\n"
                f"printf 'XWAYLAND:wl=%s args=%s\\n' \"${{WAYLAND_DISPLAY:-}}\" \"$*\" >> '{log_file}'\n"
                f"exec '{sys.executable}' -c 'import socket,sys,time; s=socket.socket(socket.AF_UNIX); s.bind(sys.argv[1]); s.listen(1); time.sleep(30)' '{x0_sock}'\n",
                encoding="utf-8",
            )
            fake_xw.chmod(0o755)

            fake_xfwm = bin_dir / "xfwm4"
            fake_xfwm.write_text("#!/bin/bash\nexec sleep 30\n", encoding="utf-8")
            fake_xfwm.chmod(0o755)

            fake_xprop = bin_dir / "xprop"
            fake_xprop.write_text(
                "#!/bin/bash\nprintf '_NET_SUPPORTING_WM_CHECK(WINDOW): window id # 0x1\\n'\n",
                encoding="utf-8",
            )
            fake_xprop.chmod(0o755)

            fake_wine = bin_dir / "wine"
            fake_wine.write_text(
                f"#!/bin/bash\nprintf 'STEAM_WINE:wl=%s cw=%s disp=%s geom=%s args=%s\\n' "
                f"\"${{WAYLAND_DISPLAY:-}}\" \"${{CRANOS_WAYLAND:-}}\" \"${{DISPLAY:-}}\" "
                f"\"${{CRANOS_X11_GEOMETRY:-}}\" \"$*\" >> '{log_file}'\n",
                encoding="utf-8",
            )
            fake_wine.chmod(0o755)

            fake_ws = bin_dir / "wineserver"
            fake_ws.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
            fake_ws.chmod(0o755)

            # Use local UID and temporary /mnt and X0 paths so bash executes the real shared.sh logic.
            patched = (
                shared_sh
                .replace("[[ $UID == 1000 ]]", "true")
                .replace("/mnt/", f"{mnt}/")
                .replace("/tmp/.X11-unix/X0", str(x0_sock))
            )
            script = root / "shared.sh"
            script.write_text(patched, encoding="utf-8")
            res = subprocess.run(
                [bash_bin, str(script)],
                text=True,
                capture_output=True,
                env={
                    "PATH": self._packaged_path(bin_dir),
                    "DBUS_SESSION_BUS_ADDRESS": "unix:path=/dev/null",
                    "WAYLAND_DISPLAY": "cranos-group-0",
                    "CRANOS_WAYLAND": "1",
                    "CRANOS_VENUS": "1",
                    "WINEPREFIX": str(prefix),
                },
                timeout=8,
            )
            self.assertEqual(res.returncode, 0, (res.stdout, res.stderr))
            lines = log_file.read_text(encoding="utf-8").splitlines()
            self.assertTrue(
                any(
                    line.startswith("XWAYLAND:wl=cranos-group-0 ")
                    and "-shm -geometry 1024x640" in line
                    for line in lines
                ),
                lines,
            )
            self.assertIn("CHROME:wl=cranos-group-0 cw=1 disp=", lines)
            self.assertTrue(
                any(
                    line.startswith("STEAM_WINE:wl= cw= disp=:0 geom=1024x640 ")
                    and "/desktop=Games,1024x640" in line
                    and "-cef-disable-gpu" in line
                    for line in lines
                ),
                lines,
            )


class TestGuestTmpfsScaling(unittest.TestCase):
    def _run_tmpfs_setup_block(self, mounts_text: str, meminfo_text: str, mount_rc: int = 0):
        start_marker = "mount -n -t tmpfs -o mode=1777,size=192m tmpfs /dev/shm\n"
        end_marker = "\nchmod 1777 /tmp /tmp/.X11-unix\n"
        start = LAUNCH_SH.index(start_marker) + len(start_marker)
        end = LAUNCH_SH.index(end_marker, start)
        block = LAUNCH_SH[start:end]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mounts = root / "mounts"
            meminfo = root / "meminfo"
            calls = root / "mount.calls"
            mounts.write_text(mounts_text, encoding="utf-8")
            meminfo.write_text(meminfo_text, encoding="utf-8")
            patched_block = (
                block
                .replace("/proc/mounts", f"'{mounts}'")
                .replace("/proc/meminfo", f"'{meminfo}'")
            )
            script = (
                "set -euo pipefail\n"
                f"mount() {{ printf '%s\\n' \"$*\" >> '{calls}'; return {mount_rc}; }}\n"
                f"{patched_block}\n"
            )
            res = subprocess.run(
                ["bash", "-c", script],
                text=True,
                capture_output=True,
                timeout=5,
            )
            recorded = calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []
            return res, recorded

    def test_grows_small_tmpfs_for_chrome_and_vr_guests(self) -> None:
        for mem_kb in (1344 * 1024, 6144 * 1024):
            res, calls = self._run_tmpfs_setup_block(
                "tmpfs /tmp tmpfs rw,relatime,size=262144k,inode64 0 0\n",
                f"MemTotal:       {mem_kb} kB\n",
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(calls, ["-n -o remount,size=50% /tmp"])

    def test_never_shrinks_larger_existing_tmpfs(self) -> None:
        # KVM 2G tmpfs in a 2 GiB guest (50% = 1G < 2G) and tiny 384 MiB guest (50% = 192M < 256M)
        for cur_kb, mem_kb in ((2097152, 2048 * 1024), (262144, 384 * 1024)):
            res, calls = self._run_tmpfs_setup_block(
                f"tmpfs /tmp tmpfs rw,relatime,size={cur_kb}k,inode64 0 0\n",
                f"MemTotal:       {mem_kb} kB\n",
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(calls, [])

    def test_ignores_non_tmpfs_and_other_mountpoints(self) -> None:
        for mounts_text in (
            "/dev/vda /tmp ext4 rw,relatime 0 0\ntmpfs /work tmpfs rw,size=262144k 0 0\n",
            "tmpfs /tmp tmpfs rw,size=262144k 0 0\n/dev/vda /tmp ext4 rw,relatime 0 0\n",
        ):
            res, calls = self._run_tmpfs_setup_block(
                mounts_text,
                "MemTotal:       6291456 kB\n",
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(calls, [])

    def test_propagates_remount_failure_under_set_e(self) -> None:
        res, calls = self._run_tmpfs_setup_block(
            "tmpfs /tmp tmpfs rw,relatime,size=262144k 0 0\n",
            "MemTotal:       6291456 kB\n",
            mount_rc=32,
        )
        self.assertEqual(res.returncode, 32)
        self.assertEqual(calls, ["-n -o remount,size=50% /tmp"])

    def test_initrd_mounts_tmpfs_with_half_ram_limit(self) -> None:
        init_src = (HERE.parent / "cranos_builder_init.c").read_text(encoding="utf-8")
        self.assertIn(
            'sc5(SYS_mount, (long)"tmpfs", (long)"/tmp", (long)"tmpfs", 0, (long)"size=50%")',
            init_src,
        )

    def test_vfs_ro_launch_hook_requires_marker_and_exports_root(self) -> None:
        launch_src = (HERE / "launch.sh").read_text(encoding="utf-8")
        self.assertIn('if [[ ${CRANOS_VFS_RO:-0} == 1 ]]; then', launch_src)
        self.assertIn('[[ -x /mnt/vfs_ro && -f /mnt/etc/cran-vfs-ro-v1 ]] || exit 79', launch_src)
        self.assertIn('export CRANOS_VFS_ROOT="$vfs_root"', launch_src)

    def test_vfs_ro_launch_hook_handles_builtin_fuse_without_mknod(self) -> None:
        launch_src = (HERE / "launch.sh").read_text(encoding="utf-8")
        start = launch_src.index('if [[ ${CRANOS_VFS_RO:-0} == 1 ]]; then')
        end = launch_src.index("\nchown 1000:1000 /tmp/home /tmp/run", start)
        block = launch_src[start:end]
        self.assertNotIn("mknod", block)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mnt = root / "mnt"
            (mnt / "etc").mkdir(parents=True)
            (mnt / "etc/cran-vfs-ro-v1").write_text("1\n", encoding="utf-8")
            vfs_stub = mnt / "vfs_ro"
            vfs_stub.write_text(
                "#!/bin/bash\nset -euo pipefail\ntouch \"$2\"\nsleep 5\n",
                encoding="utf-8",
            )
            vfs_stub.chmod(0o755)
            fake_bin = root / "bin"
            fake_bin.mkdir()
            for forbidden in ("mknod", "insmod"):
                stub = fake_bin / forbidden
                stub.write_text("#!/bin/bash\nexit 99\n", encoding="utf-8")
                stub.chmod(0o755)
            # Rewrite /mnt and /dev/fuse to temp paths where neither fuse.ko nor /dev/fuse exists.
            script = (
                "set -euo pipefail\n"
                + block.replace("/mnt", str(mnt)).replace("/dev/fuse", str(root / "no-dev-fuse"))
                + '\necho "ROOT=$CRANOS_VFS_ROOT"\nkill "$vfs_pid" 2>/dev/null || true\n'
            )
            env = {
                "PATH": f"{fake_bin}:/usr/bin:/bin",
                "CRANOS_VFS_RO": "1",
                "CRANOS_VFS_ROOT": str(root / "cranos"),
                "CRANOS_VFS_READY": str(root / "vfs.ready"),
            }
            res = subprocess.run(
                ["bash", "-c", script],
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn(f"ROOT={root / 'cranos'}", res.stdout)

    def test_open_file_staging_accepts_leading_underscore_and_chrome_encodes_file_url(self) -> None:
        launch_src = (HERE / "launch.sh").read_text(encoding="utf-8")
        start = launch_src.index("if [[ -n ${CRANOS_OPEN_FILE:-} ]]; then")
        end = launch_src.index("\nif [[ ${CRANOS_DIRECT_GPU:-0} == 1 ]]; then", start)
        block = launch_src[start:end]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work/open"
            work.mkdir(parents=True)
            stage_tmp = root / "tmp"
            stage_tmp.mkdir()
            for fname in ("_photo.png", "-report.pdf", "f__DSC1234.jpg"):
                src = work / fname
                src.write_bytes(b"payload")
                script = (
                    "set -euo pipefail\n"
                    "chown() { :; }; chmod() { :; }\n"
                    + block.replace("/tmp/open", str(stage_tmp / "open"))
                    + '\necho "OUT=${CRANOS_OPEN_FILE:-UNSET}"\n'
                )
                res = subprocess.run(
                    ["bash", "-c", script],
                    env={"PATH": "/usr/bin:/bin", "CRANOS_OPEN_FILE": str(src)},
                    text=True,
                    capture_output=True,
                    check=True,
                )
                self.assertEqual(res.stdout.strip(), f"OUT={stage_tmp / 'open' / fname}")

            # Symlinks and unsafe characters must still be rejected with a stderr diagnostic.
            bad_link = work / "link.png"
            bad_link.symlink_to(work / "_photo.png")
            script = (
                "set -euo pipefail\n"
                "chown() { :; }; chmod() { :; }\n"
                + block.replace("/tmp/open", str(stage_tmp / "open"))
                + '\necho "OUT=${CRANOS_OPEN_FILE:-UNSET}"\n'
            )
            res_bad = subprocess.run(
                ["bash", "-c", script],
                env={"PATH": "/usr/bin:/bin", "CRANOS_OPEN_FILE": str(bad_link)},
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertEqual(res_bad.stdout.strip(), "OUT=UNSET")
            self.assertIn("missing or symlink", res_bad.stderr)

            # chrome.sh must prioritize CRANOS_OPEN_FILE and percent-encode special characters.
            chrome = (HERE / "chrome.sh").read_text(encoding="utf-8").replace("/mnt/", td + "/")
            chrome = chrome.replace("/dev/dri/renderD128", "/dev/null")
            chrome = chrome.replace("/opt/google/chrome/chrome", "echo")
            special = root / "my #1%file?.png"
            special.write_bytes(b"png")
            res_ch = subprocess.run(
                ["bash", "-c", chrome],
                env={"HOME": td, "CRANOS_OPEN_FILE": str(special)},
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertIn(f"file://{root}/my%20%231%25file%3F.png", res_ch.stdout)

    def test_chrome_fast_path_gpu_flags_and_live_open_handler(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "etc").mkdir()
            handler_path = root / "open-handler.sh"
            chrome = (HERE / "chrome.sh").read_text(encoding="utf-8").replace("/mnt/", td + "/")
            chrome = chrome.replace("/dev/dri/renderD128", "/dev/null")
            chrome = chrome.replace("/opt/google/chrome/chrome", "echo")
            res = subprocess.run(
                ["bash", "-c", chrome],
                env={
                    "HOME": td,
                    "CRANOS_VENUS": "1",
                    "CRANOS_WAYLAND": "1",
                    "CRANOS_OPEN_HANDLER": str(handler_path),
                },
                text=True,
                capture_output=True,
                check=True,
            )
            args = res.stdout.split()
            for flag in (
                "--window-size=1280,720",
                "--ignore-gpu-blocklist",
                "--enable-gpu-rasterization",
                "--enable-zero-copy",
                "--no-pings",
            ):
                self.assertIn(flag, args)
            self.assertTrue(handler_path.is_file())
            staged = root / "doc #2.pdf"
            staged.write_bytes(b"%PDF-1.4")
            handler_out = subprocess.run(
                ["bash", str(handler_path), str(staged)],
                env={"HOME": td, "PATH": "/usr/bin:/bin", "WAYLAND_DISPLAY": "wayland-0"},
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertIn(f"--user-data-dir={td}/profile", handler_out.stdout)
            self.assertIn("--ozone-platform=wayland", handler_out.stdout)
            self.assertIn(f"file://{root}/doc%20%232.pdf", handler_out.stdout)

        # session.sh configures 1280x720 Wayland + CRANOS_OPEN_HANDLER for chrome.sh.
        session_src = (HERE / "session.sh").read_text(encoding="utf-8")
        self.assertIn("--width 1280 --height 720", session_src)
        self.assertIn("export CRANOS_OPEN_HANDLER=/tmp/cranos-chrome-open.sh", session_src)

        # launch.sh links /mnt/etc entries into /etc while leaving /etc/machine-id unique.
        launch_src = (HERE / "launch.sh").read_text(encoding="utf-8")
        self.assertIn('[[ $base == machine-id ]] || ln -sfn "$f" "/etc/$base"', launch_src)
        # Trimmed built-in guest kernel compatibility: skip insmod when kernel already provides
        # overlay, ALSA loopback, or virtio-gpu DRM render node (pure bash, no grep dependency).
        self.assertIn("has_fs overlay", launch_src)
        self.assertIn("if [[ ! -c /dev/snd/pcmC0D1c && -r /proc/modules ]]; then", launch_src)
        render_src = (HERE / "render.sh").read_text(encoding="utf-8")
        self.assertIn("if [[ ! -c /dev/dri/renderD128 ]]; then", render_src)

    def test_live_grant_passthrough_and_host_steam_library_registration(self) -> None:
        launch_src = (HERE / "launch.sh").read_text(encoding="utf-8")
        self.assertIn("if [[ $CRANOS_OPEN_FILE == /grants/*", launch_src)
        self.assertIn("mount -n --bind \"$vfs_base/grants\" /grants", launch_src)
        self.assertIn("mount -n -t overlay -o \"lowerdir=$src,upperdir=$cow_upper,workdir=$cow_work\"", launch_src)

        steam_src = (HERE / "steam.sh").read_text(encoding="utf-8")
        fn_start = steam_src.index("register_host_steam_library_vdf()")
        fn_end = steam_src.index("\nmount_host_steam_libraries\n", fn_start)
        fn_block = steam_src[fn_start:fn_end]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            prefix = root / "prefix"
            steam_dir = prefix / "drive_c/Program Files (x86)/Steam"
            (steam_dir / "steamapps").mkdir(parents=True)
            (steam_dir / "config").mkdir(parents=True)
            host_root = root / "host"
            (host_root / "steamwin/steamapps/common/Beat Saber").mkdir(parents=True)
            script = (
                "set -eu\n"
                + fn_block
                + "\nmount_host_steam_libraries\nmount_host_steam_libraries\n"
            )
            res = subprocess.run(
                ["bash", "-c", script],
                env={
                    "PATH": "/usr/bin:/bin",
                    "WINEPREFIX": str(prefix),
                    "CRANOS_HOST_MOUNTS_ROOT": str(host_root),
                },
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            drive_d = prefix / "dosdevices/d:"
            self.assertTrue(drive_d.is_symlink())
            self.assertEqual(drive_d.resolve(), (host_root / "steamwin").resolve())
            vdf = (steam_dir / "steamapps/libraryfolders.vdf").read_text(encoding="utf-8")
            self.assertEqual(vdf.count('"D:\\\\"'), 1, vdf)

    def test_live_snap_supervisor_wiring(self) -> None:
        launch_src = (HERE / "launch.sh").read_text(encoding="utf-8")
        self.assertIn(
            "if [[ ${CRANOS_LIVE_SNAP:-0} == 1 && ${CRANOS_SNAPSHOT_PREPARE:-0} != 1 && -x /mnt/cranos_snap_wait ]]; then",
            launch_src,
        )
        self.assertIn("/mnt/cranos_snap_wait --live-session --", launch_src)
        session_src = (HERE / "session.sh").read_text(encoding="utf-8")
        self.assertIn("printf '%s\\n' \"$wl_pid\" >/tmp/cranos-wl.pid", session_src)
        self.assertIn("printf '%s\\n' \"$bridge\" >/tmp/cranos-x11.pid", session_src)
        wl_src = (HERE / "wl_headless.c").read_text(encoding="utf-8")
        self.assertIn("on_instant_present", wl_src)
        self.assertIn("timerfd_settime(srv->fence_timer_fd - 1", wl_src)
        build_src = (HERE / "build.py").read_text(encoding="utf-8")
        self.assertIn("cranos_snap_wait.c", build_src)


if __name__ == "__main__":
    unittest.main()
