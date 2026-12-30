#!/usr/bin/env python3
"""Verify NVENC HVC device discovery and network fail-closed checks in scripts/linux_app/launch.sh."""
from concurrent.futures import ThreadPoolExecutor
import contextlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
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

    def test_the_start_script_needs_launch_sh_only_without_cranos_root(self):
        parsed = subprocess.run(
            ["cargo", "+nightly", "run", "-q", "-p", "cranos-runtime", "--example", "linux_catalog"],
            cwd=HERE.parents[1], input="desktop notes+web+audio Notes\n", text=True, capture_output=True, check=True)
        self.assertTrue(parsed.stdout.startswith("#!/usr/bin/bash\n"), parsed.stdout)
        say = '#!/bin/bash\necho "${0##*/} $* web=$CRANOS_WEB audio=$CRANOS_AUDIO"\n'
        for tools, says in ((("launch.sh", "cranos_root"), "cranos_root notes {}/launch.sh web=1 audio=1\n"),
                            (("launch.sh",), "launch.sh notes web=1 audio=1\n")):
            with tempfile.TemporaryDirectory() as td:
                mnt = Path(td).resolve()
                (mnt / "etc").mkdir()
                (mnt / "etc/cran-audio-v1").write_text("1\n")
                for name in tools:
                    (mnt / name).write_text(say)
                    (mnt / name).chmod(0o755)
                # Only an image without cranos_root needs the terminals from the script.
                script = re.sub(r"(?s)(cranos_root \]; then\n).*?\nfi\n(?=export|\[)", r"\1:\nfi\n", parsed.stdout, count=1)
                run = subprocess.run(["bash", "-c", script.replace("/mnt/", f"{mnt}/")], text=True, capture_output=True)
                self.assertEqual((run.returncode, run.stdout), (0, says.format(mnt)), run.stderr + script)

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

    def test_unified_audio_grant_covers_both_browser_and_vr_entries(self):
        rows, scripts = self.catalog("--venus", ".", extra=("--audio", "test"))
        self.assertTrue(any(row.startswith("desktop chrome+") and "+audio" in row for row in rows))
        self.assertTrue(scripts)
        self.assertTrue(all("export CRANOS_AUDIO=1" in script for script in scripts))
        self.assertTrue(any("+audio" in row and "+vr=" in row for row in rows))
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
elif name == "cranvr-nvenc-host" and len(sys.argv) >= 2 and sys.argv[1] == "launch":
    (tmp / "host").write_text(" ".join(sys.argv[1:]))
    (tmp / "started").write_text(env.get("CRANOS_NVENC_SOCKET", "") or env.get("CRANOS_NVENC_DEVICE", ""))
    sys.exit(0)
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
                    expected_backend = socket_name if mode == "direct" else f"{td}/dev/hvc0"
                    self.assertEqual((tmp / "host").read_text(), "launch")
                    self.assertEqual((tmp / "started").read_text(), expected_backend)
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

    WAYLAND = {"CRANOS_VENUS": "1", "CRANOS_WAYLAND": "1"}

    def prepare_keep_alive(self, env, bridge, seconds, clients):
        """Prepare a session whose display exits with status 4 after `seconds`."""
        session = (HERE / "session.sh").read_text(encoding="utf-8").replace('test "$UID" = 1000', ":")
        session = session.replace("/dev/dri/renderD128", "/dev/null").replace("/usr/bin/bash", "/bin/bash")
        if sys.platform == "darwin":
            # Bash 3.2 has no fractions in a timeout.
            session = session.replace("read -r -t 0.25", "read -r -t 1")
        server = f"#!{sys.executable}\n" + """
import os, socket, sys, time
s = socket.socket(socket.AF_UNIX)
s.bind(os.environ.get("WAYLAND_DISPLAY") or sys.argv[0] + ".socket")
time.sleep(float(os.environ["SERVER_SECONDS"]))
sys.exit(4)
"""
        directory = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(directory.cleanup)
        td = directory.name
        root = Path(td)
        display = "wl_headless" if "CRANOS_WAYLAND" in env else "Xvfb"
        for name, text in ((display, server), ("x11", f"#!/bin/bash\n{bridge}\n")):
            (root / name).write_text(text)
            (root / name).chmod(0o755)
        (root / "apps").mkdir()
        for name, text in clients.items():
            (root / f"apps/{name}.sh").write_text(text.replace("/tmp/", td + "/") + "\n")
        script = (session.replace("/tmp/", td + "/").replace(f"{td}/.X11-unix/X0", f"{td}/Xvfb.socket")
                  .replace("/mnt/", td + "/"))

        def run():
            result = subprocess.run(
                ["bash", "-c", script, "session", f"{td}/apps/{next(iter(clients))}.sh"],
                env={"HOME": td, "XDG_RUNTIME_DIR": td, "PATH": f"{td}:/usr/bin:/bin",
                     "CRANOS_KEEP_ALIVE": "1", "CRANOS_WL_OBSERVER": f"{td}/x11",
                     "SERVER_SECONDS": seconds, **env},
                text=True, capture_output=True, timeout=30)
            return result.returncode, result.stdout.splitlines(), result.stderr

        return run

    def test_keep_alive_session_reports_the_display_process_that_ended(self):
        wayland = self.WAYLAND
        for env, bridge, seconds, reason in (
            ({}, "sleep .3; exit 7", "20", "X11 bridge ended with status 7"),
            ({}, "exec sleep 5", ".3", "X server ended with status 4"),
            (wayland, "sleep .3; exit 7", "20", "observer ended with status 7"),
            (wayland, "exec sleep 5", ".3", "wl_headless ended with status 4"),
            # The Venus test observer passes with status 0.
            (wayland, "sleep .3; exit 0", "20", None),
        ):
            with self.subTest(reason=reason):
                run = self.prepare_keep_alive(env, bridge, seconds, {"client": "echo client output"})
                *result, errors = run()
                self.assertEqual(result, [13, ["client output", reason]] if reason else [0, ["client output"]],
                                 errors)

    def test_keep_alive_session_reports_a_client_that_failed_before_a_frame(self):
        failed = [14, ["no library", "client ended with status 137 before a frame"]]
        until_control = "until [[ -p /tmp/cranos-ctl.fifo ]]; do sleep .01; done; echo 1 >/tmp/cranos-ctl.fifo; sleep .6; "
        cases = []
        for env, display in (({}, "X server"), (self.WAYLAND, "wl_headless")):
            # The session stays until the display ends.
            stays = [13, ["no library", f"{display} ended with status 4"]]
            for name, expected, clients in (
                ("error", failed, {"client": "echo no library; exit 137"}),
                ("clean end", stays, {"client": "echo no library"}),
                ("error after a frame", stays,
                 {"client": "echo no library; touch /tmp/cranos-first-present; exit 137"}),
                ("second client starts", stays,
                 {"client": f"echo no library; {until_control} exit 137", "second": "sleep 5"}),
                ("both clients end", failed,
                 {"first": f"{until_control} exit 1", "client": "sleep 1; echo no library; exit 137"}),
            ):
                # A reported failure ends the session long before its display.
                run = self.prepare_keep_alive(
                    {**env, "CRANOS_CTL_APPS": [*clients][-1]}, "exec sleep 25",
                    "20" if expected is failed else "3", clients)
                cases.append((f"{name}, {display}", expected, run))
        # Close every script before any fork. A child can inherit another
        # thread's writer and make Linux reject that script with ETXTBSY.
        with ThreadPoolExecutor(len(cases)) as pool:
            results = [(name, expected, pool.submit(run)) for name, expected, run in cases]
            for name, expected, future in results:
                with self.subTest(name):
                    *result, errors = future.result()
                    self.assertEqual(result, expected, errors)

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


class PreparedFolderTests(unittest.TestCase):
    """An image brings a folder of the home. The start script lays the changes of each home on top of it."""

    def start(self, *, folder=True, mounts=True):
        """Runs the part of the start script. Returns its exit status, the mount and the Wine folder."""
        source = (HERE / "launch.sh").read_text()
        part = source[source.index("if [[ -d /mnt/prefix && "):source.index("if [[ -n ${CRANOS_OPEN_FILE:-} ]]; then")]
        # The test folder itself can lie in /tmp.
        part = re.sub("/(mnt|tmp)/", lambda found: f"{self.root}{found[0]}", part)
        result = subprocess.run(["bash", "-c", "\n".join((
            "set -euo pipefail; chown() { :; }; has_fs() { :; }",
            f"mount() {{ printf 'mount %s\\n' \"$*\"; return {int(not mounts)}; }}",
            f"vfs_base={self.root}/vfs CRANOS_DIR_HOME={int(folder)} CRANOS_HOME={int(not folder)}",
            part, "echo wine ${WINEPREFIX:-}"))],
            text=True, capture_output=True, env={"PATH": "/usr/bin:/bin"}, timeout=5)
        lines = dict(line.partition(" ")[::2] for line in result.stdout.replace(f"{self.root}/", "").splitlines())
        return result.returncode, lines.get("mount", ""), lines.get("wine")

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.home = self.root / "vfs/home"
        for name in ("mnt/prefix", "tmp/volume", "vfs/home"):
            (self.root / name).mkdir(parents=True)
        (self.root / "tmp/home").symlink_to(self.home)
        self.version = self.root / "mnt/prefix/.update-timestamp"
        self.version.write_text("1\n")

    def test_a_folder_home_holds_the_changes_itself(self):
        status, mount, wine = self.start()
        self.assertEqual((status, wine), (0, "tmp/home/prefix"))
        self.assertIn("upperdir=vfs/home/prefix,workdir=vfs/home/.cran-overlay-work overlay tmp/home/prefix", mount)
        self.assertIn("upperdir=tmp/volume/changes,workdir=tmp/volume/overlay-work", self.start(folder=False)[1])

    def test_a_home_keeps_the_version_of_its_registry(self):
        self.start()
        self.assertFalse((self.home / "prefix/.update-timestamp").exists())
        self.version.write_text("2\n")
        self.start()
        # Wine sees an old version, renews the registry and writes the new version.
        self.assertEqual((self.home / "prefix/.update-timestamp").read_text(), "1\n")
        (self.home / "prefix/.update-timestamp").write_text("2\n")
        self.version.write_text("3\n")
        self.start()
        self.assertEqual((self.home / "prefix/.update-timestamp").read_text(), "2\n")

    def test_a_home_with_another_place_for_the_folder_keeps_it(self):
        (self.home / ".wine").mkdir()
        self.assertEqual(self.start(), (0, "", ""))
        (self.home / ".wine").rmdir()
        (self.root / "other").mkdir()
        (self.home / "prefix").symlink_to(self.root / "other")
        self.assertEqual(self.start(), (0, "", "tmp/home/prefix"))
        self.assertEqual(list((self.root / "other").iterdir()), [])

    def test_a_program_starts_when_the_volume_refuses_the_layer(self):
        self.assertEqual(self.start(mounts=False)[::2], (0, "tmp/home/prefix"))
        self.assertFalse((self.home / ".cran-overlay-work").exists())
        self.assertEqual(self.start(folder=False, mounts=False)[0], 75)

    def test_an_image_without_the_folder_changes_nothing(self):
        self.version.unlink()
        (self.root / "mnt/prefix").rmdir()
        self.assertEqual(self.start(), (0, "", ""))
        self.assertEqual(list(self.home.iterdir()), [])


class X11BridgeSignalTests(unittest.TestCase):
    def test_a_memory_copy_from_before_the_display_keeps_the_bridge(self):
        with tempfile.TemporaryDirectory(prefix="cranos-x11-") as directory:
            td = Path(directory)
            source = td / "x11.c"
            source.write_text((HERE / "x11.c").read_text(encoding="utf-8").replace("/tmp/", f"{td}/"), encoding="utf-8")
            built = subprocess.run(["cc", f"-I{HERE}", source, "-lX11", "-lXtst", "-lXdamage", "-lXext", "-o", td / "x11"],
                                   capture_output=True, text=True)
            if built.returncode:
                self.skipTest("needs the X11 libraries of Linux")
            bridge = subprocess.Popen([td / "x11"], env={"DISPLAY": f"unix:{td}/no-display"},
                                      stderr=subprocess.DEVNULL)
            try:
                deadline = time.monotonic() + 5
                while not (td / "cranos-ctl.fifo").exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                bridge.send_signal(signal.SIGHUP)
                with self.assertRaises(subprocess.TimeoutExpired):
                    bridge.wait(0.5)
            finally:
                bridge.kill()
                bridge.wait()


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

    def test_steam_sh_delegates_to_rust_cranvr_nvenc_host_launcher(self) -> None:
        steam_sh = (HERE / "steam.sh").read_text(encoding="utf-8")
        self.assertLess(len(steam_sh.splitlines()), 30, "steam.sh must stay a thin delegator to Rust")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            log_file = root / "calls.log"
            fake_host = bin_dir / "cranvr-nvenc-host"
            fake_host.write_text(
                f"#!/bin/bash\nprintf 'RUST_LAUNCH:%s\\n' \"$*\" >> '{log_file}'\n",
                encoding="utf-8",
            )
            fake_host.chmod(0o755)
            script = root / "steam.sh"
            script.write_text(
                steam_sh.replace("/usr/bin/cranvr-nvenc-host", str(fake_host)),
                encoding="utf-8",
            )
            res = subprocess.run(
                ["bash", str(script), "--extra-arg"],
                text=True,
                capture_output=True,
                env={"PATH": self._packaged_path(bin_dir), "WINEPREFIX": str(root / "pfx")},
                timeout=5,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(log_file.read_text(encoding="utf-8").strip(), "RUST_LAUNCH:launch --extra-arg")

    def test_build_py_install_wine_patches_stages_all_cranvr_dlls(self) -> None:
        sys.path.insert(0, str(HERE))
        try:
            import build as build_mod
        finally:
            sys.path.remove(str(HERE))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "wine-patches"
            src.mkdir()
            for name in ("wined3d.dll", "wininet.dll", "wtsapi32.dll", "user32.dll", "opengl32.dll", "opengl32.so"):
                (src / name).write_bytes(b"PATCHED:" + name.encode("ascii"))
            img_root = root / "img"
            img_root.mkdir()
            image = build_mod.Image(img_root)
            image.install_wine_patches(src)
            for name in ("wined3d.dll", "wininet.dll", "wtsapi32.dll", "user32.dll", "opengl32.dll"):
                self.assertEqual(
                    (img_root / f"prefix/drive_c/windows/system32/{name}").read_bytes(),
                    b"PATCHED:" + name.encode("ascii"),
                )
            self.assertEqual(
                (img_root / "usr/lib/wine/x86_64-unix/opengl32.so").read_bytes(),
                b"PATCHED:opengl32.so",
            )
            self.assertEqual(
                (img_root / "etc/cran-wine-patches").read_text(encoding="utf-8").strip(),
                "wined3d,wininet,wtsapi32,user32,opengl32",
            )
            self.assertEqual((img_root / "etc/cran-wts-override").read_text(encoding="utf-8").strip(), "1")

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

    def test_session_sh_appends_wine_patches_or_wtsapi32_override_when_marker_present(self) -> None:
        session_sh = (HERE / "session.sh").read_text(encoding="utf-8")
        snippet = session_sh[
            session_sh.index("if [[ -n ${WINEPREFIX:-} && -f /mnt/etc/cran-wine-patches") : session_sh.index(
                "if [[ ( ${CRANOS_VENUS:-0}"
            )
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "mnt/etc").mkdir(parents=True)
            (root / "mnt/etc/cran-wts-override").write_text("1\n", encoding="utf-8")
            patched = snippet.replace("/mnt/etc/", f"{root}/mnt/etc/")
            res = subprocess.run(
                ["bash", "-c", f"set -euo pipefail; {patched}\nprintf '%s\\n' \"$WINEDLLOVERRIDES\""],
                text=True,
                capture_output=True,
                env={"PATH": "/usr/bin:/bin", "WINEPREFIX": str(root / "pfx"), "WINEDLLOVERRIDES": "mscoree,mshtml="},
                timeout=5,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(res.stdout.strip(), "mscoree,mshtml=;wtsapi32=n,b")
            (root / "mnt/etc/cran-wine-patches").write_text("wined3d,wininet,wtsapi32,user32,opengl32\n", encoding="utf-8")
            res2 = subprocess.run(
                ["bash", "-c", f"set -euo pipefail; {patched}\nprintf '%s\\n' \"$WINEDLLOVERRIDES\""],
                text=True,
                capture_output=True,
                env={"PATH": "/usr/bin:/bin", "WINEPREFIX": str(root / "pfx"), "WINEDLLOVERRIDES": "mscoree,mshtml="},
                timeout=5,
            )
            self.assertEqual(res2.returncode, 0, res2.stderr)
            self.assertEqual(res2.stdout.strip(), "mscoree,mshtml=;wined3d,wininet,wtsapi32,user32,opengl32=n,b")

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
        # A direct start of a VR game uses Wayland and the card, also when apps/<program>.x11 exists.
        self.assertIn("cranvr_launch.env", wayland_branch)
        self.assertIn("CRANVR_LAUNCH_APPID", wayland_branch)
        # The start decides this, never the name of a program.
        self.assertNotIn("steam.sh", wayland_branch)

    def test_mixed_group_chrome_steam_isolates_wayland_socket_and_x11_geometry(self) -> None:
        shared_sh = (HERE / "shared.sh").read_text(encoding="utf-8")
        steam_sh = (HERE / "steam.sh").read_text(encoding="utf-8")
        self.assertIn("x11_geometry=1024x640", shared_sh)
        self.assertIn('Xwayland :0 -shm -geometry "$x11_geometry"', shared_sh)
        self.assertIn(
            'unset WAYLAND_DISPLAY CRANOS_WAYLAND; CRANOS_X11_GEOMETRY=$x11_geometry DISPLAY=:0 GDK_BACKEND=x11 '
            'MESA_VK_WSI_DEBUG=${MESA_VK_WSI_DEBUG:-sw} LIBGL_KOPPER_DRI2=${LIBGL_KOPPER_DRI2:-1} exec bash "/mnt/apps/$name.sh"',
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


class TestPackageBuilder(unittest.TestCase):
    def test_the_kernel_and_the_builder_agree_on_the_markers(self):
        kernel = (HERE.parents[1] / "crates/cranos-kernel/src/app_installer/state/runtime.rs").read_text(encoding="utf-8")
        markers = re.findall(r'const BUILDER_\w+_MARKER: &str = "([^"]+)"', kernel)
        self.assertEqual(len(markers), 3)
        for marker in markers:
            self.assertIn(f'img.write("{marker}"', (HERE / "build_pkgbuilder.py").read_text(encoding="utf-8"))
        kernel = (HERE.parents[1] / "crates/cranos-kernel/src/tools/guest/shared_home.rs").read_text(encoding="utf-8")
        marker, = re.findall(r'const GROUP_HOME_MARKER: &str = "([^"]+)"', kernel)
        self.assertIn(f'self.write("{marker}"', (HERE / "build.py").read_text(encoding="utf-8"))
        self.assertIn(f'"{marker}"', (HERE / "cranos_zygote.c").read_text(encoding="utf-8"))

    def test_a_builder_without_venus_keeps_the_image_of_a_gpu_container(self):
        if subprocess.run(["bash", "-c", "type readarray"], capture_output=True).returncode:
            self.skipTest("needs bash 4")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            image = out / "pkg_shop.img"
            image.write_text("installed")
            job = out / "job.json"
            job.write_text(json.dumps({"package": "shop", "job_id": 7, "gpu": True, "gpu_in_use": True}))
            env = {**os.environ, "CRANOS_INSTALL_JOB": str(job), "CRANOS_IMAGES_OUT": td}
            run = subprocess.run(["bash", HERE / "pkgbuilder.sh"], env=env, capture_output=True, timeout=30)
            receipt = json.loads((out / "CRANINST.OK").read_text())
            self.assertEqual(run.returncode, 1, run.stderr)
            self.assertEqual((receipt["ok"], receipt["job_id"]), (False, 7))
            self.assertIn("no Venus driver", receipt["error"])
            self.assertEqual(image.read_text(), "installed")
            self.assertEqual(sorted(p.name for p in out.iterdir()),
                             ["CRANINST.OK", "job.json", "pkg_shop.img"])


class TestGuestTmpfsScaling(unittest.TestCase):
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

    def prepare_home(self, root: Path, alias: str | None) -> set[str]:
        start = LAUNCH_SH.index("    host_bookmarks=()")
        block = LAUNCH_SH[start:LAUNCH_SH.index("\nfi\n", start)]
        text = block.replace("/tmp/home", f"{root}/home").replace("/host/", f"{root}/host/")
        script = 'set -euo pipefail\nchown() { shift; printf "%s\\n" "$@"; }\n' + text
        env = {"PATH": "/usr/bin:/bin"}
        if alias:
            (root / "host" / alias).mkdir(parents=True, exist_ok=True)
            env["CRANOS_MOUNTS"] = f"{alias}:ro"
        done = subprocess.run(["bash", "-c", script], env=env, text=True, capture_output=True, check=True)
        return set(done.stdout.splitlines())

    def test_the_application_owns_the_config_folders_of_its_home(self) -> None:
        for alias in (None, "docs"):
            with self.subTest(mount=alias), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                owned = self.prepare_home(root, alias)
                made = {str(p) for p in (root / "home").rglob("*") if not p.is_symlink()}
                self.assertIn(f"{td}/home/config", made)
                self.assertEqual(owned, made)
                self.assertEqual((root / "home/Host/docs").is_symlink(), bool(alias))

    def test_mounted_home_keeps_saved_file_dialog_settings(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            home = root / "home"
            self.prepare_home(root, "docs")
            saved = {
                home / ".config/gtk-3.0/bookmarks": b"file:///tmp/home/work Work\n",
                home / "config/gtk-3.0/bookmarks": b"",
                home / ".config/QtProject.conf": b"[Other]\nmode=dark\n",
                home / "config/QtProject.conf": b"[FileDialog]\nshortcuts=file:///tmp/home/work\n",
            }
            for path, content in saved.items():
                self.assertIn(f"file://{home}/Host".encode(), path.read_bytes())
                self.assertIn(f"file://{root}/host/docs".encode(), path.read_bytes())
                path.write_bytes(content)
            for alias in ("docs", "photos"):
                self.prepare_home(root, alias)
                self.assertEqual((home / "Host" / alias).resolve(), (root / "host" / alias).resolve())
                for path, content in saved.items():
                    self.assertEqual(path.read_bytes(), content, path)

            missing = home / "config/QtProject.conf"
            missing.unlink()
            owned = self.prepare_home(root, "photos")
            self.assertIn(str(missing), owned)
            self.assertIn(f"file://{root}/host/photos", missing.read_text())
            for path, content in saved.items():
                if path != missing:
                    self.assertEqual(path.read_bytes(), content, path)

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

    def test_chrome_fills_the_software_x_display(self):
        chrome = (HERE / "chrome.sh").read_text(encoding="utf-8")
        chrome = chrome.replace("/opt/google/chrome/chrome", "echo")
        session = (HERE / "session.sh").read_text(encoding="utf-8")
        self.assertIn('Xvfb :0 -screen 0 1120x700x24 -nolisten tcp -noreset "${options[@]}"', session)
        for env, size in (({}, "1120,700"), ({"CRANOS_X11_GEOMETRY": "1024x640"}, "1024,640")):
            with self.subTest(size=size), tempfile.TemporaryDirectory() as td:
                res = subprocess.run(["bash", "-c", chrome.replace("/mnt/", td + "/")],
                                     env={"HOME": td, **env}, text=True, capture_output=True, check=True)
                self.assertIn(f"--window-size={size}", res.stdout.split())

    def test_chrome_fast_path_gpu_flags_and_live_open_handler(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "etc").mkdir()
            chrome = (HERE / "chrome.sh").read_text(encoding="utf-8").replace("/mnt/", td + "/")
            chrome = chrome.replace("/dev/dri/renderD128", "/dev/null")
            chrome = chrome.replace("/opt/google/chrome/chrome", "echo")
            res = subprocess.run(
                ["bash", "-c", chrome],
                env={
                    "HOME": td,
                    "CRANOS_VENUS": "1",
                    "CRANOS_WAYLAND": "1",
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
            # A second start gives its page to the running browser. It must not touch the lock of
            # a browser that still starts and has no socket yet.
            staged = root / "doc #2.pdf"
            staged.write_bytes(b"%PDF-1.4")
            lock = root / "profile/SingletonLock"
            lock.parent.mkdir()
            for again, kept in (("1", True), ("0", False)):
                lock.write_text("")
                second = subprocess.run(
                    ["bash", "-c", chrome],
                    env={"HOME": td, "PATH": "/usr/bin:/bin", "CRANOS_VENUS": "1", "CRANOS_WAYLAND": "1",
                         "CRANOS_OPEN_FILE": str(staged), "CRANOS_OPEN_AGAIN": again},
                    text=True, capture_output=True, check=True,
                ).stdout
                self.assertIn(f"--user-data-dir={td}/profile", second)
                self.assertIn("--ozone-platform=wayland", second)
                self.assertTrue(second.rstrip().endswith(f"file://{root}/doc%20%232.pdf"), second)
                self.assertEqual(lock.exists(), kept)

        # session.sh configures 1280x720 Wayland.
        session_src = (HERE / "session.sh").read_text(encoding="utf-8")
        self.assertIn("--width 1280 --height 720", session_src)

        launch_src = (HERE / "launch.sh").read_text(encoding="utf-8")
        # Trimmed built-in guest kernel compatibility: skip insmod when kernel already provides
        # overlay, ALSA loopback, or virtio-gpu DRM render node (pure bash, no grep dependency).
        self.assertIn("has_fs overlay", launch_src)
        self.assertIn("if [[ ! -c /dev/snd/pcmC0D1c && -r /proc/modules ]]; then", launch_src)
        render_src = (HERE / "render.sh").read_text(encoding="utf-8")
        self.assertIn("if [[ ! -c /dev/dri/renderD128 ]]; then", render_src)


    def test_live_grant_passthrough_and_rust_vr_launcher_delegation(self) -> None:
        launch_src = (HERE / "launch.sh").read_text(encoding="utf-8")
        self.assertIn("if [[ $CRANOS_OPEN_FILE == /grants/*", launch_src)
        self.assertIn('mount -n --bind "$vfs_base/grants" /grants', launch_src)
        self.assertIn('mount -n -t overlay -o "lowerdir=$src,upperdir=$cow_upper,workdir=$cow_work"', launch_src)
        steam_src = (HERE / "steam.sh").read_text(encoding="utf-8")
        self.assertIn('exec /usr/bin/cranvr-nvenc-host launch "$@"', steam_src)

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

    def test_wine_and_chrome_m2_launch_contracts(self):
        import os
        import shlex

        # 1. wine.sh launches real Windows executable + args instead of hardcoding winecfg.exe.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_bin = root / "bin"
            fake_bin.mkdir()
            log = root / "wine.log"
            fake_wine = fake_bin / "wine"
            fake_wine.write_text(
                f"#!/usr/bin/env bash\nprintf 'DISPLAY=%s WAYLAND=%s\\n' \"${{DISPLAY:-}}\" \"${{WAYLAND_DISPLAY:-}}\" > {shlex.quote(str(log))}\n"
                f"for a in \"$@\"; do\n"
                f"  printf 'ARG=%s\\n' \"$a\" >> {shlex.quote(str(log))}\n"
                f"  if [[ -f $a ]]; then printf 'CONTENT=%s\\n' \"$(cat \"$a\")\" >> {shlex.quote(str(log))}; fi\n"
                f"done\n",
                encoding="utf-8",
            )
            fake_wine.chmod(0o755)
            fake_wineserver = fake_bin / "wineserver"
            fake_wineserver.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
            fake_wineserver.chmod(0o755)
            # A host with Wine would change the paths of the documents.
            fake_winepath = fake_bin / "winepath"
            fake_winepath.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
            fake_winepath.chmod(0o755)

            base_env = os.environ.copy()
            base_env["PATH"] = f"{fake_bin}:{base_env.get('PATH', '')}"
            base_env["HOME"] = str(root / "home")
            base_env["WINEPREFIX"] = str(root / "pfx")
            base_env["CRANOS_WAYLAND"] = "1"
            base_env["WAYLAND_DISPLAY"] = "wayland-l42"

            # 1a. No EXE or document -> winecfg.exe.
            res = subprocess.run(["bash", str(HERE / "wine.sh")], env=base_env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(log.read_text(encoding="utf-8").splitlines()[1:], ["ARG=winecfg.exe"])

            # 1b. Document-only CRANOS_OPEN_FILE NEVER lands in executable position (uses `start /unix`).
            doc1 = root / "doc1.txt"
            doc1.write_text("hello", encoding="utf-8")
            env_doc = dict(base_env, CRANOS_OPEN_FILE=str(doc1))
            res = subprocess.run(["bash", str(HERE / "wine.sh")], env=env_doc, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(
                log.read_text(encoding="utf-8").splitlines()[1:],
                ["ARG=start", "ARG=/unix", f"ARG={doc1}", "CONTENT=hello"],
            )

            # 1c. Two distinct EXEs with distinct documents keep executable, args, and real document contents separated.
            doc2 = root / "doc2.svg"
            doc2.write_text("<svg/>", encoding="utf-8")
            env_a = dict(
                base_env,
                CRANOS_WINE_EXE="C:\\Program Files\\Demo\\Editor.exe",
                CRANOS_WINE_ARGS="--windowed --fast",
                CRANOS_OPEN_FILE=str(doc1),
            )
            res = subprocess.run(["bash", str(HERE / "wine.sh")], env=env_a, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            lines_a = log.read_text(encoding="utf-8").splitlines()
            self.assertIn("WAYLAND=wayland-l42", lines_a[0])
            self.assertEqual(
                lines_a[1:],
                [
                    "ARG=C:\\Program Files\\Demo\\Editor.exe",
                    "ARG=--windowed",
                    "ARG=--fast",
                    f"ARG={doc1}",
                    "CONTENT=hello",
                ],
            )

            env_b = dict(
                base_env,
                CRANOS_WINE_EXE="/host/winapp/Viewer.exe",
                CRANOS_OPEN_FILE=str(doc2),
            )
            res = subprocess.run(
                ["bash", str(HERE / "wine.sh"), str(doc2)],
                env=env_b,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(
                log.read_text(encoding="utf-8").splitlines()[1:],
                ["ARG=/host/winapp/Viewer.exe", f"ARG={doc2}", "CONTENT=<svg/>"],
            )

        # 2. chrome.sh fails closed (exit 2) when CRANOS_OPEN_FILE is unreadable.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            env = os.environ.copy()
            env["HOME"] = str(root / "home")
            env["CRANOS_OPEN_FILE"] = str(root / "does-not-exist.pdf")
            res = subprocess.run(
                ["bash", str(HERE / "chrome.sh")],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 2, res.stderr)

        # 3. Shared Wire ABI v2 C header compiles cleanly with C11 _Static_assert checks.
        with tempfile.TemporaryDirectory() as td:
            obj = Path(td) / "wm_v2.o"
            src = (
                f'#include "{HERE / "cranos_wm_v2.h"}"\n'
                'int wm_v2_abi_probe(void) { return (int)sizeof(CranosWindowMetaV2) + (int)sizeof(CranosPresentV2); }\n'
            )
            res = subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-x", "c", "-c", "-", "-o", str(obj)],
                input=src,
                text=True,
                capture_output=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)

    def test_launch_uses_the_daemon_of_the_folder_service(self) -> None:
        launch_src = (HERE / "launch.sh").read_text(encoding="utf-8")
        self.assertIn("if [[ -f /mnt/etc/cran-vfs-daemon-v1 ]]; then", launch_src)
        self.assertIn('/mnt/vfs_ro --daemon "${vfs_scoped_args[@]}"', launch_src)
        build_src = (HERE / "build.py").read_text(encoding="utf-8")
        self.assertIn('if b"cran-wait-socket-v1" in Path(snap_wait).read_bytes():', build_src)
        self.assertIn('self.write("etc/cran-wait-socket-v1", "1\\n")', build_src)
        self.assertIn('if b"cran-vfs-daemon-v1" in code:', build_src)
        self.assertIn('self.write("etc/cran-vfs-daemon-v1", "1\\n")', build_src)

    def test_older_prebuilt_helpers_fall_back_without_capability_markers(self) -> None:
        # 1. session.sh wait_for_display must NOT call an older cranos_snap_wait without marker,
        #    and MUST call --wait-socket when etc/cran-wait-socket-v1 is present.
        session_src = (HERE / "session.sh").read_text(encoding="utf-8")
        start = session_src.index("wait_for_display() {")
        gate = session_src[start : session_src.index("\n}", start) + 2]
        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            root = Path(td)
            mnt = root / "mnt"
            (mnt / "etc").mkdir(parents=True)
            helper = mnt / "cranos_snap_wait"
            log = root / "calls.log"
            helper.write_text(
                f"#!/bin/bash\nprintf 'CALLED:%s\\n' \"$*\" >> {log}\nexit 0\n",
                encoding="utf-8",
            )
            helper.chmod(0o755)
            sock_path = root / "X0"
            rewritten = gate.replace("/mnt", str(mnt))

            with socket.socket(socket.AF_UNIX) as srv:
                srv.bind(str(sock_path))
                srv.listen(1)
                # Without marker: bash loop succeeds without invoking older helper.
                res = subprocess.run(
                    ["bash", "-c", f"set -euo pipefail\n{rewritten}\nwait_for_display $$ {sock_path}\n"],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertFalse(log.exists(), "older helper without marker must not be invoked")

                # With marker: fast C --wait-socket helper is invoked.
                (mnt / "etc/cran-wait-socket-v1").write_text("1\n", encoding="utf-8")
                res = subprocess.run(
                    ["bash", "-c", f"set -euo pipefail\n{rewritten}\nwait_for_display $$ {sock_path}\n"],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn(f"CALLED:--wait-socket ", log.read_text(encoding="utf-8"))

        # 2. launch.sh scoped VFS block must NOT pass --daemon to an older vfs_ro without marker,
        #    and MUST pass --daemon when etc/cran-vfs-daemon-v1 is present.
        launch_src = (HERE / "launch.sh").read_text(encoding="utf-8")
        s_idx = launch_src.index("    vfs_scoped_args=(")
        e_idx = launch_src.index("\nfi\nif [[ -n $vfs_base ]]; then", s_idx)
        scoped_block = launch_src[s_idx:e_idx]
        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            root = Path(td)
            mnt = root / "mnt"
            (mnt / "etc").mkdir(parents=True)
            log = root / "vfs.log"
            # Older vfs_ro rejects --daemon with exit 2 (matching pre-#367 vfs_ro.c).
            vfs_stub = mnt / "vfs_ro"
            vfs_stub.write_text(
                f"#!/bin/bash\nset -euo pipefail\nprintf 'ARGS:%s\\n' \"$*\" >> {log}\n"
                "daemon=0\n"
                "while [[ $# -gt 0 && $1 == --* ]]; do\n"
                "  if [[ $1 == --daemon ]]; then\n"
                "    [[ -f /ALLOW_DAEMON ]] || exit 2\n"
                "    daemon=1\n"
                "  fi\n"
                "  shift\n"
                "done\n"
                "printf '1\\n' > \"$2\"\n"
                "if (( daemon )); then exit 0; fi\n"
                "exec sleep 5\n",
                encoding="utf-8",
            )
            vfs_stub.chmod(0o755)
            allow_flag = root / "allow_daemon"
            vfs_stub.write_text(
                vfs_stub.read_text(encoding="utf-8").replace("/ALLOW_DAEMON", str(allow_flag)),
                encoding="utf-8",
            )
            vfs_base = root / "vfs_base"
            vfs_base.mkdir()
            ready = root / "scoped.ready"

            # Without marker: old vfs_ro (which rejects --daemon) succeeds via background poll.
            script = (
                "set -euo pipefail\n"
                f"vfs_base={vfs_base}\nvfs_scoped_ready={ready}\nCRANOS_DIR_HOME=1\nCRANOS_MOUNTS=\n"
                + scoped_block.replace("/mnt", str(mnt))
                + '\nkill "${vfs_scoped_pid:-}" 2>/dev/null || true\necho "BASE=$vfs_base"\n'
            )
            res = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn(f"BASE={vfs_base}", res.stdout)
            self.assertNotIn("--daemon", log.read_text(encoding="utf-8"))

            # With marker: passes --daemon and runs synchronously.
            ready.unlink(missing_ok=True)
            log.unlink()
            allow_flag.write_text("1\n", encoding="utf-8")
            (mnt / "etc/cran-vfs-daemon-v1").write_text("1\n", encoding="utf-8")
            res = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn(f"BASE={vfs_base}", res.stdout)
            self.assertIn("--daemon", log.read_text(encoding="utf-8"))

            # Empty ready file must fail closed (exit 79) under CRANOS_DIR_HOME=1.
            ready.unlink(missing_ok=True)
            vfs_stub.write_text("#!/bin/bash\n: > \"$4\"\nexit 0\n", encoding="utf-8")
            res = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 79, res.stdout + res.stderr)

    def test_wait_socket_helper_bounded_failure_and_early_exit(self) -> None:
        if sys.platform != "linux":
            self.skipTest("cranos_snap_wait.c targets Linux")
        import time

        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            root = Path(td)
            helper = root / "cranos_snap_wait"
            subprocess.run(
                [
                    "cc", "-O2", "-Wall", "-Wextra", "-Werror",
                    str(HERE / "cranos_snap_wait.c"), "-o", str(helper),
                ],
                check=True,
            )
            sock_path = root / "X0"
            # 1. Missing socket with live process fails bounded by timeout_ms.
            t0 = time.monotonic()
            res = subprocess.run([str(helper), "--wait-socket", str(os.getpid()), str(sock_path), "80"], check=False)
            dt_ms = (time.monotonic() - t0) * 1000.0
            self.assertEqual(res.returncode, 1)
            self.assertGreaterEqual(dt_ms, 60.0)
            self.assertLess(dt_ms, 600.0)

            # 2. Regular file at socket path is rejected.
            sock_path.write_text("not-a-socket", encoding="utf-8")
            res = subprocess.run([str(helper), "--wait-socket", str(os.getpid()), str(sock_path), "40"], check=False)
            self.assertEqual(res.returncode, 1)
            sock_path.unlink()

            # 4. Early-exiting child (alive at start, then exits into unreaped zombie)
            #    must fail promptly well before the 2000 ms timeout.
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.05)"])
            t0 = time.monotonic()
            res = subprocess.run([str(helper), "--wait-socket", str(child.pid), str(sock_path), "2000"], check=False)
            dt_ms = (time.monotonic() - t0) * 1000.0
            child.wait()
            self.assertEqual(res.returncode, 1)
            self.assertLess(dt_ms, 500.0)

            # 4. Real listening Unix socket succeeds immediately.
            with socket.socket(socket.AF_UNIX) as srv:
                srv.bind(str(sock_path))
                srv.listen(1)
                t0 = time.monotonic()
                res = subprocess.run([str(helper), "--wait-socket", str(os.getpid()), str(sock_path), "500"], check=False)
                dt_ms = (time.monotonic() - t0) * 1000.0
                self.assertEqual(res.returncode, 0)
                self.assertLess(dt_ms, 200.0)

            # 5. Malformed timeout fails closed with exit 64.
            res = subprocess.run([str(helper), "--wait-socket", str(os.getpid()), str(sock_path), "0"], check=False)
            self.assertEqual(res.returncode, 64)

            # 6. cranos_zygote.c and test_zygote.c compile cleanly under -Werror (+FORTIFY=3 on Linux) and pass protocol tests.
            zyg_cflags = ["-O2", "-Wall", "-Wextra", "-Werror"]
            if sys.platform == "linux":
                zyg_cflags.insert(0, "-D_FORTIFY_SOURCE=3")
            zyg = root / "cranos_zygote"
            subprocess.run(
                ["cc", *zyg_cflags, str(HERE / "cranos_zygote.c"), "-ldl", "-o", str(zyg)],
                check=True,
            )
            tz = root / "test_zygote"
            subprocess.run(
                ["cc", *zyg_cflags, str(HERE / "test_zygote.c"), "-o", str(tz)],
                check=True,
            )
            subprocess.run([str(tz)], check=True)

            # 7. In a shared guest each further file is one more start of the program. The browser
            #    gives it to the process that already uses the profile.
            zyg_src = (HERE / "cranos_zygote.c").read_text(encoding="utf-8")
            self.assertNotRegex(zyg_src, r'\bsetenv\("CRANOS_OPEN_HANDLER"')

            z_grants = root / "z_grants"
            z_tmp = root / "z_tmp"
            z_home = root / "z_home"
            z_d1 = root / "z_d1"
            z_d2 = root / "z_d2"
            for dpath in (z_grants, z_tmp, z_home / "profile", z_d1, z_d2):
                dpath.mkdir(parents=True, exist_ok=True)
            zf1 = z_d1 / "doc.txt"
            zf2 = z_d2 / "doc.txt"
            zf1.write_bytes(b"zygote-first-body")
            zf2.write_bytes(b"zygote-second-body")

            # Chrome first + second same-basename open preserves first inode and forwards to SingletonSocket.
            r_c1 = subprocess.run(
                [str(tz), "--spawn-open", str(z_tmp), str(z_grants)],
                env={"PATH": "/usr/bin:/bin", "CRANOS_OPEN_FILE": str(zf1)},
                text=True,
                capture_output=True,
                check=True,
            )
            c1_map = dict(line.split("=", 1) for line in r_c1.stdout.strip().splitlines())
            z_staged1 = Path(c1_map["STAGED"])
            self.assertEqual(z_staged1, z_tmp / "open/doc.txt")
            z_ino1 = z_staged1.stat().st_ino
            with z_staged1.open("rb") as held_first:
                z_sock = z_home / "profile/SingletonSocket"
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as z_srv:
                    z_srv.bind(str(z_sock))
                    z_srv.listen(1)

                    r_c2 = subprocess.run(
                        [str(tz), "--spawn-open", str(z_tmp), str(z_grants)],
                        env={"PATH": "/usr/bin:/bin", "CRANOS_OPEN_FILE": str(zf2)},
                        text=True,
                        capture_output=True,
                        check=True,
                    )
                    c2_map = dict(line.split("=", 1) for line in r_c2.stdout.strip().splitlines())
                    z_staged2 = Path(c2_map["STAGED"])
                    self.assertEqual(z_staged2, z_staged1)
                    self.assertNotEqual(z_staged2.stat().st_ino, z_ino1)
                    self.assertEqual(held_first.read(), b"zygote-first-body")
                    self.assertEqual(z_staged2.read_bytes(), b"zygote-second-body")

                    fwd_log = root / "zyg_chrome_fwd.log"
                    fake_chrome = root / "zyg_fake_chrome"
                    fake_chrome.write_text(
                        f"#!{sys.executable}\n"
                        "import pathlib, sys\n"
                        'p = sys.argv[-1].removeprefix("file://")\n'
                        f"pathlib.Path({str(fwd_log)!r}).write_text(sys.argv[-1] + '|' + pathlib.Path(p).read_text())\n",
                        encoding="utf-8",
                    )
                    fake_chrome.chmod(0o755)
                    chrome_src = (HERE / "chrome.sh").read_text(encoding="utf-8").replace("/mnt/", str(root) + "/")
                    chrome_src = chrome_src.replace("/dev/dri/renderD128", "/dev/null")
                    chrome_src = chrome_src.replace("/opt/google/chrome/chrome", str(fake_chrome))
                    res_warm = subprocess.run(
                        ["bash", "-c", chrome_src],
                        env={
                            "PATH": "/usr/bin:/bin",
                            "HOME": str(z_home),
                            "WAYLAND_DISPLAY": "cranos-zygote-0",
                            "CRANOS_OPEN_FILE": str(z_staged2),
                        },
                        text=True,
                        capture_output=True,
                        check=True,
                    )
                    self.assertEqual(res_warm.returncode, 0, res_warm.stderr)
                    self.assertTrue(z_sock.exists(), "SingletonSocket must stay intact")
                    self.assertEqual(
                        fwd_log.read_text(encoding="utf-8"),
                        f"file://{z_staged2}|zygote-second-body",
                    )


class CranosInitParityTests(unittest.TestCase):
    """Verify `cranos_init.c` parity against reference `launch.sh` and `session.sh`."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory(dir="/tmp", prefix="cranos-init-test-")
        cls._bin = Path(cls._td.name) / "test_cranos_init"
        cflags = ["-O2", "-Wall", "-Wextra", "-Werror"]
        if sys.platform == "linux":
            cflags.insert(0, "-D_FORTIFY_SOURCE=3")
        subprocess.run(
            # The X server of the common Linux is in this folder of the current one. Only one test makes it.
            ["cc", *cflags, '-DX_SERVER_ROOT="stored"', str(HERE / "test_cranos_init.c"), "-o", str(cls._bin)],
            check=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def test_session_child_signals(self) -> None:
        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            (Path(td) / "apps").mkdir()
            (Path(td) / "apps/probe.sh").touch()
            result = subprocess.run([str(self._bin), "--test-child-signals", td], timeout=5)
            self.assertEqual(result.returncode, 0, (Path(td) / "output").read_text())

    def test_session_waits_for_a_process_of_the_bus(self) -> None:
        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            result = subprocess.run([str(self._bin), "--test-empty-session", td], text=True, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_self_tests_and_linux_fortify_production_build(self) -> None:
        res = subprocess.run([str(self._bin), "--self-test"], check=True, text=True, capture_output=True)
        self.assertIn("TEST_CRANOS_INIT_SELF_OK", res.stdout)

        # Verify cranos_snap_wait.c prewarms /mnt/cranos_init + Venus Wayland runtime libs and marker-gates execution.
        snap_src = (HERE / "cranos_snap_wait.c").read_text(encoding="utf-8")
        for expected_prewarm in (
            '"/mnt/cranos_init"',
            '"/mnt/venus-output"',
            '"/usr/share/vulkan/icd.d/virtio_icd.json"',
            '"/usr/lib/libwayland-server.so.0"',
            '"/usr/lib/libxkbcommon.so.0"',
            '"/usr/lib/libvulkan.so.1"',
            '"/usr/lib/libvulkan_virtio.so"',
            '"/usr/lib/libdrm.so.2"',
            '"/usr/lib/libgbm.so.1"',
        ):
            self.assertIn(expected_prewarm, snap_src)
        self.assertIn('access("/mnt/cranos_init", X_OK) == 0 && access("/mnt/etc/cran-init-v1", F_OK) == 0', snap_src)
        build_src = (HERE / "build.py").read_text(encoding="utf-8")
        self.assertIn('if b"cran-init-v1" in Path(cranos_init).read_bytes():', build_src)
        self.assertIn('self.write("etc/cran-init-v1", "1\\n")', build_src)

        if sys.platform == "linux":
            with tempfile.TemporaryDirectory(dir="/tmp") as td:
                prod = Path(td) / "cranos_init"
                subprocess.run(
                    [
                        "cc", "-D_FORTIFY_SOURCE=3", "-O2", "-Wall", "-Wextra", "-Werror",
                        str(HERE / "cranos_init.c"), "-o", str(prod),
                    ],
                    check=True,
                )
                self.assertIn(b"cran-init-v1", prod.read_bytes())
                bad = subprocess.run([str(prod)], check=False, capture_output=True, text=True)
                self.assertEqual(bad.returncode, 64)

    def test_eligibility_fallback_and_fail_closed_matrix(self) -> None:
        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            mnt = Path(td) / "mnt"
            (mnt / "etc").mkdir(parents=True)
            (mnt / "apps").mkdir()
            (mnt / "dri").mkdir()
            (mnt / "dri/renderD128").write_text("", encoding="utf-8")
            (mnt / "etc/cran-guest").write_text("1\n", encoding="utf-8")
            (mnt / "etc/cran-vfs-daemon-v1").write_text("1\n", encoding="utf-8")
            for helper in ("cranos_zygote", "vfs_ro", "net", "wl_headless"):
                p = mnt / helper
                p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                p.chmod(0o755)
            for app in ("app_a", "app_x", "chrome", "shared", "pkgbuilder", "wine", "steam"):
                (mnt / f"apps/{app}.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            (mnt / "apps/app_x.x11").write_text("1\n", encoding="utf-8")

            def check(prog: str, extra_env: dict[str, str] | None = None) -> tuple[int, str]:
                env = {"PATH": "/usr/bin:/bin", "CRANOS_SKIP_BASE_INIT": "1"}
                if extra_env:
                    env.update(extra_env)
                env = {k: v for k, v in env.items() if v is not None}
                r = subprocess.run(
                    [str(self._bin), "--check-elig", str(mnt), prog],
                    env=env,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                return r.returncode, r.stdout.strip()

            # Native eligible cases (zygote, X11, Wayland+Venus, web, live_snap, open_file).
            for prog, extra, want_wl in (
                ("zygote", {"CRANOS_DIR_HOME": "1", "CRANOS_MOUNTS": "alpha:ro"}, 0),
                ("zygote", {"CRANOS_DIR_HOME": "1", "CRANOS_MOUNTS": "alpha:ro,beta:rw", "CRANOS_WEB": "1", "CRANOS_VENUS": "1", "CRANOS_WAYLAND": "1"}, 0),
                ("app_a", {"CRANOS_DIR_HOME": "1", "CRANOS_MOUNTS": "alpha:ro"}, 0),
                ("app_a", {"CRANOS_GRANTS": "0"}, 0),
                ("app_a", {"CRANOS_WEB": "1", "CRANOS_LIVE_SNAP": "1", "CRANOS_OPEN_FILE": "/grants/doc.pdf"}, 0),
                ("chrome", {"CRANOS_VENUS": "1", "CRANOS_WAYLAND": "1", "CRANOS_WEB": "1", "CRANOS_LIVE_SNAP": "1", "CRANOS_OPEN_FILE": "/grants/doc.pdf"}, 1),
                ("app_a", {"CRANOS_VENUS": "1"}, 0),
                ("app_x", {"CRANOS_VENUS": "1", "CRANOS_WAYLAND": "1", "CRANOS_OPEN_FILE": "/grants/doc.pdf"}, 0),
            ):
                with self.subTest(native=(prog, extra)):
                    rc, out = check(prog, extra)
                    self.assertEqual(rc, 0, out)
                    self.assertIn("ELIG=NATIVE", out)
                    self.assertIn(f"WAYLAND={want_wl}", out)

            # Every fallback trigger must fall back to launch.sh before starting VFS, mounting, or spawning net.
            fallbacks = [
                ("app_a", {"CRANOS_SKIP_BASE_INIT": "0"}),
                ("base", {}),
                ("shared", {}),
                ("pkgbuilder", {}),
                ("app_a", {"CRANOS_HOME": "1"}),
                ("app_a", {"CRANOS_AUDIO": "1"}),
                ("app_a", {"CRANOS_VR_PORT": "9950"}),
                ("app_a", {"CRANOS_VR_UDP_PORTS": "9900-9910"}),
                ("app_a", {"CRANOS_VR_BUS": "1"}),
                ("app_a", {"CRANOS_VR_AUDIO": "1"}),
                ("app_a", {"CRANOS_DIRECT_GPU": "1"}),
                ("app_a", {"CRANOS_NVENC": "1"}),
                ("app_a", {"CRANOS_VFS_RO": "1"}),
                ("app_a", {"CRANOS_WAYLAND": "1"}),
                # A direct start of a VR game uses Wayland, also when apps/<program>.x11 exists.
                ("app_x", {"CRANOS_VENUS": "1", "CRANOS_WAYLAND": "1", "CRANVR_LAUNCH_APPID": "1"}),
                ("app_x", {"CRANOS_VENUS": "1", "CRANOS_WAYLAND": "1", "CRANOS_OPEN_FILE": "/grants/cranvr_launch.env"}),
                ("app_a", {"CRANOS_SNAPSHOT_PREPARE": "1"}),
                ("app_a", {"WINEPREFIX": "/tmp/home/prefix"}),
                ("app_a", {"CRANOS_MOUNTS": "alpha:cow"}),
            ]
            for prog, extra in fallbacks:
                with self.subTest(fallback=(prog, extra)):
                    rc, out = check(prog, extra)
                    self.assertEqual(rc, 1, (prog, extra, out))
                    self.assertIn("ELIG=FALLBACK", out)

            # The log gets the reason for the shell.
            self.assertIn("REASON=CRANOS_NVENC", check("app_a", {"CRANOS_NVENC": "1"})[1])

            # A program with sound needs no shell when the image has the helper and the kernel has the sound card.
            sound = {"CRANOS_AUDIO": "1", "CRANOS_WEB": "1"}
            (mnt / "snd").mkdir()
            (mnt / "snd/pcmC0D1c").write_text("", encoding="utf-8")
            (mnt / "vr_audio").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            (mnt / "vr_audio").chmod(0o755)
            self.assertIn("ELIG=FALLBACK", check("app_a", sound)[1])
            (mnt / "etc/cran-audio-v1").write_text("1\n", encoding="utf-8")
            for prog in ("app_a", "zygote"):
                self.assertIn("ELIG=NATIVE", check(prog, sound)[1])
            for missing in ("snd/pcmC0D1c", "vr_audio"):
                (mnt / missing).rename(mnt / "away")
                self.assertIn("ELIG=FALLBACK", check("app_a", sound)[1])
                self.assertIn("REASON=CRANOS_AUDIO", check("app_a", sound)[1])
                (mnt / "away").rename(mnt / missing)

            # An image with a prepared folder for the home needs launch.sh for each of its programs.
            (mnt / "prefix").mkdir()
            self.assertEqual(check("app_a")[0], 1)
            (mnt / "prefix").rmdir()
            self.assertEqual(check("app_a")[0], 0)

            # Missing renderD128 or missing wl_headless falls back cleanly before any side effects.
            (mnt / "dri/renderD128").unlink()
            for prog in ("chrome", "app_x"):
                rc, out = check(prog, {"CRANOS_VENUS": "1", "CRANOS_WAYLAND": "1", "CRANOS_WEB": "1"})
                self.assertEqual(rc, 1, out)
                self.assertIn("ELIG=FALLBACK", out)
            (mnt / "dri/renderD128").write_text("", encoding="utf-8")
            (mnt / "wl_headless").unlink()
            rc, out = check("chrome", {"CRANOS_VENUS": "1", "CRANOS_WAYLAND": "1", "CRANOS_WEB": "1"})
            self.assertEqual(rc, 1, out)
            self.assertIn("ELIG=FALLBACK", out)
            (mnt / "wl_headless").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            (mnt / "wl_headless").chmod(0o755)

            # Fail-closed exit codes match launch.sh (64 bad/missing prog, 79 bad mounts, 77 missing net).
            for prog, extra, expected in (
                ("../escape", {}, 64),
                ("missing_app", {}, 64),
                ("app_a", {"CRANOS_MOUNTS": "bad:mode"}, 79),
                ("app_a", {"CRANOS_MOUNTS": "../x:ro"}, 79),
            ):
                with self.subTest(fail_closed=(prog, extra, expected)):
                    rc, out = check(prog, extra)
                    self.assertEqual(rc, expected, out)
                    if expected == 64:
                        head = LAUNCH_SH[: LAUNCH_SH.index("if [[ ${CRANOS_SKIP_BASE_INIT:-0}")].replace("/mnt", str(mnt))
                        sh_res = subprocess.run(
                            ["bash", "-c", head, "launch.sh", prog],
                            env={"PATH": "/usr/bin:/bin"},
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        self.assertEqual(sh_res.returncode, 64, sh_res.stderr)

            # Missing /mnt/net with CRANOS_WEB=1 fails closed with 77 (after mount/fallback checks).
            (mnt / "net").unlink()
            rc, out = check("app_a", {"CRANOS_WEB": "1"})
            self.assertEqual(rc, 77, out)
            self.assertIn("ELIG=BAD_NET", out)
            rc, out = check("app_a", {"CRANOS_WEB": "1", "CRANOS_MOUNTS": "bad:mode"})
            self.assertEqual(rc, 79, out)

            # Missing etc/cran-vfs-daemon-v1 forces shell fallback before spawning net or touching mounts.
            (mnt / "etc/cran-vfs-daemon-v1").unlink()
            rc, out = check("app_a", {"CRANOS_DIR_HOME": "1", "CRANOS_WEB": "1"})
            self.assertEqual(rc, 1, out)
            self.assertIn("ELIG=FALLBACK", out)

            # Missing vfs_ro with CRANOS_DIR_HOME=1 or CRANOS_MOUNTS fails closed with 79.
            (mnt / "vfs_ro").unlink()
            for extra in ({"CRANOS_DIR_HOME": "1"}, {"CRANOS_MOUNTS": "alpha:ro"}, {"CRANOS_MOUNTS": ","}):
                rc, out = check("app_a", extra)
                self.assertEqual(rc, 79, (extra, out))

    def test_speakers_get_the_card_and_the_priority_of_launch_sh(self) -> None:
        start = LAUNCH_SH.index("    for dev in /dev/snd/*; do")
        devices = LAUNCH_SH[start : LAUNCH_SH.index("    # Always route VR", start)]
        start = LAUNCH_SH.index("        (\n            ulimit -r 10")
        helper = LAUNCH_SH[start : LAUNCH_SH.index("    fi\n", start)]
        results = {}
        for runner in ("launch.sh", "cranos_init"):
            with tempfile.TemporaryDirectory(dir="/tmp") as td:
                mnt = Path(td)
                (mnt / "snd").mkdir()
                for name in ("controlC0", "pcmC0D0p", "pcmC0D1c"):
                    (mnt / "snd" / name).write_text("", encoding="utf-8")
                    (mnt / "snd" / name).chmod(0o600)
                (mnt / "vr_audio").write_text(
                    f'#!/bin/bash\nprintf "%s %s\\n" "$*" "$(ulimit -r 2>/dev/null)" > {mnt}/said\n', encoding="utf-8")
                (mnt / "vr_audio").chmod(0o755)
                if runner == "cranos_init":
                    run = subprocess.run([str(self._bin), "--speakers", str(mnt)], capture_output=True, text=True)
                else:
                    text = (devices + helper + "wait\n").replace("/dev/snd", f"{mnt}/snd").replace("/mnt/", f"{mnt}/")
                    text = text.replace("[[ -c $dev ]]", "[[ -f $dev ]]")
                    run = subprocess.run(
                        ["bash", "-c", 'set -e\nchown() { :; }\nsetpriv() { "${@:4}"; }\n'
                         + text.replace("exec setpriv", "setpriv")], capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr)
                modes = {p.name: oct(p.stat().st_mode & 0o777) for p in (mnt / "snd").iterdir()}
                results[runner] = ((mnt / "said").read_text(encoding="utf-8"), modes)
        self.assertTrue(results["cranos_init"][0].startswith("--speakers"))
        self.assertEqual(set(results["cranos_init"][1].values()), {"0o666"})
        self.assertEqual(results["cranos_init"], results["launch.sh"])

    def test_an_older_image_gets_the_start_without_a_shell(self) -> None:
        import guest_tools
        files = guest_tools.entries(dict.fromkeys(guest_tools.PROGRAMS, b""))
        lines = files["tools/list"][0].decode().splitlines()
        self.assertIn("cranos_init launch.sh", lines)
        self.assertIn("etc/cran-init-v1 launch.sh", lines)

    def test_an_older_image_gets_the_keyboard_table_and_a_new_one_keeps_its_own(self) -> None:
        import guest_tools
        table = b"XKM table"
        programs = dict.fromkeys(guest_tools.PROGRAMS, b"") | {"keyboard": table}
        files = guest_tools.entries(programs)
        lines = files["tools/list"][0].decode().splitlines()
        for name in ("xkbcomp", "default.spec", "default.xkm", "default.meta"):
            self.assertIn(f"cranos/xkb/{name} usr/bin/xkbcomp !etc/xkb-cache/default.meta", lines)
        spec = guest_tools.DEFAULT_XKB_SPEC.encode()
        self.assertEqual(files["tools/cranos/xkb/default.spec"][0], spec)
        self.assertEqual(files["tools/cranos/xkb/default.xkm"][0], table)
        size, digest, spec_size, spec_digest = files["tools/cranos/xkb/default.meta"][0].split()
        self.assertEqual((int(size), int(spec_size)), (len(table), len(spec)))
        self.assertEqual(int(digest, 16), guest_tools.fnv1a64(table))
        self.assertEqual(int(spec_digest, 16), guest_tools.fnv1a64(spec))
        source = (HERE / "xkbcomp_cache.c").read_text(encoding="utf-8")
        for name in ("default.spec", "default.xkm", "default.meta"):
            self.assertIn(f'"/mnt/cranos/xkb/{name}"', source)
        self.assertIn('"/mnt/cranos/xkb/xkbcomp"', (HERE / "cranos_root.c").read_text(encoding="utf-8"))

    def _snapshot_tree(self, root: Path) -> dict[str, tuple[str, bytes | str]]:
        out: dict[str, tuple[str, bytes | str]] = {}
        for p in sorted(root.rglob("*")):
            rel = str(p.relative_to(root))
            if p.is_symlink():
                out[rel] = ("link", os.readlink(p))
            elif p.is_dir():
                out[rel] = ("dir", "")
            else:
                out[rel] = ("file", p.read_bytes())
        return out

    def _run_shell_bookmarks(self, root: Path, mounts_csv: str) -> None:
        start = LAUNCH_SH.index("    host_bookmarks=()")
        block = LAUNCH_SH[start : LAUNCH_SH.index("\nfi\n", start)]
        text = block.replace("/tmp/home", f"{root}/home").replace("/host/", f"{root}/host/")
        script = 'set -euo pipefail\nchown() { :; }\n' + text
        env = {"PATH": "/usr/bin:/bin"}
        if mounts_csv:
            env["CRANOS_MOUNTS"] = mounts_csv
        subprocess.run(["bash", "-c", script], env=env, text=True, capture_output=True, check=True)

    def _run_native_bookmarks(self, root: Path, mounts_csv: str) -> None:
        env = {"PATH": "/usr/bin:/bin"}
        if mounts_csv:
            env["CRANOS_MOUNTS"] = mounts_csv
        subprocess.run(
            [str(self._bin), "--seed-home", str(root / "home"), str(root / "host")],
            env=env,
            text=True,
            capture_output=True,
            check=True,
        )

    def test_bookmark_seeding_byte_parity_with_launch_sh(self) -> None:
        def normalize(tree: dict[str, tuple[str, bytes | str]], root: Path) -> dict[str, tuple[str, bytes | str]]:
            s = str(root)
            b = s.encode()
            out: dict[str, tuple[str, bytes | str]] = {}
            for k, (kind, val) in tree.items():
                if isinstance(val, bytes):
                    out[k] = (kind, val.replace(b, b"<ROOT>"))
                else:
                    out[k] = (kind, val.replace(s, "<ROOT>"))
            return out

        for label, mounts_csv, host_dirs, pre_files in (
            ("no mounts", "", [], {}),
            ("single mount", "docs:ro", ["docs"], {}),
            ("multi mount", "alpha:ro,beta:rw", ["alpha", "beta"], {}),
            ("preserve empty gtk + custom qt", "photos:ro", ["photos"], {
                ".config/gtk-3.0/bookmarks": b"",
                "config/QtProject.conf": b"[Other]\nmode=dark\n",
            }),
            ("preserve dangling symlink", "docs:ro", ["docs"], {
                "config/gtk-3.0/bookmarks": ("symlink", "/nonexistent/user-target"),
            }),
            ("preserve existing Host regular file", "docs:ro", ["docs"], {
                "Host/docs": b"my saved work",
            }),
            ("preserve existing Host directory without nested link", "docs:ro", ["docs"], {
                "Host/docs/note.txt": b"keep me",
            }),
            ("preserve user-created Host symlink", "docs:ro", ["docs"], {
                "Host/docs": ("symlink", "/custom/user/folder"),
            }),
        ):
            with self.subTest(case=label), tempfile.TemporaryDirectory(dir="/tmp") as td:
                sh_root = Path(td) / "sh"
                na_root = Path(td) / "na"
                for root in (sh_root, na_root):
                    (root / "home").mkdir(parents=True)
                    (root / "host").mkdir(parents=True)
                    for d in host_dirs:
                        (root / "host" / d).mkdir(parents=True)
                    for rel, payload in pre_files.items():
                        dst = root / "home" / rel
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        if isinstance(payload, tuple) and payload[0] == "symlink":
                            dst.symlink_to(payload[1])
                        else:
                            dst.write_bytes(payload)
                self._run_shell_bookmarks(sh_root, mounts_csv)
                self._run_native_bookmarks(na_root, mounts_csv)
                sh_first = normalize(self._snapshot_tree(sh_root / "home"), sh_root)
                na_first = normalize(self._snapshot_tree(na_root / "home"), na_root)
                self.assertEqual(sh_first, na_first)

                # Collision cases must preserve preexisting file/dir/user-symlink AND still seed bookmarks.
                if "Host/docs" in pre_files:
                    payload = pre_files["Host/docs"]
                    for root in (sh_root, na_root):
                        entry = root / "home/Host/docs"
                        if isinstance(payload, tuple):
                            self.assertTrue(entry.is_symlink())
                            self.assertEqual(os.readlink(entry), payload[1])
                        else:
                            self.assertFalse(entry.is_symlink())
                            self.assertEqual(entry.read_bytes(), payload)
                        self.assertIn(f"file://{root}/host/docs", (root / "home/.config/gtk-3.0/bookmarks").read_text())
                        self.assertIn(f"file://{root}/host/docs", (root / "home/.config/QtProject.conf").read_text())
                if "Host/docs/note.txt" in pre_files:
                    for root in (sh_root, na_root):
                        self.assertTrue((root / "home/Host/docs").is_dir() and not (root / "home/Host/docs").is_symlink())
                        self.assertEqual((root / "home/Host/docs/note.txt").read_bytes(), b"keep me")
                        self.assertFalse((root / "home/Host/docs/docs").exists())
                        self.assertFalse((root / "home/Host/docs/docs").is_symlink())
                        self.assertIn(f"file://{root}/host/docs", (root / "home/.config/gtk-3.0/bookmarks").read_text())
                        self.assertIn(f"file://{root}/host/docs", (root / "home/.config/QtProject.conf").read_text())

                # Second launch on the same saved home must stay byte-for-byte identical on both paths.
                self._run_shell_bookmarks(sh_root, mounts_csv)
                self._run_native_bookmarks(na_root, mounts_csv)
                self.assertEqual(normalize(self._snapshot_tree(sh_root / "home"), sh_root), sh_first)
                self.assertEqual(normalize(self._snapshot_tree(na_root / "home"), na_root), na_first)

    def test_a_session_ends_its_programs_before_the_display(self) -> None:
        loop = "while :; do sleep .02; done"
        bridge = ("until [[ -e $HOME/ready ]]; do sleep .01; done; "
                  f"trap 'echo display >>\"$HOME/order\"; exit 0' TERM; kill -s TERM $CRANOS_SESSION_PID; {loop}")
        # The session waits for a command of the desktop. The signal ends this "IFS= read" of session.sh.
        waits = bridge.replace("trap 'echo", "sleep 1.5; trap 'echo", 1)
        # The program is a child of its script, so the signal must reach the whole group.
        saves = f"trap 'sleep .5; echo saved >>\"$HOME/order\"; exit 0' TERM; touch $HOME/ready; {loop}"
        hangs = f"trap '' TERM; touch $HOME/ready; {loop}"
        # Each write follows the last one within the 5 seconds. All of them need more time.
        writes = "for n in {1..4}; do sleep 1.8; echo %s; done; echo saved >>\"$HOME/order\""
        disk = writes % "\"254 0 vda 9 0 9 0 $n 0 9 0 0 0 0\" >\"$HOME/diskstats\""
        folder = writes % "$((n * 2)) >\"$HOME/vfs-changes\""
        # The disk has one request on its way for 7 seconds: a write or a read.
        long_request = ("mkdir $HOME/vda; echo %s >$HOME/vda/inflight; echo 254 0 vda 9 0 9 0 9 0 9 0 1 0 0 >$HOME/diskstats; "
                        "sleep 7; rm $HOME/diskstats; echo saved >>\"$HOME/order\"")
        long_write = "echo 7 >$HOME/vfs-changes; sleep 7; echo 8 >$HOME/vfs-changes; echo saved >>\"$HOME/order\""
        # The display process starts a second program for a later file, in its own process group.
        later = (f"CRANOS_OPEN_APP=$HOME/apps/later.sh {shlex.quote(sys.executable)} -c "
                 "'import os; os.setsid(); os.execvp(\"bash\", [\"bash\", \"apps/open_again.sh\", \"https://example.org\"])' & "
                 f"until [[ -e $HOME/later ]]; do sleep .01; done; {bridge}")
        programs = {
            "client": f"trap 'echo saved >>\"$HOME/order\"; exit 0' TERM; touch $HOME/ready; {loop}",
            "later": f"trap 'sleep .5; echo later >>\"$HOME/order\"; exit 0' TERM; touch $HOME/later; {loop}",
            "open_again": (HERE / "open_again.sh").read_text(encoding="utf-8").replace("/usr/bin/bash", "bash"),
        }
        # The shell script finds the processes in /proc.
        runners = ("cranos_init",) if sys.platform == "darwin" else ("session.sh", "cranos_init")
        cases = [
            (f"{name} ({runner})", expected, self._prepare_dual_keep_alive(
                runner, waits if name == "program saves later" else bridge, "20", {"client": program}))
            for name, expected, program in (
                ("program saves later", ["saved", "display"], f"bash -c {shlex.quote(saves)}; true"),
                ("program saves", ["saved", "display"], f"bash -c {shlex.quote(saves)}; true"),
                ("program hangs", ["display"], f"bash -c {shlex.quote(hangs)}; true"),
                ("one long read", ["display"], f"trap {shlex.quote(long_request % '1 0' + '; exit 0')} TERM; touch $HOME/ready; {loop}"),
                *(
                    (name, ["saved", "display"], f"trap {shlex.quote(save + '; exit 0')} TERM; touch $HOME/ready; {loop}")
                    for name, save in (("writes to a disk", disk), ("writes to a folder", folder), ("one long write", long_write),
                                       ("one long write to a disk", long_request % "0 1"))
                ),
            )
            for runner in runners
        ]
        cases += [(f"a later file ({runner})", ["saved", "later", "display"], self._prepare_dual_keep_alive(runner, later, "20", programs))
                  for runner in runners]
        with ThreadPoolExecutor(len(cases)) as pool:
            for name, expected, future in [(name, expected, pool.submit(run)) for name, expected, run in cases]:
                with self.subTest(name):
                    rc, _, errors, root = future.result()
                    self.assertEqual((rc, (root / "order").read_text().split()), (0, expected), errors)

    @unittest.skipUnless(Path("/proc/self/environ").exists(), "the session finds its services in /proc")
    def test_a_session_ends_its_services_after_its_programs(self) -> None:
        """A service writes its last changes when it gets SIGTERM. A process of another session gets no signal."""
        loop = "for ((n = 0; n < 300; n++)); do sleep .02; done"
        bridge = ("until [[ -e $HOME/ready ]]; do sleep .01; done; "
                  f"trap 'echo display >>\"$HOME/order\"; exit 0' TERM; kill -s TERM $CRANOS_SESSION_PID; {loop}")
        own = shlex.quote(sys.executable) + " -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])'"
        address, here = "unix:path=/run/cranos-test-bus", 'env -i "HOME=$HOME" "PATH=$PATH"'

        def start(environment: str, action: str) -> str:
            script = f"trap {shlex.quote(action)} TERM; echo >>\"$HOME/started\"; {loop}"
            return f"{own} {environment} bash -c {shlex.quote(script)} >/dev/null 2>&1 &\n"

        def says(word: str, pause: str = "0") -> str:
            return f"sleep {pause}; echo {word} >>\"$HOME/order\"; exit 0"

        others = (start("env", says("child")) + start(f"{here} DBUS_STARTER_ADDRESS={address},guid=7", says("service", ".2"))
                  + start(f"{here} DBUS_STARTER_ADDRESS={address}2,guid=7", says("other bus"))
                  + start(f"{here} CRANOS_SESSION_PID=${{CRANOS_SESSION_PID}}0", says("other session")))
        program = (f"trap 'sleep .3; echo saved >>\"$HOME/order\"; exit 0' TERM\n%s"
                   f"until [[ $(wc -l <$HOME/started) -ge %d ]]; do sleep .01; done; touch $HOME/ready; {loop}")
        for runner in ("session.sh", "cranos_init"):
            for name, more, expected in (("all answer", "", ["saved", "child", "service", "display"]),
                                         ("one is deaf", start("env", ""), ["saved", "child", "service", "display"])):
                with self.subTest(name, runner=runner):
                    began = time.monotonic()
                    rc, _, errors, root = self._prepare_dual_keep_alive(
                        runner, bridge, "20", {"client": program % (others + more, 5 if more else 4)},
                        {"DBUS_SESSION_BUS_ADDRESS": address}, real_processes=True)()
                    self.assertEqual((rc, (root / "order").read_text().splitlines()), (0, expected), errors)
                    self.assertLess(time.monotonic() - began, 5)

    def _prepare_dual_keep_alive(self, runner: str, bridge: str, seconds: str, clients: dict[str, str],
                                 extra_env: dict[str, str] | None = None, others: tuple = (), real_processes: bool = False,
                                 last_process: int = 699):
        """`others` are the processes outside the groups of the clients: (name, from the bus, start). They
        have the numbers from 700. Their start is in hundredths of a second after the start of Linux."""
        server = f"#!{sys.executable}\n" + """
import os, socket, sys, time
s = socket.socket(socket.AF_UNIX)
s.bind(sys.argv[0] + ".socket")
s.listen(1)
time.sleep(float(os.environ["SERVER_SECONDS"]))
sys.exit(4)
"""
        directory = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(directory.cleanup)
        td = directory.name
        root = Path(td)
        for name, text in (("Xvfb", server), ("x11", f"#!/bin/bash\n{bridge}\n")):
            (root / name).write_text(text, encoding="utf-8")
            (root / name).chmod(0o755)
        (root / "apps").mkdir()
        for name, text in clients.items():
            (root / f"apps/{name}.sh").write_text(text.replace("/tmp/", td + "/") + "\n", encoding="utf-8")
            (root / f"apps/{name}.sh").chmod(0o755)
        for number, (name, from_bus, start) in enumerate(others, 700):
            (root / f"proc/{number}").mkdir(parents=True)
            (root / f"proc/{number}/stat").write_text(
                f"{number} ({name}) S 1 {number} {number} 0 -1 {'0 ' * 13}{start} 0\n", encoding="utf-8")
            starter = "DBUS_STARTER_BUS_TYPE=session\0" if from_bus else ""
            # "idle" has a library for windows. "service" has none. Both only read.
            library = "libc" if from_bus == "service" else "libX11"
            (root / f"proc/{number}/maps").write_text(f"7f00-7f01 r--p 0 0:1 9  /usr/lib/{library}.so.6\n", encoding="utf-8")
            (root / f"proc/{number}/environ").write_text(f"HOME={td}\0{starter}LANG=C\0", encoding="utf-8")
            # The process writes into the log, reads one file and has another one open for writing.
            for fd, flags in (("1", "0100001"), ("3", "0100000"), ("5", "0100000" if from_bus in ("idle", "service") else "0100002")):
                for part in ("fd", "fdinfo"):
                    (root / f"proc/{number}/{part}").mkdir(exist_ok=True)
                (root / f"proc/{number}/fd/{fd}").symlink_to(root / "output" if fd == "1" else HERE / "session.sh")
                (root / f"proc/{number}/fdinfo/{fd}").write_text(f"pos:\t7\nflags:\t{flags}\nino:\t9\n", encoding="utf-8")
        if real_processes:
            (root / "proc").symlink_to("/proc")
        else:
            (root / "proc").mkdir(exist_ok=True)
            (root / "proc/uptime").write_text("5000.08 1.00\n", encoding="utf-8")
            (root / "proc/loadavg").write_text(f"0.00 0.00 0.00 1/9 {last_process}\n", encoding="utf-8")

        first_name = next(iter(clients))
        env = {
            "HOME": td,
            "XDG_RUNTIME_DIR": td,
            "PATH": f"{td}:/usr/bin:/bin",
            "CRANOS_KEEP_ALIVE": "1",
            "SERVER_SECONDS": seconds,
            **(extra_env or {}),
        }

        if runner == "session.sh":
            session = (HERE / "session.sh").read_text(encoding="utf-8").replace('test "$UID" = 1000', ":")
            session = session.replace("/usr/bin/bash", "/bin/bash")
            if sys.platform == "darwin":
                session = session.replace("read -r -t 0.25", "read -r -t 1")
            script = (
                session.replace("/tmp/", td + "/")
                .replace(f"{td}/.X11-unix/X0", f"{td}/Xvfb.socket")
                .replace("/mnt/", td + "/")
                .replace("/proc/diskstats", f"{td}/diskstats")
                .replace("/proc/uptime", f"{td}/proc/uptime")
                .replace("/proc/loadavg", f"{td}/proc/loadavg")
                .replace("/proc/$1/", f"{td}/proc/$1/")
                # The first list of processes is the one of any_program_runs().
                .replace("/proc/[0-9]*", f"{td}/proc/[0-9]*", 1)
                .replace("/run/cranos-vfs-changes", f"{td}/vfs-changes")
                .replace("/sys/class/block", td)
            )
            # A file as in the guest. "bash -c" handles a signal during "read" in another way.
            (root / "session.sh").write_text(script, encoding="utf-8")
            cmd = ["bash", f"{td}/session.sh", f"{td}/apps/{first_name}.sh"]
        else:
            cmd = [str(self._bin), "--session", td, first_name]

        def run():
            result = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=30)
            return result.returncode, result.stdout.splitlines(), result.stderr, root

        return run

    def test_keep_alive_session_parity_with_session_sh(self) -> None:
        until_control = (
            "until [[ -p /tmp/cranos-ctl.fifo ]]; do sleep .01; done; "
            "echo 1 >/tmp/cranos-ctl.fifo; sleep .6; "
        )
        cases = []
        # 1. Display process failures and clean exit with silent ctl FIFO.
        for label, bridge, seconds, expected in (
            ("bridge fail", "sleep .3; exit 7", "20", [13, ["client output", "X11 bridge ended with status 7"]]),
            ("server fail", "exec sleep 5", ".3", [13, ["client output", "X server ended with status 4"]]),
            ("bridge clean 0", "sleep .3; exit 0", "20", [0, ["client output"]]),
        ):
            for runner in ("session.sh", "cranos_init"):
                cases.append((
                    f"{label} ({runner})",
                    expected,
                    self._prepare_dual_keep_alive(runner, bridge, seconds, {"client": "echo client output"}),
                ))

        # 2. Client failure before first present (silent ctl FIFO + second client handoff).
        failed = [14, ["no library", "client ended with status 137 before a frame"]]
        stays = [13, ["no library", "X server ended with status 4"]]
        for label, expected, clients in (
            ("silent fifo client fail", failed, {"client": "echo no library; exit 137"}),
            ("clean client end stays", stays, {"client": "echo no library"}),
            ("fail after first present stays", stays, {
                "client": "echo no library; touch /tmp/cranos-first-present; exit 137",
            }),
            ("second client keeps session alive", stays, {
                "client": f"echo no library; {until_control} exit 137",
                "second": "exec sleep 5",
            }),
            ("both clients fail before frame", failed, {
                "first": f"{until_control} exit 1",
                "client": "sleep 1; echo no library; exit 137",
            }),
        ):
            for runner in ("session.sh", "cranos_init"):
                cases.append((
                    f"{label} ({runner})",
                    expected,
                    self._prepare_dual_keep_alive(
                        runner,
                        "exec sleep 25",
                        "20" if expected is failed else "2.5",
                        clients,
                        {"CRANOS_CTL_APPS": [*clients][-1]},
                    ),
                ))

        # 3. The session ends with its last program when no window is there. The display process tells
        # it about the windows.
        empty = "echo bye; touch /tmp/cranos-first-present /tmp/cranos-no-window; "
        crashed = [134, ["bye", "client ended with status 134"]]
        later, bus = 500008, ("dbus-daemon", False, 500000)
        # A second of the guest takes a tenth of a second. Process 702 writes for a minute with pauses, first
        # one long file and then small ones. Process 703 writes without a pause. An old bash looks only once in
        # a second.
        clock = """
put() { echo "$2" >"$HOME/new" && mv "$HOME/new" "$HOME/proc/$1"; }
for ((n = 1; n < 250; n++)); do
    [[ ! -d $HOME/proc/701 ]] || put 701/fdinfo/1 $'pos:\\t'$n$'\\nflags:\\t0100001\\nino:\\t9'
    ((n != 28)) || echo "28 s later" >>"$HOME/output"
    if [[ -d $HOME/proc/702 ]] && ((n <= 60)); then
        ((n > 30)) && place=8 file=$((n / 5)) || place=$((n / 5)) file=9
        put 702/fdinfo/5 $'pos:\\t'$place$'\\nflags:\\t0100001\\nino:\\t'$file
    fi
    [[ ! -d $HOME/proc/703 ]] || ((n > 60)) || put 703/fdinfo/5 $'pos:\\t'$n$'\\nflags:\\t0100001\\nino:\\t9'
    [[ ! -d $HOME/proc/702 ]] || ((n != 60)) || echo "last write" >>"$HOME/output"
    put uptime "$((5000 + n)).00 1.00"
    sleep TICK
done""".replace("TICK", ".2" if sys.platform == "darwin" else ".1")
        quits = "echo bye; echo quit >/tmp/cranos-no-window; touch /tmp/cranos-first-present; "
        waits = "until read -r t _ <$HOME/proc/uptime && ((${t%.*} > 5011)); do sleep .05; done 2>/dev/null; "
        stays = [13, ["bye", "X server ended with status 4"]]
        for label, expected, others, client in (
            ("crash", crashed, (("editor", False, later),), f"{empty} exit 134"),
            ("clean end", [0, ["bye"]], (("dbus-daemon", False, later), ("cranos_notify", False, later)), empty),
            ("a service of the bus", [0, ["bye"]], (bus, ("settings", "service", 500050)), empty),
            ("a service of the bus that could show a window", [0, ["bye"]], (bus, ("portal", "idle", 500050)), waits + empty),
            ("a service of the bus after a quit", [0, ["bye"]], (bus, ("portal", "idle", 500050)), quits),
            ("a process of the bus that writes after a quit", [0, ["bye", "28 s later", "last write"]],
             (bus, ("settings", "service", 500050), ("keys", "service", 500050), ("files", True, 500050)), quits),
            ("a service of launch.sh", [0, ["bye"]], (("sound", False, 500007),), empty),
            ("a service from the moment of the session start", [0, ["bye"]], (("sound", False, later),), empty),
            ("a process of the bus after its last window", [0, ["bye", "28 s later"]],
             (bus, ("terminal", "idle", 500050)), empty),
            ("a process of the bus before its first window", stays, (bus, ("terminal", "idle", 500050)), empty),
            ("a process of the bus that writes without a window", [0, ["bye", "28 s later", "last write"]],
             (bus, ("settings", "service", 500050), ("files", True, 500050)), empty),
            ("the program outlives its start script", stays, (("sound", False, 1), ("editor", False, later)), empty),
            ("the program runs without a window", stays, (), f"{empty} exec sleep 5"),
            ("a window comes back", stays, (("editor", False, later),),
             f"{empty} (sleep .5; rm /tmp/cranos-no-window) >/dev/null 2>&1 & exit 134"),
        ):
            for runner in ("session.sh", "cranos_init"):
                cases.append((
                    f"{label} ({runner})",
                    expected,
                    self._prepare_dual_keep_alive(
                        runner, clock if bus in others else "exec sleep 25", "2.5" if expected is stays else "20",
                        {"client": client},
                        others=others, last_process=700 if ("sound", False, later) in others else 699,
                    ),
                ))

        with ThreadPoolExecutor(min(8, len(cases))) as pool:
            futs = [(name, expected, pool.submit(run)) for name, expected, run in cases]
            for name, expected, fut in futs:
                with self.subTest(name):
                    rc, lines, err, _ = fut.result()
                    self.assertEqual([rc, lines], expected, err)

        # 3. Early-exiting Xvfb fails with exit 10 promptly on both session.sh and cranos_init.
        for runner in ("session.sh", "cranos_init"):
            with self.subTest(early_xvfb=runner), tempfile.TemporaryDirectory(dir="/tmp") as td:
                root = Path(td)
                (root / "apps").mkdir()
                (root / "Xvfb").write_text("#!/bin/bash\nexit 1\n", encoding="utf-8")
                (root / "Xvfb").chmod(0o755)
                (root / "x11").write_text("#!/bin/bash\nexec sleep 5\n", encoding="utf-8")
                (root / "x11").chmod(0o755)
                (root / "apps/client.sh").write_text("#!/bin/bash\necho never\n", encoding="utf-8")
                env = {"HOME": td, "XDG_RUNTIME_DIR": td, "PATH": f"{td}:/usr/bin:/bin", "CRANOS_KEEP_ALIVE": "1"}
                if runner == "session.sh":
                    session = (HERE / "session.sh").read_text(encoding="utf-8").replace('test "$UID" = 1000', ":")
                    session = session.replace("/usr/bin/bash", "/bin/bash").replace("/tmp/", td + "/")
                    session = session.replace(f"{td}/.X11-unix/X0", f"{td}/Xvfb.socket").replace("/mnt/", td + "/")
                    cmd = ["bash", "-c", session, "session", f"{td}/apps/client.sh"]
                else:
                    cmd = [str(self._bin), "--session", td, "client"]
                r = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=5)
                self.assertEqual(r.returncode, 10, r.stderr)

    def test_ctl_fifo_app_order_and_pid_updates_parity_with_session_sh(self) -> None:
        # Both session.sh and cranos_init must exclude internal scripts, sort remaining apps
        # lexicographically (1=aapp, 2=mapp, 3=wine; 0=initial mapp), ignore invalid ctl lines,
        # and update cranos-app.pid across every reopen.
        results: dict[str, tuple[list[str], list[str], bool]] = {}
        driver_script = (
            "touch /tmp/cranos-first-present\n"
            "printf 'mapp:%s\\n' \"$$\" >> /tmp/launch.log\n"
            "if [[ ! -f /tmp/sent ]]; then\n"
            "  : > /tmp/sent\n"
            "  until [[ -p /tmp/cranos-ctl.fifo ]]; do sleep .01; done\n"
            "  prev=$(cat /tmp/cranos-app.pid 2>/dev/null || true)\n"
            "  for cmd in 1 foo -1 99 2 3 0; do\n"
            "    printf '%s\\n' \"$cmd\" > /tmp/cranos-ctl.fifo\n"
            "    case \"$cmd\" in\n"
            "      1|2|3|0)\n"
            "        for _ in $(seq 1 80); do\n"
            "          cur=$(cat /tmp/cranos-app.pid 2>/dev/null || true)\n"
            "          if [[ -n \"$cur\" && \"$cur\" != \"$prev\" ]] && grep -q \":$cur\\$\" /tmp/launch.log 2>/dev/null; then break; fi\n"
            "          sleep .01\n"
            "        done\n"
            "        prev=\"$cur\"\n"
            "        ;;\n"
            "      *)\n"
            "        sleep .08\n"
            "        cur=$(cat /tmp/cranos-app.pid 2>/dev/null || true)\n"
            "        ;;\n"
            "    esac\n"
            "    [[ -n \"$cur\" ]] && printf '%s\\n' \"$cur\" >> /tmp/pids.log\n"
            "  done\n"
            "fi\n"
        )
        clients = {
            "mapp": driver_script,
            "wine": "printf 'wine:%s\\n' \"$$\" >> /tmp/launch.log\n",
            "aapp": "printf 'aapp:%s\\n' \"$$\" >> /tmp/launch.log\n",
            "shared": "printf 'BAD_SHARED\\n' >> /tmp/launch.log\n",
            "pkgbuilder": "printf 'BAD_PB\\n' >> /tmp/launch.log\n",
            "venuscheck": "printf 'BAD_VC\\n' >> /tmp/launch.log\n",
            "nvencprobe": "printf 'BAD_NP\\n' >> /tmp/launch.log\n",
        }
        for runner in ("session.sh", "cranos_init"):
            run = self._prepare_dual_keep_alive(runner, "exec sleep 15", "2.2", clients)
            rc, _lines, err, root = run()
            self.assertEqual(rc, 13, err)
            entries = (root / "launch.log").read_text(encoding="utf-8").splitlines()
            names = [e.split(":", 1)[0] for e in entries]
            spawned_pids = [e.split(":", 1)[1] for e in entries]
            pid_file_seen = (root / "pids.log").read_text(encoding="utf-8").splitlines()
            x11_pid_ok = (root / "cranos-x11.pid").read_text(encoding="utf-8").strip().isdigit()
            results[runner] = (names, spawned_pids, x11_pid_ok)
            self.assertEqual(names, ["mapp", "aapp", "mapp", "wine", "mapp"], (runner, entries))
            # Every reopened app's PID must have been written to cranos-app.pid.
            for p in spawned_pids[1:]:
                self.assertIn(p, pid_file_seen, (runner, spawned_pids, pid_file_seen))
            self.assertTrue(x11_pid_ok, runner)

        self.assertEqual(results["cranos_init"][0], results["session.sh"][0])

    def test_ctl_fifo_over_64_apps_preserves_full_sorted_list_parity(self) -> None:
        # Host registry allows 128 apps; verify >64 apps (app001..app065 + zmain) never truncate
        # or mis-sort before indexing, both via directory scan and via CRANOS_CTL_APPS.
        driver = (
            "touch /tmp/cranos-first-present\n"
            "printf 'zmain\\n' >> /tmp/launch.log\n"
            "if [[ ! -f /tmp/sent ]]; then\n"
            "  : > /tmp/sent\n"
            "  until [[ -p /tmp/cranos-ctl.fifo ]]; do sleep .01; done\n"
            "  for cmd in 1 64 65; do\n"
            "    printf '%s\\n' \"$cmd\" > /tmp/cranos-ctl.fifo\n"
            "    sleep .08\n"
            "  done\n"
            "fi\n"
        )
        app_names = [f"app{i:03d}" for i in range(1, 66)]
        clients = {"zmain": driver}
        for name in app_names:
            clients[name] = f"printf '{name}\\n' >> /tmp/launch.log\n"

        for mode, extra_env in (
            ("dir_scan", {}),
            ("env_list", {"CRANOS_CTL_APPS": ",".join(app_names)}),
        ):
            for runner in ("session.sh", "cranos_init"):
                with self.subTest(mode=mode, runner=runner):
                    run = self._prepare_dual_keep_alive(runner, "exec sleep 15", "1.5", clients, extra_env)
                    rc, _lines, err, root = run()
                    self.assertEqual(rc, 13, err)
                    launched = (root / "launch.log").read_text(encoding="utf-8").splitlines()
                    self.assertEqual(launched, ["zmain", "app001", "app064", "app065"], (mode, runner, launched))

    def test_open_file_staging_parity_and_same_basename_handoff(self) -> None:
        start = LAUNCH_SH.index("if [[ -n ${CRANOS_OPEN_FILE:-} ]]; then")
        end = LAUNCH_SH.index("\nif [[ ${CRANOS_DIRECT_GPU:-0} == 1 ]]; then", start)
        block = LAUNCH_SH[start:end]

        def run_both(tmp_dir: Path, grants_dir: Path, open_file: str) -> tuple[tuple[int, str, str], tuple[int, str, str]]:
            sh_tmp = tmp_dir / "sh"
            na_tmp = tmp_dir / "na"
            sh_tmp.mkdir(parents=True, exist_ok=True)
            na_tmp.mkdir(parents=True, exist_ok=True)
            script = (
                "set -euo pipefail\n"
                "chown() { :; }; chmod() { :; }\n"
                + block.replace("/grants/", f"{grants_dir}/").replace("/tmp/open", str(sh_tmp / "open"))
                + '\necho "OUT=${CRANOS_OPEN_FILE:-UNSET}"\n'
            )
            sh = subprocess.run(
                ["bash", "-c", script],
                env={"PATH": "/usr/bin:/bin", "CRANOS_OPEN_FILE": open_file},
                text=True,
                capture_output=True,
                check=False,
            )
            na = subprocess.run(
                [str(self._bin), "--stage-open", str(na_tmp), str(grants_dir)],
                env={"PATH": "/usr/bin:/bin", "CRANOS_OPEN_FILE": open_file},
                text=True,
                capture_output=True,
                check=False,
            )
            return (
                (sh.returncode, sh.stdout.strip().replace(str(sh_tmp), "<TMP>"), sh.stderr),
                (na.returncode, na.stdout.strip().replace(str(na_tmp), "<TMP>"), na.stderr),
            )

        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            root = Path(td)
            grants = root / "grants"
            grants.mkdir()
            (grants / "doc.pdf").write_bytes(b"%PDF")
            (grants / "folder").mkdir()
            (grants / "link.pdf").symlink_to(grants / "doc.pdf")

            work = root / "work"
            work.mkdir()
            for fname in ("_photo.png", "-report.pdf", "f__DSC1234.jpg", "bad space.txt", ".hidden", "a" * 97):
                (work / fname).write_bytes(f"data:{fname}".encode())
            (work / "sym.png").symlink_to(work / "_photo.png")

            for label, target, expect_out, expect_err in (
                ("grants file", str(grants / "doc.pdf"), f"OUT={grants / 'doc.pdf'}", ""),
                ("grants dir", str(grants / "folder"), f"OUT={grants / 'folder'}", ""),
                ("grants symlink rejected", str(grants / "link.pdf"), "OUT=UNSET", "missing or symlink"),
                ("grants dotdot missing", str(grants / "sub/../nope.pdf"), "OUT=UNSET", "missing or symlink"),
                ("leading underscore", str(work / "_photo.png"), "OUT=<TMP>/open/_photo.png", ""),
                ("leading dash", str(work / "-report.pdf"), "OUT=<TMP>/open/-report.pdf", ""),
                ("mixed name", str(work / "f__DSC1234.jpg"), "OUT=<TMP>/open/f__DSC1234.jpg", ""),
                ("unsafe space", str(work / "bad space.txt"), "OUT=UNSET", "rejected unsafe CRANOS_OPEN_FILE basename"),
                ("unsafe dotfile", str(work / ".hidden"), "OUT=UNSET", "rejected unsafe CRANOS_OPEN_FILE basename"),
                ("unsafe 97 chars", str(work / ("a" * 97)), "OUT=UNSET", "rejected unsafe CRANOS_OPEN_FILE basename"),
                ("missing file", str(work / "missing.txt"), "OUT=UNSET", "missing or symlink"),
                ("regular symlink", str(work / "sym.png"), "OUT=UNSET", "missing or symlink"),
            ):
                with self.subTest(case=label):
                    case_dir = root / f"case_{label.replace(' ', '_')}"
                    (sh_rc, sh_out, sh_err), (na_rc, na_out, na_err) = run_both(case_dir, grants, target)
                    self.assertEqual(sh_rc, 0, sh_err)
                    self.assertEqual(na_rc, 0, na_err)
                    self.assertEqual(sh_out, expect_out)
                    self.assertEqual(na_out, expect_out)
                    if expect_err:
                        self.assertIn(expect_err, sh_err)
                        self.assertIn(expect_err, na_err)
                    elif expect_out.startswith("OUT=<TMP>/open/"):
                        rel = expect_out.removeprefix("OUT=<TMP>/")
                        na_file = case_dir / "na" / rel
                        self.assertEqual(na_file.read_bytes(), Path(target).read_bytes())
                        self.assertEqual(na_file.stat().st_mode & 0o777, 0o444)

            # Second file open with the SAME basename while an existing browser keeps the first
            # file open: atomic rename preserves the first open inode AND forwards the second
            # file into the running browser via SingletonSocket.
            stage_tmp = root / "same_base_tmp"
            stage_tmp.mkdir()
            d1 = root / "d1"
            d2 = root / "d2"
            d1.mkdir()
            d2.mkdir()
            f1 = d1 / "report.txt"
            f2 = d2 / "report.txt"
            f1.write_bytes(b"first-version-payload")
            f2.write_bytes(b"second-version-payload")

            r1 = subprocess.run(
                [str(self._bin), "--stage-open", str(stage_tmp), str(grants)],
                env={"PATH": "/usr/bin:/bin", "CRANOS_OPEN_FILE": str(f1)},
                text=True,
                capture_output=True,
                check=True,
            )
            staged = Path(r1.stdout.strip().removeprefix("OUT="))
            self.assertEqual(staged, stage_tmp / "open/report.txt")
            first_ino = staged.stat().st_ino
            with staged.open("rb") as open_first_fd:
                # Simulate an existing browser with its SingletonSocket.
                home = root / "chrome_home"
                (home / "profile").mkdir(parents=True)
                sock_path = home / "profile/SingletonSocket"
                srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                srv.bind(str(sock_path))
                srv.listen(1)
                self.addCleanup(srv.close)

                r2 = subprocess.run(
                    [str(self._bin), "--stage-open", str(stage_tmp), str(grants)],
                    env={"PATH": "/usr/bin:/bin", "CRANOS_OPEN_FILE": str(f2)},
                    text=True,
                    capture_output=True,
                    check=True,
                )
                staged2 = Path(r2.stdout.strip().removeprefix("OUT="))
                self.assertEqual(staged2, staged)
                self.assertNotEqual(staged2.stat().st_ino, first_ino)
                self.assertEqual(staged2.stat().st_mode & 0o777, 0o444)
                # Existing open fd MUST still read the uncorrupted first file.
                self.assertEqual(open_first_fd.read(), b"first-version-payload")
                # New open of the staged path reads the second file.
                self.assertEqual(staged2.read_bytes(), b"second-version-payload")

                # Warm chrome.sh handoff must forward the second file to the existing browser.
                forward_log = root / "chrome_forward.log"
                fake_chrome = root / "fake_chrome"
                fake_chrome.write_text(
                    f"#!{sys.executable}\n"
                    "import pathlib, sys\n"
                    'p = sys.argv[-1].removeprefix("file://")\n'
                    f"pathlib.Path({str(forward_log)!r}).write_text(sys.argv[-1] + '|' + pathlib.Path(p).read_text())\n",
                    encoding="utf-8",
                )
                fake_chrome.chmod(0o755)
                chrome_src = (HERE / "chrome.sh").read_text(encoding="utf-8").replace("/mnt/", td + "/")
                chrome_src = chrome_src.replace("/dev/dri/renderD128", "/dev/null")
                chrome_src = chrome_src.replace("/opt/google/chrome/chrome", str(fake_chrome))
                res_warm = subprocess.run(
                    ["bash", "-c", chrome_src],
                    env={
                        "PATH": "/usr/bin:/bin",
                        "HOME": str(home),
                        "WAYLAND_DISPLAY": "wayland-0",
                        "CRANOS_OPEN_FILE": str(staged2),
                    },
                    text=True,
                    capture_output=True,
                    check=True,
                )
                self.assertEqual(res_warm.returncode, 0, res_warm.stderr)
                self.assertTrue(sock_path.exists(), "SingletonSocket must stay intact")
                self.assertEqual(
                    forward_log.read_text(encoding="utf-8"),
                    f"file://{staged2}|second-version-payload",
                )

            # Symlinked `<tmp>/open` directory MUST fail closed without following the link.
            sym_tmp = root / "symlink_open_tmp"
            sym_tmp.mkdir()
            sym_victim = root / "victim_dir"
            sym_victim.mkdir()
            (sym_tmp / "open").symlink_to(sym_victim)
            r_sym = subprocess.run(
                [str(self._bin), "--stage-open", str(sym_tmp), str(grants)],
                env={"PATH": "/usr/bin:/bin", "CRANOS_OPEN_FILE": str(f1)},
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(r_sym.returncode, 0, r_sym.stdout + r_sym.stderr)
            self.assertFalse((sym_victim / "report.txt").exists())

    def test_web_network_setup_parity_with_launch_sh(self) -> None:
        start = LAUNCH_SH.index("if [[ ${CRANOS_WEB:-0} == 1 || -n ${CRANOS_VR_PORT:-} ]]; then")
        end = LAUNCH_SH.index("\nif [[ ${1:-} == zygote ]]; then", start)
        block = LAUNCH_SH[start:end]

        def run_case(runner: str, net_script: str | None) -> tuple[int, list[str]]:
            with tempfile.TemporaryDirectory(dir="/tmp") as td:
                root = Path(td)
                mnt = root / "mnt"
                sys_net = root / "sys_net"
                tmp_dir = root / "tmp"
                mnt.mkdir()
                sys_net.mkdir()
                tmp_dir.mkdir()
                if net_script is not None:
                    net_bin = mnt / "net"
                    net_bin.write_text(
                        "#!/bin/bash\n"
                        + net_script.replace("/SYS_NET", str(sys_net)),
                        encoding="utf-8",
                    )
                    net_bin.chmod(0o755)
                if runner == "launch.sh":
                    ip_log = tmp_dir / "ip.log"
                    fake_ip = root / "ip"
                    fake_ip.write_text(
                        f"#!/bin/bash\nprintf '%s\\n' \"$*\" >> {ip_log}\n",
                        encoding="utf-8",
                    )
                    fake_ip.chmod(0o755)
                    sh_block = (
                        block.replace("/mnt/net", str(mnt / "net"))
                        .replace("/sys/class/net", str(sys_net))
                        .replace("/tmp/cranos-net.ready", str(tmp_dir / "cranos-net.ready"))
                    )
                    script = (
                        "set -euo pipefail\n"
                        "trap 'kill ${network:-} 2>/dev/null || true' EXIT\n"
                        + sh_block
                    )
                    res = subprocess.run(
                        ["bash", "-c", script],
                        env={"PATH": f"{root}:/usr/bin:/bin", "CRANOS_WEB": "1"},
                        text=True,
                        capture_output=True,
                        timeout=10,
                    )
                    lines = ip_log.read_text(encoding="utf-8").splitlines() if ip_log.exists() else []
                    # Normalize ip invocations into canonical actions matching cranos_init's net.log.
                    norm: list[str] = []
                    if "addr add 10.77.0.2/30 dev cran0" in lines and "link set cran0 up" in lines and "route add default dev cran0" in lines:
                        norm.append("cran0 10.77.0.2/30 up default")
                    if "link set usb0 up" in lines:
                        norm.append("usb0 up")
                    return res.returncode, norm

                res = subprocess.run(
                    [str(self._bin), "--setup-web", str(mnt), str(sys_net), str(tmp_dir)],
                    env={"PATH": "/usr/bin:/bin", "CRANOS_WEB": "1"},
                    text=True,
                    capture_output=True,
                    timeout=10,
                )
                log_p = tmp_dir / "net.log"
                return res.returncode, (log_p.read_text(encoding="utf-8").splitlines() if log_p.exists() else [])

        for label, net_script, expect_rc, expect_actions in (
            (
                "dual cran0+usb0 with ready file",
                'mkdir -p /SYS_NET/usb0 /SYS_NET/cran0; : > "$CRANOS_NET_READY"; exec sleep 10\n',
                0,
                ["cran0 10.77.0.2/30 up default", "usb0 up"],
            ),
            (
                "legacy cran0 only without ready file",
                "mkdir -p /SYS_NET/cran0; exec sleep 10\n",
                0,
                ["cran0 10.77.0.2/30 up default"],
            ),
            (
                "usb0 without ready file times out",
                "mkdir -p /SYS_NET/usb0; exec sleep 10\n",
                11,
                [],
            ),
            (
                "early exit net helper",
                "exit 3\n",
                11,
                [],
            ),
            (
                "missing net helper",
                None,
                77,
                [],
            ),
        ):
            with self.subTest(case=label):
                sh_res = run_case("launch.sh", net_script)
                na_res = run_case("cranos_init", net_script)
                self.assertEqual(sh_res, (expect_rc, expect_actions), f"launch.sh: {sh_res}")
                self.assertEqual(na_res, (expect_rc, expect_actions), f"cranos_init: {na_res}")

    def test_wayland_session_keep_alive_handoff_and_cancel_retry_parity(self) -> None:
        wl_server = f"#!{sys.executable}\n" + """
import os, pathlib, socket, sys, time
td = pathlib.Path(os.environ["XDG_RUNTIME_DIR"])
(td / "wl_argv.txt").write_text("\\n".join(sys.argv[1:]) + "\\n")
(td / "wl_env.txt").write_text(
    f"WL_OUTPUT={os.environ.get('CRANOS_WL_OUTPUT', '')}\\n"
    f"OPAQUE_FILE={os.environ.get('CRANOS_WL_OPAQUE_FD_FILE', '')}\\n"
    f"PID={os.getpid()}\\n"
)
fd198_open = False
try:
    os.fstat(198)
    fd198_open = True
except OSError:
    pass
(td / "wl_fd198.txt").write_text("1\\n" if fd198_open else "0\\n")
opaque = os.environ.get("CRANOS_WL_OPAQUE_FD_FILE")
if opaque and os.environ.get("TEST_WRITE_OPAQUE") == "1":
    pathlib.Path(opaque).write_text("1\\n")
late = os.environ.get("TEST_LATE_CARD")
if late:
    pathlib.Path(opaque + ".later").touch()
if os.environ.get("WL_EARLY_EXIT") == "1":
    sys.exit(2)
sock_path = td / os.environ["WAYLAND_DISPLAY"]
try:
    sock_path.unlink()
except FileNotFoundError:
    pass
s = socket.socket(socket.AF_UNIX)
s.bind(str(sock_path))
s.listen(1)
if late:
    time.sleep(0.7)
    if late == "yes":
        pathlib.Path(opaque).touch()
    os.unlink(opaque + ".later")
time.sleep(float(os.environ.get("WL_SECONDS", "20")))
sys.exit(int(os.environ.get("WL_EXIT_CODE", "5")))
"""

        def run_wl_case(
            runner: str,
            prog: str,
            clients: dict[str, str],
            *,
            x11_apps: tuple[str, ...] = (),
            observer_body: str | None = None,
            venus_core: bool = False,
            extra_env: dict[str, str] | None = None,
            handoff: bool = False,
        ) -> tuple[int, list[str], str, Path]:
            directory = tempfile.TemporaryDirectory(dir="/tmp")
            self.addCleanup(directory.cleanup)
            td = directory.name
            root = Path(td)
            (root / "apps").mkdir()
            (root / "etc").mkdir()
            (root / "dri").mkdir()
            (root / "dri/renderD128").write_text("", encoding="utf-8")
            (root / "dri/card0").write_text("card0", encoding="utf-8")
            if venus_core:
                (root / "etc/cran-venus-core").write_text("1\n", encoding="utf-8")
            (root / "wl_headless").write_text(wl_server, encoding="utf-8")
            (root / "wl_headless").chmod(0o755)
            xwl_server = f"#!{sys.executable}\n" + """
import os, pathlib, socket, sys, time
td = pathlib.Path(os.environ["XDG_RUNTIME_DIR"])
(td / "xwl_argv.txt").write_text("\\n".join(sys.argv[1:]) + "\\n")
s = socket.socket(socket.AF_UNIX)
s.bind(str(td / "Xvfb.socket"))
s.listen(1)
time.sleep(15)
"""
            (root / "Xwayland").write_text(xwl_server, encoding="utf-8")
            (root / "Xwayland").chmod(0o755)
            for name, body in clients.items():
                (root / f"apps/{name}.sh").write_text(body.replace("/tmp/", td + "/") + "\n", encoding="utf-8")
                (root / f"apps/{name}.sh").chmod(0o755)
            for name in x11_apps:
                (root / f"apps/{name}.x11").write_text("1\n", encoding="utf-8")

            env = {
                "HOME": td,
                "XDG_RUNTIME_DIR": td,
                "PATH": f"{td}:/usr/bin:/bin",
                "CRANOS_VENUS": "1",
                "CRANOS_WAYLAND": "1",
                "CRANOS_KEEP_ALIVE": "1",
                **(extra_env or {}),
            }
            if observer_body is not None:
                obs = root / "observer.sh"
                obs.write_text("#!/bin/bash\n" + observer_body.replace("/tmp/", td + "/") + "\n", encoding="utf-8")
                obs.chmod(0o755)
                env["CRANOS_WL_OBSERVER"] = str(obs)

            if runner == "session.sh":
                session = (HERE / "session.sh").read_text(encoding="utf-8").replace('test "$UID" = 1000', ":")
                session = session.replace("/usr/bin/bash", "/bin/bash")
                if sys.platform == "darwin":
                    session = session.replace("read -r -t 0.25", "read -r -t 1")
                session = (
                    session.replace("/tmp/", td + "/")
                    .replace(f"{td}/.X11-unix/X0", f"{td}/Xvfb.socket")
                    .replace("/mnt/", td + "/")
                    .replace("-c /dev/dri/renderD128", f"-e {td}/dri/renderD128")
                    .replace("--drm /dev/dri/renderD128", f"--drm {td}/dri/renderD128")
                    .replace("/usr/bin/Xwayland", f"{td}/Xwayland")
                )
                cmd = ["bash", "-c", session, "session", f"{td}/apps/{prog}.sh"]
            else:
                flag = "--handoff" if handoff else "--session"
                cmd = [str(self._bin), flag, td, prog]

            res = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=20)
            return res.returncode, res.stdout.splitlines(), res.stderr, root

        # 1. Dual-runner parity across Wayland env, opaque-fd, argv, keep-alive exits 12/13/14, and lazy Xwayland.
        env_probe = (
            "touch /tmp/cranos-first-present\n"
            "printf 'VK=%s\\nGBM=%s\\nWL=%s\\nGDK=%s\\nMOZ=%s\\nDISP=%s\\nOPAQUE=%s\\nOPAQUEF=%s\\n' "
            "\"${VK_ICD_FILENAMES:-}\" \"${GBM_BACKEND:-}\" \"${WAYLAND_DISPLAY:-}\" \"${GDK_BACKEND:-}\" "
            "\"${MOZ_ENABLE_WAYLAND:-}\" \"${DISPLAY:-UNSET}${MESA_VK_WSI_DEBUG:-}${LIBGL_KOPPER_DRI2:-}\" "
            "\"${CRANOS_VENUS_OPAQUE_FD:-UNSET}\" \"${CRANOS_WL_OPAQUE_FD_FILE:-UNSET}\" > /tmp/client_env.txt\n"
            "until [[ -p /tmp/cranos-ctl.fifo ]]; do sleep .01; done\n"
            "echo 2 > /tmp/cranos-ctl.fifo\n"
        )
        x11_child = (
            "printf 'XDISP=%s\\nXGDK=%s\\nXGEOM=%s\\nXWL=%s\\nXCOPY=%s\\n' "
            "\"${DISPLAY:-}\" \"${GDK_BACKEND:-}\" \"${CRANOS_X11_GEOMETRY:-}\" \"${WAYLAND_DISPLAY:-UNSET}\" "
            "\"${MESA_VK_WSI_DEBUG:-} ${LIBGL_KOPPER_DRI2:-}\" "
            "> /tmp/x11_child_env.txt\n"
        )
        for runner in ("session.sh", "cranos_init"):
            with self.subTest(wayland_env_and_xwayland=runner):
                rc, lines, err, root = run_wl_case(
                    runner,
                    "chrome",
                    {"chrome": env_probe, "legacy": x11_child},
                    x11_apps=("legacy",),
                    observer_body="for ((i=0;i<250;i++)); do [[ -f /tmp/x11_child_env.txt ]] && exit 0; sleep .02; done; exit 9",
                    venus_core=True,
                    extra_env={
                        "TEST_WRITE_OPAQUE": "1",
                        "CRANOS_WL_DUMP": "/tmp/wl.dump",
                        "CRANOS_WL_EVENTS": "/tmp/wl.ev",
                        "CRANOS_WL_CLIPBOARD": "/tmp/wl.clip",
                    },
                )
                self.assertEqual(rc, 0, (runner, lines, err))
                self.assertEqual(
                    (root / "client_env.txt").read_text(encoding="utf-8").splitlines(),
                    [
                        "VK=/usr/share/vulkan/icd.d/virtio_icd.json",
                        "GBM=venus",
                        "WL=wayland-0",
                        "GDK=wayland",
                        "MOZ=1",
                        "DISP=UNSET",
                        "OPAQUE=1",
                        "OPAQUEF=UNSET",
                    ],
                )
                self.assertEqual(
                    (root / "x11_child_env.txt").read_text(encoding="utf-8").splitlines(),
                    ["XDISP=:0", "XGDK=x11", "XGEOM=1280x720", "XWL=UNSET", "XCOPY=sw 1"],
                )
                wl_args = (root / "wl_argv.txt").read_text(encoding="utf-8").splitlines()
                self.assertEqual(
                    wl_args,
                    [
                        "--width", "1280", "--height", "720",
                        "--drm", str(root / "dri/renderD128"),
                        "--socket", "wayland-0",
                        "--switch-windows", "--hypercall",
                        "--dump", "/tmp/wl.dump",
                        "--event-fifo", "/tmp/wl.ev",
                        "--clipboard-out", "/tmp/wl.clip",
                    ],
                )
                self.assertTrue((root / "cranos-wl.pid").read_text(encoding="utf-8").strip().isdigit())
                self.assertIn("-geometry", (root / "xwl_argv.txt").read_text(encoding="utf-8").splitlines())

        for label, extra_env, obs_body, clients, expect in (
            ("early wl exit 12", {"WL_EARLY_EXIT": "1"}, None, {"client": "echo never"}, [12, []]),
            ("wl fail exit 13", {"WL_SECONDS": "0.3", "WL_EXIT_CODE": "5"}, "exec sleep 5", {"client": "echo ok"}, [13, ["ok", "wl_headless ended with status 5"]]),
            ("observer fail exit 13", {"WL_SECONDS": "20"}, "sleep .3; exit 7", {"client": "echo ok"}, [13, ["ok", "observer ended with status 7"]]),
            ("client fail before frame exit 14", {"WL_SECONDS": "20"}, "exec sleep 20", {"client": "echo bad; exit 137"}, [14, ["bad", "client ended with status 137 before a frame"]]),
        ):
            for runner in ("session.sh", "cranos_init"):
                with self.subTest(case=label, runner=runner):
                    rc, lines, err, _ = run_wl_case(runner, "client", clients, observer_body=obs_body, extra_env=extra_env)
                    self.assertEqual([rc, lines], expect, (runner, err))

        # The display opens its socket before the card is ready. Only a script that reads the answer waits.
        state = "[[ -e $XDG_RUNTIME_DIR/venus-opaque-fd.later ]] && echo early || echo late"
        reader = 'echo "card $CRANOS_VENUS_OPAQUE_FD"; ' + state
        for label, late, clients, expect in (
            ("reader, yes", "yes", {"reader": reader}, ["card 1", "late"]),
            ("reader, no", "no", {"reader": reader}, ["card 0", "late"]),
            ("other program", "yes", {"plain": state}, ["early"]),
            ("group with a reader", "yes", {"shared": state, "member": reader}, ["late"]),
            ("group without a reader", "yes", {"shared": state, "member": state}, ["early"]),
        ):
            for runner in ("session.sh", "cranos_init"):
                with self.subTest(late_card=label, runner=runner):
                    rc, lines, err, _ = run_wl_case(
                        runner, next(iter(clients)), clients, observer_body="sleep 2; exit 0",
                        venus_core=True, extra_env={"TEST_LATE_CARD": late})
                    self.assertEqual([rc, lines], [0, expect], err)

        # 2. Live-snap + venus-output fd 197 -> fd 198 handoff (and fallback without recursion).
        for venus_mode in ("present", "fallback"):
            with self.subTest(handoff_venus_mode=venus_mode), tempfile.TemporaryDirectory(dir="/tmp") as td:
                root = Path(td)
                (root / "apps").mkdir()
                (root / "etc").mkdir()
                (root / "dri").mkdir()
                (root / "dri/renderD128").write_text("", encoding="utf-8")
                (root / "dri/card0").write_text("card0", encoding="utf-8")
                (root / "wl_headless").write_text(wl_server, encoding="utf-8")
                (root / "wl_headless").chmod(0o755)
                (root / "cranos_snap_wait").write_text(
                    f"#!{sys.executable}\n"
                    "import os, pathlib, subprocess, sys\n"
                    f"td = pathlib.Path({td!r})\n"
                    "assert sys.argv[1:3] == ['--live-session', '--'], sys.argv\n"
                    "os.fstat(197)\n"
                    "(td / 'snap_saw.txt').write_text(os.environ.get('CRANOS_OPEN_HANDLER', '') + '|' + os.environ.get('CRANOS_OPEN_APP', ''))\n"
                    "rc = subprocess.run(sys.argv[3:], pass_fds=(197,)).returncode\n"
                    "os.close(197)\n"
                    "sys.exit(rc)\n",
                    encoding="utf-8",
                )
                (root / "cranos_snap_wait").chmod(0o755)
                if venus_mode == "present":
                    vo_body = (
                        f"#!{sys.executable}\n"
                        "import os, pathlib, socket, sys\n"
                        f"td = pathlib.Path({td!r})\n"
                        "os.fstat(197)\n"
                        "os.close(197)\n"
                        "a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)\n"
                        "os.dup2(b.fileno(), 198)\n"
                        "os.set_inheritable(198, True)\n"
                        "b.close()\n"
                        "os.environ['CRANOS_WL_OUTPUT'] = '1280x720'\n"
                        "(td / 'venus_output_ran.txt').write_text('present\\n')\n"
                        "os.execv(sys.argv[1], sys.argv[1:])\n"
                    )
                else:
                    vo_body = (
                        f"#!{sys.executable}\n"
                        "import os, pathlib, sys\n"
                        f"td = pathlib.Path({td!r})\n"
                        "os.fstat(197)\n"
                        "os.close(197)\n"
                        "(td / 'venus_output_ran.txt').write_text('fallback\\n')\n"
                        "os.execv(sys.argv[1], sys.argv[1:])\n"
                    )
                (root / "venus-output").write_text(vo_body, encoding="utf-8")
                (root / "venus-output").chmod(0o755)
                probe_py = root / "chrome_probe.py"
                probe_py.write_text(
                    "import os, pathlib\n"
                    "open198 = True\n"
                    "try:\n"
                    "    os.fstat(198)\n"
                    "except OSError:\n"
                    "    open198 = False\n"
                    f"pathlib.Path({str(root / 'chrome_seen.txt')!r}).write_text(\n"
                    "    f\"WL_OUT={os.environ.get('CRANOS_WL_OUTPUT', 'UNSET')}|FD198={int(open198)}|OPENH={os.environ.get('CRANOS_OPEN_HANDLER', '')}\"\n"
                    ")\n",
                    encoding="utf-8",
                )
                (root / "apps/chrome.sh").write_text(
                    f"#!/bin/bash\ntouch {td}/cranos-first-present\n{sys.executable} {probe_py}\n",
                    encoding="utf-8",
                )
                (root / "apps/chrome.sh").chmod(0o755)
                # Only the second image says that the program takes files.
                handler = ""
                if venus_mode == "fallback":
                    (root / "apps/chrome.open").write_text("text/html\n", encoding="utf-8")
                    (root / "open_again.sh").write_text("#!/bin/bash\n", encoding="utf-8")
                    (root / "open_again.sh").chmod(0o755)
                    handler = str(root / "open_again.sh")
                obs = root / "obs.sh"
                obs.write_text("#!/bin/bash\nsleep .5; exit 0\n", encoding="utf-8")
                obs.chmod(0o755)
                res = subprocess.run(
                    [str(self._bin), "--handoff", td, "chrome"],
                    env={
                        "HOME": td,
                        "XDG_RUNTIME_DIR": td,
                        "PATH": f"{td}:/usr/bin:/bin",
                        "CRANOS_VENUS": "1",
                        "CRANOS_WAYLAND": "1",
                        "CRANOS_KEEP_ALIVE": "1",
                        "CRANOS_LIVE_SNAP": "1",
                        "CRANOS_WL_OBSERVER": str(obs),
                        "WL_SECONDS": "20",
                    },
                    text=True,
                    capture_output=True,
                    timeout=15,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertEqual((root / "snap_saw.txt").read_text(),
                                 f"{handler}|{root / 'apps/chrome.sh' if handler else ''}")
                self.assertEqual((root / "venus_output_ran.txt").read_text().strip(), venus_mode)
                self.assertEqual(
                    (root / "wl_fd198.txt").read_text().strip(),
                    "1" if venus_mode == "present" else "0",
                )
                self.assertEqual(
                    (root / "chrome_seen.txt").read_text().strip(),
                    f"WL_OUT=UNSET|FD198=0|OPENH={handler}",
                )

        # 3. Cancelled Wayland launch followed by retry gets a brand-new display and observer.
        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            import signal
            import time

            root = Path(td)
            (root / "apps").mkdir()
            (root / "etc").mkdir()
            (root / "dri").mkdir()
            (root / "dri/renderD128").write_text("", encoding="utf-8")
            (root / "wl_headless").write_text(wl_server, encoding="utf-8")
            (root / "wl_headless").chmod(0o755)
            obs_log = root / "obs_pids.log"
            obs = root / "obs.sh"
            obs.write_text(
                f"#!/bin/bash\nprintf '%s\\n' \"$$\" >> {obs_log}\n"
                "if [[ ${OBS_EXIT_FAST:-0} == 1 ]]; then sleep .2; exit 0; fi\n"
                "exec sleep 20\n",
                encoding="utf-8",
            )
            obs.chmod(0o755)
            (root / "apps/chrome.sh").write_text(
                f"#!/bin/bash\ntouch {td}/cranos-first-present\nexec sleep 20\n",
                encoding="utf-8",
            )
            (root / "apps/chrome.sh").chmod(0o755)
            base_env = {
                "HOME": td,
                "XDG_RUNTIME_DIR": td,
                "PATH": f"{td}:/usr/bin:/bin",
                "CRANOS_VENUS": "1",
                "CRANOS_WAYLAND": "1",
                "CRANOS_KEEP_ALIVE": "1",
                "CRANOS_WL_OBSERVER": str(obs),
                "WL_SECONDS": "20",
            }
            p1 = subprocess.Popen(
                [str(self._bin), "--session", td, "chrome"],
                env=base_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if (root / "cranos-wl.pid").exists() and obs_log.exists() and obs_log.read_text().strip():
                    break
                time.sleep(0.02)
            wl_pid_1 = int((root / "cranos-wl.pid").read_text().strip())
            obs_pid_1 = int(obs_log.read_text().splitlines()[0])
            p1.send_signal(signal.SIGTERM)
            p1.communicate(timeout=5)
            for old_pid in (wl_pid_1, obs_pid_1):
                with self.assertRaises(ProcessLookupError):
                    os.kill(old_pid, 0)

            p2 = subprocess.run(
                [str(self._bin), "--session", td, "chrome"],
                env={**base_env, "OBS_EXIT_FAST": "1"},
                text=True,
                capture_output=True,
                timeout=10,
            )
            self.assertEqual(p2.returncode, 0, p2.stderr)
            wl_pid_2 = int((root / "cranos-wl.pid").read_text().strip())
            obs_pids = [int(x) for x in obs_log.read_text().splitlines() if x.strip()]
            self.assertEqual(len(obs_pids), 2)
            self.assertNotEqual(wl_pid_1, wl_pid_2)
            self.assertNotEqual(obs_pids[0], obs_pids[1])

        # 4. Startup cancellation with SIGTERM-ignoring server/net helper MUST escalate to SIGKILL
        #    within bounded grace and reap the exact child (no 7 s hang or orphan process).
        for mode, expect_rc in (("x11", 10), ("wayland", 12), ("web", 11)):
            with self.subTest(term_ignoring_cancel=mode), tempfile.TemporaryDirectory(dir="/tmp") as td:
                import signal
                import time

                root = Path(td)
                ready_file = root / "started.pid"
                stub = (
                    "#!/bin/bash\n"
                    "trap '' TERM\n"
                    f"printf '%s\\n' \"$$\" > {ready_file}\n"
                    "exec sleep 7\n"
                )
                if mode == "web":
                    mnt = root / "mnt"
                    sys_net = root / "sys_net"
                    tmp_dir = root / "tmp"
                    mnt.mkdir()
                    sys_net.mkdir()
                    tmp_dir.mkdir()
                    (mnt / "net").write_text(stub, encoding="utf-8")
                    (mnt / "net").chmod(0o755)
                    cmd = [str(self._bin), "--setup-web", str(mnt), str(sys_net), str(tmp_dir)]
                    env = {"PATH": "/usr/bin:/bin", "CRANOS_WEB": "1"}
                else:
                    (root / "apps").mkdir()
                    (root / "etc").mkdir()
                    (root / "dri").mkdir()
                    (root / "dri/renderD128").write_text("", encoding="utf-8")
                    (root / "apps/chrome.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
                    (root / "apps/chrome.sh").chmod(0o755)
                    srv_name = "wl_headless" if mode == "wayland" else "Xvfb"
                    (root / srv_name).write_text(stub, encoding="utf-8")
                    (root / srv_name).chmod(0o755)
                    (root / "x11").write_text("#!/bin/bash\nexec sleep 7\n", encoding="utf-8")
                    (root / "x11").chmod(0o755)
                    cmd = [str(self._bin), "--session", td, "chrome"]
                    env = {
                        "HOME": td,
                        "XDG_RUNTIME_DIR": td,
                        "PATH": f"{td}:/usr/bin:/bin",
                        "CRANOS_KEEP_ALIVE": "1",
                    }
                    if mode == "wayland":
                        env["CRANOS_VENUS"] = "1"
                        env["CRANOS_WAYLAND"] = "1"

                proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    if ready_file.exists() and ready_file.read_text().strip().isdigit():
                        break
                    time.sleep(0.01)
                self.assertTrue(ready_file.exists(), f"{mode} stub never started")
                child_pid = int(ready_file.read_text().strip())
                t_term = time.monotonic()
                proc.send_signal(signal.SIGTERM)
                proc.communicate(timeout=2.0)
                elapsed = time.monotonic() - t_term
                self.assertEqual(proc.returncode, expect_rc, mode)
                self.assertLess(elapsed, 1.5, f"{mode} startup cancel blocked for {elapsed:.2f}s")
                with self.assertRaises(ProcessLookupError):
                    os.kill(child_pid, 0)

    def test_x11_randr_screen_and_ready_ordering_parity_with_session_sh(self) -> None:
        server = f"#!{sys.executable}\n" + """
import json, os, socket, sys, time
from pathlib import Path
Path(os.environ["ARGS_LOG"]).write_text(json.dumps(sys.argv[1:]), encoding="utf-8")
s = socket.socket(socket.AF_UNIX)
s.bind(sys.argv[0] + ".socket")
s.listen(1)
time.sleep(5)
"""
        bridge = """#!/bin/bash
printf '%s|%s\n' "${CRANOS_X11_INIT_MODE:-UNSET}" "${CRANOS_X11_READY:-UNSET}" >"$BRIDGE_ENV_LOG"
if [[ -n ${CRANOS_X11_READY:-} ]]; then
    sleep .08
    echo bridge-ready >>"$ORDER_LOG"
    : >"$CRANOS_X11_READY"
fi
sleep .15
exit 0
"""
        client = """#!/bin/bash
echo client-start >>"$ORDER_LOG"
echo "${GSK_RENDERER:-UNSET}" >"$ORDER_LOG.renderer"
sleep .1
"""
        cases = (
            ("no_marker_with_lib", False, True, {"GSK_RENDERER": "ngl"}, "1120x700x24", "UNSET", False),
            ("marker_without_lib", True, False, {}, "1120x700x24", "UNSET", False),
            ("marker_and_lib_default", True, True, {}, "3840x2160x24", "1120x700", True),
            (
                "marker_and_lib_custom_geom",
                True,
                True,
                {"CRANOS_X11_GEOMETRY": "1024x640"},
                "3840x2160x24",
                "1024x640",
                True,
            ),
        )
        for label, has_marker, has_lib, extra_env, want_screen, want_init_mode, want_ready in cases:
            for runner in ("session.sh", "cranos_init"):
                with self.subTest(case=label, runner=runner), tempfile.TemporaryDirectory(dir="/tmp") as td:
                    root = Path(td)
                    (root / "apps").mkdir()
                    (root / "etc").mkdir()
                    if has_marker:
                        (root / "etc/cran-x11-randr-v1").write_text("1\n", encoding="utf-8")
                    fake_lib = root / "libXrandr.so.2"
                    if has_lib:
                        fake_lib.write_bytes(b"")
                    for name, text in (("Xvfb", server), ("x11", bridge), ("apps/demo.sh", client)):
                        (root / name).write_text(text, encoding="utf-8")
                        (root / name).chmod(0o755)
                    args_log = root / "xvfb.args.json"
                    bridge_log = root / "bridge.env"
                    order_log = root / "order.log"
                    env = {
                        "HOME": td,
                        "XDG_RUNTIME_DIR": td,
                        "PATH": f"{td}:/usr/bin:/bin",
                        "CRANOS_KEEP_ALIVE": "1",
                        "ARGS_LOG": str(args_log),
                        "BRIDGE_ENV_LOG": str(bridge_log),
                        "ORDER_LOG": str(order_log),
                        "CRANOS_TEST_XRANDR_LIB": str(fake_lib),
                        **extra_env,
                    }
                    if runner == "session.sh":
                        session = (HERE / "session.sh").read_text(encoding="utf-8").replace('test "$UID" = 1000', ":")
                        session = session.replace("/usr/bin/bash", "/bin/bash")
                        if sys.platform == "darwin":
                            session = session.replace("read -r -t 0.25", "read -r -t 1")
                        script = (
                            session.replace("/tmp/", td + "/")
                            .replace(f"{td}/.X11-unix/X0", f"{td}/Xvfb.socket")
                            .replace("/mnt/", td + "/")
                            .replace("/usr/lib/libXrandr.so.2", str(fake_lib))
                            .replace("/usr/lib64/libXrandr.so.2", str(fake_lib))
                            .replace("/usr/lib/x86_64-linux-gnu/libXrandr.so.2", str(fake_lib))
                            .replace("/proc/diskstats", f"{td}/diskstats")
                            .replace("/run/cranos-vfs-changes", f"{td}/vfs-changes")
                        )
                        cmd = ["bash", "-c", script, "session", f"{td}/apps/demo.sh"]
                    else:
                        cmd = [str(self._bin), "--session", td, "demo"]
                    res = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=15)
                    self.assertEqual(res.returncode, 0, res.stderr)
                    xvfb_args = json.loads(args_log.read_text(encoding="utf-8"))
                    self.assertIn(want_screen, xvfb_args, (label, runner, xvfb_args))
                    got_init, got_ready = bridge_log.read_text(encoding="utf-8").strip().split("|")
                    self.assertEqual(got_init, want_init_mode, (label, runner))
                    # GTK 4 draws without OpenGL. The own value of a program stays.
                    self.assertEqual(Path(f"{order_log}.renderer").read_text(encoding="utf-8").strip(),
                                     extra_env.get("GSK_RENDERER", "cairo"), (label, runner))
                    if want_ready:
                        self.assertNotEqual(got_ready, "UNSET", (label, runner))
                        lines = order_log.read_text(encoding="utf-8").splitlines()
                        self.assertEqual(lines[:2], ["bridge-ready", "client-start"], (label, runner, lines))
                    else:
                        self.assertEqual(got_ready, "UNSET", (label, runner))

    @unittest.skipUnless(sys.platform == "linux", "Only Linux names the process of a socket.")
    def test_a_session_takes_the_x_server_of_the_common_linux(self) -> None:
        display = f"""#!{sys.executable}
import os, socket, sys, time
path = sys.argv[1] if len(sys.argv) == 2 else sys.argv[0] + ".socket"
s = socket.socket(socket.AF_UNIX)
s.bind(path)
s.listen(8)
open(path + ".started", "w").close()
time.sleep(20)
"""
        cases = (
            # The state of the stored server, the bridge can change the screen, the end of the session, own server.
            ("runs", True, 0, False),
            ("ends during the program", True, 13, False),
            ("runs", False, 0, True),
            ("ended before", True, 0, True),
            ("none", True, 0, True),
        )
        for state, randr, wanted, own in cases:
            with self.subTest(state=state, randr=randr), tempfile.TemporaryDirectory(dir="/tmp") as td:
                root = Path(td)
                for folder in ("apps", "etc", "stored/tmp/.X11-unix"):
                    (root / folder).mkdir(parents=True)
                (root / "etc/cran-x11-randr-v1").write_text("1\n", encoding="utf-8")
                if randr:
                    (root / "libXrandr.so.2").touch()
                ready = '[[ -z ${CRANOS_X11_READY:-} ]] || : >"$CRANOS_X11_READY"'
                for name, text in (("Xvfb", display), ("x11", f"#!/bin/bash\n{ready}\nexec sleep 20\n"),
                                   ("apps/demo.sh", f"#!/bin/bash\n: >{td}/program\nsleep .6\n")):
                    (root / name).write_text(text, encoding="utf-8")
                    (root / name).chmod(0o755)
                socket_path = root / "stored/tmp/.X11-unix/X0"
                stored = None
                if state != "none":
                    stored = subprocess.Popen([root / "Xvfb", socket_path], start_new_session=True)
                    self.addCleanup(stored.wait)
                    self.addCleanup(stored.kill)
                    self.wait_until(Path(f"{socket_path}.started").exists)
                    if state == "ended before":
                        stored.kill()
                        stored.wait()
                    elif not own:
                        # The programs see the folder of the socket at the usual place.
                        (root / "Xvfb.socket").symlink_to(socket_path)
                env = {"HOME": td, "XDG_RUNTIME_DIR": td, "PATH": "/usr/bin:/bin",
                       "CRANOS_TEST_XRANDR_LIB": str(root / "libXrandr.so.2")}
                if state == "ends during the program":
                    # Such a session names the part that ended.
                    env["CRANOS_KEEP_ALIVE"] = "1"
                session = subprocess.Popen([self._bin, "--session", td, "demo"], env=env, cwd=td, text=True,
                                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                self.wait_until((root / "program").exists)
                self.assertEqual((root / "Xvfb.socket.started").exists(), own)
                if state == "ends during the program":
                    stored.kill()
                told, _ = session.communicate(timeout=10)
                self.assertEqual(session.returncode, wanted, told)
                if stored:
                    # The server ends with the session at the latest.
                    self.assertIsNotNone(stored.wait(timeout=5))
                self.assertEqual("X server ended with status 1" in told, wanted != 0, told)

    def wait_until(self, done) -> None:
        for _ in range(500):
            if done():
                return
            time.sleep(.01)
        self.fail("no answer in 5 s")

    @unittest.skipIf(sys.platform == "darwin", "The bash of macOS has no `wait -n`.")
    def test_an_x11_program_with_the_card_has_the_session_of_session_sh(self) -> None:
        # Each display process writes its name, its arguments and its variables. Then it opens its socket.
        display = f"#!{sys.executable}\n" + """
import json, os, signal, socket, sys
from pathlib import Path
name = Path(sys.argv[0]).name
names = ("WAYLAND_DISPLAY", "CRANOS_WAYLAND", "GALLIUM_DRIVER", "MESA_LOADER_DRIVER_OVERRIDE", "VK_DRIVER_FILES",
         "MESA_VK_WSI_DEBUG", "LIBGL_KOPPER_DRI2", "__EGL_VENDOR_LIBRARY_FILENAMES", "CRANOS_WL_KEYBOARD")
with open(os.environ["LOG"], "a") as log:
    log.write(json.dumps([name, sys.argv[1:], {key: os.environ.get(key) for key in names}]) + "\\n")
if os.environ.get("BROKEN") == name:
    sys.exit(3)
s = socket.socket(socket.AF_UNIX)
s.bind(os.environ["HOME"] + ("/xwayland-0" if name == "wl_headless" else "/Xvfb.socket"))
s.listen(1)
signal.sigwait({signal.SIGTERM})
"""
        note = f"""#!/bin/bash
printf '["%s", [], {{"WAYLAND_DISPLAY": "%s", "CRANOS_WAYLAND": "%s", "GALLIUM_DRIVER": "%s", "MESA_VK_WSI_DEBUG": "%s", '\\
'"LIBGL_KOPPER_DRI2": "%s", "__EGL_VENDOR_LIBRARY_FILENAMES": "%s", "GSK_RENDERER": "%s"}}]\\n' \\
    "${{0##*/}}" "${{WAYLAND_DISPLAY:-}}" "${{CRANOS_WAYLAND:-}}" "${{GALLIUM_DRIVER:-}}" "${{MESA_VK_WSI_DEBUG:-}}" \\
    "${{LIBGL_KOPPER_DRI2:-}}" "${{__EGL_VENDOR_LIBRARY_FILENAMES:-}}" "${{GSK_RENDERER:-}}" >>"$LOG"
"""
        cases = (("xwayland", True, "", 7), ("xvfb", False, "", 7), ("broken wl_headless", True, "wl_headless", 12),
                 ("broken xwayland", True, "Xwayland", 10), ("broken xvfb", False, "Xvfb", 10))
        for label, xwayland, broken, status in cases:
            logs = {}
            for runner in ("session.sh", "cranos_init"):
                with self.subTest(case=label, runner=runner), tempfile.TemporaryDirectory(dir="/tmp") as td:
                    root = Path(td)
                    for folder in ("apps", "etc", "dri"):
                        (root / folder).mkdir()
                    for file in ("apps/demo.x11", "dri/renderD128", "etc/cran-x11-randr-v1", "libXrandr.so.2"):
                        (root / file).write_text("", encoding="utf-8")
                    programs = {"Xvfb": display, "wl_headless": display, "x11": note + "exec sleep 20\n",
                                "apps/demo.sh": note + "sleep .2; exit 7\n"}
                    if xwayland:
                        programs["Xwayland"] = display
                    for name, text in programs.items():
                        (root / name).write_text(text, encoding="utf-8")
                        (root / name).chmod(0o755)
                    env = {"HOME": td, "XDG_RUNTIME_DIR": td, "PATH": f"{td}:/usr/bin:/bin", "LOG": f"{td}/log",
                           "CRANOS_VENUS": "1", "CRANOS_WAYLAND": "1", "BROKEN": broken,
                           "CRANOS_TEST_XRANDR_LIB": f"{td}/libXrandr.so.2"}
                    if runner == "session.sh":
                        script = (HERE / "session.sh").read_text(encoding="utf-8")
                        for old, new in (('test "$UID" = 1000', ":"), ("/usr/bin/bash", "/bin/bash"), ("/tmp/", td + "/"),
                                         (f"{td}/.X11-unix/X0", f"{td}/Xvfb.socket"), ("/mnt/", td + "/"),
                                         ("-c /dev/dri/renderD128", f"-e {td}/dri/renderD128"),
                                         ("/dev/dri/", f"{td}/dri/"), ("/usr/bin/Xwayland", f"{td}/Xwayland"),
                                         ("/usr/lib/libXrandr.so.2", f"{td}/libXrandr.so.2")):
                            script = script.replace(old, new)
                        command = ["bash", "-c", script, "session", f"{td}/apps/demo.sh"]
                    else:
                        command = [str(self._bin), "--session", td, "demo"]
                    done = subprocess.run(command, env=env, text=True, capture_output=True, timeout=15)
                    self.assertEqual(done.returncode, status, done.stderr)
                    lines = (root / "log").read_text(encoding="utf-8").replace(td, "").splitlines()
                    # The bridge of an Xwayland and the program start at the same time.
                    logs[runner] = [*lines[:2], *sorted(lines[2:], reverse=True)] if xwayland else lines
                    left = subprocess.run(["pgrep", "-f", td + "/"], capture_output=True, text=True).stdout
                    self.assertEqual(left, "")
            self.assertEqual(logs["session.sh"], logs["cranos_init"], label)
            names = [json.loads(line)[0] for line in logs["cranos_init"]]
            servers = ["wl_headless", "Xwayland"] if xwayland else ["Xvfb"]
            self.assertEqual(names, servers[:servers.index(broken) + 1] if broken else [*servers, "x11", "demo.sh"], label)
            if label == "xvfb":
                self.assertIn('"+extension", "GLX"', logs["cranos_init"][0])
                self.assertIn('"GALLIUM_DRIVER": "zink"', logs["cranos_init"][-1])
            if not broken:
                # An X server without DRI3 takes the pictures of the card only as copies.
                self.assertIn('"MESA_VK_WSI_DEBUG": "sw"', logs["cranos_init"][-1])
                # GLX draws with the card there only with this permission.
                self.assertIn('"LIBGL_KOPPER_DRI2": "1"', logs["cranos_init"][-1])
                # GTK 4 draws with the card.
                self.assertIn('"GSK_RENDERER": ""', logs["cranos_init"][-1])
                # The X server reads no driver for EGL. Its programs still do.
                without = [name for name, _, seen in map(json.loads, logs["cranos_init"])
                           if seen["__EGL_VENDOR_LIBRARY_FILENAMES"] == "/dev/null"]
                self.assertEqual(without, servers[-1:], label)
                # Only the server below Xwayland leaves its keyboard out.
                without = [name for name, _, seen in map(json.loads, logs["cranos_init"]) if seen.get("CRANOS_WL_KEYBOARD")]
                self.assertEqual(without, servers[:-1], label)


class OpenAgainTests(unittest.TestCase):
    """The desktop sends one more file to a program that already runs."""

    def run_handler(self, td: Path, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
        script = (HERE / "open_again.sh").read_text(encoding="utf-8")
        script = script.replace("/tmp/", f"{td}/").replace("/proc/", f"{td}/proc/").replace("/usr/bin/bash", "bash")
        return subprocess.run(["bash", "-c", script, "open_again.sh", *args], text=True, capture_output=True,
                              env={"PATH": "/usr/bin:/bin", "HOME": str(td), **env}, timeout=10)

    def test_the_start_script_of_the_program_runs_again_with_the_new_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            app = td / "editor.sh"
            app.write_text(
                'printf "%s|" "${CRANOS_OPEN_FILE:-}" "${CRANOS_OPEN_URL:-}" "${WAYLAND_DISPLAY:-}" "${DISPLAY:-}" '
                '"${CRANOS_VENUS_OPAQUE_FD:-}" "${CRANOS_OPEN_AGAIN:-}" "${CRANOS_OPEN_HANDLER:-}" "$PWD"\n'
                'echo; exit 3\n', encoding="utf-8")
            document = td / "it's $(x) two.txt"
            document.write_text("2")
            # The first start had a file too. The second one must not open it again.
            session = {"CRANOS_OPEN_APP": str(app), "CRANOS_OPEN_FILE": "/grants/1/first.txt",
                       "CRANOS_OPEN_HANDLER": "/mnt/open_again.sh", "WAYLAND_DISPLAY": "wayland-0"}
            home = str(td)
            output = td / "output"
            res = self.run_handler(td, str(document), **session)
            self.assertEqual((res.returncode, res.stderr), (3, ""))
            self.assertEqual(output.read_text(), f"{document}||wayland-0|||1||{home}|\n")

            link = "https://example.org/?a=1&b=$(x)"
            output.write_text("before\n")
            self.assertEqual(self.run_handler(td, link, **session).returncode, 3)
            self.assertEqual(output.read_text(), f"before\n|{link}|wayland-0|||1||{home}|\n")

            output.unlink()
            for bad in (str(td / "lost"), "relative.txt", "file:///etc/passwd", "--flag"):
                self.assertEqual(self.run_handler(td, bad, **session).returncode, 2, bad)
            self.assertNotEqual(self.run_handler(td, str(document)).returncode, 0)
            self.assertNotEqual(self.run_handler(td, str(document), "more", **session).returncode, 0)
            self.assertFalse(output.exists())

    def test_a_restored_guest_takes_the_variables_of_its_display_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            app = td / "editor.sh"
            app.write_text('echo "$CRANOS_OPEN_FILE|${DISPLAY:-}|${NAME:-}|${CRANOS_VENUS_OPAQUE_FD:-}"\n', encoding="utf-8")
            document = td / "a.txt"
            document.write_text("")
            opaque = td / "venus-opaque-fd"
            opaque.write_text("")
            (td / "cranos-x11.pid").write_text("42\n")
            (td / "proc/42").mkdir(parents=True)
            (td / "proc/42/environ").write_bytes(b"\0".join([
                f"CRANOS_OPEN_APP={app}".encode(), b"DISPLAY=:0", b"NAME=two\nlines", b"bad-name=1", b"",
                b"CRANOS_OPEN_FILE=/grants/1/first.txt", f"CRANOS_WL_OPAQUE_FD_FILE={opaque}".encode(), b""]))
            res = self.run_handler(td, str(document))
            self.assertEqual((res.returncode, res.stderr), (0, ""))
            self.assertEqual((td / "output").read_text(), f"{document}|:0|two\nlines|1\n")


class XkbcompCacheTests(unittest.TestCase):
    """Verify compiled `/usr/bin/xkbcomp` keymap cache hit, lossless fallback, and fail-closed checks."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory(dir="/tmp", prefix="cranos-xkb-test-")
        cls._bin = Path(cls._td.name) / "test_xkbcomp_cache"
        cflags = ["-O2", "-Wall", "-Wextra", "-Werror"]
        if sys.platform == "linux":
            cflags.insert(0, "-D_FORTIFY_SOURCE=3")
        subprocess.run(
            ["cc", *cflags, str(HERE / "test_xkbcomp_cache.c"), "-o", str(cls._bin)],
            check=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def test_cache_hit_miss_long_pipe_corrupt_and_failed_write(self) -> None:
        import resource

        sys.path.insert(0, str(HERE))
        try:
            from build import DEFAULT_XKB_SPEC, fnv1a64
        finally:
            sys.path.pop(0)

        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            root = Path(td)
            xkb_root = root / "xkb"
            xkb_root.mkdir()
            cache_dir = root / "cache"
            cache_dir.mkdir()
            spec_path = cache_dir / "default.spec"
            xkm_path = cache_dir / "default.xkm"
            meta_path = cache_dir / "default.meta"

            cached_xkm = b"XKM_CACHED_PAYLOAD_" + (b"0123456789abcdef" * 800)  # ~12.8 KiB
            spec_bytes = DEFAULT_XKB_SPEC.encode("utf-8")
            valid_meta = f"{len(cached_xkm)} {fnv1a64(cached_xkm):016x} {len(spec_bytes)} {fnv1a64(spec_bytes):016x}\n"
            spec_path.write_bytes(spec_bytes)
            xkm_path.write_bytes(cached_xkm)
            meta_path.write_text(valid_meta, encoding="utf-8")

            real_log = root / "real_calls.log"
            real_stdin_dump = root / "real_stdin.bin"
            real_bin = root / "xkbcomp.real"
            real_bin.write_text(
                f"#!{sys.executable}\n"
                "import os, sys\nfrom pathlib import Path\n"
                f"with open({str(real_log)!r}, 'a') as f: f.write('CALL:' + ' '.join(sys.argv[1:]) + '\\n')\n"
                "data = sys.stdin.buffer.read()\n"
                f"Path({str(real_stdin_dump)!r}).write_bytes(data)\n"
                "rc = int(os.environ.get('REAL_RC', '0'))\n"
                "if rc == 0:\n"
                "    try:\n"
                "        Path(sys.argv[-1]).write_bytes(b'REAL:' + data[:32])\n"
                "    except OSError as exc:\n"
                "        sys.stderr.write(f'real write err: {exc}\\n')\n"
                "        sys.exit(9)\n"
                "sys.exit(rc)\n",
                encoding="utf-8",
            )
            real_bin.chmod(0o755)

            base_env = {
                "PATH": "/usr/bin:/bin",
                "XKB_TEST_REAL": str(real_bin),
                "XKB_TEST_ROOT": str(xkb_root),
                "XKB_TEST_SPEC": str(spec_path),
                "XKB_TEST_XKM": str(xkm_path),
                "XKB_TEST_META": str(meta_path),
            }
            std_args = [
                "-w", "1", f"-R{xkb_root}", "-xkm", "-",
                "-em1", "The XKEYBOARD keymap compiler (xkbcomp) reports:",
                "-emp", "> ", "-eml", "Errors from xkbcomp are not fatal to the X server",
            ]

            def run_wrap(args: list[str], stdin_bytes: bytes, extra_env: dict[str, str] | None = None, preexec=None):
                env = {**base_env, **(extra_env or {})}
                return subprocess.run(
                    [str(self._bin), *args],
                    input=stdin_bytes,
                    env=env,
                    capture_output=True,
                    timeout=10,
                    preexec_fn=preexec,
                )

            # 1. Exact cache HIT: copies cached_xkm without ever invoking xkbcomp.real.
            out_hit = root / "server-0.xkm"
            r = run_wrap([*std_args, str(out_hit)], DEFAULT_XKB_SPEC.encode("utf-8"))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(out_hit.read_bytes(), cached_xkm)
            self.assertFalse(real_log.exists(), "xkbcomp.real must not run on cache hit")

            # 2. Changed keymap (miss): invokes real_bin exactly once with exact stdin & preserves exit status.
            changed = DEFAULT_XKB_SPEC.replace("pc+us+inet(evdev)", "pc+de+inet(evdev)").encode("utf-8")
            out_de = root / "server-de.xkm"
            r = run_wrap([*std_args, str(out_de)], changed)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(len(real_log.read_text().splitlines()), 1)
            self.assertEqual(real_stdin_dump.read_bytes(), changed)
            self.assertEqual(out_de.read_bytes(), b"REAL:" + changed[:32])

            real_log.unlink()
            r_err = run_wrap([*std_args, str(out_de)], changed, {"REAL_RC": "42"})
            self.assertEqual(r_err.returncode, 42)
            self.assertEqual(len(real_log.read_text().splitlines()), 1)
            self.assertEqual(real_stdin_dump.read_bytes(), changed)

            # 3. Pipe input longer than cached spec (20 KiB > 4 KiB buffer): real_bin sees full stdin once & keeps rc.
            long_stdin = (DEFAULT_XKB_SPEC + "// " + ("ABCDEFGH01234567" * 1250) + "\n").encode("utf-8")
            self.assertGreater(len(long_stdin), 20000)
            for want_rc in (0, 7):
                real_log.unlink(missing_ok=True)
                out_long = root / f"long-{want_rc}.xkm"
                proc = subprocess.Popen(
                    [str(self._bin), *std_args, str(out_long)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env={**base_env, "REAL_RC": str(want_rc)},
                )
                _so, se = proc.communicate(input=long_stdin, timeout=10)
                self.assertEqual(proc.returncode, want_rc, se)
                self.assertEqual(len(real_log.read_text().splitlines()), 1)
                self.assertEqual(real_stdin_dump.read_bytes(), long_stdin)

            # 4. Truncated cache, bit-flipped cache, mixed spec/meta, and legacy 2-field/corrupt meta
            #    NEVER report success from mismatched or corrupted cache.
            for kind, req_bytes, mutate in (
                ("truncated_xkm", spec_bytes, lambda: xkm_path.write_bytes(cached_xkm[:-1])),
                ("corrupt_xkm", spec_bytes, lambda: xkm_path.write_bytes(bytes([cached_xkm[0] ^ 1]) + cached_xkm[1:])),
                ("mixed_spec_mismatch", changed, lambda: spec_path.write_bytes(changed)),
                ("legacy_2field_meta", spec_bytes, lambda: meta_path.write_text(f"{len(cached_xkm)} {fnv1a64(cached_xkm):016x}\n", encoding="utf-8")),
                ("corrupt_meta", spec_bytes, lambda: meta_path.write_text("not-valid\n", encoding="utf-8")),
            ):
                with self.subTest(bad_cache=kind):
                    spec_path.write_bytes(spec_bytes)
                    xkm_path.write_bytes(cached_xkm)
                    meta_path.write_text(valid_meta, encoding="utf-8")
                    mutate()
                    real_log.unlink(missing_ok=True)
                    out_bad = root / f"bad-{kind}.xkm"
                    # When real compiler fails, wrapper must NOT report success.
                    r_fail = run_wrap([*std_args, str(out_bad)], req_bytes, {"REAL_RC": "5"})
                    self.assertEqual(r_fail.returncode, 5)
                    self.assertEqual(len(real_log.read_text().splitlines()), 1)
                    self.assertEqual(real_stdin_dump.read_bytes(), req_bytes)
                    self.assertFalse(out_bad.exists())
                    # When real compiler succeeds, transparent fallback produces real output.
                    real_log.unlink(missing_ok=True)
                    r_ok = run_wrap([*std_args, str(out_bad)], req_bytes)
                    self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
                    self.assertEqual(len(real_log.read_text().splitlines()), 1)
                    self.assertTrue(out_bad.read_bytes().startswith(b"REAL:"))

            # Restore clean cache.
            spec_path.write_bytes(spec_bytes)
            xkm_path.write_bytes(cached_xkm)
            meta_path.write_text(valid_meta, encoding="utf-8")

            # 5. Failed write (missing parent dir and RLIMIT_FSIZE=10) must NEVER report success or leave partial xkm.
            real_log.unlink(missing_ok=True)
            r_nodir = run_wrap([*std_args, str(root / "no_such_dir/out.xkm")], DEFAULT_XKB_SPEC.encode("utf-8"))
            self.assertNotEqual(r_nodir.returncode, 0)
            self.assertEqual(len(real_log.read_text().splitlines()), 1)

            def limit_fsize():
                resource.setrlimit(resource.RLIMIT_FSIZE, (10, 10))

            real_log.unlink(missing_ok=True)
            out_fsize = root / "fsize.xkm"
            r_fsize = run_wrap(
                [*std_args, str(out_fsize)],
                DEFAULT_XKB_SPEC.encode("utf-8"),
                {"REAL_RC": "9"},
                preexec=limit_fsize,
            )
            self.assertNotEqual(r_fsize.returncode, 0)
            self.assertFalse(out_fsize.exists(), "partial .xkm must be unlinked on failed write")

            # 6. Unknown option or different -R root delegates immediately without consuming stdin.
            for extra in (["-I/tmp", *std_args, str(root / "u1.xkm")], ["-w", "1", "-R/other", "-xkm", "-", str(root / "u2.xkm")]):
                real_log.unlink(missing_ok=True)
                r_u = run_wrap(extra, DEFAULT_XKB_SPEC.encode("utf-8"))
                self.assertEqual(r_u.returncode, 0, r_u.stderr)
                self.assertEqual(len(real_log.read_text().splitlines()), 1)
                self.assertEqual(real_stdin_dump.read_bytes(), DEFAULT_XKB_SPEC.encode("utf-8"))

    def test_linux_fortify_build_and_real_xvfb_handshake_with_changed_keymap(self) -> None:
        if sys.platform != "linux":
            self.skipTest("production xkbcomp_cache + Xvfb E2E targets Linux")
        import shutil
        import signal
        import time

        sys.path.insert(0, str(HERE))
        try:
            from build import DEFAULT_XKB_SPEC, fnv1a64
        finally:
            sys.path.pop(0)

        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            root = Path(td)
            prod = root / "xkbcomp_cache"
            subprocess.run(
                [
                    "cc", "-D_FORTIFY_SOURCE=3", "-O2", "-Wall", "-Wextra", "-Werror",
                    str(HERE / "xkbcomp_cache.c"), "-o", str(prod),
                ],
                check=True,
            )
            self.assertIn(b"cran-xkbcomp-cache-v1", prod.read_bytes())

            snap_src = (HERE / "cranos_snap_wait.c").read_text(encoding="utf-8")
            for p in ('"/mnt/etc/xkb-cache/default.spec"', '"/mnt/etc/xkb-cache/default.xkm"', '"/mnt/etc/xkb-cache/default.meta"'):
                self.assertIn(p, snap_src)

            real_xkbcomp = Path("/usr/bin/xkbcomp.real")
            if not real_xkbcomp.is_file():
                real_xkbcomp = Path("/usr/bin/xkbcomp")
            xvfb = shutil.which("Xvfb")
            if not (real_xkbcomp.is_file() and xvfb and Path("/usr/share/X11/xkb").is_dir()):
                return

            # Build real default.xkm with the real compiler and confirm cache hit is byte-identical.
            xkm_ref = root / "default.xkm"
            subprocess.run(
                [str(real_xkbcomp), "-w", "1", "-R/usr/share/X11/xkb", "-xkm", "-", str(xkm_ref)],
                input=DEFAULT_XKB_SPEC.encode("utf-8"),
                check=True,
            )
            xkm_bytes = xkm_ref.read_bytes()
            self.assertGreater(len(xkm_bytes), 1000)
            spec_p = root / "default.spec"
            meta_p = root / "default.meta"
            spec_b = DEFAULT_XKB_SPEC.encode("utf-8")
            spec_p.write_bytes(spec_b)
            meta_p.write_text(
                f"{len(xkm_bytes)} {fnv1a64(xkm_bytes):016x} {len(spec_b)} {fnv1a64(spec_b):016x}\n",
                encoding="utf-8",
            )

            env = {
                "PATH": "/usr/bin:/bin",
                "XKB_TEST_REAL": str(real_xkbcomp),
                "XKB_TEST_ROOT": "/usr/share/X11/xkb",
                "XKB_TEST_SPEC": str(spec_p),
                "XKB_TEST_XKM": str(xkm_ref),
                "XKB_TEST_META": str(meta_p),
            }
            out_hit = root / "hit.xkm"
            subprocess.run(
                [str(self._bin), "-w", "1", "-R/usr/share/X11/xkb", "-xkm", "-", str(out_hit)],
                input=DEFAULT_XKB_SPEC.encode("utf-8"),
                env=env,
                check=True,
            )
            self.assertEqual(out_hit.read_bytes(), xkm_bytes)

            # Real Xvfb handshake via -displayfd (parallel-safe, never touches other displays)
            # + changed keymap (pc+de+inet(evdev)) compiled via wrapper fallback.
            import select

            r_fd, w_fd = os.pipe()
            os.set_inheritable(w_fd, True)
            proc = subprocess.Popen(
                [
                    xvfb, "-displayfd", str(w_fd),
                    "-screen", "0", "1120x700x24", "-nolisten", "tcp", "-noreset", "-extension", "GLX",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                pass_fds=(w_fd,),
                start_new_session=True,
            )
            os.close(w_fd)
            try:
                buf = b""
                deadline = time.monotonic() + 8.0
                try:
                    while b"\n" not in buf:
                        rem = deadline - time.monotonic()
                        self.assertGreater(rem, 0, "Xvfb -displayfd timed out")
                        ready, _, _ = select.select([r_fd], [], [], rem)
                        self.assertTrue(ready, "Xvfb -displayfd timed out")
                        chunk = os.read(r_fd, 64)
                        self.assertTrue(chunk, "Xvfb exited before reporting display number")
                        buf += chunk
                finally:
                    os.close(r_fd)
                disp = int(buf.decode("ascii").strip())

                deadline = time.monotonic() + 8.0
                handshake_ok = False
                while time.monotonic() < deadline:
                    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    try:
                        s.connect(f"/tmp/.X11-unix/X{disp}")
                        s.sendall(b"l\x00\x0b\x00\x00\x00\x00\x00\x00\x00\x00\x00")
                        resp = s.recv(8)
                        handshake_ok = resp[:1] == b"\x01"
                        s.close()
                        if handshake_ok:
                            break
                    except OSError:
                        s.close()
                    time.sleep(0.01)
                self.assertTrue(handshake_ok, "real Xvfb handshake failed")

                # Changed keymap compiled via wrapper fallback must load onto the live Xvfb display.
                changed_spec = DEFAULT_XKB_SPEC.replace("pc+us+inet(evdev)", "pc+de+inet(evdev)").encode("utf-8")
                out_de = root / "de.xkm"
                subprocess.run(
                    [str(self._bin), "-w", "1", "-R/usr/share/X11/xkb", "-xkm", "-", str(out_de)],
                    input=changed_spec,
                    env=env,
                    check=True,
                )
                self.assertNotEqual(out_de.read_bytes(), xkm_bytes)
                subprocess.run(
                    [str(self._bin), "-w", "0", str(out_de), f":{disp}"],
                    env=env,
                    check=True,
                )
            finally:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=3)


@unittest.skipUnless(sys.platform == "linux" and shutil.which("Xvfb"), "The test needs a real X server.")
class TestFreshScreen(unittest.TestCase):
    """An X server with the library of the guest tools (`fresh_screen.c`)."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(folder.cleanup)
        self.temp = Path(folder.name)

    def build(self, name, source, *flags):
        out = self.temp / name
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", source, "-o", out, *flags], check=True)
        return out

    def server(self, **environment):
        """Start a server with the largest screen. Return its display and its process number."""
        read, write = os.pipe()
        with open(read) as answer:
            server = subprocess.Popen(
                ["Xvfb", "-displayfd", str(write), "-screen", "0", "3840x2160x24", "-nolisten", "tcp", "-noreset",
                 "-extension", "GLX"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, pass_fds=(write,),
                env=os.environ | environment)
            self.addCleanup(server.stderr.close)
            self.addCleanup(server.wait)
            self.addCleanup(server.kill)
            os.close(write)
            return f":{answer.readline().strip()}", server

    @staticmethod
    def memory_kib(server):
        return int(re.search(r"VmRSS:\s+(\d+)", Path(f"/proc/{server.pid}/status").read_text())[1])

    def test_the_first_paint_uses_no_new_memory(self):
        subprocess.run([self.build("fresh", HERE / "test_fresh_screen.c")], check=True, stdout=subprocess.DEVNULL)
        library = self.build("fresh_screen.so", HERE / "fresh_screen.c", "-shared", "-fPIC", "-fvisibility=hidden")
        _, usual = self.server()
        display, fresh = self.server(LD_PRELOAD=str(library))
        self.assertLess(self.memory_kib(fresh) + 24 * 1024, self.memory_kib(usual))

        # The empty screen is black, and the bridge works with it.
        import ctypes
        import ctypes.util
        x11 = ctypes.CDLL(ctypes.util.find_library("X11"))
        for name in ("XOpenDisplay", "XGetImage"):
            getattr(x11, name).restype = ctypes.c_void_p
        x11.XDefaultRootWindow.restype = ctypes.c_ulong
        connection = ctypes.c_void_p(x11.XOpenDisplay(display.encode()))
        self.assertTrue(connection.value)
        root = ctypes.c_ulong(x11.XDefaultRootWindow(connection))
        for row in 0, 1079, 2159:
            image = x11.XGetImage(connection, root, 0, row, 3840, 1, ctypes.c_ulong(2**64 - 1), 2)
            self.assertTrue(image)
            # XImage: four numbers, then the address of the pixels.
            pixels = ctypes.string_at(ctypes.c_void_p.from_address(image + 16).value, 3840 * 4)
            self.assertFalse(any(pixels))
        x11.XCloseDisplay(connection)
        bridge = self.build("resize", HERE.parent / "venus_test/x11_resize_test.c", "-lX11", "-lXtst", "-lXdamage", "-lXext")
        subprocess.run([bridge], env=os.environ | {"DISPLAY": display}, check=True, timeout=60,
                       stdout=subprocess.DEVNULL)

    def test_a_server_starts_without_the_library(self):
        display, server = self.server(LD_PRELOAD=str(self.temp / "none.so"))
        self.assertRegex(display, r"^:\d+$")
        self.assertIsNone(server.poll())


if __name__ == "__main__":
    unittest.main()
