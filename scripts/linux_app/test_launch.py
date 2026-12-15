#!/usr/bin/env python3
"""Verify NVENC HVC device discovery and network fail-closed checks in scripts/linux_app/launch.sh."""
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
LAUNCH_SH = (HERE / "launch.sh").read_text(encoding="utf-8")
NVENC_BLOCK = LAUNCH_SH[
    LAUNCH_SH.index("if [[ ${CRANOS_NVENC:-0}") : LAUNCH_SH.index("if [[ ${CRANOS_WEB:-0}")
]
NET_BLOCK = LAUNCH_SH[
    LAUNCH_SH.index("if [[ ${CRANOS_WEB:-0}") : LAUNCH_SH.index("exec setpriv")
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


def run_nvenc_block(root: Path) -> subprocess.CompletedProcess[str]:
    script = re.sub(r"/(dev|sys)/(?=hvc|class/tty|\$)", f"{root}/\\1/", NVENC_BLOCK)
    prelude = (
        "set -euo pipefail; "
        "chown() { :; }; chmod() { :; }; "
        "CRANOS_NVENC=1; "
    )
    return subprocess.run(
        ["bash", "-c", prelude + script + '\nprintf "%s\\n" "${CRANOS_NVENC_DEVICE:-}"'],
        text=True,
        capture_output=True,
        start_new_session=True,
        timeout=5,
    )


class DisplayStartupTests(unittest.TestCase):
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
        for tool in ("bash", "sleep", "rm", "mkdir"):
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
                        "CRANOS_VR_PORT": "9950",
                        "CRANVR_SLOT_SOCKET": str(sock_file),
                        "CRANVR_CONTROL_FILE": str(ctrl_file),
                        "CRANVR_EYE_HEIGHT": "1094",
                    },
                    timeout=8,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                lines = log_file.read_text(encoding="utf-8").splitlines()
                self.assertTrue(
                    any(
                        f"HOST:--cranos-nvenc-device /dev/null --drm-node /dev/dri/renderD128 "
                        f"--slot-socket {sock_file} --control-file {ctrl_file} "
                        f"--port 9950 --fps 90 --eye-width 1024 --mbps 80 --eye-height 1094" in line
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

if __name__ == "__main__":
    unittest.main()
