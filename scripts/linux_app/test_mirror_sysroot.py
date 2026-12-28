#!/usr/bin/env python3
"""Offline hermetic tests for scripts/linux_app/mirror_sysroot.py and unified arch_pkg/build mirror mode."""
import functools
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import arch_pkg
import build as linux_build
import mirror_sysroot


def _compress_zstd_bytes(data: bytes) -> bytes | None:
    try:
        from compression import zstd as std_zstd  # type: ignore[import-not-found]
        return std_zstd.compress(data)
    except ImportError:
        pass
    zstd_bin = shutil.which("zstd")
    if zstd_bin is None:
        return None
    proc = subprocess.run([zstd_bin, "-q", "-c"], input=data, capture_output=True)
    if proc.returncode != 0:
        return None
    return proc.stdout


def _make_tar_bytes(entries: list[tuple[str, bytes | str, int, str]]) -> bytes:
    """Build an uncompressed tar byte stream from (name, payload_or_target, mode, kind) tuples."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, payload, mode, kind in entries:
            info = tarfile.TarInfo(name)
            info.mode = mode
            if kind == "dir":
                info.type = tarfile.DIRTYPE
                tar.addfile(info)
            elif kind == "sym":
                info.type = tarfile.SYMTYPE
                info.linkname = str(payload)
                tar.addfile(info)
            elif kind == "fifo":
                info.type = tarfile.FIFOTYPE
                tar.addfile(info)
            else:
                assert isinstance(payload, bytes)
                info.type = tarfile.REGTYPE
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


def _write_pkg_archive(
    path: Path,
    *,
    name: str,
    version: str = "1.0-1",
    arch: str = "x86_64",
    depends: tuple[str, ...] = (),
    provides: tuple[str, ...] = (),
    entries: list[tuple[str, bytes | str, int, str]],
    compression: str = "xz",
) -> Path:
    pkginfo_lines = [
        f"pkgname = {name}",
        f"pkgver = {version}",
        f"pkgdesc = Fixture package {name}",
        f"arch = {arch}",
        "builddate = 1700000000",
        "size = 1024",
        *(f"depend = {d}" for d in depends),
        *(f"provides = {p}" for p in provides),
    ]
    all_entries = [(".PKGINFO", ("\n".join(pkginfo_lines) + "\n").encode("utf-8"), 0o644, "file"), *entries]
    if compression == "zst":
        raw_tar = _make_tar_bytes(all_entries)
        compressed = _compress_zstd_bytes(raw_tar)
        if compressed is None:
            raise unittest.SkipTest("zstd not available")
        path.write_bytes(compressed)
    elif compression == "xz":
        with tarfile.open(path, "w:xz") as tar:
            raw = _make_tar_bytes(all_entries)
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as src:
                for m in src.getmembers():
                    f = src.extractfile(m) if m.isfile() else None
                    tar.addfile(m, f)
    else:
        raise ValueError(f"unsupported compression: {compression}")
    return path


def _write_sync_db(
    db_path: Path,
    pkgs: list[dict],
    *,
    compression: str = "gz",
) -> None:
    entries: list[tuple[str, bytes | str, int, str]] = []
    for item in pkgs:
        file_path: Path = item["file"]
        data = file_path.read_bytes()
        sha = item.get("sha256", hashlib.sha256(data).hexdigest())
        blocks = [
            ("FILENAME", [item.get("filename", file_path.name)]),
            ("NAME", [item["name"]]),
            ("VERSION", [item.get("version", "1.0-1")]),
            ("ARCH", [item.get("arch", "x86_64")]),
            ("CSIZE", [str(len(data))]),
            ("ISIZE", ["1024"]),
        ]
        if sha is not None:
            blocks.append(("SHA256SUM", [sha]))
        if item.get("depends"):
            blocks.append(("DEPENDS", list(item["depends"])))
        if item.get("provides"):
            blocks.append(("PROVIDES", list(item["provides"])))
        if item.get("pgpsig"):
            blocks.append(("PGPSIG", [item["pgpsig"]]))
        desc = "".join(f"%{k}%\n" + "\n".join(v) + "\n\n" for k, v in blocks).encode("utf-8")
        entries.append((f"{item['name']}-{item.get('version', '1.0-1')}/desc", desc, 0o644, "file"))

    raw = _make_tar_bytes(entries)
    if compression == "zst":
        compressed = _compress_zstd_bytes(raw)
        if compressed is None:
            raise unittest.SkipTest("zstd not available")
        db_path.write_bytes(compressed)
    else:
        mode = {"gz": "w:gz", "xz": "w:xz"}[compression]
        with tarfile.open(db_path, mode) as tar:
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as src:
                for m in src.getmembers():
                    tar.addfile(m, src.extractfile(m))


def _build_fixture_mirror(root: Path, *, use_zst: bool = False) -> Path:
    mirror = root / "mirror"
    core_dir = mirror / "core/os/x86_64"
    extra_dir = mirror / "extra/os/x86_64"
    core_dir.mkdir(parents=True, exist_ok=True)
    extra_dir.mkdir(parents=True, exist_ok=True)

    ext = "zst" if use_zst else "xz"
    base_pkg = _write_pkg_archive(
        core_dir / f"demo-base-1.0-1-x86_64.pkg.tar.{ext}",
        name="demo-base",
        compression=ext,
        entries=[
            ("usr/", b"", 0o755, "dir"),
            ("usr/bin/", b"", 0o755, "dir"),
            ("bin", "usr/bin", 0o777, "sym"),
            ("bin/demo-helper", b"#!/bin/sh\necho helper\n", 0o755, "file"),
            ("usr/share/demo/data.txt", b"hello-from-mirror\n", 0o644, "file"),
        ],
    )
    lib_pkg = _write_pkg_archive(
        core_dir / f"demo-lib-2.1-1-x86_64.pkg.tar.{ext}",
        name="demo-lib",
        version="2.1-1",
        depends=("demo-base",),
        provides=("demo-runtime=2.1",),
        compression=ext,
        entries=[
            ("usr/lib/libdemo.so.1", b"FAKE-LIB-FROM-MIRROR", 0o644, "file"),
            ("usr/lib/libdemo.so", "libdemo.so.1", 0o777, "sym"),
        ],
    )
    desktop_entry = (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Demo Mirror App\n"
        "Exec=demo-app %F\n"
        "MimeType=text/plain;\n"
        "Icon=demo-app\n"
    ).encode("utf-8")
    app_pkg = _write_pkg_archive(
        extra_dir / f"demo-app-3.0-1-x86_64.pkg.tar.{ext}",
        name="demo-app",
        version="3.0-1",
        depends=("demo-lib>=2.0", "demo-runtime", "systemd", "libexternal.so=1-64"),
        compression=ext,
        entries=[
            ("usr/bin/demo-app", b"#!/bin/sh\necho demo-app\n", 0o4755, "file"),
            ("usr/share/applications/demo-app.desktop", desktop_entry, 0o644, "file"),
            ("usr/share/man/man1/demo-app.1", b"manual page", 0o644, "file"),
            ("usr/include/demo.h", b"/* header */", 0o644, "file"),
            ("etc/demo-secret.conf", b"never-packaged", 0o644, "file"),
        ],
    )
    _write_sync_db(
        core_dir / "core.db",
        [
            {"file": base_pkg, "name": "demo-base", "version": "1.0-1"},
            {
                "file": lib_pkg,
                "name": "demo-lib",
                "version": "2.1-1",
                "depends": ("demo-base",),
                "provides": ("demo-runtime=2.1",),
            },
        ],
        compression="zst" if use_zst else "gz",
    )
    _write_sync_db(
        extra_dir / "extra.db",
        [
            {
                "file": app_pkg,
                "name": "demo-app",
                "version": "3.0-1",
                "depends": ("demo-lib>=2.0", "demo-runtime", "systemd", "libexternal.so=1-64"),
            },
        ],
        compression="zst" if use_zst else "gz",
    )
    return mirror


class MirrorSysrootTests(unittest.TestCase):
    def test_mirrorlist_and_url_validation(self):
        mirrors = mirror_sysroot.parse_mirrorlist(
            "# comment\n"
            "  Server = https://mirror.example.org/$repo/os/$arch  \n"
            "Ignore = something\n"
            "Server=file:///srv/arch/$repo/os/$arch\n"
        )
        self.assertEqual(
            mirrors,
            [
                "https://mirror.example.org/$repo/os/$arch",
                "file:///srv/arch/$repo/os/$arch",
            ],
        )
        self.assertEqual(
            mirror_sysroot.expand_mirror_url("https://mirror.example.org/$repo/os/$arch/", "extra", "x86_64"),
            "https://mirror.example.org/extra/os/x86_64",
        )
        for bad_url in ("ftp://mirror.example.org/$repo", "javascript:alert(1)", "   "):
            with self.assertRaises(mirror_sysroot.MirrorSysrootError):
                mirror_sysroot.expand_mirror_url(bad_url, "core")
        with self.assertRaises(mirror_sysroot.MirrorSysrootError):
            mirror_sysroot.expand_mirror_url("https://mirror.example.org/$repo", "../etc")
        for bad_fn in ("", "../evil.pkg.tar.zst", "sub/a.pkg.tar.zst", ".hidden", "a\x00b"):
            with self.assertRaises(mirror_sysroot.MirrorSysrootError):
                mirror_sysroot.safe_archive_filename(bad_fn)

    def test_mirror_stage_closure_http_cache_and_zero_host_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mirror = _build_fixture_mirror(root, use_zst=False)

            # Serve the fixture mirror over a real local HTTP server.
            handler = functools.partial(SimpleHTTPRequestHandler, directory=str(mirror))
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                sysroot = root / "sysroot"
                cache = root / "cache"
                staged = mirror_sysroot.stage_sysroot(
                    ["demo-app"],
                    sysroot,
                    mirrors=[f"http://127.0.0.1:{port}/$repo/os/$arch"],
                    cache_dir=cache,
                )
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

            self.assertEqual([p.name for p in staged], ["demo-app", "demo-lib", "demo-base"])
            # Setuid stripped; NoExtract man/include skipped; relative bin -> usr/bin symlink resolved safely.
            app_bin = sysroot / "usr/bin/demo-app"
            self.assertTrue(app_bin.is_file())
            self.assertEqual(app_bin.stat().st_mode & 0o7777, 0o755)
            self.assertTrue((sysroot / "usr/bin/demo-helper").is_file())
            self.assertFalse((sysroot / "usr/share/man/man1/demo-app.1").exists())
            self.assertFalse((sysroot / "usr/include/demo.h").exists())
            self.assertEqual(
                (sysroot / "var/lib/pacman/local/ALPM_DB_VERSION").read_text(encoding="utf-8"),
                "9\n",
            )

            # arch_pkg reads the staged sysroot with ZERO pacman subprocess calls and ZERO host /usr reads!
            with mock.patch.object(arch_pkg, "_run_pacman", side_effect=AssertionError("must not call pacman")):
                closure = arch_pkg.pacman_dependency_closure(["demo-app"], sysroot=sysroot)
                primary, all_files = arch_pkg.collect_package_files(["demo-app"], sysroot=sysroot)
            self.assertEqual(closure, ["demo-app", "demo-lib", "demo-base"])
            self.assertEqual(
                sorted(primary),
                ["/usr/bin/demo-app", "/usr/share/applications/demo-app.desktop"],
            )
            self.assertIn("/usr/lib/libdemo.so.1", all_files)
            self.assertIn("/usr/lib/libdemo.so", all_files)
            self.assertIn("/usr/share/demo/data.txt", all_files)
            self.assertNotIn("/etc/demo-secret.conf", all_files)
            discovered = arch_pkg.discover_desktop_app(primary, root=sysroot)
            self.assertEqual(
                discovered,
                arch_pkg.DesktopApp("Demo Mirror App", ["demo-app", arch_pkg.TARGET], ["text/plain"], "demo-app"),
            )

            # Corrupt a cached file and verify fetch_verified_package discards and re-fetches cleanly from file://.
            cached_app = cache / "demo-app-3.0-1-x86_64.pkg.tar.xz"
            self.assertTrue(cached_app.is_file())
            cached_app.write_bytes(b"corrupted-cache-bytes")
            sysroot2 = root / "sysroot2"
            mirror_sysroot.stage_sysroot(
                ["demo-app"],
                sysroot2,
                mirrors=[f"{mirror.as_uri()}/$repo/os/$arch"],
                cache_dir=cache,
            )
            self.assertEqual((sysroot2 / "usr/bin/demo-app").read_bytes(), app_bin.read_bytes())

    def test_zstd_packages_and_sync_db(self):
        if _compress_zstd_bytes(b"probe") is None:
            self.skipTest("zstd not available")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mirror = _build_fixture_mirror(root, use_zst=True)
            sysroot = root / "sysroot-zst"
            staged = mirror_sysroot.stage_sysroot(
                ["demo-app"],
                sysroot,
                mirrors=[f"{mirror.as_uri()}/$repo/os/$arch"],
            )
            self.assertEqual([p.name for p in staged], ["demo-app", "demo-lib", "demo-base"])
            self.assertEqual(
                (sysroot / "usr/share/demo/data.txt").read_text(encoding="utf-8"),
                "hello-from-mirror\n",
            )

    def test_corrupt_hash_missing_hash_and_malicious_archives_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mirror = _build_fixture_mirror(root, use_zst=False)
            app_file = mirror / "extra/os/x86_64/demo-app-3.0-1-x86_64.pkg.tar.xz"

            # 1. Tamper 1 byte in package archive after sync DB was generated -> SHA-256 mismatch fail-closed.
            orig = app_file.read_bytes()
            app_file.write_bytes(orig[:-1] + bytes([orig[-1] ^ 0xFF]))
            cache = root / "cache"
            with self.assertRaisesRegex(mirror_sysroot.MirrorSysrootError, "SHA-256 mismatch"):
                mirror_sysroot.stage_sysroot(
                    ["demo-app"],
                    root / "sysroot-bad-sha",
                    mirrors=[f"{mirror.as_uri()}/$repo/os/$arch"],
                    cache_dir=cache,
                )
            self.assertEqual(list(cache.glob("*.part")), [])
            self.assertFalse((root / "sysroot-bad-sha/usr/bin/demo-app").exists())
            app_file.write_bytes(orig)

            # 2. Missing SHA256SUM in sync DB -> fail-closed.
            bad_db = root / "bad-db/core/os/x86_64"
            bad_db.mkdir(parents=True)
            _write_pkg_archive(
                bad_db / "nosha-1.0-1-any.pkg.tar.xz",
                name="nosha",
                entries=[("usr/bin/nosha", b"ok", 0o755, "file")],
            )
            _write_sync_db(
                bad_db / "core.db",
                [{"file": bad_db / "nosha-1.0-1-any.pkg.tar.xz", "name": "nosha", "sha256": None}],
            )
            with self.assertRaisesRegex(mirror_sysroot.MirrorSysrootError, "SHA256SUM"):
                mirror_sysroot.stage_sysroot(
                    ["nosha"],
                    root / "sysroot-nosha",
                    mirrors=[f"{(root / 'bad-db').as_uri()}/$repo/os/$arch"],
                    repos=("core",),
                )

            # 3. Malicious archive entries (traversal, absolute path, symlink escape, FIFO).
            bad_cases = [
                ("traversal", [("../escape.txt", b"x", 0o644, "file")], "path traversal"),
                ("absolute", [("/etc/evil", b"x", 0o644, "file")], "absolute path"),
                (
                    "symlink-escape",
                    [("usr/evil", "/etc", 0o777, "sym"), ("usr/evil/pwn", b"x", 0o644, "file")],
                    "escapes sysroot",
                ),
                ("fifo", [("usr/bin/pipe", b"", 0o644, "fifo")], "special file"),
            ]
            for label, entries, pattern in bad_cases:
                pkg_path = root / f"{label}.pkg.tar.xz"
                _write_pkg_archive(pkg_path, name=label, entries=entries)
                pkg = mirror_sysroot.RepoPackage(
                    repo="core",
                    name=label,
                    version="1.0-1",
                    filename=pkg_path.name,
                    sha256=hashlib.sha256(pkg_path.read_bytes()).hexdigest(),
                    csize=pkg_path.stat().st_size,
                    isize=16,
                    arch="any",
                    depends=(),
                    provides=(),
                    pgpsig="",
                    raw_desc="",
                )
                with self.assertRaisesRegex(mirror_sysroot.MirrorSysrootError, pattern, msg=label):
                    mirror_sysroot.extract_package_to_sysroot(pkg_path, pkg, root / f"out-{label}")

    def test_pgp_signature_verification_when_gpg_available(self):
        if any(shutil.which(t) is None for t in ("gpg", "gpgconf")):
            self.skipTest("gpg not available")
        with tempfile.TemporaryDirectory(prefix="cranos-msig-") as tmp:
            base = Path(tmp)
            gpg_dir = base / "gnupg"
            gpg_dir.mkdir(mode=0o700)
            self.addCleanup(subprocess.run, ["gpgconf", "--homedir", str(gpg_dir), "--kill", "all"])

            def gpg(*args):
                return subprocess.run(
                    ["gpg", "--homedir", str(gpg_dir), "--batch", "--yes", "--quiet",
                     "--pinentry-mode", "loopback", "--passphrase", "", *args],
                    check=True, text=True, stdout=subprocess.PIPE,
                ).stdout

            gpg("--quick-gen-key", "trusted <trusted@example.org>", "ed25519", "sign", "never")
            fpr = re.search(r"^fpr:+([0-9A-F]+):", gpg("--with-colons", "--list-keys", "trusted@example.org"), re.M)[1]
            subprocess.run(
                ["gpg", "--homedir", str(gpg_dir), "--batch", "--import-ownertrust"],
                input=f"{fpr}:6:\n", text=True, check=True,
            )

            repo_dir = base / "mirror/core/os/x86_64"
            repo_dir.mkdir(parents=True)
            pkg_file = _write_pkg_archive(
                repo_dir / "signed-app-1.0-1-any.pkg.tar.xz",
                name="signed-app",
                entries=[("usr/bin/signed-app", b"#!/bin/sh\necho signed\n", 0o755, "file")],
            )
            gpg("--local-user", fpr, "--detach-sign", str(pkg_file))
            _write_sync_db(repo_dir / "core.db", [{"file": pkg_file, "name": "signed-app"}])

            # Valid signature passes.
            staged = mirror_sysroot.stage_sysroot(
                ["signed-app"],
                base / "sys-ok",
                mirrors=[f"{(base / 'mirror').as_uri()}/$repo/os/$arch"],
                repos=("core",),
                verify_sig=True,
                gpg_dir=gpg_dir,
            )
            self.assertEqual([p.name for p in staged], ["signed-app"])

            # Tampered signature fails closed.
            sig_file = repo_dir / "signed-app-1.0-1-any.pkg.tar.xz.sig"
            sig_bytes = sig_file.read_bytes()
            sig_file.write_bytes(sig_bytes[:-1] + bytes([sig_bytes[-1] ^ 0xFF]))
            with self.assertRaisesRegex(mirror_sysroot.MirrorSysrootError, "signature"):
                mirror_sysroot.stage_sysroot(
                    ["signed-app"],
                    base / "sys-badsig",
                    mirrors=[f"{(base / 'mirror').as_uri()}/$repo/os/$arch"],
                    repos=("core",),
                    verify_sig=True,
                    gpg_dir=gpg_dir,
                )

            # Missing detached signature fails closed.
            sig_file.unlink()
            with self.assertRaisesRegex(mirror_sysroot.MirrorSysrootError, "signature"):
                mirror_sysroot.stage_sysroot(
                    ["signed-app"],
                    base / "sys-nosig",
                    mirrors=[f"{(base / 'mirror').as_uri()}/$repo/os/$arch"],
                    repos=("core",),
                    verify_sig=True,
                    gpg_dir=gpg_dir,
                )

    def test_arch_pkg_end_to_end_mirror_mode_and_cli_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mirror = _build_fixture_mirror(root, use_zst=False)
            out_dir = root / "pkg-out"

            # CLI validation for both arch_pkg and build.py mirror/sysroot/test flags.
            with mock.patch.object(sys, "stderr", io.StringIO()):
                for bad in (
                    ["--pkg", "demo-app", "--out", str(out_dir), "--mirror", "https://example.org/$repo", "--sysroot", "/tmp"],
                    ["--pkg", "demo-app", "--out", str(out_dir), "--mirror", "https://example.org/$repo", "--from-host-for-tests"],
                    ["--pkg", "demo-app", "--out", str(out_dir), "--verify-sig"],
                    ["--pkg", "demo-app", "--out", str(out_dir), "--cache-dir", "/tmp/cache"],
                    ["--pkg", "demo-app", "--out", str(out_dir), "--mirrorlist", "/nonexistent/mirrorlist"],
                ):
                    with self.assertRaises(SystemExit, msg=f"arch_pkg accepted {bad}"):
                        arch_pkg.parse_args(bad)

                for bad in (
                    ["--out", str(out_dir), "--mirror", "https://example.org/$repo", "--sysroot", "/tmp"],
                    ["--out", str(out_dir), "--mirror", "https://example.org/$repo", "--from-host-for-tests"],
                    ["--out", str(out_dir), "--verify-sig"],
                    ["--out", str(out_dir), "--cache-dir", "/tmp/cache"],
                ):
                    with self.assertRaises(SystemExit, msg=f"build.py accepted {bad}"):
                        linux_build.parse_args(bad)

            # End-to-end arch_pkg.build_container via --mirror with ZERO pacman and ZERO host /usr reads!
            args = arch_pkg.parse_args([
                "--pkg", "demo-app",
                "--out", str(out_dir),
                "--mirror", f"{mirror.as_uri()}/$repo/os/$arch",
            ])
            captured_tree: dict[str, bytes] = {}

            def fake_mkfs(cmd, **kwargs):
                tree_dir = Path(cmd[cmd.index("-d") + 1])
                for p in tree_dir.rglob("*"):
                    if p.is_file() and not p.is_symlink():
                        captured_tree[str(p.relative_to(tree_dir))] = p.read_bytes()

            with (
                mock.patch.object(arch_pkg, "_run_pacman", side_effect=AssertionError("must not invoke host pacman")),
                mock.patch.object(linux_build.Image, "base", lambda self, _b: None),
                mock.patch.object(linux_build.Image, "open_links", lambda self, _b: None),
                mock.patch.object(linux_build.Image, "messages", lambda self, _b: None),
                mock.patch.object(linux_build.Image, "refresh_xkb_cache", lambda self, _b: None),
                mock.patch.object(arch_pkg, "finalize_runtime_caches", lambda _t, sysroot=None: None),
                mock.patch.object(arch_pkg.subprocess, "run", side_effect=fake_mkfs),
            ):
                disk, catalog = arch_pkg.build_container(args)

            self.assertEqual(disk, out_dir / "pkg_demo-app.img")
            self.assertEqual(catalog, "pkg_demo-app demo-app Demo Mirror App\n")
            self.assertIn("usr/bin/demo-app", captured_tree)
            self.assertIn("usr/lib/libdemo.so.1", captured_tree)
            self.assertIn("usr/share/demo/data.txt", captured_tree)
            self.assertNotIn("etc/demo-secret.conf", captured_tree)
            self.assertIn("exec /usr/bin/demo-app", captured_tree["apps/demo-app.sh"].decode("utf-8"))
            self.assertEqual(captured_tree["apps/demo-app.open"].decode("utf-8"), "text/plain\n")

    def test_build_image_strict_sysroot_isolation_and_package_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sysroot = root / "sysroot"
            tree = root / "tree"
            for rel, data, mode in (
                ("usr/bin/xcalc", b"#!/bin/sh\necho calc\n", 0o755),
                ("usr/share/X11/app-defaults/XCalc", b"XCalc*bg: white\n", 0o644),
                ("usr/share/X11/app-defaults/XCalc-color", b"XCalc*fg: black\n", 0o644),
                ("usr/share/fonts/75dpi/fonts.dir", b"0\n", 0o644),
                ("usr/share/fonts/misc/fonts.dir", b"0\n", 0o644),
            ):
                p = sysroot / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
                p.chmod(mode)

            img = linux_build.Image(tree, sysroot=sysroot, strict_sysroot=True)
            img.binary = lambda src, dst=None: img.put(src, dst)
            img.calculator()
            self.assertEqual((tree / "usr/bin/xcalc").read_bytes(), b"#!/bin/sh\necho calc\n")
            self.assertEqual((tree / "usr/share/X11/app-defaults/XCalc").read_text(encoding="utf-8"), "XCalc*bg: white\n")
            self.assertTrue((tree / "usr/share/fonts/75dpi/fonts.dir").is_file())
            self.assertTrue((tree / "usr/share/fonts/misc/fonts.dir").is_file())

            # Strict sysroot MUST refuse to fall back to host /usr/bin/sh when absent from sysroot!
            with self.assertRaises(FileNotFoundError):
                img._program("sh", required=True)
            with self.assertRaises(FileNotFoundError):
                img._source("/usr/bin/sh", required=True)

            # Verify mirror_packages_for_args maps flags cleanly.
            parsed, _ = linux_build.parse_args([
                "--out", str(root / "out"),
                "--no-chrome",
                "--wine", "6.18.65-1-lts",
                "--calculator",
                "--audio", "6.18.65-1-lts",
                "--mirror", "https://geo.mirror.pkgbuild.com/$repo/os/$arch",
            ])
            pkgs = linux_build.mirror_packages_for_args(parsed)
            self.assertIn("wine", pkgs)
            self.assertIn("xorg-xcalc", pkgs)
            self.assertIn("alsa-lib", pkgs)
            self.assertNotIn("google-chrome", pkgs)


if __name__ == "__main__":
    unittest.main()
