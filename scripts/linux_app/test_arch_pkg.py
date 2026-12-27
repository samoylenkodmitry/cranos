#!/usr/bin/env python3
"""Host-side integration tests for scripts/linux_app/arch_pkg.py."""
import ast
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import arch_pkg


def assert_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} from {fn.__name__}")


def test_desktop_discovery_and_exec_parsing():
    assert arch_pkg.parse_desktop_exec("/usr/bin/gimp-3.0 --no-splash %U") == [
        "/usr/bin/gimp-3.0",
        "--no-splash",
    ]
    assert arch_pkg.parse_desktop_exec("env 'FOO=a b' /usr/bin/app --file=%f --pct=%%100") == [
        "env",
        "FOO=a b",
        "/usr/bin/app",
        "--file=",
        "--pct=%100",
    ]
    assert_raises(ValueError, arch_pkg.parse_desktop_exec, "/usr/bin/app\nrm -rf /")
    assert_raises(ValueError, arch_pkg.parse_desktop_exec, "%U %F")
    target = arch_pkg.TARGET
    for command, argv in (
        ("mpv --idle -- %U", ["mpv", "--idle", "--", target]),
        ("app --file=%f --icon %i %U", ["app", "--file=" + target, "--icon"]),
        ("app 100%%f %f", ["app", "100%f", target]),
        ("app --new", ["app", "--new"]),
    ):
        assert arch_pkg.parse_desktop_exec(command, keep_target=True) == argv, command
    assert_raises(ValueError, arch_pkg.parse_desktop_exec, "%U app", keep_target=True)
    assert arch_pkg.parse_mime_types("Text/HTML; image/png;;image/png;bad;a/b c;../x/y;") == ["text/html", "image/png"]

    with tempfile.TemporaryDirectory() as tmp:
        fake_root = Path(tmp)
        apps = fake_root / "usr/share/applications"
        apps.mkdir(parents=True)
        (apps / "01-hidden.desktop").write_text(
            "[Desktop Entry]\nType=Application\nName=Hidden\nExec=/usr/bin/hidden\nNoDisplay=true\n",
            encoding="utf-8",
        )
        (apps / "02-term.desktop").write_text(
            "[Desktop Entry]\nType=Application\nName=TermTool\nExec=/usr/bin/htop\nTerminal=true\n",
            encoding="utf-8",
        )
        (apps / "03-gui.desktop").write_text(
            "[Desktop Entry]\n"
            "Type=Application\n"
            "Name[ru]=Калькулятор\n"
            "Name=Scientific   Calculator\n"
            "Exec=galculator %u --expr\n"
            "MimeType=text/x-sum;text/plain;\n"
            "Icon=org.example.sum\n"
            "[Desktop Action New]\n"
            "Name=WrongSection\n"
            "Icon=wrong\n"
            "Exec=/usr/bin/wrong\n",
            encoding="utf-8",
        )
        (fake_root / "usr/bin").mkdir(parents=True)
        (fake_root / "usr/bin/galculator").write_text("#!/bin/sh\n", encoding="utf-8")

        found = arch_pkg.discover_desktop_app(
            [
                "/usr/share/applications/01-hidden.desktop",
                "/usr/share/applications/02-term.desktop",
                "/usr/share/applications/03-gui.desktop",
            ],
            root=fake_root,
        )
        argv = ["galculator", arch_pkg.TARGET, "--expr"]
        types = ["text/x-sum", "text/plain"]
        assert found == ("Scientific Calculator", argv, types, "org.example.sum"), found
        assert arch_pkg.resolve_executable(found.argv, root=fake_root) == ["/usr/bin/galculator", *argv[1:]]

        # Office packages have a hidden entry for each kind of document.
        (apps / "04-sheet.desktop").write_text(
            "[Desktop Entry]\nType=Application\nName=Sheet\nExec=galculator --sheet %U\nNoDisplay=true\n"
            "MimeType=application/x-sheet;text/plain;\n",
            encoding="utf-8",
        )
        (apps / "05-other.desktop").write_text(
            "[Desktop Entry]\nType=Application\nName=Other\nExec=other %U\nMimeType=image/png;\n",
            encoding="utf-8",
        )
        found = arch_pkg.discover_desktop_app(
            [f"/usr/share/applications/{name}.desktop" for name in ("03-gui", "04-sheet", "05-other", "06-lost")],
            root=fake_root,
        )
        assert found.types == ["text/x-sum", "text/plain", "application/x-sheet"], found


def test_path_and_symlink_isolation():
    assert arch_pkg.is_allowed_package_path("/usr/bin/galculator")
    assert arch_pkg.is_allowed_package_path("/opt/my-aur-app/bin/run")
    assert arch_pkg.is_allowed_package_path("/usr/share/X11/locale/en_US.UTF-8/Compose")
    for blocked in (
        "/",
        "/usr/bin/",
        "/etc/shadow",
        "/home/user/.ssh/id_ed25519",
        "/root/.bashrc",
        "/var/lib/pacman/local",
        "/usr/share/man/man1/foo.1.gz",
        "/usr/share/locale/ru/LC_MESSAGES/foo.mo",
        "/usr/include/stdio.h",
        "/usr/bin/../../etc/passwd",
        "relative/path",
    ):
        assert not arch_pkg.is_allowed_package_path(blocked), f"should block {blocked}"

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "host"
        dst = Path(tmp) / "dst"
        (root / "usr/bin").mkdir(parents=True)
        (root / "usr/lib").mkdir(parents=True)
        (root / "etc").mkdir(parents=True)
        (root / "etc/secret").write_text("do-not-leak\n", encoding="utf-8")

        real_bin = root / "usr/bin/app"
        real_bin.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
        real_bin.chmod(0o755)

        safe_link = root / "usr/bin/app-alias"
        safe_link.symlink_to("app")

        direct_escape = root / "usr/lib/bad-abs"
        direct_escape.symlink_to("/etc/secret")

        rel_escape = root / "usr/lib/bad-rel"
        rel_escape.symlink_to("../../etc/secret")

        hop_a = root / "usr/lib/hop-a"
        hop_b = root / "usr/lib/hop-b"
        hop_b.symlink_to("/etc/secret")
        hop_a.symlink_to("hop-b")

        unreadable = root / "usr/lib/dbus-daemon-launch-helper"
        unreadable.write_bytes(b"root-helper")
        unreadable.chmod(0o000)

        try:
            assert arch_pkg.copy_package_file(real_bin, dst, "/usr/bin/app", host_root=root)
            assert arch_pkg.copy_package_file(safe_link, dst, "/usr/bin/app-alias", host_root=root)
            assert not arch_pkg.copy_package_file(direct_escape, dst, "/usr/lib/bad-abs", host_root=root)
            assert not arch_pkg.copy_package_file(rel_escape, dst, "/usr/lib/bad-rel", host_root=root)
            assert not arch_pkg.copy_package_file(hop_a, dst, "/usr/lib/hop-a", host_root=root)
            assert not arch_pkg.copy_package_file(unreadable, dst, "/usr/lib/dbus-daemon-launch-helper", host_root=root)
        finally:
            unreadable.chmod(0o644)

        assert (dst / "usr/bin/app").is_file()
        assert (dst / "usr/bin/app-alias").is_symlink()
        assert not (dst / "usr/lib/bad-abs").exists() and not (dst / "usr/lib/bad-abs").is_symlink()
        assert not (dst / "usr/lib/bad-rel").exists() and not (dst / "usr/lib/bad-rel").is_symlink()
        assert not (dst / "usr/lib/hop-a").exists() and not (dst / "usr/lib/hop-a").is_symlink()
        assert not (dst / "usr/lib/dbus-daemon-launch-helper").exists()


def test_pacman_closure_with_virtual_provides():
    fake_db = """\
Name            : aur-viewer
Provides        : None
Depends On      : gtk3>=3.24  libgl  sh  libfoo.so=1-64
                  systemd

Name            : gtk3
Provides        : None
Depends On      : libpng  filesystem

Name            : libglvnd
Provides        : libgl  libegl
Depends On      : glibc

Name            : bash
Provides        : sh
Depends On      : glibc

Name            : libpng
Provides        : None
Depends On      : None

Name            : glibc
Provides        : None
Depends On      : None

Name            : systemd
Provides        : None
Depends On      : glibc
"""
    fake_ql = {
        "aur-viewer": "aur-viewer /usr/bin/aur-viewer\naur-viewer /etc/aur-viewer.conf\n",
        "gtk3": "gtk3 /usr/lib/libgtk-3.so.0\ngtk3 /usr/share/locale/fr/gtk.mo\n",
        "libglvnd": "libglvnd /usr/lib/libGL.so.1\n",
        "bash": "bash /usr/bin/bash\n",
        "libpng": "libpng /usr/lib/libpng16.so.16\n",
        "glibc": "glibc /usr/lib/libc.so.6\n",
    }

    def fake_runner(cmd, **_kwargs):
        if cmd == ["pacman", "-Qi"]:
            return fake_db
        if cmd[:2] == ["pacman", "-Ql"]:
            return "".join(fake_ql[p] for p in cmd[2:])
        raise AssertionError(f"unexpected cmd: {cmd}")

    closure = arch_pkg.pacman_dependency_closure(["aur-viewer"], runner=fake_runner)
    assert closure == ["aur-viewer", "gtk3", "libglvnd", "bash", "libpng", "glibc"], closure
    primary, all_files = arch_pkg.collect_package_files(["aur-viewer"], runner=fake_runner)
    assert primary == ["/usr/bin/aur-viewer"], primary
    assert "/usr/lib/libGL.so.1" in all_files
    assert "/etc/aur-viewer.conf" not in all_files
    assert "/usr/share/locale/fr/gtk.mo" not in all_files
    assert_raises(RuntimeError, arch_pkg.pacman_dependency_closure, ["missing-pkg"], runner=fake_runner)


def test_catalog_merge_and_runtime_roundtrip():
    base = (
        "chrome chrome+web Google Chrome\n"
        "calc calc Calculator\n"
    )
    home_id = "0123456789abcdef0123456789abcdef"
    row_gimp = arch_pkg.format_catalog_entry(
        image="pkg_gimp",
        program="gimp",
        label="GNU Image Editor",
        render="venus",
        home=home_id,
        ram=2048,
        vcpus=4,
    )
    assert row_gimp == f"pkg_gimp gimp+ram=2048+vcpus=4+render=venus+home={home_id} GNU Image Editor\n"

    merged = arch_pkg.merge_catalog(base, row_gimp)
    assert len(merged.splitlines()) == 3
    # Reject duplicate target without --replace, allow with --replace.
    assert_raises(ValueError, arch_pkg.merge_catalog, merged, row_gimp, replace=False)
    row_gimp_updated = arch_pkg.format_catalog_entry(
        image="pkg_gimp",
        program="gimp",
        label="GIMP 3",
        render="venus",
        home=home_id,
        ram=4096,
        vcpus=4,
    )
    replaced = arch_pkg.merge_catalog(merged, row_gimp_updated, replace=True)
    assert "GIMP 3" in replaced and "GNU Image Editor" not in replaced and len(replaced.splitlines()) == 3

    # Reject duplicate label and conflicting home volume on a different app.
    dup_label = arch_pkg.format_catalog_entry(image="pkg_other", program="other", label="GIMP 3")
    assert_raises(ValueError, arch_pkg.merge_catalog, replaced, dup_label)
    dup_home = arch_pkg.format_catalog_entry(
        image="pkg_other", program="other", label="Other App", home=home_id
    )
    assert_raises(ValueError, arch_pkg.merge_catalog, replaced, dup_home)

    # The line before a row is a part of it. Without the line the application loses its saved home.
    group = "pkg_a one+share=work+home=dir:/vol0/homes/a One\n#group-home\npkg_a two+share=work Two\n"
    assert arch_pkg.merge_catalog("# a comment\n" + group, row_gimp) == group + row_gimp

    # The choice of the person about the memory of a container survives another install and a new build.
    switched = group.replace("#group-home\n", "#keep-memory=off\n#group-home\n")
    assert arch_pkg.merge_catalog(switched, row_gimp) == switched + row_gimp
    off = "#keep-memory=off\n"
    rebuilt = arch_pkg.merge_catalog(off + row_gimp + group, row_gimp_updated, replace=True)
    assert rebuilt.startswith(off) and "GIMP 3" in rebuilt.splitlines()[1] and rebuilt.endswith(group)

    # Fill up to MAX_CATALOG_ENTRIES (32) and verify 33rd fails + cranos-runtime parses all 32.
    cat = replaced
    for idx in range(4, 33):
        row = arch_pkg.format_catalog_entry(
            image=f"pkg_app{idx}",
            program=f"app{idx}",
            label=f"Arch App {idx}",
        )
        cat = arch_pkg.merge_catalog(cat, row)
    assert len(cat.splitlines()) == 32
    extra = arch_pkg.format_catalog_entry(image="pkg_app33", program="app33", label="Arch App 33")
    assert_raises(ValueError, arch_pkg.merge_catalog, cat, extra)

    script = arch_pkg.render_app_script(["/usr/bin/my app", "--flag", "a'b"])
    assert script == (
        "#!/bin/bash\n"
        "set -euo pipefail\n"
        "if [[ -n ${CRANOS_OPEN_FILE:-} && -r $CRANOS_OPEN_FILE ]]; then\n"
        "    exec '/usr/bin/my app' --flag 'a'\"'\"'b' \"$CRANOS_OPEN_FILE\"\n"
        "fi\n"
        "exec '/usr/bin/my app' --flag 'a'\"'\"'b'\n"
    ), script

    # Verify cranos-runtime's Rust parser accepts the exact 32-entry generated catalog.
    res = subprocess.run(
        ["cargo", "+nightly", "run", "--quiet", "-p", "cranos-runtime", "--example", "linux_catalog"],
        input=cat,
        text=True,
        capture_output=True,
        cwd=ROOT,
        check=True,
    )
    scripts = [s for s in res.stdout.split("#!/usr/bin/bash\n") if s]
    assert len(scripts) == 32, f"expected 32 scripts, got {len(scripts)}"
    assert "export CRANOS_HOME=1\nexport CRANOS_VENUS=1\n" in scripts[2], scripts[2]
    assert "exec bash /mnt/launch.sh gimp\n" in scripts[2], scripts[2]
    assert "exec bash /mnt/launch.sh app32\n" in scripts[31], scripts[31]


def test_merge_catalog_hardening_and_cli_validation():
    home_id = "0123456789abcdef0123456789abcdef"
    other_home = "fedcba9876543210fedcba9876543210"

    # 1. Extra spaces between image and spec mirror cranos-runtime's trim_start parsing.
    assert_raises(ValueError, arch_pkg.merge_catalog, "music    play Music\n", "music play Again\n")
    replaced_ws = arch_pkg.merge_catalog("music    play Music\n", "music play Again\n", replace=True)
    assert replaced_ws == "music play Again\n", replaced_ws

    # 2. vrbus is part of target identity (cannot silently match a non-vrbus row).
    vr_existing = f"vrimg steam+web+render=venus+nvenc+vrbus+home={home_id} Steam VR Bus\n"
    vr_legacy = f"vrimg steam+web+render=venus Steam Legacy\n"
    assert_raises(ValueError, arch_pkg.merge_catalog, vr_existing, vr_legacy, replace=True)

    # 3. Replacing a saved-home entry without --home preserves the existing saved home;
    #    explicit --home updates it and clear_home=True explicitly removes it.
    saved_existing = f"music play+home={home_id} Music\n"
    preserved = arch_pkg.merge_catalog(saved_existing, "music play+ram=2048 Music 2\n", replace=True)
    assert preserved == f"music play+ram=2048+home={home_id} Music 2\n", preserved
    updated_home = arch_pkg.merge_catalog(
        saved_existing, f"music play+home={other_home} Music 2\n", replace=True
    )
    assert updated_home == f"music play+home={other_home} Music 2\n", updated_home
    cleared = arch_pkg.merge_catalog(saved_existing, "music play Music Temp\n", replace=True, clear_home=True)
    assert cleared == "music play Music Temp\n", cleared
    assert_raises(
        ValueError,
        arch_pkg.merge_catalog,
        saved_existing,
        f"music play+home={other_home} Music Bad\n",
        replace=True,
        clear_home=True,
    )

    # 4. Standalone image reuse across different programs or sibling variants is refused.
    assert_raises(ValueError, arch_pkg.merge_catalog, "media play Play\n", "media rip Rip\n")
    assert_raises(ValueError, arch_pkg.merge_catalog, "media play Play\n", "media rip Rip\n", replace=True)
    assert_raises(
        ValueError,
        arch_pkg.merge_catalog,
        "media play+render=venus Play GPU\n",
        "media play Play CPU\n",
        replace=True,
    )

    # 5. Missing --merge-catalog fails closed in CLI parsing, and --clear-home requires --replace.
    for bad_args in (
        ["--pkg", "audacious", "--out", "/tmp/unused-out", "--merge-catalog", "/nonexistent/LINUX.CFG"],
        ["--pkg", "audacious", "--out", "/tmp/unused-out", "--clear-home"],
        ["--pkg", "audacious", "--out", "/tmp/unused-out", "--replace", "--clear-home", "--home", home_id],
    ):
        assert_raises(SystemExit, arch_pkg.parse_args, bad_args)

    # 6. --vfs-ro opt-in emits +vfs=ro in LINUX.CFG and parses cleanly.
    vfs_row = arch_pkg.format_catalog_entry(
        image="pkg_ranger",
        program="ranger",
        label="Ranger",
        vfs_ro=True,
    )
    assert vfs_row == "pkg_ranger ranger+vfs=ro Ranger\n", vfs_row
    parsed_vfs = arch_pkg.parse_args(["--pkg", "ranger", "--out", "/tmp/unused-out", "--vfs-ro", "6.12.0-lts"])
    assert parsed_vfs.vfs_ro == "6.12.0-lts"


def test_audio_shared_group_and_terminal_wrapper():
    # 1. Terminal=true .desktop (such as ranger) is skipped without --terminal-emu, wrapped with it.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        desktop_dir = root / "usr/share/applications"
        desktop_dir.mkdir(parents=True)
        (desktop_dir / "ranger.desktop").write_text(
            "[Desktop Entry]\nType=Application\nName=Ranger\nExec=ranger %F\nTerminal=true\n",
            encoding="utf-8",
        )
        assert arch_pkg.discover_desktop_app(["/usr/share/applications/ranger.desktop"], root=root) is None
        wrapped = arch_pkg.discover_desktop_app(
            ["/usr/share/applications/ranger.desktop"],
            root=root,
            terminal_argv=["/usr/bin/xterm", "-e"],
        )
        assert wrapped == ("Ranger", ["/usr/bin/xterm", "-e", "ranger", arch_pkg.TARGET], [], ""), wrapped

    # 2. Shared member specs parse cleanly and reject malformed/reserved specs.
    assert arch_pkg.parse_shared_member("browser=/usr/bin/firefox --new-window") == (
        "browser",
        ["/usr/bin/firefox", "--new-window"],
        False,
    )
    assert arch_pkg.parse_shared_member("ranger:x11=/usr/bin/xterm -e ranger") == (
        "ranger",
        ["/usr/bin/xterm", "-e", "ranger"],
        True,
    )
    for bad in ("shared=/usr/bin/foo", "noequals", "bad name=/bin/true", "a="):
        assert_raises(ValueError, arch_pkg.parse_shared_member, bad)

    # 3. CLI rejects single --member, duplicate member names, and --member + --exec.
    for bad_args in (
        ["--pkg", "ranger", "--out", "/tmp/unused", "--member", "fm=/usr/bin/xterm -e ranger"],
        [
            "--pkg", "ranger", "--out", "/tmp/unused",
            "--member", "a=/usr/bin/true", "--member", "a=/usr/bin/false",
        ],
        [
            "--pkg", "ranger", "--out", "/tmp/unused",
            "--member", "a=/usr/bin/true", "--member", "b=/usr/bin/false", "--exec", "/usr/bin/true",
        ],
    ):
        assert_raises(SystemExit, arch_pkg.parse_args, bad_args)

    # 4. Shared + audio + web catalog entry parses cleanly in cranos-runtime's Rust parser.
    row = arch_pkg.format_catalog_entry(
        image="pkg_suite",
        program="shared",
        label="Ranger + Audio Suite",
        web=True,
        audio=True,
        render="venus",
        ram=2048,
        vcpus=2,
    )
    assert row == "pkg_suite shared+web+audio+ram=2048+vcpus=2+render=venus Ranger + Audio Suite\n", row
    res = subprocess.run(
        ["cargo", "+nightly", "run", "--quiet", "-p", "cranos-runtime", "--example", "linux_catalog"],
        input=row,
        text=True,
        capture_output=True,
        cwd=ROOT,
        check=True,
    )
    assert "export CRANOS_WEB=1\n" in res.stdout, res.stdout
    assert "export CRANOS_AUDIO=1\n" in res.stdout, res.stdout
    assert "export CRANOS_VENUS=1\n" in res.stdout, res.stdout
    assert "exec bash /mnt/launch.sh shared\n" in res.stdout, res.stdout


def test_builtin_kernel_module_is_skipped_cleanly():
    import build as linux_build

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        img = linux_build.Image(root)
        orig_check_output = linux_build.subprocess.check_output

        def fake_check_output(cmd, **kwargs):
            assert cmd[:4] == ["modinfo", "-k", "6.18.65-1-lts", "-F"], cmd
            if cmd[-1] == "fuse":
                return "(builtin)\n"
            raise AssertionError(f"unexpected module query: {cmd}")

        linux_build.subprocess.check_output = fake_check_output
        try:
            img.module("6.18.65-1-lts", "fuse")
        finally:
            linux_build.subprocess.check_output = orig_check_output
        assert not (root / "fuse.ko").exists(), "builtin module must not emit fuse.ko"


def test_keepassxc_native_messaging_manifest():
    import json

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        arch_pkg.install_keepassxc_native_messaging(root)
        for rel in (
            "etc/opt/chrome/native-messaging-hosts/org.keepassxc.keepassxc_browser.json",
            "etc/chromium/native-messaging-hosts/org.keepassxc.keepassxc_browser.json",
        ):
            data = json.loads((root / rel).read_text(encoding="utf-8"))
            assert data["name"] == "org.keepassxc.keepassxc_browser", data
            assert data["path"] == "/usr/bin/keepassxc-proxy", data
            assert "chrome-extension://oboonakemofpalcgghocfoadofidjkkk/" in data["allowed_origins"]


def test_finalize_runtime_caches_copies_gschemas_and_pixbuf_cache():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sysroot = root / "sysroot"
        tree = root / "tree"
        (sysroot / "usr/share/glib-2.0/schemas").mkdir(parents=True)
        (sysroot / "usr/share/glib-2.0/schemas/gschemas.compiled").write_bytes(b"GVDB-TEST")
        (sysroot / "usr/lib/gdk-pixbuf-2.0/2.10.0").mkdir(parents=True)
        (sysroot / "usr/lib/gdk-pixbuf-2.0/2.10.0/loaders.cache").write_text("# cache\n", encoding="utf-8")

        (tree / "usr/share/glib-2.0/schemas").mkdir(parents=True)
        (tree / "usr/share/glib-2.0/schemas/org.example.gschema.xml").write_text(
            "<schemalist/>", encoding="utf-8"
        )
        (tree / "usr/lib/gdk-pixbuf-2.0/2.10.0/loaders").mkdir(parents=True)

        orig_which = arch_pkg.shutil.which
        arch_pkg.shutil.which = lambda _name: None
        try:
            arch_pkg.finalize_runtime_caches(tree, sysroot=sysroot)
        finally:
            arch_pkg.shutil.which = orig_which

        assert (tree / "usr/share/glib-2.0/schemas/gschemas.compiled").read_bytes() == b"GVDB-TEST"
        assert (tree / "usr/lib/gdk-pixbuf-2.0/2.10.0/loaders.cache").read_text(encoding="utf-8") == "# cache\n"


def test_an_image_brings_the_caches_that_a_program_reads_at_its_start():
    # The tools write what they got, so the test sees the folder and the times of the fonts.
    font_tool = """#!/bin/sh
[ "$1 $2" = "-f --sysroot" ] || exit 9
umask 077
echo fonts >"$3/usr/lib/fontconfig/cache/one"
exit $FONT_STATUS
"""
    icon_tool = """#!/bin/sh
[ "$1 $2 $3" = "-q -t -f" ] || exit 9
umask 077
case $4 in */broken) exit 1 ;; esac
echo icons >"$4/icon-theme.cache"
"""
    for status in ("0", "1"):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree, tools = root / "tree", {}
            for name, text in (("fc-cache", font_tool), ("gtk-update-icon-cache", icon_tool)):
                tools[name] = root / name
                tools[name].write_text(text.replace("$FONT_STATUS", status), encoding="utf-8")
                tools[name].chmod(0o755)
            for folder in ("usr/share/fonts/TTF", "usr/share/icons/Own", "usr/share/icons/broken",
                           "usr/share/icons/no-theme", "etc/fonts"):
                (tree / folder).mkdir(parents=True)
            for theme in ("Own", "broken"):
                (tree / f"usr/share/icons/{theme}/index.theme").touch()
            (tree / "etc/fonts/fonts.conf").touch()
            os.utime(tree / "usr/share/fonts/TTF", ns=(5, 1_700_000_000_123_456_789))
            orig_which = arch_pkg.shutil.which
            arch_pkg.shutil.which = lambda name: str(tools[name]) if name in tools else None
            try:
                arch_pkg.look_caches(tree, root / "no-packages")
                # An image without fonts needs no cache.
                arch_pkg.look_caches(root / "empty", root / "no-packages")
            finally:
                arch_pkg.shutil.which = orig_which
            assert (tree / "usr/share/fonts/TTF").stat().st_mtime_ns == 1_700_000_000_000_000_000
            for path, mode in (("usr/lib/fontconfig/cache", 0o755), ("usr/lib/fontconfig/cache/one", 0o644),
                               ("usr/share/icons/Own/icon-theme.cache", 0o644)):
                assert (tree / path).stat().st_mode & 0o777 == mode, path
            assert len(list(tree.rglob("icon-theme.cache"))) == 1
            assert not (root / "empty").exists()


def test_a_cache_comes_from_the_tool_of_the_packages():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        loader = root / "usr/lib/ld-linux-x86-64.so.2"
        for path in (root / "usr/bin/fc-cache", loader):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        own = [str(loader), "--library-path", str(root / "usr/lib"), str(root / "usr/bin/fc-cache")]
        assert arch_pkg.package_tool(root, "fc-cache") == own
        assert arch_pkg.package_tool(root, "no-such-tool-of-cranos") is None
        assert arch_pkg.package_tool(Path("/"), "sh") == [shutil.which("sh")]


def test_a_program_draws_no_window_buttons_until_the_user_chooses():
    schema = "org.gnome.desktop.wm.preferences"

    def finish(folder, files, tool):
        tree, sysroot = folder / "tree", folder / "sysroot"
        schemas = tree / "usr/share/glib-2.0/schemas"
        for path in (schemas, sysroot):
            path.mkdir(parents=True)
        for name in files:
            (schemas / f"{name}.gschema.xml").write_text(
                f'''<schemalist><schema id="{name}" path="/{name.replace(".", "/")}/">
                <key name="button-layout" type="s"><default>'appmenu:close'</default></key>
                <key name="theme" type="s"><default>'Adwaita'</default></key>
                </schema></schemalist>''', encoding="utf-8")
        orig_which, umask = arch_pkg.shutil.which, os.umask(0o077)
        arch_pkg.shutil.which = lambda name: tool if name == "glib-compile-schemas" else None
        try:
            arch_pkg.finalize_runtime_caches(tree, sysroot=sysroot)
        finally:
            arch_pkg.shutil.which = orig_which
            os.umask(umask)
        return schemas

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fake = root / "compile"
        fake.write_text('#!/bin/sh\ncat "$1"/* > "$1/gschemas.compiled"\n', encoding="utf-8")
        fake.chmod(0o755)
        compiled = finish(root / "gtk", [schema], str(fake)) / "gschemas.compiled"
        assert "\nbutton-layout=':appmenu'\n" in compiled.read_text(encoding="utf-8")
        assert compiled.stat().st_mode & 0o777 == 0o644
        settings = root / "gtk/tree/etc/gtk-4.0/settings.ini"
        assert not settings.exists()
        (root / "gtk/tree/usr/lib").mkdir()
        (root / "gtk/tree/usr/lib/libgtk-4.so.1").touch()
        arch_pkg.linux_build.Image(root / "gtk/tree").window_buttons()
        assert settings.read_text(encoding="utf-8").splitlines()[1] == "gtk-decoration-layout=:"
        assert settings.stat().st_mode & 0o777 == 0o644
        # An image without the GNOME schemas has no program that reads the key.
        assert not list(finish(root / "other", ["org.example"], str(fake)).glob("*.override"))
        # A failed compiler must not stop the build of an image.
        assert not (finish(root / "broken", [schema], shutil.which("false")) / "gschemas.compiled").exists()

        compiler, reader = shutil.which("glib-compile-schemas"), shutil.which("gsettings")
        if not (compiler and reader):
            print("SKIP the real GSettings tools are not installed")
            return
        schemas = finish(root / "real", [schema], compiler)
        config = root / "home"

        def get(key):
            env = {"GSETTINGS_SCHEMA_DIR": str(schemas), "GSETTINGS_BACKEND": "keyfile",
                   "XDG_CONFIG_HOME": str(config), "HOME": str(root)}
            return subprocess.check_output([reader, "get", schema, key], env=env, text=True).strip()

        assert get("button-layout") == "':appmenu'"
        assert get("theme") == "'Adwaita'"
        own = config / "glib-2.0/settings/keyfile"
        own.parent.mkdir(parents=True, exist_ok=True)
        own.write_text("[org/gnome/desktop/wm/preferences]\nbutton-layout=':close'\n", encoding="utf-8")
        assert get("button-layout") == "':close'"


def test_the_guest_tools_hold_the_default_for_the_window_buttons():
    import guest_tools

    data = guest_tools.TITLE_BARS["cranos/window/dconf"]
    assert len(data) % 8 == 3 and data.endswith(b":appmenu\0\0s")
    themes = (guest_tools.LOOKS["look-1"], b"Adwaita-dark\0\0s"), (guest_tools.LOOKS["look-2"], b"Adwaita\0\0s")
    assert all(look.endswith(end) and len(look) < 4096 for look, end in themes)
    reader = shutil.which("dconf")
    if not reader:
        print("SKIP dconf is not installed")
        return
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "database").write_bytes(data)
        (root / "profile").write_text(f"user-db:user\nfile-db:{root}/database\n", encoding="utf-8")
        env = {"DCONF_PROFILE": str(root / "profile"), "XDG_CONFIG_HOME": str(root), "HOME": str(root)}
        key = "/org/gnome/desktop/wm/preferences/button-layout"
        assert subprocess.check_output([reader, "read", key], env=env, text=True).strip() == "':appmenu'"


def test_finalize_runtime_caches_builds_the_mime_cache_from_every_package():
    def run(tool):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree, sysroot = root / "tree", root / "sysroot"
            packages = tree / "usr/share/mime/packages"
            packages.mkdir(parents=True)
            # The second app of a shared image brings its own type.
            (packages / "freedesktop.org.xml").write_text("image/png\n", encoding="utf-8")
            (packages / "second-app.xml").write_text("application/x-second\n", encoding="utf-8")
            # The builder host does not know the second app. Its cache must never reach the image.
            (sysroot / "usr/share/mime").mkdir(parents=True)
            (sysroot / "usr/share/mime/mime.cache").write_bytes(b"HOST")
            script = root / "update-mime-database"
            script.write_text(f"#!/bin/sh\n{tool}\n", encoding="utf-8")
            script.chmod(0o755)
            orig_which = arch_pkg.shutil.which
            arch_pkg.shutil.which = lambda name: (
                str(script) if tool and name == "update-mime-database" else None
            )
            try:
                arch_pkg.finalize_runtime_caches(tree, sysroot=sysroot)
            finally:
                arch_pkg.shutil.which = orig_which
            return (tree / "usr/share/mime/mime.cache").read_text(encoding="utf-8")

    assert run('cat "$1"/packages/*.xml > "$1/mime.cache"') == "image/png\napplication/x-second\n"
    for broken in ("", "exit 0", ': > "$1/mime.cache"', 'echo partial > "$1/mime.cache"; exit 1'):
        try:
            run(broken)
        except SystemExit as exc:
            assert "update-mime-database" in str(exc)
        else:
            raise AssertionError(f"accepted a broken MIME cache from {broken!r}")


def test_start_script_puts_the_file_at_its_place():
    target = arch_pkg.TARGET
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        document = root / "it's $(a) \"file\".txt"
        document.write_text("x")
        link = "https://example.org/?a=1&b=$(c)"
        show = ["/bin/sh", "-c", 'printf "<%s>" "$@"', "show"]

        def run(argv, **env):
            script = arch_pkg.render_app_script([*show, *argv])
            return subprocess.run(["bash", "-c", script], env={"PATH": "/usr/bin:/bin", **env},
                                  text=True, capture_output=True, check=True).stdout

        opened = {"CRANOS_OPEN_FILE": str(document)}
        for argv, plain, with_file, with_link in (
            (["--new", target, "--end"], "<--new><--end>", f"<--new><{document}><--end>", f"<--new><{link}><--end>"),
            (["--file=" + target], "<>", f"<--file={document}>", f"<--file={link}>"),
            # A program without a field code gets a file at the end, as before. It gets no link.
            (["--old"], "<--old>", f"<--old><{document}>", "<--old>"),
        ):
            assert run(argv) == plain, argv
            assert run(argv, **opened) == with_file, argv
            assert run(argv, CRANOS_OPEN_URL=link) == with_link, argv
            assert run(argv, CRANOS_OPEN_FILE=str(root / "lost")) == plain, argv


def test_every_package_of_a_container_starts_its_own_application():
    desktop = {"shop": "Shop", "editor": "Editor", "words": None}
    opens = {"shop": [], "editor": [arch_pkg.TARGET]}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "usr/bin").mkdir(parents=True)
        for name in ("shop", "editor"):
            (root / "usr/bin" / name).write_text("")
        saved = arch_pkg.collect_package_files, arch_pkg.discover_desktop_app
        arch_pkg.collect_package_files = lambda names, **_: (names, names)
        arch_pkg.discover_desktop_app = lambda files, **_: (
            desktop[files[0]] and arch_pkg.DesktopApp(
                desktop[files[0]], [f"/usr/bin/{files[0]}", *opens[files[0]]], ["text/plain"], f"{files[0]}-icon"))
        run = lambda listed: arch_pkg.package_members(listed, sysroot=root, terminal_argv=None, x11=False)
        try:
            members, packages, label = run({
                "shop": ("official", "old-name"), "words": ("official", ""), "editor": ("aur", "")})
            # The desktop entry of the shop takes no file.
            editor = ["/usr/bin/editor", arch_pkg.TARGET]
            assert members == [("old-name", ["/usr/bin/shop"], False, None, "shop-icon"),
                               ("editor", editor, False, ["text/plain"], "editor-icon")], members
            assert packages == {"shop": ("official", "old-name"), "words": ("official", ""),
                                "editor": ("aur", "editor")}, packages
            assert label == "Editor"
            # The last package decides about the catalog entry.
            assert run({"shop": ("official", "shop"), "words": ("official", "")})[2] == ""
            for listed in ({"words": ("official", "")}, {"shop": ("official", ""), "words": ("official", "words")},
                           {"shop": ("official", "editor"), "editor": ("official", "")}):
                try:
                    run(listed)
                except SystemExit:
                    continue
                raise AssertionError(f"accepted {listed}")
        finally:
            arch_pkg.collect_package_files, arch_pkg.discover_desktop_app = saved


def test_a_click_on_a_link_goes_to_the_desktop():
    import build as linux_build

    with tempfile.TemporaryDirectory() as tmp:
        tree, prebuilt = Path(tmp) / "tree", Path(tmp) / "prebuilt"
        (tree / "usr/bin").mkdir(parents=True)
        prebuilt.mkdir()
        img = linux_build.Image(tree, prebuilt_dir=prebuilt)
        img.binary = lambda src, dst: img.put(src, dst)
        (tree / "usr/bin/xdg-open").write_text("package")
        # An older builder has no helper. The script of the package stays.
        img.open_links(Path(tmp))
        assert (tree / "usr/bin/xdg-open").read_text() == "package"
        assert not (tree / "etc/xdg").exists()

        (prebuilt / "xdg_open").write_text("helper")
        img.open_links(Path(tmp))
        assert (tree / "usr/bin/xdg-open").read_text() == "helper"
        assert (tree / "usr/bin/xdg-open.package").read_text() == "package"
        listed = (tree / "etc/xdg/mimeapps.list").read_text()
        entry = arch_pkg.parse_desktop_entry(
            (tree / "usr/share/applications/cranos-open.desktop").read_text(), allow_hidden=True)
        for kind in ("http", "https", "mailto"):
            assert f"x-scheme-handler/{kind}=cranos-open.desktop\n" in listed
            assert f"x-scheme-handler/{kind}" in arch_pkg.parse_mime_types(entry["MimeType"])
        # The entry must not become an application of the container.
        assert arch_pkg.discover_desktop_app(["/usr/share/applications/cranos-open.desktop"], root=tree) is None


def test_messages_go_to_the_desktop():
    import build as linux_build

    service = "cranos/bus/org.freedesktop.Notifications.service"
    with tempfile.TemporaryDirectory() as tmp:
        tree, prebuilt = Path(tmp) / "tree", Path(tmp) / "prebuilt"
        tree.mkdir()
        prebuilt.mkdir()
        img = linux_build.Image(tree, prebuilt_dir=prebuilt)
        copied = []
        img.binary = lambda src, dst=None: copied.append(dst or str(src))
        with mock.patch.object(Path, "is_file", return_value=False):
            img.messages(Path(tmp))
        # An older builder has no helper. Its images have no bus, as before.
        img.messages(Path(tmp))
        assert copied == [] and not (tree / service).exists()

        (prebuilt / "cranos_notify").write_text("helper")
        is_file = Path.is_file
        with mock.patch.object(Path, "is_file", lambda p: str(p) == "/usr/bin/dbus-daemon" or is_file(p)):
            img.messages(Path(tmp))
        assert copied == ["/usr/bin/dbus-daemon", "cranos_notify"]
        assert "Exec=/mnt/cranos_notify\n" in (tree / service).read_text()
        conf = (tree / "cranos/bus.conf").read_text()
        # A package with its own message service must not take the messages.
        assert conf.index("<servicedir>/mnt/cranos/bus<") < conf.index("<standard_session_servicedirs/>")


def test_the_builder_has_all_files_of_an_install():
    """An install in CranOS runs these scripts in the builder, which has no other files of this folder."""
    import build_pkgbuilder

    def tree(name):
        return ast.parse((HERE / name).read_text(encoding="utf-8"))

    def calls(node, method):
        return [c for c in ast.walk(node) if isinstance(c, ast.Call) and ast.unparse(c.func).endswith("." + method)]

    def copied(node):
        """The names in `put(HERE / name)`. The names can come from a loop."""
        loops = {ast.unparse(loop.target): loop.iter for loop in ast.walk(node) if isinstance(loop, ast.For)}
        for source in (call.args[0] for call in calls(node, "put")):
            if isinstance(source, ast.BinOp) and ast.unparse(source.left) == "HERE":
                names = loops.get(ast.unparse(source.right), source.right)
                yield from [names.value] if isinstance(names, ast.Constant) else ast.literal_eval(names)

    def imported(nodes):
        for node in nodes:
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [getattr(node, "module", None)]
            yield from (f"{name}.py" for name in names if name and (HERE / f"{name}.py").is_file())

    methods = {node.name: node for node in ast.walk(tree("build.py")) if isinstance(node, ast.FunctionDef)}
    used, left = {}, [tree("arch_pkg.py")]
    while left:
        node = left.pop()
        for name in methods.keys() - used.keys():
            if calls(node, name):
                used[name] = methods[name]
                left.append(methods[name])
    needed = {"arch_pkg.py", "aur.py", "image_packages.py"}  # pkgbuilder.sh starts them.
    for node in used.values():
        needed |= {*copied(node), *imported(ast.walk(node))}
    for script in build_pkgbuilder.SCRIPTS:
        if script.endswith(".py"):
            needed |= {*imported(tree(script).body)}
    assert {"launch.sh", "bus.conf", "build.py"} <= needed, needed
    # The builder is a guest too, so `base` gives it the scripts of a guest.
    there = {*build_pkgbuilder.SCRIPTS, "launch.sh", "session.sh", "open_again.sh"}
    assert needed <= there, f"the builder has no {sorted(needed - there)}"

    # The builder has no compiler, so it needs each helper as a finished program.
    helpers = {call.args[0].value for node in used.values() for call in calls(node, "_prebuilt")
               if isinstance(call.args[0], ast.Constant)}
    source = tree("build_pkgbuilder.py")
    made = {node.right.value for node in ast.walk(source)
            if isinstance(node, ast.BinOp) and ast.unparse(node.left) == "prebuilt"}
    made |= {"cranos_notify"} if calls(source, "build_notify") else set()
    assert {"x11", "cranos_notify"} <= helpers <= made, f"the builder has no {sorted(helpers - made)}"


def test_image_base_installs_executable_cranos_zygote_from_prebuilt():
    import os
    import shutil
    import build as linux_build

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tree = root / "tree"
        prebuilt = root / "prebuilt"
        build_dir = root / "build"
        prebuilt.mkdir()
        build_dir.mkdir()
        for helper in ("x11", "cranos_snap_wait", "cranos_zygote"):
            p = prebuilt / helper
            p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            p.chmod(0o755)

        def run_base(prebuilt_dir: Path, tree_dir: Path):
            img = linux_build.Image(tree_dir, prebuilt_dir=prebuilt_dir)
            recorded: list[tuple[Path, str | None]] = []
            written: dict[str, str] = {}

            def fake_binary(src, dest=None):
                src_p = Path(src)
                recorded.append((src_p, dest))
                if dest in ("x11", "cranos_snap_wait", "cranos_init", "cranos_zygote"):
                    dst = tree_dir / dest
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_p, dst)

            def fake_put(src, dest=None):
                dst = tree_dir / str(dest or src).lstrip("/")
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.touch()

            img.binary = fake_binary
            img.put = fake_put
            img.directory = lambda *_a, **_kw: None
            img.write = lambda name, data: written.__setitem__(name, data)
            img.base(build_dir)
            assert all(os.access(tree_dir / name, os.X_OK) for name in ("session.sh", "open_again.sh"))
            return [dest for _, dest in recorded if dest is not None], written

        # 1. Older prebuilt dir without cranos_init succeeds and omits etc/cran-init-v1.
        dests, written = run_base(prebuilt, tree)
        for helper in ("x11", "cranos_snap_wait", "cranos_zygote"):
            assert helper in dests, f"missing {helper} in Image.base destinations: {dests}"
            out_file = tree / helper
            assert out_file.is_file() and os.access(out_file, os.X_OK), f"{out_file} must be executable"
        assert "cranos_init" not in dests and "etc/cran-init-v1" not in written, (dests, written)

        # 2. Prebuilt cranos_init without marker omits etc/cran-init-v1; with marker writes it.
        init_bin = prebuilt / "cranos_init"
        init_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        init_bin.chmod(0o755)
        tree_nomarker = root / "tree_nomarker"
        dests2, written2 = run_base(prebuilt, tree_nomarker)
        assert "cranos_init" in dests2 and "etc/cran-init-v1" not in written2, (dests2, written2)

        init_bin.write_text("#!/bin/sh\n# cran-init-v1\nexit 0\n", encoding="utf-8")
        tree_marked = root / "tree_marked"
        dests3, written3 = run_base(prebuilt, tree_marked)
        assert "cranos_init" in dests3 and written3.get("etc/cran-init-v1") == "1\n", (dests3, written3)
        assert os.access(tree_marked / "cranos_init", os.X_OK)


def test_xkbcomp_cache_two_stage_build_and_old_prebuilt_fallback():
    import shutil
    import build as linux_build

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        stage0_bin = root / "stage0_bin"
        stage0_bin.mkdir()
        real_log = root / "real_calls.log"
        # Fake real compiler: writes XKM payload derived from the -R <xkb_dir>/version.txt.
        real_compiler = stage0_bin / "xkbcomp"
        real_compiler.write_text(
            f"#!{sys.executable}\n"
            "import sys\nfrom pathlib import Path\n"
            f"log = Path({str(real_log)!r})\n"
            "rdir = next(a[2:] for a in sys.argv[1:] if a.startswith('-R'))\n"
            "dst = sys.argv[-1]\n"
            "spec = sys.stdin.read()\n"
            "ver = (Path(rdir) / 'version.txt').read_text().strip()\n"
            "with log.open('a') as f: f.write(f'{rdir}|{ver}|{len(spec)}\\n')\n"
            "Path(dst).write_bytes(f'XKM:{ver}'.encode())\n",
            encoding="utf-8",
        )
        real_compiler.chmod(0o755)

        prebuilt = root / "prebuilt"
        prebuilt.mkdir()
        wrapper_bin = prebuilt / "xkbcomp_cache"
        wrapper_bin.write_text("#!/bin/sh\n# cran-xkbcomp-cache-v1\nexit 99\n", encoding="utf-8")
        wrapper_bin.chmod(0o755)

        def wire_image(tree: Path, prebuilt_dir: Path | None) -> linux_build.Image:
            img = linux_build.Image(tree, prebuilt_dir=prebuilt_dir)

            def fake_binary(src, dest=None):
                src_p = Path(src)
                dst = tree / (dest or str(src_p).lstrip("/"))
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_p, dst)

            img.binary = fake_binary
            return img

        # Stage 1 (host -> pkgbuilder.img): uses stage0 real compiler and XKB_V1 data.
        tree1 = root / "tree1"
        (tree1 / "usr/share/X11/xkb").mkdir(parents=True)
        (tree1 / "usr/share/X11/xkb/version.txt").write_text("XKB_V1\n", encoding="utf-8")
        build1 = root / "build1"
        build1.mkdir()
        img1 = wire_image(tree1, prebuilt)
        img1._install_xkbcomp(build1, host_bin_dir=stage0_bin)
        img1.refresh_xkb_cache(build1, host_bin_dir=stage0_bin)

        assert b"cran-xkbcomp-cache-v1" not in (tree1 / "usr/bin/xkbcomp.real").read_bytes()
        assert b"cran-xkbcomp-cache-v1" in (tree1 / "usr/bin/xkbcomp").read_bytes()
        assert (tree1 / "etc/xkb-cache/default.xkm").read_bytes() == b"XKM:XKB_V1"
        assert (tree1 / "etc/xkb-cache/default.spec").read_text(encoding="utf-8") == linux_build.DEFAULT_XKB_SPEC

        # Stage 2 (running INSIDE pkgbuilder.img -> app.img): host_bin_dir is tree1/usr/bin
        # where xkbcomp IS the wrapper and xkbcomp.real IS the real compiler.
        tree2 = root / "tree2"
        (tree2 / "usr/share/X11/xkb").mkdir(parents=True)
        (tree2 / "usr/share/X11/xkb/version.txt").write_text("XKB_V2\n", encoding="utf-8")
        build2 = root / "build2"
        build2.mkdir()
        img2 = wire_image(tree2, prebuilt)
        img2._install_xkbcomp(build2, host_bin_dir=tree1 / "usr/bin")
        img2.refresh_xkb_cache(build2, host_bin_dir=tree1 / "usr/bin")

        # Must copy real compiler (NOT wrapper!) to xkbcomp.real and compile from tree2's XKB_V2.
        assert b"cran-xkbcomp-cache-v1" not in (tree2 / "usr/bin/xkbcomp.real").read_bytes()
        assert b"cran-xkbcomp-cache-v1" in (tree2 / "usr/bin/xkbcomp").read_bytes()
        assert (tree2 / "etc/xkb-cache/default.xkm").read_bytes() == b"XKM:XKB_V2"
        calls = real_log.read_text(encoding="utf-8").splitlines()
        assert len(calls) == 2 and "XKB_V1" in calls[0] and "XKB_V2" in calls[1], calls

        # Fail-closed guard: refusing wrapper-only host_bin_dir with no xkbcomp.real.
        (tree1 / "usr/bin/xkbcomp.real").unlink()
        try:
            linux_build.resolve_real_xkbcomp(tree1 / "usr/bin")
        except RuntimeError as exc:
            assert "wrapper" in str(exc)
        else:
            raise AssertionError("expected RuntimeError when only xkbcomp wrapper exists")

        # Older prebuilt_dir without xkbcomp_cache keeps real xkbcomp directly at usr/bin/xkbcomp.
        old_prebuilt = root / "old_prebuilt"
        old_prebuilt.mkdir()
        tree_old = root / "tree_old"
        (tree_old / "usr/share/X11/xkb").mkdir(parents=True)
        (tree_old / "usr/share/X11/xkb/version.txt").write_text("XKB_OLD\n", encoding="utf-8")
        img_old = wire_image(tree_old, old_prebuilt)
        img_old._install_xkbcomp(build2, host_bin_dir=stage0_bin)
        img_old.refresh_xkb_cache(build2, host_bin_dir=stage0_bin)
        assert (tree_old / "usr/bin/xkbcomp").is_file()
        assert b"cran-xkbcomp-cache-v1" not in (tree_old / "usr/bin/xkbcomp").read_bytes()
        assert not (tree_old / "usr/bin/xkbcomp.real").exists()
        assert not (tree_old / "etc/xkb-cache").exists()


def test_an_image_names_a_display_server_that_restores_each_window_once():
    import build as linux_build

    marker = b"cran-restored-windows-v1"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, content, known in (("new", b"server " + marker, True), ("old", b"server", False)):
            prebuilt, tree = root / name, root / f"{name}-tree"
            prebuilt.mkdir()
            (prebuilt / "wl_headless").write_bytes(content)
            img = linux_build.Image(tree, prebuilt_dir=prebuilt)
            img.binary = img.put
            img.compositor(root)
            assert (tree / "wl_headless").read_bytes() == content
            assert (tree / "etc/cran-restored-windows-v1").exists() == known, name
    # The source of the server holds the marker, so a server from this folder gets the file.
    assert marker in (HERE / "wl_headless.c").read_bytes()


def test_each_general_font_name_gives_a_font_of_its_kind():
    # A hyphen without a backslash starts the size of the font.
    names = {r"sans\-serif": "DejaVu Sans", "sans": "DejaVu Sans", r"system\-ui": "DejaVu Sans",
             "Some Unknown Font": "DejaVu Sans", "serif": "DejaVu Serif",
             "monospace": "DejaVu Sans Mono", "mono": "DejaVu Sans Mono"}
    if shutil.which("fc-match") is None or shutil.which("fc-list") is None:
        print("SKIP test_each_general_font_name: fc-match is missing")
        return
    listed = subprocess.run(["fc-list", ":style=Book", "file", "family"], check=True, capture_output=True, text=True)
    files = {family: path for path, _, family in (line.partition(": ") for line in listed.stdout.splitlines())}
    if not set(names.values()) <= files.keys():
        print("SKIP test_each_general_font_name: the DejaVu fonts are missing")
        return
    rules = (HERE / "fonts.conf").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("fonts", "links", "defaults"):
            (root / name).mkdir()
        for family in set(names.values()):
            shutil.copy(files[family], root / "fonts")

        def matches(text):
            for path, own in (("/usr/share/fonts", "fonts"), ("/etc/fonts/conf.d", "links"),
                              ("/usr/share/fontconfig/conf.default", "defaults"), ("/tmp/fonts", "cache")):
                text = text.replace(f">{path}<", f">{root / own}<")
            (root / "fonts.conf").write_text(text, encoding="utf-8")
            env = dict(os.environ, FONTCONFIG_FILE=str(root / "fonts.conf"), XDG_DATA_HOME=str(root / "none"))
            return {name: subprocess.run(["fc-match", "-f", "%{family}", name], env=env, check=True,
                                         capture_output=True, text=True).stdout for name in names}

        assert matches(rules) == names
        # The file of older images gives the same font for each name.
        old = "<fontconfig><dir>/usr/share/fonts</dir><cachedir>/tmp/fonts</cachedir></fontconfig>"
        assert len(set(matches(old).values())) == 1
        # A rule of a package comes before the rules of the image.
        for folder in ("links", "defaults"):
            rule = root / folder / "60-own.conf"
            rule.write_text("<fontconfig><alias><family>sans-serif</family><prefer><family>DejaVu Serif</family>"
                            "</prefer></alias></fontconfig>")
            assert matches(rules)[r"sans\-serif"] == "DejaVu Serif", folder
            rule.unlink()


PACKAGE_ROOT = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from build import Image
root, tree = Path(sys.argv[2]), Path(sys.argv[3])
Image(tree, sysroot=root).binary(root / "opt/app/app", "opt/app/app")
print(sorted(p.name for p in (tree / "usr/lib").iterdir()))
"""


def test_a_library_of_a_package_root_comes_from_its_private_folder():
    # The loader needs the package root as its root. That takes a user namespace or the root user.
    namespace = ["unshare", "--map-root-user"]
    loader = Path("/lib64/ld-linux-x86-64.so.2")
    if not loader.is_file() or subprocess.run([*namespace, "chroot", "/", "true"], capture_output=True).returncode:
        print("SKIP test_a_library_of_a_package_root: it needs glibc on x86-64 and a user namespace")
        return
    with tempfile.TemporaryDirectory() as tmp:
        root, tree = Path(tmp) / "root", Path(tmp) / "tree"
        for name in ("usr/lib/private", "opt/app", "lib64"):
            (root / name).mkdir(parents=True)
        report = subprocess.run(["ldd", "/usr/bin/env"], check=True, capture_output=True, text=True).stdout
        libc = next(line.split()[2] for line in report.splitlines() if "libc.so.6" in line)
        shutil.copyfile(libc, root / "usr/lib/libc.so.6")
        shutil.copy(loader, root / "lib64" / loader.name)

        def link(out, source, *flags):
            subprocess.run(["cc", "-x", "c", "-", "-o", root / out, "-Wl,--enable-new-dtags", *flags],
                           input=source, text=True, check=True)
        private = root / "usr/lib/private"
        link("usr/lib/private/libinner.so", "int inner(void) { return 0; }", "-shared", "-fPIC")
        link("usr/lib/libouter.so", "int inner(void); int outer(void) { return inner(); }", "-shared", "-fPIC",
             "-Wl,-rpath,/usr/lib/private", f"-L{private}", "-Wl,--no-as-needed", "-linner")
        link("opt/app/libown.so", "int own(void) { return 0; }", "-shared", "-fPIC")
        link("opt/app/app", "int outer(void); int own(void); int main(void) { return outer() + own(); }",
             f"-L{root / 'usr/lib'}", f"-L{root / 'opt/app'}", f"-Wl,-rpath-link,{private}", "-louter", "-lown")
        run = lambda: subprocess.run([*namespace, sys.executable, "-B", "-c", PACKAGE_ROOT, HERE, root, tree],
                                     capture_output=True, text=True)
        done = run()
        assert done.returncode == 0, done.stderr
        for name in ("libinner.so", "libouter.so", "libown.so", "libc.so.6"):
            assert repr(name) in done.stdout, (name, done.stdout)
        (private / "libinner.so").unlink()
        failed = run()
        assert failed.returncode and "libinner.so" in failed.stderr, failed


def main():
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("PASS test_arch_pkg")


if __name__ == "__main__":
    main()
