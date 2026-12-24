#!/usr/bin/env python3
"""Build a real pkgbuilder.img and install local signed packages without the network.

Exercises the full in-CranOS package builder image end to end:
1. Builds pkgbuilder.img via build_pkgbuilder.py with a temporary GPG master/packager keyring.
2. Unpacks pkgbuilder.img into an isolated user+mount+pid+net namespace (read-only /mnt and /usr,
   zero host binaries/scripts, zero network) mirroring scripts/linux_app/launch.sh.
3. Runs unmodified /mnt/apps/pkgbuilder.sh against a local file:// pacman repository containing
   tiny compiled ELF GUI packages (tiny-rt, tiny-app, tiny-note) and a tampered package.
4. Verifies CRANINST.OK, fsck.ext4, packaged icons/MIME/bus.conf/xkb-cache/dbus/xdg-open,
   live execution of the installed ELF apps inside an isolated chroot of the output image,
   adding a second package to the same container, and signature rejection of a tampered package.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import build as linux_build
import image_packages

APP_BUILTINS = (
    "drivers/net/tun.ko",
    "fs/fuse/fuse.ko",
    "sound/soundcore.ko",
    "sound/core/snd.ko",
    "sound/core/snd-timer.ko",
    "sound/core/snd-pcm.ko",
    "sound/drivers/snd-aloop.ko",
)

SVG_BLUE = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64">'
    '<rect width="64" height="64" rx="8" fill="#2266dd"/></svg>\n'
).encode("utf-8")

SVG_ORANGE = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64">'
    '<rect width="64" height="64" rx="8" fill="#dd6622"/></svg>\n'
).encode("utf-8")

TINY_MIME_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<mime-info xmlns="http://www.freedesktop.org/standards/shared-mime-info">\n'
    '  <mime-type type="text/x-tiny">\n'
    '    <comment>Tiny document</comment>\n'
    '    <glob pattern="*.tiny"/>\n'
    '  </mime-type>\n'
    '</mime-info>\n'
).encode("utf-8")


def run_tool(name: str, *args, **kwargs):
    tool = linux_build.host_program(name)
    return subprocess.run([str(tool), *args], **kwargs)


def make_archive(path: Path, files: list[tuple[str, bytes, int]]) -> None:
    with tarfile.open(path, "w:xz") as tar:
        for name, data, mode in files:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = mode
            tar.addfile(info, io.BytesIO(data))


def make_pkg(
    path: Path,
    name: str,
    files: list[tuple[str, bytes, int]],
    *,
    depends: tuple[str, ...] = (),
    version: str = "1.0-1",
    arch: str = "x86_64",
) -> None:
    total = sum(len(data) for _, data, _ in files)
    lines = [
        f"pkgname = {name}",
        f"pkgver = {version}",
        f"pkgdesc = Offline builder test package {name}",
        f"arch = {arch}",
        "builddate = 1700000000",
        f"size = {total}",
        *(f"depend = {dep}" for dep in depends),
    ]
    pkginfo = ("\n".join(lines) + "\n").encode("utf-8")
    make_archive(path, [(".PKGINFO", pkginfo, 0o644), *files])


def read_pkginfo(path: Path) -> dict[str, list[str]]:
    fields: dict[str, list[str]] = {}
    with tarfile.open(path, "r:*") as tar:
        raw = tar.extractfile(".PKGINFO").read().decode("utf-8")
    for line in raw.splitlines():
        if " = " not in line:
            continue
        key, val = line.split(" = ", 1)
        fields.setdefault(key.strip(), []).append(val.strip())
    return fields


def write_repo_db(path: Path, pkg_files: list[Path]) -> None:
    db_files: list[tuple[str, bytes, int]] = []
    for file in pkg_files:
        info = read_pkginfo(file)
        name = info["pkgname"][0]
        version = info["pkgver"][0]
        arch = info["arch"][0]
        isize = info["size"][0]
        data = file.read_bytes()
        fields = [
            ("FILENAME", [file.name]),
            ("NAME", [name]),
            ("VERSION", [version]),
            ("ARCH", [arch]),
            ("PACKAGER", ["Test <packager@example.org>"]),
            ("CSIZE", [str(len(data))]),
            ("ISIZE", [isize]),
            ("SHA256SUM", [hashlib.sha256(data).hexdigest()]),
        ]
        if info.get("depend"):
            fields.append(("DEPENDS", info["depend"]))
        desc = "".join(f"%{key}%\n" + "\n".join(vals) + "\n\n" for key, vals in fields)
        db_files.append((f"{name}-{version}/desc", desc.encode("utf-8"), 0o644))
    make_archive(path, db_files)


def build_test_keyring(base: Path) -> tuple[Path, Path, str]:
    home = base / "keys"
    home.mkdir(mode=0o700)

    def gpg(*args: str | Path) -> str:
        return subprocess.run(
            ["gpg", "--homedir", home, "--batch", "--yes", "--quiet",
             "--pinentry-mode", "loopback", "--passphrase", "", *args],
            check=True, text=True, stdout=subprocess.PIPE,
        ).stdout

    def gen_key(name: str, signers: tuple[str, ...] = ()) -> str:
        gpg("--quick-gen-key", f"{name} <{name}@example.org>", "ed25519", "sign", "never")
        listing = gpg("--with-colons", "--list-keys", f"{name}@example.org")
        fpr = re.search(r"^fpr:+([0-9A-F]+):", listing, re.M)[1]
        for signer in signers:
            gpg("--local-user", signer, "--quick-sign-key", fpr)
        return fpr

    masters = tuple(gen_key(f"master{i}") for i in range(3))
    packager = gen_key("packager", masters)
    keyrings = base / "keyrings"
    keyrings.mkdir()
    gpg("--output", keyrings / "test.gpg", "--export", *masters, packager)
    (keyrings / "test-trusted").write_text("".join(f"{k}:4:\n" for k in masters), encoding="utf-8")
    (keyrings / "test-revoked").write_text("", encoding="utf-8")
    return home, keyrings, packager


def build_builtin_modules_root(base: Path, krel: str) -> Path:
    root = base / "modules"
    mod_dir = root / "lib/modules" / krel
    mod_dir.mkdir(parents=True)
    (mod_dir / "modules.builtin").write_text("\n".join(APP_BUILTINS) + "\n", encoding="utf-8")
    (mod_dir / "modules.builtin.modinfo").write_bytes(b"")
    (mod_dir / "modules.order").write_bytes(b"")
    run_tool("depmod", "-b", str(root), krel, check=True)
    return root


def host_runtime_libs(sample_bin: Path) -> list[tuple[str, bytes, int]]:
    rtld = next(
        p for p in (
            Path("/lib64/ld-linux-x86-64.so.2"),
            Path("/usr/lib64/ld-linux-x86-64.so.2"),
            Path("/usr/lib/ld-linux-x86-64.so.2"),
        ) if p.is_file()
    )
    report = subprocess.check_output(
        [str(rtld), "--library-path", str(sample_bin.parent), "--list", str(sample_bin)],
        text=True,
    )
    rtld_bytes = rtld.read_bytes()
    files: dict[str, bytes] = {
        "lib64/ld-linux-x86-64.so.2": rtld_bytes,
        "usr/lib/ld-linux-x86-64.so.2": rtld_bytes,
    }
    for found in re.findall(r"(/[^\s()]+) \(0x", report):
        src = Path(found)
        if src.name == "libtinygreet.so":
            continue
        files[f"usr/lib/{src.name}"] = src.read_bytes()
    return [(rel, data, 0o755) for rel, data in sorted(files.items())]


def build_local_mirror(base: Path, gpg_home: Path, packager: str) -> Path:
    build = base / "pkg-src"
    build.mkdir()

    lib_c = build / "tinygreet.c"
    lib_c.write_text('const char *tiny_greet(void) { return "hello-from-pkgbuilder"; }\n', encoding="utf-8")
    lib_so = build / "libtinygreet.so"
    subprocess.run(["cc", "-O2", "-shared", "-fPIC", str(lib_c), "-o", str(lib_so)], check=True)

    app_c = build / "tiny_app.c"
    app_c.write_text(
        '#include <stdio.h>\n'
        'extern const char *tiny_greet(void);\n'
        'int main(int argc, char **argv) {\n'
        '    if (argc > 1) printf("%s %s\\n", tiny_greet(), argv[1]);\n'
        '    else printf("%s\\n", tiny_greet());\n'
        '    return 0;\n'
        '}\n',
        encoding="utf-8",
    )
    app_bin = build / "tiny-app"
    subprocess.run(
        ["cc", "-O2", str(app_c), f"-L{build}", "-Wl,-rpath,/usr/lib", "-Wl,--no-as-needed",
         "-ltinygreet", "-o", str(app_bin)],
        check=True,
    )

    note_c = build / "tiny_note.c"
    note_c.write_text(
        '#include <stdio.h>\n'
        'extern const char *tiny_greet(void);\n'
        'int main(int argc, char **argv) {\n'
        '    if (argc > 1) printf("note:%s %s\\n", tiny_greet(), argv[1]);\n'
        '    else printf("note:%s\\n", tiny_greet());\n'
        '    return 0;\n'
        '}\n',
        encoding="utf-8",
    )
    note_bin = build / "tiny-note"
    subprocess.run(
        ["cc", "-O2", str(note_c), f"-L{build}", "-Wl,-rpath,/usr/lib", "-Wl,--no-as-needed",
         "-ltinygreet", "-o", str(note_bin)],
        check=True,
    )

    mirror = base / "mirror"
    (mirror / "extra").mkdir(parents=True)
    (mirror / "core").mkdir(parents=True)

    def sign(pkg_path: Path) -> None:
        subprocess.run(
            ["gpg", "--homedir", gpg_home, "--batch", "--yes", "--quiet",
             "--pinentry-mode", "loopback", "--passphrase", "",
             "--local-user", packager, "--detach-sign", pkg_path],
            check=True,
        )

    rt_pkg = mirror / "extra/tiny-rt-1.0-1-x86_64.pkg.tar.xz"
    rt_files = [("usr/lib/libtinygreet.so", lib_so.read_bytes(), 0o755), *host_runtime_libs(app_bin)]
    make_pkg(rt_pkg, "tiny-rt", rt_files)
    sign(rt_pkg)

    app_desktop = (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Tiny App\n"
        "Exec=/usr/bin/tiny-app %f\n"
        "MimeType=text/plain;text/x-tiny;\n"
        "Icon=tiny-app\n"
    ).encode("utf-8")
    app_pkg = mirror / "extra/tiny-app-1.0-1-x86_64.pkg.tar.xz"
    make_pkg(
        app_pkg,
        "tiny-app",
        [
            ("usr/bin/tiny-app", app_bin.read_bytes(), 0o755),
            ("usr/share/applications/tiny-app.desktop", app_desktop, 0o644),
            ("usr/share/icons/hicolor/scalable/apps/tiny-app.svg", SVG_BLUE, 0o644),
            ("usr/share/mime/packages/tiny-app.xml", TINY_MIME_XML, 0o644),
        ],
        depends=("tiny-rt",),
    )
    sign(app_pkg)

    note_desktop = (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Tiny Note\n"
        "Exec=/usr/bin/tiny-note %f\n"
        "MimeType=text/markdown;\n"
        "Icon=tiny-note\n"
    ).encode("utf-8")
    note_pkg = mirror / "extra/tiny-note-1.0-1-x86_64.pkg.tar.xz"
    make_pkg(
        note_pkg,
        "tiny-note",
        [
            ("usr/bin/tiny-note", note_bin.read_bytes(), 0o755),
            ("usr/share/applications/tiny-note.desktop", note_desktop, 0o644),
            ("usr/share/icons/hicolor/scalable/apps/tiny-note.svg", SVG_ORANGE, 0o644),
        ],
        depends=("tiny-rt",),
    )
    sign(note_pkg)

    tampered_pkg = mirror / "extra/tampered-app-1.0-1-x86_64.pkg.tar.xz"
    make_pkg(tampered_pkg, "tampered-app", [("usr/bin/tampered-app", b"#!/bin/sh\necho clean\n", 0o755)])
    sign(tampered_pkg)
    # Replace the archive after signing so the database checksum matches but the PGP signature fails.
    make_pkg(tampered_pkg, "tampered-app", [("usr/bin/tampered-app", b"#!/bin/sh\necho altered\n", 0o755)])

    core_stub = mirror / "core/core-stub-1.0-1-x86_64.pkg.tar.xz"
    make_pkg(core_stub, "core-stub", [("usr/share/core-stub.txt", b"stub\n", 0o644)])
    sign(core_stub)

    write_repo_db(mirror / "extra/extra.db", [rt_pkg, app_pkg, note_pkg, tampered_pkg])
    write_repo_db(mirror / "core/core.db", [core_stub])
    return mirror


def unpack_ext4(image: Path, dest: Path) -> None:
    run_tool("fsck.ext4", "-fn", str(image), check=True, stdout=subprocess.DEVNULL)
    dest.mkdir(parents=True, exist_ok=True)
    run_tool("debugfs", "-R", f"rdump / {dest}", str(image), check=True, stderr=subprocess.DEVNULL)


def run_in_builder(unpacked_builder: Path, mirror: Path, job: dict, work: Path) -> tuple[dict, dict[str, Path], str]:
    guest = work / "guest"
    for rel in ("mnt", "usr", "etc", "tmp", "var/tmp", "var/cache", "run", "proc", "dev", "host/pkgout", "mirror"):
        (guest / rel).mkdir(parents=True)
    for link, target in (
        ("bin", "usr/bin"),
        ("sbin", "usr/bin"),
        ("lib", "usr/lib"),
        ("lib64", "usr/lib"),
        ("opt", "mnt/opt"),
        ("dev/fd", "/proc/self/fd"),
        ("dev/stdin", "/proc/self/fd/0"),
        ("dev/stdout", "/proc/self/fd/1"),
        ("dev/stderr", "/proc/self/fd/2"),
    ):
        (guest / link).symlink_to(target)
    for dev in ("null", "zero", "urandom"):
        (guest / "dev" / dev).touch()

    out_dir = guest / "host/pkgout"
    (out_dir / "CRANINST.JSN").write_text(json.dumps(job), encoding="utf-8")
    mirrorlist = work / "mirrorlist"
    mirrorlist.write_text("Server = file:///mirror/$repo\n", encoding="utf-8")

    # Run inside a private user+mount+pid+net namespace so no host files or network exist.
    runner = (
        'set -eu\n'
        'unpacked="$1"; mirror="$2"; mirrorlist="$3"; guest="$4"\n'
        'mount --bind "$unpacked" "$guest/mnt"\n'
        'mount -o remount,ro,bind "$guest/mnt"\n'
        'mount --bind "$mirrorlist" "$guest/mnt/etc/pacman.d/mirrorlist"\n'
        'mount -o remount,ro,bind "$guest/mnt/etc/pacman.d/mirrorlist"\n'
        'mount --bind "$unpacked/usr" "$guest/usr"\n'
        'mount -o remount,ro,bind "$guest/usr"\n'
        'mount --bind "$mirror" "$guest/mirror"\n'
        'mount -o remount,ro,bind "$guest/mirror"\n'
        'mount -t proc proc "$guest/proc"\n'
        'for d in null zero urandom; do mount --bind "/dev/$d" "$guest/dev/$d"; done\n'
        'for f in "$guest"/mnt/etc/*; do\n'
        '    [ -e "$f" ] || [ -L "$f" ] || continue\n'
        '    ln -sfn "/mnt/etc/${f##*/}" "$guest/etc/${f##*/}"\n'
        'done\n'
        'exec chroot "$guest" /usr/bin/env -i '
        'PATH=/usr/bin:/bin LANG=C.UTF-8 CRANOS_OPEN_FILE=/host/pkgout/CRANINST.JSN '
        '/usr/bin/bash /mnt/apps/pkgbuilder.sh\n'
    )
    proc = subprocess.run(
        ["unshare", "--map-root-user", "--mount", "--net", "--pid", "--fork",
         "sh", "-ec", runner, "sh", str(unpacked_builder), str(mirror), str(mirrorlist), str(guest)],
        capture_output=True, text=True, timeout=180,
    )
    log_file = guest / "tmp/cranos-pkgbuilder.log"
    log = log_file.read_text(encoding="utf-8", errors="replace") if log_file.is_file() else ""
    if proc.stderr:
        log += "\n--- stderr ---\n" + proc.stderr
    receipt_file = out_dir / "CRANINST.OK"
    assert receipt_file.is_file(), f"missing CRANINST.OK (rc={proc.returncode}):\n{log}"
    raw = receipt_file.read_bytes()
    assert len(raw) < 4096, f"CRANINST.OK exceeds kernel 4096-byte limit: {len(raw)}"
    receipt = json.loads(raw)
    images = {p.name: p for p in out_dir.glob("*.img*")}
    return receipt, images, log


def run_in_app_image(unpacked_app: Path, program: str, work: Path, open_file_rel: str = "/tmp/sample.tiny") -> str:
    guest = work / f"run-{program}"
    for rel in ("mnt", "usr", "etc", "tmp", "proc", "dev"):
        (guest / rel).mkdir(parents=True)
    for link, target in (
        ("bin", "usr/bin"),
        ("sbin", "usr/bin"),
        ("lib", "usr/lib"),
        ("lib64", "usr/lib"),
    ):
        (guest / link).symlink_to(target)
    for dev in ("null", "zero", "urandom"):
        (guest / "dev" / dev).touch()
    (guest / open_file_rel.lstrip("/")).write_text("sample\n", encoding="utf-8")

    runner = (
        'set -eu\n'
        'unpacked="$1"; guest="$2"; program="$3"; open_file="$4"; chroot_bin="$5"\n'
        'mount --bind "$unpacked" "$guest/mnt"\n'
        'mount -o remount,ro,bind "$guest/mnt"\n'
        'mount --bind "$unpacked/usr" "$guest/usr"\n'
        'mount -o remount,ro,bind "$guest/usr"\n'
        'mount -t proc proc "$guest/proc"\n'
        'for d in null zero urandom; do mount --bind "/dev/$d" "$guest/dev/$d"; done\n'
        'exec env -i PATH=/usr/bin:/bin CRANOS_OPEN_FILE="$open_file" '
        '"$chroot_bin" "$guest" /usr/bin/bash "/mnt/apps/$program.sh"\n'
    )
    chroot_bin = str(linux_build.host_program("chroot"))
    proc = subprocess.run(
        ["unshare", "--map-root-user", "--mount", "--net", "--pid", "--fork",
         "sh", "-ec", runner, "sh", str(unpacked_app), str(guest), program, open_file_rel, chroot_bin],
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, f"{program}.sh failed (rc={proc.returncode}): {proc.stdout}{proc.stderr}"
    return proc.stdout


def check_icon(icon_path: Path, expected_rgb: tuple[int, int, int]) -> None:
    raw = icon_path.read_bytes()
    assert raw[:8] == b"CRANICO1", f"bad icon magic in {icon_path}"
    width, height = struct.unpack("<II", raw[8:16])
    assert 0 < width <= 128 and 0 < height <= 128, (width, height)
    pixels = raw[16:]
    assert len(pixels) == width * height * 4, (len(pixels), width, height)
    matches = sum(
        1 for off in range(0, len(pixels), 4)
        if pixels[off + 3] == 255
        and all(abs(pixels[off + c] - expected_rgb[c]) <= 16 for c in range(3))
    )
    assert matches >= 100, f"expected colored icon pixels for {icon_path}, got {matches}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--host-modules",
        action="store_true",
        help="use the host kernel's /lib/modules/$(uname -r) instead of a synthetic app-kernel builtins tree",
    )
    args = parser.parse_args()
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise SystemExit("test_builder_install.py requires x86_64 Linux")

    with tempfile.TemporaryDirectory(prefix="cranos-bld-") as tmp_str:
        base = Path(tmp_str)
        gpg_home, keyrings, packager = build_test_keyring(base)
        try:
            mirror = build_local_mirror(base, gpg_home, packager)
            krel = os.uname().release
            builder_out = base / "builder-out"
            cmd = [
                sys.executable, "-B", str(HERE / "build_pkgbuilder.py"),
                "--out", str(builder_out),
                "--krel", krel,
                "--keyrings", str(keyrings),
                "--keyring-name", "test",
            ]
            if not args.host_modules:
                modules_root = build_builtin_modules_root(base, krel)
                cmd.extend(["--modules-root", str(modules_root)])
            subprocess.run(cmd, check=True)

            builder_img = builder_out / "pkgbuilder.img"
            assert builder_img.is_file(), "build_pkgbuilder.py did not create pkgbuilder.img"
            assert (builder_out / "LINUX.CFG.pkgbuilder").is_file()
            unpacked_builder = base / "builder-unpacked"
            unpack_ext4(builder_img, unpacked_builder)
            print(f"PASS built real pkgbuilder.img ({builder_img.stat().st_size // (1 << 20)} MiB)", flush=True)

            # 1. Install a small package offline from the local folder of packages.
            receipt, images, log = run_in_builder(
                unpacked_builder,
                mirror,
                {"package": "tiny-app", "job_id": 42, "gpu": False, "audio": True, "web": True},
                base / "case-install",
            )
            assert receipt == {
                "ok": True,
                "package": "tiny-app",
                "job_id": 42,
                "image": "pkg_tiny-app",
                "program": "tiny-app",
                "label": "Tiny App",
            }, f"unexpected receipt: {receipt}\n{log}"
            image_name = receipt["image"]
            image_file = f"{image_name}.img"
            assert list(images) == [image_file], (images, log)

            app_tree = base / "case-install-unpacked"
            unpack_ext4(images[image_file], app_tree)
            for rel in (
                "etc/cran-guest",
                "launch.sh",
                "session.sh",
                "open_again.sh",
                "etc/fonts/fonts.conf",
                "cranos/bus.conf",
                "cranos/bus/org.freedesktop.Notifications.service",
                "cranos_notify",
                "usr/bin/dbus-daemon",
                "usr/bin/xdg-open",
                "usr/share/applications/cranos-open.desktop",
                "etc/xdg/mimeapps.list",
                "etc/xkb-cache/default.xkm",
                "usr/bin/xkbcomp",
                "usr/bin/xkbcomp.real",
                "usr/share/mime/mime.cache",
                "apps/tiny-app.sh",
                "apps/tiny-app.open",
                "apps/tiny-app.icon",
                image_packages.NAME,
                "usr/bin/tiny-app",
                "usr/lib/libtinygreet.so",
            ):
                p = app_tree / rel
                assert p.is_file() and p.stat().st_size > 0, f"missing or empty {rel} in output image"
            assert (app_tree / "cranos/bus.conf").read_bytes() == (HERE / "bus.conf").read_bytes()
            assert (app_tree / "apps/tiny-app.open").read_text(encoding="utf-8") == "text/plain\ntext/x-tiny\n"
            installed_list = (app_tree / image_packages.NAME).read_text(encoding="utf-8")
            assert installed_list == "tiny-app official tiny-app\n"
            check_icon(app_tree / "apps/tiny-app.icon", (0x22, 0x66, 0xDD))

            stdout = run_in_app_image(app_tree, "tiny-app", base / "case-install-run")
            assert stdout == "hello-from-pkgbuilder /tmp/sample.tiny\n", stdout
            print("PASS offline install of tiny-app via built pkgbuilder.img (verified + executed)", flush=True)

            # 2. Add a second package to the same container using the same built pkgbuilder.img.
            receipt2, images2, log2 = run_in_builder(
                unpacked_builder,
                mirror,
                {
                    "package": "tiny-note",
                    "job_id": 43,
                    "gpu": False,
                    "audio": True,
                    "web": True,
                    "image": image_name,
                    "programs": ["tiny-app"],
                    "add": True,
                    "installed": installed_list,
                },
                base / "case-add",
            )
            assert receipt2 == {
                "ok": True,
                "package": "tiny-note",
                "job_id": 43,
                "image": image_name,
                "program": "tiny-note",
                "label": "Tiny Note",
            }, f"unexpected add receipt: {receipt2}\n{log2}"
            assert list(images2) == [image_file], (images2, log2)
            app_tree2 = base / "case-add-unpacked"
            unpack_ext4(images2[image_file], app_tree2)
            assert (app_tree2 / image_packages.NAME).read_text(encoding="utf-8") == (
                "tiny-app official tiny-app\ntiny-note official tiny-note\n"
            )
            check_icon(app_tree2 / "apps/tiny-note.icon", (0xDD, 0x66, 0x22))
            assert run_in_app_image(app_tree2, "tiny-app", base / "case-add-run") == (
                "hello-from-pkgbuilder /tmp/sample.tiny\n"
            )
            assert run_in_app_image(app_tree2, "tiny-note", base / "case-add-run") == (
                "note:hello-from-pkgbuilder /tmp/sample.tiny\n"
            )
            print("PASS adding tiny-note to existing container via built pkgbuilder.img", flush=True)

            # 3. Verify the built pkgbuilder.img rejects a tampered package offline.
            receipt3, images3, log3 = run_in_builder(
                unpacked_builder,
                mirror,
                {"package": "tampered-app", "job_id": 44, "gpu": False, "audio": False, "web": True},
                base / "case-tampered",
            )
            assert receipt3["ok"] is False, (receipt3, log3)
            assert "signature from" in receipt3["error"], (receipt3, log3)
            assert images3 == {}, (images3, log3)
            print("PASS built pkgbuilder.img rejected tampered package offline", flush=True)

            # 4. Control: removing bus.conf from the unpacked builder must fail the install.
            (unpacked_builder / "bus.conf").unlink()
            receipt4, images4, log4 = run_in_builder(
                unpacked_builder,
                mirror,
                {"package": "tiny-app", "job_id": 45, "gpu": False, "audio": False, "web": True},
                base / "case-missing-bus-conf",
            )
            assert receipt4["ok"] is False, (receipt4, log4)
            assert "bus.conf" in receipt4["error"], (receipt4, log4)
            assert images4 == {}, (images4, log4)
            print("PASS control: missing /mnt/bus.conf in builder fails install cleanly", flush=True)
        finally:
            subprocess.run(["gpgconf", "--homedir", gpg_home, "--kill", "all"], check=False)


if __name__ == "__main__":
    main()
