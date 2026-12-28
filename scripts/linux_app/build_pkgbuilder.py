#!/usr/bin/env python3
"""Build the disposable in-CranOS Arch/AUR package builder image (`pkgbuilder.img`).

Packages pacman, gpg, the public Arch keyring, curl, tar, python3, mkfs.ext4,
Arch mirrorlist, CA certificates, precompiled CranOS guest helpers (`x11`,
`cranos_snap_wait`, `wl_headless`, `venus_gbm.so`, `vr_audio`, `vfs_ro`, `net`,
kernel `.ko` modules), optional Mesa
Venus ICD directory, and `arch_pkg.py` + `build.py` + `pkgbuilder.sh` into a
standalone read-only ext4 image that CranOS's App Installer runs on demand.
"""
import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import build as linux_build

# The builder runs and copies these files. test_arch_pkg.py finds a missing one.
SCRIPTS = ("arch_pkg.py", "aur.py", "image_packages.py", "mirror_sysroot.py", "program_icon.py", "build.py",
           "fonts.conf", "bus.conf", "asound.conf", "pkgbuilder.sh", "chrome.sh", "shared.sh", "venuscheck.sh")


def pacman_keyring(img, keyrings=Path("/usr/share/pacman/keyrings"), name="archlinux"):
    """Add a public GnuPG home for pacman, built from an installed keyring package.

    pacman trusts a packager key through the Arch master keys. pacman-key signs those master
    keys with a new local key. The temporary directory holds the secret half of that key and
    disappears after the build. The keyring of the build host in /etc/pacman.d/gnupg stays unread.
    """
    with tempfile.TemporaryDirectory(prefix="cranos-gpg-") as temporary:
        home = Path(temporary) / "gnupg"
        # pacman-key insists on root. It only writes below its --gpgdir here.
        subprocess.run([
            "fakeroot", "--", "sh", "-ec",
            'pacman-key --gpgdir "$1" --init\n'
            'pacman-key --gpgdir "$1" --populate-from "$2" --populate "$3"\n'
            'gpgconf --homedir "$1" --kill all\n',
            "sh", home, keyrings, name,
        ], check=True)
        for public in ("pubring.gpg", "trustdb.gpg"):
            img.put(home / public, f"etc/pacman.d/gnupg/{public}")
        # pacman asks key servers for an unknown key. The image is the only source of keys.
        options = (home / "gpg.conf").read_text(encoding="utf-8")
        img.write("etc/pacman.d/gnupg/gpg.conf", options + "disable-dirmngr\n")


def build_pkgbuilder_image(
    out_dir: Path,
    krel: str,
    venus_dir: Path | None,
    *,
    modules_root: Path | None = None,
    keyrings: Path = Path("/usr/share/pacman/keyrings"),
    keyring_name: str = "archlinux",
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as temporary:
        temp = Path(temporary)
        tree = temp / "tree"
        prebuilt = temp / "prebuilt"
        prebuilt.mkdir()

        # Precompile all CranOS guest helpers once so pkgbuilder packages Arch apps
        # inside CranOS without needing gcc/wayland-protocols inside the guest.
        subprocess.run([
            "cc", "-O2", "-Wall", "-Wextra", "-Werror", "-Wl,--as-needed",
            HERE / "x11.c", "-o", prebuilt / "x11", "-lX11", "-lXtst", "-lXdamage", "-lXext",
        ], check=True)
        subprocess.run([
            "cc", "-O2", "-Wall", "-Wextra", "-Werror",
            HERE / "cranos_snap_wait.c", "-o", prebuilt / "cranos_snap_wait",
        ], check=True)
        subprocess.run([
            "cc", "-O2", "-Wall", "-Wextra", "-Werror",
            HERE / "cranos_init.c", "-o", prebuilt / "cranos_init",
        ], check=True)
        subprocess.run([
            "cc", "-O2", "-Wall", "-Wextra", "-Werror",
            HERE / "cranos_root.c", "-o", prebuilt / "cranos_root",
        ], check=True)
        subprocess.run([
            "cc", "-O2", "-Wall", "-Wextra", "-Werror",
            HERE / "xkbcomp_cache.c", "-o", prebuilt / "xkbcomp_cache",
        ], check=True)
        subprocess.run([
            "cc", "-O2", "-Wall", "-Wextra", "-Werror",
            HERE / "xdg_open.c", "-o", prebuilt / "xdg_open",
        ], check=True)
        subprocess.run([
            "cc", "-O2", "-Wall", "-Wextra", "-Werror",
            HERE / "cranos_zygote.c", "-ldl", "-o", prebuilt / "cranos_zygote",
        ], check=True)
        subprocess.run([
            "cc", "-O2", "-Wall", "-Wextra", "-Werror",
            HERE / "net.c", "-o", prebuilt / "net",
        ], check=True)
        subprocess.run([
            "cc", "-O2", "-Wall", "-Wextra", "-Werror",
            HERE / "vfs_ro.c", "-o", prebuilt / "vfs_ro",
        ], check=True)
        subprocess.run([
            "cc", "-O2", "-Wall", "-Wextra", "-Werror",
            HERE / "vr_audio.c", "-o", prebuilt / "vr_audio", "-lasound",
        ], check=True)
        wl_bin = linux_build.build_compositor(temp)
        shutil.copy2(wl_bin, prebuilt / "wl_headless")
        linux_build.build_notify(prebuilt)
        if venus_dir is not None:
            subprocess.run([
                "cc", "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
                HERE / "venus_gbm.c", "-o", prebuilt / "venus_gbm.so", "-lvulkan", "-lpthread",
            ], check=True)

        img = linux_build.Image(tree, modules_root=modules_root, prebuilt_dir=prebuilt)
        img.base(temp)
        img.network(temp, krel, None)
        img.vfs_ro(temp, krel)

        # The new images get this program from the files of the builder.
        img.binary("/usr/bin/dbus-daemon")
        # Copy prebuilt helpers & guest kernel modules into /mnt/prebuilt for arch_pkg.py.
        for helper in prebuilt.iterdir():
            if helper.is_file():
                img.binary(helper, f"prebuilt/{helper.name}")
        for mod in ("tun", "fuse", "soundcore", "snd", "snd-timer", "snd-pcm", "snd-aloop"):
            ko_src = tree / f"{mod}.ko"
            if not ko_src.is_file():
                img.module(krel, mod)
            if ko_src.is_file():
                img.put(ko_src, f"prebuilt/{mod}.ko")

        # Include Venus ICD assets if supplied so newly installed apps get Venus GPU acceleration.
        if venus_dir is not None and venus_dir.is_dir():
            v_so = venus_dir / "lib/libvulkan_virtio.so"
            if not v_so.is_file():
                v_so = venus_dir / "usr/lib/libvulkan_virtio.so"
            v_icd = venus_dir / "share/vulkan/icd.d/virtio_icd.json"
            if not v_icd.is_file():
                v_icd = venus_dir / "usr/share/vulkan/icd.d/virtio_icd.json"
            if not v_so.is_file() or not v_icd.is_file():
                raise ValueError(f"missing libvulkan_virtio.so or virtio_icd.json under {venus_dir}")
            staged_venus = temp / "venus_staged"
            (staged_venus / "lib").mkdir(parents=True, exist_ok=True)
            (staged_venus / "share/vulkan/icd.d").mkdir(parents=True, exist_ok=True)
            shutil.copy2(v_so, staged_venus / "lib/libvulkan_virtio.so")
            shutil.copy2(v_icd, staged_venus / "share/vulkan/icd.d/virtio_icd.json")
            shutil.copytree(staged_venus, tree / "venus", dirs_exist_ok=True)
            img.gpu_graphics(temp)
            img.venus_graphics(temp, staged_venus)
        else:
            img.software_graphics(None)

        # Include ALSA configs + timezone file needed when arch_pkg.py runs inside pkgbuilder.
        if Path("/usr/share/zoneinfo/UTC").is_file():
            img.put("/usr/share/zoneinfo/UTC")
        if Path("/usr/share/alsa/alsa.conf").is_file():
            img.put("/usr/share/alsa/alsa.conf")
            for sub in ("cards", "pcm", "ctl"):
                if Path("/usr/share/alsa/" + sub).is_dir():
                    img.directory("/usr/share/alsa/" + sub)

        # Package pacman, python3, mkfs.ext4, curl, tar, coreutils, and Arch mirrorlist.
        for prog in (
            "pacman", "curl", "tar", "gzip", "xz", "zstd", "bsdtar", "mkfs.ext4", "debugfs",
            "python3", "ldd", "find", "grep", "sed", "gawk", "awk", "tr", "cut",
            "sort", "uniq", "mktemp", "mv", "tee", "head", "tail", "wc", "stat",
            "sync", "env", "uname", "realpath", "readlink", "install", "dirname",
            "basename", "sh", "rmdir", "touch", "xargs", "date", "id", "whoami",
            "glib-compile-schemas", "gdk-pixbuf-query-loaders", "update-mime-database", "unshare",
            # build.py and aur.py run programs with the folder of the new packages as their root.
            "chroot",
            # Draws the pictures of the programs for the dock.
            "rsvg-convert",
        ):
            p = linux_build.host_program(prog, required=False)
            if p is not None:
                dest = f"usr/bin/{prog}"
                try:
                    with p.open("rb") as f:
                        is_elf = f.read(4) == b"\x7fELF"
                    if is_elf:
                        img.binary(p, dest)
                    else:
                        img.put(p, dest)
                except Exception:
                    img.put(p, dest)

        # pacman verifies every package with gpg. gpgme finds gpg through gpgconf.
        for prog in ("gpg", "gpgconf"):
            img.binary("/usr/bin/" + prog)
        pacman_keyring(img, keyrings=keyrings, name=keyring_name)

        # Include Python standard library for arch_pkg.py / build.py.
        py_ver = subprocess.check_output(
            ["/usr/bin/python3", "-c", "import sys; print(f'python{sys.version_info.major}.{sys.version_info.minor}')"],
            text=True,
        ).strip()
        py_lib = Path("/usr/lib") / py_ver
        if py_lib.is_dir():
            dst_py = tree / "usr/lib" / py_ver
            shutil.copytree(
                py_lib,
                dst_py,
                ignore=shutil.ignore_patterns(
                    "__pycache__", "site-packages", "dist-packages", "test", "tests",
                    "idlelib", "tkinter", "turtle*", "ensurepip",
                ),
                dirs_exist_ok=True,
            )
            for so in dst_py.rglob("*.so"):
                try:
                    img.binary(so, str(so.relative_to(tree)))
                except Exception:
                    pass

        # Mirrorlist & TLS certificates for pacman + curl.
        mirrorlist = Path("/etc/pacman.d/mirrorlist")
        if mirrorlist.is_file():
            img.put(mirrorlist, "etc/pacman.d/mirrorlist")
        else:
            img.write(
                "etc/pacman.d/mirrorlist",
                "Server = https://geo.mirror.pkgbuild.com/$repo/os/$arch\n"
                "Server = https://mirror.rackspace.com/archlinux/$repo/os/$arch\n",
            )

        # Packaging scripts and app entrypoint.
        lib64_link = tree / "usr/lib64"
        if not lib64_link.exists() and not lib64_link.is_symlink():
            lib64_link.symlink_to("lib")
        for script in SCRIPTS:
            img.put(HERE / script, script)
        img.put(HERE / "pkgbuilder.sh", "apps/pkgbuilder.sh")
        # The kernel looks for this file before it sends an image name and a program name.
        img.write("cran-install-names-v1", "1\n")
        # The kernel looks for this file before it adds a package to an existing container.
        img.write("cran-install-packages-v1", "1\n")
        # The kernel looks for this file before it sends the package list of the installed image.
        img.write("cran-install-list-v1", "1\n")
        # The kernel looks for this file before it sends a package from the AUR.
        img.write("cran-install-aur-v1", "1\n")
        # Build-time media verification checks this release against the shipped guest vmlinuz.
        img.write("cran-krel-v1", f"{krel}\n")
        (tree / "apps/pkgbuilder.sh").chmod(0o755)
        img.write("apps/pkgbuilder.x11", "")

        files_bytes = sum(
            p.stat().st_size for p in tree.rglob("*") if p.is_file() and not p.is_symlink()
        )
        size = files_bytes + max(96 << 20, files_bytes // 5)
        disk = out_dir / "pkgbuilder.img"
        if disk.exists():
            disk.unlink()
        with disk.open("xb") as f:
            f.truncate((size + (1 << 20) - 1) // (1 << 20) * (1 << 20))
        subprocess.run([str(linux_build.host_program("mkfs.ext4")), "-q", "-F", "-d", tree, disk], check=True)
        cfg = (
            "pkgbuilder pkgbuilder+web+ram=8192+vcpus=4 Arch Package Builder\n"
        )
        (out_dir / "LINUX.CFG.pkgbuilder").write_text(cfg, encoding="utf-8")
        return disk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="output directory for pkgbuilder.img")
    parser.add_argument("--krel", default=os.uname().release, help="guest kernel release for .ko modules")
    parser.add_argument("--venus", type=Path, help="optional Mesa vulkan-virtio directory")
    parser.add_argument("--modules-root", type=Path, help="optional root with lib/modules/<krel> for guest modules")
    parser.add_argument("--keyrings", type=Path, default=Path("/usr/share/pacman/keyrings"),
                        help="directory holding pacman keyring files")
    parser.add_argument("--keyring-name", default="archlinux", help="keyring name under --keyrings")
    args = parser.parse_args()
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise SystemExit("build_pkgbuilder.py must run on an x86_64 Arch Linux machine")
    disk = build_pkgbuilder_image(
        args.out,
        args.krel,
        args.venus,
        modules_root=args.modules_root,
        keyrings=args.keyrings,
        keyring_name=args.keyring_name,
    )
    print(f"Built {disk} ({disk.stat().st_size // (1 << 20)} MiB)")
    if args.venus is None:
        print("This builder has no Venus driver, so its programs cannot use the graphics card. See --venus.")


if __name__ == "__main__":
    main()
