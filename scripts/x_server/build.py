#!/usr/bin/env python3
"""Build the X server of the common Linux. It is one file without libraries, so it can start before CranOS stores
this Linux, when no image of a program is there. `scripts/linux_app/guest_tools.py` puts it into the EFI."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = Path(__file__).resolve().parent
X = "https://www.x.org/releases/individual"
# Each archive with its folder in the web and its SHA-256.
SOURCES = {
    "xorgproto-2024.1.tar.xz": (f"{X}/proto", "372225fd40815b8423547f5d890c5debc72e88b91088fbfb13158c20495ccb59"),
    "xtrans-1.6.0.tar.xz": (f"{X}/lib", "faafea166bf2451a173d9d593352940ec6404145c5d1da5c213423ce4d359e92"),
    "zlib-1.3.1.tar.gz": ("https://github.com/madler/zlib/releases/download/v1.3.1", "9a93b2b7dfdac77ceba5a558a580e74667dd6fede4585b91eefb60f03b72df23"),
    "libmd-1.1.0.tar.xz": ("https://libbsd.freedesktop.org/releases",
                           "1bd6aa42275313af3141c7cf2e5b964e8b1fd488025caf2f971f43b00776b332"),
    "pixman-0.46.4.tar.xz": (f"{X}/lib", "a098c33924754ad43f981b740f6d576c70f9ed1006e12221b1845431ebce1239"),
    "libfontenc-1.1.8.tar.xz": (f"{X}/lib", "7b02c3d405236e0d86806b1de9d6868fe60c313628b38350b032914aa4fd14c6"),
    "libXau-1.0.12.tar.xz": (f"{X}/lib", "74d0e4dfa3d39ad8939e99bda37f5967aba528211076828464d2777d477fc0fb"),
    "libXfont2-2.0.7.tar.xz": (f"{X}/lib", "8b7b82fdeba48769b69433e8e3fbb984a5f6bf368b0d5f47abeec49de3e58efb"),
    "libxkbfile-1.1.3.tar.xz": (f"{X}/lib", "a9b63eea997abb9ee6a8b4fbb515831c841f471af845a09de443b28003874bec"),
    "xorg-server-21.1.26.tar.xz": (f"{X}/xserver", "c8609f9cdafde14de7ec7cb406dac9507add1d536df8d3c3e3d3d9c1cd864066"),
}
SERVER = "xorg-server-21.1.26"
OWN = ("glx_formats.c", "first_paint.c", "font_folders.c")
# The functions that `first_paint.c` and `font_folders.c` lead through themselves.
LED = ("pixman_fill", "OpenFont", "ListFonts", "StartListFontsWithInfo", "GetFontPath", "SetFontPath")
SMALL = "-Os -ffunction-sections -fdata-sections -fno-asynchronous-unwind-tables"
# Parts for real screens, other computers and other kinds of X servers.
OFF = ("xorg", "xephyr", "xnest", "glamor", "xdmcp", "xdm-auth-1", "secure-rpc", "ipv6", "input_thread", "udev",
       "udev_kms", "hal", "systemd_logind", "pciaccess", "int10", "vgahw", "xselinux", "dga", "linux_apm",
       "linux_acpi", "agp", "dri1", "dri2", "dri3", "drm", "libunwind", "docs", "devel-docs")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(address, path):
    for pause in (5, 20, None):
        try:
            with urllib.request.urlopen(address, timeout=60) as answer, path.open("wb") as out:
                return shutil.copyfileobj(answer, out)
        except OSError as problem:
            # A computer without a network gets its answer at once.
            if pause is None or isinstance(getattr(problem, "reason", None), socket.gaierror):
                raise SystemExit(f"cannot download {address}: {problem}")
            time.sleep(pause)


def fetch(folder, archives):
    """Put each archive with the right contents into the folder."""
    for name, (place, wanted) in SOURCES.items():
        if archives:
            shutil.copyfile(archives / name, folder / name)
        else:
            download(f"{place}/{name}", folder / name)
        if digest(folder / name) != wanted:
            raise SystemExit(f"bad SHA-256 for {name}")


def package(folder, name, version="99", flags="", libs="", more=""):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.pc").write_text(
        f"{more}Name: {name}\nDescription: {name}\nVersion: {version}\nCflags: {flags}\nLibs: {libs}\n")


def compile_server(root, jobs):
    """Return the finished program. All its parts come from the archives in the folder."""
    prefix = root / "prefix"
    packages = prefix / "lib/pkgconfig"
    log = (root / "log").open("wb")
    env = dict(os.environ, CFLAGS=SMALL, PKG_CONFIG_LIBDIR=f"{packages}:{prefix}/share/pkgconfig", LC_ALL="C",
               SOURCE_DATE_EPOCH="0")

    def run(source, *command):
        done = subprocess.run([str(part) for part in command], cwd=root / source, env=env, stdout=log,
                              stderr=subprocess.STDOUT)
        if done.returncode:
            sys.stderr.write((root / "log").read_text(errors="replace")[-6000:])
            raise SystemExit(f"{command[0]} failed in {source}")

    for name in SOURCES:
        subprocess.run(["tar", "--no-same-owner", "-xf", root / name, "-C", root], check=True)
    folders = {name.split("-")[0]: re.sub(r"\.tar\..*", "", name) for name in SOURCES}

    def meson(name, *options):
        run(folders[name], "meson", "setup", "out", f"--prefix={prefix}", "--libdir=lib", "--wrap-mode=nodownload",
            "-Db_ndebug=true", *options)

    def configure(name, *options):
        run(folders[name], "./configure", f"--prefix={prefix}", *options)
        run(folders[name], "make", f"-j{jobs}", "install")

    meson("xorgproto")
    run(folders["xorgproto"], "ninja", "-C", "out", "install")
    configure("xtrans")
    configure("zlib", "--static")
    static = ("--enable-static", "--disable-shared")
    configure("libmd", *static)
    meson("pixman", "--buildtype=release", "-Ddefault_library=static", "-Dtests=disabled", "-Ddemos=disabled",
          "-Dgtk=disabled", "-Dlibpng=disabled", "-Dopenmp=disabled")
    run(folders["pixman"], "ninja", f"-j{jobs}", "-C", "out", "install")
    env["CPATH"], env["LIBRARY_PATH"] = f"{prefix}/include", f"{prefix}/lib"
    configure("libfontenc", *static, "--with-fontrootdir=/usr/share/fonts")
    configure("libXau", *static)
    configure("libXfont2", *static, "--disable-freetype", "--disable-fc", "--disable-snfformat", "--disable-bdfformat",
              "--without-bzip2", "--disable-devel-docs")
    # A program without libraries needs the libraries of its libraries too.
    fonts = packages / "xfont2.pc"
    fonts.write_text(fonts.read_text().replace("-lXfont2", "-lXfont2 -lfontenc -lz -lm"))
    # The server needs only the names in these headers. The library itself needs the library of X11 programs.
    shutil.copytree(root / folders["libxkbfile"] / "include/X11", prefix / "include/X11", dirs_exist_ok=True)
    package(packages, "xkbfile")
    # The server never draws for a program, but its GLX part names each call of OpenGL.
    names = set()
    for header in ("gl.h", "glext.h"):
        names |= set(re.findall(r"APIENTRY\s+(gl[A-Z]\w*)\s*\(", Path("/usr/include/GL", header).read_text()))
    (root / "gl.c").write_text("#include <stdlib.h>\n" + "".join(f"void {n}(void) {{ abort(); }}\n" for n in sorted(names)))
    run(".", "cc", *SMALL.split(), "-c", "gl.c", "-o", "gl.o")
    run(".", "ar", "rcsD", prefix / "lib/libGL.a", "gl.o")
    package(packages, "gl", libs=f"-L{prefix}/lib -lGL")
    package(packages, "dri", more="dridriverdir=/none\n")

    source = root / SERVER
    shutil.copyfile(HERE / "glx_formats.c", source / "glx/glxdriswrast.c")
    for name in OWN[1:]:
        shutil.copyfile(HERE / name, source / "hw/vfb" / name)
    for path, old, new in (("glx/meson.build", "    'glxdricommon.c',\n", ""),
                           ("hw/vfb/meson.build", "    'InitOutput.c',\n",
                            "".join(f"    '{name}',\n" for name in ("InitOutput.c", *OWN[1:])))):
        text = (source / path).read_text()
        if text.count(old) != 1:
            raise SystemExit(f"unexpected {path}")
        (source / path).write_text(text.replace(old, new))
    link = ["-static", f"-L{prefix}/lib", "-Wl,--gc-sections", "-Wl,--build-id=none",
            *(f"-Wl,--wrap={name}" for name in LED)]
    run(SERVER, "meson", "setup", "out", "--prefix=/usr", "--wrap-mode=nodownload", "--buildtype=minsize",
        "-Db_ndebug=true", f"-Dc_args={SMALL}", f"-Dc_link_args={' '.join(link)}", "-Dxvfb=true", "-Dglx=true",
        "-Dxcsecurity=true", "-Dsha1=libmd", "-Dxkb_dir=/usr/share/X11/xkb", "-Dxkb_output_dir=/tmp",
        "-Dxkb_bin_dir=/bin", "-Ddefault_font_path=built-ins", *(f"-D{name}=false" for name in OFF))
    run(SERVER, "ninja", f"-j{jobs}", "-C", "out", "hw/vfb/Xvfb")
    run(SERVER, "strip", "-o", root / "Xvfb", "out/hw/vfb/Xvfb")
    if b"INTERP" in subprocess.check_output(["readelf", "-lW", root / "Xvfb"]):
        raise SystemExit("The X server needs a library.")
    return root / "Xvfb"


def licenses(root):
    """The licenses ask for their text at each copy of the program."""
    parts = []
    for name in SOURCES:
        folder = root / re.sub(r"\.tar\..*", "", name)
        # xorgproto has one file for each of its parts.
        files = [folder / "LICENSE"] if (folder / "LICENSE").is_file() else sorted(folder.glob("COPYING*"))
        if not files:
            raise SystemExit(f"no license in {name}")
        parts += [f"==== {folder.name}/{file.name}\n\n{file.read_text(errors='replace').strip()}\n" for file in files]
    return "\n".join(parts)


def build(output, archives, jobs):
    missing = [name for name in ("cc", "make", "meson", "ninja", "pkg-config", "readelf") if not shutil.which(name)]
    if missing or not Path("/usr/include/GL/glext.h").is_file():
        raise SystemExit(f"The X server needs the headers of OpenGL and these programs: {' '.join(missing)}")
    if output.exists() or output.is_symlink():
        raise SystemExit(f"output exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".x-server-") as work:
        root = Path(work).resolve()
        fetch(root, archives)
        server = compile_server(root, jobs)
        result = root / "result"
        result.mkdir()
        shutil.copy2(server, result / "Xvfb")
        (result / "licenses.txt").write_text(licenses(root))
        manifest = {"server_sha256": digest(server), "server_bytes": server.stat().st_size,
                    "sources_sha256": {name: wanted for name, (_, wanted) in SOURCES.items()}}
        (result / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        result.rename(output)
        print(json.dumps(manifest), file=sys.stderr)


def cached(archives, jobs):
    """Return the folder of the server for these sources. All checkouts of a person share it."""
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "cranos/x-server"
    base.mkdir(parents=True, exist_ok=True)
    sources = (Path(__file__), *(HERE / name for name in OWN))
    name = hashlib.sha256(b"".join(path.read_bytes() for path in sources)).hexdigest()[:16]
    with (base / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (base / name).exists():
            print("Building the X server of the common Linux. The next build reuses it.", file=sys.stderr)
            build(base / name, archives, jobs)
    return base / name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="folder with the archives instead of downloading them")
    place = parser.add_mutually_exclusive_group(required=True)
    place.add_argument("--out", type=Path, help="new output directory")
    place.add_argument("--cached", action="store_true", help="print the folder of a shared result")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.cached:
        print(cached(args.archives, args.jobs))
    else:
        build(args.out, args.archives, args.jobs)
