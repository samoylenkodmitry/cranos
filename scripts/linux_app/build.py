#!/usr/bin/env python3
"""Build a private Linux application image from Arch packages (via mirror/sysroot or test host).

The CranOS App Installer (`pkgbuilder.sh`) is the primary way to build application images from
Arch mirrors. This script supports the same mirror/sysroot path (`--mirror`, `--mirrorlist`, or
`--sysroot`) without an installed host Arch system; host-filesystem copying is retained for tests
only (`--from-host-for-tests`).

The guest has no access to host profiles or the host X display. The web
option grants public HTTP and HTTPS access to the catalog browser.
"""
import argparse
import ipaddress
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import mirror_sysroot
import program_icon

MAX_CATALOG_ENTRIES = 32
MAX_CATALOG_BYTES = 8192
DEFAULT_XKB_SPEC = (
    'xkb_keymap "default" {\n'
    '    xkb_keycodes             { include "evdev+aliases(qwerty)" };\n'
    '    xkb_types                { include "complete" };\n'
    '    xkb_compatibility        { include "complete" };\n'
    '    xkb_symbols              { include "pc+us+inet(evdev)" };\n'
    '    xkb_geometry             { include "pc(pc105)" };\n'
    '};\n'
)


def host_program(name: str, *, required: bool = True) -> Path | None:
    """Return the host path of an executable from /usr/bin or /usr/sbin."""
    for folder in ("/usr/bin", "/usr/sbin"):
        path = Path(folder) / name
        if path.is_file():
            return path
    return Path("/usr/bin") / name if required else None


def host_lib_dir() -> Path:
    """Return /usr/lib on Arch or the Debian/Ubuntu multiarch library folder."""
    if (Path("/usr/lib") / "libGL.so.1").exists():
        return Path("/usr/lib")
    multiarch = Path("/usr/lib/x86_64-linux-gnu")
    if (multiarch / "libGL.so.1").exists():
        return multiarch
    return Path("/usr/lib")


def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def resolve_real_xkbcomp(host_bin_dir: Path = Path("/usr/bin")) -> Path:
    """Return the actual xkbcomp binary, never the xkbcomp_cache wrapper."""
    cand = host_bin_dir / "xkbcomp.real"
    if not cand.is_file():
        cand = host_bin_dir / "xkbcomp"
    if cand.is_file() and b"cran-xkbcomp-cache-v1" in cand.read_bytes():
        raise RuntimeError(f"refusing to treat xkbcomp cache wrapper as real compiler: {cand}")
    return cand


# The bus starts this program for the first message.
MESSAGE_SERVICE = "[D-BUS Service]\nName=org.freedesktop.Notifications\nExec=/mnt/cranos_notify\n"
# The bus starts this program for the first question about the look of the desktop.
LOOK_SERVICE = "[D-BUS Service]\nName=org.freedesktop.portal.Desktop\nExec=/mnt/cranos_look\n"
# A portal in the image keeps its name. It takes the settings from this service.
PORTAL_BACKEND = "org.freedesktop.impl.portal.desktop.cranos"
BACKEND_SERVICE = f"[D-BUS Service]\nName={PORTAL_BACKEND}\nExec=/mnt/cranos_look --backend\n"
PORTAL = f"[portal]\nDBusName={PORTAL_BACKEND}\nInterfaces=org.freedesktop.impl.portal.Settings;\n"
# "gtk;*" is the choice of a portal without this file.
PORTALS = "[preferred]\ndefault=gtk;*\norg.freedesktop.impl.portal.Settings=cranos;*\n"


def build_compositor(build, flags=("-O2", "-Wall", "-Wextra", "-Werror"), source=HERE / "wl_headless.c"):
    wl_dir = build / "wl"
    wl_dir.mkdir(exist_ok=True)
    for name, xml in (
        ("xdg-shell", "/usr/share/wayland-protocols/stable/xdg-shell/xdg-shell.xml"),
        ("linux-dmabuf-v1", "/usr/share/wayland-protocols/stable/linux-dmabuf/linux-dmabuf-v1.xml"),
        ("viewporter", "/usr/share/wayland-protocols/stable/viewporter/viewporter.xml"),
        ("fractional-scale-v1", "/usr/share/wayland-protocols/staging/fractional-scale/fractional-scale-v1.xml"),
        ("xdg-decoration-unstable-v1", "/usr/share/wayland-protocols/unstable/xdg-decoration/xdg-decoration-unstable-v1.xml"),
    ):
        subprocess.run(["wayland-scanner", "server-header", xml,
                        wl_dir / f"{name}-server-protocol.h"], check=True)
        subprocess.run(["wayland-scanner", "private-code", xml,
                        wl_dir / f"{name}-protocol.c"], check=True)
    wl_bin = build / "wl_headless"
    subprocess.run([
        "cc", *flags, f"-I{wl_dir}", f"-I{HERE}",
        source,
        wl_dir / "xdg-shell-protocol.c",
        wl_dir / "linux-dmabuf-v1-protocol.c",
        wl_dir / "viewporter-protocol.c",
        wl_dir / "fractional-scale-v1-protocol.c",
        wl_dir / "xdg-decoration-unstable-v1-protocol.c",
        "-o", wl_bin, "-lwayland-server", "-lxkbcommon", "-lvulkan",
    ], check=True)
    return wl_bin


def build_notify(build, flags=("-O2", "-Wall", "-Wextra", "-Werror")):
    exe = build / "cranos_notify"
    libraries = subprocess.check_output(["pkg-config", "--cflags", "--libs", "dbus-1", "libpng"], text=True).split()
    subprocess.run(["cc", *flags, HERE / "cranos_notify.c", *libraries, "-o", exe], check=True)
    return exe


def build_look(build, flags=("-O2", "-Wall", "-Wextra", "-Werror")):
    exe = build / "cranos_look"
    libraries = subprocess.check_output(["pkg-config", "--cflags", "--libs", "gio-2.0"], text=True).split()
    subprocess.run(["cc", *flags, HERE / "cranos_look.c", *libraries, "-o", exe], check=True)
    return exe


def build_output(build):
    exe = build / "venus-output"
    drm = subprocess.check_output(["pkg-config", "--cflags", "--libs", "libdrm"], text=True).split()
    subprocess.run(["cc", "-Wall", "-Wextra", "-Werror", "-O2", HERE / "venus_output.c",
                    *drm, "-o", exe], check=True)
    return exe


# The desktop opens these addresses in the program that the person chose.
LINK_TYPES = ("x-scheme-handler/http", "x-scheme-handler/https", "x-scheme-handler/mailto")
LINK_ENTRY = ("[Desktop Entry]\nType=Application\nName=CranOS\nNoDisplay=true\n"
              "Exec=xdg-open %u\nMimeType=" + ";".join(LINK_TYPES) + ";\n")
LINK_DEFAULTS = "[Default Applications]\n" + "".join(f"{t}=cranos-open.desktop\n" for t in LINK_TYPES)
# The layout of the title bar in the settings of GNOME: no button. "appmenu" keeps the menu of an older
# GTK 3 program.
NO_BUTTONS = ":appmenu"
GTK3_NO_BUTTONS = "[Settings]\ngtk-decoration-layout=:menu\n"
GTK4_NO_BUTTONS = "[Settings]\ngtk-decoration-layout=:\n"
# The types that Chrome shows in a tab.
CHROME_TYPES = (
    "x-scheme-handler/http", "x-scheme-handler/https", "text/html", "application/xhtml+xml",
    "application/pdf", "inode/directory", "text/plain", "text/xml", "application/xml",
    "image/png", "image/jpeg", "image/gif", "image/webp", "image/bmp", "image/svg+xml",
    "audio/flac", "audio/mpeg", "audio/ogg", "audio/wav", "audio/aac", "video/mp4", "video/webm",
)


class Image:
    def __init__(self, root, modules_root=None, prebuilt_dir=None, sysroot=None, *, strict_sysroot=False):
        self.root = root
        self.modules_root = modules_root.resolve() if modules_root else None
        self.prebuilt_dir = Path(prebuilt_dir).resolve() if prebuilt_dir else None
        # The root folder of the packages when they are not installed on this machine.
        self.sysroot = Path(sysroot).resolve() if sysroot and Path(sysroot) != Path("/") else None
        self.strict_sysroot = bool(strict_sysroot and self.sysroot is not None)
        self._xkbcomp_cache_enabled = False

    def _source(self, rel, *, required=False):
        """Resolve an absolute container path inside `self.sysroot` first, then host `/` unless strict."""
        rel_str = str(rel)
        if self.sysroot is not None:
            cand = self.sysroot / rel_str.lstrip("/")
            if cand.exists() or cand.is_symlink():
                return cand
            if self.strict_sysroot:
                if required:
                    raise FileNotFoundError(f"missing {rel_str} in sysroot {self.sysroot}")
                return None
        host = Path(rel_str)
        if host.exists() or host.is_symlink() or required:
            return host
        return None

    def _program(self, name, *, required=True):
        """Resolve an executable inside `self.sysroot` first, then host `/usr/{bin,sbin}` unless strict."""
        if self.sysroot is not None:
            for folder in ("usr/bin", "usr/sbin"):
                cand = self.sysroot / folder / name
                if cand.is_file():
                    return cand
            if self.strict_sysroot:
                if required:
                    raise FileNotFoundError(f"missing {name} in sysroot {self.sysroot}")
                return None
        return host_program(name, required=required)

    def _lib_dir(self):
        if self.sysroot is not None:
            cand = self.sysroot / "usr/lib"
            if cand.is_dir():
                return cand
            if self.strict_sysroot:
                raise FileNotFoundError(f"missing usr/lib in sysroot {self.sysroot}")
        return host_lib_dir()

    def _dest_for(self, src, dst):
        if dst is not None:
            return dst
        src_p = Path(src)
        if self.sysroot is not None:
            try:
                return str(src_p.resolve().relative_to(self.sysroot))
            except ValueError:
                pass
        return src

    def _prebuilt(self, name):
        if self.prebuilt_dir:
            cand = self.prebuilt_dir / name
            if cand.is_file():
                return cand
        return None

    def target(self, name):
        dst = self.root / str(name).lstrip("/")
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Root copies /etc at boot. DNS, fonts and window manager shortcuts
        # must remain accessible to the guest under a private host umask.
        if dst.is_relative_to(self.root / "etc"):
            for parent in dst.parents:
                if parent == self.root:
                    break
                parent.chmod(0o755)
        return dst

    def put(self, src, dst=None, overwrite=False):
        src = Path(src)
        target = self.target(self._dest_for(src, dst))
        if overwrite or not target.exists():
            shutil.copyfile(src, target)
            target.chmod(0o755 if src.stat().st_mode & 0o111 else 0o644)

    def write(self, name, data):
        dst = self.target(name)
        dst.write_text(data, encoding="utf-8")
        if dst.is_relative_to(self.root / "etc"):
            dst.chmod(0o644)

    def binary(self, src, dst=None):
        # Use the dynamic loader directly when present so packaging works both on
        # Arch hosts and inside minimal CranOS guests lacking /usr/lib64.
        self.put(src, dst)
        # Debian keeps chroot in /usr/sbin.
        env = {"PATH": "/usr/bin:/usr/sbin", "LC_ALL": "C"}
        root, command, path = Path("/"), [], Path(src)
        in_sysroot = False
        if self.sysroot is not None:
            try:
                rel_in_sysroot = path.resolve().relative_to(self.sysroot)
                in_sysroot = True
            except ValueError:
                rel_in_sysroot = None
            if in_sysroot and rel_in_sysroot is not None:
                root = self.sysroot
                if os.geteuid() == 0:
                    # A library can name the full path of a private folder, such as /usr/lib/libproxy.
                    # The loader finds that folder only when the package root is its root.
                    command = ["chroot", self.sysroot]
                    path = Path("/") / rel_in_sysroot
                elif shutil.which("unshare") and subprocess.run(
                    ["unshare", "--map-root-user", "chroot", str(self.sysroot), "/usr/lib/ld-linux-x86-64.so.2", "--version"],
                    capture_output=True,
                ).returncode == 0:
                    command = ["unshare", "--map-root-user", "chroot", self.sysroot]
                    path = Path("/") / rel_in_sysroot
                else:
                    path = path.resolve()
        lib_dirs = [str(self.sysroot / "usr/lib")] if self.sysroot and not command else []
        parent = str(path.parent if command else path.resolve().parent)
        if parent not in ("/usr/bin", "/bin", "/mnt", "/mnt/prebuilt"):
            lib_dirs.append(parent)
        if lib_dirs:
            env["LD_LIBRARY_PATH"] = ":".join(lib_dirs)
        rtld = next(
            (p for p in (
                "/lib64/ld-linux-x86-64.so.2",
                "/usr/lib64/ld-linux-x86-64.so.2",
                "/usr/lib/ld-linux-x86-64.so.2",
            ) if (root / p.lstrip("/")).is_file()),
            None,
        )
        if rtld is not None:
            loader_cmd = [*command, str(root / rtld.lstrip("/")) if not command else rtld]
            if in_sysroot and not command:
                loader_cmd.append("--inhibit-cache")
            loader_cmd.extend(["--list", str(path)])
            proc = subprocess.run(loader_cmd, text=True, capture_output=True, env=env)
            if proc.returncode == 0:
                report = proc.stdout
            elif "statically linked" in (proc.stdout + proc.stderr):
                report = ""
            else:
                raise RuntimeError(
                    f"{rtld} --list {src} failed ({proc.returncode}): {proc.stdout}{proc.stderr}"
                )
        elif command or in_sysroot:
            raise RuntimeError(f"{root} has no dynamic loader for {path}")
        else:
            report = subprocess.check_output(["ldd", str(src)], text=True, env=env)
        if "not found" in report:
            raise RuntimeError(report)
        sysroot_prefix = str(self.sysroot) if self.sysroot is not None else ""
        for name in re.findall(r"(/[^\s()]+) \(0x", report):
            if in_sysroot and not command:
                resolved = Path(name)
                if self.strict_sysroot and not resolved.resolve().is_relative_to(self.sysroot):
                    raise RuntimeError(f"refusing host library {name} in strict sysroot mode")
                src_lib = resolved if name.startswith(sysroot_prefix + "/") else (root / name.lstrip("/"))
            else:
                src_lib = root / name.lstrip("/")
            self.put(src_lib, "usr/lib/" + Path(name).name)

    def directory(self, name):
        src = self._source(name, required=True)
        shutil.copytree(src, self.root / str(name).lstrip("/"), dirs_exist_ok=True)

    def base(self, build):
        bridge = self._prebuilt("x11")
        if bridge is None:
            bridge = build / "bridge"
            subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-Wl,--as-needed", HERE / "x11.c",
                            "-o", bridge, "-lX11", "-lXtst", "-lXdamage", "-lXext"], check=True)
        self.binary(bridge, "x11")
        if b"cran-x11-randr-v1" in Path(bridge).read_bytes():
            self.write("etc/cran-x11-randr-v1", "1\n")
        snap_wait = self._prebuilt("cranos_snap_wait")
        if snap_wait is None:
            snap_wait = build / "cranos_snap_wait"
            subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", HERE / "cranos_snap_wait.c",
                            "-o", snap_wait], check=True)
        self.binary(snap_wait, "cranos_snap_wait")
        if b"cran-wait-socket-v1" in Path(snap_wait).read_bytes():
            self.write("etc/cran-wait-socket-v1", "1\n")
        cranos_root = self._prebuilt("cranos_root")
        if cranos_root is None:
            cranos_root = build / "cranos_root"
            subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", HERE / "cranos_root.c",
                            "-o", cranos_root], check=True)
        self.binary(cranos_root, "cranos_root")
        cranos_init = self._prebuilt("cranos_init")
        if cranos_init is None and self.prebuilt_dir is None:
            cranos_init = build / "cranos_init"
            subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", HERE / "cranos_init.c",
                            "-o", cranos_init], check=True)
        if cranos_init is not None:
            self.binary(cranos_init, "cranos_init")
            if b"cran-init-v1" in Path(cranos_init).read_bytes():
                self.write("etc/cran-init-v1", "1\n")
        zygote = self._prebuilt("cranos_zygote")
        if zygote is None:
            zygote = build / "cranos_zygote"
            subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", HERE / "cranos_zygote.c",
                            "-ldl", "-o", zygote], check=True)
        self.binary(zygote, "cranos_zygote")
        # The kernel looks for this file before it gives a saved home to a group of applications.
        # An older prebuilt supervisor does not hold the name and cannot run such a group.
        if b"cran-group-home-v1" in Path(zygote).read_bytes():
            self.write("cran-group-home-v1", "1\n")
        for program in ("bash", "cp", "cat", "chmod", "chown", "ln", "mkdir", "mount", "umount", "rm",
                        "setpriv", "insmod", "tail", "sleep", "ip", "Xvfb"):
            src = self._program(program)
            self.binary(str(src), f"usr/bin/{program}")
        for randr_lib in ("/usr/lib/libXrandr.so.2", "/usr/lib/x86_64-linux-gnu/libXrandr.so.2"):
            cand = self._source(randr_lib)
            if cand is not None and cand.exists():
                self.binary(cand, "usr/lib/libXrandr.so.2")
                break
        self._install_xkbcomp(build)
        self.put(self._program("bash"), "usr/bin/sh")
        for script in ("launch.sh", "session.sh", "open_again.sh"):
            self.put(HERE / script, script)
            self.target(script).chmod(0o755)
        # The kernel looks for this file. Without it the image says nothing about the files of its programs.
        self.write("cran-open-v1", "1\n")
        for name in ("xkb", "locale"):
            self.directory("/usr/share/X11/" + name)
        self.refresh_xkb_cache(build)
        self.put(self._source("/usr/share/zoneinfo/UTC", required=True), "etc/localtime")
        self.write("etc/cran-home-v1", "1\n")
        self.write("etc/cran-guest", "1\n")
        self.write("etc/passwd", "root:x:0:0:root:/root:/bin/bash\napp:x:1000:1000:app:/tmp/home:/bin/bash\n")
        self.write("etc/group", "root:x:0:\napp:x:1000:\n")
        self.write("etc/hosts", "127.0.0.1 localhost\n")
        self.write("etc/nsswitch.conf", "passwd: files\ngroup: files\nhosts: files\n")
        for font_rel in ("/usr/share/fonts/TTF", "/usr/share/fonts/truetype/dejavu"):
            font_dir = self._source(font_rel)
            fonts = sorted(font_dir.glob("DejaVu*.ttf")) if font_dir and font_dir.is_dir() else []
            if fonts:
                for font in fonts:
                    self.put(font, f"usr/share/fonts/TTF/{font.name}")
                break
        self.put(HERE / "fonts.conf", "etc/fonts/fonts.conf")

    def takes_files(self, program, types):
        """Tell the guest and the kernel that a program can take a file or a link after its start.

        `types` are the MIME types of its package. An empty list means that they are not known.
        """
        self.write(f"apps/{program}.open", "".join(t + "\n" for t in types))

    def _xkbcomp_bin_dir(self, host_bin_dir: Path | None) -> Path:
        if host_bin_dir is not None:
            return host_bin_dir
        if self.sysroot is not None:
            sys_bin = self.sysroot / "usr/bin"
            if (sys_bin / "xkbcomp").is_file() or (sys_bin / "xkbcomp.real").is_file():
                return sys_bin
            if self.strict_sysroot:
                return sys_bin
        return Path("/usr/bin")

    def _install_xkbcomp(self, build, host_bin_dir: Path | None = None):
        real_xkbcomp = resolve_real_xkbcomp(self._xkbcomp_bin_dir(host_bin_dir))
        cache_bin = self._prebuilt("xkbcomp_cache")
        if cache_bin is None and self.prebuilt_dir is None:
            cache_bin = build / "xkbcomp_cache"
            subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", HERE / "xkbcomp_cache.c",
                            "-o", cache_bin], check=True)
        if cache_bin is not None and b"cran-xkbcomp-cache-v1" in Path(cache_bin).read_bytes():
            self.binary(real_xkbcomp, "usr/bin/xkbcomp.real")
            self.binary(cache_bin, "usr/bin/xkbcomp")
            self._xkbcomp_cache_enabled = True
        else:
            self.binary(real_xkbcomp, "usr/bin/xkbcomp")
            self._xkbcomp_cache_enabled = False

    def refresh_xkb_cache(self, build, host_bin_dir: Path | None = None):
        if not self._xkbcomp_cache_enabled:
            return
        real_xkbcomp = resolve_real_xkbcomp(self._xkbcomp_bin_dir(host_bin_dir))
        final_xkb_dir = self.root / "usr/share/X11/xkb"
        if not real_xkbcomp.is_file() or not final_xkb_dir.is_dir():
            return
        xkm_out = Path(build) / "default.xkm"
        if xkm_out.exists():
            xkm_out.unlink()
        cmd = [str(real_xkbcomp)]
        if self.sysroot is not None and real_xkbcomp.resolve().is_relative_to(self.sysroot):
            loader = self.sysroot / "usr/lib/ld-linux-x86-64.so.2"
            if loader.is_file():
                cmd = [str(loader), "--library-path", str(self.sysroot / "usr/lib"), str(real_xkbcomp)]
        subprocess.run(
            [*cmd, "-w", "1", f"-R{final_xkb_dir}", "-xkm", "-", str(xkm_out)],
            input=DEFAULT_XKB_SPEC.encode("utf-8"),
            check=True,
        )
        xkm_bytes = xkm_out.read_bytes()
        if not xkm_bytes:
            raise RuntimeError("real xkbcomp produced empty default.xkm")
        spec_bytes = DEFAULT_XKB_SPEC.encode("utf-8")
        self.write("etc/xkb-cache/default.spec", DEFAULT_XKB_SPEC)
        self.put(xkm_out, "etc/xkb-cache/default.xkm", overwrite=True)
        self.write(
            "etc/xkb-cache/default.meta",
            f"{len(xkm_bytes)} {fnv1a64(xkm_bytes):016x} {len(spec_bytes)} {fnv1a64(spec_bytes):016x}\n",
        )

    def window_buttons(self):
        """Tell a program that draws its own title bar to put no buttons there. The desktop has them.

        The guest tools set the same defaults at the start of each guest (`guest_tools.py`). The
        values are defaults of the image, so a value in the home of the user stays in effect.
        """
        schemas = self.root / "usr/share/glib-2.0/schemas"
        tool = shutil.which("glib-compile-schemas")
        if tool and (schemas / "org.gnome.desktop.wm.preferences.gschema.xml").is_file():
            # Chrome and GTK 3 read this key.
            self.write("usr/share/glib-2.0/schemas/90_cranos.gschema.override",
                       "[org.gnome.desktop.wm.preferences]\n"
                       f"button-layout='{NO_BUTTONS}'\n")
            subprocess.run([tool, schemas], check=False)
            if (compiled := schemas / "gschemas.compiled").is_file():
                # The programs of the guest have another user than the builder.
                compiled.chmod(0o644)
        if (self.root / "usr/lib/libgtk-4.so.1").exists():
            # GTK 4 reads the key only from a desktop portal. The guest has none.
            self.write("etc/gtk-4.0/settings.ini", GTK4_NO_BUTTONS)

    def open_links(self, build):
        """Send a click on a web or a mail address to the desktop. Call it after all packages.

        Chrome, Electron, Qt and LibreOffice start xdg-open. GTK reads mimeapps.list. The values
        are defaults of the image, so a choice in the home of the user stays in effect.
        """
        helper = self._prebuilt("xdg_open")
        if helper is None and self.prebuilt_dir is not None:
            return
        if helper is None:
            helper = build / "xdg_open"
            subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", HERE / "xdg_open.c",
                            "-o", helper], check=True)
        package = self.root / "usr/bin/xdg-open"
        if package.is_symlink() or package.exists():
            # The script of the package opens the files of this container.
            package.rename(package.with_name("xdg-open.package"))
        self.binary(helper, "usr/bin/xdg-open")
        self.write("usr/share/applications/cranos-open.desktop", LINK_ENTRY)
        self.write("etc/xdg/mimeapps.list", LINK_DEFAULTS)

    def messages(self, build):
        """Send the messages of programs to the desktop. Call it after all packages.

        The packages find the service on the session bus. An older builder has no helper or no bus.
        """
        daemon = (
            self.sysroot / "usr/bin/dbus-daemon"
            if self.sysroot is not None and (self.sysroot / "usr/bin/dbus-daemon").is_file()
            else (None if self.strict_sysroot else Path("/usr/bin/dbus-daemon"))
        )
        helper = self._prebuilt("cranos_notify")
        if daemon is None or not daemon.is_file() or (helper is None and self.prebuilt_dir is not None):
            return
        if helper is None:
            helper = build_notify(build)
        self.binary(daemon)
        self.binary(helper, "cranos_notify")
        self.put(HERE / "bus.conf", "cranos/bus.conf")
        self.write("cranos/bus/org.freedesktop.Notifications.service", MESSAGE_SERVICE)

    def shared_session(self, programs):
        # Use a guest-local window manager. Neither X11 nor D-Bus connects
        # to the builder's desktop. All members run as the same guest UID.
        for name in ("xfwm4", "xprop", "dbus-daemon", "dbus-run-session"):
            self.binary(self._program(name), f"usr/bin/{name}")
        self.binary(self._source("/usr/lib/xfce4/xfconf/xfconfd", required=True), "usr/lib/xfce4/xfconf/xfconfd")
        for name in ("dbus-1/session.conf", "dbus-1/services/org.xfce.Xfconf.service",
                     "glib-2.0/schemas/gschemas.compiled", "xfwm4/defaults"):
            self.put(self._source("/usr/share/" + name, required=True), "usr/share/" + name)
        self.directory("/usr/share/themes/Default/xfwm4")
        self.put(
            self._source("/etc/xdg/xfce4/xfconf/xfce-perchannel-xml/xfce4-keyboard-shortcuts.xml", required=True),
            "etc/xdg/xfce4/xfconf/xfce-perchannel-xml/xfce4-keyboard-shortcuts.xml",
        )
        self.put(HERE / "shared.sh", "apps/shared.sh")
        self.write("etc/cran-group", " ".join(programs) + "\n")

    def gpu_graphics(self, build):
        """Both GPU modes need a compositor, the X11 fallback and Vulkan."""
        self.software_graphics(None)
        lib_dir = self._lib_dir()
        for lib in ("libvulkan.so.1", "libgbm.so.1", "libGLESv2.so.2"):
            self.binary(lib_dir / lib, "usr/lib/" + lib)
        self.binary(self._program("vulkaninfo"), "usr/bin/vulkaninfo")
        self.binary(self._program("Xwayland"), "usr/bin/Xwayland")
        self.compositor(build)

    def compositor(self, build):
        """Install the display server of the guest."""
        compositor = self._prebuilt("wl_headless") or build_compositor(build)
        self.binary(compositor, "wl_headless")
        # With this file the desktop knows that each window comes back once from the saved memory.
        if b"cran-restored-windows-v1" in Path(compositor).read_bytes():
            self.write("etc/cran-restored-windows-v1", "1\n")

    def direct_graphics(self, build, release, worker):
        sys.path.insert(0, str(HERE.parent))
        try:
            from gpu_service.build import NvidiaImage
        finally:
            sys.path.pop(0)
        gpu = NvidiaImage(self.root)
        gpu.driver(build, release)
        gpu.nvenc_worker(build, worker)
        self.binary("/usr/bin/mknod")
        self.binary("/usr/lib/gbm/nvidia-drm_gbm.so")
        for manifest in Path("/usr/share/egl/egl_external_platform.d").glob("*nvidia*.json"):
            self.put(manifest)

    def venus_graphics(self, build, venus_dir, core_driver=None):
        lib_dir = self._lib_dir()
        for lib in ("dri/zink_dri.so", "dri/virtio_gpu_dri.so"):
            self.binary(lib_dir / lib, "usr/lib/" + lib)
        gbm_so = self._prebuilt("venus_gbm.so")
        if gbm_so is None:
            gbm_so = build / "venus_gbm.so"
            subprocess.run([
                "cc", "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
                HERE / "venus_gbm.c",
                "-o", gbm_so, "-lvulkan", "-lpthread",
            ], check=True)
        self.binary(gbm_so, "usr/lib/gbm/venus_gbm.so")
        src = Path(venus_dir)
        lib64 = src / "lib/libvulkan_virtio.so"
        if not lib64.is_file():
            lib64 = src / "usr/lib/libvulkan_virtio.so"
        icd = src / "share/vulkan/icd.d/virtio_icd.json"
        if not icd.is_file():
            icd = src / "usr/share/vulkan/icd.d/virtio_icd.json"
        if not lib64.is_file() or not icd.is_file():
            raise ValueError(f"missing libvulkan_virtio.so or virtio_icd.json under {src}")
        self.binary(core_driver or lib64, "usr/lib/libvulkan_virtio.so")
        if core_driver:
            self.write("etc/cran-venus-core", "1\n")
        self.put(icd, "usr/share/vulkan/icd.d/virtio_icd.json")
        self.put(HERE / "venuscheck.sh", "apps/venuscheck.sh")
        self.write("etc/cran-venus", "1\n")

    def nvenc_probe(self, build):
        """Build and install the Milestone 7 Vulkan -> NVENC guest E2E probe."""
        probe_src = HERE.parent / "gpu_service/nvenc_guest_probe.c"
        probe_bin = build / "nvenc_guest_probe"
        subprocess.run([
            "cc", "-O2", "-Wall", "-Wextra", "-Werror", probe_src,
            "-o", probe_bin, "-lvulkan",
        ], check=True)
        self.binary(probe_bin, "nvenc_guest_probe")
        self.put(HERE / "nvencprobe.sh", "apps/nvencprobe.sh")

    def install_cranvr_vk_layer(self, build, layer_dir):
        """Build or install libcranvr_vk_layer.so + implicit_layer.d JSON for zero-copy VR slot export."""
        src = Path(layer_dir)
        manifest = src / "cranvr_vk_layer.json"
        if not manifest.is_file():
            raise ValueError(f"missing cranvr_vk_layer.json under {src}")
        prebuilt = src / "libcranvr_vk_layer.so"
        source = src / "cranvr_vk_layer.c"
        if prebuilt.is_file():
            so_path = prebuilt
        elif source.is_file():
            so_path = build / "libcranvr_vk_layer.so"
            subprocess.run([
                "cc", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                source, "-o", so_path, "-lpthread",
            ], check=True)
        else:
            raise ValueError(f"missing libcranvr_vk_layer.so or cranvr_vk_layer.c under {src}")
        self.binary(so_path, "usr/lib/libcranvr_vk_layer.so")
        self.put(manifest, "usr/share/vulkan/implicit_layer.d/cranvr_vk_layer.json")

    def install_steamvr_driver(self, driver_dir):
        """Install cranvr's SteamVR driver (driver.vrdrivermanifest + driver_cranvr.dll) into Wine C:\\cranvr\\steamvr."""
        src = Path(driver_dir)
        manifest = src / "driver.vrdrivermanifest"
        dll = src / "bin/win64/driver_cranvr.dll"
        if not manifest.is_file() or not dll.is_file():
            raise ValueError(f"missing driver.vrdrivermanifest or bin/win64/driver_cranvr.dll under {src}")
        dst = self.root / "prefix/drive_c/cranvr/steamvr"
        shutil.copytree(src, dst, dirs_exist_ok=True)

    def install_openxr_direct(self, runtime_dir):
        """Install BasaltVR OpenXR (C:\\cranvr\\basalt) and OpenComposite (C:\\cranvr\\opencomposite)."""
        src = Path(runtime_dir)
        basalt_dll = src / "basalt_openxr.dll"
        basalt_json = src / "basalt_openxr.json"
        oc_dll = src / "vrclient_x64.dll"
        for req in (basalt_dll, basalt_json, oc_dll):
            if not req.is_file():
                raise ValueError(f"missing {req.name} under {src}")
        self.put(basalt_dll, "prefix/drive_c/cranvr/basalt/basalt_openxr.dll")
        self.put(basalt_json, "prefix/drive_c/cranvr/basalt/basalt_openxr.json")
        self.put(oc_dll, "prefix/drive_c/cranvr/opencomposite/bin/vrclient_x64.dll")
        # OpenVR checks version.txt next to vrclient_x64.dll to validate the runtime directory.
        self.write("prefix/drive_c/cranvr/opencomposite/bin/version.txt", "")

    def install_wts_override(self, dll_path):
        """Install Win64 wtsapi32.dll override from cranvr so SteamVR sees an unlocked session."""
        src = Path(dll_path)
        if not src.is_file():
            raise ValueError(f"missing wtsapi32.dll override: {src}")
        self.put(src, "prefix/drive_c/windows/system32/wtsapi32.dll", overwrite=True)
        self.write("etc/cran-wts-override", "1\n")

    def install_wine_patches(self, patches_dir):
        """Install cranvr's unified Wine 11.10 patched DLLs built by cranvr/scripts/build-wine-linux.sh."""
        src = Path(patches_dir)
        if not src.is_dir():
            raise ValueError(f"missing --wine-patches directory: {src}")
        dll_names = ("wined3d.dll", "wininet.dll", "wtsapi32.dll", "user32.dll", "opengl32.dll")
        installed_dlls = []
        for name in dll_names:
            cand = src / name
            if cand.is_file():
                self.put(cand, f"prefix/drive_c/windows/system32/{name}", overwrite=True)
                installed_dlls.append(name.removesuffix(".dll"))
        unix_so = src / "opengl32.so"
        if unix_so.is_file():
            self.put(unix_so, "usr/lib/wine/x86_64-unix/opengl32.so", overwrite=True)
        if not installed_dlls and not unix_so.is_file():
            raise ValueError(f"no cranvr Wine patched DLLs found under {src}")
        if "wtsapi32" in installed_dlls:
            self.write("etc/cran-wts-override", "1\n")
        self.write("etc/cran-wine-patches", ",".join(installed_dlls) + "\n")

    def audio(self, build, release):
        """Build ALSA loopback capture helper and package snd-aloop + dmix config for speaker or headset audio."""
        vr_audio_bin = self._prebuilt("vr_audio")
        if vr_audio_bin is None:
            vr_audio_bin = build / "vr_audio"
            subprocess.run([
                "cc", "-O2", "-Wall", "-Wextra", "-Werror", HERE / "vr_audio.c",
                "-o", vr_audio_bin, "-lasound",
            ], check=True)
        self.binary(vr_audio_bin, "vr_audio")
        for mod in ("soundcore", "snd", "snd-timer", "snd-pcm", "snd-aloop"):
            self.module(release, mod)
        self.put(self._source("/usr/share/alsa/alsa.conf", required=True), "usr/share/alsa/alsa.conf")
        for sub in ("cards", "pcm", "ctl"):
            cand = self._source("/usr/share/alsa/" + sub)
            if cand is not None and cand.is_dir():
                self.directory("/usr/share/alsa/" + sub)
        self.put(HERE / "asound.conf", "etc/asound.conf", overwrite=True)
        self.write("etc/cran-vr-audio", "1\n")
        self.write("etc/cran-audio-v1", "1\n")

    def vfs_ro(self, build, release):
        """Build read-only CranOS FUSE VFS bridge and package fuse.ko for +vfs=ro containers."""
        vfs_bin = self._prebuilt("vfs_ro")
        if vfs_bin is None:
            vfs_bin = build / "vfs_ro"
            subprocess.run([
                "cc", "-O2", "-Wall", "-Wextra", "-Werror", HERE / "vfs_ro.c",
                "-o", vfs_bin,
            ], check=True)
        self.binary(vfs_bin, "vfs_ro")
        self.module(release, "fuse")
        self.write("etc/cran-vfs-ro-v1", "1\n")
        code = Path(vfs_bin).read_bytes()
        if b"cran-vfs-daemon-v1" in code:
            self.write("etc/cran-vfs-daemon-v1", "1\n")
        if b"cran-document-write-v1" in code:
            self.write("cran-document-write-v1", "1\n")

    def install_dxvk(self, dxvk_dir):
        """Install DXVK Direct3D-over-Vulkan DLLs into the Wine prefix."""
        src = Path(dxvk_dir)
        installed = 0
        for arch, target in (("x64", "prefix/drive_c/windows/system32"),
                             ("x32", "prefix/drive_c/windows/syswow64")):
            arch_dir = src / arch
            if not arch_dir.is_dir():
                continue
            for dll in ("d3d11.dll", "dxgi.dll", "d3d10core.dll", "d3d9.dll"):
                p = arch_dir / dll
                if p.is_file():
                    self.put(p, f"{target}/{dll}", overwrite=True)
                    installed += 1
        if installed == 0:
            raise ValueError(f"no DXVK DLLs found under {src}/x64 or {src}/x32")
        self.write("etc/cran-dxvk", "1\n")

    def software_graphics(self, mesa):
        lib_dir = self._lib_dir()
        libs = ["libGL.so.1", "libGLX_mesa.so.0", "libEGL.so.1", "libEGL_mesa.so.0",
                "libGLU.so.1", "dri/swrast_dri.so"]
        if lib_dir == Path("/usr/lib") or (lib_dir / "gbm/dri_gbm.so").exists():
            libs.append("gbm/dri_gbm.so")
        for lib in libs:
            self.binary(lib_dir / lib, "usr/lib/" + lib)
        galliums = sorted(lib_dir.glob("libgallium-*.so"))
        if lib_dir == Path("/usr/lib") or (self.sysroot is not None and lib_dir == self.sysroot / "usr/lib"):
            gallium, = galliums
            self.binary(gallium, "usr/lib/" + gallium.name)
        else:
            for gallium in galliums:
                self.binary(gallium, "usr/lib/" + gallium.name)
        self.put(self._source("/usr/share/glvnd/egl_vendor.d/50_mesa.json", required=True),
                 "usr/share/glvnd/egl_vendor.d/50_mesa.json")
        self.binary(self._program("glxinfo"), "usr/bin/glxinfo")
        if mesa:
            self.binary(mesa / "lib/libvulkan_lvp.so", "usr/lib/libvulkan_lvp.so")
            self.put(mesa / "share/vulkan/icd.d/lvp_icd.json", "usr/share/vulkan/icd.d/lvp_icd.json")
            self.binary(self._program("vulkaninfo"), "usr/bin/vulkaninfo")

    def wine(self, release, steam, games, fonts, wineserver):
        # Initialize the prefix before importing any Windows program.
        if os.getuid() != 1000:
            raise ValueError("The Wine image needs the guest UID 1000 for its overlay files")
        self.module(release, "overlay")
        self.binary(self._program("wine"), "usr/bin/wine")
        self.icon("wine", "wine")
        self.takes_files("wine", ())
        self.binary(wineserver or self._program("wineserver"), "usr/bin/wineserver")
        lib_dir = self._lib_dir()
        for lib in ("libXext.so.6", "libXi.so.6", "libXcursor.so.1", "libXfixes.so.3", "libXrandr.so.2",
                    "libXinerama.so.1", "libXcomposite.so.1", "libXrender.so.1", "libgnutls.so.30",
                    "libvulkan.so.1", "libdbus-1.so.3", "libunwind.so.8", "libgssapi_krb5.so.2",
                    "libXxf86vm.so.1", "libfontconfig.so.1", "libfreetype.so.6", "libz.so.1", "libudev.so.1",
                    "libwayland-client.so.0", "libwayland-egl.so.1", "libxkbcommon.so.0", "libxkbregistry.so.0"):
            self.binary(lib_dir / lib, "usr/lib/" + lib)
        self.directory("/usr/lib/wine")
        for name in ("nls", "fonts", "winmd"):
            self.directory("/usr/share/wine/" + name)
        self.put(self._source("/usr/share/wine/wine.inf", required=True), "usr/share/wine/wine.inf")
        self.put(HERE / "wine.sh", "apps/wine.sh")
        # Wine registers external faces during prefix creation.
        for font in fonts:
            if font.suffix.lower() != ".ttf" or not font.is_file():
                raise ValueError("Use one trusted TrueType file per --wine-font")
            self.put(font, "usr/share/fonts/extra/" + font.name)
        subprocess.run(["bash", HERE / "prepare.sh", self.root], check=True, timeout=150)
        if steam:
            from steam_client import install, install_game
            client = self.root / "prefix/drive_c/Program Files (x86)/Steam"
            install(steam, client)
            for game in games:
                install_game(game, client)
            self.put(HERE / "steam.sh", "apps/steam.sh")
            self.icon("steam", "steam")
            self.write("apps/steam.x11", "")

    def module(self, release, name):
        prebuilt_ko = self._prebuilt(name + ".ko")
        if prebuilt_ko is not None:
            self.put(prebuilt_ko, name + ".ko")
            return
        modinfo = shutil.which("modinfo")
        if modinfo is None:
            found = host_program("modinfo", required=False)
            if self.prebuilt_dir is not None and found is None:
                # Running inside pkgbuilder with prebuilt modules; modules absent from
                # prebuilt_dir (such as fuse/tun) are built directly into the guest kernel.
                return
            query = [str(found) if found is not None else "modinfo"]
        else:
            query = ["modinfo"]
        if self.modules_root:
            if not re.fullmatch(r"[0-9][a-zA-Z0-9._+-]*", release):
                raise ValueError("invalid module release")
            tree = (self.modules_root / "lib/modules" / release).resolve()
            if not tree.is_relative_to(self.modules_root) or not tree.is_dir():
                raise ValueError(f"missing or invalid guest module tree: {release}")
            query.extend(["-b", str(self.modules_root)])
        module = subprocess.check_output(
            [*query, "-k", release, "-F", "filename", name], text=True).strip()
        if module == "(builtin)":
            return
        if self.modules_root and not Path(module).resolve().is_relative_to(tree):
            raise ValueError(f"module outside the requested guest tree: {name}")
        target = self.root / (name + ".ko")
        if module.endswith(".zst"):
            subprocess.run(["zstd", "-dq", module, "-o", target], check=True)
        else:
            self.put(module, target.name)

    def network(self, build, release, url):
        bridge = self._prebuilt("net")
        if bridge is None:
            bridge = build / "net"
            subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", HERE / "net.c",
                            "-o", bridge], check=True)
        self.binary(bridge, "net")
        self.module(release, "tun")
        self.put(self._source("/etc/ssl/certs/ca-certificates.crt", required=True),
                 "etc/ssl/certs/ca-certificates.crt")
        for tls_bundle in (
            "/etc/ca-certificates/extracted/tls-ca-bundle.pem",
            "/etc/ssl/cert.pem",
        ):
            cand = self._source(tls_bundle)
            if cand is not None and cand.is_file():
                self.put(cand, tls_bundle.lstrip("/"))
        for nss_lib in ("libnss_files.so.2", "libnss_dns.so.2"):
            for lib_rel in ("/usr/lib/" + nss_lib, "/usr/lib/x86_64-linux-gnu/" + nss_lib):
                cand = self._source(lib_rel)
                if cand is not None and cand.is_file():
                    self.binary(cand, "usr/lib/" + nss_lib)
                    break
        self.write("etc/nsswitch.conf", "passwd: files\ngroup: files\nhosts: files dns\n")
        self.write("etc/resolv.conf", "nameserver 10.77.0.1\n")
        if url:
            self.write("url", url + "\n")

    def icon(self, program, name):
        """Add the picture that the dock and the launcher show for a program."""
        picture = program_icon.picture(name, self.sysroot or Path("/"))
        if picture:
            self.target(f"apps/{program}.icon").write_bytes(picture)

    def browser(self, book, article):
        self.put(HERE / "chrome.sh", "apps/chrome.sh")
        self.icon("chrome", "/opt/google/chrome/product_logo_128.png")
        self.takes_files("chrome", CHROME_TYPES)
        chrome = self._source("/opt/google/chrome", required=True)
        self.binary(chrome / "chrome", "opt/google/chrome/chrome")
        self.binary(chrome / "chrome_crashpad_handler", "opt/google/chrome/chrome_crashpad_handler")
        for name in ("chrome_100_percent.pak", "chrome_200_percent.pak", "resources.pak",
                     "icudtl.dat", "v8_context_snapshot.bin", "locales/en-US.pak", "CHROME_VERSION_EXTRA"):
            self.put(chrome / name, f"opt/google/chrome/{name}")
        # Chrome also loads X11, GTK and NSS modules dynamically.
        lib_dir = self._lib_dir()
        for name in ("libX11-xcb.so.1", "libgtk-3.so.0", "libgdk-3.so.0", "libsoftokn3.so",
                     "libfreeblpriv3.so", "libnssckbi.so", "libnss_files.so.2", "libnss_dns.so.2",
                     "libXcursor.so.1", "libXss.so.1", "libxkbcommon-x11.so.0", "libEGL.so.1",
                     "libGLESv2.so.2"):
            self.binary(lib_dir / name, "usr/lib/" + name)
        for lib in lib_dir.glob("libxcb-*.so.[0-9]"):
            self.binary(lib, "usr/lib/" + lib.name)
        self.directory("/usr/share/glib-2.0/schemas")
        self.window_buttons()
        if book:
            self.binary(self._program("kiwix-serve"), "usr/bin/kiwix-serve")
            self.put(book, "library.zim")
            if article:
                self.write("article", article + "\n")

    def calculator(self):
        self.put(HERE / "calc.sh", "apps/calc.sh")
        self.write("apps/calc.x11", "")
        self.binary(self._program("xcalc"), "usr/bin/xcalc")
        for name in ("XCalc", "XCalc-color"):
            self.put(self._source("/usr/share/X11/app-defaults/" + name, required=True),
                     "usr/share/X11/app-defaults/" + name)
        for family in ("75dpi", "misc"):
            self.directory("/usr/share/fonts/" + family)


DEFAULT_VR_TCP_PORT = 9950
DEFAULT_VR_UDP_FIRST = 50000
DEFAULT_VR_UDP_LAST = 50063
RESERVED_VR_PORTS = {5900, 8080}
NAT_EPHEMERAL_START = 32768
NAT_EPHEMERAL_END = 49152


def _valid_vr_port(port):
    return (
        1024 <= port <= 65535
        and port not in RESERVED_VR_PORTS
        and not (NAT_EPHEMERAL_START <= port < NAT_EPHEMERAL_END)
    )


def normalize_vr_peer(spec):
    """Validate and normalize --vr-peer IP[:TCP_PORT[:UDP_FIRST-UDP_LAST]] to match guest_net.rs."""
    parts = spec.split(":")
    if len(parts) not in (1, 2, 3):
        raise ValueError("expected IP, IP:TCP_PORT, or IP:TCP_PORT:UDP_FIRST-UDP_LAST")
    try:
        addr = ipaddress.IPv4Address(parts[0])
    except ValueError as err:
        raise ValueError(f"invalid IPv4 VR peer address: {parts[0]}") from err
    octets = addr.packed
    is_rfc1918 = (
        octets[0] == 10
        or (octets[0] == 172 and 16 <= octets[1] <= 31)
        or (octets[0] == 192 and octets[1] == 168)
    )
    if (
        not is_rfc1918
        or octets in (bytes((10, 77, 0, 1)), bytes((10, 77, 0, 2)))
        or octets[3] in (0, 255)
    ):
        raise ValueError(f"VR peer must be a unicast RFC1918 LAN IPv4 address: {parts[0]}")
    if len(parts) == 1:
        return f"{addr}:{DEFAULT_VR_TCP_PORT}:{DEFAULT_VR_UDP_FIRST}-{DEFAULT_VR_UDP_LAST}"
    if not (parts[1].isascii() and parts[1].isdigit()):
        raise ValueError(f"invalid VR TCP port: {parts[1]}")
    tcp_port = int(parts[1])
    if not _valid_vr_port(tcp_port):
        raise ValueError(f"disallowed VR TCP port: {tcp_port}")
    if len(parts) == 2:
        return f"{addr}:{tcp_port}"
    first_s, sep, last_s = parts[2].partition("-")
    if not sep or not (first_s.isascii() and first_s.isdigit()) or not (last_s.isascii() and last_s.isdigit()):
        raise ValueError(f"invalid VR UDP port range: {parts[2]}")
    first, last = int(first_s), int(last_s)
    if not (1024 <= first <= last <= 65535 and last - first < 64):
        raise ValueError(f"VR UDP port range must span 1..=64 unprivileged ports: {parts[2]}")
    if (
        any(first <= reserved <= last for reserved in RESERVED_VR_PORTS)
        or (first < NAT_EPHEMERAL_END and last >= NAT_EPHEMERAL_START)
    ):
        raise ValueError(f"VR UDP port range overlaps reserved or NAT ports: {parts[2]}")
    return f"{addr}:{tcp_port}:{first}-{last}"


def bind_homes(catalog, bindings):
    """Apply boot-owner grants without copying a profile into the system image."""
    pending = {}
    used = set()
    for binding in bindings:
        name, _, identity = binding.partition("=")
        if not re.fullmatch("[0-9A-Fa-f]{32}", identity) or int(identity, 16) == 0:
            raise ValueError("expected PROGRAM and a nonzero 32-digit hex volume ID")
        if name in pending or identity.lower() in pending.values():
            raise ValueError("each installation and each volume may appear only once")
        pending[name] = identity.lower()
    result = []
    for row in catalog.splitlines():
        image, spec, label = row.split(" ", 2)
        name = spec.split("+")[0]
        identity = pending.get(name)
        if identity:
            used.add(name)
            spec += "+home=" + identity
        result.append(f"{image} {spec} {label}\n")
    if pending.keys() - used:
        raise ValueError("home needs an installed program or shared group")
    return "".join(result)


def audio_release(args):
    """Keep images without a speaker grant or a Wine headset free of ALSA dependencies."""
    if args.audio:
        return args.audio
    if args.cranvr_nvenc_host and (args.wine or args.steam):
        return args.wine or args.web or args.vr_net
    return None


def catalog_for(args):
    """Emit only the grants of the selected installation, repeated across its render modes."""
    rows = []
    modes = []
    if args.direct_gpu:
        modes.append("direct")
    if args.venus:
        modes.append("venus")

    def add(spec, label, *, renderers=(), vr=False, openvr=None, ram=None):
        if args.ram or ram:
            spec += f"+ram={args.ram or ram}"
        if args.vcpus:
            spec += f"+vcpus={args.vcpus}"
        for mode in renderers or (None,):
            options = f"+render={mode}" if mode else ""
            has_vr = False
            if vr and args.vr_bus and mode == "venus":
                options += "+nvenc+vrbus"
                has_vr = True
            elif vr and args.vr_peer:
                if mode == "venus":
                    options += "+nvenc"
                options += "+vr=" + args.vr_peer
                has_vr = True
            if args.audio:
                options += "+audio"
            if openvr and has_vr:
                options += "+openvr=" + openvr
            suffix = f" ({mode.title()})" if len(renderers) > 1 else ""
            if len(label + suffix) > 36:
                raise ValueError("Linux catalog label exceeds 36 characters")
            rows.append(f"desktop {spec}{options} {label}{suffix}\n")

    if not args.no_chrome:
        add("chrome+web" if args.web else "chrome",
            "Google Chrome (Web)" if args.web else "Google Chrome", renderers=modes)
    if args.venus_check:
        add("venuscheck+render=venus", "Venus GPU Check")
    if args.nvenc_probe:
        add("nvencprobe+render=venus+nvenc", "NVENC Guest Probe")
    if args.calculator:
        add("calc", "Calculator")
    if args.wine or args.steam:
        # A Steam image needs only one configuration tool. Leave room for both browser modes.
        add("wine", "Wine configuration", renderers=modes[-1:] if args.steam else modes,
            vr=not args.steam)
    if args.steam:
        spec = "steam+web+ports=27015-27050" if args.web else "steam"
        if args.openxr_direct and args.steamvr_driver and (args.vr_bus or args.vr_peer):
            vr_modes = [m for m in modes if (args.vr_bus and m == "venus") or args.vr_peer]
            non_vr_modes = [m for m in modes if m not in vr_modes]
            if non_vr_modes:
                label = "Steam (CEF sandbox off)" if args.steam_no_cef_sandbox else "Steam for Windows"
                add(spec, label, renderers=non_vr_modes, vr=False)
            if vr_modes:
                oxr_label = "Steam (CEF off, OpenXR)" if args.steam_no_cef_sandbox else "Steam VR (OpenXR)"
                svr_label = "Steam (CEF off, SteamVR)" if args.steam_no_cef_sandbox else "Steam VR (SteamVR)"
                add(spec, oxr_label, renderers=vr_modes, vr=True, openvr="opencomposite")
                add(spec, svr_label, renderers=vr_modes, vr=True, openvr="steamvr")
        else:
            label = "Steam (CEF sandbox off)" if args.steam_no_cef_sandbox else "Steam for Windows"
            add(spec, label, renderers=modes, vr=True)
    if args.share:
        grant = "+web" if args.share_web else ""
        if args.share_steam_ports:
            grant += "+ports=27015-27050"
        label = "Shared web" if args.share_web else "Shared"
        if "steam" in args.share and args.steam_no_cef_sandbox:
            label = "Shared CEF off"
        add(f"shared{grant}", f"{label} {','.join(args.share)}", renderers=modes,
            vr=args.vr_bus and "steam" in args.share)
    if len(rows) > MAX_CATALOG_ENTRIES:
        raise ValueError(f"Linux catalog exceeds {MAX_CATALOG_ENTRIES} entries. Omit optional apps or checks")
    text = bind_homes("".join(rows), args.home)
    if len(text.encode("utf-8")) > MAX_CATALOG_BYTES:
        raise ValueError(f"Linux catalog exceeds {MAX_CATALOG_BYTES} bytes. Omit optional apps or checks")
    return text


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new directory for the image and catalog")
    parser.add_argument("--zim", type=Path, help="a local archive to serve within the browser guest")
    parser.add_argument("--article", help="initial archive path, for example Steam")
    parser.add_argument("--home", action="append", metavar="PROGRAM=ID", default=[],
                        help="bind an existing private volume to one program or shared group (repeatable)")
    parser.add_argument("--share", metavar="PROGRAM,PROGRAM",
                        help="also offer a trusted group in one guest with a shared home and display")
    parser.add_argument("--share-web", action="store_true", help="grant public web access to the whole group")
    parser.add_argument("--share-steam-ports", action="store_true",
                        help="also grant every member of the Steam group ports 27015 through 27050")
    parser.add_argument("--calculator", action="store_true", help="include XCalc as a second client")
    parser.add_argument("--modules-root", type=Path,
                        help="private root with lib/modules/<release> for guest drivers")
    parser.add_argument("--audio", metavar="KERNEL_RELEASE",
                        help="include ALSA loopback and grant local speaker output to non-headset entries")
    parser.add_argument("--web", metavar="KERNEL_RELEASE",
                        help="grant public web access and include the TUN module for this Linux guest release")
    parser.add_argument("--url", help="initial public HTTPS page for --web")
    parser.add_argument("--wine", metavar="KERNEL_RELEASE", help="include Wine and its configuration tool")
    parser.add_argument("--wine-font", type=Path, action="append", default=[],
                        help="register a local TrueType font during Wine setup (repeatable)")
    parser.add_argument("--steam", type=Path, help="trusted Windows Steam directory with a Win64 manifest")
    parser.add_argument("--steam-no-cef-sandbox", action="store_true",
                        help="experimental Wine workaround that disables Steam's internal browser sandbox")
    parser.add_argument("--no-chrome", action="store_true", help="omit Chrome when building for Wine")
    parser.add_argument("--lavapipe", type=Path, help="trusted Mesa package directory containing lib and share")
    parser.add_argument("--direct-gpu", nargs="?", const="", metavar="KERNEL_RELEASE",
                        help="include exclusive NVIDIA support. The kernel defaults to --web, --wine or --vr-net")
    parser.add_argument("--nvenc-worker", type=Path,
                        help="trusted prebuilt cranos_nvenc_worker for --direct-gpu (default: compile from source)")
    parser.add_argument("--ram", type=int, metavar="MIB", help="override guest RAM for each entry")
    parser.add_argument("--vcpus", type=int, choices=range(1, 9), help="guest CPU count for each entry")
    parser.add_argument("--wineserver", type=Path,
                        help="trusted wineserver matching the installed Wine build")
    parser.add_argument("--venus", type=Path,
                        help="trusted Mesa vulkan-virtio directory (lib/libvulkan_virtio.so + share/vulkan/icd.d/virtio_icd.json) for RTX 2070 Venus + Zink")
    parser.add_argument("--venus-core-driver", type=Path,
                        help="trusted 64-bit driver from build_venus.sh for Wayland WebGPU (requires --venus)")
    parser.add_argument("--venus-output", action="store_true",
                        help="mirror eligible compositor frames to an advertised virtual output (requires --venus)")
    parser.add_argument("--venus-check", action="store_true",
                        help="include a Venus Vulkan/Zink hardware check entry in LINUX.CFG (requires --venus)")
    parser.add_argument("--nvenc-probe", action="store_true",
                        help="include a Milestone 7 Vulkan -> NVENC side-channel probe in LINUX.CFG (requires --venus)")
    parser.add_argument("--cranvr-nvenc-host", type=Path,
                        help="optional prebuilt Linux x86_64 cranvr-nvenc-host binary to include for VR streaming (requires --web, --vr-net or --vr-bus)")
    parser.add_argument("--cranvr-vk-layer", type=Path,
                        help="optional directory containing cranvr_vk_layer.c (or libcranvr_vk_layer.so) and cranvr_vk_layer.json (requires --venus or --direct-gpu)")
    parser.add_argument("--steamvr-driver", type=Path,
                        help="optional built cranvr SteamVR driver directory (driver.vrdrivermanifest + bin/win64/driver_cranvr.dll; requires --wine or --steam)")
    parser.add_argument("--openxr-direct", type=Path,
                        help="optional directory containing basalt_openxr.dll, basalt_openxr.json, and OpenComposite vrclient_x64.dll (requires --wine or --steam)")
    parser.add_argument("--wine-wts-dll", type=Path,
                        help="optional prebuilt Win64 wtsapi32.dll override for unlocked SteamVR console sessions (requires --wine or --steam)")
    parser.add_argument("--wine-patches", type=Path,
                        help="optional directory of cranvr-built Wine 11.10 patched DLLs from cranvr/scripts/build-wine-linux.sh (requires --wine or --steam)")
    parser.add_argument("--vr-net", metavar="KERNEL_RELEASE",
                        help="include /mnt/net and tun.ko for scoped offline VR LAN grants without enabling +web")
    parser.add_argument("--vr-bus", action="store_true",
                        help="connect Steam to the CranOS headset session over two Venus guest consoles")
    parser.add_argument("--vr-peer", metavar="IP[:TCP_PORT[:UDP_FIRST-UDP_LAST]]",
                        help="grant one VR peer to --venus or --direct-gpu (requires --cranvr-nvenc-host)")
    parser.add_argument("--dxvk", type=Path,
                        help="trusted DXVK directory (x64/ and optional x32/ d3d11/dxgi/d3d10core/d3d9 DLLs) for Wine/Steam")
    parser.add_argument("--game", type=Path, action="append", default=[],
                        help="one appmanifest file in a trusted Windows library (repeatable, e.g. SteamVR + game)")
    parser.add_argument("--sysroot", type=Path, default=None,
                        help="isolated Arch sysroot staged from mirrors (avoids reading host Arch packages)")
    parser.add_argument("--mirror", action="append", default=[], metavar="URL",
                        help="Arch mirror URL template or local path (repeatable); stages a temporary sysroot")
    parser.add_argument("--mirrorlist", type=Path,
                        help="pacman mirrorlist file for mirror-based sysroot staging")
    parser.add_argument("--repo", action="append", default=[], metavar="REPO",
                        help="repository name for --mirror/--mirrorlist (repeatable; default: core, extra)")
    parser.add_argument("--cache-dir", type=Path,
                        help="optional local package download cache for --mirror/--mirrorlist")
    parser.add_argument("--gpg-dir", type=Path,
                        help="trusted GnuPG home directory for verifying mirror package signatures")
    parser.add_argument("--verify-sig", action="store_true",
                        help="require valid trusted PGP signatures from --gpg-dir for mirror packages")
    parser.add_argument("--prebuilt-dir", type=Path,
                        help="directory of precompiled CranOS guest helpers (x11, wl_headless, .ko)")
    parser.add_argument("--from-host-for-tests", action="store_true",
                        help="test-only: copy packages from the installed host Arch filesystem (/)")
    args = parser.parse_args(argv)
    use_mirror = bool(args.mirror or args.mirrorlist)
    if use_mirror and args.sysroot is not None:
        parser.error("--mirror/--mirrorlist cannot be combined with --sysroot")
    if use_mirror and args.from_host_for_tests:
        parser.error("--mirror/--mirrorlist cannot be combined with --from-host-for-tests")
    if args.from_host_for_tests and args.sysroot is not None and args.sysroot != Path("/"):
        parser.error("--from-host-for-tests cannot be combined with a non-root --sysroot")
    if args.verify_sig and (not use_mirror or args.gpg_dir is None):
        parser.error("--verify-sig requires --mirror/--mirrorlist and --gpg-dir")
    if not use_mirror and (args.repo or args.cache_dir or args.gpg_dir):
        parser.error("--repo, --cache-dir, and --gpg-dir require --mirror or --mirrorlist")
    if args.mirrorlist is not None and not args.mirrorlist.is_file():
        parser.error(f"--mirrorlist file not found: {args.mirrorlist}")
    if args.modules_root and args.direct_gpu is not None:
        parser.error("--direct-gpu requires the installed NVIDIA module tree")
    if args.audio and any(r and r != args.audio for r in (args.web, args.wine, args.vr_net, args.direct_gpu)):
        parser.error("--audio needs the same kernel release as the other guest modules")
    if args.ram is not None and (args.ram % 2 or not 256 <= args.ram <= 8192):
        parser.error("--ram needs an even number of MiB from 256 through 8192")
    if args.direct_gpu is not None:
        args.direct_gpu = args.direct_gpu or args.web or args.wine or args.vr_net or args.audio
        if not args.direct_gpu:
            parser.error("--direct-gpu needs a guest kernel release")
        if any(release and release != args.direct_gpu for release in (args.web, args.wine, args.vr_net)):
            parser.error("--direct-gpu needs the same kernel release as the other guest modules")
    if args.nvenc_worker and not args.direct_gpu:
        parser.error("--nvenc-worker needs --direct-gpu")
    if args.wineserver and not (args.wine or args.steam):
        parser.error("--wineserver needs --wine or --steam")
    for flag, path in (("--wineserver", args.wineserver), ("--nvenc-worker", args.nvenc_worker)):
        if path and not (path.is_file() and os.access(path, os.X_OK)):
            parser.error(f"{flag} needs an executable file: {path}")
    if args.vr_bus:
        if args.vr_peer:
            parser.error("--vr-bus excludes --vr-peer")
        if not args.venus:
            parser.error("--vr-bus needs --venus")
        if not args.steam or not args.cranvr_nvenc_host:
            parser.error("--vr-bus needs --steam and --cranvr-nvenc-host")
    if args.vr_peer:
        if not (args.venus or args.direct_gpu):
            parser.error("--vr-peer needs --venus or --direct-gpu")
        if not args.cranvr_nvenc_host:
            parser.error("--vr-peer needs --cranvr-nvenc-host")
        if not (args.wine or args.steam):
            parser.error("--vr-peer needs --wine or --steam")
        try:
            args.vr_peer = normalize_vr_peer(args.vr_peer)
        except ValueError as error:
            parser.error(str(error))
    if (args.venus or args.direct_gpu) and args.lavapipe:
        parser.error("--lavapipe excludes --venus and --direct-gpu")
    if args.venus_core_driver and not args.venus:
        parser.error("--venus-core-driver needs --venus")
    if args.venus_output and not args.venus:
        parser.error("--venus-output needs --venus")
    if args.venus_check and not args.venus:
        parser.error("--venus-check needs --venus")
    if args.nvenc_probe and not args.venus:
        parser.error("--nvenc-probe needs --venus")
    if args.cranvr_nvenc_host and not args.cranvr_nvenc_host.is_file():
        parser.error(f"missing --cranvr-nvenc-host binary: {args.cranvr_nvenc_host}")
    if args.cranvr_nvenc_host and not (args.web or args.vr_net or args.vr_bus):
        parser.error("--cranvr-nvenc-host needs --web or --vr-net with the guest kernel release")
    if args.cranvr_vk_layer and not (args.venus or args.direct_gpu):
        parser.error("--cranvr-vk-layer needs --venus or --direct-gpu")
    if args.steamvr_driver and not (args.wine or args.steam):
        parser.error("--steamvr-driver needs --wine or --steam")
    if args.openxr_direct and not (args.wine or args.steam):
        parser.error("--openxr-direct needs --wine or --steam")
    if args.wine_wts_dll and not (args.wine or args.steam):
        parser.error("--wine-wts-dll needs --wine or --steam")
    if args.wine_wts_dll and not args.wine_wts_dll.is_file():
        parser.error(f"missing --wine-wts-dll file: {args.wine_wts_dll}")
    if args.wine_patches and not (args.wine or args.steam):
        parser.error("--wine-patches needs --wine or --steam")
    if args.wine_patches and not args.wine_patches.is_dir():
        parser.error(f"missing --wine-patches directory: {args.wine_patches}")
    if args.vr_net and args.web and args.vr_net != args.web:
        parser.error("--vr-net and --web need the same kernel release")
    if args.vr_net and args.wine and args.vr_net != args.wine:
        parser.error("--vr-net and --wine need the same kernel release")
    if args.dxvk and not (args.wine or args.steam):
        parser.error("--dxvk needs --wine or --steam")
    if args.game and not args.steam:
        parser.error("--game needs --steam")
    if args.steam_no_cef_sandbox and not args.steam:
        parser.error("--steam-no-cef-sandbox needs --steam")
    if args.lavapipe and not (args.wine or args.steam):
        parser.error("--lavapipe needs --wine or --steam")
    if args.wine_font and not (args.wine or args.steam):
        parser.error("--wine-font needs --wine or --steam")
    if args.steam and not args.web and not (args.vr_bus and args.wine):
        parser.error("--steam needs --web with the guest kernel release")
    if args.wine and args.web and args.wine != args.web:
        parser.error("--wine and --web need the same kernel release")
    if args.no_chrome and (args.zim or args.url or not (args.wine or args.steam)):
        parser.error("--no-chrome needs a Windows application and excludes --zim and --url")
    if args.url and (not args.web or not re.fullmatch(r"https://[A-Za-z0-9.-]+(/[A-Za-z0-9_.%/-]*)?", args.url)):
        parser.error("--url needs --web and a public HTTPS URL without credentials")
    if args.article and (not args.zim or not re.fullmatch(r"[A-Za-z0-9_./%-]+", args.article)):
        parser.error("--article requires --zim and an encoded article path")
    group = args.share.split(",") if args.share is not None else []
    if args.share_steam_ports and ("steam" not in group or not args.share_web):
        parser.error("--share-steam-ports requires Steam in a --share-web group")
    if args.share_web and (not group or not args.web):
        parser.error("--share-web requires --share and --web")
    if group:
        available = {name for name, enabled in [
            ("chrome", not args.no_chrome), ("calc", args.calculator),
            ("wine", args.wine or args.steam), ("steam", args.steam),
        ] if enabled}
        if len(group) < 2 or len(set(group)) != len(group) or not set(group) <= available:
            parser.error("--share needs distinct installed program names (chrome, calc, wine, steam)")
    args.share = group
    try:
        catalog = catalog_for(args)
    except ValueError as error:
        parser.error(str(error))
    return args, catalog


def mirror_packages_for_args(args) -> list[str]:
    """Return the Arch packages needed to stage a clean mirror sysroot for `build.py` options."""
    pkgs = [
        "glibc", "bash", "coreutils", "util-linux", "iproute2", "kmod",
        "xorg-server-xvfb", "xorg-xkbcomp", "xkeyboard-config", "libx11", "libxrandr",
        "tzdata", "ttf-dejavu", "dbus",
    ]
    if args.web or args.vr_net:
        pkgs.append("ca-certificates")
    if args.venus or args.direct_gpu:
        pkgs.extend(["mesa", "mesa-utils", "libglvnd", "glu", "vulkan-icd-loader", "vulkan-tools", "xorg-xwayland"])
    if args.calculator:
        pkgs.extend(["xorg-xcalc", "xorg-fonts-75dpi", "xorg-fonts-misc"])
    if args.wine or args.steam:
        pkgs.extend(["wine", "mesa", "mesa-utils", "libglvnd", "glu"])
    if audio_release(args):
        pkgs.append("alsa-lib")
    if args.share:
        pkgs.extend(["xfwm4", "xfconf", "xorg-xprop"])
    if not args.no_chrome:
        pkgs.append("google-chrome")
        if args.zim:
            pkgs.append("kiwix-tools")
    return list(dict.fromkeys(pkgs))


def _build_image_from_sysroot(args, catalog, *, sysroot: Path | None, strict_sysroot: bool) -> None:
    if args.out.exists():
        raise SystemExit("output directory already exists")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temporary:
        temp = Path(temporary)
        tree = temp / "tree"
        image = Image(
            tree,
            args.modules_root,
            prebuilt_dir=args.prebuilt_dir,
            sysroot=sysroot,
            strict_sysroot=strict_sysroot,
        )
        image.base(temp)
        if args.venus or args.direct_gpu:
            image.gpu_graphics(temp)
        if args.direct_gpu:
            image.direct_graphics(temp, args.direct_gpu, args.nvenc_worker)
        if args.venus:
            image.venus_graphics(temp, args.venus, args.venus_core_driver)
            if args.venus_output:
                image.binary(build_output(temp), "venus-output")
        net_release = args.web or args.vr_net
        if net_release:
            image.network(
                temp,
                net_release,
                None if (args.no_chrome or not args.web) else args.url or "https://example.org/",
            )
        if not args.no_chrome:
            image.browser(args.zim, args.article)
            if args.venus or args.direct_gpu:
                # ANGLE loads the package's Vulkan loader beside the Chrome binary.
                image.put(image._source("/opt/google/chrome/libvulkan.so.1", required=True),
                          "opt/google/chrome/libvulkan.so.1")
        if args.nvenc_probe:
            image.nvenc_probe(temp)
        if args.cranvr_nvenc_host:
            image.binary(args.cranvr_nvenc_host, "usr/bin/cranvr-nvenc-host")
        if args.cranvr_vk_layer:
            image.install_cranvr_vk_layer(temp, args.cranvr_vk_layer)
        if args.calculator:
            image.calculator()
        if args.wine or args.steam:
            if not (args.venus or args.direct_gpu):
                image.software_graphics(args.lavapipe)
            image.wine(args.wine or args.web, args.steam, args.game, args.wine_font, args.wineserver)
            if args.dxvk:
                image.install_dxvk(args.dxvk)
            if args.steamvr_driver:
                image.install_steamvr_driver(args.steamvr_driver)
            if args.openxr_direct:
                image.install_openxr_direct(args.openxr_direct)
            if args.wine_patches:
                image.install_wine_patches(args.wine_patches)
            wts_dll = args.wine_wts_dll
            if not wts_dll and args.steamvr_driver:
                bundled_wts = args.steamvr_driver / "bin/win64/wtsapi32.dll"
                if bundled_wts.is_file():
                    wts_dll = bundled_wts
            if wts_dll:
                image.install_wts_override(wts_dll)
        if release := audio_release(args):
            image.audio(temp, release)
        if args.steam_no_cef_sandbox:
            print("Warning: Steam will run without its internal CEF sandbox in this image")
            image.write("steam-no-cef-sandbox", "1\n")
        if args.share:
            image.shared_session(args.share)
        image.open_links(temp)
        image.messages(temp)
        files = sum(p.stat().st_size for p in tree.rglob("*") if p.is_file())
        size = files + max(192 << 20, files // 8)
        result = temp / "output"
        result.mkdir()
        disk = result / "desktop.img"
        with disk.open("xb") as f:
            f.truncate((size + (1 << 20) - 1) // (1 << 20) * (1 << 20))
        subprocess.run([str(host_program("mkfs.ext4")), "-q", "-F", "-d", tree, disk], check=True)
        (result / "LINUX.CFG").write_text(catalog)
        result.rename(args.out)
        print(f"Wrote {args.out} with a {disk.name} image and LINUX.CFG")


def main():
    args, catalog = parse_args()
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise SystemExit("build on an x86_64 Linux machine (pass --mirror or --sysroot to avoid host Arch dependencies)")
    if args.mirror or args.mirrorlist is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="cranos-mirror-sysroot-", dir=args.out.parent) as tmp_root:
            staged = Path(tmp_root) / "sysroot"
            try:
                mirror_sysroot.stage_sysroot(
                    mirror_packages_for_args(args),
                    staged,
                    mirrors=args.mirror or None,
                    mirrorlist=args.mirrorlist,
                    repos=args.repo or mirror_sysroot.DEFAULT_REPOS,
                    cache_dir=args.cache_dir,
                    verify_sig=args.verify_sig,
                    gpg_dir=args.gpg_dir,
                )
            except mirror_sysroot.MirrorSysrootError as err:
                raise SystemExit(str(err)) from err
            _build_image_from_sysroot(args, catalog, sysroot=staged, strict_sysroot=True)
            return

    sysroot = args.sysroot
    if sysroot is None or sysroot == Path("/"):
        if not args.from_host_for_tests:
            print(
                "note: copying installed host packages from / is for tests only; "
                "use the CranOS App Installer or pass --mirror / --sysroot "
                "(pass --from-host-for-tests to silence this note)",
                file=sys.stderr,
            )
        _build_image_from_sysroot(args, catalog, sysroot=None, strict_sysroot=False)
    else:
        _build_image_from_sysroot(args, catalog, sysroot=sysroot, strict_sysroot=True)


if __name__ == "__main__":
    main()
