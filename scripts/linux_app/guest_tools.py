#!/usr/bin/env python3
"""Pack the programs that CranOS itself runs in a Linux guest.

The kernel holds this archive. It appends the archive to the start disk of each program guest. The
first program of the guest puts the tools over the copies in the image (`guest_tools.c`). So an
update of CranOS reaches the programs in every installed image. Each boot slot has its own tools.

The same sources and the same compiler give the same bytes. The kernel makes the templates of the
images again when these bytes change.
"""
import argparse
import gzip
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

from build import (BACKEND_SERVICE, CHROME_TYPES, DEFAULT_XKB_SPEC, GTK3_NO_BUTTONS, GTK4_NO_BUTTONS, LINK_DEFAULTS,
                   LINK_ENTRY, LOOK_SERVICE, MESSAGE_SERVICE, NO_BUTTONS, PORTAL, PORTAL_BACKEND, PORTALS,
                   build_compositor, build_look, build_notify, fnv1a64, resolve_real_xkbcomp)

HERE = Path(__file__).resolve().parent
# The oldest C library in an installed image. A tool with libraries can use nothing newer.
IMAGE_GLIBC = (2, 38)
# Tools without libraries. They are one program with many names.
STATIC = ("guest_tools", "vfs_ro", "cranos_root", "cranos_init", "cranos_snap_wait", "cranos_zygote", "xdg_open",
          "net", "xkbcomp_cache", "cranos_commands")
# The commands of the start scripts that an image from an early builder lacks. launch.sh looks for a
# command in the image first.
COMMANDS = ("insmod", "rm", "umount")
# Tools that use the libraries of the image. The guest starts each one once before it takes it.
# Each one goes into an image that has the second file.
BUS = "usr/bin/dbus-daemon"
GIO = "usr/lib/libgio-2.0.so.0"
DYNAMIC = {"x11": "x11", "wl_headless": "wl_headless", "cranos_notify": BUS, "cranos_look": GIO,
           "vr_audio": "vr_audio"}
# Each file of the image with its source. An image without the last entry does not get the file.
SCRIPTS = {
    "launch.sh": ("launch.sh", "launch.sh"),
    "session.sh": ("session.sh", "session.sh"),
    "open_again.sh": ("open_again.sh", "session.sh"),
    "apps/shared.sh": ("shared.sh", "apps/shared.sh"),
    # The session script of an earlier image gave Chrome its later files. This is one pair of scripts.
    "apps/chrome.sh": ("chrome.sh", "apps/chrome.sh"),
}
# The types of the files that Chrome takes. The guest opens a later file only with this list.
TYPES = {"apps/chrome.open": (CHROME_TYPES, "apps/chrome.sh")}
# launch.sh gives the first file to an image with the font settings of an earlier builder. The last one
# has the settings of ALSA for the programs of a guest with sound.
TEXTS = {
    "cranos/fonts.conf": ("fonts.conf", "launch.sh"),
    "cranos/bus.conf": ("bus.conf", BUS),
    "etc/asound.conf": ("asound.conf", "vr_audio"),
}
# A click on a link goes to the desktop. launch.sh adds this folder to an image that has no program
# of CranOS for links.
LINKS = {
    "cranos/share/applications/cranos-open.desktop": LINK_ENTRY,
    "cranos/share/applications/mimeapps.list": LINK_DEFAULTS,
}


def dconf_file(texts):
    """Return a dconf database with these texts (a GVDB file: header, hash table with one bucket, items)."""
    table = 24
    end = table + 8 + 4 + 24 * len(texts)
    items, rest = b"", b""
    for key, value in texts.items():
        name, data = key.encode(), value.encode() + b"\0\0s"
        number = 5381
        for byte in name:
            number = (number * 33 + byte) & 0xffffffff
        name_at = end + len(rest)
        value_at = -(-(name_at + len(name)) // 8) * 8
        items += struct.pack("<3IHcx2I", number, 0xffffffff, name_at, len(name), b"v", value_at, value_at + len(data))
        rest += name.ljust(value_at - name_at, b"\0") + data
    return struct.pack("<6I", 0x72615647, 0x746e6169, 0, 0, table, end) + struct.pack("<3I", 0, 1, 0) + items + rest


# The desktop draws the title bar, so a program that draws one of its own puts no buttons there.
# launch.sh gives these defaults to each program. A value in the home of a person stays in effect.
# GTK reads settings.ini. GSettings keeps its values in dconf, or in a file when the image has no dconf.
TITLE_BARS = {
    "cranos/window/gtk-3.0/settings.ini": GTK3_NO_BUTTONS.encode(),
    "cranos/window/gtk-4.0/settings.ini": GTK4_NO_BUTTONS.encode(),
    "cranos/window/gsettings": f"[org/gnome/desktop/wm/preferences]\nbutton-layout='{NO_BUTTONS}'\n".encode(),
    "cranos/window/dconf-profile": b"user-db:user\nservice-db:cranos_look\nfile-db:/mnt/cranos/window/dconf\n",
    "cranos/window/dconf": dconf_file({"/org/gnome/desktop/wm/preferences/button-layout": NO_BUTTONS}),
    # GTK 3 has its dark colors inside. An image without a theme of this name takes them from here.
    "cranos/window/themes/Adwaita-dark/gtk-3.0/gtk.css":
        b'@import url("resource:///org/gtk/libgtk/theme/Adwaita/gtk-contained-dark.css");\n',
}
# GTK 3 does not ask a portal. It follows these values of dconf. guest_tools.c shows one of the files to dconf
# as the database "cranos_look". The names are the answers of the desktop.
LOOKS = {
    f"look-{answer}": dconf_file({f"/org/gnome/desktop/interface/{key}": value for key, value in
                                  (("color-scheme", scheme), ("gtk-theme", theme))})
    for answer, scheme, theme in ((1, "prefer-dark", "Adwaita-dark"), (2, "default", "Adwaita"))
}
# The session bus starts these programs. A portal of the image keeps its name, so the service of CranOS for
# this name goes only into an image without the file after the "!". Both services need their tool.
REAL_PORTAL = "usr/share/dbus-1/services/org.freedesktop.portal.Desktop.service"
SERVICES = {
    "org.freedesktop.Notifications": (MESSAGE_SERVICE, BUS),
    "org.freedesktop.portal.Desktop": (LOOK_SERVICE, f"cranos_look !{REAL_PORTAL}"),
    PORTAL_BACKEND: (BACKEND_SERVICE, "cranos_look"),
}
# launch.sh shows this folder to a portal of the image.
PORTAL_FILES = {
    "cranos/window/xdg-desktop-portal/portals/cranos.portal": PORTAL.encode(),
    "cranos/window/xdg-desktop-portal/portals.conf": PORTALS.encode(),
}
# The first keyboard table of each X server (xkbcomp_cache.c). An image with its own copy keeps it.
KEYBOARD = "usr/bin/xkbcomp !etc/xkb-cache/default.meta"
# The X server that runs in the common Linux (x_server.h). The first program of a guest gives it the rest.
X_SERVER = "tools/xserver"
XKB_RULES = "usr/share/X11/xkb/rules/evdev"
# What compile_tools() makes.
PROGRAMS = ("cranos_tools", *DYNAMIC, "init", "keyboard", "fresh_screen")
# The start scripts look for a marker before they use a feature. It comes with the tool.
MARKERS = {
    "etc/cran-vfs-ro-v1": "vfs_ro",
    "etc/cran-vfs-daemon-v1": "vfs_ro",
    "cran-document-write-v1": "vfs_ro",
    "etc/cran-wait-socket-v1": "cranos_snap_wait",
    "etc/cran-init-v1": "launch.sh",
    "etc/cran-restored-windows-v1": "wl_headless",
    "etc/cran-x11-randr-v1": "x11",
}
FLAGS = ("-O2", "-Wall", "-Wextra", "-Werror", "-Wl,--build-id=none", "-s")


def run(*command, cwd=HERE):
    subprocess.run([str(part) for part in command], cwd=cwd, check=True)


def compile_static(temp):
    """Return the program that holds the tools without libraries."""
    objects = []
    for name in STATIC:
        objects.append(temp / f"{name}.o")
        run("cc", *FLAGS, f"-Dmain={name}_main", "-ffunction-sections", "-fdata-sections", "-c", f"{name}.c",
            "-o", objects[-1])
    run("cc", *FLAGS, "-static", "-Wl,--gc-sections", "cranos_tools.c", *objects, "-o", temp / "cranos_tools")
    return temp / "cranos_tools"


def compile_tools(temp):
    """Return the bytes of each program by its name."""
    compile_static(temp)
    run("cc", *FLAGS, "-Wl,--as-needed", "x11.c", "-o", temp / "x11", "-lX11", "-lXtst", "-lXdamage", "-lXext")
    build_compositor(temp, FLAGS)
    build_notify(temp, FLAGS)
    build_look(temp, FLAGS)
    run("cc", *FLAGS, "-Wl,--as-needed", "vr_audio.c", "-o", temp / "vr_audio", "-lasound")
    run("cc", "-Os", "-ffreestanding", "-fno-stack-protector", "-static", "-nostdlib", "-mstackrealign",
        "-Wl,--build-id=none", "-s", "cranos_builder_init.c", "-o", temp / "init", cwd=HERE.parent)
    run("cc", *FLAGS, "-shared", "-fPIC", "-fvisibility=hidden", "fresh_screen.c", "-o", temp / "fresh_screen")
    for name in (*DYNAMIC, "fresh_screen"):
        check_glibc(temp / name)
    compile_keyboard(temp / "keyboard")
    return {name: (temp / name).read_bytes() for name in PROGRAMS}


def compile_keyboard(out):
    """Write the table that an X server asks for at its start."""
    command = resolve_real_xkbcomp()
    if not command.is_file():
        raise SystemExit("The guest tools need xkbcomp and its data (x11-xkb-utils and xkb-data).")
    table = out.with_suffix(".xkm")
    subprocess.run([command, "-w", "1", "-R/usr/share/X11/xkb", "-xkm", "-", table], input=DEFAULT_XKB_SPEC.encode(),
                   check=True)
    os.replace(table, out)


def check_glibc(path):
    needs = subprocess.run(["readelf", "--version-info", path], capture_output=True, text=True, check=True).stdout
    newest = max(tuple(map(int, version.split("."))) for version in re.findall(r"GLIBC_([0-9.]+)", needs))
    if newest[:2] > IMAGE_GLIBC:
        raise SystemExit(f"{path.name} needs glibc {newest}. An installed image can have {IMAGE_GLIBC}.")


def entries(programs, x_server=None):
    """Return each entry of the archive as its name with its bytes and mode. `x_server` is a folder of
    scripts/x_server/build.py. Without it each session starts the X server of its image."""
    lines = []
    files = {"init": (programs["init"], 0o100755), "tools/cranos_tools": (programs["cranos_tools"], 0o100755)}
    places = {name: name for name in STATIC if name not in ("xdg_open", "xkbcomp_cache", "cranos_commands")}
    # The start script cannot work without this program, so each image with the script gets it.
    places["cranos_root"] = "launch.sh"
    # An image from an older builder has only the start script. This program starts a session without a shell.
    places["cranos_init"] = "launch.sh"
    places |= {f"cranos/commands/{name}": "launch.sh" for name in COMMANDS} | {"cranos/bin/xdg-open": "launch.sh"}
    places["cranos/xkb/xkbcomp"] = KEYBOARD
    for path, need in places.items():
        files[f"tools/{path}"] = (b"/tools/cranos_tools", 0o120777)
        if path != "guest_tools":
            lines.append(f"{path} {need}")
    for name, need in DYNAMIC.items():
        files[f"tools/{name}"] = (programs[name], 0o100755)
        lines.append(f"{name} {need} test")
    for path, (source, need) in SCRIPTS.items():
        files[f"tools/{path}"] = ((HERE / source).read_bytes(), 0o100755)
        lines.append(f"{path} {need}")
    for path, (source, need) in TEXTS.items():
        files[f"tools/{path}"] = ((HERE / source).read_bytes(), 0o100644)
        lines.append(f"{path} {need}")
    for path, (types, need) in TYPES.items():
        files[f"tools/{path}"] = ("".join(t + "\n" for t in types).encode(), 0o100644)
        lines.append(f"{path} {need}")
    for path, text in LINKS.items():
        files[f"tools/{path}"] = (text.encode(), 0o100644)
        lines.append(f"{path} launch.sh")
    for path, data in (TITLE_BARS | PORTAL_FILES).items():
        files[f"tools/{path}"] = (data, 0o100644)
        lines.append(f"{path} {'cranos_look' if path in PORTAL_FILES else 'launch.sh'}")
    for name, data in LOOKS.items():
        files[f"tools/{name}"] = (data, 0o100644)
    for name, (text, need) in SERVICES.items():
        files[f"tools/cranos/bus/{name}.service"] = (text.encode(), 0o100644)
        lines.append(f"cranos/bus/{name}.service {need}")
    files["tools/cranos/fresh_screen.so"] = (programs["fresh_screen"], 0o100644)
    lines.append("cranos/fresh_screen.so usr/bin/Xvfb")
    spec, table = DEFAULT_XKB_SPEC.encode(), programs["keyboard"]
    meta = f"{len(table)} {fnv1a64(table):016x} {len(spec)} {fnv1a64(spec):016x}\n".encode()
    for name, data in ("spec", spec), ("xkm", table), ("meta", meta):
        files[f"tools/cranos/xkb/default.{name}"] = (data, 0o100644)
        lines.append(f"cranos/xkb/default.{name} {KEYBOARD}")
        if x_server:
            files[f"{X_SERVER}/mnt/cranos/xkb/default.{name}"] = (data, 0o100644)
    if x_server:
        files[f"{X_SERVER}/bin/Xvfb"] = ((x_server / "Xvfb").read_bytes(), 0o100755)
        files[f"{X_SERVER}/licenses.txt"] = ((x_server / "licenses.txt").read_bytes(), 0o100644)
        files[f"{X_SERVER}/{XKB_RULES}"] = (Path("/", XKB_RULES).read_bytes(), 0o100644)
        # The xkbcomp of the image needs its libraries.
        files |= {f"{X_SERVER}/{name}": (b"usr/lib", 0o120777) for name in ("lib", "lib64")}
    for path, tool in MARKERS.items():
        files[f"tools/{path}"] = (b"1\n", 0o100644)
        lines.append(f"{path} {tool}")
    files["tools/list"] = (("\n".join(lines) + "\n").encode(), 0o100644)
    folders = {str(parent) for name in files for parent in Path(name).parents if str(parent) != "."}
    return files | {name: (b"", 0o040755) for name in folders}


def archive(files):
    """Write the format of an initramfs. The owner, the time and the order are fixed."""
    out = bytearray()
    for number, name in enumerate([*sorted(files), "TRAILER!!!"], 1):
        data, mode = files.get(name, (b"", 0))
        links = 2 if mode & 0o170000 == 0o040000 else 1
        fields = (number, mode, 0, 0, links, 0, len(data), 0, 0, 0, 0, len(name) + 1, 0)
        out += b"070701" + b"".join(b"%08X" % field for field in fields) + name.encode() + b"\0"
        out += b"\0" * (-len(out) % 4) + data
        out += b"\0" * (-len(data) % 4)
    return bytes(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--x-server", type=Path, help="folder with the result of scripts/x_server/build.py")
    args = parser.parse_args()
    out = args.out.resolve()
    if sys.platform != "linux" or os.uname().machine != "x86_64":
        raise SystemExit("The guest tools need a compiler for x86-64 Linux.")
    with tempfile.TemporaryDirectory(prefix="cranos-tools-") as directory:
        plain = archive(entries(compile_tools(Path(directory)), args.x_server))
    packed = gzip.compress(plain, 9, mtime=0)
    out.parent.mkdir(parents=True, exist_ok=True)
    # The kernel build looks at the time of the file. Equal bytes must not start it again.
    if not out.is_file() or out.read_bytes() != packed:
        fresh = out.with_name(out.name + ".new")
        fresh.write_bytes(packed)
        os.replace(fresh, out)
    print(f"{out}: {len(packed)} bytes, {len(plain)} in the guest")


if __name__ == "__main__":
    main()
