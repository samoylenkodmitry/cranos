#!/usr/bin/env python3
"""The programs of a guest learn the look of the desktop. The test needs dbus-daemon, gdbus and GIO.

A file takes the place of the desktop. The test asks the program as GTK does. With xdg-desktop-portal
installed it also asks a real portal that takes the settings from this program.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from guest_tools import PORTAL_BACKEND, PORTAL_FILES

HERE = Path(__file__).resolve().parent
OBJECT = "/org/freedesktop/portal/desktop"
FRONT = ("org.freedesktop.portal.Desktop", "org.freedesktop.portal.Settings")
BACK = ("org.freedesktop.impl.portal.desktop.cranos", "org.freedesktop.impl.portal.Settings")
LOOK = "org.freedesktop.appearance"
GNOME = "org.gnome.desktop.interface"
WINDOWS = "org.gnome.desktop.wm.preferences"
SCHEMAS = """<schemalist>
<enum id="look"><value nick="default" value="0"/><value nick="prefer-dark" value="1"/>
<value nick="prefer-light" value="2"/></enum>
<schema id="org.gnome.desktop.interface" path="/org/gnome/desktop/interface/">
<key name="color-scheme" enum="look"><default>'default'</default></key>
<key name="cursor-size" type="i"><default>24</default></key>
<key name="font-name" type="s"><default>'Sans 11'</default></key></schema>
<schema id="org.gnome.desktop.wm.preferences" path="/org/gnome/desktop/wm/preferences/">
<key name="button-layout" type="s"><default>'appmenu:close'</default></key></schema>
</schemalist>"""


def ask(who, method, *args):
    done = subprocess.run(["gdbus", "call", "--session", "--timeout", "5", "--dest", who[0], "--object-path", OBJECT,
                           "--method", f"{who[1]}.{method}", *args], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else done.stderr.strip()


def wait(ready, label, seconds=10):
    end = time.monotonic() + seconds
    while not ready():
        assert time.monotonic() < end, label
        time.sleep(0.1)


class Watch:
    """The signals of a service in a file."""

    def __init__(self, who, path):
        self.path = path
        self.run = subprocess.Popen(["gdbus", "monitor", "--session", "--dest", who[0], "--object-path", OBJECT],
                                    stdout=path.open("w"))
        wait(lambda: "is owned by" in path.read_text(), "gdbus does not listen")

    def sees(self, text):
        wait(lambda: text in self.path.read_text(), f"no signal {text!r}: {self.path.read_text()}")

    def end(self):
        self.run.kill()
        self.run.wait()
        return self.path.read_text()


def check(tool, root):
    look, home = root / "look", root / "home/gtk-4.0"
    home.mkdir(parents=True)
    look.write_text("7")
    # An older desktop does not know the question.
    assert subprocess.run([tool]).returncode == 1
    assert subprocess.run([tool, "--self-test"]).returncode == 0
    assert subprocess.run([tool, "--other"]).returncode == 64

    look.write_text("2")
    service = subprocess.Popen([tool])
    wait(lambda: ask(FRONT, "ReadOne", LOOK, "color-scheme") == "(<uint32 2>,)", "the service does not start")
    assert ask(FRONT, "Read", LOOK, "color-scheme") == "(<<uint32 2>>,)"
    assert "uint32 2" in ask(("org.freedesktop.portal.Desktop", "org.freedesktop.DBus.Properties"), "Get",
                             "org.freedesktop.portal.Settings", "version")
    assert "Requested setting not found" in ask(FRONT, "ReadOne", LOOK, "nothing")
    # GTK 4 takes each setting from a portal that answers. It must not get its buttons back.
    everything = ask(FRONT, "ReadAll", "['org.gnome.*', 'org.freedesktop.appearance']")
    assert "'button-layout': <':appmenu'>" in everything, everything
    assert "'text-scaling-factor': <1.0>" in everything and "'color-scheme': <uint32 2>" in everything, everything
    assert "org.gnome" not in ask(FRONT, "ReadAll", f"['{LOOK}']")
    assert ask(FRONT, "ReadAll", "['org.kde.*']") == "(@a{sa{sv}} {},)"

    signals = Watch(FRONT, root / "signals")
    look.write_text("1")
    signals.sees("SettingChanged ('org.freedesktop.appearance', 'color-scheme', <uint32 1>)")
    assert ask(FRONT, "ReadOne", LOOK, "color-scheme") == "(<uint32 1>,)"
    # A desktop without an answer changes nothing.
    look.write_text("0")
    time.sleep(2.5)
    assert ask(FRONT, "ReadOne", LOOK, "color-scheme") == "(<uint32 1>,)"
    assert signals.end().count("'org.freedesktop.appearance'") == 1
    service.kill()
    service.wait()

    # The choice of the person in the home stays.
    (home / "settings.ini").write_text("[Settings]\ngtk-decoration-layout=close:\ngtk-font-name=Serif 14\n")
    look.write_text("2")
    service = subprocess.Popen([tool])
    wait(lambda: ask(FRONT, "ReadOne", WINDOWS, "button-layout") == "(<'close:'>,)", "the choice of the person is lost")
    assert "'font-name': <'Serif 14'>" in ask(FRONT, "ReadAll", "[]")
    service.kill()
    service.wait()

    # An image with the schemas of GNOME has more settings. The person changes one while a program runs.
    schemas = root / "data/glib-2.0/schemas"
    schemas.mkdir(parents=True)
    (schemas / "test.gschema.xml").write_text(SCHEMAS)
    subprocess.run(["glib-compile-schemas", "--strict", schemas], check=True)
    keyfile = root / "home/glib-2.0/settings/keyfile"
    keyfile.parent.mkdir(parents=True)
    keyfile.write_text("[org/gnome/desktop/interface]\nfont-name='Mono 9'\n")
    service = subprocess.Popen([tool])
    wait(lambda: ask(FRONT, "ReadOne", GNOME, "font-name") == "(<'Mono 9'>,)", "GSettings has another font")
    assert ask(FRONT, "ReadOne", GNOME, "cursor-size") == "(<24>,)"
    assert ask(FRONT, "ReadOne", WINDOWS, "button-layout") == "(<'close:'>,)"
    signals = Watch(FRONT, root / "own-signals")
    keyfile.write_text("[org/gnome/desktop/interface]\nfont-name='Mono 9'\ncolor-scheme='prefer-dark'\n")
    signals.sees("SettingChanged ('org.freedesktop.appearance', 'color-scheme', <uint32 1>)")
    look.write_text("1")
    time.sleep(1.5)
    look.write_text("2")
    time.sleep(1.5)
    assert ask(FRONT, "ReadOne", LOOK, "color-scheme") == "(<uint32 1>,)", "the choice of the person is lost"
    assert signals.end().count("'org.freedesktop.appearance'") == 1
    keyfile.unlink()
    service.kill()
    service.wait()
    print("PASS a program learns the look of the desktop and each change", flush=True)

    service = subprocess.Popen([tool, "--backend"])
    wait(lambda: ask(BACK, "Read", LOOK, "color-scheme") == "(<uint32 2>,)", "the service for a portal does not start")
    portal = next((path for path in map(Path, ("/usr/libexec/xdg-desktop-portal", "/usr/lib/xdg-desktop-portal"))
                   if path.is_file()), None)
    if portal:
        os.environ.update(XDG_CONFIG_DIRS=str(root), XDG_DATA_DIRS=f"/usr/share:{root}")
        for name, text in PORTAL_FILES.items():
            path = root / Path(name).relative_to("cranos/window")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text)
        front = subprocess.Popen([portal])
        wait(lambda: ask(FRONT, "ReadOne", LOOK, "color-scheme") == "(<uint32 2>,)", "the portal has another answer")
        signals = Watch(FRONT, root / "portal-signals")
        look.write_text("1")
        signals.sees("SettingChanged ('org.freedesktop.appearance', 'color-scheme', <uint32 1>)")
        signals.end()
        front.kill()
        front.wait()
        print("PASS a portal of the image keeps its name and gives the look of the desktop", flush=True)
    else:
        print("SKIP xdg-desktop-portal is not installed", flush=True)
    service.kill()
    service.wait()


def main():
    if len(sys.argv) == 3:
        return check(Path(sys.argv[1]), Path(sys.argv[2]))
    if not all(map(shutil.which, ("dbus-run-session", "gdbus"))):
        return print("SKIP dbus-run-session or gdbus is not installed")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        flags = subprocess.check_output(["pkg-config", "--cflags", "--libs", "gio-2.0"], text=True).split()
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-DCRANOS_TEST", HERE / "cranos_look.c", *flags,
                        "-o", root / "cranos_look"], check=True)
        env = {"PATH": os.environ["PATH"], "HOME": directory, "XDG_CONFIG_HOME": f"{directory}/home",
               "CRANOS_TEST_LOOK": f"{directory}/look", "GSETTINGS_BACKEND": "keyfile",
               "XDG_DATA_DIRS": f"{directory}/data"}
        # The bus of the test starts no service of this computer.
        (root / "bus.conf").write_text("<busconfig><type>session</type><listen>unix:tmpdir=/tmp</listen>"
                                       "<policy context='default'><allow send_destination='*' eavesdrop='true'/>"
                                       "<allow eavesdrop='true'/><allow own='*'/>"
                                       "</policy></busconfig>")
        subprocess.run(["dbus-run-session", f"--config-file={root}/bus.conf", "--", sys.executable, "-B", __file__, root / "cranos_look", root],
                       env=env, check=True)


if __name__ == "__main__":
    main()
