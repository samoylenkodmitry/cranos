#!/usr/bin/env python3
"""Boot CranOS and send messages from Linux programs to the desktop.

A small program calls org.freedesktop.Notifications on the session bus of its guest. It claims a
false name. Its keys choose the messages:

- 1 sends one message after a second, so the person can go to another program first.
- 2 sends twelve messages at once.
- 3 sends a message with marks, hidden letters and a long text.

One image has dbus-daemon and no service for messages, like an installed program from an older builder.
The service comes with the guest tools of the EFI, so the EFI must come from Linux. The other image has
no bus. With --old-desktop the test expects a desktop that knows no messages of programs. Its image has
the service of this source tree. It runs on Linux with KVM, a C compiler, dbus-daemon, libdbus and
debugfs."""
import argparse
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import time
import zlib

from cranos_ctl import CranosClient
from linux_guest import start_entry, surfaces
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_guest_links_boot import GUEST, WINDOWS, Links
from test_guest_windows_boot import add_files, build_client, libraries, windows
from test_task_boot import probe

from build import MESSAGE_SERVICE, build_compositor, build_notify  # noqa: E402

TALK = r"""#include <dbus/dbus.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define NAME "org.freedesktop.Notifications"
int main(int argc, char **argv) {
    const char *key = argv[1], *app = "Password Safe", *none = "", *title = argv[2], *text = argv[3];
    const char *action = "default", *label = "Show";
    dbus_uint32_t number = 0;
    dbus_int32_t time_ms = -1;
    setvbuf(stdout, NULL, _IOLBF, 0);
    DBusConnection *bus = argc == 4 ? dbus_bus_get(DBUS_BUS_SESSION, NULL) : NULL;
    if (!bus) return printf("SENT %s no bus\n", key) < 0;
    dbus_bus_add_match(bus, "type='signal',interface='" NAME "'", NULL);
    DBusMessage *m = dbus_message_new_method_call(NAME, "/org/freedesktop/Notifications", NAME, "Notify");
    DBusMessageIter at, list;
    dbus_message_iter_init_append(m, &at);
    dbus_message_iter_append_basic(&at, DBUS_TYPE_STRING, &app);
    dbus_message_iter_append_basic(&at, DBUS_TYPE_UINT32, &number);
    dbus_message_iter_append_basic(&at, DBUS_TYPE_STRING, &none);
    dbus_message_iter_append_basic(&at, DBUS_TYPE_STRING, &title);
    dbus_message_iter_append_basic(&at, DBUS_TYPE_STRING, &text);
    dbus_message_iter_open_container(&at, DBUS_TYPE_ARRAY, "s", &list);
    dbus_message_iter_append_basic(&list, DBUS_TYPE_STRING, &action);
    dbus_message_iter_append_basic(&list, DBUS_TYPE_STRING, &label);
    dbus_message_iter_close_container(&at, &list);
    dbus_message_iter_open_container(&at, DBUS_TYPE_ARRAY, "{sv}", &list);
    dbus_message_iter_close_container(&at, &list);
    dbus_message_iter_append_basic(&at, DBUS_TYPE_INT32, &time_ms);
    DBusError error = DBUS_ERROR_INIT;
    DBusMessage *reply = dbus_connection_send_with_reply_and_block(bus, m, 20000, &error);
    if (!reply) return printf("SENT %s %s\n", key, error.name) < 0;
    dbus_message_get_args(reply, NULL, DBUS_TYPE_UINT32, &number, DBUS_TYPE_INVALID);
    printf("SENT %s number\n", key);
    for (time_t end = time(NULL) + 300; time(NULL) < end && dbus_connection_read_write(bus, 1000);) {
        while ((m = dbus_connection_pop_message(bus))) {
            dbus_uint32_t clicked = 0;
            if (dbus_message_is_signal(m, NAME, "ActionInvoked") &&
                dbus_message_get_args(m, NULL, DBUS_TYPE_UINT32, &clicked, DBUS_TYPE_STRING, &action, DBUS_TYPE_INVALID) &&
                clicked == number)
                return printf("CLICK %s %s\n", key, action) < 0;
            dbus_message_unref(m);
        }
    }
    return 0;
}
"""
# The debug output of the Wayland library names each key. The number of the key 1 is 2.
TALKER = WINDOWS + r"""
marks=$'<b>Bold</b> &amp; \e[31mred\e[0m \xe2\x80\xaetxt.exe <a href="https://bad.example/">click</a>'
while IFS= read -r line; do
    [[ $line =~ wl_keyboard.*key\([0-9]+,\ [0-9]+,\ ([0-9]+),\ 1\) ]] || continue
    case $((BASH_REMATCH[1] - 1)) in
        1) { sleep 1; /mnt/talk one Dinner "Are you there?"; } & ;;
        2) for ((i = 1; i <= 12; i++)); do /mnt/talk "many$i" "Message $i" "One of twelve" & done ;;
        3) printf -v long '%s\n' "$marks" {1..400}; /mnt/talk marks Marks "$long" & ;;
    esac
done < <(WAYLAND_DEBUG=1 /mnt/twins own 2>&1)
finish
"""
OTHER = WINDOWS + "\n/mnt/twins own\nfinish\n"
CATALOG = "desktop talker Talker\ndesktop other Other\nolder talker Older talker\n"


def images(tmp, bundle, *, own_service):
    server, client = build_compositor(tmp), build_client(tmp)
    flags = ["cc", "-O2", "-Wall", "-Wextra", "-Werror"]
    bus_flags = subprocess.check_output(["pkg-config", "--cflags", "--libs", "dbus-1"], text=True).split()
    bridge, talk, helper = tmp / "x11", tmp / "talk", build_notify(tmp)
    subprocess.run([*flags, "-Wl,--as-needed", GUEST / "x11.c", "-o", bridge, "-lX11", "-lXtst", "-lXdamage", "-lXext"],
                   check=True)
    subprocess.run([*flags, "-x", "c", "-", "-o", talk, *bus_flags], input=TALK, text=True, check=True)
    daemon = Path("/usr/bin/dbus-daemon")

    def file(name, text):
        path = tmp / name
        path.write_text(text)
        return path

    # The small bundle has no bus. Its other libraries stay.
    shared = {}
    for program in (daemon, helper, talk):
        for line in subprocess.check_output(["ldd", program], text=True).splitlines():
            name = line.split()[0]
            if "=>" in line and not name.startswith(("libc.so", "libm.so", "/")):
                shared[f"/usr/lib/{name}"] = Path(line.split("=>")[1].split()[0]).resolve()
    programs = {"/twins": client, "/wl_headless": server, "/talk": talk, **shared,
                "/apps/talker.sh": file("talker.sh", TALKER), "/apps/other.sh": file("other.sh", OTHER),
                **libraries(server, ("libwayland-server.so", "libvulkan.so"))}
    new, old = tmp / "desktop.img", tmp / "older.img"
    for image in (new, old):
        shutil.copyfile(bundle / "desktop.img", image)
    add_files(new, {
        **programs, "/x11": bridge, "/usr/bin/dbus-daemon": daemon,
        **{f"/{name}": GUEST / name for name in ("launch.sh", "session.sh")},
    })
    if own_service:
        for folder in ("/cranos", "/cranos/bus"):
            subprocess.run(["debugfs", "-w", "-R", f"mkdir {folder}", new], check=True, capture_output=True)
        add_files(new, {
            "/cranos_notify": helper, "/cranos/bus.conf": GUEST / "bus.conf",
            "/cranos/bus/org.freedesktop.Notifications.service": file("service", MESSAGE_SERVICE),
        })
    # This image keeps the start scripts and the X11 bridge of the bundle.
    add_files(old, programs)
    return new, old


class Notices(Links):
    def banners(self):
        """The words of each banner."""
        found = {}
        for c in self.d.controls():
            if c["window"].startswith("__notice_") and c["label"]:
                found.setdefault(c["window"], []).append(c["label"])
        return [" ".join(words) for _, words in sorted(found.items())]

    def panel(self):
        return " ".join(c["label"] for c in self.d.controls(window="__notices"))

    def click_banner(self):
        [banner] = [c for c in self.d.controls(window="__notice_1") if c["tag"].startswith("notice:banner:")]
        self.d.click(self.d.center(banner))


def press_setting(d, tag):
    """Scroll the page of the settings to the control and click it."""
    row = d.control(tag="settings:general")
    at = dict(type="mouse", action="wheel", x=round(row["x"] + row["w"] + 100), y=round(row["y"] + 200))
    for delta in (12, 12) + (-2,) * 60:
        if [c for c in d.controls(tag=tag) if c["reachable"] and c["h"] >= 16]:
            break
        d.post("/input", dict(at, delta=delta))
        time.sleep(0.2)
    time.sleep(0.5)
    d.press(tag=tag)


def current(run):
    d = run.d
    d.post("/clipboard", {"text": "before the messages"})
    before = run.clipboard()
    start_entry(d, 0)
    [talker] = run.shows("Talker", 1)
    start_entry(d, 1)
    [other] = run.shows("Other", 1)

    # The person sends from one program and goes to the other one.
    run.focus(talker)
    run.key("1")
    run.focus(other)
    [banner] = run.wait("the banner", run.banners)
    assert "Talker" in banner and "Dinner" in banner and "Are you there?" in banner, banner
    # The program claims another name.
    assert "Password Safe" not in banner, banner
    d.screen("banner")
    time.sleep(0.6)
    run.click_banner()
    run.wait("the talker in front", lambda: windows(d)[talker]["focused"])
    run.wait("no banner", lambda: not run.banners())
    print("PASS a message showed the right name, and a click brought the program to the front", flush=True)

    d.press(tag="bar:notices")
    run.wait("the list", lambda: "Dinner" in run.panel())
    assert "now" in run.panel() and "Talker" in run.panel(), run.panel()
    d.press(tag="notices:clear")
    run.wait("an empty list", lambda: "No Messages" in run.panel())
    d.press(tag="bar:notices")

    run.focus(talker)
    run.key("3")
    [banner] = run.wait("the banner with marks", run.banners)
    # The marks go away. The address behind the word is not shown and not active.
    assert "Bold & [31mred[0m txt.exe click" in banner, banner
    assert "bad.example" not in banner and "\u202e" not in banner and "\x1b" not in banner, banner
    d.screen("marks")
    run.wait("the end of the banner", lambda: not run.banners(), 20)
    print("PASS a message with marks and hidden letters became plain text", flush=True)

    time.sleep(12)  # The limit of the rate starts again.
    run.key("2")
    run.wait("three banners", lambda: len(run.banners()) == 3)
    d.screen("many")
    time.sleep(3)
    d.press(tag="bar:notices")
    run.wait("the list", lambda: "One of twelve" in run.panel())
    shown = len(set(re.findall(r"Message (\d+)", run.panel())))
    d.screen("list")
    assert 6 <= shown <= 8, run.panel()
    d.press(tag="notices:clear")
    d.press(tag="bar:notices")
    print(f"PASS twelve messages at once became {shown} messages and three banners", flush=True)

    # The switch of the container.
    d.post("/desktop", {"action": "open", "app": "triage"})
    d.press(tag="settings:storage")
    time.sleep(0.5)
    press_setting(d, "container:notices:0")
    d.screen("settings")
    d.post("/desktop", {"action": "close", "app": "triage"})
    time.sleep(12)
    run.focus(talker)
    run.key("1")
    end = time.monotonic() + 5
    while time.monotonic() < end:
        assert not run.banners(), run.banners()
        time.sleep(0.05)
    d.press(tag="bar:notices")
    run.wait("the list", lambda: "Dinner" in run.panel())
    print("PASS a program without the permission for messages is in the list only", flush=True)
    d.press(tag="bar:notices")

    # An image without the helper has no bus, as before.
    start_entry(d, 2)
    [older] = run.shows("Older talker", 1)
    run.focus(older)
    run.key("1")
    time.sleep(4)
    assert not run.banners(), run.banners()
    run.leave("Older talker")
    run.wait("the words of the older image", lambda: "SENT one no bus" in run.text(), 30)

    # The message of a program that ended stays without a click.
    run.leave("Talker")
    run.wait("the words of the program", lambda: "CLICK one default" in run.text(), 30)
    assert run.text().count("CLICK") == 1, run.text()[-3000:]
    d.press(tag="bar:notices")
    run.wait("the list", lambda: "Dinner" in run.panel())
    assert not [c for c in d.controls(window="__notices", clickable=True) if c["tag"].startswith("notice:")]
    d.press(tag="bar:notices")
    run.leave("Other")
    assert run.clipboard() == before, run.clipboard()
    run.wait("no guest", lambda: not surfaces(d.get("/vm/window")))
    print("PASS an older image ran as before, and a message outlived its program", flush=True)


def old_desktop(run):
    d = run.d
    d.post("/clipboard", {"text": "before the messages"})
    before = run.clipboard()
    start_entry(d, 0)
    [talker] = run.shows("Talker", 1)
    run.focus(talker)
    run.key("1")
    time.sleep(5)
    d.screen("old-desktop")
    assert run.clipboard() == before, run.clipboard()
    run.leave("Talker")
    run.wait("the words of the program", lambda: "SENT one org.freedesktop.DBus.Error" in run.text(), 30)
    print("PASS an old desktop refused the message and kept the guest", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("efi", "kernel", "app-kernel", "initrd", "bundle", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--old-desktop", action="store_true")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-notices-") as directory:
        tmp = Path(directory)
        new, old = images(tmp, args.bundle, own_service=args.old_desktop)
        cfg, esp, disk = tmp / "LINUX.CFG", tmp / "esp.img", tmp / "disk.img"
        cfg.write_text(CATALOG)
        # With a time zone the desktop has no question of its own.
        choices = b"time.zone=UTC\n"
        (tmp / "CRANCFG.DAT").write_bytes(b"CRNCFG01" + struct.pack("<I", zlib.crc32(choices)) + choices)
        build_image(str(args.efi), str(esp), None,
                    extra_esp_files=[("CRANOSBL.CPO", str(args.initrd)), ("LINUX.CFG", str(cfg)),
                                     ("/CRANCFG.DAT", str(tmp / "CRANCFG.DAT"))])
        build_gpt_ext4_disk(str(new), str(disk), str(tmp / "root"), kernel=str(args.kernel),
                            others={"cranos/older.img": old, "cranos/vmlinuz-cranos-app": args.app_kernel})
        exercise = old_desktop if args.old_desktop else current
        try:
            probe(tmp, esp, model_disk=disk, memory_mib=8192, cpus=4,
                  exercise=lambda port: exercise(Notices(CranosClient("127.0.0.1", port), tmp / "serial.log",
                                                         args.capture)))
        finally:
            shutil.copyfile(tmp / "serial.log", args.capture / "serial.log")


if __name__ == "__main__":
    main()
