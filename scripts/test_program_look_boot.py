#!/usr/bin/env python3
"""Real programs follow the light and the dark look of the desktop in CranOS under nested AMD SVM.

Each program starts on a dark desktop and has a dark window. The desktop changes to light and back while
the program runs, and the window follows. A program from saved memory gets the look of now. A program with
a choice of the person keeps this choice. GTK 4 has the same settings as before in all other points. The
image needs the programs of the workflow guest-test.yml.
"""
import struct
import time
import traceback

from linux_guest import start_entry, wait_released
from test_guest_windows_boot import run, wait_until, wait_windows, windows
from test_rust_app import Desktop

# GTK 4 reads the settings of a portal, or its own ones with this option. The two lists must be equal but
# for the look. The second pair is for an image without the schemas of GNOME. An image has few commands.
COMPARE = """
settings() { while IFS= read -r line; do [[ $line == *color-scheme* ]] || echo "$line"; done < <(gtk4-query-settings 2>&1); }
for data in "$XDG_DATA_DIRS" /mnt/cranos/window; do
    export XDG_DATA_DIRS=$data
    before=$(GDK_DEBUG=no-portals; export GDK_DEBUG; settings)
    after=$(dbus-run-session --config-file=/tmp/bus.conf -- bash -c "$(declare -f settings); settings")
    echo "SETTINGS with $data: ${#before} ${#after}"
    [[ $before != "$after" ]] || echo "SETTINGS are equal"
    while IFS= read -r line; do [[ $after == *"$line"* ]] || echo "SETTINGS own $line"; done <<<"$before"
    while IFS= read -r line; do [[ $before == *"$line"* ]] || echo "SETTINGS portal $line"; done <<<"$after"
done
"""
BUS = """<busconfig><type>session</type><listen>unix:tmpdir=/tmp</listen><servicedir>/mnt/cranos/bus</servicedir>
<policy context="default"><allow send_destination="*" eavesdrop="true"/><allow eavesdrop="true"/><allow own="*"/></policy>
</busconfig>"""
PROGRAMS = {
    "gtk4": ("GTK 4", "exec gtk4-demo"),
    "gtk3": ("GTK 3", "exec gtk3-demo"),
    "qt": ("Qt", "exec keepassxc"),
    "firefox": ("Firefox", "exec firefox --no-remote --profile $HOME/profile about:about"),
    "chromium": ("Chromium", "exec chromium --ozone-platform=wayland --no-first-run --no-default-browser-check "
                             "--password-store=basic --disable-gpu --user-data-dir=$HOME/profile chrome://version"),
    "own": ("Own choice", "gsettings set org.gnome.desktop.interface color-scheme prefer-light\nexec gtk4-demo"),
    "own3": ("Own theme", "gsettings set org.gnome.desktop.interface gtk-theme Adwaita\nexec gtk3-demo"),
    "measure": ("Measure", f"echo '{BUS}' >/tmp/bus.conf\n({COMPARE})\n@WAKES@"),
}
START = """#!/bin/bash
/mnt/wl_headless --hypercall --no-vulkan --drm /dev/null --width 1280 --height 720 --socket look-0 &
echo $! >/tmp/cranos-wl.pid
for ((i = 0; i < 400; i++)); do
    [[ ! -S $XDG_RUNTIME_DIR/look-0 ]] || break
    sleep .05
done
export WAYLAND_DISPLAY=look-0 XDG_SESSION_TYPE=wayland GDK_BACKEND=wayland QT_QPA_PLATFORM=wayland
export MOZ_ENABLE_WAYLAND=1 GSK_RENDERER=cairo LIBGL_ALWAYS_SOFTWARE=1 NO_AT_BRIDGE=1
mkdir -p "$HOME/profile"
{command}
"""
# The service of the look sleeps while nothing changes. The guest counts its own wakes without it, too.
WAKES = """
gtk4-demo &
program=$!
sleep 20
for name in /proc/[0-9]*/comm; do [[ $(<$name) != cranos_look ]] || look=${name//[!0-9]/}; done
echo "WAKES of $look"
own() {
    local n=0 key value task
    for task in /proc/$look/task/*/status; do
        while read -r key value; do [[ $key != *ctxt_switches: ]] || ((n += value)); done <$task
    done
    echo $n
}
all() { local key value _; while read -r key value _; do [[ $key != ctxt ]] || echo $value; done </proc/stat; }
for state in CONT STOP CONT STOP; do
    kill -$state $look
    sleep 1
    from=$(own) all=$(all)
    sleep 10
    echo "WAKES $state service $(($(own) - from)) guest $(($(all) - all))"
done
kill -CONT $look
kill $program
exit 3
"""


def brightness(d, host, name):
    """The middle brightness of the picture of a window, from 0 to 255."""
    bmp = d.screen(name, settle=0)
    view = d.control(window_id=host, tag="guest:view")
    start, (width, height) = struct.unpack_from("<I", bmp, 10)[0], struct.unpack_from("<ii", bmp, 18)
    line = (width * 3 + 3) & ~3
    found = []
    for down in range(1, 40):
        y = round(view["y"] + view["h"] * down / 40)
        row = start + line * (height - 1 - y if height > 0 else y)
        for right in range(1, 40):
            at = row + 3 * round(view["x"] + view["w"] * right / 40)
            blue, green, red = bmp[at:at + 3]
            found.append(0.114 * blue + 0.587 * green + 0.299 * red)
    return sorted(found)[len(found) // 2]


def look(d, name):
    d.post("/desktop", {"action": "open", "app": "triage"})
    d.press(tag="settings:appearance")
    d.press(tag=f"look:{name}")
    d.post("/desktop", {"action": "close", "app": "triage"})


def becomes(d, host, name, wanted, seconds=20):
    began = time.monotonic()
    while True:
        value = brightness(d, host, f"{name}-{wanted}")
        if (value > 150) == (wanted == "light"):
            return print(name, wanted, f"brightness {value:.0f} after {time.monotonic() - began:.1f} s", flush=True)
        assert time.monotonic() - began < seconds, f"{name} is not {wanted}: brightness {value:.0f}"
        time.sleep(0.5)


def open_program(d, index, name):
    session = start_entry(d, index)
    wait_windows(d, name, lambda found: any(w["title"] for w in found.values()), timeout=300)
    time.sleep(15)
    return session, max((w["w"] * w["h"], host) for host, w in windows(d).items() if w["title"])[1]


def sleeps(d, session, index, name):
    """Store the memory of the program, change the look and start the program again."""
    assert d.post("/vm/snapshot/app", {"surface_id": session, "exit": True})["ok"]
    wait_windows(d, "the end", lambda found: not found)
    wait_until(lambda: d.get("/vm/snapshots")["snapshots"], "no saved memory", timeout=60)
    look(d, "light")
    return open_program(d, index, name)


def measure(d, index, log_path):
    """The log gets the text of a program that ends with an error."""
    start_entry(d, index)
    wait_windows(d, "the measured program", lambda found: found, timeout=300)
    lines = wait_until(lambda: (text := log_path.read_text(errors="replace")).count("WAKES STOP") >= 2 and text.splitlines(),
                       "no text of the measured program", timeout=180)
    first, last = (next(at for at, line in enumerate(order) if "SETTINGS" in line or "WAKES" in line)
                   for order in (lines, lines[::-1]))
    lines = lines[first:len(lines) - last]
    print(*lines, sep="\n", flush=True)
    assert sum("SETTINGS are equal" in line for line in lines) == 2, "GTK 4 has other settings"
    print("PASS GTK 4 keeps its other settings", flush=True)
    assert sum(" service 0 guest " in line for line in lines) == 4, "the service wakes without a change"
    print("PASS the service of the look sleeps while nothing changes", flush=True)
    wait_released(d)


def exercise(client, log_path, capture):
    d = Desktop(client, capture)
    failed = []
    for index, name in enumerate(PROGRAMS):
        look(d, "dark")
        try:
            if name == "measure":
                measure(d, index, log_path)
                continue
            session, host = open_program(d, index, name)
            if name in ("own", "own3"):
                becomes(d, host, name, "light")
                look(d, "light")
                look(d, "dark")
                time.sleep(4)
                becomes(d, host, name, "light", seconds=1)
                print("PASS a choice of the person stays", flush=True)
            else:
                for wanted in ("dark", "light", "dark"):
                    look(d, wanted)
                    becomes(d, host, name, wanted)
                print(f"PASS {name} follows the look of the desktop", flush=True)
                session, host = sleeps(d, session, index, name)
                becomes(d, host, name, "light")
                print(f"PASS {name} from saved memory has the look of now", flush=True)
            d.post("/desktop", {"action": "close", "app": "guest", "surface_id": session})
            wait_released(d)
        except Exception:
            failed.append(name)
            traceback.print_exc()
            d.screen(f"{name}-failed", settle=0)
            for guest in d.get("/vm/window").get("sessions", []):
                d.post("/desktop", {"action": "close", "app": "guest", "surface_id": guest["surface_id"]})
            time.sleep(10)
            d.client.delete("/vm/snapshots")
    assert not failed, failed


if __name__ == "__main__":
    run(__doc__, [(f"look-{name}", label) for name, (label, _) in PROGRAMS.items()], exercise,
        {f"look-{name}": START.replace("{command}", command.replace("@WAKES@", WAKES)) for name, (_, command) in PROGRAMS.items()},
        own_tools=False, cpus=4, memory_mib=11000)
