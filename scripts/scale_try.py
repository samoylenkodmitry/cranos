"""Programs on a screen of 3840 x 2160: the picture has the pixels of the screen."""
import subprocess
import time
import traceback

from linux_guest import start_entry, wait_released
from test_guest_windows_boot import run, wait_windows, windows
from test_rust_app import Desktop

FACTOR = 1.75
PROGRAMS = {
    "gtk3": ("GTK 3", "gtk3-demo"),
    "gtk4": ("GTK 4", "gtk4-demo"),
    "qt": ("Qt", "keepassxc"),
    "firefox": ("Firefox", "firefox --no-remote --profile $HOME/fox about:support"),
    "chromium": ("Chromium", "chromium --ozone-platform=wayland --no-first-run --no-default-browser-check "
                             "--password-store=basic --disable-gpu --user-data-dir=$HOME/chrome chrome://version"),
}
START = """#!/bin/bash
{env} /mnt/wl_headless --hypercall --no-vulkan --drm /dev/null --width 1280 --height 720 --socket pic-0 &
echo $! >/tmp/cranos-wl.pid
for ((i = 0; i < 400; i++)); do
    [[ ! -S $XDG_RUNTIME_DIR/pic-0 ]] || break
    sleep .05
done
export WAYLAND_DISPLAY=pic-0 XDG_SESSION_TYPE=wayland GDK_BACKEND=wayland QT_QPA_PLATFORM=wayland
export MOZ_ENABLE_WAYLAND=1 GSK_RENDERER=cairo LIBGL_ALWAYS_SOFTWARE=1 NO_AT_BRIDGE=1
mkdir -p "$HOME/fox"
{run}
"""
LOOK = """WAYLAND_DEBUG=1 dbus-run-session -- {command} 2>&1 | {
    declare -A seen
    while IFS= read -r line; do
        case $line in
            *set_buffer_scale*|*preferred_scale*|*"wl_output"*".scale("*|*set_source*|*set_destination*)
                line=${line#*]}
                (( ${#seen[@]} > 60 )) || [[ ${seen[$line]:-} ]] || { seen[$line]=1; printf 'SCALE {name} %s\\n' "$line"; } ;;
        esac
    done
}"""
MEASURED = ("gtk3", "gtk4", "firefox")


class Screen(Desktop):
    """The places of the controls are points. The mouse takes pixels."""

    def mouse(self, action, x, y, **more):
        self.post("/input", {"type": "mouse", "action": action, "x": round(x * FACTOR), "y": round(y * FACTOR), **more})
        time.sleep(0.15)

    def click(self, point):
        self.mouse("click", *point)


def exercise(client, log_path, capture):
    d = Screen(client, capture)
    time.sleep(4)
    print(d.get("/config")["desktop"], flush=True)
    failed = []

    def picture(name, host):
        w = windows(d)[host]
        view = d.control(window_id=host, tag="guest:view")
        want = [round(view["w"] * FACTOR), round(view["h"] * FACTOR)]
        have = [w["picture_w"], w["picture_h"]]
        good = all(abs(a - b) <= 1 for a, b in zip(want, have))
        print("PICTURE", name, "points", [view["w"], view["h"]], "pixels", have, "whole" if good else "SMALL", flush=True)
        return good, view

    for index, (name, _) in enumerate(ENTRIES):
        try:
            began = time.monotonic()
            session = start_entry(d, index)
            host = max(wait_windows(d, name, lambda ws: ws, timeout=300))
            print(name, "window after", round(time.monotonic() - began, 1), "s", flush=True)
            time.sleep(25)
            host = max((w["w"] * w["h"], host) for host, w in windows(d).items() if w["title"])[1]
            kind, _, variant = name.partition("-")
            good, view = picture(name, host)
            if not variant:
                if not good:
                    failed.append(name + " size")
                d.mouse("move", 4, 500)
                d.screen(f"{name}-window", settle=2)
                d.mouse("click", view["x"] + view["w"] / 2, view["y"] + view["h"] / 2, button=1)
                d.screen(f"{name}-menu", settle=3)
                print(name, "menu", [(w["w"], w["h"], w["picture_w"], w["picture_h"]) for w in windows(d).values()], flush=True)
                d.post("/input", {"type": "key", "code": "Escape"})
                time.sleep(1.5)
            if not windows(d)[host]["maximized"]:
                d.press(window_id=host, tag="window:zoom")
                time.sleep(6)
            good, view = picture(name + " maximized", host)
            if variant:
                at = [round((view["x"] + view["w"] * .1) * FACTOR), round((view["y"] + view["h"] * .5) * FACTOR)]
                d.post("/input", dict(type="mouse", action="move", x=at[0], y=at[1]))
                time.sleep(2)
                before, seq = d.get("/gpu/compositor"), windows(d)[host]["commit_seq"]
                start = time.monotonic()
                turn = 0
                while time.monotonic() - start < 10:
                    d.post("/input", dict(type="mouse", action="wheel", x=at[0], y=at[1],
                                          delta=1 if turn // 20 % 2 == 0 else -1))
                    turn += 1
                    time.sleep(0.02)
                spent = time.monotonic() - start
                after = d.get("/gpu/compositor")
                frames = after["ui_frames"] - before["ui_frames"]
                print("MEASURE", name, dict(
                    pictures=round((windows(d)[host]["commit_seq"] - seq) / spent, 1), frames=round(frames / spent, 1),
                    frame_us=round((after["ui_total_us"] - before["ui_total_us"]) / max(frames, 1)),
                    turns=round(turn / spent, 1)), flush=True)
            else:
                if not good:
                    failed.append(name + " maximized size")
                d.mouse("move", 4, 500)
                d.screen(f"{name}-maximized", settle=3)
            d.post("/desktop", {"action": "close", "app": "guest", "surface_id": session})
            wait_released(d)
        except Exception:
            failed.append(name)
            traceback.print_exc()
            d.screen(f"{name}-failed", settle=0)
            print(str(d.get("/vm/window"))[:4000], flush=True)
            for guest in d.get("/vm/window").get("sessions", []):
                d.post("/desktop", {"action": "close", "app": "guest", "surface_id": guest["surface_id"]})
            time.sleep(10)
    log = client.get("/logs")[0]
    (capture / "log.txt").write_bytes(log)
    for line in log.decode(errors="replace").splitlines():
        if "SCALE " in line:
            print(line, flush=True)
    assert not failed, failed


rc = subprocess.run(["bash", "-ec", """
python3 -c 'import sys; sys.path.insert(0, "."); from pathlib import Path; from scripts.linux_app.build import build_compositor, build_output; build_output(Path("/tmp")); build_compositor(Path("/tmp"))'
cc -Wall -Wextra -Werror -O2 -I/tmp/wl scripts/venus_test/wl_commit_test.c /tmp/wl/*-protocol.c -lwayland-server -lxkbcommon -lvulkan -o /tmp/wl-commit-test
/tmp/wl-commit-test"""]).returncode
print("wl_commit_test ended with", rc, flush=True)
ENTRIES, STARTS = [], {}
for name, (label, command) in PROGRAMS.items():
    ENTRIES.append((name, label))
    STARTS[f"s-{name}"] = START.replace("{env}", "").replace("{run}", LOOK).replace("{command}", command).replace("{name}", name)
for name in MEASURED:
    label, command = PROGRAMS[name]
    for variant, env in (("before", "CRANOS_NO_SCALE=1"), ("after", "")):
        ENTRIES.append((f"{name}-{variant}", f"{label} {variant}"))
        STARTS[f"s-{name}{variant}"] = (START.replace("{env}", env).replace("{run}", f"dbus-run-session -- {command}"))
run(__doc__, [(key, label) for key, (_, label) in zip(STARTS, ENTRIES)], exercise, STARTS,
    own_tools=False, cpus=4, memory_mib=11000, extra_devices=("-global", "VGA.vgamem_mb=64"))
