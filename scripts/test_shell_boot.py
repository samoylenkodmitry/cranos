#!/usr/bin/env python3
"""Verify the clean daily shell: 4-anchor dock, obscured native raise, duplicate
process badges, workspace switching, two Linux guests, and 1024px dock overflow."""
import argparse
from http.client import HTTPException
import json
from pathlib import Path
import re
import socket
import struct
import tempfile
import time

from cranos_ctl import CranosClient
from linux_guest import start_entry, surfaces, wait_released
from make_usb_image import build_image
from test_dock_boot import Dock, wait
from test_ext4_boot import build_gpt_ext4_disk
from test_rust_app import Desktop
from test_task_boot import probe

WIN_RE = re.compile(r'"([^"]+)"@\((-?\d+),(-?\d+),(\d+)x(\d+),d=(\d+),v=(\d+)\)')
POPOVER_TITLES = {
    "__launcher",
    "__launcher_menu",
    "__choices",
    "__quick_settings",
    "__restart",
    "__clipboard_manager",
    "__system_menu",
    "__app_menu",
    "__window_menu",
    "__container_menu",
    "__tray_menu",
    "__app_menubar",
    "__context_menu",
    "__dock_overflow",
    "__dock_menu",
    "__windows_launches",
    "__windows_temp_disk",
    "__toast",
    "__dock",
    "__dock_label",
}


def host_windows(log_path):
    lines = [
        line for line in log_path.read_text(errors="replace").splitlines()
        if "[cranpose-host] desktop " in line
    ]
    if not lines:
        return "", []
    last = lines[-1]
    wins = [
        {
            "title": m.group(1),
            "x": int(m.group(2)),
            "y": int(m.group(3)),
            "w": int(m.group(4)),
            "h": int(m.group(5)),
            "v": int(m.group(7)),
        }
        for m in WIN_RE.finditer(last)
    ]
    return last, wins


def wait_host(log_path, pred, desc, timeout=45.0):
    end = time.monotonic() + timeout
    last = ""
    while time.monotonic() < end:
        last, wins = host_windows(log_path)
        if pred(last, wins):
            return last, wins
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for {desc}; last host line: {last}")


def top_normal(wins):
    normals = [w for w in wins if w["v"] == 1 and w["title"] not in POPOVER_TITLES]
    return normals[-1] if normals else None


def crop_bmp(bmp, x0, y0, w, h):
    off, _, width, height = struct.unpack_from("<IIii", bmp, 10)
    pitch = (width * 3 + 3) & ~3
    rows = []
    for y in range(y0, y0 + h):
        row_y = height - 1 - y if height > 0 else y
        start = off + row_y * pitch + x0 * 3
        rows.append(bmp[start:start + w * 3])
    return b"".join(rows)


def exercise_desktop(client, log_path, capture):
    d = Desktop(client, capture)

    def app(action, item=None):
        args = {"action": action}
        if item:
            args.update({k: item[k] for k in ("handle", "run", "surface")})
        res = d.post("/tool", {"name": "application", "args": args})["result"]
        assert not res.startswith("error:"), res
        return json.loads(res)

    def presented(item):
        end = time.monotonic() + 45
        while not app("metrics", item)["published"]:
            assert time.monotonic() < end, f"no frame for {item}"
            time.sleep(0.02)

    # 1. Clean daily shell defaults: no color theme field, 5 anchors only, zero auto-opened windows on boot.
    state = d.get("/desktop")
    assert "theme" not in state, state
    assert state["dock_apps"] == ["launcher", "files", "chat", "installer", "system"], state
    assert state["focused"] == "none", state
    assert all(not w["open"] for w in state["windows"]), state

    # 2. Click bottom-dock Apps anchor to toggle unified launcher.
    d.press(tag="dock:launcher")
    wait_host(log_path, lambda _, ws: any(w["title"] == "__launcher" for w in ws), "launcher open")
    assert d.get("/desktop")["launcher"] is True

    # 2a. Search with the keyboard. The first match opens a settings page. Escape clears, then closes.
    # The answer for a key comes before the desktop takes the key, so each step waits for its result.
    def key(code, **modifiers):
        d.post("/input", dict(type="key", code=code, **modifiers))

    def rows():
        found = [c for c in d.controls(window="__launcher", clickable=True) if c["tag"].startswith("launcher:")]
        return [c["tag"] for c in sorted(found, key=lambda c: c["y"])]

    grid = rows()
    assert "launcher:containers" in grid and "launcher:installer" in grid, grid
    assert not any(tag.startswith("launcher:settings:") for tag in grid), grid
    # The secondary button opens the menu of a tile. Escape closes the menu and not the launcher.
    x, y = d.center(d.control(tag="launcher:app:files"))
    d.post("/input", dict(type="mouse", action="click", button=1, x=x, y=y))
    d.control(tag="item:startup", window="__launcher_menu")
    d.screen("launcher-menu")
    menu = d.control(tag="item:open", window="__launcher_menu")
    assert 0 <= menu["x"] - x < 24 and 0 <= menu["y"] - y < 24, ("the menu is away from the pointer", x, y, menu)
    key("Escape")
    wait(lambda: not d.controls(tag="item:startup"), "the menu stays open")
    assert rows() == grid, rows()
    d.post("/input", dict(type="text", text="sound"))
    wait(lambda: d.get("/desktop")["launcher_query"] == "sound", "no search text")
    d.screen("launcher-search")
    found = rows()
    assert found[0] == "launcher:settings:sound" and "launcher:web" in found, found
    key("Escape")
    wait(lambda: not d.get("/desktop")["launcher_query"], "Escape keeps the search text")
    assert d.get("/desktop")["launcher"], "the first Escape closed the launcher"
    key("Escape")
    wait(lambda: not d.get("/desktop")["launcher"], "the second Escape keeps the launcher")
    key(" ", alt=True)
    wait(lambda: d.get("/desktop")["launcher"], "no launcher after the shortcut")
    d.post("/input", dict(type="text", text="no such program"))
    wait(lambda: rows() == ["launcher:web", "launcher:files"], "a search without a match has no two rows")
    key("Backspace", ctrl=True)
    d.post("/input", dict(type="text", text="kiwix"))
    wait(lambda: rows()[:1] and rows()[0].startswith("launcher:app:"), "no program in the search")
    key("Enter")
    wait(lambda: not d.get("/desktop")["launcher"], "Enter keeps the launcher")
    wait(lambda: next(w for w in d.get("/desktop")["windows"] if w["app"] == "kiwix")["open"], "no window of the program")
    d.post("/desktop", dict(action="close", app="kiwix"))
    d.press(tag="dock:launcher")

    # 3. Click first pinned native process (ONE.ELF "Example") in launcher.
    first, second = [a for a in app("list") if a["kind"] == "Process"]
    assert first["name"] == second["name"] == "Example"
    names = [d.control(tag=f"launcher:run:{item['handle']}")["label"] for item in (first, second)]
    assert names[0] != names[1] and all(name.startswith("Example") for name in names), names
    d.press(tag=f"launcher:run:{first['handle']}")
    one = [a for a in app("list") if a["kind"] == "Process"][0]
    presented(one)
    wait_host(log_path, lambda _, ws: (top_normal(ws) or {}).get("title") == "Example", "ONE.ELF on top")

    # A deferred KVM reboot also returns HTTP 200. Check the reply for each
    # event and verify the same app is still running after the next launch.
    for action, shift in (("tap", True), ("down", False), ("up", False)):
        reply = d.post("/input", dict(type="key", code="F10", action=action, shift=shift))
        assert reply["ok"] and not reply.get("rebooting"), (action, shift, reply)

    # 4. Launch second identically-named process (TWO.ELF "Example") and verify distinct dock pixels.
    two = app("open", second)
    presented(two)
    assert one["run"] != two["run"]
    wait_host(
        log_path,
        lambda _, ws: sum(1 for w in ws if w["title"] == "Example" and w["v"] == 1) == 2,
        "two Example native windows",
    )
    bmp_dups = d.screen("dup-dock")
    assert app("metrics", one)["published"], one
    print("PASS Shift+F10 and F10 leave the native app running", flush=True)
    c_one, c_two = (d.center(d.control(tag=f"dock:run:{item['handle']}")) for item in (one, two))
    # The crop holds the icon alone, so a neighbor cannot make the difference.
    px_one = crop_bmp(bmp_dups, c_one[0] - 23, c_one[1] - 23, 46, 46)
    px_two = crop_bmp(bmp_dups, c_two[0] - 23, c_two[1] - 23, 46, 46)
    assert px_one != px_two, "Identically named native processes rendered identical dock buttons"
    print("PASS duplicate native process names render distinct dock badges", flush=True)

    # 5. Open Files via pinned Files anchor (index 1) so Files obscures both native windows.
    d.press(tag="dock:files")
    wait_host(
        log_path,
        lambda _, ws: (top_normal(ws) or {}).get("title") == "Files & Search",
        "Files raised on top of native windows",
    )

    # 6. Click obscured ONE.ELF in dock -> must raise & focus ONE.ELF (at x=100,y=100) above Files.
    d.press(tag=f"dock:run:{one['handle']}")
    _, wins = wait_host(
        log_path,
        lambda _, ws: (top_normal(ws) or {}).get("title") == "Example" and top_normal(ws)["x"] == 100,
        "obscured ONE.ELF raised above Files by dock click",
    )
    print("PASS dock click raises obscured native process window above Files", flush=True)

    # 7. Click Files dock anchor while Files is obscured behind ONE.ELF -> must RAISE, NOT minimize!
    d.press(tag="dock:files")
    wait_host(
        log_path,
        lambda _, ws: (top_normal(ws) or {}).get("title") == "Files & Search",
        "obscured Files raised instead of minimized",
    )
    assert d.get("/desktop")["focused"] == "Files"

    # 8. Click Files dock anchor AGAIN while Files IS topmost -> must minimize!
    d.press(tag="dock:files")
    wait_host(
        log_path,
        lambda _, ws: not any(w["title"] == "Files & Search" and w["v"] == 1 for w in ws),
        "topmost Files minimized by dock click",
    )

    # 9. Click Files dock anchor a third time -> restores Files to top!
    d.press(tag="dock:files")
    wait_host(
        log_path,
        lambda _, ws: (top_normal(ws) or {}).get("title") == "Files & Search",
        "minimized Files restored by dock click",
    )
    print("PASS built-in dock click raises when obscured, minimizes when topmost, and restores", flush=True)

    # 9b. Drag Files down over the dock. The dock stays above the window and takes the clicks.
    def drag_files(to_y):
        close = d.control(tag="window:close", owner="desktop:files")
        x, y = round(close["x"]) + 150, round(close["y"]) + 10
        for action, at in (("down", y), ("move", (y + to_y) // 2), ("move", to_y), ("up", to_y)):
            d.post("/input", dict(type="mouse", action=action, x=x, y=at))
        return y

    dock = d.control(tag="dock:files")
    home = drag_files(round(dock["y"]) - 60)
    _, wins = wait_host(
        log_path,
        lambda _, ws: (top_normal(ws) or {}).get("title") == "Files & Search"
        and top_normal(ws)["y"] < dock["y"] < top_normal(ws)["y"] + top_normal(ws)["h"],
        "Files over the dock",
    )
    d.screen("window-under-dock")
    titles = [w["title"] for w in wins]
    assert titles.index("__dock") > titles.index("Files & Search"), titles
    d.press(tag="dock:files")
    wait_host(
        log_path,
        lambda _, ws: not any(w["title"] == "Files & Search" and w["v"] == 1 for w in ws),
        "Files minimized by a click on the dock above it",
    )
    d.press(tag="dock:files")
    wait_host(
        log_path,
        lambda _, ws: (top_normal(ws) or {}).get("title") == "Files & Search",
        "Files restored below the dock",
    )
    drag_files(home)
    print("PASS the dock stays above a window that reaches the bottom of the screen", flush=True)

    # 10. Move Files to workspace 2, switch to workspace 1, click Files in dock -> switches to WS 2!
    d.post("/desktop", {"action": "move_ws", "app": "files", "id": 2})
    d.post("/desktop", {"action": "workspace", "id": 1})
    assert d.get("/desktop")["workspace"] == 1
    d.press(tag="dock:files")
    end = time.monotonic() + 30
    while d.get("/desktop")["workspace"] != 2:
        assert time.monotonic() < end, "dock click did not switch to WS 2"
        time.sleep(0.05)
    assert d.get("/desktop")["focused"] == "Files"
    d.post("/desktop", {"action": "move_ws", "app": "files", "id": 1})
    d.post("/desktop", {"action": "workspace", "id": 1})
    print("PASS dock click switches workspaces to focus open window", flush=True)

    # 11. Open trusted GuestView launcher via launcher CONTAINERS row, then cancel/close cleanly.
    d.post("/desktop", {"action": "open", "app": "guest"})
    wait_host(log_path, lambda _, ws: (top_normal(ws) or {}).get("title") == "Guest", "GuestView open")
    d.post("/desktop", {"action": "close", "app": "guest"})
    wait_host(log_path, lambda _, ws: not any(w["title"] == "Guest" and w["v"] == 1 for w in ws), "GuestView closed")
    assert d.get("/vm/status")["vm_arena_used_bytes"] == 0
    print("PASS GuestView open/cancel leaves zero leaked VM arena", flush=True)

    app("stop", one)
    app("stop", two)

    # 12. Each restart control asks first. Escape and Cancel stop it. Return and the letters do nothing.
    def key(code, **mods):
        d.post("/input", dict(type="key", code=code, **mods))

    def dialog(shown):
        wait_host(log_path, lambda _, ws: any(w["title"] == "__restart" for w in ws) == shown,
                  f"restart question shown={shown}")

    d.press(tag="bar:system")
    d.press(tag="menu:restart")
    dialog(True)
    d.screen("restart")
    key("Enter")
    key("r")
    assert d.control(tag="restart:confirm", reachable=True)
    key("Escape")
    dialog(False)
    d.press(tag="bar:control")
    d.press(tag="control:restart")
    d.press(tag="restart:cancel")
    dialog(False)
    key("Delete", ctrl=True, alt=True)
    dialog(True)
    d.press(tag="dock:files")
    dialog(False)
    assert TEARDOWN not in log_path.read_text(errors="replace")
    print("PASS a restart asks first, and Escape or Cancel stops it", flush=True)
    d.press(tag="bar:control")
    d.press(tag="control:shutdown")
    point = d.center(d.control(tag="restart:confirm", clickable=True))
    turns_off(client, log_path, lambda: d.click(point))
    print("PASS Shut Down turns the computer off", flush=True)


TEARDOWN = "[cranos] Clean teardown and reboot"


def turns_off(client, log_path, confirm):
    """Run `confirm`. The emulator starts again after a restart. It ends only without power."""
    try:
        confirm()
    except (OSError, HTTPException):
        pass
    end = time.monotonic() + 40
    while True:
        try:
            socket.create_connection((client.host, client.port), timeout=1).close()
        except ConnectionRefusedError:
            break
        except OSError:
            pass
        assert time.monotonic() < end, ("the computer is still on", log_path.read_text(errors="replace")[-1500:])
        time.sleep(0.2)
    text = log_path.read_text(errors="replace")
    assert "[reboot] power off" in text and TEARDOWN not in text, text[-1500:]


def ends(log_path, confirm):
    """Run `confirm`. The desktop must end. It can stop before it answers the request."""
    try:
        confirm()
    except (OSError, HTTPException):
        pass
    end = time.monotonic() + 30
    while TEARDOWN not in log_path.read_text(errors="replace"):
        assert time.monotonic() < end, "the confirmed restart did not start"
        time.sleep(0.05)


def exercise_narrow(client, log_path, capture):
    d = Desktop(client, capture)

    def app(action, item=None):
        args = {"action": action}
        if item:
            args.update({k: item[k] for k in ("handle", "run", "surface")})
        res = d.post("/tool", {"name": "application", "args": args})["result"]
        assert not res.startswith("error:"), res
        return json.loads(res)

    def presented(item):
        end = time.monotonic() + 45
        while not app("metrics", item)["published"]:
            assert time.monotonic() < end, f"no frame for {item}"
            time.sleep(0.02)

    bmp = d.screen("narrow-init")
    _, _, width, height = struct.unpack_from("<IIii", bmp, 10)
    height = abs(height)
    assert (width, height) == (832, 624), (width, height)

    # 1. Open all 7 built-in windows outside the dock and 4 native processes on a narrow screen.
    for name in ("guest", "models", "terminal", "editor", "kiwix", "web", "apps"):
        d.post("/desktop", {"action": "open", "app": name})
    running = [app("open", a) for a in app("list") if a["kind"] == "Process"]
    for item in running:
        presented(item)
    one, two = [item for item in running if item["name"] == "Example"]
    d.post("/desktop", {"action": "open", "app": "files"})
    wait_host(
        log_path,
        lambda _, ws: (top_normal(ws) or {}).get("title") == "Files & Search"
        and sum(1 for w in ws if w["title"] == "Example" and w["v"] == 1) == 2,
        "Files on top (narrow)",
    )

    # Each item is in the dock or in the popover of its overflow button, never in both.
    items = {f"dock:{name}" for name in d.get("/desktop")["dock_apps"]}
    items |= {f"dock:run:{item['handle']}" for item in running}
    dock = {c["tag"]: c for c in d.controls(window="__dock", clickable=True) if c["tag"].startswith("dock:")}
    assert all(c["x"] >= 0 and c["x"] + c["w"] <= width for c in dock.values()), dock
    hidden = {tag.replace("dock:", "more:", 1) for tag in items - dock.keys()}
    assert hidden and set(dock) - items == {"dock:more"}, (items, sorted(dock))
    d.press(tag="dock:more")
    _, wins = wait_host(
        log_path,
        lambda _, ws: any(w["title"] == "__dock_overflow" and w["v"] == 1 for w in ws),
        "dock overflow popover open",
    )
    ov = next(w for w in wins if w["title"] == "__dock_overflow" and w["v"] == 1)
    assert 0 <= ov["x"] and ov["x"] + ov["w"] <= width, (ov, width)
    assert 0 <= ov["y"] and ov["y"] + ov["h"] <= height, (ov, height)
    d.screen("narrow-overflow")
    rows = [c["tag"] for c in d.controls(window="__dock_overflow", clickable=True, reachable=True)]
    assert sorted(rows) == sorted(hidden), (rows, hidden)
    row = f"more:run:{one['handle']}"

    # Click the overflowed native process row inside __dock_overflow -> raises obscured ONE.ELF!
    d.press(tag=row)
    wait_host(
        log_path,
        lambda _, ws: (top_normal(ws) or {}).get("title") == "Example"
        and not any(w["title"] == "__dock_overflow" and w["v"] == 1 for w in ws),
        "overflow click raised a native window and closed overflow popover",
    )
    front = next(c["owner"] for c in d.controls(clickable=True) if c["owner"] != "shell")
    assert front == f"app:{one['surface']}", (front, one)
    print(f"PASS {width}x{height} narrow display dock overflow popover reachable and raises obscured native process", flush=True)
    for item in running:
        app("stop", item)

    # 2. A held Ctrl+Alt+Delete repeats its down event. Only a new press confirms the restart.
    def chord(action):
        d.post("/input", dict(type="key", code="Delete", ctrl=True, alt=True, action=action))

    def asked():
        return bool(d.controls(tag="restart:confirm", reachable=True))

    chord("down")
    d.control(tag="restart:confirm", reachable=True)
    for _ in range(5):
        chord("down")
        time.sleep(0.05)
    time.sleep(1)
    assert asked() and TEARDOWN not in log_path.read_text(errors="replace"), "a held key restarts"
    chord("up")
    assert asked(), "the release closes the question"
    print("PASS a held Ctrl+Alt+Delete asks and does not restart", flush=True)
    ends(log_path, lambda: chord("down"))
    print("PASS a second press of Ctrl+Alt+Delete restarts", flush=True)


def exercise_two_guests(client, log_path, capture):
    """Verify two concurrent Linux guests via real launcher/GuestView/dock clicks
    alongside a running native process, workspace switch, and launch cancellation."""
    d = Desktop(client, capture)

    def app(action, item=None):
        args = {"action": action}
        if item:
            args.update({k: item[k] for k in ("handle", "run", "surface")})
        res = d.post("/tool", {"name": "application", "args": args})["result"]
        assert not res.startswith("error:"), res
        return json.loads(res)

    def presented(item):
        end = time.monotonic() + 45
        while not app("metrics", item)["published"]:
            assert time.monotonic() < end, f"no frame for {item}"
            time.sleep(0.02)

    def vm_win():
        return d.get("/vm/window")

    def rows(kind):
        return [c for c in d.controls(window="Guest", clickable=True, reachable=True)
                if c["tag"].startswith(f"guest:{kind}:")]

    def wait_guest_frame(prev_sessions=0):
        end = time.monotonic() + 90
        while time.monotonic() < end:
            info = vm_win()
            if info["active"] and info["presented"] and len(info["sessions"]) > prev_sessions:
                return info
            time.sleep(0.2)
        raise AssertionError(f"Guest did not present frame: {vm_win()}")

    dock = Dock(d)

    def shows(*icons):
        """Wait for these icons of the common window of the guests, with their names."""
        def found():
            return [(c["tag"].removeprefix("dock:"), c["label"]) for c in dock.icons()
                    if c["tag"].removeprefix("dock:minimized:").removeprefix("dock:").startswith("guest")]
        wait(lambda: found() == list(icons), lambda: (icons, found()))

    # 1. Open __launcher via real bottom-dock Apps click, then click CONTAINERS row -> opens GuestView.
    d.press(tag="dock:launcher")
    wait_host(log_path, lambda _, ws: any(w["title"] == "__launcher" for w in ws), "launcher open (guests)")
    d.press(tag="launcher:containers")
    wait_host(log_path, lambda _, ws: (top_normal(ws) or {}).get("title") == "Guest", "GuestView opened from launcher")
    assert "guest" in d.get("/desktop")["dock_apps"]

    d.post("/desktop", {"action": "open", "app": "guest", "surface_id": 0, "x": 400, "y": 72, "w": 1120, "h": 735})
    d.screen("guest-menu-1")
    # The launcher hides XCalc. Only Chrome has a row.
    programs = [row["key"].partition("+")[0] for row in d.get("/config")["catalog"]]
    chrome, calculator = programs.index("desktop/chrome"), programs.index("desktop/calc")
    offered = rows("saved") or rows("temporary")
    assert [c["tag"].rpartition(":")[2] for c in offered] == [str(chrome)], offered
    chrome_row = offered[0]["tag"]

    # 2. Launch Guest 1 (Calculator) through the menu request, which needs no launcher row.
    s1 = start_entry(d, calculator)
    g1 = wait_guest_frame(0)
    assert g1["surface_id"] == s1, g1
    print(f"PASS Guest 1 launched (surface={s1})", flush=True)
    # The dock, the title bar and the menu bar name the program and not the kind of its window.
    page, calc = ("guest", "Containers"), (f"guest:{s1}", "Calculator")
    shows(calc)
    d.screen("guest-name")

    # 3. Open Guest titlebar Apps picker and launch Guest 2 (Chrome) concurrently via a real click.
    d.press(tag="guest:apps")
    assert vm_win()["menu"], vm_win()
    shows(page, calc)
    # The close button of the page ends no guest.
    d.press(tag="window:close", owner="desktop:guest")
    shows(calc)
    assert surfaces(vm_win()) == {s1}, vm_win()
    d.press(tag=f"dock:guest:{s1}")
    d.press(tag="guest:apps")
    d.screen("guest-menu-2")
    d.press(tag=chrome_row)
    g2 = wait_guest_frame(1)
    s2 = g2["surface_id"]
    assert s2 != s1 and len(g2["sessions"]) == 2, g2
    chrome_icon = (f"guest:{s2}", "Google Chrome")
    shows(calc, chrome_icon)
    print(f"PASS Guest 2 launched concurrently (surface={s2}, sessions=2)", flush=True)

    # 4. Switch from Guest 2 back to Guest 1 via GuestView Resume button (green).
    d.press(tag="guest:apps")
    d.screen("guest-menu-resume")
    assert {c["tag"] for c in rows("resume")} == {f"guest:resume:{s}" for s in (s1, s2)}, rows("resume")
    d.press(tag=f"guest:resume:{s1}")
    end = time.monotonic() + 10
    while vm_win()["surface_id"] != s1:
        assert time.monotonic() < end, vm_win()
        time.sleep(0.05)
    print("PASS switched active session between two concurrent Linux guests", flush=True)

    # 5. Launch native process ONE.ELF over Guest, then use dynamic Containers dock button to
    #    raise Guest above ONE.ELF, minimize Guest when topmost, and restore Guest!
    first = [a for a in app("list") if a["kind"] == "Process"][0]
    one = app("open", first)
    presented(one)
    wait_host(log_path, lambda _, ws: (top_normal(ws) or {}).get("title") == "Example", "ONE.ELF over Guest")
    # The icon of the other guest brings it to the front. The icons keep their order.
    d.press(tag=f"dock:guest:{s2}")
    wait(lambda: vm_win()["surface_id"] == s2, vm_win)
    shows(calc, chrome_icon)
    d.press(tag=f"dock:guest:{s1}")
    wait(lambda: vm_win()["surface_id"] == s1, vm_win)
    wait_host(log_path, lambda _, ws: (top_normal(ws) or {}).get("title") == "Guest", "Guest raised over ONE.ELF")
    # A click on the icon of the guest in front minimizes the window.
    d.press(tag=f"dock:guest:{s1}")
    wait_host(log_path, lambda _, ws: not any(w["title"] == "Guest" and w["v"] == 1 for w in ws), "Guest minimized")
    shows(calc, chrome_icon, (f"minimized:guest:{s1}", "Calculator (minimized)"))
    # Another click restores Guest with both sessions intact!
    d.press(tag=f"dock:guest:{s1}")
    wait_host(log_path, lambda _, ws: (top_normal(ws) or {}).get("title") == "Guest", "Guest restored")
    assert len(vm_win()["sessions"]) == 2
    print("PASS a dock click raises a guest over a native process, minimizes it and restores it", flush=True)

    # 6. Move Guest to workspace 2, switch to WS 1, click its icon in the dock -> jumps to WS 2!
    d.post("/desktop", {"action": "move_ws", "app": "guest", "id": 2, "surface_id": vm_win()["surface_id"]})
    d.post("/desktop", {"action": "workspace", "id": 1})
    d.press(tag=f"dock:guest:{s1}")
    end = time.monotonic() + 10
    while d.get("/desktop")["workspace"] != 2:
        assert time.monotonic() < end
        time.sleep(0.05)
    assert d.get("/desktop")["focused"] == "Guest"
    d.post("/desktop", {"action": "move_ws", "app": "guest", "id": 1, "surface_id": vm_win()["surface_id"]})
    d.post("/desktop", {"action": "workspace", "id": 1})

    # 7. Close both running guests cleanly -> zero VM arena leaked. A close can wait two seconds
    #    for its snapshot, so request each close once and wait for that session to leave.
    def leaves(closing):
        end = time.monotonic() + 15
        while closing in surfaces(vm_win()):
            assert time.monotonic() < end, vm_win()
            time.sleep(0.05)

    # The guest behind the closed one keeps the window. Chrome writes a snapshot before its end.
    closing = s2
    d.post("/desktop", {"action": "focus", "app": "guest", "surface_id": closing})
    x, y = d.center(d.control(tag="window:close", owner="desktop:guest"))
    d.post("/input", dict(type="mouse", action="click", x=x, y=y))
    # The closed guest needs time for its end. The window stays and shows the other guest.
    looks, away, end = 0, [], time.monotonic() + 15
    while closing in surfaces(info := vm_win()):
        guest = next(w for w in d.get("/desktop")["windows"] if w["app"] == "guest")
        looks += 1
        if not guest["open"] or guest["minimized"]:
            away.append(time.monotonic())
        assert time.monotonic() < end, info
    gap = away[-1] - away[0] if away else 0
    assert looks and not away, f"the window is away in {len(away)} of {looks} looks, for {gap:.2f} s"
    assert info["active"] and {info["surface_id"]} == {s1, s2} - {closing}, info
    d.control(tag="window:close", owner="desktop:guest")
    shows(calc)
    d.screen("guest-next")
    print("PASS a closed guest leaves the window to the other one", flush=True)

    # Quit in the menu of an icon ends this guest, also when another one is in front.
    s3 = start_entry(d, chrome)
    shows(calc, (f"guest:{s3}", "Google Chrome"))
    wait(lambda: vm_win()["surface_id"] == s3, vm_win)
    dock.menu(f"dock:guest:{s1}")
    dock.choose("item:quit")
    shows((f"guest:{s3}", "Google Chrome"))
    leaves(s1)
    assert surfaces(vm_win()) == {s3} and vm_win()["surface_id"] == s3, vm_win()
    print("PASS each guest has an own icon with its name", flush=True)

    while (info := vm_win())["active"]:
        closing = info["surface_id"]
        d.post("/desktop", {"action": "close", "app": "guest", "surface_id": closing})
        leaves(closing)
    # Without the snapshots, the launch below is a cold start.
    wait_released(d)

    # 8. Start a third launch (Chrome) and immediately cancel before first frame -> clean release!
    d.post("/desktop", {"action": "open", "app": "guest", "surface_id": 0, "x": 400, "y": 72, "w": 1120, "h": 735})
    d.screen("guest-menu-cancel")
    d.press(tag=chrome_row)
    end = time.monotonic() + 10
    while not vm_win()["active"]:
        assert time.monotonic() < end, vm_win()
        time.sleep(0.05)
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": vm_win()["surface_id"]})
    end = time.monotonic() + 20
    while d.get("/vm/status")["vm_arena_used_bytes"] != 0 or vm_win()["active"]:
        assert time.monotonic() < end, (d.get("/vm/status"), vm_win())
        time.sleep(0.1)
    print("PASS mid-launch guest cancellation released VM arena cleanly", flush=True)
    app("stop", one)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, required=True)
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, default=None)
    parser.add_argument("--kernel", type=Path, default=None)
    parser.add_argument("--initrd", type=Path, default=None)
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        manifest = tmp / "APPS.TXT"
        manifest.write_text("ONE.ELF Example\nTWO.ELF Example\n")
        image = tmp / "esp.img"
        files = [
            ("APPS.TXT", str(manifest)),
            ("ONE.ELF", str(args.app)),
            ("TWO.ELF", str(args.app)),
        ]
        build_image(
            str(args.efi),
            str(image),
            None,
            extra_esp_files=files,
            net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3",
        )
        probe(
            tmp,
            image,
            virtual_clock=True,
            allow_reboot=True,
            exercise=lambda port: exercise_desktop(CranosClient("127.0.0.1", port), tmp / "serial.log", args.capture),
        )
        narrow_tmp = tmp / "narrow"
        narrow_tmp.mkdir()
        # Two more programs stand before ONE and TWO, so both go to the overflow list.
        # The list of programs has room for four.
        crowd = [f"FILL{n}.ELF" for n in range(2)]
        manifest = narrow_tmp / "APPS.TXT"
        manifest.write_text("".join(f"{name} Program {n}\n" for n, name in enumerate(crowd))
                            + "ONE.ELF Example\nTWO.ELF Example\n")
        image = narrow_tmp / "esp.img"
        build_image(
            str(args.efi),
            str(image),
            None,
            extra_esp_files=[("APPS.TXT", str(manifest))] + files[1:]
            + [(name, str(args.app)) for name in crowd],
            net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3",
        )
        probe(
            narrow_tmp,
            image,
            virtual_clock=True,
            # 832x624 is the largest mode in 2 MiB. The dock holds 14 icons there.
            extra_devices=("-global", "VGA.vgamem_mb=2"),
            exercise=lambda port: exercise_narrow(
                CranosClient("127.0.0.1", port), narrow_tmp / "serial.log", args.capture
            ),
        )
        if args.bundle and args.kernel and args.initrd:
            guest_tmp = tmp / "guests"
            guest_tmp.mkdir()
            guest_esp = guest_tmp / "esp.img"
            guest_disk = guest_tmp / "disk.img"
            cfg = guest_tmp / "LINUX.CFG"
            cfg.write_text((args.bundle / "LINUX.CFG").read_text())
            build_image(
                str(args.efi),
                str(guest_esp),
                None,
                extra_esp_files=files + [("LINUX.CFG", str(cfg)), ("CRANOSBL.CPO", str(args.initrd))],
                net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3",
            )
            disk_root = guest_tmp / "root"
            build_gpt_ext4_disk(
                str(args.bundle / "desktop.img"),
                str(guest_disk),
                str(disk_root),
                kernel=str(args.kernel),
            )
            probe(
                guest_tmp,
                guest_esp,
                model_disk=guest_disk,
                memory_mib=6144,
                virtual_clock=True,
                exercise=lambda port: exercise_two_guests(
                    CranosClient("127.0.0.1", port), guest_tmp / "serial.log", args.capture
                ),
            )


if __name__ == "__main__":
    main()
