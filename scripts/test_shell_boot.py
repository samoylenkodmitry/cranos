#!/usr/bin/env python3
"""Verify the clean daily shell: 4-anchor dock, obscured native raise, duplicate
process badges, workspace switching, two Linux guests, and 1024px dock overflow."""
import argparse
import json
from pathlib import Path
import re
import struct
import tempfile
import time

from cranos_ctl import CranosClient
from linux_guest import start_entry, surfaces, wait_released
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_linux_app import picker, region
from test_rust_app import Desktop
from test_task_boot import probe

WIN_RE = re.compile(r'"([^"]+)"@\((-?\d+),(-?\d+),(\d+)x(\d+),d=(\d+),v=(\d+)\)')
POPOVER_TITLES = {
    "__launcher",
    "__quick_settings",
    "__clipboard",
    "__container_menu",
    "__tray_menu",
    "__app_menubar",
    "__context_menu",
    "__dock_overflow",
    "__windows_launches",
    "__windows_temp_disk",
    "__toast",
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


def dock_button_center(screen_w, screen_h, dyn_count, idx, is_dynamic=False):
    """Exact center (x, y) of dock button for default 76px/8px layout."""
    anchors = 4
    total = anchors + dyn_count
    has_div = dyn_count > 0
    inner = total * 76 + (total - 1) * 8 + (9 if has_div else 0)
    left = (screen_w - (inner + 24)) / 2.0 + 12.0
    if not is_dynamic:
        x = left + idx * 84 + 38
    else:
        x = left + anchors * 84 + 9 + idx * 84 + 38
    return int(round(x)), int(screen_h - 33)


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

    # 1. Clean daily shell defaults: no color theme field, 4 anchors only, zero auto-opened windows on boot.
    state = d.get("/desktop")
    assert "theme" not in state, state
    assert state["dock_apps"] == ["launcher", "files", "chat", "models"], state
    assert state["focused"] == "none", state
    assert all(not w["open"] for w in state["windows"]), state

    # 2. Click bottom-dock Apps anchor to toggle unified launcher.
    d.click(dock_button_center(1920, 1080, 0, 0))
    wait_host(log_path, lambda _, ws: any(w["title"] == "__launcher" for w in ws), "launcher open")
    assert d.get("/desktop")["launcher"] is True

    # 3. Click first pinned native process (ONE.ELF "Example") in launcher.
    first, second = [a for a in app("list") if a["kind"] == "Process"]
    assert first["name"] == second["name"] == "Example"
    d.click((85, 96))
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
    c_one = dock_button_center(1920, 1080, 2, 0, is_dynamic=True)
    c_two = dock_button_center(1920, 1080, 2, 1, is_dynamic=True)
    px_one = crop_bmp(bmp_dups, c_one[0] - 32, c_one[1] - 20, 64, 40)
    px_two = crop_bmp(bmp_dups, c_two[0] - 32, c_two[1] - 20, 64, 40)
    assert px_one != px_two, "Identically named native processes rendered identical dock buttons"
    print("PASS duplicate native process names render distinct dock badges", flush=True)

    # 5. Open Files via pinned Files anchor (index 1) so Files obscures both native windows.
    d.click(dock_button_center(1920, 1080, 2, 1))
    wait_host(
        log_path,
        lambda _, ws: (top_normal(ws) or {}).get("title") == "Files & Search",
        "Files raised on top of native windows",
    )

    # 6. Click obscured ONE.ELF in dock -> must raise & focus ONE.ELF (at x=100,y=100) above Files.
    d.click(dock_button_center(1920, 1080, 2, 0, is_dynamic=True))
    _, wins = wait_host(
        log_path,
        lambda _, ws: (top_normal(ws) or {}).get("title") == "Example" and top_normal(ws)["x"] == 100,
        "obscured ONE.ELF raised above Files by dock click",
    )
    print("PASS dock click raises obscured native process window above Files", flush=True)

    # 7. Click Files dock anchor while Files is obscured behind ONE.ELF -> must RAISE, NOT minimize!
    d.click(dock_button_center(1920, 1080, 2, 1))
    wait_host(
        log_path,
        lambda _, ws: (top_normal(ws) or {}).get("title") == "Files & Search",
        "obscured Files raised instead of minimized",
    )
    assert d.get("/desktop")["focused"] == "Files"

    # 8. Click Files dock anchor AGAIN while Files IS topmost -> must minimize!
    d.click(dock_button_center(1920, 1080, 2, 1))
    wait_host(
        log_path,
        lambda _, ws: not any(w["title"] == "Files & Search" and w["v"] == 1 for w in ws),
        "topmost Files minimized by dock click",
    )

    # 9. Click Files dock anchor a third time -> restores Files to top!
    d.click(dock_button_center(1920, 1080, 2, 1))
    wait_host(
        log_path,
        lambda _, ws: (top_normal(ws) or {}).get("title") == "Files & Search",
        "minimized Files restored by dock click",
    )
    print("PASS built-in dock click raises when obscured, minimizes when topmost, and restores", flush=True)

    # 10. Move Files to workspace 2, switch to workspace 1, click Files in dock -> switches to WS 2!
    d.post("/desktop", {"action": "move_ws", "app": "files", "id": 2})
    d.post("/desktop", {"action": "workspace", "id": 1})
    assert d.get("/desktop")["workspace"] == 1
    d.click(dock_button_center(1920, 1080, 2, 1))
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


def dock_overflow_layout(screen_w, dyn_apps, run_native):
    """Mirror ui.rs::compute_dock_layout for overflow layouts."""
    anchors = 4
    total_dyn = dyn_apps + run_native
    inner_w = max(screen_w - 24.0, 320.0) - 24.0
    gap = 6.0
    min_bw = 70.0
    avail = max(inner_w - (1.0 + gap if total_dyn > 0 else 0.0), 280.0)
    max_btns = max(int((avail + gap) / (min_bw + gap)), anchors + 1)
    vis_slots = max(max_btns - (anchors + 1), 0)
    vis_dyn_apps = min(dyn_apps, vis_slots)
    vis_run_native = min(run_native, max(vis_slots - vis_dyn_apps, 0))
    shown = anchors + vis_dyn_apps + vis_run_native + 1
    btn_w = max(min_bw, min(76.0, (avail - max(shown - 1, 0) * gap) / shown))
    total_w = shown * btn_w + max(shown - 1, 0) * gap + (1.0 + gap) + 24.0
    assert total_w <= screen_w, (total_w, screen_w)
    left = (screen_w - total_w) / 2.0 + 12.0
    right_btn_x = left + total_w - 24.0 - btn_w / 2.0
    return max_btns, vis_slots, int(round(right_btn_x))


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
    assert width <= 1024 and height <= 768, (width, height)
    max_btns, vis_slots, ov_x_all = dock_overflow_layout(width, 7, 2)
    assert 4 + 7 + 2 > max_btns, (width, max_btns)

    # 1. Stress-test all 7 dynamic built-in windows + 2 running native processes (13 total) on narrow screen.
    for name in ("guest", "triage", "terminal", "editor", "kiwix", "web", "apps"):
        d.post("/desktop", {"action": "open", "app": name})
    first, second = [a for a in app("list") if a["kind"] == "Process"]
    one = app("open", first)
    two = app("open", second)
    presented(one)
    presented(two)
    d.post("/desktop", {"action": "open", "app": "files"})
    wait_host(
        log_path,
        lambda _, ws: (top_normal(ws) or {}).get("title") == "Files & Search"
        and sum(1 for w in ws if w["title"] == "Example" and w["v"] == 1) == 2,
        "Files on top (narrow)",
    )

    d.click((ov_x_all, int(height - 33)))
    _, wins = wait_host(
        log_path,
        lambda _, ws: any(w["title"] == "__dock_overflow" and w["v"] == 1 for w in ws),
        "dock overflow popover open (13 items)",
    )
    ov = next(w for w in wins if w["title"] == "__dock_overflow" and w["v"] == 1)
    assert 0 <= ov["x"] and ov["x"] + ov["w"] <= width, (ov, width)
    assert 0 <= ov["y"] and ov["y"] + ov["h"] <= height, (ov, height)
    d.screen("narrow-overflow-13")

    # Keep min(7, vis_slots) dynamic built-ins so overflow holds exactly [ONE.ELF, TWO.ELF] at rows 0 & 1.
    # At 1024px (vis_slots == 7) the open popover already holds only both native rows; at 800px close 3 built-ins.
    keep_dyn = min(7, vis_slots)
    close_count = 7 - keep_dyn
    if close_count > 0:
        before_norm = len([w for w in wins if w["v"] == 1 and w["title"] not in POPOVER_TITLES])
        for name in ("kiwix", "web", "apps", "editor", "terminal", "triage", "guest")[:close_count]:
            d.post("/desktop", {"action": "close", "app": name})
        d.post("/desktop", {"action": "open", "app": "files"})
        expected_norm = before_norm - close_count
        wait_host(
            log_path,
            lambda _, ws: len([w for w in ws if w["v"] == 1 and w["title"] not in POPOVER_TITLES]) == expected_norm
            and (top_normal(ws) or {}).get("title") == "Files & Search"
            and not any(w["title"] == "__dock_overflow" and w["v"] == 1 for w in ws),
            f"Files on top after closing {close_count} built-ins (narrow)",
        )
        _, _, ov_x_native = dock_overflow_layout(width, keep_dyn, 2)
        d.click((ov_x_native, int(height - 33)))
        _, wins = wait_host(
            log_path,
            lambda _, ws: any(w["title"] == "__dock_overflow" and w["v"] == 1 for w in ws),
            "dock overflow popover open (native overflow)",
        )
        ov = next(w for w in wins if w["title"] == "__dock_overflow" and w["v"] == 1)
        d.screen("narrow-overflow-native")

    # Click the first overflowed native process row inside __dock_overflow -> raises obscured ONE.ELF!
    d.click((ov["x"] + ov["w"] // 2, ov["y"] + 46))
    wait_host(
        log_path,
        lambda _, ws: (top_normal(ws) or {}).get("title") == "Example"
        and top_normal(ws)["x"] == 100
        and not any(w["title"] == "__dock_overflow" and w["v"] == 1 for w in ws),
        "overflow click raised obscured ONE.ELF and closed overflow popover",
    )
    print(f"PASS {width}x{height} narrow display dock overflow popover reachable and raises obscured native process", flush=True)
    app("stop", one)
    app("stop", two)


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

    def menu_buttons(bmp, color):
        x = 400 + 31
        col = region(bmp, x, 175, 1, 560)
        bands = []
        for y in range(len(col) // 3):
            if col[3 * y:3 * y + 3] == color:
                if not bands or y > bands[-1][1] + 2:
                    bands.append([y, y])
                bands[-1][1] = y
        return [(x + 20, 175 + sum(b) // 2) for b in bands]

    def wait_guest_frame(prev_sessions=0):
        end = time.monotonic() + 90
        while time.monotonic() < end:
            info = vm_win()
            if info["active"] and info["presented"] and len(info["sessions"]) > prev_sessions:
                return info
            time.sleep(0.2)
        raise AssertionError(f"Guest did not present frame: {vm_win()}")

    # 1. Open __launcher via real bottom-dock Apps click, then click CONTAINERS row -> opens GuestView.
    d.click(dock_button_center(1920, 1080, 0, 0))
    wait_host(log_path, lambda _, ws: any(w["title"] == "__launcher" for w in ws), "launcher open (guests)")
    # Two pinned native rows sit at y=96 and y=135; CONTAINERS header + Linux Containers row sit right below (~y=212).
    d.click((120, 212))
    wait_host(log_path, lambda _, ws: (top_normal(ws) or {}).get("title") == "Guest", "GuestView opened from launcher")
    assert "guest" in d.get("/desktop")["dock_apps"]

    # Position Guest at known coordinates (x=400, y=72, 1120x735) so menu button probe is deterministic.
    d.post("/desktop", {"action": "open", "app": "guest", "surface_id": 0, "x": 400, "y": 72, "w": 1120, "h": 735})
    blue = bytes((149, 88, 33))
    menu1 = d.screen("guest-menu-1")
    # The launcher hides XCalc. Only Chrome has a row.
    rows = menu_buttons(menu1, blue)
    assert len(rows) == 1, f"expected the Chrome row in GuestView: {rows}"

    # 2. Launch Guest 1 (Calculator) through the menu request, which needs no launcher row.
    programs = [row["key"].partition("+")[0] for row in d.get("/config")["catalog"]]
    s1 = start_entry(d, programs.index("desktop/calc"))
    g1 = wait_guest_frame(0)
    assert g1["surface_id"] == s1, g1
    print(f"PASS Guest 1 launched (surface={s1})", flush=True)

    # 3. Open Guest titlebar Apps picker and launch Guest 2 (Chrome) concurrently via a real click.
    bmp_btn = d.screen("guest-apps-btn")
    clicked_apps = False
    for y in range(90, 160):
        row = region(bmp_btn, 1300, y, 220, 1)
        pos = row.find(blue * 24)
        if pos >= 0:
            d.click((1300 + pos // 3 + 14, y + 9))
            clicked_apps = True
            break
    assert clicked_apps, "could not find Guest Apps button"
    assert vm_win()["menu"], vm_win()
    menu2 = d.screen("guest-menu-2")
    rows2 = menu_buttons(menu2, blue)
    assert len(rows2) == 1, rows2
    d.click(rows2[0])
    g2 = wait_guest_frame(1)
    s2 = g2["surface_id"]
    assert s2 != s1 and len(g2["sessions"]) == 2, g2
    print(f"PASS Guest 2 launched concurrently (surface={s2}, sessions=2)", flush=True)

    # 4. Switch from Guest 2 back to Guest 1 via GuestView Resume button (green).
    bmp_btn2 = d.screen("guest-apps-btn-2")
    for y in range(90, 160):
        row = region(bmp_btn2, 1300, y, 220, 1)
        pos = row.find(blue * 24)
        if pos >= 0:
            d.click((1300 + pos // 3 + 14, y + 9))
            break
    menu3 = d.screen("guest-menu-resume")
    resumes = menu_buttons(menu3, bytes((86, 103, 24)))
    assert len(resumes) == 2, resumes
    d.click(resumes[0])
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
    # Dynamic items in dock: index 0 = Guest (Containers), index 1 = ONE.ELF (total dyn = 2).
    d.click(dock_button_center(1920, 1080, 2, 0, is_dynamic=True))
    wait_host(log_path, lambda _, ws: (top_normal(ws) or {}).get("title") == "Guest", "Guest raised over ONE.ELF")
    # Click Containers dock button again while topmost -> minimizes Guest.
    d.click(dock_button_center(1920, 1080, 2, 0, is_dynamic=True))
    wait_host(log_path, lambda _, ws: not any(w["title"] == "Guest" and w["v"] == 1 for w in ws), "Guest minimized")
    # Click Containers dock button again -> restores Guest with both sessions intact!
    d.click(dock_button_center(1920, 1080, 2, 0, is_dynamic=True))
    wait_host(log_path, lambda _, ws: (top_normal(ws) or {}).get("title") == "Guest", "Guest restored")
    assert len(vm_win()["sessions"]) == 2
    print("PASS Containers dock click raises over native process, minimizes when topmost, and restores both guests", flush=True)

    # 6. Move Guest to workspace 2, switch to WS 1, click Containers dock button -> jumps to WS 2!
    d.post("/desktop", {"action": "move_ws", "app": "guest", "id": 2, "surface_id": vm_win()["surface_id"]})
    d.post("/desktop", {"action": "workspace", "id": 1})
    d.click(dock_button_center(1920, 1080, 2, 0, is_dynamic=True))
    end = time.monotonic() + 10
    while d.get("/desktop")["workspace"] != 2:
        assert time.monotonic() < end
        time.sleep(0.05)
    assert d.get("/desktop")["focused"] == "Guest"
    d.post("/desktop", {"action": "move_ws", "app": "guest", "id": 1, "surface_id": vm_win()["surface_id"]})
    d.post("/desktop", {"action": "workspace", "id": 1})

    # 7. Close both running guests cleanly -> zero VM arena leaked. A close can wait two seconds
    #    for its snapshot, so request each close once and wait for that session to leave.
    while (info := vm_win())["active"]:
        closing = info["surface_id"]
        d.post("/desktop", {"action": "close", "app": "guest", "surface_id": closing})
        end = time.monotonic() + 15
        while closing in surfaces(vm_win()):
            assert time.monotonic() < end, vm_win()
            time.sleep(0.05)
    # Without the snapshots, the launch below is a cold start.
    wait_released(d)

    # 8. Start a third launch (Chrome) and immediately cancel before first frame -> clean release!
    d.post("/desktop", {"action": "open", "app": "guest", "surface_id": 0, "x": 400, "y": 72, "w": 1120, "h": 735})
    menu_cancel = d.screen("guest-menu-cancel")
    rows_c = menu_buttons(menu_cancel, blue)
    assert len(rows_c) == 1, rows_c
    d.click(rows_c[0])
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
            exercise=lambda port: exercise_desktop(CranosClient("127.0.0.1", port), tmp / "serial.log", args.capture),
        )
        narrow_tmp = tmp / "narrow"
        narrow_tmp.mkdir()
        probe(
            narrow_tmp,
            image,
            virtual_clock=True,
            vga="cirrus",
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
