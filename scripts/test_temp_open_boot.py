#!/usr/bin/env python3
"""Verify #415 point 97 and #541/#542 interaction on nested AMD SVM (`guest-test.yml`).

Exercises one persistent Linux program (`Note`, Wayland V2 window via `twins own`) backed by
a disposable `CRANVOL1` home and `base:@linux` forks across:
1. Saved -> Temporary via System Settings -> Apps (`Open`); closing Temporary keeps Saved usable.
2. Saved -> Temporary via Launcher (`OpenOrResumeContainer`); closing Saved keeps Temporary usable.
3. Temporary -> Saved via System Settings -> Apps (`Open`) and All Containers (`Open Saved`).
4. Quit Saved while Temporary stays open, then immediately reopen Saved: only Saved gets a fresh
   fork (`open_after_quit`) while Temporary stays alive and interactive.
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "linux_app"))

from build import build_compositor  # noqa: E402
from cranos_ctl import CranosClient
from linux_guest import new_surface, surfaces
from make_guest_volume import create_gpt
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_guest_windows_boot import (
    START,
    add_files,
    build_client,
    libraries,
    wait_windows,
    windows,
)
from test_installer_readiness_boot import press_in_settings, scroll_to_control, wait
from test_rust_app import Desktop
from test_task_boot import probe


def session_modes(info: dict) -> dict[int, bool]:
    return {s["surface_id"]: bool(s["saved"]) for s in info.get("sessions", [])}


def wait_sessions(d: Desktop, predicate, describe: str, timeout_s: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        last = d.get("/vm/window")
        if predicate(last):
            return last
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {describe}: {last}")


def warm_base(d: Desktop, log: Path, timeout_s: float = 90.0) -> float:
    off = len(log.read_text(errors="replace"))
    t0 = time.monotonic()
    rep = d.post("/vm/warm_base", {"image": "desktop"})
    assert rep.get("ok") is True, rep
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        snaps = [s["name"] for s in d.get("/vm/snapshots").get("snapshots", [])]
        if "base:@linux" in snaps:
            return (time.monotonic() - t0) * 1000.0
        time.sleep(0.1)
    raise AssertionError(f"base:@linux timed out:\n{log.read_text(errors='replace')[off:]}")


def wait_fork(log: Path, off: int, snap_name: str = "base:@linux", timeout_s: float = 15.0) -> int:
    pat = re.compile(rf"\[vm-snapshot\] forked '{re.escape(snap_name)}' \(\d+ vcpus, cookie_v=\d+\) in (\d+) us")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        delta = log.read_text(errors="replace")[off:]
        m = pat.search(delta)
        if m:
            return int(m.group(1))
        time.sleep(0.05)
    raise AssertionError(f"missing fork marker for {snap_name}:\n{log.read_text(errors='replace')[off:]}")


def open_settings_tab(d: Desktop, tab: str, *, x: int = 120) -> None:
    d.post("/desktop", {"action": "open", "app": "system", "x": x, "y": 50, "w": 1100, "h": 760})
    d.press(tag=f"settings:{tab}")


def set_container_session_mode(d: Desktop, index: int, temporary: bool) -> None:
    open_settings_tab(d, "storage")
    press_in_settings(d, f"container:session:{index}")
    wanted = "Temporary session" if temporary else "Saved session"
    choice = wait(
        lambda: next(
            (c for c in d.controls() if c["label"] == wanted and c["owner"] != "desktop:system"),
            None,
        ),
        lambda: (f"menu choice {wanted!r} not found", d.controls()),
    )
    d.click(d.center(choice))
    expected = "temporary" if temporary else "saved"
    wait(
        lambda: d.get("/config")["catalog"][index]["default_persistence"] == expected or None,
        lambda: ("persistence did not update", d.get("/config")["catalog"][index]),
    )


def click_apps_open(d: Desktop, app_id: str) -> None:
    open_settings_tab(d, "apps")
    press_in_settings(d, f"app:open:{app_id}")


def key_count(title: str) -> int:
    m = re.search(r"\bkeys (\d+)\b", title)
    assert m is not None, f"unexpected twins window title: {title!r}"
    return int(m.group(1))


def focus_window(d: Desktop, surface_id: int, host_id: int) -> None:
    d.post("/desktop", {"action": "focus", "app": "guest", "surface_id": surface_id})
    wait_windows(d, f"focus window {host_id}", lambda ws: host_id in ws and ws[host_id]["focused"])


def prove_responsive(d: Desktop, surface_id: int, host_id: int, label: str) -> int:
    focus_window(d, surface_id, host_id)
    before = key_count(windows(d)[host_id]["title"])
    d.post("/input", {"type": "key", "code": "a"})
    ws = wait_windows(
        d,
        f"{label} key count increment",
        lambda ws: host_id in ws and key_count(ws[host_id]["title"]) == before + 1 and ws,
    )
    return key_count(ws[host_id]["title"])


def close_surface(d: Desktop, surface_id: int) -> None:
    d.post("/desktop", {"action": "focus", "app": "guest", "surface_id": surface_id})
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": surface_id})


def wait_new_window(d: Desktop, existing: set[int], label: str) -> int:
    ws = wait_windows(d, label, lambda ws: set(ws) - existing)
    assert len(ws) == 1, (label, ws)
    return next(iter(ws))


def exercise(client: CranosClient, log: Path, capture: Path) -> None:
    d = Desktop(client, capture)
    warm_ms = warm_base(d, log)
    print(f"PASS [0/4] base:@linux prepared in {warm_ms:.1f}ms", flush=True)

    apps_payload = d.get("/apps")
    note_apps = [a for a in apps_payload["apps"] if a["command"] == "note"]
    assert len(note_apps) == 1, apps_payload["apps"]
    app_id = note_apps[0]["id"]

    # 1. Saved -> Temporary via System Settings -> Apps -> Open.
    known_sids = surfaces(d.get("/vm/window"))
    known_wins = set(windows(d))
    off = len(log.read_text(errors="replace"))
    click_apps_open(d, app_id)
    saved_sid = new_surface(d, known_sids, timeout=30)
    saved_win = wait_new_window(d, known_wins, "initial Saved window")
    fork1 = wait_fork(log, off)
    assert key_count(windows(d)[saved_win]["title"]) == 0, windows(d)[saved_win]
    saved_keys1 = prove_responsive(d, saved_sid, saved_win, "saved1")
    assert saved_keys1 == 1
    assert session_modes(d.get("/vm/window")) == {saved_sid: True}

    # Clicking Open again while still Saved focuses Saved instead of starting a second session.
    click_apps_open(d, app_id)
    wait_windows(d, "Saved refocused", lambda ws: saved_win in ws and ws[saved_win]["focused"])
    assert session_modes(d.get("/vm/window")) == {saved_sid: True}, d.get("/vm/window")

    # Set Note to Temporary, then click Open in Settings -> Apps: must launch Temporary beside Saved.
    set_container_session_mode(d, 0, temporary=True)
    known_sids = surfaces(d.get("/vm/window"))
    known_wins = set(windows(d))
    off = len(log.read_text(errors="replace"))
    click_apps_open(d, app_id)
    temp_sid = new_surface(d, known_sids, timeout=30)
    temp_win = wait_new_window(d, known_wins, "Temporary window beside Saved")
    fork2 = wait_fork(log, off)
    assert temp_sid != saved_sid and temp_win != saved_win
    assert key_count(windows(d)[temp_win]["title"]) == 0, windows(d)[temp_win]
    assert session_modes(d.get("/vm/window")) == {saved_sid: True, temp_sid: False}
    assert prove_responsive(d, temp_sid, temp_win, "temp1") == 1
    d.screen("stage1-saved-and-temp")

    # Closing Temporary must leave Saved alive and interactive with its previous state,
    # and must never capture the Temporary session into app:desktop/note.
    close_off = len(log.read_text(errors="replace"))
    close_surface(d, temp_sid)
    wait_sessions(d, lambda info: session_modes(info) == {saved_sid: True}, "saved survivor")
    wait_windows(d, "only saved window remains", lambda ws: set(ws) == {saved_win})
    assert "captured 'app:desktop/note'" not in log.read_text(errors="replace")[close_off:], (
        "closing a Temporary session of a persistent-home app captured app:desktop/note"
    )
    assert key_count(windows(d)[saved_win]["title"]) == saved_keys1
    saved_keys2 = prove_responsive(d, saved_sid, saved_win, "saved1-survivor")
    assert saved_keys2 == 2
    print(f"PASS [1/4] Saved -> Temporary via Settings Open (forks {fork1}us, {fork2}us); Saved survived", flush=True)

    # 2. Saved -> Temporary via Launcher (OpenOrResumeContainer); closing Saved keeps Temporary usable.
    known_sids = surfaces(d.get("/vm/window"))
    known_wins = set(windows(d))
    off = len(log.read_text(errors="replace"))
    d.press(tag="dock:launcher")
    d.press(tag="launcher:container:0")
    temp_sid2 = new_surface(d, known_sids, timeout=30)
    temp_win2 = wait_new_window(d, known_wins, "Temporary window from Launcher")
    fork3 = wait_fork(log, off)
    assert key_count(windows(d)[temp_win2]["title"]) == 0
    assert session_modes(d.get("/vm/window")) == {saved_sid: True, temp_sid2: False}
    temp2_keys1 = prove_responsive(d, temp_sid2, temp_win2, "temp2")
    assert temp2_keys1 == 1

    close_surface(d, saved_sid)
    wait_sessions(d, lambda info: session_modes(info) == {temp_sid2: False}, "temp2 survivor")
    wait_windows(d, "only temp2 window remains", lambda ws: set(ws) == {temp_win2})
    assert key_count(windows(d)[temp_win2]["title"]) == temp2_keys1
    temp2_keys2 = prove_responsive(d, temp_sid2, temp_win2, "temp2-survivor")
    assert temp2_keys2 == 2
    print(f"PASS [2/4] Saved -> Temporary via Launcher (fork {fork3}us); Temporary survived Saved close", flush=True)

    # 3. Reverse order: Temporary -> Saved via Settings -> Apps -> Open, and via All Containers -> Open Saved.
    #    Because Stage 2 closed Saved (capturing app:desktop/note with saved_keys2 == 2) and Temporary
    #    never clobbered or deleted Saved's snapshot, reopening Saved must restore app:desktop/note
    #    with its preserved key count alongside the running Temporary window.
    set_container_session_mode(d, 0, temporary=False)
    known_sids = surfaces(d.get("/vm/window"))
    known_wins = set(windows(d))
    off = len(log.read_text(errors="replace"))
    click_apps_open(d, app_id)
    saved_sid2 = new_surface(d, known_sids, timeout=30)
    saved_win2 = wait_new_window(d, known_wins, "Saved window alongside Temporary")
    fork_rev1 = wait_fork(log, off, "app:desktop/note")
    assert session_modes(d.get("/vm/window")) == {temp_sid2: False, saved_sid2: True}
    assert key_count(windows(d)[saved_win2]["title"]) == saved_keys2, windows(d)[saved_win2]
    saved_keys3 = prove_responsive(d, saved_sid2, saved_win2, "saved2")
    assert saved_keys3 == saved_keys2 + 1
    close_surface(d, saved_sid2)
    wait_sessions(d, lambda info: session_modes(info) == {temp_sid2: False}, "temp2 survivor after reverse")
    temp2_keys3 = prove_responsive(d, temp_sid2, temp_win2, "temp2-after-reverse")
    assert temp2_keys3 == 3

    # Open Saved from All Containers (`StartGuest(Some(0), false)`) while Temporary is still running.
    known_sids = surfaces(d.get("/vm/window"))
    known_wins = set(windows(d))
    off = len(log.read_text(errors="replace"))
    d.press(tag="dock:launcher")
    d.press(tag="launcher:containers")
    d.press(tag="guest:saved:0")
    saved_sid3 = new_surface(d, known_sids, timeout=30)
    saved_win3 = wait_new_window(d, known_wins, "Saved window from All Containers")
    fork_rev2 = wait_fork(log, off, "app:desktop/note")
    assert session_modes(d.get("/vm/window")) == {temp_sid2: False, saved_sid3: True}
    assert key_count(windows(d)[saved_win3]["title"]) == saved_keys3, windows(d)[saved_win3]
    saved3_keys = prove_responsive(d, saved_sid3, saved_win3, "saved3")
    assert saved3_keys == saved_keys3 + 1
    print(
        f"PASS [3/4] Temporary -> Saved restored app:desktop/note via Settings Open ({fork_rev1}us) "
        f"and All Containers ({fork_rev2}us)",
        flush=True,
    )

    # 4. #541 + #542 regression: Quit Saved while Temporary stays open, then immediately reopen Saved.
    #    Keep Settings -> Apps open beside the window so clicking Open immediately after Quit
    #    exercises `open_after_quit` while Saved is retiring and Temporary stays open.
    open_settings_tab(d, "apps", x=600)
    scroll_to_control(d, f"app:open:{app_id}")
    focus_window(d, saved_sid3, saved_win3)
    d.press(tag="bar:app")
    d.press(tag="menu:quit")
    wait_windows(d, "saved3 window closed on Quit", lambda ws: saved_win3 not in ws and temp_win2 in ws)
    off = len(log.read_text(errors="replace"))
    d.press(tag=f"app:open:{app_id}")
    saved_win4 = wait_new_window(d, {temp_win2, saved_win3}, "fresh Saved window after Quit")
    fork4 = wait_fork(log, off)
    final_info = wait_sessions(
        d,
        lambda info: saved_sid3 not in surfaces(info)
        and temp_sid2 in surfaces(info)
        and len(session_modes(info)) == 2,
        "old saved3 ended and new saved4 running beside temp2",
    )
    modes = session_modes(final_info)
    [saved_sid4] = [sid for sid in modes if sid != temp_sid2]
    assert modes == {temp_sid2: False, saved_sid4: True}, modes
    assert key_count(windows(d)[saved_win4]["title"]) == 0, windows(d)[saved_win4]
    assert key_count(windows(d)[temp_win2]["title"]) == temp2_keys3, windows(d)[temp_win2]
    assert prove_responsive(d, temp_sid2, temp_win2, "temp2-after-saved-quit") == temp2_keys3 + 1
    assert prove_responsive(d, saved_sid4, saved_win4, "saved4-fresh") == 1
    d.screen("stage4-after-quit-reopen")

    for sid in (saved_sid4, temp_sid2):
        close_surface(d, sid)
    wait_sessions(d, lambda info: not session_modes(info), "all sessions closed")
    assert log.read_text(errors="replace").count("[linux-base] preparing") == 1
    print(
        f"PASS [4/4] Quit Saved while Temporary runs + immediate reopen Saved (fresh fork {fork4}us); "
        f"Temporary untouched, 1 base:@linux build total",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("efi", "kernel", "initrd", "bundle", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="cranos-t97-") as directory:
        tmp = Path(directory)
        server, client = build_compositor(tmp), build_client(tmp)
        note_sh = tmp / "note.sh"
        note_sh.write_text(START.replace("{arguments}", "own"), encoding="utf-8")

        image = tmp / "desktop.img"
        shutil.copyfile(args.bundle / "desktop.img", image)
        add_files(
            image,
            {
                "/wl_headless": server,
                "/twins": client,
                "/apps/note.sh": note_sh,
                **libraries(server, ("libwayland-server.so", "libvulkan.so")),
            },
        )

        home_disk = tmp / "home.img"
        home_id = create_gpt(home_disk, [64])[0][0]
        cfg = tmp / "LINUX.CFG"
        cfg.write_text(f"desktop note+home={home_id} Note\n", encoding="utf-8")

        esp = tmp / "esp.img"
        build_image(
            str(args.efi),
            str(esp),
            None,
            extra_esp_files=[("CRANOSBL.CPO", str(args.initrd)), ("LINUX.CFG", str(cfg))],
        )
        disk = tmp / "disk.img"
        build_gpt_ext4_disk(
            str(image),
            str(disk),
            str(tmp / "root"),
            kernel=str(args.kernel),
            others={"cranos/vmlinuz-cranos-app": str(args.kernel)},
        )
        probe(
            tmp,
            esp,
            model_disk=disk,
            volumes=[home_disk],
            cpus=4,
            memory_mib=8192,
            exercise=lambda port: exercise(CranosClient("127.0.0.1", port), tmp / "serial.log", args.capture),
        )


if __name__ == "__main__":
    main()
