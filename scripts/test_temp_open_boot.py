#!/usr/bin/env python3
"""Verify #415 point 97 end-to-end on nested AMD SVM with `base:@linux` forks.

Covers both Saved -> Temporary and Temporary -> Saved launch orders across
System Settings -> Apps (`Open`), Launcher (`OpenOrResumeContainer`), and
All Containers (`Open Saved`), verifying that closing either session leaves
the other alive and usable.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "linux_app"))

import build as linux_build
from cranos_ctl import CranosClient
from linux_guest import new_surface, surfaces
from make_usb_image import build_image
from test_base_template_boot import (
    build_multi_image_disk,
    wait_fork_us,
    wait_vfs_report,
    wait_visible_app,
    warm_base,
    write_xcalc_app,
)
from test_installer_readiness_boot import press_in_settings, wait
from test_linux_app import picker
from test_pooled_vfs_boot import (
    NET_CFG,
    build_initrd,
    build_storage_initrd,
    start_qemu,
    vfs,
    wait_app_released,
    wait_storage_ready,
)
from test_rust_app import Desktop

COLOR_NOTE = (0x20, 0xC0, 0x80)


def build_note_image(out_img: Path) -> None:
    out_img.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-t97-img-", dir=out_img.parent) as td:
        temp = Path(td)
        tree = temp / "tree"
        img = linux_build.Image(tree)
        img.base(temp)
        img.calculator()

        vfs_bin = temp / "vfs_ro"
        subprocess.run(
            ["cc", "-O2", "-Wall", "-Wextra", "-Werror", str(SCRIPTS / "linux_app/vfs_ro.c"), "-o", str(vfs_bin)],
            check=True,
        )
        img.binary(vfs_bin, "vfs_ro")
        img.write("etc/cran-vfs-ro-v1", "1\n")
        img.write("etc/cran-vfs-daemon-v1", "1\n")

        write_xcalc_app(
            tree,
            "note",
            "#20c080",
            "540x580+10+60",
            'if [[ -f "$HOME/saved_marker.txt" ]]; then had=1; else had=0; fi\n'
            'printf "seen\\n" >> "$HOME/saved_marker.txt"\n'
            'printf "had=%s\\ndone=1\\n" "$had" > "$HOME/report.txt"\n',
        )
        img.pack(out_img)


def wait_sessions(d: Desktop, predicate, describe, timeout_s: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        last = d.get("/vm/window")
        if predicate(last):
            return last
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {describe}: {last}")


def session_modes(info: dict) -> dict[int, bool]:
    return {s["surface_id"]: bool(s["saved"]) for s in info.get("sessions", [])}


def open_settings_tab(d: Desktop, tab: str) -> None:
    d.post("/desktop", {"action": "open", "app": "system", "x": 120, "y": 50, "w": 1100, "h": 760})
    press_in_settings(d, f"settings:tab:{tab}")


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


def close_surface(d: Desktop, surface_id: int) -> None:
    d.post("/desktop", {"action": "focus", "app": "guest", "surface_id": surface_id})
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": surface_id})


def click_apps_open(d: Desktop, app_id: str) -> None:
    open_settings_tab(d, "apps")
    press_in_settings(d, f"app:open:{app_id}")


def exercise(d: Desktop, log: Path, *, max_stall_ms: float) -> None:
    baseline = wait_storage_ready(d)
    warm_ms = warm_base(d, log, "t97")
    print(f"PASS [0/4] base:@linux prepared in {warm_ms:.1f}ms", flush=True)

    apps_payload = d.get("/apps")
    note_apps = [a for a in apps_payload["apps"] if a["command"] == "note"]
    assert len(note_apps) == 1, apps_payload["apps"]
    app_id = note_apps[0]["id"]

    # 1. Saved -> Temporary via System Settings -> Apps -> Open.
    known = surfaces(d.get("/vm/window"))
    off = len(log.read_text(errors="replace"))
    t0 = time.monotonic()
    click_apps_open(d, app_id)
    saved_sid = new_surface(d, known, timeout=20)
    wait_visible_app(d, saved_sid, COLOR_NOTE, "t97-saved1", t0=t0, max_rtt_ms=max_stall_ms)
    wait_fork_us(log, off, "base:@linux", expected_cookie_v=2)
    rep1 = wait_vfs_report(d, "/vol0/homes/note/report.txt")
    assert rep1["had"] == "0", rep1
    assert session_modes(d.get("/vm/window")) == {saved_sid: True}

    # Clicking Open again while still Saved focuses the running Saved session instead of spawning a second one.
    click_apps_open(d, app_id)
    time.sleep(0.6)
    assert session_modes(d.get("/vm/window")) == {saved_sid: True}, d.get("/vm/window")

    # Switch Note to Temporary in Settings -> Storage, then click Open in Settings -> Apps.
    set_container_session_mode(d, 0, temporary=True)
    known = surfaces(d.get("/vm/window"))
    off = len(log.read_text(errors="replace"))
    t0 = time.monotonic()
    click_apps_open(d, app_id)
    temp_sid = new_surface(d, known, timeout=20)
    assert temp_sid != saved_sid
    wait_visible_app(d, temp_sid, COLOR_NOTE, "t97-temp1", t0=t0, max_rtt_ms=max_stall_ms)
    wait_fork_us(log, off, "base:@linux", expected_cookie_v=2)
    modes = session_modes(d.get("/vm/window"))
    assert modes == {saved_sid: True, temp_sid: False}, modes

    # Closing the Temporary session must leave the Saved session alive and visibly usable.
    close_surface(d, temp_sid)
    after_temp_close = wait_sessions(
        d, lambda info: session_modes(info) == {saved_sid: True}, "saved survivor after closing temp"
    )
    assert after_temp_close["surface_id"] == saved_sid and after_temp_close["saved"] is True, after_temp_close
    wait_visible_app(d, saved_sid, COLOR_NOTE, "t97-saved1-survivor", t0=time.monotonic(), max_rtt_ms=max_stall_ms)
    print("PASS [1/4] Saved -> Temporary via Settings -> Apps Open; closing Temporary keeps Saved usable", flush=True)

    # 2. Saved -> Temporary via Launcher (OpenOrResumeContainer) while Saved is running.
    known = surfaces(d.get("/vm/window"))
    off = len(log.read_text(errors="replace"))
    t0 = time.monotonic()
    d.press(tag="dock:launcher")
    d.press(tag="launcher:container:0")
    temp_sid2 = new_surface(d, known, timeout=20)
    assert temp_sid2 != saved_sid
    wait_visible_app(d, temp_sid2, COLOR_NOTE, "t97-temp2-launcher", t0=t0, max_rtt_ms=max_stall_ms)
    wait_fork_us(log, off, "base:@linux", expected_cookie_v=2)
    assert session_modes(d.get("/vm/window")) == {saved_sid: True, temp_sid2: False}

    # Closing the Saved session (focusing it first so /desktop close targets the active surface)
    # must leave the Temporary session alive and visibly usable.
    close_surface(d, saved_sid)
    after_saved_close = wait_sessions(
        d, lambda info: session_modes(info) == {temp_sid2: False}, "temp survivor after closing saved"
    )
    assert after_saved_close["surface_id"] == temp_sid2 and after_saved_close["saved"] is False, after_saved_close
    wait_visible_app(d, temp_sid2, COLOR_NOTE, "t97-temp2-survivor", t0=time.monotonic(), max_rtt_ms=max_stall_ms)
    # Invalidate the saved app snapshot so Stage 3 forks base:@linux fresh and re-runs note.sh.
    assert vfs(d, "unlink", "/vol0/homes/note/report.txt").get("ok") is True
    print("PASS [2/4] Saved -> Temporary via Launcher; closing Saved keeps Temporary usable", flush=True)

    # 3. Reverse order: Temporary -> Saved via System Settings -> Apps -> Open.
    set_container_session_mode(d, 0, temporary=False)
    known = surfaces(d.get("/vm/window"))
    off = len(log.read_text(errors="replace"))
    t0 = time.monotonic()
    click_apps_open(d, app_id)
    saved_sid2 = new_surface(d, known, timeout=20)
    assert saved_sid2 != temp_sid2
    wait_visible_app(d, saved_sid2, COLOR_NOTE, "t97-saved2-reverse", t0=t0, max_rtt_ms=max_stall_ms)
    wait_fork_us(log, off, "base:@linux", expected_cookie_v=2)
    assert session_modes(d.get("/vm/window")) == {temp_sid2: False, saved_sid2: True}
    # Verify the Saved session persisted and saw its earlier marker.
    rep2 = wait_vfs_report(d, "/vol0/homes/note/report.txt")
    assert rep2["had"] == "1", rep2
    close_surface(d, saved_sid2)
    wait_sessions(d, lambda info: session_modes(info) == {temp_sid2: False}, "temp survivor after reverse saved close")
    wait_visible_app(d, temp_sid2, COLOR_NOTE, "t97-temp2-survivor2", t0=time.monotonic(), max_rtt_ms=max_stall_ms)
    assert vfs(d, "unlink", "/vol0/homes/note/report.txt").get("ok") is True
    print("PASS [3/4] Temporary -> Saved via Settings -> Apps Open; closing Saved keeps Temporary usable", flush=True)

    # 4. Reverse order via All Containers -> Open Saved (UiAction::StartGuest(Some(0), false)).
    known = surfaces(d.get("/vm/window"))
    off = len(log.read_text(errors="replace"))
    t0 = time.monotonic()
    picker(d, lambda: d.get("/vm/window"))
    d.press(tag="guest:saved:0")
    saved_sid3 = new_surface(d, known, timeout=20)
    assert saved_sid3 != temp_sid2
    wait_visible_app(d, saved_sid3, COLOR_NOTE, "t97-saved3-containers", t0=t0, max_rtt_ms=max_stall_ms)
    wait_fork_us(log, off, "base:@linux", expected_cookie_v=2)
    assert session_modes(d.get("/vm/window")) == {temp_sid2: False, saved_sid3: True}

    for sid in (saved_sid3, temp_sid2):
        close_surface(d, sid)
    wait_app_released(d, baseline, drop_snapshots=False)
    assert log.read_text(errors="replace").count("[linux-base] preparing") == 1
    print("PASS [4/4] Temporary -> Saved via All Containers; clean release with 1 base:@linux build", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, required=True)
    parser.add_argument("--app-kernel", type=Path, required=True)
    parser.add_argument("--storage-kernel", type=Path, required=True)
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--max-stall-ms", type=float, default=1500.0)
    parser.add_argument("--capture", type=Path, default=None)
    args = parser.parse_args()

    if args.capture is not None:
        args.capture.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="cranos-t97-boot-") as td:
        tmp = Path(td)
        initrd = tmp / "CRANOSBL.CPO"
        scpo = tmp / "STORAGE.CPO"
        img = tmp / "t97.img"
        build_initrd(initrd)
        build_storage_initrd(scpo)
        build_note_image(img)

        catalog = tmp / "LINUX.CFG"
        catalog.write_text("t97 note+home=dir:/vol0/homes/note Note\n", encoding="utf-8")
        esp = tmp / "esp.img"
        build_image(
            str(args.efi),
            str(esp),
            None,
            extra_esp_files=[
                ("LINUX.CFG", str(catalog)),
                ("CRANOSBL.CPO", str(initrd)),
                ("STORAGE.CPO", str(scpo)),
            ],
            net_cfg=NET_CFG,
        )
        disk = tmp / "data.img"
        build_multi_image_disk([img], disk, tmp / "root", args.app_kernel, args.storage_kernel)
        proc, port, log = start_qemu(tmp, esp, disk, cpus=args.cpus)
        try:
            d = Desktop(CranosClient("127.0.0.1", port), args.capture or tmp)
            exercise(d, log, max_stall_ms=args.max_stall_ms)
        except Exception:
            if log.exists():
                print("=== CRANOS SERIAL TAIL ===", file=sys.stderr, flush=True)
                print("\n".join(log.read_text(errors="replace").splitlines()[-50:]), file=sys.stderr, flush=True)
            raise
        finally:
            if args.capture is not None and log.exists():
                shutil.copyfile(log, args.capture / "serial.log")
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    main()
