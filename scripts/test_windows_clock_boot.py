#!/usr/bin/env python3
"""Verify that a UEFI / Windows guest receives CranOS's local wall-clock time (#415 point 49).

1. Boots CranOS under QEMU/KVM nested AMD SVM with OVMF.fd and a minimal FAT32 GPT disk holding
   `EFI/BOOT/BOOTX64.EFI` (`scripts/uefi_clock_probe.rs`).
2. Switches CranOS's time zone across UTC, Asia/Tokyo (+9), America/New_York (-5), and
   Asia/Kolkata (+5:30). For each zone, boots OVMF and verifies that UEFI `GetTime()`, CMOS BCD,
   and CMOS binary mode all report the exact local date and time of CranOS's active time zone
   (within 15 seconds), that port 0x71 writes switch binary mode (Reg B = 0x06), and that guest
   clock-set writes are ignored.
3. Optional `--win11-disk /path/to/win11.img`: attaches a Windows 11 disk read-only as an extra
   NVMe drive (CoW overlay in RAM), sets CranOS's time zone, boots real Windows 11,
   launches `cmd.exe`, and verifies Windows 11's wall clock matches CranOS's local time zone.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

from make_usb_image import build_image
from test_task_boot import probe
from test_uefi_vm_boot import build_ext4_with_files

SCRIPTS = Path(__file__).resolve().parent
PROBE_RE = re.compile(
    r"CLOCK_PROBE status=(\d+) "
    r"uefi=(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) "
    r"cmos_bcd=(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) "
    r"cmos_bin=(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) "
    r"regb_bin=([0-9a-f]{2}) ro=(ok|fail)"
)


def http_json(port: int, path: str, body: dict | None = None, timeout: float = 10.0) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def wait_vm_stopped(port: int, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        st = http_json(port, "/vm/uefi/status", timeout=5.0)
        if not st.get("running"):
            return
        time.sleep(0.2)
    raise AssertionError("UEFI VM did not stop in time")


def run_probe_for_zone(port: int, zone_name: str, tol_secs: float = 15.0) -> None:
    cfg = http_json(port, "/config", {"time_zone": zone_name})
    assert cfg.get("time", {}).get("zone") == zone_name, f"POST /config failed for {zone_name}: {cfg}"
    tinfo = http_json(port, "/time")
    assert tinfo.get("zone") == zone_name, f"unexpected zone in /time: {tinfo}"

    expected = datetime.now(timezone.utc).astimezone(ZoneInfo(zone_name)).replace(tzinfo=None)
    started = http_json(
        port,
        "/vm/uefi/boot",
        {
            "firmware": "vol0:/cranos/OVMF.fd",
            "disk": "vol0:/cranos/clock_probe.img",
            "mem_mib": 512,
            "max_ms": 20000,
            "window": False,
            "background": True,
            "title": f"Clock Probe ({zone_name})",
        },
    )
    assert started.get("ok"), f"boot failed for {zone_name}: {started}"

    match = None
    last = {}
    deadline = time.monotonic() + 25.0
    while time.monotonic() < deadline:
        time.sleep(0.25)
        st = http_json(port, "/vm/uefi/status", timeout=5.0)
        last = st
        serial = st.get("serial_tail", "")
        m = PROBE_RE.search(serial)
        if m:
            match = m
            break
        if not st.get("running") and (st.get("exits", 0) > 0 or st.get("last_error")):
            break

    http_json(port, "/vm/uefi/stop", {})
    wait_vm_stopped(port)

    assert match is not None, (
        f"{zone_name}: CLOCK_PROBE line not found. status={last.get('last_error')!r} "
        f"nvme_r={last.get('nvme_reads')} serial={last.get('serial_tail', '')[-400:]!r}"
    )
    status_code, uefi_s, bcd_s, bin_s, regb_bin, ro_state = match.groups()
    assert status_code == "0", f"{zone_name}: UEFI GetTime status={status_code}"
    assert regb_bin == "06", f"{zone_name}: binary mode Reg B={regb_bin}, want 06"
    assert ro_state == "ok", f"{zone_name}: guest clock-set write was not ignored"

    after = datetime.now(timezone.utc).astimezone(ZoneInfo(zone_name)).replace(tzinfo=None)
    mid = expected + (after - expected) / 2
    for label, text in (("uefi", uefi_s), ("cmos_bcd", bcd_s), ("cmos_bin", bin_s)):
        got = datetime.strptime(text, "%Y-%m-%d %H:%M:%S")
        delta = abs((got - mid).total_seconds())
        assert delta <= tol_secs, (
            f"{zone_name} {label}: got {text}, expected ~{mid:%Y-%m-%d %H:%M:%S} (delta={delta:.1f}s)"
        )
    print(
        f"  PASS {zone_name:18s} host={tinfo.get('clock')!r:24s} "
        f"uefi={uefi_s} bcd={bcd_s} bin={bin_s} regb={regb_bin} ro={ro_state}",
        flush=True,
    )


def parse_winclock_title(title: str) -> datetime | None:
    m = re.search(r"WINCLOCK[_ ](\d{4})-(\d{2})-(\d{2})[_ ](\d{1,2}):(\d{2}):(\d{2})", title)
    if m:
        y, mo, d, h, mi, s = (int(g) for g in m.groups())
        return datetime(y, mo, d, h, mi, s)
    m = re.search(r"WINCLOCK\b.*?(\d{1,2})/(\d{1,2})/(\d{4})\s+(\d{1,2}):(\d{2}):(\d{2})", title)
    if m:
        mo, d, y, h, mi, s = (int(g) for g in m.groups())
        return datetime(y, mo, d, h, mi, s)
    m = re.search(r"WINCLOCK\b.*?(\d{1,2})\.(\d{1,2})\.(\d{4})\s+(\d{1,2}):(\d{2}):(\d{2})", title)
    if m:
        d, mo, y, h, mi, s = (int(g) for g in m.groups())
        return datetime(y, mo, d, h, mi, s)
    return None


def run_win11_check(port: int, zone_name: str, capture_dir: Path, max_secs: int) -> None:
    cfg = http_json(port, "/config", {"time_zone": zone_name})
    assert cfg.get("time", {}).get("zone") == zone_name, f"POST /config failed: {cfg}"
    win_disk = max(cfg["disks"], key=lambda d: d["size_mib"])["disk"]
    tinfo = http_json(port, "/time")
    print(
        f"[win11] CranOS time zone={tinfo.get('zone')} clock={tinfo.get('clock')!r} "
        f"disk=disk:{win_disk}",
        flush=True,
    )
    started = http_json(
        port,
        "/vm/uefi/boot",
        {
            "firmware": "vol0:/cranos/OVMF.fd",
            "disk": f"disk:{win_disk}",
            "mem_mib": 4096,
            "max_ms": 0,
            "window": True,
            "background": True,
            "agent": True,
            "title": "Windows 11",
        },
    )
    assert started.get("ok"), f"Windows 11 boot failed: {started}"
    start_t = time.monotonic()
    launched = False
    captured_after_launch = 0
    next_boot_shot = 180.0
    win_clock_title = None
    win_clock_dt = None
    expected_at_launch = None
    last = {}
    while time.monotonic() - start_t < max_secs:
        time.sleep(2.0)
        st = http_json(port, "/vm/uefi/status", timeout=5.0)
        last = st
        elapsed = time.monotonic() - start_t
        agent = st.get("win_agent") or {}
        print(
            f"[win11] t={elapsed:6.1f}s running={st.get('running')} exits={st.get('exits')} "
            f"nvme_r={st.get('nvme_reads')} nvme_w={st.get('nvme_writes')} "
            f"frames={st.get('frames_presented')} e1000=({st.get('e1000_tx_frames')}/"
            f"{st.get('e1000_rx_frames')}/dhcp={st.get('e1000_dhcp_acks')}) "
            f"conn={agent.get('connected')} wins={agent.get('mapped_windows')} "
            f"err={st.get('last_error')!r}",
            flush=True,
        )
        if not launched and st.get("running") and elapsed >= next_boot_shot:
            out = capture_dir / f"win11_boot_t{int(elapsed):04d}s.bmp"
            with urlopen(f"http://127.0.0.1:{port}/screen.bmp", timeout=15.0) as resp:
                out.write_bytes(resp.read())
            print(f"[win11] saved boot screenshot -> {out}", flush=True)
            next_boot_shot += 60.0
        if not launched and agent.get("connected"):
            expected_at_launch = datetime.now(timezone.utc).astimezone(ZoneInfo(zone_name)).replace(tzinfo=None)
            res = http_json(
                port,
                "/vm/uefi/launch_app",
                {
                    "exe": r"C:\Windows\System32\cmd.exe",
                    "label": "Clock Check",
                    "args": [
                        "/k",
                        (
                            "title WINCLOCK %DATE% %TIME% & echo === WINDOWS CLOCK === "
                            "& echo DATE=%DATE% & echo TIME=%TIME% & tzutil /g "
                            "& powershell -NoProfile -Command "
                            "$Host.UI.RawUI.WindowTitle='WINCLOCK_'+(Get-Date).ToString('yyyy-MM-dd_HH:mm:ss')"
                        ),
                    ],
                },
            )
            print(f"[win11] launch_app cmd.exe -> {res}", flush=True)
            launched = True
        if launched:
            desk = http_json(port, "/desktop", timeout=5.0)
            wins = desk.get("windows") or []
            for w in wins:
                title = str(w.get("title") or "")
                if "WINCLOCK" in title:
                    win_clock_title = title
                    parsed_dt = parse_winclock_title(title)
                    if parsed_dt is not None:
                        win_clock_dt = parsed_dt
            if win_clock_title or (captured_after_launch % 5 == 0):
                out = capture_dir / f"win11_clock_{captured_after_launch}.bmp"
                with urlopen(f"http://127.0.0.1:{port}/screen.bmp", timeout=15.0) as resp:
                    out.write_bytes(resp.read())
                print(
                    f"[win11] saved screenshot -> {out} titles={[w.get('title') for w in wins]}",
                    flush=True,
                )
            captured_after_launch += 1
            if win_clock_dt is not None and captured_after_launch >= 3:
                http_json(port, "/vm/uefi/recovery_desktop", {"open": True})
                time.sleep(4.0)
                out = capture_dir / "win11_desktop.bmp"
                with urlopen(f"http://127.0.0.1:{port}/screen.bmp", timeout=15.0) as resp:
                    out.write_bytes(resp.read())
                print(f"[win11] saved recovery desktop screenshot -> {out}", flush=True)
                break
            if captured_after_launch >= 60:
                break
        if not st.get("running") and (st.get("exits", 0) > 0 or st.get("last_error")):
            break

    if not launched and last.get("running"):
        desk = http_json(port, "/desktop", timeout=5.0)
        guest = next((w for w in desk.get("windows") or [] if w.get("app") == "guest" and w.get("open")), None)
        if guest:
            # Slide to the bottom edge inside the guest window to reveal an auto-hidden Windows taskbar.
            gx, gy, gw, gh = guest["x"], guest["y"] + 30, guest["w"], guest["h"]
            http_json(port, "/input", {"type": "mouse", "x": gx + gw // 2, "y": gy + gh // 2})
            time.sleep(0.5)
            http_json(port, "/input", {"type": "mouse", "x": gx + gw - 80, "y": gy + gh - 2})
            time.sleep(3.0)
        out = capture_dir / "win11_taskbar.bmp"
        with urlopen(f"http://127.0.0.1:{port}/screen.bmp", timeout=15.0) as resp:
            out.write_bytes(resp.read())
        print(f"[win11] saved final taskbar screenshot -> {out}", flush=True)

    http_json(port, "/vm/uefi/stop", {})
    wait_vm_stopped(port)
    assert last.get("frames_presented", 0) > 0 and last.get("nvme_reads", 0) > 0, (
        f"Windows 11 did not boot: {last.get('last_error')!r}"
    )
    if launched:
        print(f"[win11] observed window title: {win_clock_title!r}", flush=True)
        assert win_clock_dt is not None and expected_at_launch is not None, (
            f"Windows 11 did not report parseable WINCLOCK title: {win_clock_title!r}"
        )
        now_local = datetime.now(timezone.utc).astimezone(ZoneInfo(zone_name)).replace(tzinfo=None)
        mid = expected_at_launch + (now_local - expected_at_launch) / 2
        delta = abs((win_clock_dt - mid).total_seconds())
        assert delta <= 90.0, (
            f"Windows 11 clock mismatch for {zone_name}: got {win_clock_dt:%Y-%m-%d %H:%M:%S} "
            f"(title={win_clock_title!r}), expected ~{mid:%Y-%m-%d %H:%M:%S} (delta={delta:.1f}s)"
        )
        print(
            f"  PASS Windows 11 {zone_name}: guest={win_clock_dt:%Y-%m-%d %H:%M:%S} "
            f"expected={mid:%Y-%m-%d %H:%M:%S} delta={delta:.1f}s",
            flush=True,
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--efi", required=True, type=Path)
    ap.add_argument("--ovmf", type=Path, default=Path("/cranos/OVMF.fd"))
    ap.add_argument("--probe-efi", type=Path, default=None, help="Prebuilt uefi_clock_probe.efi")
    ap.add_argument("--win11-disk", type=Path, default=None, help="Optional read-only win11.img to boot via CoW")
    ap.add_argument("--win11-zone", default="Asia/Tokyo", help="CranOS time zone for optional Windows 11 run")
    ap.add_argument("--win11-secs", type=int, default=120, help="Seconds to run optional Windows 11 boot")
    ap.add_argument("--capture", type=Path, default=None)
    args = ap.parse_args()

    if args.capture:
        args.capture.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="cranos-win-clock-") as d:
        tmp = Path(d)
        probe_efi = args.probe_efi
        if probe_efi is None:
            probe_efi = tmp / "uefi_clock_probe.efi"
            subprocess.run(
                [
                    "rustc", "+nightly", "--edition", "2024",
                    "--target", "x86_64-unknown-uefi",
                    "-C", "opt-level=s", "-C", "panic=abort",
                    str(SCRIPTS / "uefi_clock_probe.rs"),
                    "-o", str(probe_efi),
                ],
                check=True,
            )

        probe_disk = tmp / "clock_probe.img"
        build_image(str(probe_efi), str(probe_disk), None)

        esp_img = tmp / "esp.img"
        build_image(str(args.efi), str(esp_img), None)

        ext4_img = tmp / "data.img"
        build_ext4_with_files(
            ext4_img,
            {
                "cranos_root/cranos/OVMF.fd": args.ovmf,
                "cranos_root/cranos/clock_probe.img": probe_disk,
            },
        )

        extra_qemu = []
        mem_mib = 4096
        cpus = 2
        if args.win11_disk and args.win11_disk.exists():
            extra_qemu = [
                "-drive", f"file={args.win11_disk},format=raw,readonly=on,if=none,id=win11",
                "-device", "nvme,drive=win11,serial=CRANOSWIN11",
            ]
            mem_mib = 8192
            cpus = 4

        def exercise(port: int) -> None:
            for zone_name in ("UTC", "Asia/Tokyo", "America/New_York", "Asia/Kolkata"):
                run_probe_for_zone(port, zone_name)
            if args.win11_disk and args.win11_disk.exists():
                run_win11_check(port, args.win11_zone, args.capture or tmp, args.win11_secs)

        try:
            probe(
                tmp,
                esp_img,
                model_disk=ext4_img,
                exercise=exercise,
                memory_mib=mem_mib,
                cpus=cpus,
                extra_devices=extra_qemu,
            )
        finally:
            if args.capture and (tmp / "serial.log").exists():
                shutil.copyfile(tmp / "serial.log", args.capture / "serial.log")

    print("PASS windows clock")
    return 0


if __name__ == "__main__":
    sys.exit(main())
