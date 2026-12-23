#!/usr/bin/env python3
"""Verify plain-language desktop launch failure notices and clean recovery on KVM.

Boot 1 (with ext4 data disk mounted):
1. Opening `/esp0/EFI/cranos/NOTES.TXT` with `Missing Reader` (confirmed absent on the only data disk):
   - Renders a plain-language `__toast` naming `Missing Reader` and advising `App Installer`,
     <= 115 chars, single line, with zero internal jargon (`vol0:`, `ext4`, `SVM`, `error:`, etc.).
   - Preserves the full technical diagnostic `[guest-app] 'Missing Reader' failed: container image not found`
     in the kernel log.
   - Leaves `/vm/window` inactive, `vm_arena_used_bytes == 0`, and `NOTES.TXT` intact.
2. Opening the exact same `/esp0/EFI/cranos/NOTES.TXT` with a working app (`native:editor`):
   - Succeeds cleanly and focuses Code Studio (`Code`).
3. Opening `/esp0/EFI/cranos/NOTES.TXT` with `Boot Missing` (`.img` exists on ext4 disk, Linux boot
   files absent or host lacks AMD SVM):
   - Renders a plain-language `__toast` naming `Boot Missing` with matching recovery advice
     (`boot files` on AMD SVM hosts, `virtualization` on non-SVM hosts), zero internal jargon,
     <= 115 chars, preserves the full technical error in the kernel log, and leaks zero arena memory.

Boot 2 (ESP-only, no data disk and no storage-service — storage lookup unavailable):
4. Opening `/esp0/EFI/cranos/NOTES.TXT` with `Missing Reader`:
   - Preserves the raw `no ext4 NVMe volumes mounted` and storage-service diagnostics in the log.
   - Renders a neutral drive/storage notice (`could not open its program image`) and MUST NOT falsely
     tell the user the program is missing or advise reinstalling in App Installer.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_rust_app import Desktop
from test_task_boot import probe
from test_uefi_vm_boot import build_ext4_with_files

MAX_TOAST_CHARS = 115
NOTES_BODY = "Important work notes\n"
FORBIDDEN_JARGON = (
    "vol0:",
    "ext4",
    "fat32",
    "bzimage",
    "svm",
    "micro-vm",
    "hypercall",
    "session=",
    "surface_id",
    "app_id=",
    "host_token",
    "storage-service",
    "gpu-service",
    "lapic",
    "amd-vi",
    "iommu",
    "vm_cr",
    "cranosbl.cpo",
    "storage.cpo",
    "live grant",
    "post /vm/",
    "disk:auto",
    "nvme",
    "error:",
    "0x",
    "/mnt/",
    "vmlinuz",
    "genuineintel",
)


def build_minimal_ext4_img(path: Path) -> None:
    stage = path.parent / f"{path.stem}-root"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    (stage / "README").write_text("fixture\n", encoding="utf-8")
    subprocess.check_call(["truncate", "-s", "2M", str(path)])
    subprocess.check_call(["mkfs.ext4", "-q", "-F", "-m", "0", "-d", str(stage), str(path)])


def assert_clean_toast(msg: str) -> None:
    assert msg and "\n" not in msg and "\r" not in msg, f"invalid toast: {msg!r}"
    assert len(msg) <= MAX_TOAST_CHARS, f"toast exceeds {MAX_TOAST_CHARS} chars ({len(msg)}): {msg!r}"
    lower = msg.lower()
    for bad in FORBIDDEN_JARGON:
        assert bad not in lower, f"toast leaked internal jargon {bad!r}: {msg!r}"


def wait_toast(d: Desktop, expect_name: str, *, previous: str = "", timeout: float = 15.0) -> str:
    end = time.monotonic() + timeout
    last_seen = []
    while time.monotonic() < end:
        labels = [
            c["label"]
            for c in d.controls(window="__toast")
            if c["label"] and c["label"] != "CranOS"
        ]
        if labels:
            last_seen = labels
            for label in labels:
                if label != previous and expect_name in label:
                    return label
        time.sleep(0.05)
    raise AssertionError(
        f"timed out waiting for __toast naming {expect_name!r}; last_seen={last_seen!r}, "
        f"desktop={d.get('/desktop')}"
    )


def wait_guest_released(d: Desktop, timeout: float = 15.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        win = d.get("/vm/window")
        status = d.get("/vm/status")
        if win["active"] is False and status["vm_arena_used_bytes"] == 0:
            return
        time.sleep(0.05)
    raise AssertionError((d.get("/vm/window"), d.get("/vm/status")))


def wait_log_match(log: Path, pattern: str, start: int, timeout: float = 15.0) -> re.Match:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        text = log.read_text(errors="replace")[start:]
        m = re.search(pattern, text)
        if m:
            return m
        time.sleep(0.05)
    raise AssertionError((pattern, log.read_text(errors="replace")[start:][-2000:]))


def exercise_with_disk(port: int, log: Path) -> None:
    client = CranosClient("127.0.0.1", port)
    d = Desktop(client, None)

    # 1. Open NOTES.TXT with a Linux app confirmed missing on the mounted ext4 disk.
    log_start = len(log.read_text(errors="replace"))
    status, raw = client.post_json(
        "/files/open",
        {"path": "/esp0/EFI/cranos/NOTES.TXT", "target": "container:missing_reader/reader"},
    )
    assert status == 200, (status, raw)
    reply = json.loads(raw)
    assert reply.get("ok") is True, reply

    toast1 = wait_toast(d, "Missing Reader")
    assert_clean_toast(toast1)
    assert "App Installer" in toast1, toast1
    wait_guest_released(d)

    m1 = wait_log_match(log, r"\[guest-app\] 'Missing Reader' failed: (.*)\n", log_start)
    assert "container image not found" in m1.group(1), m1.group(1)
    assert "missing_reader.img" in m1.group(1), m1.group(1)

    esp_bytes = client.get("/esp/read?path=/EFI/cranos/NOTES.TXT")[0].decode("utf-8")
    assert esp_bytes == NOTES_BODY, esp_bytes
    print(f"PASS confirmed-missing toast: {toast1!r} (log: {m1.group(1)!r})", flush=True)

    # 2. Open the exact same file with a working app (native Code Studio).
    status, raw = client.post_json(
        "/files/open",
        {"path": "/esp0/EFI/cranos/NOTES.TXT", "target": "native:editor"},
    )
    assert status == 200, (status, raw)
    opened = json.loads(raw)
    assert opened.get("ok") is True and opened.get("target") == "native:editor", opened

    end = time.monotonic() + 10.0
    while True:
        desk = d.get("/desktop")
        code_labels = [c["label"] for c in d.controls(owner="desktop:code")]
        if desk["focused"] == "Code" and any("Important work notes" in lbl for lbl in code_labels):
            break
        assert time.monotonic() < end, (desk, code_labels)
        time.sleep(0.05)
    bmp = client.get("/screen.bmp?scale=1")[0]
    assert bmp[:2] == b"BM" and len(bmp) > 1024
    print("PASS recovery: opened exact same NOTES.TXT in working native:editor", flush=True)

    # 3. Second failure class: .img exists on vol0:, while vmlinuz / SVM is missing.
    log_start2 = len(log.read_text(errors="replace"))
    status, raw = client.post_json(
        "/files/open",
        {"path": "/esp0/EFI/cranos/NOTES.TXT", "target": "container:boot_missing/reader"},
    )
    assert status == 200, (status, raw)
    reply2 = json.loads(raw)
    assert reply2.get("ok") is True, reply2

    toast2 = wait_toast(d, "Boot Missing", previous=toast1)
    assert_clean_toast(toast2)
    wait_guest_released(d)

    m2 = wait_log_match(log, r"\[guest-app\] 'Boot Missing' failed: (.*)\n", log_start2)
    raw_reason2 = m2.group(1)
    if "AMD SVM" in raw_reason2 or "preemption timer" in raw_reason2:
        assert "virtualization" in toast2.lower(), (toast2, raw_reason2)
    else:
        assert "vmlinuz" in raw_reason2 or "CRANOSBL.CPO" in raw_reason2, raw_reason2
        assert "boot files" in toast2.lower(), (toast2, raw_reason2)
    print(f"PASS boot-failure toast: {toast2!r} (log: {raw_reason2!r})", flush=True)


def exercise_storage_unavailable(port: int, log: Path) -> None:
    client = CranosClient("127.0.0.1", port)
    d = Desktop(client, None)

    # Without any mounted data disk or storage-service, absence cannot be confirmed.
    log_start = len(log.read_text(errors="replace"))
    status, raw = client.post_json(
        "/files/open",
        {"path": "/esp0/EFI/cranos/NOTES.TXT", "target": "container:missing_reader/reader"},
    )
    assert status == 200, (status, raw)
    reply = json.loads(raw)
    assert reply.get("ok") is True, reply

    toast = wait_toast(d, "Missing Reader")
    assert_clean_toast(toast)
    assert toast.startswith("Missing Reader "), toast
    reason_tail = toast.removeprefix("Missing Reader ").lower()
    assert "could not open its program image" in reason_tail, toast
    assert "missing" not in reason_tail, toast
    assert "reinstall" not in reason_tail, toast
    assert "App Installer" not in toast, toast
    wait_guest_released(d)

    m = wait_log_match(log, r"\[guest-app\] 'Missing Reader' failed: (.*)\n", log_start)
    raw_reason = m.group(1)
    assert "container image lookup unavailable" in raw_reason, raw_reason
    assert "no ext4 NVMe volumes mounted" in raw_reason, raw_reason
    print(f"PASS storage-unavailable toast: {toast!r} (log: {raw_reason!r})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, required=True)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="cranos-launch-notice-") as directory:
        tmp = Path(directory)
        cfg = tmp / "LINUX.CFG"
        cfg.write_text(
            "missing_reader reader Missing Reader\n"
            "boot_missing reader Boot Missing\n",
            encoding="utf-8",
        )
        notes = tmp / "NOTES.TXT"
        notes.write_text(NOTES_BODY, encoding="utf-8")

        esp = tmp / "esp.img"
        build_image(
            str(args.efi),
            str(esp),
            None,
            extra_esp_files=[("LINUX.CFG", str(cfg)), ("NOTES.TXT", str(notes))],
            net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3",
        )

        # Boot 1: single-ext4 GPT data disk -> confirmed missing image, working app recovery, boot failure.
        b1 = tmp / "with-disk"
        b1.mkdir()
        boot_img = b1 / "boot_missing.img"
        build_minimal_ext4_img(boot_img)
        disk = b1 / "data.img"
        build_ext4_with_files(disk, {"cranos_root/cranos/boot_missing.img": boot_img})
        probe(
            b1,
            esp,
            model_disk=disk,
            exercise=lambda port: exercise_with_disk(port, b1 / "serial.log"),
        )

        # Boot 2: ESP-only (no data disk / storage-service) -> uncertain lookup, neutral drive notice.
        b2 = tmp / "no-disk"
        b2.mkdir()
        probe(
            b2,
            esp,
            exercise=lambda port: exercise_storage_unavailable(port, b2 / "serial.log"),
        )

    print("LAUNCH_FAILURE_NOTICE_PASS", flush=True)


if __name__ == "__main__":
    main()
