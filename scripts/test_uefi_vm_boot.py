#!/usr/bin/env python3
"""Boot CranOS under QEMU/KVM nested AMD SVM and verify UEFI (OVMF) + NVMe guest boot."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen

from make_usb_image import build_image
from test_task_boot import probe


def build_ext4_with_files(out_img: Path, files: dict[str, Path]) -> None:
    """Builds a GPT disk containing a single ext4 partition holding `files`."""
    with tempfile.TemporaryDirectory() as stage_dir:
        stage = Path(stage_dir)
        total = 0
        for rel, src in files.items():
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            total += src.stat().st_size
        # The tables and the journal of ext4 grow with the volume.
        part_mib = max(32, (total >> 20) * 33 // 32 + 24)
        part_img = stage / "part.ext4"
        with open(part_img, "wb") as f:
            f.truncate(part_mib << 20)
        subprocess.run(
            ["mkfs.ext4", "-q", "-F", "-L", "CRANOS", "-d", str(stage / "cranos_root"), str(part_img)]
            if (stage / "cranos_root").exists()
            else ["mkfs.ext4", "-q", "-F", "-L", "CRANOS", "-d", str(stage), str(part_img)],
            check=True,
        )
        # Wrap `part.ext4` in a GPT image using sgdisk / parted or pure python GPT.
        # Use pure python GPT builder (1 MiB header, partition, 1 MiB trailer)
        import struct, uuid, zlib

        sector = 512
        start_lba = 2048
        part_sectors = part_img.stat().st_size // sector
        end_lba = start_lba + part_sectors - 1
        total_sectors = end_lba + 2048
        disk = bytearray(start_lba * sector)

        # Protective MBR
        mbr_part = struct.pack("<B3sB3sII", 0x00, b"\x00\x02\x00", 0xEE, b"\xff\xff\xff", 1, min(0xFFFFFFFF, total_sectors - 1))
        disk[446 : 446 + 16] = mbr_part
        disk[510:512] = b"\x55\xAA"

        # GPT Partition Entry (Linux filesystem GUID 0FC63DAF-8483-4772-8E79-3D69D8477DE4)
        type_guid = uuid.UUID("0FC63DAF-8483-4772-8E79-3D69D8477DE4").bytes_le
        part_guid = uuid.uuid4().bytes_le
        entries = bytearray(128 * 128)
        name_utf16 = "CRANOS".encode("utf-16le").ljust(72, b"\x00")
        entries[0:128] = struct.pack("<16s16sQQQ72s", type_guid, part_guid, start_lba, end_lba, 0, name_utf16)
        entries_crc = zlib.crc32(entries) & 0xFFFFFFFF

        def make_header(cur_lba: int, bak_lba: int, ent_lba: int) -> bytes:
            hdr = struct.pack(
                "<8sIIIIQQQQ16sQIII",
                b"EFI PART",
                0x00010000,
                92,
                0,
                0,
                cur_lba,
                bak_lba,
                34,
                total_sectors - 34,
                uuid.uuid4().bytes_le,
                ent_lba,
                128,
                128,
                entries_crc,
            )
            crc = zlib.crc32(hdr) & 0xFFFFFFFF
            return hdr[:16] + struct.pack("<I", crc) + hdr[20:]

        disk[sector : sector + 92] = make_header(1, total_sectors - 1, 2)
        disk[2 * sector : 2 * sector + len(entries)] = entries
        # A disk with a store for the memory of programs has some GiB.
        with open(out_img, "wb") as out, open(part_img, "rb") as part:
            out.write(disk)
            shutil.copyfileobj(part, out, 4 << 20)
            out.seek((total_sectors - 33) * sector)
            out.write(entries)
            out.write(make_header(total_sectors - 1, 1, total_sectors - 33).ljust(sector, b"\0"))


def http_json(port: int, path: str, body: dict | None = None, timeout: float = 10.0) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("efi", type=Path)
    ap.add_argument("--ovmf", type=Path, default=Path("/cranos/OVMF.fd"))
    ap.add_argument("--disk", type=Path, default=None)
    ap.add_argument("--max-ms", type=int, default=8000)
    ap.add_argument("--screenshot", type=Path, default=None)
    ap.add_argument(
        "--test-close",
        action="store_true",
        help="close the running UEFI window via POST /desktop and Force Quit panel",
    )
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        esp_img = tmp / "esp.img"
        build_image(str(args.efi), str(esp_img), None)

        ext4_img = tmp / "data.img"
        files = {"cranos_root/cranos/OVMF.fd": args.ovmf}
        if args.disk and args.disk.exists():
            files["cranos_root/cranos/disk.img"] = args.disk
        build_ext4_with_files(ext4_img, files)

        result_holder = {}

        def exercise(port: int) -> None:
            print(f"[test] CranOS HTTP ready on 127.0.0.1:{port}", flush=True)
            health = http_json(port, "/health")
            print(f"[test] health ok={health.get('status')} uptime={health.get('uptime_s')}s", flush=True)
            payload = {
                "firmware": "vol0:/cranos/OVMF.fd",
                "mem_mib": 1024,
                "max_ms": args.max_ms,
                "window": True,
                "background": True,
                "title": "UEFI / Windows 11",
            }
            if args.disk and args.disk.exists():
                payload["disk"] = "vol0:/cranos/disk.img"
            started = http_json(port, "/vm/uefi/boot", payload)
            print(f"[test] boot started: {started}", flush=True)

            deadline = time.monotonic() + (args.max_ms / 1000.0) + 10.0
            last = {}
            captured = False
            close_sent = False
            force_clicked = False
            while time.monotonic() < deadline:
                time.sleep(0.5)
                try:
                    st = http_json(port, "/vm/uefi/status", timeout=3.0)
                    last = st
                    print(
                        f"[test] status running={st.get('running')} exits={st.get('exits')} "
                        f"elapsed={st.get('elapsed_ms')}ms vbe={st.get('vbe')} "
                        f"nvme_r={st.get('nvme_reads')} frames={st.get('frames_presented')} "
                        f"rip={st.get('last_rip')} err={st.get('last_error')!r}",
                        flush=True,
                    )
                    if (
                        args.test_close
                        and not close_sent
                        and st.get("running")
                        and st.get("frames_presented", 0) >= 1
                    ):
                        vw = http_json(port, "/vm/window", timeout=3.0)
                        sessions = vw.get("sessions") or []
                        if sessions:
                            sid = sessions[-1]["surface_id"]
                            http_json(
                                port,
                                "/desktop",
                                {"action": "close", "app": "guest", "surface_id": sid},
                                timeout=5.0,
                            )
                            close_sent = True
                            print(f"[test] sent POST /desktop close for surface {sid}", flush=True)
                    if args.test_close and close_sent and not force_clicked and st.get("running"):
                        ctrls = http_json(port, "/desktop/controls", timeout=5.0).get("controls", [])
                        btn = next(
                            (
                                c
                                for c in ctrls
                                if (c.get("tag") or "").startswith("session-end:anyway:")
                                and c.get("clickable")
                            ),
                            None,
                        )
                        if btn:
                            http_json(
                                port,
                                "/input",
                                {
                                    "type": "mouse",
                                    "action": "click",
                                    "x": int(btn["x"] + btn["w"] / 2),
                                    "y": int(btn["y"] + btn["h"] / 2),
                                },
                                timeout=5.0,
                            )
                            force_clicked = True
                            print(f"[test] clicked {btn.get('label')!r} ({btn.get('tag')})", flush=True)
                    if (
                        args.screenshot
                        and not captured
                        and st.get("running")
                        and st.get("frames_presented", 0) >= 10
                        and (not args.disk or st.get("nvme_reads", 0) > 0)
                        and st.get("elapsed_ms", 0) >= 6500
                    ):
                        with urlopen(f"http://127.0.0.1:{port}/screen.bmp", timeout=10.0) as resp:
                            args.screenshot.write_bytes(resp.read())
                        captured = True
                        print(f"[test] captured screenshot -> {args.screenshot}", flush=True)
                    if not st.get("running") and (st.get("exits", 0) > 0 or st.get("last_error")):
                        break
                except Exception as exc:
                    print(f"[test] status poll error: {exc}", flush=True)
                    break
            result_holder["status"] = last
            if args.test_close:
                vw_after = http_json(port, "/vm/window", timeout=3.0)
                result_holder["close_sent"] = close_sent
                result_holder["force_clicked"] = force_clicked
                result_holder["sessions_after"] = vw_after.get("sessions", [])

        try:
            probe(tmp, esp_img, model_disk=ext4_img, exercise=exercise, memory_mib=4096, cpus=2)
        finally:
            ser = tmp / "serial.log"
            if ser.exists():
                text = ser.read_text(errors="replace")
                print("\n=== SERIAL LOG TAIL ===", flush=True)
                print(text[-6000:], flush=True)

        st = result_holder.get("status", {})
        if st.get("debug_tail"):
            print("\n=== OVMF DEBUGCON TAIL ===", flush=True)
            print(st["debug_tail"][-2000:], flush=True)
        if st.get("serial_tail"):
            print("\n=== OVMF SERIAL TAIL ===", flush=True)
            print(st["serial_tail"][-1000:], flush=True)
        ok = (
            st.get("exits", 0) > 0
            and not st.get("last_error")
            and st.get("vbe", {}).get("enabled") is True
            and st.get("frames_presented", 0) > 0
        )
        if args.disk and args.disk.exists():
            ok = ok and st.get("nvme_reads", 0) > 0 and "CranOS Virtual NVMe Disk" in st.get("serial_tail", "")
        if args.test_close:
            ok = (
                ok
                and result_holder.get("close_sent") is True
                and result_holder.get("force_clicked") is True
                and st.get("running") is False
                and st.get("shutdown_reason") == "stopped by user"
                and not result_holder.get("sessions_after")
            )
            print(
                f"[test] desktop close check: close_sent={result_holder.get('close_sent')} "
                f"force_clicked={result_holder.get('force_clicked')} running={st.get('running')} "
                f"reason={st.get('shutdown_reason')!r} sessions_after={result_holder.get('sessions_after')}",
                flush=True,
            )
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
