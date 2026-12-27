#!/usr/bin/env python3
"""KVM end-to-end test for persistent CranOS writable storage and CranVR captures.

Verifies across cold QEMU/KVM reboots:
1. Writable GPT FAT32 `CRANOS_DATA` NVMe volume mounts at `/data0` and appears in `/config`.
2. Two consecutive `POST /vr/captures/screenshot` captures persist durably under
   `/data0/Pictures/Screenshots/` with distinct FAT32 8.3/LFN names and verified readback.
3. Cold reboot hydrates both captures from `/data0/Pictures/Screenshots/` into `GET /vr/captures`
   and `GET /vr/captures/<name>` serves exact byte-for-byte identical PNG payloads.
4. When no data volume is attached and ESP free headroom is below the 128 MiB safety reserve,
   `POST /vr/captures/screenshot` refuses to starve ESP, reports `persisted: false` ("RAM only"),
   and retains the capture safely in RAM for retrieval.
5. On a data disk that needs 0.1 s for each read and 2 s for each flush, the desktop goes on while the
   disk takes a picture. A restart directly after a picture waits for it. A disk that takes no file leaves
   the picture in RAM, and `POST /vr/captures/sync` brings it to the disk later.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from make_usb_image import build_image
from test_task_boot import probe

# The desktop may wait this long for a disk in one pass. A full computer can stop the emulator for some
# time. One read of the slow disk takes 100 ms.
LONGEST_MS = 50
NET_CFG = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"
BASIC_DATA_GUID = bytes([
    0xA2, 0xA0, 0xD0, 0xEB, 0xE5, 0xB9, 0x33, 0x44,
    0x87, 0xC0, 0x68, 0xB6, 0xB7, 0x26, 0x99, 0xC7,
])
PART_GUID = bytes([
    0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
    0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x01,
])


def create_empty_fat32_partition(part_sectors: int, *, volume_label: str = "CRANOS_DATA") -> bytes:
    """Create a valid empty FAT32 partition image (>= 65525 clusters, 512 B/sector, 1 sec/cluster)."""
    sector = 512
    spc = 1
    reserved = 32
    num_fats = 2
    data_clusters = (part_sectors - reserved) // spc
    fat_sectors = ((data_clusters + 2) * 4 + sector - 1) // sector
    data_sectors = part_sectors - reserved - num_fats * fat_sectors
    total_clusters = data_sectors // spc
    assert total_clusters >= 65525, f"FAT32 requires >= 65525 clusters, got {total_clusters}"

    label11 = volume_label.encode("ascii")[:11].ljust(11, b" ")
    bpb = bytearray(sector)
    bpb[0:3] = b"\xEB\x58\x90"
    bpb[3:11] = b"CRANOS  "
    struct.pack_into("<HBHBHHBHHHII", bpb, 11, sector, spc, reserved, num_fats, 0, 0, 0xF8, 0, 63, 255, 0, part_sectors)
    struct.pack_into("<IHHIHH", bpb, 36, fat_sectors, 0, 0, 2, 1, 6)
    bpb[64] = 0x80
    bpb[66] = 0x29
    struct.pack_into("<I", bpb, 67, 0xC4A05DA7)
    bpb[71:82] = label11
    bpb[82:90] = b"FAT32   "
    bpb[510:512] = b"\x55\xAA"

    fsinfo = bytearray(sector)
    fsinfo[0:4] = b"RRaA"
    fsinfo[484:488] = b"rrAa"
    struct.pack_into("<II", fsinfo, 488, total_clusters - 1, 3)
    fsinfo[510:512] = b"\x55\xAA"

    fat = bytearray(fat_sectors * sector)
    struct.pack_into("<III", fat, 0, 0x0FFFFFF8, 0x0FFFFFFF, 0x0FFFFFFF)

    img = bytearray(part_sectors * sector)
    img[0:sector] = bpb
    img[sector : 2 * sector] = fsinfo
    img[6 * sector : 7 * sector] = bpb
    fat0_off = reserved * sector
    fat1_off = (reserved + fat_sectors) * sector
    img[fat0_off : fat0_off + len(fat)] = fat
    img[fat1_off : fat1_off + len(fat)] = fat
    return bytes(img)


def build_gpt_fat32_data_disk(out_path: Path, *, size_mib: int = 40, label: str = "CRANOS_DATA") -> None:
    """Create a raw GPT disk containing one Microsoft Basic Data FAT32 partition."""
    sector_size = 512
    part_start_lba = 2048
    part_sectors = (size_mib * 1024 * 1024) // sector_size
    part_end_lba = part_start_lba + part_sectors - 1
    total_sectors = part_end_lba + 2048

    fat_img = create_empty_fat32_partition(part_sectors, volume_label=label)

    # Protective MBR
    mbr = bytearray(512)
    mbr[446:462] = struct.pack("<B3sB3sII", 0x00, b"\x00\x02\x00", 0xEE, b"\xff\xff\xff", 1, min(total_sectors - 1, 0xFFFFFFFF))
    mbr[510:512] = b"\x55\xAA"

    # GPT partition entry array (128 entries * 128 bytes = 16384 bytes = 32 sectors)
    entries = bytearray(128 * 128)
    name_utf16 = label.encode("utf-16le")[:72].ljust(72, b"\x00")
    entries[0:128] = (
        BASIC_DATA_GUID
        + PART_GUID
        + struct.pack("<QQQ", part_start_lba, part_end_lba, 0)
        + name_utf16
    )
    entries_crc = zlib.crc32(entries) & 0xFFFFFFFF

    def make_header(current_lba: int, backup_lba: int, entries_lba: int) -> bytes:
        hdr = bytearray(512)
        hdr[0:8] = b"EFI PART"
        struct.pack_into(
            "<IIIIQQQQ16sQIII",
            hdr,
            8,
            0x00010000,
            92,
            0,
            0,
            current_lba,
            backup_lba,
            34,
            total_sectors - 34,
            bytes(range(16)),
            entries_lba,
            128,
            128,
            entries_crc,
        )
        crc = zlib.crc32(hdr[:92]) & 0xFFFFFFFF
        struct.pack_into("<I", hdr, 16, crc)
        return bytes(hdr)

    primary_hdr = make_header(1, total_sectors - 1, 2)
    backup_hdr = make_header(total_sectors - 1, 1, total_sectors - 33)

    with out_path.open("wb") as f:
        f.truncate(total_sectors * sector_size)
        f.seek(0)
        f.write(mbr)
        f.seek(1 * sector_size)
        f.write(primary_hdr)
        f.seek(2 * sector_size)
        f.write(entries)
        f.seek(part_start_lba * sector_size)
        f.write(fat_img)
        f.seek((total_sectors - 33) * sector_size)
        f.write(entries)
        f.seek((total_sectors - 1) * sector_size)
        f.write(backup_hdr)


def make_requester(port: int):
    def request_json(path: str, payload=None, *, timeout: float = 20.0):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {} if data is None else {"Content-Type": "application/json"}
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            data=data,
            headers=headers,
            method="GET" if data is None else "POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def request_bytes(path: str, *, timeout: float = 20.0) -> bytes:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as resp:
            return resp.read()

    return request_json, request_bytes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="cranos-captures-") as folder:
        tmp = Path(folder)
        esp = tmp / "esp.img"
        # Compact 70 MiB ESP (< 128 MiB free) so Boot 3 exercises the ESP safety reserve too.
        build_image(
            str(args.efi),
            str(esp),
            None,
            self_test=False,
            net_cfg=NET_CFG,
            compact_fat32=True,
        )

        data_disk = tmp / "cranos_data.img"
        build_gpt_fat32_data_disk(data_disk, size_mib=48, label="CRANOS_DATA")
        nvme_data = (
            "-drive",
            f"id=crandata,if=none,format=raw,file={data_disk}",
            "-device",
            "nvme,serial=CRANDATA1,drive=crandata",
        )

        saved_meta: dict[str, tuple[str, str, str]] = {}

        def boot1_save(port: int) -> None:
            req_json, req_bytes = make_requester(port)
            cfg = req_json("/config")
            cs = cfg["cranos_storage"]
            assert cs["captures_root"] == "/data0", cs
            assert any(v["mount"] == "/data0" and v["label"] == "CRANOS_DATA" for v in cs["writable_volumes"]), cs

            # Empty capture store starts Unknown (absence of signal never proves Saved).
            ws0 = req_json("/desktop/work_state")
            assert ws0["captures"] == "unknown", ws0
            assert ws0["editor"]["state"] == "saved" and ws0["editor"]["volatile_ram"] is False, ws0
            assert ws0["native"] == "unknown", ws0

            for idx in range(2):
                shot = req_json("/vr/captures/screenshot", {})
                assert shot["ok"] is True, shot
                assert shot["persisted"] is True, shot
                assert shot["path"].startswith("/data0/Pictures/Screenshots/cranvr-screenshot-"), shot
                assert shot["path"].endswith(".png"), shot
                assert shot["note"] == f"Saved: {shot['path']}", shot
                raw = req_bytes(shot["url"])
                assert raw.startswith(b"\x89PNG\r\n\x1a\n") and len(raw) == shot["bytes"], (idx, len(raw), shot)
                saved_meta[shot["name"]] = (
                    hashlib.sha256(raw).hexdigest(),
                    "/data0/Pictures/Screenshots/",
                    "screenshot",
                )

            # Polygon cutout persists to Pictures/Screenshots with durable confirmation.
            cutout = req_json("/vr/captures/cutout", {})
            assert cutout["ok"] is True and cutout["persisted"] is True, cutout
            assert cutout["path"].startswith("/data0/Pictures/Screenshots/cranvr-cutout-"), cutout
            assert cutout["path"].endswith(".png"), cutout
            assert cutout["note"] == f"Saved: {cutout['path']}", cutout
            cut_raw = req_bytes(cutout["url"])
            assert cut_raw.startswith(b"\x89PNG\r\n\x1a\n") and len(cut_raw) == cutout["bytes"], cutout
            saved_meta[cutout["name"]] = (
                hashlib.sha256(cut_raw).hexdigest(),
                "/data0/Pictures/Screenshots/",
                "cutout",
            )

            # Zero-reencode MP4 recording persists to Videos/Recordings with valid ftyp+moov boxes.
            rec = req_json("/vr/captures/recording", {})
            assert rec["ok"] is True and rec["persisted"] is True, rec
            assert rec["path"].startswith("/data0/Videos/Recordings/cranvr-recording-"), rec
            assert rec["path"].endswith(".mp4"), rec
            assert rec["note"] == f"Saved: {rec['path']}", rec
            rec_raw = req_bytes(rec["url"])
            assert len(rec_raw) == rec["bytes"] and b"ftyp" in rec_raw[:32] and b"moov" in rec_raw, rec
            saved_meta[rec["name"]] = (
                hashlib.sha256(rec_raw).hexdigest(),
                "/data0/Videos/Recordings/",
                "video",
            )

            # Synced Quest screenshot & video route through BareMetalClientCaptureReceiver.
            q_shot = req_json("/vr/captures/quest_sync?kind=screenshot", {})
            assert q_shot["ok"] is True and q_shot["persisted"] is True, q_shot
            assert q_shot["path"].startswith("/data0/Pictures/Screenshots/quest-sync-"), q_shot
            assert q_shot["note"] == f"Synced: {q_shot['path']}", q_shot
            q_shot_raw = req_bytes(q_shot["url"])
            assert q_shot_raw.startswith(b"\x89PNG\r\n\x1a\n") and len(q_shot_raw) == q_shot["bytes"], q_shot
            saved_meta[q_shot["name"]] = (
                hashlib.sha256(q_shot_raw).hexdigest(),
                "/data0/Pictures/Screenshots/",
                "screenshot",
            )

            q_vid = req_json("/vr/captures/quest_sync?kind=video", {})
            assert q_vid["ok"] is True and q_vid["persisted"] is True, q_vid
            assert q_vid["path"].startswith("/data0/Videos/Recordings/quest-sync-"), q_vid
            assert q_vid["note"] == f"Synced: {q_vid['path']}", q_vid
            q_vid_raw = req_bytes(q_vid["url"])
            assert b"ftyp" in q_vid_raw[:32] and len(q_vid_raw) == q_vid["bytes"], q_vid
            saved_meta[q_vid["name"]] = (
                hashlib.sha256(q_vid_raw).hexdigest(),
                "/data0/Videos/Recordings/",
                "video",
            )

            assert len(saved_meta) == 6, saved_meta
            listing = req_json("/vr/captures")
            assert listing["count"] == 6 and listing["ram_only_count"] == 0, listing
            assert listing["work_state"] == "saved", listing
            assert all(c["work_state"] == "saved" for c in listing["captures"]), listing
            assert listing["storage_root"] == "/data0", listing
            ws1 = req_json("/desktop/work_state")
            assert ws1["captures"] == "saved" and ws1["native"] == "saved", ws1

            # Code Studio: a transient unsaved snippet cleared by a bundled template returns Saved,
            # whereas saving to volatile /ram remains Unsaved even after opening a clean template.
            fib_template = (
                "// CranScript bare-metal Fibonacci demo\n"
                "let a = 0;\nlet b = 1;\nfor i in 0..12 {\n  let next = a + b;\n  a = b;\n  b = next;\n}\n"
                "print(\"fib(12) =\", a);\nreturn a;"
            )
            req_json("/desktop", {"action": "editor_open", "name": "unsaved_note.cs", "code": "return 7;"})
            deadline = time.monotonic() + 5
            while True:
                ws_tmp = req_json("/desktop/work_state")
                if ws_tmp["editor"]["state"] == "unsaved":
                    break
                assert time.monotonic() < deadline, ws_tmp
                time.sleep(0.05)
            assert ws_tmp["editor"]["volatile_ram"] is False and ws_tmp["native"] == "unsaved", ws_tmp
            req_json("/desktop", {"action": "editor_open", "name": "fibonacci.cs", "code": fib_template})
            deadline = time.monotonic() + 5
            while True:
                ws_clean = req_json("/desktop/work_state")
                if ws_clean["editor"]["state"] == "saved":
                    break
                assert time.monotonic() < deadline, ws_clean
                time.sleep(0.05)
            assert ws_clean["editor"]["volatile_ram"] is False and ws_clean["native"] == "saved", ws_clean

            req_json("/desktop", {"action": "editor_open", "name": "unsaved_note.cs", "code": "return 7;"})
            req_json("/desktop", {"action": "editor_save"})
            deadline = time.monotonic() + 5
            while True:
                ws_ed = req_json("/desktop/work_state")
                if ws_ed["editor"]["volatile_ram"]:
                    break
                assert time.monotonic() < deadline, ws_ed
                time.sleep(0.05)
            assert ws_ed["editor"]["state"] == "unsaved" and ws_ed["native"] == "unsaved", ws_ed
            req_json("/desktop", {"action": "editor_open", "name": "fibonacci.cs", "code": fib_template})
            time.sleep(0.1)
            ws_ed2 = req_json("/desktop/work_state")
            assert ws_ed2["editor"]["volatile_ram"] is True and ws_ed2["editor"]["state"] == "unsaved", ws_ed2
            print("PASS Boot 1 persisted screenshots, cutout, MP4 recording & Quest captures to Pictures/Screenshots and Videos/Recordings", flush=True)

        probe(tmp, esp, extra_devices=nvme_data, exercise=boot1_save)

        def boot2_reboot_hydrate(port: int) -> None:
            req_json, req_bytes = make_requester(port)
            listing = req_json("/vr/captures")
            assert listing["count"] == 6 and listing["ram_only_count"] == 0, listing
            assert listing["work_state"] == "saved", listing
            names = {c["name"]: c for c in listing["captures"]}
            assert set(names.keys()) == set(saved_meta.keys()), (names.keys(), saved_meta.keys())
            for name, (expected_sha, expected_dir, expected_kind) in saved_meta.items():
                meta = names[name]
                assert meta["persisted"] is True and meta["work_state"] == "saved", meta
                assert meta["path"].startswith(expected_dir), (meta, expected_dir)
                assert meta["kind"] == expected_kind, (meta, expected_kind)
                raw = req_bytes(f"/vr/captures/{name}")
                assert hashlib.sha256(raw).hexdigest() == expected_sha, f"reboot hash mismatch for {name}"
            # External POST /ram/reload must also mark volatile_ram sticky across template opens.
            ws2 = req_json("/desktop/work_state")
            assert ws2["captures"] == "saved" and ws2["editor"]["volatile_ram"] is False and ws2["native"] == "saved", ws2
            reloaded = req_json("/ram/reload", {"path": "/ram/external.cs", "content": "return 99;"})
            assert reloaded["ok"] is True, reloaded
            ws2_ram = req_json("/desktop/work_state")
            assert ws2_ram["editor"]["volatile_ram"] is True and ws2_ram["editor"]["state"] == "unsaved" and ws2_ram["native"] == "unsaved", ws2_ram
            req_json("/desktop", {
                "action": "editor_open",
                "name": "fibonacci.cs",
                "code": "// CranScript bare-metal Fibonacci demo\nlet a = 0;\nlet b = 1;\nfor i in 0..12 {\n  let next = a + b;\n  a = b;\n  b = next;\n}\nprint(\"fib(12) =\", a);\nreturn a;",
            })
            time.sleep(0.1)
            ws2_after = req_json("/desktop/work_state")
            assert ws2_after["editor"]["volatile_ram"] is True and ws2_after["editor"]["state"] == "unsaved", ws2_after
            print("PASS Boot 2 hydrated all 6 persisted captures across Pictures/Screenshots and Videos/Recordings with exact SHA-256", flush=True)

        probe(tmp, esp, extra_devices=nvme_data, exercise=boot2_reboot_hydrate)

        def boot3_ram_only_reserve(port: int) -> None:
            req_json, req_bytes = make_requester(port)
            shot = req_json("/vr/captures/screenshot", {})
            assert shot["ok"] is True, shot
            assert shot["persisted"] is False, shot
            assert shot["path"] is None, shot
            assert shot["persist_error"] and "headroom" in shot["persist_error"], shot
            assert shot["note"].startswith("RAM only ("), shot
            raw = req_bytes(shot["url"])
            assert raw.startswith(b"\x89PNG\r\n\x1a\n") and len(raw) == shot["bytes"], shot

            rec = req_json("/vr/captures/recording", {})
            assert rec["ok"] is True and rec["persisted"] is False and rec["path"] is None, rec
            assert rec["persist_error"] and "headroom" in rec["persist_error"], rec
            assert rec["note"].startswith("RAM only ("), rec
            rec_raw = req_bytes(rec["url"])
            assert b"ftyp" in rec_raw[:32] and b"moov" in rec_raw and len(rec_raw) == rec["bytes"], rec

            listing = req_json("/vr/captures")
            assert listing["count"] == 2 and listing["ram_only_count"] == 2, listing
            assert listing["work_state"] == "unsaved", listing
            assert all(c["work_state"] == "unsaved" for c in listing["captures"]), listing
            ws3 = req_json("/desktop/work_state")
            assert ws3["captures"] == "unsaved" and ws3["native"] == "unsaved", ws3

            # Explicit user discard frees the chosen unsaved RAM capture without losing the other.
            disc = req_json(f"/vr/captures/discard?name={rec['name']}", {})
            assert disc["ok"] is True and disc["discarded"] is True and disc["freed_bytes"] == rec["bytes"], disc
            try:
                req_bytes(rec["url"])
            except urllib.error.HTTPError as err:
                assert err.code == 404, err.code
            else:
                raise AssertionError("discarded capture still readable")
            listing_after = req_json("/vr/captures")
            assert listing_after["count"] == 1 and listing_after["ram_only_count"] == 1, listing_after
            assert req_bytes(shot["url"]) == raw
            print("PASS Boot 3 enforced 128 MiB ESP reserve, retained screenshot+MP4 in RAM, and verified explicit discard", flush=True)

        probe(tmp, esp, exercise=boot3_ram_only_reserve)

        disk = FaultDisk(data_disk, tmp / "disk")
        slow_data = (
            "-drive",
            f"id=crandata,if=none,format=raw,file={disk.uri}",
            "-device",
            "nvme,serial=CRANDATA1,drive=crandata",
        )
        log = tmp / "serial.log"

        def wait(check, message, timeout=60):
            end = time.monotonic() + timeout
            while not (value := check()):
                assert time.monotonic() < end, message
                time.sleep(0.05)
            return value

        def boot4_slow_disk(port: int) -> None:
            req_json, req_bytes = make_requester(port)
            assert req_json("/vr/captures")["count"] == 6
            # The first picture takes longer in the encoder.
            req_json("/vr/captures/screenshot", {})
            shots, longest = [], []
            shoot = lambda: shots.append(req_json("/vr/captures/screenshot", {}, timeout=120))
            for name, slow in (("fast", {}), ("slow", {"read": 0.1, "flush": 2})):
                disk.slow = slow
                time.sleep(1)
                req_json("/desktop/pause")
                start = time.monotonic()
                worker = threading.Thread(target=shoot)
                worker.start()
                waits, passes, ended, saw_pending_unsaved = [], [], False, False
                while not ended:
                    # The last look comes after the answer. A pass counts only when it is over.
                    ended = not worker.is_alive()
                    took = time.monotonic() - start
                    time.sleep(0.05)
                    pause = req_json("/desktop/pause", timeout=120)
                    waits.append(pause["disk_us"] / 1000)
                    passes.append(pause["longest_us"] / 1000)
                    if slow and not ended and req_json("/desktop/work_state", timeout=120)["captures"] == "unsaved":
                        saw_pending_unsaved = True
                shot = shots[-1]
                assert shot["persisted"] and hashlib.sha256(req_bytes(shot["url"])).digest(), shot
                assert not slow or saw_pending_unsaved, "pending slow capture write never reported Unsaved"
                assert req_json("/desktop/work_state")["captures"] == "saved"
                print(f"  {name} disk: saved after {took:.1f} s, longest wait for the disk {max(waits):.1f} ms, "
                      f"longest pass {max(passes):.1f} ms", flush=True)
                assert not slow or took > 4, "the disk was too fast for this test"
                longest.append(max(waits))
            assert max(longest) < LONGEST_MS, f"the desktop waited for the disk: {longest} ms"
            disk.slow, disk.fail = {}, {"write"}
            refused_shot = req_json("/vr/captures/screenshot", {})
            assert refused_shot["ok"] and not refused_shot["persisted"] and refused_shot["persist_error"], refused_shot
            refused_rec = req_json("/vr/captures/recording", {})
            assert refused_rec["ok"] and not refused_rec["persisted"] and refused_rec["persist_error"], refused_rec
            assert req_json("/desktop/work_state")["captures"] == "unsaved"
            tried = req_json("/vr/captures/sync", {})
            assert not tried["ok"] and (tried["persisted"], tried["failed"]) == (0, 2), tried
            assert req_json("/desktop/work_state")["captures"] == "unsaved"
            disk.fail = set()
            tried = req_json("/vr/captures/sync", {})
            assert tried["ok"] and (tried["persisted"], tried["failed"]) == (2, 0), tried
            listing = req_json("/vr/captures")
            assert listing["count"] == 11 and listing["ram_only_count"] == 0, listing
            assert listing["work_state"] == "saved", listing
            assert req_json("/desktop/work_state")["captures"] == "saved"
            by_name = {c["name"]: c for c in listing["captures"]}
            assert by_name[refused_shot["name"]]["path"].startswith("/data0/Pictures/Screenshots/"), by_name[refused_shot["name"]]
            assert by_name[refused_rec["name"]]["path"].startswith("/data0/Videos/Recordings/"), by_name[refused_rec["name"]]
            print("PASS Boot 4 kept the desktop running and saved refused screenshot + MP4 recording later", flush=True)
            # The picture and then the restart, without a pause.
            disk.slow = {"read": 0.1, "flush": 2}

            def last():
                try:
                    shoot()
                except OSError:
                    pass  # The restart can come before the answer.

            threading.Thread(target=last).start()
            wait(lambda: req_json("/desktop/pause")["saving"], "no picture on its way", 10)
            done = CranosClient("127.0.0.1", port).end_session("/reboot", {})
            assert done["done"], done
            wait(lambda: "[reboot] DMA quiesced" in log.read_text(errors="replace"), "no restart")

        probe(tmp, esp, extra_devices=slow_data, exercise=boot4_slow_disk)
        disk.cut_power()
        disk.powered, disk.slow = True, {}

        def boot5_last_picture(port: int) -> None:
            req_json, req_bytes = make_requester(port)
            listing = req_json("/vr/captures")
            assert listing["count"] == 12 and listing["ram_only_count"] == 0, listing
            for meta in listing["captures"]:
                raw = req_bytes(f"/vr/captures/{meta['name']}")
                if meta["kind"] == "video":
                    assert meta["path"].startswith("/data0/Videos/Recordings/"), meta
                    assert b"ftyp" in raw[:32], meta
                else:
                    assert meta["path"].startswith("/data0/Pictures/Screenshots/"), meta
                    assert raw.startswith(b"\x89PNG\r\n\x1a\n") and raw.endswith(b"IEND\xaeB`\x82"), meta
            print("PASS Boot 5 has all 12 captures (screenshots, cutout, MP4 recordings, Quest syncs) intact after power cut", flush=True)

        probe(tmp, esp, extra_devices=slow_data, exercise=boot5_last_picture)
        disk.close()
        print("PERSISTENT_CAPTURES_PASS", flush=True)


if __name__ == "__main__":
    main()
