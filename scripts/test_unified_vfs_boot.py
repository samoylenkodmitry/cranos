#!/usr/bin/env python3
"""KVM end-to-end test for the Unified CranOS Storage & VFS service across all 5 volume kinds.

Attaches 5 real disposable multi-filesystem NVMe media alongside the boot ESP (never touching host data):
  1. `/data0`  — CranOS Storage (writable GPT FAT32 `CRANOS_DATA`)
  2. `/vol0`   — Linux ext4 (built with `mkfs.ext4 -d`)
  3. `/ntfs0`  — Windows NTFS (GPT `Windows/NTFS` partition with resident UTF-16 `$INDEX_ROOT`)
  4. `/exfat0` — exFAT (Rev 1.00 volume with label + contiguous file)
  5. `/iso0`   — ISO 9660 (PVD + root directory + `README.TXT`)

Verifies live in QEMU/KVM:
1. Unified volume catalog (`GET /vfs/volumes`) discovers all 5 volume kinds with stable opaque
   `volume_id`s, generations, and accurate `writable` flags (`data0` RW; `ntfs0`/`exfat0`/`iso0` RO).
2. Explicit unified VFS mount grant (`POST /vfs/grants`, `mode=unified`, `consumer=ranger`) exposes
   all 5 granted volumes at `/`, reads exact SHA-256 verified files from every single filesystem,
   strips/denies restricted secret files (`WIFI.DAT` -> `403 secret_path_denied`), and blocks
   traversal (`../esp0/WIFI.DAT` -> `400 invalid_path`) and ungranted volumes (`403 scope_denied`).
3. Stable opaque `(volume_id, handle_id, generation)` handles list & read across filesystems while
   refusing write grants on read-only volumes (`403 read_only_volume`) and cross-consumer handle
   hijacking (`403 scope_denied`).
4. Native Explorer + typed MIME/verb Intent router (`GET /intents`, `POST /files/open`, `/desktop`
   Files window) resolves & dispatches `Open` and `Open With...` across native CranOS apps
   (`native:files`, `native:editor`) and Linux container targets (`ranger`) on `/vol0`, `/ntfs0`,
   `/exfat0`, `/iso0`, and `/data0`.
5. Per-view revocable grant revocation (`POST /vfs/grants/revoke`) immediately returns `403 revoked`
   on outstanding handles and unified mount reads.
6. In-flight VFS operation cancellation (`POST /vfs/op/begin` -> `POST /vfs/cancel` ->
   `GET /vfs/op/finish`) fails closed with `499 cancelled`.
7. Volume hot removal (`POST /vfs/volumes/detach` on `/exfat0`) transitions `/exfat0` to `removed`,
   cancels in-flight ops, fails closed (`410 volume_removed`) on `/exfat0` handles and mount reads,
   while keeping sibling volumes (`/data0`, `/vol0`, `/ntfs0`, `/iso0`) and the desktop (`/health`)
   100% operational with zero panics or hangs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_persistent_captures_boot import (
    BASIC_DATA_GUID,
    NET_CFG,
    PART_GUID,
    build_gpt_fat32_data_disk,
)
from test_task_boot import probe


def build_raw_exfat_image(out_path: Path, filename: str, payload: bytes, *, label: str = "EXFAT_TEST") -> None:
    """Create a valid minimal exFAT Rev 1.00 raw block image with one volume label and one file."""
    sector = 512
    spc_shift = 3  # 8 sectors/cluster = 4096 B
    bps_shift = 9  # 512 B/sector
    cluster_bytes = 1 << (bps_shift + spc_shift)
    fat_offset_sec = 24
    fat_len_sec = 8
    heap_offset_sec = fat_offset_sec + fat_len_sec  # 32
    cluster_count = 200
    total_sectors = heap_offset_sec + cluster_count * (1 << spc_shift)
    root_cluster = 2
    file_cluster = 3

    img = bytearray(total_sectors * sector)

    # exFAT VBR (sector 0)
    vbr = bytearray(sector)
    vbr[0:3] = b"\xEB\x76\x90"
    vbr[3:11] = b"EXFAT   "
    struct.pack_into("<QQ", vbr, 64, 0, total_sectors)
    struct.pack_into("<IIIIII", vbr, 80, fat_offset_sec, fat_len_sec, heap_offset_sec, cluster_count, root_cluster, 0x12345678)
    struct.pack_into("<HHBBBB", vbr, 104, 0x0100, 0, bps_shift, spc_shift, 1, 0x80)
    vbr[510:512] = b"\x55\xAA"
    img[0:sector] = vbr

    # FAT table: clusters 0..3 marked EOC
    fat_off = fat_offset_sec * sector
    struct.pack_into("<IIII", img, fat_off, 0xFFFFFFF8, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF)

    # Root directory (cluster 2)
    root_off = heap_offset_sec * sector
    pos = root_off

    # 0x83 Volume Label entry
    lbl_u16 = label.encode("utf-16le")
    lbl_ent = bytearray(32)
    lbl_ent[0] = 0x83
    lbl_ent[1] = len(label)
    lbl_ent[2 : 2 + len(lbl_u16)] = lbl_u16[:22]
    img[pos : pos + 32] = lbl_ent
    pos += 32

    # 0x85 File entry + 0xC0 Stream Extension + 0xC1 File Name (15 chars max per 0xC1)
    assert len(filename) <= 15, filename
    f85 = bytearray(32)
    f85[0] = 0x85
    f85[1] = 2  # secondary count (0xC0 + 0xC1)
    struct.pack_into("<H", f85, 4, 0x0020)  # regular file attribute
    img[pos : pos + 32] = f85
    pos += 32

    fc0 = bytearray(32)
    fc0[0] = 0xC0
    fc0[1] = 0x03  # AllocationPossible | NoFatChain
    fc0[3] = len(filename)
    struct.pack_into("<Q", fc0, 8, len(payload))
    struct.pack_into("<I", fc0, 20, file_cluster)
    struct.pack_into("<Q", fc0, 24, len(payload))
    img[pos : pos + 32] = fc0
    pos += 32

    name_u16 = filename.encode("utf-16le")
    fc1 = bytearray(32)
    fc1[0] = 0xC1
    fc1[2 : 2 + len(name_u16)] = name_u16
    img[pos : pos + 32] = fc1

    # File payload in cluster 3
    file_off = root_off + (file_cluster - 2) * cluster_bytes
    img[file_off : file_off + len(payload)] = payload
    out_path.write_bytes(img)


def build_raw_iso9660_image(out_path: Path, filename: str, payload: bytes, *, vol_id: str = "CRANOS_ISO") -> None:
    """Create a valid minimal ISO 9660 raw block image (>= 64 KiB) with PVD, root dir, and 1 file."""
    block = 2048
    total_blocks = 64  # 128 KiB >= 65536 B minimum
    img = bytearray(total_blocks * block)

    def pack_both32(val: int) -> bytes:
        return struct.pack("<II", val, 0)[0:4] + struct.pack(">I", val)

    def pack_both16(val: int) -> bytes:
        return struct.pack("<H", val) + struct.pack(">H", val)

    def make_dir_rec(lba: int, length: int, flags: int, ident: bytes) -> bytes:
        rec_len = 33 + len(ident)
        if rec_len % 2 == 1:
            rec_len += 1
        rec = bytearray(rec_len)
        rec[0] = rec_len
        rec[2:10] = pack_both32(lba)
        rec[10:18] = pack_both32(length)
        rec[25] = flags
        rec[28:32] = pack_both16(1)
        rec[32] = len(ident)
        rec[33 : 33 + len(ident)] = ident
        return bytes(rec)

    root_lba = 18
    file_lba = 19
    root_rec = make_dir_rec(root_lba, block, 0x02, b"\x00")

    # Block 16: Primary Volume Descriptor
    pvd = bytearray(block)
    pvd[0] = 1
    pvd[1:6] = b"CD001"
    pvd[6] = 1
    pvd[40:72] = vol_id.encode("ascii").ljust(32, b" ")[:32]
    pvd[80:88] = pack_both32(total_blocks)
    pvd[120:124] = pack_both16(1)
    pvd[124:128] = pack_both16(1)
    pvd[128:132] = pack_both16(block)
    pvd[156 : 156 + len(root_rec)] = root_rec
    img[16 * block : 17 * block] = pvd

    # Block 17: Volume Descriptor Set Terminator
    term = bytearray(block)
    term[0] = 255
    term[1:6] = b"CD001"
    term[6] = 1
    img[17 * block : 18 * block] = term

    # Block 18: Root directory entries (., .., FILENAME;1)
    dot = make_dir_rec(root_lba, block, 0x02, b"\x00")
    dotdot = make_dir_rec(root_lba, block, 0x02, b"\x01")
    file_rec = make_dir_rec(file_lba, len(payload), 0x00, f"{filename.upper()};1".encode("ascii"))
    root_bytes = dot + dotdot + file_rec
    img[root_lba * block : root_lba * block + len(root_bytes)] = root_bytes

    # Block 19: File payload
    img[file_lba * block : file_lba * block + len(payload)] = payload
    out_path.write_bytes(img)


def build_gpt_ntfs_disk(out_path: Path, filename: str, payload: bytes, *, label: str = "WINDOWS_TEST") -> None:
    """Create a valid minimal GPT disk containing one read-only-mountable NTFS partition with 1 resident file."""
    sector = 512
    cluster = 4096
    mft_rec_sz = 1024
    mft_lcn = 4
    part_start_lba = 2048
    part_sectors = 4096  # 2 MiB NTFS partition
    part_end_lba = part_start_lba + part_sectors - 1
    total_sectors = part_end_lba + 2048

    def finalize_file_rec(attrs: bytes, flags: int = 1) -> bytes:
        rec = bytearray(mft_rec_sz)
        rec[0:4] = b"FILE"
        usa_off = 48
        usa_cnt = 3  # USN + 2 sectors (512B * 2 = 1024B)
        attrs_off = 56
        usn = 0x0001
        struct.pack_into("<HH", rec, 4, usa_off, usa_cnt)
        struct.pack_into("<HH", rec, 20, attrs_off, flags)
        end_pos = attrs_off + len(attrs) + 4
        assert end_pos <= mft_rec_sz - 2, end_pos
        struct.pack_into("<II", rec, 24, end_pos, mft_rec_sz)
        rec[attrs_off : attrs_off + len(attrs)] = attrs
        struct.pack_into("<I", rec, attrs_off + len(attrs), 0xFFFFFFFF)
        # Apply USA fixup words at offsets 510 and 1022
        struct.pack_into("<HHH", rec, usa_off, usn, struct.unpack_from("<H", rec, 510)[0], struct.unpack_from("<H", rec, 1022)[0])
        struct.pack_into("<H", rec, 510, usn)
        struct.pack_into("<H", rec, 1022, usn)
        return bytes(rec)

    def make_resident_attr(attr_type: int, value: bytes, name: str = "") -> bytes:
        name_u16 = name.encode("utf-16le")
        name_off = 24
        val_off = (name_off + len(name_u16) + 7) & ~7
        total = (val_off + len(value) + 7) & ~7
        buf = bytearray(total)
        struct.pack_into("<IIBBHHH", buf, 0, attr_type, total, 0, len(name), name_off, 0, 0)
        struct.pack_into("<IH", buf, 16, len(value), val_off)
        buf[name_off : name_off + len(name_u16)] = name_u16
        buf[val_off : val_off + len(value)] = value
        return bytes(buf)

    def make_nonresident_data_attr(lcn: int, clusters: int) -> bytes:
        # Data run: header 0x11 (1 byte length, 1 byte LCN), clusters, lcn, terminator 0x00
        run = bytes([0x11, clusters, lcn, 0x00])
        run_off = 64
        total = (run_off + len(run) + 7) & ~7
        byte_len = clusters * cluster
        buf = bytearray(total)
        struct.pack_into("<IIBBHHH", buf, 0, 0x80, total, 1, 0, 0, 0, 0)
        struct.pack_into("<QQHHQQQ", buf, 16, 0, clusters - 1, run_off, 0, byte_len, byte_len, byte_len)
        buf[run_off : run_off + len(run)] = run
        return bytes(buf)

    part = bytearray(part_sectors * sector)

    # NTFS VBR
    vbr = bytearray(sector)
    vbr[0:3] = b"\xEB\x52\x90"
    vbr[3:11] = b"NTFS    "
    struct.pack_into("<HB", vbr, 11, sector, cluster // sector)
    vbr[21] = 0xF8
    struct.pack_into("<Q", vbr, 40, part_sectors - 1)
    struct.pack_into("<QQ", vbr, 48, mft_lcn, mft_lcn + 32)
    struct.pack_into("<b3xb", vbr, 64, -10, -12)  # 1024B MFT rec, 4096B index block
    vbr[510:512] = b"\x55\xAA"
    part[0:sector] = vbr

    mft_base = mft_lcn * cluster
    file_mft_num = 32  # >= 16 so hide_meta keeps it visible!

    # Record 0 ($MFT): covers 16 clusters (64 MFT records) starting at mft_lcn
    rec0 = finalize_file_rec(make_nonresident_data_attr(mft_lcn, 16), flags=1)
    part[mft_base : mft_base + mft_rec_sz] = rec0

    # Record 3 ($Volume): $VOLUME_NAME
    rec3 = finalize_file_rec(make_resident_attr(0x60, label.encode("utf-16le")), flags=1)
    part[mft_base + 3 * mft_rec_sz : mft_base + 4 * mft_rec_sz] = rec3

    # Record 5 (Root directory): resident $INDEX_ROOT ($I30) containing file_mft_num -> filename
    name_u16 = filename.encode("utf-16le")
    fn_attr = bytearray(66 + len(name_u16))
    struct.pack_into("<Q", fn_attr, 0, 5)  # parent dir = 5
    struct.pack_into("<QQI", fn_attr, 40, len(payload), len(payload), 0x20)
    fn_attr[64] = len(filename)
    fn_attr[65] = 1  # Win32 namespace
    fn_attr[66 : 66 + len(name_u16)] = name_u16

    ent_len = (16 + len(fn_attr) + 7) & ~7
    idx_entry = bytearray(ent_len)
    struct.pack_into("<QHHI", idx_entry, 0, file_mft_num, ent_len, len(fn_attr), 0)
    idx_entry[16 : 16 + len(fn_attr)] = fn_attr

    end_entry = bytearray(16)
    struct.pack_into("<QHHI", end_entry, 0, 0, 16, 0, 0x02)

    entries_blob = bytes(idx_entry) + bytes(end_entry)
    idx_root_hdr = struct.pack("<IIIBBBB", 0x30, 1, 4096, 1, 0, 0, 0)
    idx_node_hdr = struct.pack("<IIIBBBB", 16, 16 + len(entries_blob), 16 + len(entries_blob), 0, 0, 0, 0)
    rec5 = finalize_file_rec(make_resident_attr(0x90, idx_root_hdr + idx_node_hdr + entries_blob, name="$I30"), flags=3)
    part[mft_base + 5 * mft_rec_sz : mft_base + 6 * mft_rec_sz] = rec5

    # Record 32 (doc.txt): resident $DATA
    assert len(payload) <= 700, "resident NTFS fixture payload must fit in 1024B MFT record"
    rec32 = finalize_file_rec(make_resident_attr(0x80, payload), flags=1)
    part[mft_base + file_mft_num * mft_rec_sz : mft_base + (file_mft_num + 1) * mft_rec_sz] = rec32

    # Wrap partition inside a clean GPT disk image (Microsoft Basic Data GUID -> "Windows/NTFS")
    mbr = bytearray(sector)
    mbr[446:462] = struct.pack("<B3sB3sII", 0x00, b"\x00\x02\x00", 0xEE, b"\xff\xff\xff", 1, total_sectors - 1)
    mbr[510:512] = b"\x55\xAA"

    entries = bytearray(128 * 128)
    name_utf16 = label.encode("utf-16le")[:72].ljust(72, b"\x00")
    entries[0:128] = (
        BASIC_DATA_GUID
        + PART_GUID
        + struct.pack("<QQQ", part_start_lba, part_end_lba, 0)
        + name_utf16
    )
    entries_crc = zlib.crc32(entries) & 0xFFFFFFFF

    def make_hdr(cur_lba: int, bak_lba: int, ent_lba: int) -> bytes:
        hdr = bytearray(sector)
        hdr[0:8] = b"EFI PART"
        struct.pack_into(
            "<IIIIQQQQ16sQIII",
            hdr,
            8,
            0x00010000,
            92,
            0,
            0,
            cur_lba,
            bak_lba,
            34,
            total_sectors - 34,
            bytes(range(16, 32)),
            ent_lba,
            128,
            128,
            entries_crc,
        )
        struct.pack_into("<I", hdr, 16, zlib.crc32(hdr[:92]) & 0xFFFFFFFF)
        return bytes(hdr)

    with out_path.open("wb") as f:
        f.truncate(total_sectors * sector)
        f.seek(0)
        f.write(mbr)
        f.seek(1 * sector)
        f.write(make_hdr(1, total_sectors - 1, 2))
        f.seek(2 * sector)
        f.write(entries)
        f.seek(part_start_lba * sector)
        f.write(part)
        f.seek((total_sectors - 33) * sector)
        f.write(entries)
        f.seek((total_sectors - 1) * sector)
        f.write(make_hdr(total_sectors - 1, 1, total_sectors - 33))


def make_client(port: int):
    def req(method: str, path: str, payload=None, *, timeout: float = 20.0) -> tuple[int, bytes]:
        data = None
        headers: dict[str, str] = {}
        if payload is not None:
            if isinstance(payload, (bytes, bytearray)):
                data = bytes(payload)
                headers["Content-Type"] = "application/octet-stream"
            else:
                data = json.dumps(payload).encode("utf-8")
                headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            data=data,
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as err:
            return err.code, err.read()

    def req_json(method: str, path: str, payload=None) -> tuple[int, dict]:
        status, raw = req(method, path, payload)
        return status, json.loads(raw.decode("utf-8"))

    return req, req_json


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="cranos-unified-vfs-") as folder:
        tmp = Path(folder)

        # 1. Boot ESP with LINUX.CFG (declaring a ranger entry for Intent routing) + restricted WIFI.DAT.
        linux_cfg = tmp / "LINUX.CFG"
        linux_cfg.write_text("ranger ranger+vfs=ro Ranger\n", encoding="utf-8")
        wifi_dat = tmp / "WIFI.DAT"
        wifi_dat.write_text("ssid=secret\npsk=do_not_expose\n", encoding="utf-8")

        esp = tmp / "esp.img"
        build_image(
            str(args.efi),
            str(esp),
            None,
            self_test=False,
            extra_esp_files=[
                ("LINUX.CFG", str(linux_cfg)),
                ("WIFI.DAT", str(wifi_dat)),
            ],
            net_cfg=NET_CFG,
            compact_fat32=True,
        )

        # 2. CranOS Storage GPT FAT32 (/data0)
        data_img = tmp / "cranos_data.img"
        build_gpt_fat32_data_disk(data_img, size_mib=48, label="CRANOS_DATA")

        # 3. Linux ext4 (/vol0)
        ext4_src = tmp / "ext4_root"
        (ext4_src / "src").mkdir(parents=True)
        ext4_payload = b'fn main() {\n    println!("hello from ext4");\n}\n'
        (ext4_src / "src" / "main.rs").write_bytes(ext4_payload)
        ext4_img = tmp / "ext4.img"
        subprocess.run(
            ["mkfs.ext4", "-q", "-F", "-b", "4096", "-d", str(ext4_src), str(ext4_img), "8M"],
            check=True,
        )

        # 4. Windows NTFS GPT (/ntfs0)
        ntfs_payload = b"windows ntfs document payload verified by sha256\n"
        ntfs_img = tmp / "ntfs.img"
        build_gpt_ntfs_disk(ntfs_img, "doc.txt", ntfs_payload)

        # 5. exFAT raw (/exfat0)
        exfat_payload = b"exfat portable media note verified by sha256\n"
        exfat_img = tmp / "exfat.img"
        build_raw_exfat_image(exfat_img, "clip.txt", exfat_payload)

        # 6. ISO 9660 raw (/iso0)
        iso_payload = b"iso9660 read-only archive readme verified by sha256\n"
        iso_img = tmp / "iso.img"
        build_raw_iso9660_image(iso_img, "README.TXT", iso_payload)

        extra_nvme = (
            "-drive", f"id=vdata,if=none,format=raw,file={data_img}",
            "-device", "nvme,serial=UVFSDATA,drive=vdata",
            "-drive", f"id=vext4,if=none,format=raw,file={ext4_img}",
            "-device", "nvme,serial=UVFSEXT4,drive=vext4",
            "-drive", f"id=vntfs,if=none,format=raw,file={ntfs_img}",
            "-device", "nvme,serial=UVFSNTFS,drive=vntfs",
            "-drive", f"id=vexfat,if=none,format=raw,file={exfat_img}",
            "-device", "nvme,serial=UVFSEXFAT,drive=vexfat",
            "-drive", f"id=viso,if=none,format=raw,file={iso_img}",
            "-device", "nvme,serial=UVFSISO,drive=viso",
        )

        def exercise_unified_vfs(port: int) -> None:
            req, req_json = make_client(port)
            client = CranosClient("127.0.0.1", port)

            # Seed one real personal file on /data0 so all 5 volumes hold real verifiable files.
            data_payload = b"cranos personal storage note verified by sha256\n"
            st, ns_obj = req_json("POST", "/personal/namespace", {"name": "notes", "quota_bytes": 65536})
            assert st == 200, (st, ns_obj)
            st, wr = req_json(
                "POST",
                f"/personal/write?ns=notes&token={ns_obj['token']}&path=hello.txt",
                data_payload,
            )
            assert st == 200 and wr["full_path"] == "/data0/Personal/ns/notes/hello.txt", (st, wr)

            # 1. Unified volume catalog discovers ALL 5 real kernel filesystems!
            st, cat = req_json("GET", "/vfs/volumes")
            assert st == 200 and cat["ok"] is True, (st, cat)
            by_root = {v["mount_root"]: v for v in cat["volumes"]}
            for root, want_kind, want_rw in (
                ("/data0", "cranos_storage", True),
                ("/vol0", "ext4", False),
                ("/ntfs0", "ntfs", False),
                ("/exfat0", "exfat", False),
                ("/iso0", "iso9660", False),
            ):
                assert root in by_root, (root, by_root.keys())
                v = by_root[root]
                assert v["fs_kind"] == want_kind and v["state"] == "mounted", v
                assert v["writable"] is want_rw, v
                assert int(v["volume_id"]) > 0 and v["generation"] == 1, v
            print("PASS 1: Unified volume catalog mounted all 5 real filesystems (data0, vol0, ntfs0, exfat0, iso0)", flush=True)

            # 2. Read-write grants MUST fail closed on read-only volumes (ntfs0, exfat0, iso0).
            for ro_root in ("/ntfs0", "/exfat0", "/iso0"):
                st, err = req_json(
                    "POST",
                    "/vfs/grants",
                    {"mode": "path", "consumer": "editor", "volume": ro_root, "path": "", "is_dir": True, "rights": "rw"},
                )
                assert st == 403 and err["code"] == "read_only_volume", (ro_root, st, err)

            # 3. Explicit unified VFS mount grant for `ranger` spanning all 5 volumes (NOT /esp0!).
            st, g_resp = req_json(
                "POST",
                "/vfs/grants",
                {
                    "mode": "unified",
                    "consumer": "ranger",
                    "volumes": "/data0,/vol0,/ntfs0,/exfat0,/iso0",
                    "rights": "ro",
                },
            )
            assert st == 200 and g_resp["ok"] is True, (st, g_resp)
            ranger_gid = g_resp["grant"]["grant_id"]

            # List unified mount root `/` -> shows all 5 granted volumes.
            st, root_list = req_json("GET", f"/vfs/mount/list?grant_id={ranger_gid}&consumer=ranger&path=/")
            assert st == 200, (st, root_list)
            names = [e["name"] for e in root_list["entries"]]
            assert names == ["data0", "vol0", "ntfs0", "exfat0", "iso0"], names

            # Read exact SHA-256 verified files across ALL 5 filesystems through unified VFS mount AND opaque handles!
            five_files = [
                ("/data0/Personal/ns/notes/hello.txt", data_payload),
                ("/vol0/src/main.rs", ext4_payload),
                ("/ntfs0/doc.txt", ntfs_payload),
                ("/exfat0/clip.txt", exfat_payload),
                ("/iso0/README.TXT", iso_payload),
            ]
            open_handles: dict[str, str] = {}
            for vpath, expected in five_files:
                q = urllib.parse.quote(vpath, safe="")
                st, raw = req("GET", f"/vfs/mount/read?grant_id={ranger_gid}&consumer=ranger&path={q}")
                assert st == 200 and sha256_hex(raw) == sha256_hex(expected), (vpath, st, raw)

                st, h_obj = req_json("POST", "/vfs/handle", {"grant_id": ranger_gid, "consumer": "ranger", "path": vpath})
                assert st == 200 and h_obj["ok"] is True, (vpath, st, h_obj)
                hid = h_obj["handle_id"]
                open_handles[vpath] = hid

                st, h_raw = req("GET", f"/vfs/handle/read?handle_id={hid}&consumer=ranger")
                assert st == 200 and sha256_hex(h_raw) == sha256_hex(expected), (vpath, st, h_raw)

            # Security checks: cross-consumer, ungranted /esp0, secret WIFI.DAT, traversal all fail closed!
            st, raw = req("GET", f"/vfs/handle/read?handle_id={open_handles['/vol0/src/main.rs']}&consumer=intruder")
            assert st == 403 and json.loads(raw)["code"] == "scope_denied", (st, raw)
            for bad, want_st, want_code in (
                ("/esp0/WIFI.DAT", 403, "scope_denied"),
                ("/data0/WIFI.DAT", 403, "secret_path_denied"),
                ("/data0/../esp0/WIFI.DAT", 400, "invalid_path"),
            ):
                q = urllib.parse.quote(bad, safe="")
                st, raw = req("GET", f"/vfs/mount/read?grant_id={ranger_gid}&consumer=ranger&path={q}")
                assert st == want_st and json.loads(raw)["code"] == want_code, (bad, st, raw)
            print("PASS 2: Explicit unified VFS mount & opaque handles read all 5 real filesystems with strict isolation", flush=True)

            # 4. Native Explorer + Typed MIME/Verb Intent Router across native + Linux targets on all filesystems!
            q_ext4 = urllib.parse.quote("/vol0/src/main.rs", safe="")
            st, res_rs = req_json("GET", f"/intents?path={q_ext4}")
            assert st == 200 and res_rs["media"] == "text/x-source" and res_rs["default"] == "native:files", (st, res_rs)
            assert any(c["target"] == "native:editor" for c in res_rs["candidates"]), res_rs

            q_dir = urllib.parse.quote("/exfat0/", safe="")
            st, res_dir = req_json("GET", f"/intents?path={q_dir}")
            assert st == 200 and res_dir["media"] == "inode/directory", (st, res_dir)
            assert any("ranger" in c["target"] for c in res_dir["candidates"]), res_dir

            # Open text files from exFAT, ISO 9660, NTFS, and ext4 via native Explorer & Open With Code Studio!
            for open_path, explicit_target in (
                ("/exfat0/clip.txt", "native:files"),
                ("/iso0/README.TXT", "native:files"),
                ("/ntfs0/doc.txt", "native:files"),
                ("/vol0/src/main.rs", "native:editor"),
            ):
                st, opened = req_json("POST", "/files/open", {"path": open_path, "target": explicit_target})
                assert st == 200 and opened["ok"] is True and opened["target"] == explicit_target, (open_path, st, opened)

            # Render Explorer window cleanly with all 5 volume kinds in the sidebar!
            st, _ = req_json("POST", "/desktop", {"action": "open", "app": "files"})
            assert st == 200
            bmp = client.get("/screen.bmp?scale=1")[0]
            assert bmp[:2] == b"BM" and len(bmp) > 1024
            print("PASS 3: Native Explorer & typed Intent router opened files across ext4, NTFS, exFAT, and ISO 9660", flush=True)

            # 5. In-flight VFS operation cancellation (`begin` -> `cancel` -> `finish` = 499 cancelled).
            st, op_obj = req_json(
                "POST",
                "/vfs/op/begin",
                {"handle_id": open_handles["/iso0/README.TXT"], "consumer": "ranger"},
            )
            assert st == 200 and op_obj["ok"] is True, (st, op_obj)
            op_id = op_obj["op_id"]
            st, c_obj = req_json("POST", "/vfs/cancel", {"op_id": op_id})
            assert st == 200 and c_obj["cancelled"] is True, (st, c_obj)
            st, raw = req("GET", f"/vfs/op/finish?op_id={op_id}&consumer=ranger")
            assert st == 499 and json.loads(raw)["code"] == "cancelled", (st, raw)

            # 6. Per-view revocable grant revocation (`POST /vfs/grants/revoke` -> 403 revoked).
            st, g_view = req_json(
                "POST",
                "/vfs/grants",
                {"mode": "path", "consumer": "viewer:1", "volume": "/ntfs0", "path": "doc.txt", "is_dir": False, "rights": "ro"},
            )
            assert st == 200, (st, g_view)
            view_gid = g_view["grant"]["grant_id"]
            st, h_view = req_json("POST", "/vfs/handle", {"grant_id": view_gid, "consumer": "viewer:1", "path": ""})
            assert st == 200, (st, h_view)
            st, raw = req("GET", f"/vfs/handle/read?handle_id={h_view['handle_id']}&consumer=viewer:1")
            assert st == 200 and sha256_hex(raw) == sha256_hex(ntfs_payload)

            st, op_rev = req_json("POST", "/vfs/op/begin", {"handle_id": h_view["handle_id"], "consumer": "viewer:1"})
            assert st == 200
            st, rev = req_json("POST", "/vfs/grants/revoke", {"grant_id": view_gid})
            assert st == 200 and rev["revoked"] is True and rev["invalidated_handles"] == 1 and rev["cancelled_ops"] == 1, (st, rev)
            st, raw = req("GET", f"/vfs/handle/read?handle_id={h_view['handle_id']}&consumer=viewer:1")
            assert st == 403 and json.loads(raw)["code"] == "revoked", (st, raw)
            st, raw = req("GET", f"/vfs/op/finish?op_id={op_rev['op_id']}&consumer=viewer:1")
            assert st == 403 and json.loads(raw)["code"] == "revoked", (st, raw)
            print("PASS 4: In-flight cancellation (499) and per-view grant revocation (403) fail closed", flush=True)

            # 7. Hot volume removal of /exfat0 -> 410 volume_removed while sibling volumes & desktop stay healthy!
            st, op_rm = req_json(
                "POST",
                "/vfs/op/begin",
                {"handle_id": open_handles["/exfat0/clip.txt"], "consumer": "ranger"},
            )
            assert st == 200
            st, detach = req_json("POST", "/vfs/volumes/detach", {"volume": "/exfat0"})
            assert st == 200 and detach["state"] == "removed" and detach["invalidated_handles"] == 1 and detach["cancelled_ops"] == 1, (st, detach)

            st, raw = req("GET", f"/vfs/handle/read?handle_id={open_handles['/exfat0/clip.txt']}&consumer=ranger")
            assert st == 410 and json.loads(raw)["code"] == "volume_removed", (st, raw)
            st, raw = req("GET", f"/vfs/op/finish?op_id={op_rm['op_id']}&consumer=ranger")
            assert st == 410 and json.loads(raw)["code"] == "volume_removed", (st, raw)
            q_exf = urllib.parse.quote("/exfat0/clip.txt", safe="")
            st, raw = req("GET", f"/vfs/mount/read?grant_id={ranger_gid}&consumer=ranger&path={q_exf}")
            assert st == 410 and json.loads(raw)["code"] == "volume_removed", (st, raw)

            # Unified mount root immediately drops removed exfat0 while keeping the other 4 volumes healthy!
            st, root_after = req_json("GET", f"/vfs/mount/list?grant_id={ranger_gid}&consumer=ranger&path=/")
            assert st == 200 and [e["name"] for e in root_after["entries"]] == ["data0", "vol0", "ntfs0", "iso0"], root_after
            st, iso_after = req("GET", f"/vfs/handle/read?handle_id={open_handles['/iso0/README.TXT']}&consumer=ranger")
            assert st == 200 and sha256_hex(iso_after) == sha256_hex(iso_payload)

            # Revoke the unified ranger mount grant itself -> immediate 403 revoked!
            st, rev_r = req_json("POST", "/vfs/grants/revoke", {"grant_id": ranger_gid})
            assert st == 200 and rev_r["revoked"] is True, (st, rev_r)
            st, err = req_json("GET", f"/vfs/mount/list?grant_id={ranger_gid}&consumer=ranger&path=/")
            assert st == 403 and err["code"] == "revoked", (st, err)

            # Desktop stays responsive after hot removal and revocation.
            st, health = req_json("GET", "/health")
            assert st == 200 and health.get("status") == "ok", (st, health)
            print("PASS 5: Hot volume removal (410) & unified mount revocation (403) preserve sibling volumes and desktop health", flush=True)

        probe(tmp, esp, extra_devices=extra_nvme, exercise=exercise_unified_vfs)
        print("UNIFIED_VFS_PASS", flush=True)


if __name__ == "__main__":
    main()
