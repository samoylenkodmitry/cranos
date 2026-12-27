#!/usr/bin/env python3
"""Build a UEFI-bootable GPT + FAT32 disk/USB image for CranOS without root.

Creates a standards-compliant GPT disk with a single FAT32 EFI System Partition
containing /EFI/BOOT/BOOTX64.EFI and (optionally) /model.gguf with VFAT LFN.
The resulting raw image boots directly in QEMU+OVMF+KVM and can be written to
any USB flash drive with `dd`.
"""

import argparse
import os
import struct
import sys
import uuid
import zlib

SECTOR = 512
PART_START_LBA = 2048  # 1 MiB aligned


def lfn_checksum(short_name_11: bytes) -> int:
    s = 0
    for b in short_name_11:
        s = (((s & 1) << 7) + (s >> 1) + b) & 0xFF
    return s


def encode_lfn_entries(long_name: str, short_name_11: bytes) -> bytes:
    chk = lfn_checksum(short_name_11)
    # UTF-16LE code units + NUL + 0xFFFF padding to multiple of 13
    units = [ord(c) for c in long_name] + [0x0000]
    while len(units) % 13 != 0:
        units.append(0xFFFF)
    chunks = [units[i : i + 13] for i in range(0, len(units), 13)]
    out = bytearray()
    n = len(chunks)
    for idx in range(n - 1, -1, -1):
        seq = (idx + 1) | (0x40 if idx == n - 1 else 0)
        ch = chunks[idx]
        part1 = b"".join(struct.pack("<H", u) for u in ch[0:5])
        part2 = b"".join(struct.pack("<H", u) for u in ch[5:11])
        part3 = b"".join(struct.pack("<H", u) for u in ch[11:13])
        entry = (
            struct.pack("<B", seq)
            + part1
            + struct.pack("<BBB", 0x0F, 0x00, chk)
            + part2
            + struct.pack("<H", 0x0000)
            + part3
        )
        assert len(entry) == 32
        out += entry
    return bytes(out)


def make_dir_entry(short_11: bytes, attr: int, first_cluster: int, size: int) -> bytes:
    assert len(short_11) == 11
    hi = (first_cluster >> 16) & 0xFFFF
    lo = first_cluster & 0xFFFF
    return struct.pack(
        "<11sBBBHHHHHHHL",
        short_11,
        attr,
        0,  # NTRes
        0,  # CrtTimeTenth
        0,  # CrtTime
        0x5921,  # CrtDate
        0x5921,  # LstAccDate
        hi,
        0,  # WrtTime
        0x5921,  # WrtDate
        lo,
        size,
    )


def format_short_83(name: str, seq: int) -> tuple[bytes, bool]:
    """Returns `(short_11, needs_lfn)` for a FAT32 directory entry filename."""
    stem, dot, ext = name.partition(".")
    extra_dots = "." in ext
    valid_chars = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!#$%&'()-@^_`{}~")
    if (
        not extra_dots
        and 1 <= len(stem) <= 8
        and len(ext) <= 3
        and set(stem).issubset(valid_chars)
        and set(ext).issubset(valid_chars)
        and (dot == "" or len(ext) > 0)
    ):
        return (stem.ljust(8) + ext.ljust(3)).encode("ascii"), False
    clean_stem = "".join(c for c in stem.upper() if c.isalnum()) or "FILE"
    clean_ext = "".join(c for c in ext.rsplit(".", 1)[-1].upper() if c.isalnum())[:3]
    suffix = f"~{seq}"
    short_stem = (clean_stem[: 8 - len(suffix)] + suffix).ljust(8)
    return (short_stem + clean_ext.ljust(3)).encode("ascii"), True


def build_image(
    efi_path: str,
    out_path: str,
    model_path: str | None,
    *,
    airgap: bool = False,
    no_vnc: bool = False,
    self_test: bool = False,
    token: str | None = None,
    net_cfg: str | None = None,
    watchdog: int | None = None,
    trial_watchdog: int | None = None,
    boot_model: str | None = None,
    slot_b: str | None = None,
    slot_b_meta: str | None = None,
    extra_esp_files: list[tuple[str, str]] | None = None,
    compact_fat32: bool = False,
    raw_partition_only: bool = False,
) -> None:
    efi_size = os.path.getsize(efi_path)
    model_size = os.path.getsize(model_path) if model_path else 0
    slot_b_size = os.path.getsize(slot_b) if slot_b else 0
    extras = [(name, path, os.path.getsize(path)) for name, path in (extra_esp_files or [])]
    extra_size = sum(sz for _, _, sz in extras)
    if model_size >= 0xFFFF_FFFF:
        raise ValueError("FAT32 max single file size is 4 GiB - 1")
    for name, _, sz in extras:
        if sz >= 0xFFFF_FFFF:
            raise ValueError(f"FAT32 max single file size is 4 GiB - 1 ({name})")

    total_payload = efi_size + model_size + slot_b_size + extra_size
    # When Slot B is present, reserve space for STABLE0.ELF, STABLE1.ELF, and an
    # atomic COW replacement copy alongside BOOTX64.EFI and SLOTB.ELF.
    slot_slack = (slot_b_size * 3 + 64 * 1024 * 1024) if slot_b_size else 0
    # Choose cluster size so total_clusters >= 66000 (strict FAT32 threshold = 65525).
    if compact_fat32 and total_payload < 240 * 1024 * 1024:
        spc = 2  # 1 KiB clusters for compact El Torito efiboot.img
        min_part_bytes = 70 * 1024 * 1024
        slack_bytes = max(8 * 1024 * 1024, slot_slack)
    elif total_payload < 1200 * 1024 * 1024:
        spc = 8  # 4 KiB clusters
        min_part_bytes = 300 * 1024 * 1024
        slack_bytes = max(96 * 1024 * 1024, slot_slack)
    else:
        spc = 32  # 16 KiB clusters
        min_part_bytes = 1200 * 1024 * 1024
        slack_bytes = max(96 * 1024 * 1024, slot_slack)

    cluster_bytes = spc * SECTOR
    part_bytes = max(min_part_bytes, total_payload + slack_bytes)
    align_sectors = max(spc, 4)  # Keep 2048-byte ISO 9660 / El Torito sector alignment
    part_sectors = ((part_bytes + align_sectors * SECTOR - 1) // (align_sectors * SECTOR)) * align_sectors

    reserved_sectors = 32
    num_fats = 2
    # Iteratively compute FAT size in sectors
    data_clusters = (part_sectors - reserved_sectors) // spc
    fat_sectors = (data_clusters * 4 + SECTOR - 1) // SECTOR
    data_sectors = part_sectors - reserved_sectors - num_fats * fat_sectors
    total_clusters = data_sectors // spc
    assert total_clusters >= 65525, f"FAT32 requires >=65525 clusters, got {total_clusters}"

    part_end_lba = PART_START_LBA + part_sectors - 1
    total_lbas = part_end_lba + 2048  # Room for backup GPT + alignment

    print(
        f"[make-usb] Building {out_path}: {total_lbas * SECTOR / (1024*1024):.1f} MiB "
        f"(clusters={total_clusters}, cluster={cluster_bytes}B, efi={efi_size//1024}KiB, "
        f"model={model_size//(1024*1024)}MiB)"
    )

    # Cluster allocation:
    # 2 = root dir (/)
    # 3 = /EFI
    # 4 = /EFI/BOOT
    # 5 = /EFI/cranos (if any rescue config files requested)
    cfg_files: list[tuple[bytes, bytes]] = []
    if airgap:
        cfg_files.append((b"AIRGAP     ", b"1\n"))
    if self_test:
        cfg_files.append((b"SELFTEST   ", b"1\n"))
    if no_vnc:
        cfg_files.append((b"NO_VNC     ", b"1\n"))
    if token:
        cfg_files.append((b"TOKEN      ", (token.strip() + "\n").encode("utf-8")))
    if net_cfg:
        cfg_files.append((b"NET     CFG", (net_cfg.strip() + "\n").encode("utf-8")))
    if boot_model is not None:
        path = boot_model.strip()
        data = (path + "\n").encode("utf-8")
        if not path or not path.isprintable() or len(data) > 1024 or model_path:
            raise ValueError("Specify one model path of up to 1023 bytes without a preloaded model")
        cfg_files.append((b"MODEL   CFG", data))
    if watchdog and watchdog > 0:
        cfg_files.append((b"WATCHDOG   ", f"{watchdog}\n".encode("utf-8")))
    if trial_watchdog and trial_watchdog > 0:
        cfg_files.append((b"TRIALWDT   ", f"{trial_watchdog}\n".encode("utf-8")))
    if slot_b_meta:
        with open(slot_b_meta, "rb") as mf:
            cfg_files.append((b"SLOTB   MET", mf.read()))

    next_cluster = 5
    cranos_dir_cluster = 0
    cfg_allocs: list[tuple[bytes, int, bytes]] = []
    extra_allocs: list[tuple[str, bytes, bool, int, int, str, int]] = []
    if cfg_files or slot_b or extras:
        cranos_dir_cluster = next_cluster
        next_cluster += 1
        for short11, data in cfg_files:
            n_cl = max(1, (len(data) + cluster_bytes - 1) // cluster_bytes)
            cl = next_cluster
            next_cluster += n_cl
            cfg_allocs.append((short11, cl, data))
        for seq, (name, path, sz) in enumerate(extras, 1):
            short11, needs_lfn = format_short_83(name.removeprefix("/"), seq)
            n_cl = max(1, (sz + cluster_bytes - 1) // cluster_bytes)
            cl = next_cluster
            next_cluster += n_cl
            extra_allocs.append((name, short11, needs_lfn, cl, n_cl, path, sz))

    slot_b_start = 0
    slot_b_clusters = 0
    if slot_b:
        slot_b_clusters = max(1, (slot_b_size + cluster_bytes - 1) // cluster_bytes)
        slot_b_start = next_cluster
        next_cluster += slot_b_clusters

    efi_clusters = max(1, (efi_size + cluster_bytes - 1) // cluster_bytes)
    efi_start = next_cluster
    next_cluster += efi_clusters

    model_start = 0
    model_clusters = 0
    if model_path:
        model_clusters = max(1, (model_size + cluster_bytes - 1) // cluster_bytes)
        model_start = next_cluster
        next_cluster += model_clusters

    assert next_cluster < total_clusters + 2

    # Build FAT table in memory
    fat = bytearray(fat_sectors * SECTOR)

    def set_fat(cl: int, val: int) -> None:
        struct.pack_into("<I", fat, cl * 4, val & 0x0FFF_FFFF)

    set_fat(0, 0x0FFF_FFF8)
    set_fat(1, 0x0FFF_FFFF)
    set_fat(2, 0x0FFF_FFFF)  # /
    set_fat(3, 0x0FFF_FFFF)  # /EFI
    set_fat(4, 0x0FFF_FFFF)  # /EFI/BOOT
    if cranos_dir_cluster:
        set_fat(cranos_dir_cluster, 0x0FFF_FFFF)
        for _, cl, data in cfg_allocs:
            n_cl = max(1, (len(data) + cluster_bytes - 1) // cluster_bytes)
            for i in range(n_cl):
                set_fat(cl + i, 0x0FFF_FFFF if i + 1 == n_cl else cl + i + 1)
        for _, _, _, cl, n_cl, _, _ in extra_allocs:
            for i in range(n_cl):
                set_fat(cl + i, 0x0FFF_FFFF if i + 1 == n_cl else cl + i + 1)

    if slot_b:
        for i in range(slot_b_clusters):
            set_fat(
                slot_b_start + i,
                0x0FFF_FFFF if i + 1 == slot_b_clusters else slot_b_start + i + 1,
            )

    for i in range(efi_clusters):
        set_fat(efi_start + i, 0x0FFF_FFFF if i + 1 == efi_clusters else efi_start + i + 1)

    if model_path:
        for i in range(model_clusters):
            set_fat(
                model_start + i,
                0x0FFF_FFFF if i + 1 == model_clusters else model_start + i + 1,
            )

    # Build directories (1 cluster each)
    root_dir = bytearray(cluster_bytes)
    off = 0
    # Volume label entry
    root_dir[off : off + 32] = make_dir_entry(b"CRANOS     ", 0x08, 0, 0)
    off += 32
    # EFI directory
    root_dir[off : off + 32] = make_dir_entry(b"EFI        ", 0x10, 3, 0)
    off += 32
    if model_path:
        short_model = b"MODEL~1 GGU"
        lfn = encode_lfn_entries("model.gguf", short_model)
        root_dir[off : off + len(lfn)] = lfn
        off += len(lfn)
        root_dir[off : off + 32] = make_dir_entry(short_model, 0x20, model_start, model_size)
        off += 32

    efi_dir = bytearray(cluster_bytes)
    efi_dir[0:32] = make_dir_entry(b".          ", 0x10, 3, 0)
    efi_dir[32:64] = make_dir_entry(b"..         ", 0x10, 0, 0)
    efi_dir[64:96] = make_dir_entry(b"BOOT       ", 0x10, 4, 0)
    if cranos_dir_cluster:
        efi_dir[96:128] = make_dir_entry(b"CRANOS     ", 0x10, cranos_dir_cluster, 0)

    boot_dir = bytearray(cluster_bytes)
    boot_dir[0:32] = make_dir_entry(b".          ", 0x10, 4, 0)
    boot_dir[32:64] = make_dir_entry(b"..         ", 0x10, 3, 0)
    boot_dir[64:96] = make_dir_entry(b"BOOTX64 EFI", 0x20, efi_start, efi_size)

    cranos_dir = bytearray(cluster_bytes)
    if cranos_dir_cluster:
        cranos_dir[0:32] = make_dir_entry(b".          ", 0x10, cranos_dir_cluster, 0)
        cranos_dir[32:64] = make_dir_entry(b"..         ", 0x10, 3, 0)
        coff = 64
        for short11, cl, data in cfg_allocs:
            cranos_dir[coff : coff + 32] = make_dir_entry(short11, 0x20, cl, len(data))
            coff += 32
        if slot_b:
            cranos_dir[coff : coff + 32] = make_dir_entry(b"CRANOS_BELF", 0x20, slot_b_start, slot_b_size)
            coff += 32
        for name, short11, needs_lfn, cl, _, _, sz in extra_allocs:
            entry = bytes(make_dir_entry(short11, 0x20, cl, sz))
            if needs_lfn:
                entry = bytes(encode_lfn_entries(name.removeprefix("/"), short11)) + entry
            # "/NAME" is a file in the root folder, all others are in EFI/CRANOS.
            if name.startswith("/"):
                root_dir[off : off + len(entry)] = entry
                off += len(entry)
            else:
                cranos_dir[coff : coff + len(entry)] = entry
                coff += len(entry)
        assert coff <= cluster_bytes, "too many files in /EFI/cranos directory cluster"

    # Build FAT32 BPB (sector 0 of partition)
    bpb = bytearray(SECTOR)
    bpb[0:3] = b"\xEB\x58\x90"
    bpb[3:11] = b"CRANOS  "
    struct.pack_into("<H", bpb, 11, SECTOR)
    bpb[13] = spc
    struct.pack_into("<H", bpb, 14, reserved_sectors)
    bpb[16] = num_fats
    struct.pack_into("<H", bpb, 17, 0)
    struct.pack_into("<H", bpb, 19, 0)
    bpb[21] = 0xF8
    struct.pack_into("<H", bpb, 22, 0)
    struct.pack_into("<H", bpb, 24, 63)
    struct.pack_into("<H", bpb, 26, 255)
    hidden_lba = 0 if raw_partition_only else PART_START_LBA
    struct.pack_into("<I", bpb, 28, hidden_lba)
    struct.pack_into("<I", bpb, 32, part_sectors)
    struct.pack_into("<I", bpb, 36, fat_sectors)
    struct.pack_into("<H", bpb, 40, 0)
    struct.pack_into("<H", bpb, 42, 0)
    struct.pack_into("<I", bpb, 44, 2)  # Root cluster
    struct.pack_into("<H", bpb, 48, 1)  # FSInfo sector
    struct.pack_into("<H", bpb, 50, 6)  # Backup boot sector
    bpb[64] = 0x80
    bpb[66] = 0x29
    struct.pack_into("<I", bpb, 67, 0x4352_414E)
    bpb[71:82] = b"CRANOS     "
    bpb[82:90] = b"FAT32   "
    bpb[510:512] = b"\x55\xAA"

    # FSInfo sector (sector 1)
    fsinfo = bytearray(SECTOR)
    struct.pack_into("<I", fsinfo, 0, 0x4161_5252)
    struct.pack_into("<I", fsinfo, 484, 0x6141_7272)
    struct.pack_into("<I", fsinfo, 488, total_clusters - (next_cluster - 2))
    struct.pack_into("<I", fsinfo, 492, next_cluster)
    struct.pack_into("<I", fsinfo, 508, 0xAA55_0000)

    # Protective MBR (LBA 0)
    mbr = bytearray(SECTOR)
    mbr[446 : 446 + 16] = struct.pack(
        "<BBBBBBBBII",
        0x00,
        0x00,
        0x02,
        0x00,
        0xEE,  # GPT protective
        0xFF,
        0xFF,
        0xFF,
        1,
        min(total_lbas - 1, 0xFFFF_FFFF),
    )
    mbr[510:512] = b"\x55\xAA"

    # GPT Partition Entries (128 entries * 128 bytes = 16 KiB = 32 sectors)
    esp_type_guid = uuid.UUID("C12A7328-F81F-11D2-BA4B-00A0C93EC93B").bytes_le
    part_guid = uuid.uuid5(uuid.NAMESPACE_DNS, "cranos.esp.partition").bytes_le
    disk_guid = uuid.uuid5(uuid.NAMESPACE_DNS, "cranos.usb.disk").bytes_le

    part_entries = bytearray(128 * 128)
    name_utf16 = "CranOS EFI".encode("utf-16le").ljust(72, b"\x00")
    part_entries[0:128] = (
        esp_type_guid
        + part_guid
        + struct.pack("<QQQ", PART_START_LBA, part_end_lba, 0)
        + name_utf16
    )
    entries_crc = zlib.crc32(part_entries) & 0xFFFF_FFFF

    def make_gpt_header(my_lba: int, alt_lba: int, entries_lba: int) -> bytes:
        hdr = bytearray(SECTOR)
        struct.pack_into(
            "<8sIIIIQQQQ16sQIII",
            hdr,
            0,
            b"EFI PART",
            0x0001_0000,
            92,
            0,
            0,
            my_lba,
            alt_lba,
            34,
            total_lbas - 34,
            disk_guid,
            entries_lba,
            128,
            128,
            entries_crc,
        )
        hdr_crc = zlib.crc32(hdr[:92]) & 0xFFFF_FFFF
        struct.pack_into("<I", hdr, 16, hdr_crc)
        return bytes(hdr)

    primary_gpt = make_gpt_header(1, total_lbas - 1, 2)
    backup_gpt = make_gpt_header(total_lbas - 1, 1, total_lbas - 33)

    # Write disk image directly with sparse pre-allocation + streaming file copies
    part_byte_off = 0 if raw_partition_only else PART_START_LBA * SECTOR
    out_bytes = part_sectors * SECTOR if raw_partition_only else total_lbas * SECTOR
    data_start_byte = part_byte_off + (reserved_sectors + num_fats * fat_sectors) * SECTOR

    def cluster_off(cl: int) -> int:
        return data_start_byte + (cl - 2) * cluster_bytes

    with open(out_path, "wb") as f:
        f.truncate(out_bytes)
        if not raw_partition_only:
            # GPT + Protective MBR
            f.seek(0)
            f.write(mbr)
            f.seek(1 * SECTOR)
            f.write(primary_gpt)
            f.seek(2 * SECTOR)
            f.write(part_entries)
            f.seek((total_lbas - 33) * SECTOR)
            f.write(part_entries)
            f.seek((total_lbas - 1) * SECTOR)
            f.write(backup_gpt)

        # FAT32 BPB, backup BPB, FSInfo, FAT1, FAT2
        f.seek(part_byte_off)
        f.write(bpb)
        f.seek(part_byte_off + 1 * SECTOR)
        f.write(fsinfo)
        f.seek(part_byte_off + 6 * SECTOR)
        f.write(bpb)
        f.seek(part_byte_off + reserved_sectors * SECTOR)
        f.write(fat)
        f.write(fat)

        # Directories
        f.seek(cluster_off(2))
        f.write(root_dir)
        f.seek(cluster_off(3))
        f.write(efi_dir)
        f.seek(cluster_off(4))
        f.write(boot_dir)
        if cranos_dir_cluster:
            f.seek(cluster_off(cranos_dir_cluster))
            f.write(cranos_dir)
            for _, cl, data in cfg_allocs:
                f.seek(cluster_off(cl))
                f.write(data)
            for _, _, _, cl, _, src_path, _ in extra_allocs:
                f.seek(cluster_off(cl))
                with open(src_path, "rb") as src:
                    while chunk := src.read(4 * 1024 * 1024):
                        f.write(chunk)

        if slot_b:
            f.seek(cluster_off(slot_b_start))
            with open(slot_b, "rb") as src:
                while chunk := src.read(4 * 1024 * 1024):
                    f.write(chunk)

        # Copy BOOTX64.EFI
        f.seek(cluster_off(efi_start))
        with open(efi_path, "rb") as src:
            while chunk := src.read(4 * 1024 * 1024):
                f.write(chunk)

        # Copy model.gguf
        if model_path:
            f.seek(cluster_off(model_start))
            with open(model_path, "rb") as src:
                while chunk := src.read(8 * 1024 * 1024):
                    f.write(chunk)

    print(f"[make-usb] Wrote {out_path} successfully.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Build a UEFI-bootable universal CranOS rescue USB image.")
    p.add_argument("efi", help="Path to cranos.efi")
    p.add_argument("out", help="Output raw USB disk image path")
    p.add_argument("model", nargs="?", default=None, help="Optional GGUF model to embed as /model.gguf")
    p.add_argument("--self-test", action="store_true", help="Run boot diagnostics from the NVMe ESP")
    p.add_argument("--airgap", action="store_true", help="Hardened offline bastion mode (disables NIC hardware)")
    p.add_argument("--token", default=None, help="Protect HTTP with a bearer token. VNC remains unauthenticated.")
    p.add_argument("--no-vnc", action="store_true", help="Disable VNC on port 5900 (/EFI/cranos/no_vnc)")
    p.add_argument("--net", default=None, help='Static IPv4 fallback (e.g. "ip=192.168.50.99 mask=255.255.255.0 gw=192.168.50.1 dns=1.1.1.1")')
    p.add_argument("--boot-model", help="Load this exact GET /models path at boot (e.g. vol0:/cranos/chat.gguf)")
    p.add_argument("--watchdog", type=int, default=None, help="Optional unattended auto-reboot watchdog in seconds (20..600)")
    p.add_argument("--trial-watchdog", type=int, default=None, help="Optional Slot B trial-only watchdog in seconds (4..600)")
    p.add_argument("--slot-b", default=None, help="Optional Slot B kernel ELF to embed as /EFI/cranos/CRANOS_B.ELF")
    p.add_argument("--slot-b-meta", default=None, help="Optional Slot B metadata file to embed as /EFI/cranos/SLOTB.MET")
    args = p.parse_args()
    build_image(
        args.efi,
        args.out,
        args.model,
        airgap=args.airgap,
        no_vnc=args.no_vnc,
        self_test=args.self_test,
        token=args.token,
        net_cfg=args.net,
        watchdog=args.watchdog,
        trial_watchdog=args.trial_watchdog,
        boot_model=args.boot_model,
        slot_b=args.slot_b,
        slot_b_meta=args.slot_b_meta,
    )
