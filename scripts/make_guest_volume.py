#!/usr/bin/env python3
"""Create a new private ext4 block volume (raw file or GPT-partitioned disk image)."""
import argparse
import os
from pathlib import Path
import secrets
import struct
import subprocess
import uuid
import zlib

# Dedicated GPT partition type GUID for writable CRANVOL1 guest home volumes.
GPT_VOLUME_TYPE_GUID_STR = "c2a40501-7c65-4e54-9a43-564f4c554d45"
GPT_VOLUME_TYPE_GUID = uuid.UUID(GPT_VOLUME_TYPE_GUID_STR).bytes_le
LINUX_FS_TYPE_GUID = uuid.UUID("0fc63daf-8483-4772-8e79-3d69d8477de4").bytes_le
HEADER = 4096
MIB = 1 << 20


def _format_ext4(path: Path, offset: int, size: int) -> None:
    subprocess.run(
        [
            "mkfs.ext4",
            "-q",
            "-F",
            "-b",
            "4096",
            "-m",
            "0",
            "-E",
            f"offset={offset},lazy_itable_init=0,lazy_journal_init=0,nodiscard",
            str(path),
            str(size // 4096),
        ],
        check=True,
    )


def _materialize_dense_copy(src: Path, dst: Path) -> None:
    # Write every logical block sequentially via plain write() after mkfs.ext4 so
    # e2fsprogs's FALLOC_FL_PUNCH_HOLE / FALLOC_FL_ZERO_RANGE calls cannot leave
    # sparse holes or unwritten ext4 extents behind.
    buf_size = 4 * MIB
    with src.open("rb") as fin, dst.open("xb") as fout:
        os.fchmod(fout.fileno(), 0o600)
        while True:
            chunk = fin.read(buf_size)
            if not chunk:
                break
            fout.write(chunk)
        fout.flush()
        os.fsync(fout.fileno())


def create(path, mib, *, allocate=False):
    if not 64 <= mib <= 65536:
        raise ValueError("volume size must be 64 to 65536 MiB")
    disk_id = secrets.token_bytes(16)
    size = mib << 20
    header = struct.pack("<8s16sQ", b"CRANVOL1", disk_id, size).ljust(HEADER, b"\0")
    if allocate:
        if path.exists():
            raise FileExistsError(path)
        stage = path.with_name(f".{path.name}.mkfs.{os.getpid()}.tmp")
        try:
            with stage.open("xb") as f:
                os.fchmod(f.fileno(), 0o600)
                f.truncate(HEADER + size)
                f.write(header)
            _format_ext4(stage, HEADER, size)
            _materialize_dense_copy(stage, path)
        finally:
            try:
                stage.unlink()
            except FileNotFoundError:
                pass
    else:
        # Exclusive creation prevents overwriting existing images and device nodes.
        with path.open("xb") as f:
            os.fchmod(f.fileno(), 0o600)
            f.truncate(HEADER + size)
            f.write(header)
        _format_ext4(path, HEADER, size)
    return disk_id.hex()


def create_gpt(path, volumes_mib, *, neighbor_mib=0, sector_size=512, format_fs=True):
    """Create a disposable GPT disk with one or more aligned CRANVOL1 partitions."""
    if sector_size not in (512, 4096):
        raise ValueError("sector size must be 512 or 4096")
    if not volumes_mib:
        raise ValueError("at least one volume size is required")
    for mib in volumes_mib:
        if not 64 <= mib <= 65536:
            raise ValueError("volume size must be 64 to 65536 MiB")
    if neighbor_mib < 0:
        raise ValueError("neighbor size must be non-negative")

    num_entries = 128
    total_parts = len(volumes_mib) + (1 if neighbor_mib > 0 else 0)
    if total_parts > num_entries:
        raise ValueError(f"GPT partition count {total_parts} exceeds maximum {num_entries}")
    entry_size = 128
    table_bytes = num_entries * entry_size
    table_sectors = (table_bytes + sector_size - 1) // sector_size
    align_bytes = MIB

    entries_spec = []
    vol_records = []
    cur_byte = align_bytes
    if neighbor_mib > 0:
        n_len = neighbor_mib * MIB
        entries_spec.append((LINUX_FS_TYPE_GUID, cur_byte, n_len, "neighbor"))
        cur_byte += n_len + align_bytes

    for idx, mib in enumerate(volumes_mib):
        payload = mib * MIB
        # Allocate 1 MiB slack after payload to verify partition-end containment too.
        part_len = payload + align_bytes
        disk_id = secrets.token_bytes(16)
        entries_spec.append((GPT_VOLUME_TYPE_GUID, cur_byte, part_len, f"cranvol{idx}"))
        vol_records.append((disk_id, cur_byte, part_len, payload))
        cur_byte += part_len + align_bytes

    # Leave at least 1 MiB at tail for backup GPT table + header.
    total_bytes = cur_byte + align_bytes
    total_sectors = total_bytes // sector_size
    first_usable = 2 + table_sectors
    last_usable = total_sectors - 1 - table_sectors - 1
    disk_guid = uuid.uuid4().bytes_le

    mbr = bytearray(sector_size)
    mbr[446 + 4] = 0xEE
    struct.pack_into("<I", mbr, 446 + 8, 1)
    struct.pack_into("<I", mbr, 446 + 12, min(total_sectors - 1, 0xFFFF_FFFF))
    mbr[510] = 0x55
    mbr[511] = 0xAA

    table = bytearray(table_bytes)
    for i, (type_guid, byte_start, byte_len, name) in enumerate(entries_spec):
        off = i * entry_size
        first_lba = byte_start // sector_size
        last_lba = (byte_start + byte_len) // sector_size - 1
        assert first_lba >= first_usable and last_lba <= last_usable
        table[off : off + 16] = type_guid
        table[off + 16 : off + 32] = uuid.uuid4().bytes_le
        struct.pack_into("<QQQ", table, off + 32, first_lba, last_lba, 0)
        name_utf16 = name.encode("utf-16le")[:72]
        table[off + 56 : off + 56 + len(name_utf16)] = name_utf16
    entries_crc = zlib.crc32(table) & 0xFFFF_FFFF

    def build_hdr(my_lba, alt_lba, ent_lba):
        hdr = bytearray(sector_size)
        hdr[0:8] = b"EFI PART"
        struct.pack_into("<III", hdr, 8, 0x0001_0000, 92, 0)
        struct.pack_into("<QQQQ", hdr, 24, my_lba, alt_lba, first_usable, last_usable)
        hdr[56:72] = disk_guid
        struct.pack_into("<QIII", hdr, 72, ent_lba, num_entries, entry_size, entries_crc)
        crc = zlib.crc32(hdr[:92]) & 0xFFFF_FFFF
        struct.pack_into("<I", hdr, 16, crc)
        return bytes(hdr)

    pri_hdr = build_hdr(1, total_sectors - 1, 2)
    bak_ent_lba = total_sectors - 1 - table_sectors
    bak_hdr = build_hdr(total_sectors - 1, 1, bak_ent_lba)

    with path.open("xb") as f:
        os.fchmod(f.fileno(), 0o600)
        f.truncate(total_bytes)
        f.seek(0)
        f.write(mbr)
        f.seek(sector_size)
        f.write(pri_hdr)
        f.seek(2 * sector_size)
        f.write(table)
        f.seek(bak_ent_lba * sector_size)
        f.write(table)
        f.seek((total_sectors - 1) * sector_size)
        f.write(bak_hdr)
        if neighbor_mib > 0:
            # Fill neighboring partition with deterministic non-zero sentinel bytes.
            sentinel = (b"NEIGHBOR-GUARD!!" * 256)
            f.seek(align_bytes)
            for _ in range((neighbor_mib * MIB) // len(sentinel)):
                f.write(sentinel)
        for disk_id, byte_start, _, payload in vol_records:
            f.seek(byte_start)
            f.write(struct.pack("<8s16sQ", b"CRANVOL1", disk_id, payload).ljust(HEADER, b"\0"))

    if format_fs:
        for _, byte_start, _, payload in vol_records:
            _format_ext4(path, byte_start + HEADER, payload)

    return [(disk_id.hex(), byte_start, part_len) for disk_id, byte_start, part_len, _ in vol_records]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--mib", type=int, action="append", default=None)
    parser.add_argument("--gpt", action="store_true", help="create a GPT disk with CRANVOL1 partitions")
    parser.add_argument(
        "--allocate",
        action="store_true",
        help="zero-fill every block (non-sparse, initialized extents) for file-backed homes in /cranos/homes/",
    )
    parser.add_argument("--sector-size", type=int, choices=(512, 4096), default=512)
    args = parser.parse_args()
    sizes = args.mib or [1024]
    if args.gpt:
        for vol_id, _, _ in create_gpt(args.file, sizes, sector_size=args.sector_size):
            print("+home=" + vol_id)
    else:
        if len(sizes) != 1:
            parser.error("raw volume mode accepts a single --mib value")
        print("+home=" + create(args.file, sizes[0], allocate=args.allocate))
