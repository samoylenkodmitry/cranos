#!/usr/bin/env python3
"""Builds a disposable, self-contained single-disk GPT Windows 11 image for CranOS.

Reads a source Windows partition strictly read-only (`O_RDONLY`) and assembles an atomic sparse
GPT raw disk image at `--output`:
  - Partition 1: FAT32 EFI System Partition with `EFI/Microsoft/Boot/BCD` GUIDs patched in place
    and its Windows registry hive (`regf`) XOR header checksum recomputed.
  - Partition 2: Sparse copy of the source Windows NTFS partition with `cranos-win-agent.exe`
    installed at `ProgramData/CranOS/cranos-win-agent.exe` and a valid MS-SHLLINK interactive
    logon shortcut at `ProgramData/Microsoft/Windows/Start Menu/Programs/Startup/CranOSWinAgent.lnk`.

The source partition is never modified or mounted writable. All temporary staging happens inside
`<output>.tmp.<pid>` and is promoted via `os.replace` only after full validation.
"""

from __future__ import annotations

import argparse
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import uuid
import zlib
from dataclasses import dataclass
from pathlib import Path

SECTOR_SIZE = 512
ALIGN_SECTORS = 2048  # 1 MiB
GPT_ENTRIES_COUNT = 128
GPT_ENTRY_SIZE = 128
GPT_ENTRIES_SECTORS = (GPT_ENTRIES_COUNT * GPT_ENTRY_SIZE) // SECTOR_SIZE  # 32

GUID_EFI_SYSTEM = uuid.UUID("C12A7328-F81F-11D2-BA4B-00A0C93EC93B")
GUID_BASIC_DATA = uuid.UUID("EBD0A0A2-B9E5-4433-87C0-68B6B72699C7")

REGF_MAGIC = b"regf"
REGF_HEADER_SIZE = 4096
REGF_CHECKSUM_OFFSET = 0x1FC


@dataclass(frozen=True)
class GptPartitionInfo:
    index: int
    type_guid: uuid.UUID
    part_guid: uuid.UUID
    first_lba: int
    last_lba: int
    name: str


@dataclass(frozen=True)
class GptDiskInfo:
    disk_guid: uuid.UUID
    partitions: tuple[GptPartitionInfo, ...]


def read_gpt_info(path: Path) -> GptDiskInfo:
    """Reads GPT header and populated partition entries from a raw disk image or block device."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.lseek(fd, SECTOR_SIZE, os.SEEK_SET)
        hdr = os.read(fd, SECTOR_SIZE)
        if len(hdr) < 92 or hdr[:8] != b"EFI PART":
            raise ValueError(f"{path} does not contain a valid GPT header at LBA 1")
        disk_guid = uuid.UUID(bytes_le=hdr[56:72])
        entries_lba, num_entries, entry_size = struct.unpack_from("<QII", hdr, 72)
        if entry_size < 128 or num_entries == 0 or num_entries > 4096:
            raise ValueError(f"unexpected GPT partition table geometry ({num_entries} x {entry_size})")
        os.lseek(fd, entries_lba * SECTOR_SIZE, os.SEEK_SET)
        table = os.read(fd, num_entries * entry_size)
    finally:
        os.close(fd)

    parts: list[GptPartitionInfo] = []
    zero_guid = b"\x00" * 16
    for idx in range(num_entries):
        off = idx * entry_size
        ent = table[off : off + entry_size]
        if len(ent) < 128 or ent[:16] == zero_guid:
            continue
        type_guid = uuid.UUID(bytes_le=ent[0:16])
        part_guid = uuid.UUID(bytes_le=ent[16:32])
        first_lba, last_lba = struct.unpack_from("<QQ", ent, 32)
        raw_name = ent[56:128]
        name = raw_name.decode("utf-16le", errors="ignore").split("\x00", 1)[0]
        parts.append(
            GptPartitionInfo(
                index=idx + 1,
                type_guid=type_guid,
                part_guid=part_guid,
                first_lba=first_lba,
                last_lba=last_lba,
                name=name,
            )
        )
    return GptDiskInfo(disk_guid=disk_guid, partitions=tuple(parts))


def get_path_byte_size(path: Path) -> int:
    """Returns exact byte size for both regular files and Linux block devices."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        return os.lseek(fd, 0, os.SEEK_END)
    finally:
        os.close(fd)


def build_protective_mbr(total_sectors: int) -> bytes:
    """Builds a standard 512-byte GPT protective MBR."""
    mbr = bytearray(SECTOR_SIZE)
    part_sectors = min(max(total_sectors - 1, 1), 0xFFFFFFFF)
    # Partition 1 entry at offset 446: boot=0, CHS=0x000200, type=0xEE, end CHS=0xFFFFFF, lba=1
    struct.pack_into(
        "<BBBBBBBBII",
        mbr,
        446,
        0x00,
        0x00,
        0x02,
        0x00,
        0xEE,
        0xFF,
        0xFF,
        0xFF,
        1,
        part_sectors,
    )
    mbr[510] = 0x55
    mbr[511] = 0xAA
    return bytes(mbr)


def build_gpt_entry(
    type_guid: uuid.UUID,
    part_guid: uuid.UUID,
    first_lba: int,
    last_lba: int,
    name: str,
) -> bytes:
    ent = bytearray(GPT_ENTRY_SIZE)
    ent[0:16] = type_guid.bytes_le
    ent[16:32] = part_guid.bytes_le
    struct.pack_into("<QQQ", ent, 32, first_lba, last_lba, 0)
    encoded_name = name.encode("utf-16le")[:72]
    ent[56 : 56 + len(encoded_name)] = encoded_name
    return bytes(ent)


def build_gpt_header(
    disk_guid: uuid.UUID,
    my_lba: int,
    alt_lba: int,
    first_usable_lba: int,
    last_usable_lba: int,
    entries_lba: int,
    entries_crc32: int,
) -> bytes:
    hdr = bytearray(SECTOR_SIZE)
    hdr[0:8] = b"EFI PART"
    struct.pack_into("<IIII", hdr, 8, 0x00010000, 92, 0, 0)
    struct.pack_into(
        "<QQQQ",
        hdr,
        24,
        my_lba,
        alt_lba,
        first_usable_lba,
        last_usable_lba,
    )
    hdr[56:72] = disk_guid.bytes_le
    struct.pack_into(
        "<QIII",
        hdr,
        72,
        entries_lba,
        GPT_ENTRIES_COUNT,
        GPT_ENTRY_SIZE,
        entries_crc32 & 0xFFFFFFFF,
    )
    crc = zlib.crc32(hdr[:92]) & 0xFFFFFFFF
    struct.pack_into("<I", hdr, 16, crc)
    return bytes(hdr)


def build_gpt_structures(
    total_sectors: int,
    disk_guid: uuid.UUID,
    esp_guid: uuid.UUID,
    esp_first_lba: int,
    esp_last_lba: int,
    os_guid: uuid.UUID,
    os_first_lba: int,
    os_last_lba: int,
) -> tuple[bytes, bytes, bytes, bytes]:
    """Returns `(mbr, primary_hdr, entries_table, backup_hdr)` for a 2-partition GPT disk."""
    first_usable_lba = 2 + GPT_ENTRIES_SECTORS  # LBA 34
    backup_entries_lba = total_sectors - 1 - GPT_ENTRIES_SECTORS
    last_usable_lba = backup_entries_lba - 1
    if esp_first_lba < first_usable_lba or os_last_lba > last_usable_lba:
        raise ValueError("partition LBAs exceed usable GPT range")

    table = bytearray(GPT_ENTRIES_COUNT * GPT_ENTRY_SIZE)
    e1 = build_gpt_entry(GUID_EFI_SYSTEM, esp_guid, esp_first_lba, esp_last_lba, "EFI System")
    e2 = build_gpt_entry(GUID_BASIC_DATA, os_guid, os_first_lba, os_last_lba, "Windows")
    table[0:128] = e1
    table[128:256] = e2
    entries_bytes = bytes(table)
    entries_crc = zlib.crc32(entries_bytes) & 0xFFFFFFFF

    mbr = build_protective_mbr(total_sectors)
    primary_hdr = build_gpt_header(
        disk_guid=disk_guid,
        my_lba=1,
        alt_lba=total_sectors - 1,
        first_usable_lba=first_usable_lba,
        last_usable_lba=last_usable_lba,
        entries_lba=2,
        entries_crc32=entries_crc,
    )
    backup_hdr = build_gpt_header(
        disk_guid=disk_guid,
        my_lba=total_sectors - 1,
        alt_lba=1,
        first_usable_lba=first_usable_lba,
        last_usable_lba=last_usable_lba,
        entries_lba=backup_entries_lba,
        entries_crc32=entries_crc,
    )
    return mbr, primary_hdr, entries_bytes, backup_hdr


def compute_regf_checksum(header: bytes) -> int:
    """Computes the Windows registry hive (`regf`) XOR header checksum over bytes `0x000..0x1FC`."""
    if len(header) < REGF_HEADER_SIZE or header[:4] != REGF_MAGIC:
        raise ValueError("not a valid Windows registry hive (missing 'regf' header)")
    xor_sum = 0
    for (dword,) in struct.iter_unpack("<I", header[:REGF_CHECKSUM_OFFSET]):
        xor_sum ^= dword
    if xor_sum == 0xFFFFFFFF:
        return 0xFFFFFFFE
    if xor_sum == 0x00000000:
        return 0x00000001
    return xor_sum


def patch_bcd_hive(
    bcd_bytes: bytes,
    guid_replacements: list[tuple[uuid.UUID, uuid.UUID]],
) -> tuple[bytes, int]:
    """Patches binary mixed-endian GPT GUIDs inside a Windows BCD registry hive and updates its
    `regf` XOR header checksum (plus matching Sequence1/Sequence2 so the hive stays clean).
    """
    if len(bcd_bytes) < REGF_HEADER_SIZE or bcd_bytes[:4] != REGF_MAGIC:
        raise ValueError("input is not a valid Windows BCD registry hive")
    buf = bytearray(bcd_bytes)
    total_hits = 0
    for old_guid, new_guid in guid_replacements:
        if old_guid == new_guid:
            continue
        old_le = old_guid.bytes_le
        new_le = new_guid.bytes_le
        pos = REGF_HEADER_SIZE
        while True:
            idx = buf.find(old_le, pos)
            if idx < 0:
                break
            buf[idx : idx + 16] = new_le
            total_hits += 1
            pos = idx + 16

    # Keep Sequence1 == Sequence2 (clean hive) and recompute the regf header XOR checksum.
    seq1 = struct.unpack_from("<I", buf, 4)[0]
    next_seq = (seq1 + 1) & 0xFFFFFFFF
    struct.pack_into("<II", buf, 4, next_seq, next_seq)
    checksum = compute_regf_checksum(bytes(buf[:REGF_HEADER_SIZE]))
    struct.pack_into("<I", buf, REGF_CHECKSUM_OFFSET, checksum)
    return bytes(buf), total_hits


def build_windows_shortcut_lnk(
    target_path: str,
    working_dir: str = "",
    arguments: str = "",
    description: str = "",
) -> bytes:
    """Builds a spec-compliant `[MS-SHLLINK]` `.lnk` file targeting an absolute Windows path.

    Includes `ShellLinkHeader`, `LinkInfo` (local fixed volume + ANSI/Unicode local base path),
    optional `StringData` (`Description`, `WorkingDir`, `Arguments`), and an
    `EnvironmentVariableDataBlock` (`0xA0000001`) so Windows Explorer resolves and launches the
    target directly on interactive user logon without needing a shell IDList.
    """
    if not target_path or len(target_path) > 259:
        raise ValueError("target_path must be 1..259 characters")

    # LinkFlags per [MS-SHLLINK] 2.1.1:
    flag_has_link_info = 0x00000002
    flag_has_name = 0x00000004
    flag_has_working_dir = 0x00000010
    flag_has_arguments = 0x00000020
    flag_is_unicode = 0x00000080
    flag_has_exp_string = 0x00000200

    flags = flag_has_link_info | flag_is_unicode | flag_has_exp_string
    if description:
        flags |= flag_has_name
    if working_dir:
        flags |= flag_has_working_dir
    if arguments:
        flags |= flag_has_arguments

    # ShellLinkHeader (76 bytes)
    clsid_shell_link = uuid.UUID("00021401-0000-0000-C000-000000000046").bytes_le
    header = bytearray(76)
    struct.pack_into("<I", header, 0, 0x0000004C)
    header[4:20] = clsid_shell_link
    struct.pack_into("<I", header, 20, flags)
    struct.pack_into("<I", header, 24, 0x00000020)  # FILE_ATTRIBUTE_ARCHIVE
    # Creation/Access/Write timestamps = 0, FileSize = 0, IconIndex = 0
    struct.pack_into("<I", header, 60, 1)  # SW_SHOWNORMAL

    # LinkInfo with Unicode offsets (header size = 0x24 = 36 bytes)
    vol_id = struct.pack("<IIII", 17, 3, 0, 16) + b"\x00"  # DRIVE_FIXED = 3, empty label
    local_ansi = target_path.encode("ascii") + b"\x00"
    common_ansi = b"\x00"
    local_utf16 = target_path.encode("utf-16le") + b"\x00\x00"
    common_utf16 = b"\x00\x00"

    link_info_hdr_size = 36
    vol_off = link_info_hdr_size
    local_ansi_off = vol_off + len(vol_id)
    common_ansi_off = local_ansi_off + len(local_ansi)
    local_utf16_off = common_ansi_off + len(common_ansi)
    common_utf16_off = local_utf16_off + len(local_utf16)
    link_info_size = common_utf16_off + len(common_utf16)

    link_info = (
        struct.pack(
            "<IIIIIIIII",
            link_info_size,
            link_info_hdr_size,
            0x00000001,  # VolumeIDAndLocalBasePath
            vol_off,
            local_ansi_off,
            0,  # CommonNetworkRelativeLinkOffset
            common_ansi_off,
            local_utf16_off,
            common_utf16_off,
        )
        + vol_id
        + local_ansi
        + common_ansi
        + local_utf16
        + common_utf16
    )

    # StringData (count-prefixed UTF-16LE strings in fixed MS-SHLLINK order)
    def encode_string_data(text: str) -> bytes:
        u16 = text.encode("utf-16le")
        return struct.pack("<H", len(u16) // 2) + u16

    string_data = bytearray()
    if description:
        string_data += encode_string_data(description)
    if working_dir:
        string_data += encode_string_data(working_dir)
    if arguments:
        string_data += encode_string_data(arguments)

    # ExtraData: EnvironmentVariableDataBlock (788 bytes) + TerminalBlock (4 zero bytes)
    env_ansi = target_path.encode("ascii")[:259].ljust(260, b"\x00")
    env_utf16 = target_path.encode("utf-16le")[:518].ljust(520, b"\x00")
    env_block = struct.pack("<II", 0x00000314, 0xA0000001) + env_ansi + env_utf16
    terminal = struct.pack("<I", 0)

    return bytes(header) + link_info + bytes(string_data) + env_block + terminal


def sparse_copy_range(
    src_path: Path,
    src_offset: int,
    byte_len: int,
    dst_fd: int,
    dst_offset: int,
    chunk_size: int = 4 * 1024 * 1024,
) -> tuple[int, int]:
    """Copies `byte_len` bytes strictly read-only from `src_path` into `dst_fd` at `dst_offset`,
    skipping all-zero chunks so the destination stays sparse.

    Returns `(bytes_written, bytes_skipped_zero)`.
    """
    src_fd = os.open(str(src_path), os.O_RDONLY)
    written = 0
    skipped = 0
    zero_full = b"\x00" * chunk_size
    try:
        remaining = byte_len
        cur_src = src_offset
        cur_dst = dst_offset
        while remaining > 0:
            want = min(chunk_size, remaining)
            chunk = os.pread(src_fd, want, cur_src)
            if not chunk:
                break
            is_zero = (
                (len(chunk) == chunk_size and chunk == zero_full)
                or (len(chunk) != chunk_size and chunk == b"\x00" * len(chunk))
            )
            if is_zero:
                skipped += len(chunk)
            else:
                os.pwrite(dst_fd, chunk, cur_dst)
                written += len(chunk)
            cur_src += len(chunk)
            cur_dst += len(chunk)
            remaining -= len(chunk)
    finally:
        os.close(src_fd)
    return written, skipped


def update_ntfs_hidden_sectors(dst_fd: int, part_offset: int, part_bytes: int, start_lba: int) -> bool:
    """Updates `HiddenSectors` in the disposable NTFS primary + backup boot sector if valid."""
    if start_lba > 0xFFFFFFFF or part_bytes < SECTOR_SIZE * 2:
        return False
    vbr = bytearray(os.pread(dst_fd, SECTOR_SIZE, part_offset))
    if len(vbr) != SECTOR_SIZE or vbr[3:11] != b"NTFS    " or vbr[510:512] != b"\x55\xAA":
        return False
    struct.pack_into("<I", vbr, 0x1C, start_lba)
    os.pwrite(dst_fd, bytes(vbr), part_offset)
    backup_off = part_offset + part_bytes - SECTOR_SIZE
    backup = bytearray(os.pread(dst_fd, SECTOR_SIZE, backup_off))
    if len(backup) == SECTOR_SIZE and backup[3:11] == b"NTFS    " and backup[510:512] == b"\x55\xAA":
        struct.pack_into("<I", backup, 0x1C, start_lba)
        os.pwrite(dst_fd, bytes(backup), backup_off)
    return True


def detect_esp_source(esp_path: Path) -> tuple[int, int, uuid.UUID | None, uuid.UUID | None]:
    """Returns `(fat_offset, fat_size, old_esp_disk_guid, old_esp_part_guid)` for either a GPT
    disk image containing an ESP partition or a raw FAT32 partition image.
    """
    total = get_path_byte_size(esp_path)
    fd = os.open(str(esp_path), os.O_RDONLY)
    try:
        lba1 = os.pread(fd, SECTOR_SIZE, SECTOR_SIZE)
    finally:
        os.close(fd)
    if lba1[:8] == b"EFI PART":
        gpt = read_gpt_info(esp_path)
        for p in gpt.partitions:
            if p.type_guid == GUID_EFI_SYSTEM:
                off = p.first_lba * SECTOR_SIZE
                sz = (p.last_lba - p.first_lba + 1) * SECTOR_SIZE
                return off, sz, gpt.disk_guid, p.part_guid
        raise ValueError(f"{esp_path} has a GPT header but no EFI System Partition")
    return 0, total, None, None


def run_cmd(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=check, text=True, capture_output=True)


def stage_image(args: argparse.Namespace) -> None:
    source_part = Path(args.source_part)
    esp_image = Path(args.esp_image)
    agent_exe = Path(args.agent_exe)
    output_path = Path(args.output)

    if not source_part.exists():
        raise FileNotFoundError(f"source partition not found: {source_part}")
    if not esp_image.is_file():
        raise FileNotFoundError(f"ESP image not found: {esp_image}")
    if not agent_exe.is_file():
        raise FileNotFoundError(f"cranos-win-agent.exe not found: {agent_exe}")

    old_os_disk_guid: uuid.UUID | None = (
        uuid.UUID(args.source_disk_guid) if args.source_disk_guid else None
    )
    old_os_part_guid: uuid.UUID | None = (
        uuid.UUID(args.source_part_guid) if args.source_part_guid else None
    )
    if args.source_gpt_dev:
        gpt_src = read_gpt_info(Path(args.source_gpt_dev))
        if old_os_disk_guid is None:
            old_os_disk_guid = gpt_src.disk_guid
        if old_os_part_guid is None:
            part_idx = args.source_part_index
            for p in gpt_src.partitions:
                if p.index == part_idx:
                    old_os_part_guid = p.part_guid
                    break
    if old_os_disk_guid is None or old_os_part_guid is None:
        raise ValueError(
            "source GPT disk and partition GUIDs are required "
            "(pass --source-gpt-dev + --source-part-index or --source-disk-guid + --source-part-guid)"
        )

    esp_off, esp_size, old_esp_disk_guid, old_esp_part_guid = detect_esp_source(esp_image)
    if args.source_esp_disk_guid:
        old_esp_disk_guid = uuid.UUID(args.source_esp_disk_guid)
    if args.source_esp_part_guid:
        old_esp_part_guid = uuid.UUID(args.source_esp_part_guid)

    os_size = get_path_byte_size(source_part)
    if os_size == 0 or os_size % SECTOR_SIZE != 0:
        raise ValueError(f"source partition byte size ({os_size}) must be a positive multiple of 512")
    esp_sectors = (esp_size + SECTOR_SIZE - 1) // SECTOR_SIZE
    os_sectors = os_size // SECTOR_SIZE

    esp_first_lba = ALIGN_SECTORS
    esp_last_lba = esp_first_lba + esp_sectors - 1
    os_first_lba = ((esp_last_lba + 1 + ALIGN_SECTORS - 1) // ALIGN_SECTORS) * ALIGN_SECTORS
    os_last_lba = os_first_lba + os_sectors - 1
    total_sectors = os_last_lba + 1 + GPT_ENTRIES_SECTORS + 1

    new_disk_guid = uuid.UUID(args.new_disk_guid) if args.new_disk_guid else uuid.uuid4()
    new_esp_guid = uuid.uuid4()
    # Preserve OS partition GUID by default so Windows MountedDevices (`C:`) stays valid unchanged.
    new_os_guid = uuid.UUID(args.new_os_part_guid) if args.new_os_part_guid else old_os_part_guid

    mbr, primary_hdr, entries_table, backup_hdr = build_gpt_structures(
        total_sectors=total_sectors,
        disk_guid=new_disk_guid,
        esp_guid=new_esp_guid,
        esp_first_lba=esp_first_lba,
        esp_last_lba=esp_last_lba,
        os_guid=new_os_guid,
        os_first_lba=os_first_lba,
        os_last_lba=os_last_lba,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f"{output_path.name}.tmp.{os.getpid()}")
    loop_dev: str | None = None
    esp_mnt: Path | None = None
    os_mnt: Path | None = None
    tmpdir = Path(tempfile.mkdtemp(prefix="cranos_win11_stage_"))

    try:
        print(
            f"[prepare-win11] creating sparse GPT image {tmp_path} "
            f"({total_sectors * SECTOR_SIZE / (1024**3):.2f} GiB virtual)"
        )
        dst_fd = os.open(str(tmp_path), os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o644)
        try:
            os.ftruncate(dst_fd, total_sectors * SECTOR_SIZE)
            os.pwrite(dst_fd, mbr, 0)
            os.pwrite(dst_fd, primary_hdr, SECTOR_SIZE)
            os.pwrite(dst_fd, entries_table, 2 * SECTOR_SIZE)
            os.pwrite(dst_fd, entries_table, (total_sectors - 1 - GPT_ENTRIES_SECTORS) * SECTOR_SIZE)
            os.pwrite(dst_fd, backup_hdr, (total_sectors - 1) * SECTOR_SIZE)

            w_esp, s_esp = sparse_copy_range(
                esp_image, esp_off, esp_size, dst_fd, esp_first_lba * SECTOR_SIZE
            )
            print(
                f"[prepare-win11] copied ESP ({w_esp / (1024**2):.1f} MiB data, "
                f"{s_esp / (1024**2):.1f} MiB sparse zeros)"
            )

            w_os, s_os = sparse_copy_range(
                source_part, 0, os_size, dst_fd, os_first_lba * SECTOR_SIZE
            )
            print(
                f"[prepare-win11] copied OS partition read-only ({w_os / (1024**3):.2f} GiB data, "
                f"{s_os / (1024**3):.2f} GiB sparse zeros)"
            )
            if update_ntfs_hidden_sectors(dst_fd, os_first_lba * SECTOR_SIZE, os_size, os_first_lba):
                print(f"[prepare-win11] synced NTFS HiddenSectors={os_first_lba}")
            os.fsync(dst_fd)
        finally:
            os.close(dst_fd)

        # Attach disposable image via loop device to patch BCD and install windowless agent autostart.
        res = run_cmd(["losetup", "--find", "--show", "--partscan", str(tmp_path)])
        loop_dev = res.stdout.strip()
        p1 = f"{loop_dev}p1"
        p2 = f"{loop_dev}p2"

        esp_mnt = tmpdir / "esp"
        os_mnt = tmpdir / "os"
        esp_mnt.mkdir()
        os_mnt.mkdir()

        run_cmd(["mount", "-t", "vfat", p1, str(esp_mnt)])
        bcd_path = esp_mnt / "EFI" / "Microsoft" / "Boot" / "BCD"
        if not bcd_path.is_file():
            raise FileNotFoundError(f"BCD hive not found inside ESP at {bcd_path}")
        replacements: list[tuple[uuid.UUID, uuid.UUID]] = [
            (old_os_disk_guid, new_disk_guid),
            (old_os_part_guid, new_os_guid),
        ]
        if old_esp_disk_guid is not None:
            replacements.append((old_esp_disk_guid, new_disk_guid))
        if old_esp_part_guid is not None:
            replacements.append((old_esp_part_guid, new_esp_guid))
        patched_bcd, hits = patch_bcd_hive(bcd_path.read_bytes(), replacements)
        if hits == 0:
            raise RuntimeError(
                "BCD GUID patching matched 0 occurrences; refusing to emit an unbootable image"
            )
        bcd_path.write_bytes(patched_bcd)
        print(f"[prepare-win11] patched BCD hive ({hits} GUID occurrences updated, regf checksum OK)")
        run_cmd(["umount", str(esp_mnt)])
        esp_mnt = None

        mount_res = run_cmd(["mount", "-t", "ntfs3", p2, str(os_mnt)], check=False)
        if mount_res.returncode != 0:
            print(
                f"[prepare-win11] standard ntfs3 mount returned {mount_res.returncode}; "
                "retrying disposable copy with ntfs3 force"
            )
            run_cmd(["mount", "-t", "ntfs3", "-o", "force", p2, str(os_mnt)])

        agent_dir = os_mnt / "ProgramData" / "CranOS"
        agent_dir.mkdir(parents=True, exist_ok=True)
        agent_dst = agent_dir / "cranos-win-agent.exe"
        shutil.copy2(agent_exe, agent_dst)

        startup_dir = (
            os_mnt
            / "ProgramData"
            / "Microsoft"
            / "Windows"
            / "Start Menu"
            / "Programs"
            / "Startup"
        )
        startup_dir.mkdir(parents=True, exist_ok=True)
        lnk_path = startup_dir / "CranOSWinAgent.lnk"
        lnk_bytes = build_windows_shortcut_lnk(
            target_path=r"C:\ProgramData\CranOS\cranos-win-agent.exe",
            working_dir=r"C:\ProgramData\CranOS",
            description="CranOS Windows Multi-Window Agent",
        )
        lnk_path.write_bytes(lnk_bytes)
        print(
            f"[prepare-win11] staged {agent_dst.name} ({agent_dst.stat().st_size} B) "
            f"+ Startup/{lnk_path.name} ({len(lnk_bytes)} B)"
        )

        run_cmd(["sync"])
        run_cmd(["umount", str(os_mnt)])
        os_mnt = None
        run_cmd(["losetup", "-d", loop_dev])
        loop_dev = None

        os.replace(tmp_path, output_path)
        st = output_path.stat()
        allocated_gib = (st.st_blocks * 512) / (1024**3)
        print(
            f"[prepare-win11] READY: {output_path} "
            f"(virtual {st.st_size / (1024**3):.2f} GiB, allocated {allocated_gib:.2f} GiB, "
            f"disk_guid={new_disk_guid}, os_part_guid={new_os_guid})"
        )
    finally:
        if os_mnt is not None:
            run_cmd(["umount", str(os_mnt)], check=False)
        if esp_mnt is not None:
            run_cmd(["umount", str(esp_mnt)], check=False)
        if loop_dev is not None:
            run_cmd(["losetup", "-d", loop_dev], check=False)
        if tmp_path.exists():
            tmp_path.unlink()
        shutil.rmtree(tmpdir, ignore_errors=True)


def run_self_test() -> None:
    """Exercises GPT layout/CRC, regf BCD GUID patching, MS-SHLLINK `.lnk`, and sparse copy."""
    with tempfile.TemporaryDirectory(prefix="cranos_win11_selftest_") as td:
        root = Path(td)

        # 1. GPT structure & read-back round-trip
        disk_guid = uuid.UUID("11111111-2222-3333-4444-555555555555")
        esp_guid = uuid.UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
        os_guid = uuid.UUID("99999999-8888-7777-6666-555555555555")
        total_sectors = 8192
        mbr, primary_hdr, entries, backup_hdr = build_gpt_structures(
            total_sectors=total_sectors,
            disk_guid=disk_guid,
            esp_guid=esp_guid,
            esp_first_lba=2048,
            esp_last_lba=4095,
            os_guid=os_guid,
            os_first_lba=4096,
            os_last_lba=6143,
        )
        disk_img = root / "disk.img"
        fd = os.open(str(disk_img), os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o644)
        try:
            os.ftruncate(fd, total_sectors * SECTOR_SIZE)
            os.pwrite(fd, mbr, 0)
            os.pwrite(fd, primary_hdr, SECTOR_SIZE)
            os.pwrite(fd, entries, 2 * SECTOR_SIZE)
            os.pwrite(fd, entries, (total_sectors - 1 - GPT_ENTRIES_SECTORS) * SECTOR_SIZE)
            os.pwrite(fd, backup_hdr, (total_sectors - 1) * SECTOR_SIZE)
        finally:
            os.close(fd)

        parsed = read_gpt_info(disk_img)
        assert parsed.disk_guid == disk_guid
        assert len(parsed.partitions) == 2
        assert parsed.partitions[0].type_guid == GUID_EFI_SYSTEM
        assert parsed.partitions[0].part_guid == esp_guid
        assert parsed.partitions[1].type_guid == GUID_BASIC_DATA
        assert parsed.partitions[1].part_guid == os_guid

        # 2. BCD registry hive GUID replacement + regf checksum verification
        old_disk = uuid.UUID("10203040-5060-7080-90a0-b0c0d0e0f001")
        new_disk = uuid.UUID("fedcba98-7654-3210-fedc-ba9876543210")
        hive = bytearray(REGF_HEADER_SIZE + 4096)
        hive[0:4] = REGF_MAGIC
        struct.pack_into("<II", hive, 4, 7, 7)
        hive[REGF_HEADER_SIZE + 128 : REGF_HEADER_SIZE + 144] = old_disk.bytes_le
        hive[REGF_HEADER_SIZE + 512 : REGF_HEADER_SIZE + 528] = old_disk.bytes_le
        struct.pack_into("<I", hive, REGF_CHECKSUM_OFFSET, compute_regf_checksum(bytes(hive[:4096])))

        patched, hits = patch_bcd_hive(bytes(hive), [(old_disk, new_disk)])
        assert hits == 2
        assert old_disk.bytes_le not in patched
        assert patched.count(new_disk.bytes_le) == 2
        assert struct.unpack_from("<II", patched, 4) == (8, 8)
        stored_crc = struct.unpack_from("<I", patched, REGF_CHECKSUM_OFFSET)[0]
        assert stored_crc == compute_regf_checksum(patched[:REGF_HEADER_SIZE])

        # 3. MS-SHLLINK `.lnk` binary structure validation
        target = r"C:\ProgramData\CranOS\cranos-win-agent.exe"
        lnk = build_windows_shortcut_lnk(
            target_path=target,
            working_dir=r"C:\ProgramData\CranOS",
            description="CranOS Agent",
        )
        assert struct.unpack_from("<I", lnk, 0)[0] == 0x4C
        assert lnk[4:20] == uuid.UUID("00021401-0000-0000-C000-000000000046").bytes_le
        assert target.encode("ascii") in lnk
        assert target.encode("utf-16le") in lnk
        assert struct.pack("<II", 0x00000314, 0xA0000001) in lnk
        assert lnk.endswith(b"\x00\x00\x00\x00")

        # 4. Sparse read-only range copy + NTFS HiddenSectors update
        src_part = root / "src.ntfs"
        part_len = 3 * 1024 * 1024
        vbr = bytearray(SECTOR_SIZE)
        vbr[3:11] = b"NTFS    "
        vbr[510:512] = b"\x55\xAA"
        with open(src_part, "wb") as f:
            f.write(vbr)
            f.seek(part_len - SECTOR_SIZE)
            f.write(vbr)
        out_img = root / "out.img"
        ofd = os.open(str(out_img), os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o644)
        try:
            os.ftruncate(ofd, part_len + 1024 * 1024)
            w, s = sparse_copy_range(src_part, 0, part_len, ofd, 1024 * 1024, chunk_size=1024 * 1024)
            assert w == 2 * 1024 * 1024 and s == 1024 * 1024
            assert update_ntfs_hidden_sectors(ofd, 1024 * 1024, part_len, 2048)
            patched_vbr = os.pread(ofd, SECTOR_SIZE, 1024 * 1024)
            assert struct.unpack_from("<I", patched_vbr, 0x1C)[0] == 2048
            patched_bak = os.pread(ofd, SECTOR_SIZE, 1024 * 1024 + part_len - SECTOR_SIZE)
            assert struct.unpack_from("<I", patched_bak, 0x1C)[0] == 2048
        finally:
            os.close(ofd)

    print("prepare_managed_win11_image.py self-test OK")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare a disposable single-disk GPT managed Windows 11 image for CranOS."
    )
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit self-tests.")
    parser.add_argument("--source-part", help="Read-only source Windows NTFS partition or image.")
    parser.add_argument(
        "--source-gpt-dev",
        help="Read-only parent GPT disk of --source-part (to auto-read Disk & Partition GUIDs).",
    )
    parser.add_argument(
        "--source-part-index",
        type=int,
        default=1,
        help="1-based GPT partition number of --source-part inside --source-gpt-dev.",
    )
    parser.add_argument("--source-disk-guid", help="Override source GPT Disk GUID.")
    parser.add_argument("--source-part-guid", help="Override source Windows OS Partition GUID.")
    parser.add_argument("--source-esp-disk-guid", help="Override source ESP GPT Disk GUID.")
    parser.add_argument("--source-esp-part-guid", help="Override source ESP Partition GUID.")
    parser.add_argument("--new-disk-guid", help="Optional explicit Disk GUID for output GPT image.")
    parser.add_argument("--new-os-part-guid", help="Optional explicit OS Partition GUID for output.")
    parser.add_argument("--esp-image", help="Source FAT32 ESP image or GPT disk containing an ESP.")
    parser.add_argument("--agent-exe", help="Path to built windowless cranos-win-agent.exe.")
    parser.add_argument("--output", help="Destination path for disposable managed win11.img.")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    for req in ("source_part", "esp_image", "agent_exe", "output"):
        if not getattr(args, req):
            parser.error(f"--{req.replace('_', '-')} is required unless --self-test is given")

    stage_image(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
