#!/usr/bin/env python3
"""Integration test verifying CranOS fast UEFI boot into the Model Chooser,
kernel bare-metal PCIe NVMe + GPT + ext4 discovery of /cranos/model.gguf,
and interactive on-demand DMA streaming into the reclaimable Model Arena via key '1'."""

import json
import lzma
import os
import select
import shutil
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zlib

SECTOR = 512


def build_minimal_ntfs_partition() -> bytes:
    """Builds a minimal standards-compliant 1 MiB NTFS image for QEMU rescue testing.
    Contains $MFT (rec 0), $Volume='WINRESCUE' (rec 3), root dir (rec 5),
    resident file 'boot.ini' (rec 16), and non-resident file 'big.txt' (rec 17)."""
    clus = 4096
    mft_rec_sz = 1024
    img = bytearray(1024 * 1024)
    # 1. NTFS VBR
    img[0:3] = b"\xEB\x52\x90"
    img[3:11] = b"NTFS    "
    struct.pack_into("<H", img, 11, 512)      # bytes/sec
    img[13] = 8                               # secs/clus (4096B)
    struct.pack_into("<Q", img, 40, 2047)     # total sectors
    struct.pack_into("<Q", img, 48, 4)        # $MFT LCN = 4
    struct.pack_into("<Q", img, 56, 8)        # $MFTMirr LCN = 8
    img[64] = (-10) & 0xFF                    # 2^10 = 1024 B MFT records
    img[68] = (-12) & 0xFF                    # 2^12 = 4096 B index blocks
    img[510:512] = b"\x55\xAA"

    def make_attr_res(ty: int, payload: bytes, name: str = "") -> bytes:
        nb = name.encode("utf-16le")
        name_off = 24
        val_off = (name_off + len(nb) + 7) & ~7
        total = (val_off + len(payload) + 7) & ~7
        a = bytearray(total)
        struct.pack_into("<IIBBHHH", a, 0, ty, total, 0, len(name), name_off, 0, 0)
        struct.pack_into("<IH", a, 16, len(payload), val_off)
        a[name_off : name_off + len(nb)] = nb
        a[val_off : val_off + len(payload)] = payload
        return bytes(a)

    def make_attr_nonres(ty: int, runs: bytes, real_sz: int, clusters: int) -> bytes:
        run_off = 64
        total = (run_off + len(runs) + 7) & ~7
        a = bytearray(total)
        struct.pack_into("<IIBBHHH", a, 0, ty, total, 1, 0, 0, 0, 0)
        struct.pack_into("<QQH", a, 16, 0, max(0, clusters - 1), run_off)
        struct.pack_into("<QQQ", a, 40, clusters * clus, real_sz, real_sz)
        a[run_off : run_off + len(runs)] = runs
        return bytes(a)

    def write_mft_rec(rec_num: int, flags: int, attrs: list[bytes]) -> None:
        rec = bytearray(mft_rec_sz)
        rec[0:4] = b"FILE"
        usa_off = 48
        usa_cnt = 3  # 1 USN + 2x 512B sectors
        attr_off = 56
        struct.pack_into("<HH", rec, 4, usa_off, usa_cnt)
        struct.pack_into("<HH", rec, 20, attr_off, flags)
        pos = attr_off
        for a in attrs:
            rec[pos : pos + len(a)] = a
            pos += len(a)
        struct.pack_into("<I", rec, pos, 0xFFFF_FFFF)
        struct.pack_into("<II", rec, 24, pos + 4, mft_rec_sz)
        # Apply USA fixup values (USN = 0x0001)
        usn = 0x0001
        struct.pack_into("<H", rec, usa_off, usn)
        for s in (1, 2):
            se = s * 512 - 2
            rec[usa_off + s * 2 : usa_off + s * 2 + 2] = rec[se : se + 2]
            struct.pack_into("<H", rec, se, usn)
        off = 4 * clus + rec_num * mft_rec_sz
        img[off : off + mft_rec_sz] = rec

    # rec 0: $MFT (8 clusters starting at LCN 4 = 32 records)
    write_mft_rec(0, 0x01, [make_attr_nonres(0x80, bytes([0x11, 8, 4, 0]), 8 * clus, 8)])
    # rec 3: $Volume labeled WINRESCUE
    write_mft_rec(3, 0x01, [make_attr_res(0x60, "WINRESCUE".encode("utf-16le"))])

    # rec 16: resident file boot.ini
    boot_ini = b"[boot loader]\r\ntimeout=5\r\ndefault=multi(0)CranOS\r\n"
    write_mft_rec(16, 0x01, [make_attr_res(0x80, boot_ini)])

    # rec 17: non-resident file big.txt (2 clusters starting at LCN 20)
    big_data = (b"NTFS-NONRES-RESCUE-LINE-" * 250)[:5000]
    img[20 * clus : 20 * clus + len(big_data)] = big_data
    write_mft_rec(17, 0x01, [make_attr_nonres(0x80, bytes([0x11, 2, 20, 0]), len(big_data), 2)])

    # rec 5: root directory '.' with $INDEX_ROOT containing boot.ini (rec 16) + big.txt (rec 17)
    def make_idx_entry(mft_ref: int, name: str, size: int, is_dir: bool) -> bytes:
        nb = name.encode("utf-16le")
        fn = bytearray(66 + len(nb))
        struct.pack_into("<Q", fn, 0, 5)  # parent ref
        struct.pack_into("<Q", fn, 48, size)
        struct.pack_into("<I", fn, 56, 0x1000_0000 if is_dir else 0x20)
        fn[64] = len(name)
        fn[65] = 3  # Win32+DOS
        fn[66 : 66 + len(nb)] = nb
        elen = (16 + len(fn) + 7) & ~7
        e = bytearray(elen)
        struct.pack_into("<QHHI", e, 0, mft_ref, elen, len(fn), 0)
        e[16 : 16 + len(fn)] = fn
        return bytes(e)

    entries_blob = (
        make_idx_entry(16, "boot.ini", len(boot_ini), False)
        + make_idx_entry(17, "big.txt", len(big_data), False)
        + struct.pack("<QHHI", 0, 16, 0, 2)  # INDEX_ENTRY_END
    )
    idx_root_hdr = struct.pack("<IIII", 0x30, 1, 4096, 1)
    idx_node_hdr = struct.pack("<IIII", 16, 16 + len(entries_blob), 16 + len(entries_blob), 0)
    write_mft_rec(5, 0x03, [make_attr_res(0x90, idx_root_hdr + idx_node_hdr + entries_blob, "$I30")])
    return bytes(img)


def build_gpt_ext4_disk(model_path: str, out_disk: str, stage_root: str, *, kernel=None, others=None) -> None:
    """`others` maps a path on the volume to one more file for it."""
    if os.path.exists(stage_root):
        shutil.rmtree(stage_root)
    os.makedirs(os.path.join(stage_root, "cranos"))
    os.makedirs(os.path.join(stage_root, "home", "s", "Downloads"))
    # Regression guard: multi-byte UTF-8 filenames whose len-5 falls mid-codepoint must never panic ext4 scan.
    for utf8_name in (
        "Запросы для шедулера на АндройдТВ обновление.sql",
        "Нефариус.mp4",
        "Без названия.mov",
    ):
        with open(os.path.join(stage_root, "home", "s", utf8_name), "wb") as uf:
            uf.write(b"utf8-test")
        with open(os.path.join(stage_root, "home", "s", "Downloads", utf8_name), "wb") as uf:
            uf.write(b"utf8-test")
    if kernel is not None:
        os.makedirs(os.path.join(stage_root, "boot"))
        shutil.copyfile(kernel, os.path.join(stage_root, "boot", "vmlinuz-linux-lts"))
    dst_model = os.path.join(stage_root, "cranos", os.path.basename(model_path))
    try:
        os.link(model_path, dst_model)
    except OSError:
        shutil.copyfile(model_path, dst_model)

    more_mb = 0
    for path, source in (others or {}).items():
        target = os.path.join(stage_root, path)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(source, target)
        more_mb += os.path.getsize(source) // (1024 * 1024)

    part_img = out_disk + ".part"
    for p in (part_img, out_disk):
        if os.path.exists(p):
            os.remove(p)

    file_mb = os.path.getsize(model_path) // (1024 * 1024)
    overhead_mb = max(128, (file_mb // 12) + 128)
    model_mb = file_mb + overhead_mb + more_mb
    subprocess.check_call(["truncate", "-s", f"{model_mb}M", part_img])
    subprocess.check_call(["mkfs.ext4", "-q", "-F", "-m", "0", "-d", stage_root, part_img])

    ntfs_blob = build_minimal_ntfs_partition()
    ntfs_sectors = len(ntfs_blob) // SECTOR

    part_sectors = (model_mb * 1024 * 1024) // SECTOR
    start_lba = 2048
    end_lba = start_lba + part_sectors - 1
    ntfs_start_lba = end_lba + 1
    ntfs_end_lba = ntfs_start_lba + ntfs_sectors - 1
    total_lbas = ntfs_end_lba + 2048

    mbr = bytearray(SECTOR)
    mbr[446:462] = struct.pack(
        "<BBBBBBBBII", 0, 0, 2, 0, 0xEE, 0xFF, 0xFF, 0xFF, 1, min(0xFFFF_FFFF, total_lbas - 1)
    )
    mbr[510:512] = b"\x55\xAA"

    linux_guid = uuid.UUID("0FC63DAF-8483-4772-8E79-3D69D8477DE4").bytes_le
    ms_basic_guid = uuid.UUID("EBD0A0A2-B9E5-4433-87C0-68B6B72699C7").bytes_le
    part_guid = uuid.uuid5(uuid.NAMESPACE_DNS, "cranos.ext4.test").bytes_le
    ntfs_part_guid = uuid.uuid5(uuid.NAMESPACE_DNS, "cranos.ntfs.test").bytes_le
    disk_guid = uuid.uuid5(uuid.NAMESPACE_DNS, "cranos.ext4.disk").bytes_le
    entries = bytearray(128 * 128)
    entries[0:128] = (
        linux_guid
        + part_guid
        + struct.pack("<QQQ", start_lba, end_lba, 0)
        + "data".encode("utf-16le").ljust(72, b"\x00")
    )
    entries[128:256] = (
        ms_basic_guid
        + ntfs_part_guid
        + struct.pack("<QQQ", ntfs_start_lba, ntfs_end_lba, 0)
        + "winrescue".encode("utf-16le").ljust(72, b"\x00")
    )
    ecrc = zlib.crc32(entries) & 0xFFFFFFFF

    def gpt_hdr(my_lba: int, alt_lba: int, e_lba: int) -> bytes:
        h = bytearray(SECTOR)
        struct.pack_into(
            "<8sIIIIQQQQ16sQIII",
            h,
            0,
            b"EFI PART",
            0x10000,
            92,
            0,
            0,
            my_lba,
            alt_lba,
            34,
            total_lbas - 34,
            disk_guid,
            e_lba,
            128,
            128,
            ecrc,
        )
        struct.pack_into("<I", h, 16, zlib.crc32(h[:92]) & 0xFFFFFFFF)
        return bytes(h)

    with open(out_disk, "wb") as f:
        f.truncate(total_lbas * SECTOR)
        f.seek(0)
        f.write(mbr)
        f.seek(512)
        f.write(gpt_hdr(1, total_lbas - 1, 2))
        f.seek(1024)
        f.write(entries)
        f.seek((total_lbas - 33) * SECTOR)
        f.write(entries)
        f.seek((total_lbas - 1) * SECTOR)
        f.write(gpt_hdr(total_lbas - 1, 1, total_lbas - 33))
        f.seek(start_lba * SECTOR)
        with open(part_img, "rb") as src:
            shutil.copyfileobj(src, f, 8 * 1024 * 1024)
        f.seek(ntfs_start_lba * SECTOR)
        f.write(ntfs_blob)

    os.remove(part_img)
    shutil.rmtree(stage_root)


def compress_zstd(data: bytes) -> bytes:
    try:
        from compression import zstd  # Python 3.14+ stdlib
        return zstd.compress(data)
    except ImportError:
        return subprocess.check_output(["zstd", "-q", "-c"], input=data)


def build_test_zim() -> bytes:
    """Builds a standards-compliant OpenZIM v6.0 archive with uncompressed (comp=1),
    XZ/LZMA2 (comp=4), and Zstd (comp=5) clusters plus a redirect entry."""
    mimes = [b"text/html", b"text/plain"]
    mime_blob = b"\x00".join(mimes) + b"\x00\x00"

    def pack_cluster(blobs: list[bytes], comp: int) -> bytes:
        offs = []
        pos = (len(blobs) + 1) * 4
        for b in blobs:
            offs.append(pos)
            pos += len(b)
        offs.append(pos)
        payload = struct.pack(f"<{len(offs)}I", *offs) + b"".join(blobs)
        if comp == 1:
            return bytes([1]) + payload
        if comp == 4:
            return bytes([4]) + lzma.compress(payload)
        if comp == 5:
            return bytes([5]) + compress_zstd(payload)
        raise ValueError(comp)

    c_meta = pack_cluster([b"2026-12-07", b"eng", b"Test Offline Wiki"], 1)
    c_xz = pack_cluster([b"<h1>Arch Linux</h1><p>XZ LZMA2 decompression works cleanly.</p>"], 4)
    c_zstd = pack_cluster([b"<h1>Rust OS</h1><p>Bare-metal Zstd article inside SATA ZIM.</p>"], 5)
    clusters = [c_meta, c_xz, c_zstd]

    # Entries sorted by (namespace, url):
    # 0: A/Arch_Linux -> cluster 1, blob 0 (XZ)
    # 1: A/CranOS     -> redirect -> 2 (A/Rust_OS)
    # 2: A/Rust_OS    -> cluster 2, blob 0 (Zstd)
    # 3: M/Date       -> cluster 0, blob 0 (raw)
    # 4: M/Language   -> cluster 0, blob 1 (raw)
    # 5: M/Title      -> cluster 0, blob 2 (raw)
    specs = [
        ("content", 0, b"A", b"Arch_Linux", b"Arch Linux", 1, 0),
        ("redirect", 0xFFFF, b"A", b"CranOS", b"CranOS", 2, 0),
        ("content", 0, b"A", b"Rust_OS", b"Rust OS", 2, 0),
        ("content", 1, b"M", b"Date", b"", 0, 0),
        ("content", 1, b"M", b"Language", b"", 0, 1),
        ("content", 1, b"M", b"Title", b"", 0, 2),
    ]
    dir_blobs = []
    for sp in specs:
        if sp[0] == "redirect":
            _, mime, ns, url, title, target, _ = sp
            dir_blobs.append(struct.pack("<HBcII", mime, 0, ns, 0, target) + url + b"\x00" + title + b"\x00")
        else:
            _, mime, ns, url, title, ci, bi = sp
            dir_blobs.append(struct.pack("<HBcIII", mime, 0, ns, 0, ci, bi) + url + b"\x00" + title + b"\x00")

    n_art = len(specs)
    n_clus = len(clusters)
    mime_pos = 80
    url_ptr_pos = mime_pos + len(mime_blob)
    title_ptr_pos = url_ptr_pos + n_art * 8
    dir_start = title_ptr_pos + n_art * 4
    url_ptrs = []
    cur = dir_start
    for db in dir_blobs:
        url_ptrs.append(cur)
        cur += len(db)
    clus_ptr_pos = cur
    clus_start = clus_ptr_pos + n_clus * 8
    clus_ptrs = []
    cur = clus_start
    for cb in clusters:
        clus_ptrs.append(cur)
        cur += len(cb)
    checksum_pos = cur

    hdr = struct.pack(
        "<IHH16sIIQQQQIIQ",
        0x044D495A, 6, 0,
        uuid.uuid5(uuid.NAMESPACE_DNS, "cranos.test.zim").bytes,
        n_art, n_clus,
        url_ptr_pos, title_ptr_pos, clus_ptr_pos, mime_pos,
        2, 0xFFFFFFFF, checksum_pos,
    )
    assert len(hdr) == 80
    return (
        hdr
        + mime_blob
        + struct.pack(f"<{n_art}Q", *url_ptrs)
        + struct.pack(f"<{n_art}I", *range(n_art))
        + b"".join(dir_blobs)
        + struct.pack(f"<{n_clus}Q", *clus_ptrs)
        + b"".join(clusters)
        + b"\x00" * 16
    )


def build_sata_kiwix_disk(out_disk: str, stage_root: str) -> None:
    """Creates a 16 MiB GPT + ext4 SATA disk containing /kiwix/test_wiki_en_all_2026-12.zim."""
    if os.path.exists(stage_root):
        shutil.rmtree(stage_root)
    os.makedirs(os.path.join(stage_root, "kiwix"), exist_ok=True)
    with open(os.path.join(stage_root, "kiwix", "test_wiki_en_all_2026-12.zim"), "wb") as zf:
        zf.write(build_test_zim())

    part_img = out_disk + ".part"
    for p in (part_img, out_disk):
        if os.path.exists(p):
            os.remove(p)
    part_mb = 12
    subprocess.check_call(["truncate", "-s", f"{part_mb}M", part_img])
    subprocess.check_call(["mkfs.ext4", "-q", "-F", "-m", "0", "-L", "KIWIXTEST", "-d", stage_root, part_img])

    part_sectors = (part_mb * 1024 * 1024) // SECTOR
    start_lba = 2048
    end_lba = start_lba + part_sectors - 1
    total_lbas = end_lba + 2048

    mbr = bytearray(SECTOR)
    mbr[446:462] = struct.pack("<BBBBBBBBII", 0, 0, 2, 0, 0xEE, 0xFF, 0xFF, 0xFF, 1, total_lbas - 1)
    mbr[510:512] = b"\x55\xAA"
    linux_guid = uuid.UUID("0FC63DAF-8483-4772-8E79-3D69D8477DE4").bytes_le
    part_guid = uuid.uuid5(uuid.NAMESPACE_DNS, "cranos.sata.kiwix.part").bytes_le
    disk_guid = uuid.uuid5(uuid.NAMESPACE_DNS, "cranos.sata.kiwix.disk").bytes_le
    entries = bytearray(128 * 128)
    entries[0:128] = (
        linux_guid + part_guid + struct.pack("<QQQ", start_lba, end_lba, 0)
        + "kiwix".encode("utf-16le").ljust(72, b"\x00")
    )
    ecrc = zlib.crc32(entries) & 0xFFFFFFFF

    def gpt_hdr(my_lba: int, alt_lba: int, e_lba: int) -> bytes:
        h = bytearray(SECTOR)
        struct.pack_into(
            "<8sIIIIQQQQ16sQIII", h, 0, b"EFI PART", 0x10000, 92, 0, 0,
            my_lba, alt_lba, 34, total_lbas - 34, disk_guid, e_lba, 128, 128, ecrc,
        )
        struct.pack_into("<I", h, 16, zlib.crc32(h[:92]) & 0xFFFFFFFF)
        return bytes(h)

    with open(out_disk, "wb") as f:
        f.truncate(total_lbas * SECTOR)
        f.seek(0); f.write(mbr)
        f.seek(512); f.write(gpt_hdr(1, total_lbas - 1, 2))
        f.seek(1024); f.write(entries)
        f.seek((total_lbas - 33) * SECTOR); f.write(entries)
        f.seek((total_lbas - 1) * SECTOR); f.write(gpt_hdr(total_lbas - 1, 1, total_lbas - 33))
        f.seek(start_lba * SECTOR)
        with open(part_img, "rb") as src:
            shutil.copyfileobj(src, f, 4 * 1024 * 1024)
    os.remove(part_img)
    shutil.rmtree(stage_root)


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    efi_bin = os.path.join(root, "dist", "cranos.efi")
    model_path = sys.argv[1] if len(sys.argv) > 1 else "/media/data/cranos/Qwen3-0.6B-Q8_0.gguf"
    file_mb = os.path.getsize(model_path) // (1024 * 1024)
    work_dir = os.environ.get(
        "CRANOS_TEST_WORKDIR",
        os.path.dirname(model_path) if file_mb > 4096 else os.path.join(root, "dist"),
    )
    esp_img = os.path.join(work_dir, "test-esp-only.img")
    ext4_disk = os.path.join(work_dir, "test-ext4-disk.img")
    sata_disk = os.path.join(work_dir, "test-sata-kiwix.img")
    ovmf_vars = os.path.join(work_dir, "OVMF_VARS_ext4.fd")
    stage_root = os.path.join(os.path.dirname(model_path), ".cranos-ext4-stage")
    sata_stage = os.path.join(work_dir, ".cranos-sata-stage")

    subprocess.check_call(["python3", os.path.join(root, "scripts", "make_usb_image.py"), efi_bin, esp_img, "--self-test"])
    build_gpt_ext4_disk(model_path, ext4_disk, stage_root)
    build_sata_kiwix_disk(sata_disk, sata_stage)

    ram_mb = int(os.environ.get("CRANOS_QEMU_RAM", str(max(4096, file_mb + 4096))))
    timeout_s = int(os.environ.get("CRANOS_QEMU_TIMEOUT", str(max(25, 25 + file_mb // 200))))

    shutil.copyfile("/usr/share/edk2/x64/OVMF_VARS.4m.fd", ovmf_vars)
    cmd = [
        "qemu-system-x86_64", "-machine", "q35", "-enable-kvm", "-cpu", "host",
        "-smp", "6", "-m", str(ram_mb),
        "-drive", "if=pflash,format=raw,readonly=on,file=/usr/share/edk2/x64/OVMF_CODE.4m.fd",
        "-drive", f"if=pflash,format=raw,file={ovmf_vars}",
        "-drive", f"id=esp,if=none,format=raw,file={esp_img}",
        "-device", "nvme,drive=esp,serial=ESP001",
        "-drive", f"id=ext4d,if=none,format=raw,file={ext4_disk}",
        "-device", "nvme,drive=ext4d,serial=DATA01",
        "-drive", f"id=satad,if=none,format=raw,file={sata_disk}",
        "-device", "ide-hd,drive=satad,bus=ide.0,serial=SATA01",
        "-audiodev", "none,id=snd0",
        "-device", "intel-hda",
        "-device", "hda-duplex,audiodev=snd0",
        "-netdev", "user,id=net0,hostfwd=tcp:127.0.0.1:18080-:8080,hostfwd=tcp:127.0.0.1:15900-:5900",
        "-device", "e1000,netdev=net0",
        "-vga", "std", "-display", "none", "-serial", "stdio", "-no-reboot",
    ]

    output = []
    sent_key = False
    saw_loaded = False
    network_ready = False
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.monotonic() + timeout_s
        buf = b""
        while time.monotonic() < deadline:
            rlist, _, _ = select.select([proc.stdout], [], [], 0.25)
            if rlist:
                chunk = os.read(proc.stdout.fileno(), 4096)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line_b, buf = buf.split(b"\n", 1)
                    line = line_b.decode("utf-8", errors="replace")
                    output.append(line)
                    print(line, flush=True)
                    if "[CRANOS_READY]" in line and not sent_key:
                        sent_key = True
                        assert proc.stdin is not None
                        proc.stdin.write(b"1")
                        proc.stdin.flush()
                    if "[MODEL_LOADED]" in line:
                        saw_loaded = True
                    if line.startswith("[net] ") and "IP=10.0.2.15" in line:
                        network_ready = True
                # A small model can finish loading before the DHCP reply.
                if saw_loaded and network_ready:
                    break
            elif proc.poll() is not None:
                break

        full = "\n".join(output)
        assert saw_loaded and network_ready, (saw_loaded, network_ready, full[-1200:])
        # Live TCP/IP HTTP + KVM + VNC RFB 3.8 verification against CranOS!
        http_health = urllib.request.urlopen("http://127.0.0.1:18080/health", timeout=4).read().decode("utf-8", errors="replace")
        http_sys = urllib.request.urlopen("http://127.0.0.1:18080/sys", timeout=4).read().decode("utf-8", errors="replace")
        http_kvm = urllib.request.urlopen("http://127.0.0.1:18080/kvm", timeout=4).read().decode("utf-8", errors="replace")
        http_logs = urllib.request.urlopen("http://127.0.0.1:18080/logs", timeout=4).read().decode("utf-8", errors="replace")
        t_bmp0 = time.monotonic()
        http_bmp = urllib.request.urlopen("http://127.0.0.1:18080/screen.bmp?scale=2", timeout=10).read()
        t_bmp_ms = int((time.monotonic() - t_bmp0) * 1000)
        inp_req = urllib.request.Request(
            "http://127.0.0.1:18080/input",
            data=b'{"type":"mouse","x":400,"y":300,"action":"move"}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        http_inp = urllib.request.urlopen(inp_req, timeout=4).read().decode("utf-8", errors="replace")
        chat_req = urllib.request.Request(
            "http://127.0.0.1:18080/v1/chat/completions",
            data=b'{"messages":[{"role":"user","content":"Reply with one word: READY"}],"max_tokens":16}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        http_chat = urllib.request.urlopen(chat_req, timeout=15).read().decode("utf-8", errors="replace")

        # Verify live RFB 3.8 VNC handshake + FramebufferUpdate rectangle + PointerEvent on port 5900!
        def recv_exact(sock: socket.socket, n: int) -> bytes:
            data = bytearray()
            while len(data) < n:
                chunk = sock.recv(n - len(data))
                if not chunk:
                    raise RuntimeError(f"VNC EOF after {len(data)}/{n} bytes")
                data.extend(chunk)
            return bytes(data)

        vnc = socket.create_connection(("127.0.0.1", 15900), timeout=8)
        try:
            ver = recv_exact(vnc, 12)
            assert ver == b"RFB 003.008\n", f"unexpected VNC version: {ver!r}"
            vnc.sendall(b"RFB 003.008\n")
            sec_hdr = recv_exact(vnc, 2)
            assert sec_hdr == b"\x01\x01", f"unexpected VNC security types: {sec_hdr!r}"
            vnc.sendall(b"\x01")
            sec_res = struct.unpack(">I", recv_exact(vnc, 4))[0]
            assert sec_res == 0, f"VNC security failed: {sec_res}"
            vnc.sendall(b"\x01")  # ClientInit (shared=1)
            srv_init = recv_exact(vnc, 24)
            vw, vh = struct.unpack(">HH", srv_init[:4])
            name_len = struct.unpack(">I", srv_init[20:24])[0]
            vnc_name = recv_exact(vnc, name_len).decode("utf-8", errors="replace")
            # Request a 128x128 non-incremental Raw rectangle at (0, 0)
            vnc.sendall(struct.pack(">BBHHHH", 3, 0, 0, 0, 128, 128))
            fbu_hdr = recv_exact(vnc, 4)
            assert fbu_hdr[0] == 0, f"expected FramebufferUpdate (0), got {fbu_hdr!r}"
            rect_cnt = struct.unpack(">H", fbu_hdr[2:4])[0]
            assert rect_cnt >= 1
            total_px_bytes = 0
            nonzero_px = False
            for _ in range(rect_cnt):
                rh = recv_exact(vnc, 12)
                rx, ry, rw, rh_h, enc = struct.unpack(">HHHHi", rh)
                assert enc == 0, f"expected Raw encoding 0, got {enc}"
                pix = recv_exact(vnc, rw * rh_h * 4)
                total_px_bytes += len(pix)
                if any(pix):
                    nonzero_px = True
            # Inject PointerEvent + KeyEvent over VNC
            vnc.sendall(struct.pack(">BBHH", 5, 0, 640, 360))
            print(f"[vnc-verify] RFB 3.8 '{vnc_name}' {vw}x{vh} rects={rect_cnt} bytes={total_px_bytes} nonzero={nonzero_px}", flush=True)
            assert vw == 1920 and vh == 1080 and total_px_bytes == 128 * 128 * 4 and nonzero_px
        finally:
            vnc.close()

        print(f"[http-verify] /health -> {http_health.strip()}", flush=True)
        print(f"[http-verify] /screen.bmp?scale=2 -> {len(http_bmp)} bytes in {t_bmp_ms}ms", flush=True)
        print(f"[http-verify] /v1/chat/completions -> {http_chat.strip()}", flush=True)
        assert '"os":"CranOS v0.22"' in http_health and '"ip":"10.0.2.15"' in http_health and '"sandbox":true' in http_health and '"sata_disks":1' in http_health and '"zim_archives":1' in http_health, f"unexpected /health response: {http_health}"
        assert "NVMe SMART & Storage Audit" in http_sys and "SMART:" in http_sys and "Ring-3 W^X" in http_sys, f"unexpected /sys response: {http_sys}"
        assert "CranOS KVM" in http_kvm, "unexpected /kvm HTML response"
        assert "[MODEL_LOADED]" in http_logs and "[net] Ready Intel e1000" in http_logs, "unexpected /logs response"
        assert http_bmp[:2] == b"BM" and len(http_bmp) == 54 + 960 * 540 * 3 and any(http_bmp[54:4096]), f"unexpected /screen.bmp len={len(http_bmp)}"
        assert '"ok":true' in http_inp, f"unexpected /input response: {http_inp}"
        chat_obj = json.loads(http_chat)
        assert chat_obj["object"] == "chat.completion" and chat_obj["choices"] and chat_obj["usage"]["prompt_tokens"] > 0, f"unexpected /v1/chat/completions response: {http_chat}"

        # CranOS v0.16 Rescue, Forensics, Ring-3 W^X Sandbox, NTFS, SATA AHCI, Kiwix ZIM, Agent Tool, PCAP, Raw Disk, ext4 Range & FAT32 ESP Rescue checks
        http_triage = urllib.request.urlopen("http://127.0.0.1:18080/triage", timeout=8).read().decode("utf-8", errors="replace")
        assert "CranOS v0.22 Autonomous Bare-Metal Triage" in http_triage, f"unexpected /triage: {http_triage[:300]}"
        assert "sata0:" in http_triage, f"missing SATA AHCI entry in /triage: {http_triage[:600]}"
        assert "Error Information Log" in http_triage and "PCIe Link Health" in http_triage and "SMBIOS" in http_triage, "missing forensics sections in /triage"

        http_bundle = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/bundle.json", timeout=8).read().decode("utf-8"))
        assert http_bundle["os"] == "CranOS v0.22" and len(http_bundle["models"]) >= 1, f"unexpected /bundle.json keys: {list(http_bundle.keys())}"

        http_boot = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/boot/entries", timeout=4).read().decode("utf-8"))
        assert "boot_current" in http_boot and isinstance(http_boot["entries"], list), f"unexpected /boot/entries: {http_boot}"

        http_tools = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/tools", timeout=4).read().decode("utf-8"))
        tool_names = {t["name"] for t in http_tools}
        assert {"triage", "esp_rescue", "nvme_smart", "hw_diag", "net_diag", "exec_sandbox"}.issubset(tool_names), f"missing tools: {tool_names}"

        def post_json(path: str, payload: dict, timeout: int = 10) -> tuple[int, str]:
            req = urllib.request.Request(
                f"http://127.0.0.1:18080{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return resp.status, resp.read().decode("utf-8", errors="replace")
            except urllib.error.HTTPError as e:
                return e.code, e.read().decode("utf-8", errors="replace")

        st, body = post_json("/tool", {"name": "nvme_smart", "action": "error_log"})
        assert st == 200 and "Error Information Log" in body, f"POST /tool nvme_smart failed: {st} {body}"

        st, body = post_json("/tool", {"name": "hw_diag", "memtest_mb": 16})
        assert st == 200 and "PASS (0 errors)" in body and "SMBIOS" in body, f"POST /tool hw_diag failed: {st} {body}"

        st, body = post_json("/tool", {"name": "net_diag", "action": "ping", "target": "10.0.2.2"})
        assert st == 200 and "/4 replies" in body and "0/4 replies" not in body, body

        st, body = post_json("/tool", {"name": "net_diag", "action": "wol", "target": "aa:bb:cc:dd:ee:ff"})
        assert st == 200 and "WoL magic packet sent" in body, f"POST /tool wol failed: {st} {body}"

        st, body = post_json("/tool", {"name": "net_diag", "action": "dhcp_audit", "ms": 600})
        assert st == 200 and "DHCP Audit" in body, f"POST /tool dhcp_audit failed: {st} {body}"

        st, body = post_json("/script", {"code": "return 6 * 7;"})
        assert st == 200 and '"return":"42"' in body, f"POST /script failed: {st} {body}"

        # Verify Ring-3 W^X+NX hardware sandbox + self-healing fault-to-patch loop + preemptive timeout!
        st_sb1, body_sb1 = post_json("/sandbox", {"code": "mov rax, rdi; add rax, rsi; mov [r8], rax; ret", "a0": 19, "a1": 23})
        sb1 = json.loads(body_sb1)
        assert st_sb1 == 200 and sb1["ok"] is True and sb1["ring"] == 3 and sb1["rax"] == 42 and sb1["scratch"][0]["value"] == 42, f"POST /sandbox valid failed: {body_sb1}"

        st_sb2, body_sb2 = post_json("/sandbox", {"code": "mov rax, 0x8000001010; mov [rax], rdi; ret", "a0": 0x90})
        sb2 = json.loads(body_sb2)
        assert st_sb2 == 200 and sb2["ok"] is False and sb2["fault"]["vector"] == 14 and "CODE_RX_WX" in sb2["fault"]["pf_reason"] and sb2["fault"]["code_offset"] == 10 and "W^X" in sb2["patch_hint"], f"POST /sandbox W^X trap failed: {body_sb2}"

        st_sb3, body_sb3 = post_json("/sandbox", {"code": "spin: pause; jmp spin", "timeout_ms": 20})
        sb3 = json.loads(body_sb3)
        assert st_sb3 == 200 and sb3["ok"] is False and sb3["fault"]["vector"] == 0x40 and "timeout" in sb3["patch_hint"].lower(), f"POST /sandbox timeout preemption failed: {body_sb3}"

        st_sb4, body_sb4 = post_json("/tool", {"name": "exec_sandbox", "code": "mov rax, rdi; imul rax, rsi; ret", "a0": 6, "a1": 7})
        sb4_inner = json.loads(json.loads(body_sb4)["result"])
        assert st_sb4 == 200 and sb4_inner["ok"] is True and sb4_inner["rax"] == 42, f"POST /tool exec_sandbox failed: {st_sb4} {body_sb4}"

        pcap = urllib.request.urlopen("http://127.0.0.1:18080/capture.pcap?ms=400", timeout=8).read()
        assert len(pcap) >= 24, f"pcap too short: {len(pcap)}"
        magic, vmaj, vmin, _, _, _, linktype = struct.unpack("<IHHiIII", pcap[:24])
        assert magic == 0xA1B2C3D4 and vmaj == 2 and vmin == 4 and linktype == 1, f"bad pcap header: {hex(magic)} {vmaj}.{vmin} lt={linktype}"

        fs_path = urllib.parse.quote("/home/s/Нефариус.mp4")
        with urllib.request.urlopen(f"http://127.0.0.1:18080/fs?path={fs_path}&offset=0&len=32", timeout=4) as r:
            fs_bytes = r.read()
            assert fs_bytes == b"utf8-test" and r.headers.get("X-File-Size") == "9", f"bad /fs: {fs_bytes!r} sz={r.headers.get('X-File-Size')}"

        raw_gpt = urllib.request.urlopen("http://127.0.0.1:18080/disk/raw?disk=1&lba=1&count=1", timeout=4).read()
        assert len(raw_gpt) == 512 and raw_gpt[:8] == b"EFI PART", f"bad /disk/raw GPT sector: {raw_gpt[:16]!r}"

        esp_list = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/esp/list?path=/EFI/BOOT", timeout=4).read().decode("utf-8"))
        assert any(e["name"].upper() == "BOOTX64.EFI" for e in esp_list["entries"]), f"missing BOOTX64.EFI in /esp/list: {esp_list}"

        # Safe FAT32 ESP rescue write + automatic .BAK backup verification on QEMU's disposable ESP image
        st_no, _ = post_json("/esp/write", {"path": "/EFI/RESCUE.CFG", "content": "nope", "confirm": False})
        assert st_no == 400, f"expected 400 without confirm:true, got {st_no}"
        st_w1, body_w1 = post_json("/esp/write", {"path": "/EFI/RESCUE.CFG", "content": "first-version\n", "confirm": True})
        assert st_w1 == 200 and '"ok":true' in body_w1, f"ESP write 1 failed: {st_w1} {body_w1}"
        rd1 = urllib.request.urlopen("http://127.0.0.1:18080/esp/read?path=/EFI/RESCUE.CFG", timeout=4).read()
        assert rd1 == b"first-version\n", f"ESP read 1 mismatch: {rd1!r}"
        st_w2, body_w2 = post_json("/esp/write", {"path": "/EFI/RESCUE.CFG", "content": "second-version-repaired\n", "confirm": True})
        assert st_w2 == 200 and "RESCUE.BAK" in body_w2, f"ESP write 2 backup missing: {st_w2} {body_w2}"
        rd2 = urllib.request.urlopen("http://127.0.0.1:18080/esp/read?path=/EFI/RESCUE.CFG", timeout=4).read()
        bak = urllib.request.urlopen("http://127.0.0.1:18080/esp/read?path=/EFI/RESCUE.BAK", timeout=4).read()
        assert rd2 == b"second-version-repaired\n" and bak == b"first-version\n", f"ESP read2/bak mismatch: {rd2!r} / {bak!r}"

        bench_bytes = urllib.request.urlopen("http://127.0.0.1:18080/bench.bin?mb=2", timeout=10).read()
        assert len(bench_bytes) == 2 * 1024 * 1024, f"unexpected /bench.bin len={len(bench_bytes)}"

        # Verify bare-metal read-only NTFS driver (resident + non-resident files + tool routing)
        ntfs_vols = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/ntfs/list?path=/ntfs", timeout=4).read().decode("utf-8"))
        assert any("WINRESCUE" in e["name"] for e in ntfs_vols["entries"]), f"missing WINRESCUE in /ntfs/list: {ntfs_vols}"
        ntfs_root = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/ntfs/list?path=/ntfs0/", timeout=4).read().decode("utf-8"))
        ntfs_names = {e["name"] for e in ntfs_root["entries"]}
        assert {"boot.ini", "big.txt"}.issubset(ntfs_names), f"missing NTFS files: {ntfs_names}"
        ntfs_res = urllib.request.urlopen("http://127.0.0.1:18080/fs?path=/ntfs0/boot.ini&offset=0&len=256", timeout=4).read()
        assert b"CranOS" in ntfs_res and b"[boot loader]" in ntfs_res, f"bad resident NTFS read: {ntfs_res!r}"
        ntfs_nonres = urllib.request.urlopen("http://127.0.0.1:18080/fs?path=/ntfs0/big.txt&offset=100&len=64", timeout=4).read()
        expected_big = (b"NTFS-NONRES-RESCUE-LINE-" * 250)[:5000]
        assert ntfs_nonres == expected_big[100:164], f"bad non-resident NTFS read: {ntfs_nonres!r}"
        st_nt, body_nt = post_json("/tool", {"name": "read_file", "path": "/ntfs0/boot.ini"})
        assert st_nt == 200 and "[boot loader]" in body_nt, f"NTFS read_file tool failed: {st_nt} {body_nt}"

        # CranOS v0.15: verify RAM trigram + BM25 NVMe index, search config, OpenAI SSE streaming, KV prefix cache hit, and external tools schema
        st_idx, body_idx = post_json("/search/index", {"path": "/ntfs0/", "max_files": 200, "max_mb": 16})
        idx_obj = json.loads(body_idx)
        assert st_idx == 200 and idx_obj["ok"] is True and idx_obj["docs"] >= 2, f"POST /search/index failed: {st_idx} {body_idx}"
        idx_st = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/search/status", timeout=4).read().decode("utf-8"))
        assert idx_st["docs"] == idx_obj["docs"], f"/search/status mismatch: {idx_st}"
        sf_bm = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/search/files?q=boot%20loader&mode=bm25&limit=5", timeout=4).read().decode("utf-8"))
        assert sf_bm["ok"] is True and any("boot.ini" in h["path"] for h in sf_bm["hits"]), f"/search/files bm25 failed: {sf_bm}"
        sf_sub = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/search/files?q=NONRES-RESCUE&mode=substr&limit=5", timeout=4).read().decode("utf-8"))
        assert sf_sub["ok"] is True and any("big.txt" in h["path"] for h in sf_sub["hits"]), f"/search/files substr failed: {sf_sub}"
        st_sit, body_sit = post_json("/tool", {"name": "search_index", "query": "NONRES-RESCUE", "mode": "substr"})
        assert st_sit == 200 and "big.txt" in body_sit, f"search_index tool failed: {body_sit}"
        st_cfg, body_cfg = post_json("/search/config", {"searxng": "http://127.0.0.1:8888"})
        assert st_cfg == 200 and "127.0.0.1:8888" in body_cfg, f"/search/config failed: {body_cfg}"
        post_json("/search/config", {"searxng": ""})

        turn1_reply = chat_obj["choices"][0]["message"]["content"]
        sse_payload = json.dumps({
            "messages": [
                {"role": "user", "content": "Reply with one word: READY"},
                {"role": "assistant", "content": turn1_reply},
                {"role": "user", "content": "Say OK"},
            ],
            "max_tokens": 8,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }).encode("utf-8")
        sse_req = urllib.request.Request(
            "http://127.0.0.1:18080/v1/chat/completions",
            data=sse_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(sse_req, timeout=20) as sr:
            assert "text/event-stream" in (sr.headers.get("Content-Type") or ""), f"bad SSE CT: {sr.headers}"
            sse_raw = sr.read().decode("utf-8", errors="replace")
        sse_lines = [ln[6:] for ln in sse_raw.splitlines() if ln.startswith("data: ")]
        assert sse_lines and sse_lines[-1] == "[DONE]", f"SSE missing [DONE]: {sse_raw[:300]}"
        sse_objs = [json.loads(x) for x in sse_lines[:-1]]
        assert sse_objs[0]["object"] == "chat.completion.chunk" and sse_objs[0]["choices"][0]["delta"]["role"] == "assistant", f"bad first SSE chunk: {sse_objs[0]}"
        usage_chunks = [o["usage"] for o in sse_objs if o.get("usage")]
        assert usage_chunks and usage_chunks[-1]["prompt_tokens_details"]["cached_tokens"] > 0, f"expected KV prefix hit in SSE usage: {usage_chunks}"

        st_tl, body_tl = post_json("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Reply OK without calling tools."}],
            "tools": [{"type": "function", "function": {"name": "ping_host", "description": "Ping an IP", "parameters": {"type": "object", "properties": {"host": {"type": "string"}}}}}],
            "max_tokens": 8,
            "temperature": 0,
            "clear": True,
        }, timeout=30)
        assert st_tl == 200 and json.loads(body_tl)["object"] == "chat.completion", f"tools request failed: {st_tl} {body_tl}"
        print(f"[v0.15-verify] SSE chunks={len(sse_objs)} cached={usage_chunks[-1]['prompt_tokens_details']['cached_tokens']}/{usage_chunks[-1]['prompt_tokens']} idx_docs={idx_obj['docs']} bm25_us={sf_bm['query_us']} substr_us={sf_sub['query_us']}", flush=True)

        # CranOS v0.16: verify bare-metal SATA AHCI driver + OpenZIM reader (uncompressed + XZ/LZMA2 + Zstd + redirect)
        sata_gpt = urllib.request.urlopen("http://127.0.0.1:18080/disk/raw?disk=2&lba=1&count=1", timeout=4).read()
        assert sata_gpt[:8] == b"EFI PART", f"SATA AHCI raw GPT read failed: {sata_gpt[:16]!r}"
        zim_browse = urllib.request.urlopen("http://127.0.0.1:18080/zim/browse", timeout=4).read().decode("utf-8")
        assert "CranOS Offline Kiwix Library" in zim_browse, "unexpected /zim/browse HTML"
        zim_cat = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/zim/list", timeout=4).read().decode("utf-8"))
        assert zim_cat["ok"] and zim_cat["count"] == 1 and zim_cat["archives"][0]["title"] == "Test Offline Wiki", f"bad /zim/list: {zim_cat}"
        zim_srch = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/zim/search?archive=test_wiki&q=Rust", timeout=4).read().decode("utf-8"))
        assert zim_srch["ok"] and any(h["path"] == "A/Rust_OS" for h in zim_srch["hits"]), f"bad /zim/search: {zim_srch}"
        zim_zstd = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/zim/read?archive=test_wiki&path=A/CranOS", timeout=4).read().decode("utf-8"))
        assert zim_zstd["ok"] and "Bare-metal Zstd article" in zim_zstd["content"] and zim_zstd["path"] == "A/Rust_OS", f"Zstd+redirect ZIM read failed: {zim_zstd}"
        zim_xz = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/zim/read?archive=test_wiki&path=A/Arch_Linux", timeout=4).read().decode("utf-8"))
        assert zim_xz["ok"] and "XZ LZMA2 decompression works" in zim_xz["content"], f"XZ ZIM read failed: {zim_xz}"
        zim_raw = urllib.request.urlopen("http://127.0.0.1:18080/zim/read?archive=test_wiki&path=A/Rust_OS&raw=1", timeout=4).read()
        assert b"<h1>Rust OS</h1>" in zim_raw, f"raw ZIM read failed: {zim_raw!r}"
        st_zl, body_zl = post_json("/tool", {"name": "zim_list"})
        assert st_zl == 200 and "test_wiki_en_all_2026-12.zim" in body_zl, f"zim_list tool failed: {body_zl}"
        st_zs, body_zs = post_json("/tool", {"name": "zim_search", "archive": "test_wiki", "query": "Arch"})
        assert st_zs == 200 and "A/Arch_Linux" in body_zs, f"zim_search tool failed: {body_zs}"
        st_zr, body_zr = post_json("/tool", {"name": "zim_read", "archive": "test_wiki", "path": "A/CranOS"})
        assert st_zr == 200 and "Bare-metal Zstd article" in body_zr, f"zim_read tool failed: {body_zr}"
        print(f"[v0.16-verify] AHCI SATA vol1 + ZIM verified (zstd={zim_zstd['read_us']}us xz={zim_xz['read_us']}us search={zim_srch['query_us']}us)", flush=True)

        # CranOS v0.17: verify bare-metal Desktop Environment (multi-window open/tile/float/drag/click + Kiwix/Terminal/Files)
        bmp_dir = os.environ.get("CRANOS_SAVE_BMP_DIR", "")
        st_d0, body_d0 = post_json("/desktop", {"action": "open", "app": "kiwix", "x": 80, "y": 40, "w": 640, "h": 420})
        assert st_d0 == 200 and json.loads(body_d0)["focused"] == "Kiwix", f"desktop open kiwix failed: {body_d0}"
        post_json("/desktop", {"action": "kiwix_open", "archive": "test_wiki", "path": "A/CranOS"})
        post_json("/desktop", {"action": "terminal", "cmd": "asm mov rax, 40; add rax, 2; ret"})
        st_dt, body_dt = post_json("/desktop", {"action": "tile"})
        dt_obj = json.loads(body_dt)
        assert st_dt == 200 and dt_obj["layout"] == "tiled", f"desktop tile failed: {body_dt}"
        time.sleep(0.15)
        bmp_tiled = urllib.request.urlopen("http://127.0.0.1:18080/screen.bmp?scale=2", timeout=10).read()
        assert bmp_tiled != http_bmp, "Tiled multi-window desktop did not change framebuffer pixels"
        if bmp_dir:
            os.makedirs(bmp_dir, exist_ok=True)
            open(os.path.join(bmp_dir, "qemu_tiled.bmp"), "wb").write(
                urllib.request.urlopen("http://127.0.0.1:18080/screen.bmp?scale=1", timeout=15).read()
            )
        post_json("/desktop", {"action": "float"})
        post_json("/desktop", {"action": "open", "app": "kiwix", "x": 90, "y": 50, "w": 620, "h": 400})
        time.sleep(0.15)
        # Real mouse drag on the Kiwix title bar and clicks on named controls
        def middle(**want):
            found = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/desktop/controls", timeout=10).read())
            hit, = [c for c in found["controls"] if c["reachable"] and all(c[k] == v for k, v in want.items())]
            return round(hit["x"] + hit["w"] / 2), round(hit["y"] + hit["h"] / 2)

        tx, ty = middle(tag="window:title", window="Kiwix Library")
        post_json("/input", {"type": "mouse", "x": tx, "y": ty, "action": "down"})
        post_json("/input", {"type": "mouse", "x": tx + 100, "y": ty + 50, "action": "up"})
        time.sleep(0.1)
        d_after_drag = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/desktop", timeout=4).read().decode("utf-8"))
        kw_rect = next(w for w in d_after_drag["windows"] if w["app"] == "kiwix")
        assert kw_rect["x"] >= 180 and kw_rect["y"] >= 90, f"titlebar drag did not move Kiwix window: {kw_rect}"
        # Real mouse click on the launcher icon in the dock
        bar_x, bar_y = middle(tag="dock:launcher")
        post_json("/input", {"type": "mouse", "x": bar_x, "y": bar_y, "action": "click"})
        time.sleep(0.12)
        d_after_click = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/desktop", timeout=4).read().decode("utf-8"))
        assert d_after_click["launcher"] is True, f"clicking the launcher icon did not open the launcher: {d_after_click}"
        if bmp_dir:
            open(os.path.join(bmp_dir, "qemu_floating.bmp"), "wb").write(
                urllib.request.urlopen("http://127.0.0.1:18080/screen.bmp?scale=1", timeout=15).read()
            )
        post_json("/input", {"type": "mouse", "x": bar_x, "y": bar_y, "action": "click"})
        time.sleep(0.1)
        d_closed = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/desktop", timeout=4).read().decode("utf-8"))
        assert d_closed["launcher"] is False, f"clicking the launcher icon did not close the launcher: {d_closed}"
        # Real mouse click on shifted Kiwix window close button (verifies absolute_offset hit-testing!)
        close_x, close_y = middle(tag="window:close", window="Kiwix Library")
        post_json("/input", {"type": "mouse", "x": close_x, "y": close_y, "action": "click"})
        time.sleep(0.12)
        d_after_close = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/desktop", timeout=4).read().decode("utf-8"))
        kw_after_close = next(w for w in d_after_close["windows"] if w["app"] == "kiwix")
        assert kw_after_close["open"] is False, f"clicking moved Kiwix close button ({close_x},{close_y}) missed: {kw_after_close}"
        post_json("/desktop", {"action": "close", "app": "terminal"})
        post_json("/desktop", {"action": "open", "app": "chat"})
        print(f"[v0.17-verify] Desktop Environment verified (8 apps, tile+float, drag={kw_rect['x']},{kw_rect['y']}, launcher click, offset close click)", flush=True)

        # CranOS v0.18: verify virtual workspaces, Code Studio (Ring-3 asm + /ram save), edge snap, theme, and right-click menu
        st_ws2, body_ws2 = post_json("/desktop", {"action": "workspace", "id": 2})
        assert st_ws2 == 200 and json.loads(body_ws2)["workspace"] == 2, f"workspace 2 switch failed: {body_ws2}"
        # Right-click on empty WS 2 wallpaper -> opens context menu
        post_json("/input", {"type": "mouse", "x": 420, "y": 240, "button": 1, "action": "click"})
        time.sleep(0.12)
        d_ctx = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/desktop", timeout=4).read().decode("utf-8"))
        assert d_ctx["context_menu"] is not None, f"right-click wallpaper did not open context menu: {d_ctx}"
        # Open Code Studio on WS 2, save to /ram, run Ring-3 x86_64 sandbox, and snap Left
        post_json("/desktop", {
            "action": "editor_open",
            "name": "demo_ring3.asm",
            "asm": True,
            "code": "; Ring-3 demo\nmov rax, 19\nadd rax, 23\nret",
        })
        post_json("/desktop", {"action": "editor_save"})
        post_json("/desktop", {"action": "editor_run"})
        st_sn, body_sn = post_json("/desktop", {"action": "snap", "app": "editor", "zone": "left"})
        sn_obj = json.loads(body_sn)
        ed_win = next(w for w in sn_obj["windows"] if w["app"] == "code")
        assert st_sn == 200 and ed_win["ws"] == 2 and ed_win["x"] == 12, f"Code Studio snap failed: {ed_win}"
        assert "theme" not in sn_obj, f"retired wallpaper theme field still exposed: {sn_obj}"
        assert "code" in sn_obj.get("dock_apps", []), f"open editor missing from dynamic dock: {sn_obj}"
        # Right-click empty right half of WS 2 to showcase context menu in optional BMP capture
        if bmp_dir:
            post_json("/desktop", {"action": "context_menu", "x": 1060, "y": 220})
            time.sleep(0.15)
            open(os.path.join(bmp_dir, "qemu_v018_ws2.bmp"), "wb").write(
                urllib.request.urlopen("http://127.0.0.1:18080/screen.bmp?scale=1", timeout=15).read()
            )
        st_cl, body_cl = post_json("/desktop", {"action": "close", "app": "editor"})
        cl_obj = json.loads(body_cl)
        assert st_cl == 200 and cl_obj.get("dock_apps") == ["launcher", "files", "chat", "installer", "system"], f"the dock of a new installation: {cl_obj}"
        post_json("/desktop", {"action": "workspace", "id": 1})
        post_json("/desktop", {"action": "open", "app": "chat"})
        print("[v0.18-verify] Workspaces, Code Studio (Ring-3 + /ram), edge snap, 4-anchor daily dock, and right-click context menu verified", flush=True)

        # CranOS v0.22: verify UI present telemetry, POST /gpu/ui_bench (AVX2 WC path), and df_q4 flag in /gpu/config
        de_st = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/desktop", timeout=10).read())
        assert de_st.get("gpu_label") == "GPU idle", f"unexpected GPU service state: {de_st}"
        uip = de_st.get("ui_present", {})
        assert uip.get("mode") in ("AVX2 WC", "Scalar WC", "RTX 2070 DMA"), f"unexpected ui_present: {uip}"
        assert uip.get("cpu_blits", 0) >= 1 and uip.get("total_bytes", 0) > 0, f"missing blit counts: {uip}"
        st_ub, raw_ub = post_json("/gpu/ui_bench", {})
        assert st_ub == 200, f"/gpu/ui_bench failed: {st_ub} {raw_ub}"
        ub = json.loads(raw_ub)
        assert ub.get("ok") is True and ub.get("scalar_us", 0) >= 1 and ub.get("avx2_us", 0) >= 1, f"bad ui_bench: {ub}"
        cfg_raw = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/gpu/config", timeout=10).read())
        assert cfg_raw.get("df_q4") is True, f"expected df_q4 default true: {cfg_raw}"
        assert cfg_raw.get("df_adapt") is True, f"expected df_adapt default true: {cfg_raw}"
        assert cfg_raw.get("qmd_prof") is False, f"expected qmd_prof default false: {cfg_raw}"
        assert cfg_raw.get("cache_mib") == 0, f"expected the whole expert cache by default: {cfg_raw}"
        st_cf, raw_cf = post_json("/gpu/config?df_q4=0&df_adapt=0&qmd_prof=1", {})
        j_cf = json.loads(raw_cf)
        assert st_cf == 200 and j_cf.get("df_q4") is False and j_cf.get("df_adapt") is False and j_cf.get("qmd_prof") is True, f"toggle failed: {raw_cf}"
        qp = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/gpu/qmd_prof", timeout=10).read())
        assert qp.get("ok") is True and qp.get("enabled") is True and isinstance(qp.get("kernels"), list), f"bad /gpu/qmd_prof: {qp}"
        st_cf, raw_cf = post_json("/gpu/config?cache_mib=3825", {})
        assert st_cf == 200 and json.loads(raw_cf).get("cache_mib") == 3825, f"cache size failed: {raw_cf}"
        st_cf, raw_cf = post_json("/gpu/config?df_q4=1&df_adapt=1&qmd_prof=0&cache_mib=0", {})
        j_cf = json.loads(raw_cf)
        assert j_cf.get("cache_mib") == 0, f"cache size restore failed: {raw_cf}"
        assert st_cf == 200 and j_cf.get("df_q4") is True and j_cf.get("df_adapt") is True and j_cf.get("qmd_prof") is False, f"toggle restore failed: {raw_cf}"
        print(
            f"[v0.22-verify] UI present mode={uip['mode']} scalar={ub['scalar_us']}us avx2={ub['avx2_us']}us df_q4=ok df_adapt=ok qmd_prof=ok",
            flush=True,
        )

        # Verify native on-screen Hardware Triage Dashboard toggle via F9
        st_f9, _ = post_json("/input", {"type": "key", "code": "F9"})
        assert st_f9 == 200
        time.sleep(0.2)
        bmp_triage = urllib.request.urlopen("http://127.0.0.1:18080/screen.bmp?scale=2", timeout=10).read()
        assert bmp_triage != http_bmp, "F9 Hardware Triage Dashboard did not change framebuffer pixels"
        post_json("/input", {"type": "key", "code": "F9"})

        # Verify host CLI scripts/cranos_ctl.py against QEMU CranOS
        ctl_out = subprocess.check_output(
            ["python3", os.path.join(root, "scripts", "cranos_ctl.py"), "--host", "127.0.0.1", "--port", "18080", "ntfs-ls", "/ntfs0/"],
            text=True,
        )
        assert "boot.ini" in ctl_out and "big.txt" in ctl_out, f"cranos_ctl.py ntfs-ls failed: {ctl_out}"

        ctl_sb = subprocess.check_output(
            ["python3", os.path.join(root, "scripts", "cranos_ctl.py"), "--host", "127.0.0.1", "--port", "18080", "sandbox", "--a0", "30", "--a1", "12", "mov rax, rdi; add rax, rsi; ret"],
            text=True,
        )
        assert '"rax":42' in ctl_sb, f"cranos_ctl.py sandbox failed: {ctl_sb}"

        models_info = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/models", timeout=4).read().decode("utf-8"))
        assert len(models_info["models"]) >= 1, f"unexpected /models: {models_info}"
        st_ul, _ = post_json("/models/unload", {})
        assert st_ul == 200, f"unload failed: {st_ul}"
        st_ld, body_ld = post_json("/models/load", {"index": 0}, timeout=20)
        assert st_ld == 200 and '"ok":true' in body_ld, f"remote model load failed: {st_ld} {body_ld}"

        # Verify atomic compile-before-swap hot-reload (/ram/reload) for .cs and .asm
        st_cs_ok, _ = post_json("/ram/reload", {"path": "/ram/hot.cs", "content": "let x = 21 * 2; return x;"})
        assert st_cs_ok == 200, f"valid .cs reload failed: {st_cs_ok}"
        st_cs_bad, body_cs_bad = post_json("/ram/reload", {"path": "/ram/hot.cs", "content": "let x = (;;;"})
        assert st_cs_bad == 422 and '"kept_prior":true' in body_cs_bad, f"broken .cs reload was not rejected: {st_cs_bad} {body_cs_bad}"
        kept_cs = urllib.request.urlopen("http://127.0.0.1:18080/ram/read?path=/ram/hot.cs", timeout=4).read().decode("utf-8")
        assert kept_cs == "let x = 21 * 2; return x;", f"broken .cs clobbered prior file: {kept_cs!r}"

        st_asm_ok, _ = post_json("/ram/reload", {"path": "/ram/hot.asm", "content": "mov rax, 42\nret"})
        assert st_asm_ok == 200, f"valid .asm reload failed: {st_asm_ok}"
        st_asm_bad, _ = post_json("/ram/reload", {"path": "/ram/hot.asm", "content": "not_a_real_opcode_xyz 1, 2"})
        assert st_asm_bad == 422, f"broken .asm reload was not rejected: {st_asm_bad}"
        kept_asm = urllib.request.urlopen("http://127.0.0.1:18080/ram/read?path=/ram/hot.asm", timeout=4).read().decode("utf-8")
        assert "mov rax, 42" in kept_asm, f"broken .asm clobbered prior file: {kept_asm!r}"

        # Verify register_tool rejects broken syntax and preserves prior tool
        st_t1, b_t1 = post_json("/tool", {"name": "register_tool", "args": {"name": "hr_sum", "description": "good", "script": "return 7;"}})
        assert st_t1 == 200 and "active immediately" in b_t1, f"good register_tool failed: {st_t1} {b_t1}"
        st_t2, b_t2 = post_json("/tool", {"name": "register_tool", "args": {"name": "hr_sum", "description": "bad", "script": "fn broken( { return;"}})
        assert st_t2 == 200 and "error:" in b_t2, f"bad register_tool was not rejected: {st_t2} {b_t2}"
        st_t3, b_t3 = post_json("/tool", {"name": "hr_sum"})
        assert st_t3 == 200 and "7" in b_t3, f"prior custom tool hr_sum not preserved: {st_t3} {b_t3}"

        # Verify crash-safe persistent user store (/esp/CRANOS.DAT CRC32 + roundtrip)
        st_ps, b_ps = post_json("/persist/save", {})
        assert st_ps == 200 and '"ok":true' in b_ps, f"/persist/save failed: {st_ps} {b_ps}"
        post_json("/ram/delete", {"path": "/ram/hot.cs"})
        st_pl, b_pl = post_json("/persist/load", {})
        assert st_pl == 200 and '"ok":true' in b_pl, f"/persist/load failed: {st_pl} {b_pl}"
        restored_cs = urllib.request.urlopen("http://127.0.0.1:18080/ram/read?path=/ram/hot.cs", timeout=4).read().decode("utf-8")
        assert restored_cs == "let x = 21 * 2; return x;", f"/persist/load did not restore hot.cs: {restored_cs!r}"
        p_status = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/persist/status", timeout=4).read().decode("utf-8"))
        assert p_status["exists"] is True and p_status["valid"] is True, f"unexpected /persist/status: {p_status}"

        # Verify compact GPU HAL probe + multi-arch class table + VRAM arbiter endpoints
        hal_info = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/gpu/hal", timeout=4).read().decode("utf-8"))
        assert hal_info["gsp_rm"] == "570.144" and "sm_89" in hal_info["supported_arches"], f"unexpected /gpu/hal: {hal_info}"
        arb_info = json.loads(urllib.request.urlopen("http://127.0.0.1:18080/gpu/vram_arbiter", timeout=4).read().decode("utf-8"))
        assert arb_info["mode"] == "llm_loaded" and arb_info["opt_in_ui_pool_mib"] == 0, f"unexpected /gpu/vram_arbiter: {arb_info}"
        st_arb, b_arb = post_json("/gpu/vram_arbiter?ui_pool_mib=16", {})
        assert st_arb == 200 and '"opt_in_ui_pool_mib":16' in b_arb, f"set ui_pool_mib failed: {st_arb} {b_arb}"
        post_json("/gpu/vram_arbiter?ui_pool_mib=0", {})

        # Verify static ELF64 Ring-3 loader (valid PIE add rax=rdi+rsi and W^X PF_W|PF_X rejection)
        def make_tiny_elf64(code_bytes: bytes, p_flags: int) -> str:
            ehdr = bytearray(64)
            ehdr[0:4] = b"\x7fELF"
            ehdr[4], ehdr[5], ehdr[6] = 2, 1, 1  # ELF64, LE, EV_CURRENT
            struct.pack_into("<HHIQQQIHHHHHH", ehdr, 16, 3, 62, 1, 0, 64, 0, 0, 64, 56, 1, 0, 0, 0)
            phdr = struct.pack("<IIQQQQQQ", 1, p_flags, 120, 0, 0, len(code_bytes), len(code_bytes), 16)
            return (bytes(ehdr) + phdr + code_bytes).hex()

        # mov rax, rdi; add rax, rsi; ret
        elf_ok_hex = make_tiny_elf64(b"\x48\x89\xf8\x48\x01\xf0\xc3", 5)  # PF_R|PF_X
        st_eo, b_eo = post_json("/elf/exec?a0=19&a1=23", {"hex": elf_ok_hex})
        assert st_eo == 200 and '"rax":42' in b_eo, f"valid ELF64 Ring-3 exec failed: {st_eo} {b_eo}"
        elf_wx_hex = make_tiny_elf64(b"\x48\x89\xf8\xc3", 7)  # PF_R|PF_W|PF_X (must reject!)
        st_ewx, b_ewx = post_json("/elf/exec", {"hex": elf_wx_hex})
        assert st_ewx == 422 and "W^X" in b_ewx, f"W^X ELF64 was not rejected: {st_ewx} {b_ewx}"

        # If built with desktop-demo feature, open Liquid + Room CPU fallback tabs and verify frame
        st_do, b_do = post_json("/demo/open?tab=liquid", {}, timeout=20)
        if st_do == 200:
            demo_bmp = urllib.request.urlopen("http://127.0.0.1:18080/screen.bmp?scale=2", timeout=10).read()
            assert len(demo_bmp) > 100000 and any(b != 0 for b in demo_bmp[54:4096]), "empty desktop-demo liquid frame"
            st_dr, _ = post_json("/demo/open?tab=room", {}, timeout=20)
            assert st_dr == 200, f"desktop-demo room tab failed: {st_dr}"
            post_json("/input", {"type": "mouse", "x": 400, "y": 300, "action": "click"})
            st_dc, _ = post_json("/demo/close", {}, timeout=10)
            assert st_dc == 200, f"desktop-demo close failed: {st_dc}"
            print(f"[desktop-demo-verify] LIVE bare-metal desktop-demo verified in QEMU (liquid+room bmp={len(demo_bmp)}B)", flush=True)
        else:
            assert st_do == 501, f"unexpected /demo/open status without desktop-demo feature: {st_do} {b_do}"

        print(f"[v0.11-verify] ALL endpoints verified (Ring-3 W^X+NX+timeout sandbox, ELF64 Ring-3+W^X, triage, F9 UI, bundle, boot_entries, tool, script, pcap={len(pcap)}B, fs, ntfs res+nonres, disk/raw, esp write+BAK, bench=2MiB, cranos_ctl, models reload, hot-reload, persist, gpu-hal, vram-arbiter)", flush=True)

        assert "[nvme] PCI scan:" in full, "kernel bare-metal NVMe driver did not initialize"
        assert "[ahci] Ready:" in full and "1 SATA drive(s)" in full, "kernel bare-metal SATA AHCI driver did not attach disk"
        assert "[ext4] Mounted vol1 (sata0p1" in full, "ext4 did not mount SATA AHCI partition vol1"
        assert "[zim] Discovered 1 Kiwix archive(s)" in full, "ZIM discovery did not find archive on SATA vol1"
        assert "[ring0] Fault-trapping JIT trampoline verified" in full, "Ring-0 fault trampoline self-test failed"
        assert "[sandbox] Ring-3 W^X hardware isolation verified" in full, "Ring-3 W^X+NX+timeout hardware sandbox self-test failed"
        assert "[hda] Ready" in full and "dma_ok=true" in full, "bare-metal Intel HDA PCIe audio driver or DMA verification failed"
        assert "[fat32] Mounted esp0" in full, "kernel FAT32 ESP driver did not mount ESP"
        assert "[ntfs] Mounted ntfs0" in full, "kernel NTFS driver did not mount WINRESCUE partition"
        assert "[net] Ready Intel e1000" in full and "IP=10.0.2.15" in full, "bare-metal Ethernet e1000 or DHCP failed"
        assert "[selftest] CranScript + list_files(/cranos)=" in full, "CranScript or list_files self-test failed"
        assert "[selftest] Rescue+Forensics verified (SMART+ErrLog+MCA+PCIe+SMBIOS+ACPI+grep)" in full, "v0.9 rescue+forensics self-test failed"
        assert "[selftest] 3D/canvas/HDA primitives verified" in full, "3D/canvas/HDA primitive self-test failed"
        assert "[ext4] Discovered 1 .gguf model(s)" in full, "kernel ext4 did not discover GGUF model"
        assert "[CRANOS_READY]" in full and "model_loaded=false" in full, "CranOS did not fast-boot into Model Chooser"
        assert saw_loaded, "selecting model '1' via serial did not complete NVMe DMA load + GGUF parse"

        # Verify clean PCIe DMA quiesce + ACPI FADT / 0xCF9 platform reset via POST /reboot (-no-reboot exits QEMU)
        st_rb, body_rb = post_json("/reboot", {})
        assert st_rb == 200 and '"rebooting":true' in body_rb, f"POST /reboot failed: {st_rb} {body_rb}"
        tail_chunks = []
        rb_deadline = time.monotonic() + 8.0
        while time.monotonic() < rb_deadline:
            rlist, _, _ = select.select([proc.stdout], [], [], 0.2)
            if rlist:
                ch = os.read(proc.stdout.fileno(), 4096)
                if not ch:
                    break
                tail_chunks.append(ch.decode("utf-8", errors="replace"))
            elif proc.poll() is not None:
                break
        rc_rb = proc.wait(timeout=3)
        rb_log = "".join(tail_chunks)
        assert rc_rb == 0 and "[reboot] DMA quiesced;" in rb_log, f"clean reboot teardown failed (rc={rc_rb}): {rb_log[-400:]!r}"
        rb_line = next((ln.strip() for ln in rb_log.splitlines() if "[reboot] DMA quiesced;" in ln), "")
        print(f"[reboot-verify] QEMU exited rc={rc_rb}: {rb_line}", flush=True)
        print("EXT4_NVME_BOOT_VERIFIED_OK")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
        for p in (esp_img, ext4_disk, sata_disk, ovmf_vars):
            if os.path.exists(p):
                os.remove(p)


if __name__ == "__main__":
    main()
