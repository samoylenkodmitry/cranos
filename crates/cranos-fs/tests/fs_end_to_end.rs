//! End-to-end host integration tests for all seven filesystems and archive readers in `cranos-fs`.
//!
//! Each test constructs a real, spec-compliant in-memory disk or archive image (MBR, FAT32,
//! ext4, exFAT, ISO 9660 + Rock Ridge + Joliet + Ventoy regions, NTFS, and OpenZIM v6.1)
//! and exercises the public `cranos_fs` APIs end to end.

#![forbid(unsafe_code)]

use std::future::Future;
use std::pin::pin;
use std::task::{Context, Poll, Waker};

use cranos_fs::block::{
    AsyncBlockIo, BlockReader, MemBlock, SliceBlock, disk_partitions, read_raw_sectors,
};
use cranos_fs::exfat::{ExfatVolume, format_text_slice};
use cranos_fs::ext4::{
    EXT4_EXTENTS_FL, Ext4OpenFile, Ext4Volume, NestedExt4Reader, inspect_container_image,
    is_settled, nested_has_root_file, read_nested_app_file, read_nested_folder,
    read_nested_root_file,
};
use cranos_fs::fat32::{EXISTS, NOT_FOUND, make_backup_name, try_mount_fat32};
use cranos_fs::iso9660::{IsoVolume, VentoyRegionsReader};
use cranos_fs::ntfs::{
    NtfsVolume, format_text_preview, places as ntfs_places, restart_pages, windows_disk,
};
use cranos_fs::zim::{
    SliceZimReader, ZimArchive, decompress_xz_into, decompress_zstd_into, parse_header,
};

fn block_on<F: Future>(fut: F) -> F::Output {
    let mut fut = pin!(fut);
    let mut cx = Context::from_waker(Waker::noop());
    match fut.as_mut().poll(&mut cx) {
        Poll::Ready(v) => v,
        Poll::Pending => panic!("in-memory block future unexpectedly returned Pending"),
    }
}

fn put_u16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

fn put_be16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_be_bytes());
}

fn put_be32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_be_bytes());
}

fn put_both32(buf: &mut [u8], off: usize, v: u32) {
    put_u32(buf, off, v);
    put_be32(buf, off + 4, v);
}

fn put_both16(buf: &mut [u8], off: usize, v: u16) {
    put_u16(buf, off, v);
    put_be16(buf, off + 2, v);
}

// ============================================================================
// 1. block: MemBlock, SliceBlock, MBR partitions, raw sector reads
// ============================================================================

#[test]
fn block_memblock_partitions_and_raw_sectors() {
    let mut disk = MemBlock::new(vec![0u8; 64 * 512]);
    // Write a valid MBR with two primary partitions (type 0x0C FAT32 and 0x83 Linux).
    {
        let raw = disk.as_mut_slice();
        raw[446 + 4] = 0x0C;
        put_u32(raw, 446 + 8, 2);
        put_u32(raw, 446 + 12, 20);

        raw[462 + 4] = 0x83;
        put_u32(raw, 462 + 8, 24);
        put_u32(raw, 462 + 12, 32);

        raw[510] = 0x55;
        raw[511] = 0xAA;
        raw[2 * 512..2 * 512 + 8].copy_from_slice(b"SECTOR02");
    }

    let parts = disk_partitions(&disk, 512, 64);
    assert_eq!(parts, vec![(1, 2 * 512, 20 * 512), (2, 24 * 512, 32 * 512)]);

    let sec = read_raw_sectors(&disk, 512, 64, 2, 1).expect("read sector 2");
    assert_eq!(sec.len(), 512);
    assert_eq!(&sec[..8], b"SECTOR02");
    assert!(read_raw_sectors(&disk, 512, 64, 64, 1).is_err());

    block_on(async {
        disk.write(3 * 512, b"ASYNC_OK").await.unwrap();
        disk.flush().await.unwrap();
        let mut back = [0u8; 8];
        disk.read(3 * 512, &mut back).await.unwrap();
        assert_eq!(&back, b"ASYNC_OK");
    });
    assert_eq!(disk.flush_count(), 1);

    let slice = SliceBlock(disk.as_slice());
    let mut out = [0u8; 8];
    slice.read_bytes(3 * 512, &mut out).unwrap();
    assert_eq!(&out, b"ASYNC_OK");
    assert!(slice.read_bytes(64 * 512, &mut out).is_err());
}

// ============================================================================
// 2. fat32: mount, write_new (8.3 + LFN + subdirs), replace (.BAK), remove
// ============================================================================

fn build_fat32_image() -> MemBlock {
    const SECTOR: usize = 512;
    const SPC: usize = 8; // 4096-byte clusters
    const CLUSTER: usize = SECTOR * SPC;
    const RESERVED: usize = 32;
    const CLUSTERS: usize = 65_600;
    const FAT_SECTORS: usize = (CLUSTERS + 2) * 4 / SECTOR + 1;
    const DATA_START_SECT: usize = RESERVED + 2 * FAT_SECTORS;
    // Allocate enough data space for the first 256 clusters in RAM; FAT covers 65,600 clusters.
    // Wait: `free_bytes` only reads the FAT, while cluster data accesses clusters 2..258.
    let fat_end = DATA_START_SECT * SECTOR;
    let total_bytes = fat_end + 256 * CLUSTER;
    let mut img = vec![0u8; total_bytes];

    // BPB
    img[0..3].copy_from_slice(&[0xEB, 0x58, 0x90]);
    img[3..11].copy_from_slice(b"CRANOS  ");
    put_u16(&mut img, 11, SECTOR as u16);
    img[13] = SPC as u8;
    put_u16(&mut img, 14, RESERVED as u16);
    img[16] = 2; // num_fats
    put_u32(&mut img, 32, (DATA_START_SECT + CLUSTERS * SPC) as u32);
    put_u32(&mut img, 36, FAT_SECTORS as u32);
    put_u32(&mut img, 44, 2); // root cluster
    img[71..82].copy_from_slice(b"CRANOS_DATA");
    img[82..90].copy_from_slice(b"FAT32   ");
    img[510] = 0x55;
    img[511] = 0xAA;

    // Initialize both FAT tables: media descriptor + EOC for root cluster 2.
    for fat in 0..2 {
        let base = (RESERVED + fat * FAT_SECTORS) * SECTOR;
        put_u32(&mut img, base, 0x0FFF_FFF8);
        put_u32(&mut img, base + 4, 0x0FFF_FFFF);
        put_u32(&mut img, base + 8, 0x0FFF_FFFF);
    }

    MemBlock::new(img)
}

#[test]
fn fat32_end_to_end_lifecycle() {
    let mut disk = build_fat32_image();
    let guid = [0x42u8; 16];
    let vol = try_mount_fat32(&disk, 0, 1, 0, guid).expect("mount FAT32");
    assert_eq!(vol.label, "CRANOS_DATA");
    assert_eq!(vol.cluster_bytes, 4096);
    assert_eq!(make_backup_name("loader.conf"), "LOADER.BAK");

    block_on(async {
        let free0 = vol.free_bytes(&mut disk).await.unwrap();
        assert!(free0 > 200 * 1024 * 1024);

        // Create nested directory + long-filename file.
        let payload_v1 = b"CranOS boot configuration v1\nquiet loglevel=3\n";
        vol.write_new(
            &mut disk,
            "/EFI/CranOS/boot-settings-long.conf",
            payload_v1,
            0,
        )
        .await
        .expect("write_new LFN");

        // Duplicate write_new must fail closed with EXISTS.
        let dup = vol
            .write_new(
                &mut disk,
                "/EFI/CranOS/boot-settings-long.conf",
                payload_v1,
                0,
            )
            .await;
        assert_eq!(dup.unwrap_err(), EXISTS);

        // Read back full file.
        let read_v1 = vol
            .read_whole(&mut disk, "/EFI/CranOS/boot-settings-long.conf", 4096)
            .await
            .expect("read_whole v1");
        assert_eq!(read_v1, payload_v1);

        // Replace creates `.BAK` containing v1 and writes v2 verified.
        let payload_v2 = b"CranOS boot configuration v2\nrcupdate.rcu_expedited=1\n";
        let note = vol
            .replace(&mut disk, "/EFI/CranOS/boot-settings-long.conf", payload_v2)
            .await
            .expect("replace with backup");
        assert!(note.contains(".BAK"));

        let read_v2 = vol
            .read_whole(&mut disk, "/EFI/CranOS/boot-settings-long.conf", 4096)
            .await
            .expect("read_whole v2");
        assert_eq!(read_v2, payload_v2);

        let bak_name = make_backup_name("boot-settings-long.conf");
        let bak_path = format!("/EFI/CranOS/{bak_name}");
        let bak = vol
            .read_whole(&mut disk, &bak_path, 4096)
            .await
            .expect("read backup");
        assert_eq!(bak, payload_v1);

        // Listing folder shows both files.
        let folder = vol
            .folder(&mut disk, "/EFI/CranOS", NOT_FOUND)
            .await
            .unwrap();
        let list = vol.list_dir_tuples(&mut disk, folder).await.unwrap();
        assert!(
            list.iter()
                .any(|(n, d, _)| n == "boot-settings-long.conf" && !d)
        );
        assert!(list.iter().any(|(n, d, _)| n == &bak_name && !d));

        // Remove file and confirm NOT_FOUND.
        vol.remove_file(&mut disk, "/EFI/CranOS/boot-settings-long.conf")
            .await
            .expect("remove");
        assert_eq!(
            vol.read_whole(&mut disk, "/EFI/CranOS/boot-settings-long.conf", 4096)
                .await
                .unwrap_err(),
            NOT_FOUND
        );
    });
}

// ============================================================================
// 3. ext4: mount, extents, symlink, search/grep, OpenFile, nested container
// ============================================================================

fn write_ext4_dir_entry(blk: &mut [u8], off: usize, rec_len: u16, ino: u32, ftype: u8, name: &str) {
    put_u32(blk, off, ino);
    put_u16(blk, off + 4, rec_len);
    blk[off + 6] = name.len() as u8;
    blk[off + 7] = ftype;
    blk[off + 8..off + 8 + name.len()].copy_from_slice(name.as_bytes());
}

fn write_ext4_extent_inode(
    img: &mut [u8],
    inode_table_off: usize,
    ino: u32,
    mode: u16,
    size: u64,
    phys_block: u64,
    block_count: u16,
) {
    let off = inode_table_off + (ino as usize - 1) * 256;
    put_u16(img, off, mode);
    put_u32(img, off + 0x04, size as u32);
    if (mode & 0xF000) == 0x8000 {
        put_u32(img, off + 0x6C, (size >> 32) as u32);
    }
    put_u32(img, off + 0x20, EXT4_EXTENTS_FL);
    // Extent header at i_block (off + 0x28): magic 0xF30A, entries=1, max=4, depth=0
    let eh = off + 0x28;
    put_u16(img, eh, 0xF30A);
    put_u16(img, eh + 2, 1);
    put_u16(img, eh + 4, 4);
    put_u16(img, eh + 6, 0);
    // Single leaf extent at eh + 12
    put_u32(img, eh + 12, 0); // logical block 0
    put_u16(img, eh + 16, block_count);
    put_u16(img, eh + 18, (phys_block >> 32) as u16);
    put_u32(img, eh + 20, phys_block as u32);
}

fn write_ext4_fast_symlink(img: &mut [u8], inode_table_off: usize, ino: u32, target: &str) {
    let off = inode_table_off + (ino as usize - 1) * 256;
    put_u16(img, off, 0xA1FF);
    put_u32(img, off + 0x04, target.len() as u32);
    put_u32(img, off + 0x20, 0);
    img[off + 0x28..off + 0x28 + target.len()].copy_from_slice(target.as_bytes());
}

fn build_ext4_image(include_container_markers: bool) -> Vec<u8> {
    const BS: usize = 4096;
    // Layout (blocks):
    // 0: boot + superblock at offset 1024
    // 1: block group descriptor table (64B desc -> inode table at block 2)
    // 2..3: inode table (32 inodes * 256B = 8192B)
    // 4: root dir (inode 2)
    // 5: /apps dir (inode 12)
    // 6: /etc dir (inode 13)
    // 7: /apps/demo.sh file (inode 14)
    // 8: /vfs_ro marker file (inode 15)
    // 9: /notes.txt multi-line file (inode 16)
    // 10..11: /data.bin 8 KiB file (inode 17, 2 contiguous blocks)
    // inode 18: fast symlink /latest -> /notes.txt
    let mut img = vec![0u8; 16 * BS];

    // Superblock at offset 1024
    let sb = 1024;
    put_u32(&mut img, sb + 0x18, 2); // log_block_size = 2 => 4096
    put_u32(&mut img, sb + 0x28, 32); // inodes_per_group
    put_u16(&mut img, sb + 0x38, 0xEF53); // EXT4_SUPER_MAGIC
    put_u16(&mut img, sb + 0x3A, 0x0001); // EXT4_VALID_FS (cleanly unmounted)
    put_u32(&mut img, sb + 0x4C, 1); // rev_level = 1
    put_u16(&mut img, sb + 0x58, 256); // inode_size
    put_u32(&mut img, sb + 0x60, 0x0080); // INCOMPAT_64BIT
    img[sb + 0x68..sb + 0x78].copy_from_slice(&[0x11u8; 16]); // UUID
    img[sb + 0x78..sb + 0x82].copy_from_slice(b"CRANOS_FS\0");
    put_u16(&mut img, sb + 0xFE, 64); // desc_size

    // BGDT at block 1: bg_inode_table_lo = 2
    put_u32(&mut img, BS + 8, 2);

    let itab = 2 * BS;

    // Root dir (block 4, inode 2)
    {
        let b = &mut img[4 * BS..5 * BS];
        write_ext4_dir_entry(b, 0, 12, 2, 2, ".");
        write_ext4_dir_entry(b, 12, 12, 2, 2, "..");
        write_ext4_dir_entry(b, 24, 16, 12, 2, "apps");
        write_ext4_dir_entry(b, 40, 16, 13, 2, "etc");
        write_ext4_dir_entry(b, 56, 20, 15, 1, "vfs_ro");
        write_ext4_dir_entry(b, 76, 20, 16, 1, "notes.txt");
        write_ext4_dir_entry(b, 96, 20, 17, 1, "data.bin");
        write_ext4_dir_entry(b, 116, (BS - 116) as u16, 18, 7, "latest");
    }
    write_ext4_extent_inode(&mut img, itab, 2, 0x41ED, BS as u64, 4, 1);

    // /apps dir (block 5, inode 12)
    {
        let b = &mut img[5 * BS..6 * BS];
        write_ext4_dir_entry(b, 0, 12, 12, 2, ".");
        write_ext4_dir_entry(b, 12, 12, 2, 2, "..");
        write_ext4_dir_entry(b, 24, (BS - 24) as u16, 14, 1, "demo.sh");
    }
    write_ext4_extent_inode(&mut img, itab, 12, 0x41ED, BS as u64, 5, 1);

    // /etc dir (block 6, inode 13)
    {
        let b = &mut img[6 * BS..7 * BS];
        write_ext4_dir_entry(b, 0, 12, 13, 2, ".");
        write_ext4_dir_entry(b, 12, 12, 2, 2, "..");
        if include_container_markers {
            write_ext4_dir_entry(b, 24, 24, 15, 1, "cran-guest");
            write_ext4_dir_entry(b, 48, 24, 15, 1, "cran-home-v1");
            write_ext4_dir_entry(b, 72, (BS - 72) as u16, 15, 1, "cran-vfs-ro-v1");
        } else {
            write_ext4_dir_entry(b, 24, (BS - 24) as u16, 15, 1, "hostname");
        }
    }
    write_ext4_extent_inode(&mut img, itab, 13, 0x41ED, BS as u64, 6, 1);

    // /apps/demo.sh (block 7, inode 14)
    let script = b"#!/bin/sh\necho hello-cranos\n";
    img[7 * BS..7 * BS + script.len()].copy_from_slice(script);
    write_ext4_extent_inode(&mut img, itab, 14, 0x81ED, script.len() as u64, 7, 1);

    // /vfs_ro (block 8, inode 15)
    let marker = b"vfs_ro=1\n";
    img[8 * BS..8 * BS + marker.len()].copy_from_slice(marker);
    write_ext4_extent_inode(&mut img, itab, 15, 0x81A4, marker.len() as u64, 8, 1);

    // /notes.txt (block 9, inode 16)
    let notes = b"alpha line\nCranOS ext4 grep needle\nomega line\n";
    img[9 * BS..9 * BS + notes.len()].copy_from_slice(notes);
    write_ext4_extent_inode(&mut img, itab, 16, 0x81A4, notes.len() as u64, 9, 1);

    // /data.bin (blocks 10..11, inode 17, 8192 bytes)
    for i in 0..8192usize {
        img[10 * BS + i] = (i & 0xFF) as u8;
    }
    write_ext4_extent_inode(&mut img, itab, 17, 0x81A4, 8192, 10, 2);

    // /latest -> /notes.txt (inode 18, fast symlink)
    write_ext4_fast_symlink(&mut img, itab, 18, "/notes.txt");

    img
}

struct SliceNestedReader<'a>(&'a [u8]);

impl NestedExt4Reader for SliceNestedReader<'_> {
    fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<usize, &'static str> {
        let off = offset as usize;
        if off >= self.0.len() {
            return Ok(0);
        }
        let n = dst.len().min(self.0.len() - off);
        dst[..n].copy_from_slice(&self.0[off..off + n]);
        Ok(n)
    }
}

#[test]
fn ext4_volume_openfile_grep_and_nested_container() {
    let raw = build_ext4_image(true);
    let reader = SliceBlock(&raw);
    assert!(is_settled(&reader, 0).unwrap());

    let (vol, label) = Ext4Volume::mount(reader, 0, 0, 0, raw.len() as u64).expect("mount ext4");
    assert_eq!(label, "CRANOS_FS");

    // Sorted directory listing puts directories before files.
    let entries = vol.list_dir_sorted(2).unwrap();
    assert!(entries[0].is_dir);
    assert!(entries.iter().any(|e| e.name == "notes.txt" && !e.is_dir));

    // Symlink resolution + canonical path.
    let mut canon = String::new();
    let ino = vol
        .resolve_canonical_into("/latest", 0, &mut canon)
        .unwrap();
    assert_eq!(canon, "/notes.txt");
    assert_eq!(ino, 16);

    // Text preview, byte range, full read, search, and grep.
    let preview = vol.read_text_inode(16, 1, 10, 1024).unwrap();
    assert!(preview.contains("CranOS ext4 grep needle"));
    let (range, total) = vol.read_file_range_inode(16, 11, 6).unwrap();
    assert_eq!(range, b"CranOS");
    assert_eq!(total, 46);
    let all = vol.read_file_all_inode("/notes.txt", 16, 1024).unwrap();
    assert!(all.starts_with(b"alpha line"));

    let found = vol.search_files_from("/", 2, "demo", 8).unwrap();
    assert_eq!(found, vec!["/apps/demo.sh"]);
    let grep = vol.grep_dir_from("vol0:/", "/", 2, "needle", 8).unwrap();
    assert!(grep.contains("notes.txt:2:"));

    // Ext4OpenFile cached random reads, places, stamp, and verified 4 KiB physical extents.
    let mut of = Ext4OpenFile::open_inode(&vol, 17).unwrap();
    assert_eq!(of.size(), 8192);
    let stamp = of.stamp_on(&vol).unwrap();
    assert!(stamp.contains("17"));
    let mut slice_buf = [0u8; 32];
    let got = of.read_at_on(&vol, 4090, &mut slice_buf).unwrap();
    assert_eq!(got, 32);
    for (i, &b) in slice_buf.iter().enumerate() {
        assert_eq!(b, ((4090 + i) & 0xFF) as u8);
    }
    let (disk_idx, places) = of.places_on(&vol, 0, 8192).unwrap();
    assert_eq!(disk_idx, 0);
    assert_eq!(places, vec![(Some(10 * 4096), 8192)]);
    let verified = of.verified_physical_extents_on(&vol, 8192).unwrap();
    assert_eq!(verified.len(), 1);
    assert_eq!(verified[0].phys_start, 10 * 4096);
    assert_eq!(verified[0].len, 8192);

    // Nested container inspection over `NestedExt4Reader`.
    assert!(nested_has_root_file(SliceNestedReader(&raw), "vfs_ro"));
    assert!(!nested_has_root_file(SliceNestedReader(&raw), "missing"));
    assert_eq!(
        read_nested_root_file(SliceNestedReader(&raw), "vfs_ro").unwrap(),
        Some(String::from("vfs_ro=1\n"))
    );
    let apps = read_nested_folder(SliceNestedReader(&raw), "apps").unwrap();
    assert!(apps.iter().any(|n| n == "demo.sh"));
    let script = read_nested_app_file(SliceNestedReader(&raw), "demo.sh")
        .unwrap()
        .unwrap();
    assert!(script.starts_with(b"#!/bin/sh"));

    let info = inspect_container_image(
        SliceNestedReader(&raw),
        String::from("demo"),
        String::from("vol0:/cranos/demo.img"),
        raw.len() as u64,
    )
    .expect("inspect container image");
    assert_eq!(info.programs, vec!["demo"]);
    assert!(info.has_home);
    assert!(info.has_vfs_ro);
}

// ============================================================================
// 4. exfat: VBR probe, label, contiguous & FAT-chained reads, extents
// ============================================================================

fn build_exfat_image() -> Vec<u8> {
    const SECTOR: usize = 512;
    const SPC: usize = 8; // 4096-byte clusters
    const CLUS: usize = SECTOR * SPC;
    const FAT_OFF_SECT: usize = 24;
    const FAT_LEN_SECT: usize = 8;
    const HEAP_OFF_SECT: usize = 32;
    let mut img = vec![0u8; HEAP_OFF_SECT * SECTOR + 16 * CLUS];

    // exFAT VBR
    img[3..11].copy_from_slice(b"EXFAT   ");
    put_u64(&mut img, 72, (HEAP_OFF_SECT + 16 * SPC) as u64); // volume_length
    put_u32(&mut img, 80, FAT_OFF_SECT as u32);
    put_u32(&mut img, 84, FAT_LEN_SECT as u32);
    put_u32(&mut img, 88, HEAP_OFF_SECT as u32);
    put_u32(&mut img, 92, 16); // cluster_count
    put_u32(&mut img, 96, 2); // root_cluster
    img[108] = 9; // 512B sectors
    img[109] = 3; // 8 sectors/cluster -> 4096B
    img[110] = 1; // num_fats
    img[510] = 0x55;
    img[511] = 0xAA;

    // FAT table: cluster 2 = EOC (root), cluster 3 = EOC (contiguous file),
    // cluster 4 -> cluster 6 -> EOC (fragmented FAT-chained file).
    let fat = FAT_OFF_SECT * SECTOR;
    put_u32(&mut img, fat, 0xFFFF_FFF8);
    put_u32(&mut img, fat + 4, 0xFFFF_FFFF);
    put_u32(&mut img, fat + 8, 0xFFFF_FFFF); // clus 2
    put_u32(&mut img, fat + 12, 0xFFFF_FFFF); // clus 3
    put_u32(&mut img, fat + 16, 6); // clus 4 -> 6
    put_u32(&mut img, fat + 24, 0xFFFF_FFFF); // clus 6 EOC

    let clus_off = |c: usize| HEAP_OFF_SECT * SECTOR + (c - 2) * CLUS;

    // Root directory (cluster 2):
    // Slot 0: Volume Label (0x83) "VENTOY"
    let r = clus_off(2);
    img[r] = 0x83;
    img[r + 1] = 6;
    for (i, ch) in "VENTOY".encode_utf16().enumerate() {
        put_u16(&mut img, r + 2 + i * 2, ch);
    }

    // Helper to append a file entry set (0x85, 0xC0, 0xC1)
    let write_file_set =
        |img: &mut [u8], slot: usize, name: &str, size: u64, first_cluster: u32, no_fat: bool| {
            let base = r + slot * 32;
            img[base] = 0x85;
            img[base + 1] = 2; // secondary count (stream + 1 name)
            put_u16(img, base + 4, 0x0020); // archive attribute

            let st = base + 32;
            img[st] = 0xC0;
            img[st + 1] = if no_fat { 0x03 } else { 0x01 };
            img[st + 3] = name.encode_utf16().count() as u8;
            put_u64(img, st + 8, size); // valid_data_length
            put_u32(img, st + 20, first_cluster);
            put_u64(img, st + 24, size); // data_length

            let nm = base + 64;
            img[nm] = 0xC1;
            for (i, ch) in name.encode_utf16().enumerate() {
                put_u16(img, nm + 2 + i * 2, ch);
            }
        };

    let contig_data = b"line1\nline2-exfat\nline3\n";
    write_file_set(&mut img, 1, "readme.txt", contig_data.len() as u64, 3, true);
    img[clus_off(3)..clus_off(3) + contig_data.len()].copy_from_slice(contig_data);

    // Fragmented 5000-byte file spanning cluster 4 (4096 B) -> cluster 6 (904 B).
    write_file_set(&mut img, 4, "chained.bin", 5000, 4, false);
    img[clus_off(4)..clus_off(4) + 4096].fill(0xAA);
    img[clus_off(6)..clus_off(6) + 904].fill(0x55);

    img
}

#[test]
fn exfat_probe_contiguous_and_fat_chained_files() {
    let raw = build_exfat_image();
    let vol = ExfatVolume::probe(SliceBlock(&raw), 0, 0, "usb0", 1, 0).expect("probe exFAT");
    assert_eq!(vol.label, "VENTOY");

    let list = vol.list_dir("/").unwrap();
    assert_eq!(list.len(), 2);
    assert_eq!(vol.stat("/readme.txt").unwrap(), (false, 24));

    let (txt, total) = vol.read_file_range("/readme.txt", 0, 128).unwrap();
    assert_eq!(total, 24);
    let formatted = format_text_slice(&txt, total, 2, 1, 256);
    assert!(formatted.contains("line2-exfat"));

    // Read across the non-contiguous cluster boundary 4 -> 6.
    let handle = vol.open_file("/chained.bin").unwrap();
    let mut cross = [0u8; 16];
    let got = handle.read_at_on(&vol, 4088, &mut cross).unwrap();
    assert_eq!(got, 16);
    assert_eq!(&cross[..8], &[0xAA; 8]);
    assert_eq!(&cross[8..], &[0x55; 8]);

    let extents = handle.collect_extents_on(&vol).unwrap();
    assert_eq!(extents.len(), 2);
    assert_eq!(extents[0].len, 4096);
    assert_eq!(extents[1].len, 904);
}

// ============================================================================
// 5. iso9660: PVD + Rock Ridge NM + Joliet SVD + VentoyRegionsReader
// ============================================================================

fn write_iso_dir_record(
    buf: &mut [u8],
    off: usize,
    lba: u32,
    size: u32,
    flags: u8,
    id: &[u8],
    su: &[u8],
) -> usize {
    let pad = usize::from(id.len().is_multiple_of(2));
    let mut rec_len = 33 + id.len() + pad + su.len();
    if !rec_len.is_multiple_of(2) {
        rec_len += 1;
    }
    buf[off] = rec_len as u8;
    put_both32(buf, off + 2, lba);
    put_both32(buf, off + 10, size);
    buf[off + 25] = flags;
    put_both16(buf, off + 28, 1);
    buf[off + 32] = id.len() as u8;
    buf[off + 33..off + 33 + id.len()].copy_from_slice(id);
    let su_off = off + 33 + id.len() + pad;
    buf[su_off..su_off + su.len()].copy_from_slice(su);
    rec_len
}

fn build_iso_image(joliet: bool) -> Vec<u8> {
    const BS: usize = 2048;
    // Sectors:
    // 16: PVD
    // 17: Joliet SVD (when joliet=true) or VDT
    // 18: VDT (when joliet=true)
    // 20: root dir
    // 21: file data
    let mut img = vec![0u8; 32 * BS];

    // PVD at sector 16
    let pvd = 16 * BS;
    img[pvd] = 1;
    img[pvd + 1..pvd + 6].copy_from_slice(b"CD001");
    img[pvd + 6] = 1;
    img[pvd + 40..pvd + 72].fill(b' ');
    img[pvd + 40..pvd + 50].copy_from_slice(b"CRANOS_ISO");
    put_both16(&mut img, pvd + 128, BS as u16);
    write_iso_dir_record(&mut img, pvd + 156, 20, BS as u32, 0x02, &[0], &[]);

    if joliet {
        let svd = 17 * BS;
        img[svd] = 2;
        img[svd + 1..svd + 6].copy_from_slice(b"CD001");
        img[svd + 6] = 1;
        img[svd + 88..svd + 91].copy_from_slice(&[0x25, 0x2F, 0x45]); // Joliet UCS-2 Level 3
        put_both16(&mut img, svd + 128, BS as u16);
        write_iso_dir_record(&mut img, svd + 156, 20, BS as u32, 0x02, &[0], &[]);
        let vdt = 18 * BS;
        img[vdt] = 255;
        img[vdt + 1..vdt + 6].copy_from_slice(b"CD001");
    } else {
        let vdt = 17 * BS;
        img[vdt] = 255;
        img[vdt + 1..vdt + 6].copy_from_slice(b"CD001");
    }

    // Root dir at sector 20
    let payload = b"ISO9660-payload-verified";
    img[21 * BS..21 * BS + payload.len()].copy_from_slice(payload);
    let mut pos = 20 * BS;
    pos += write_iso_dir_record(&mut img, pos, 20, BS as u32, 0x02, &[0], &[]);
    pos += write_iso_dir_record(&mut img, pos, 20, BS as u32, 0x02, &[1], &[]);
    if joliet {
        let mut name_be = Vec::new();
        for ch in "HelloWorld.txt".encode_utf16() {
            name_be.extend_from_slice(&ch.to_be_bytes());
        }
        write_iso_dir_record(&mut img, pos, 21, payload.len() as u32, 0x00, &name_be, &[]);
    } else {
        // Rock Ridge NM entry: "NM", len = 5 + name.len(), ver = 1, flags = 0, name
        let rr_name = b"RockRidgeFile.txt";
        let mut su = Vec::with_capacity(5 + rr_name.len());
        su.extend_from_slice(b"NM");
        su.push((5 + rr_name.len()) as u8);
        su.push(1);
        su.push(0);
        su.extend_from_slice(rr_name);
        write_iso_dir_record(
            &mut img,
            pos,
            21,
            payload.len() as u32,
            0x00,
            b"ROCKRIDG.TXT;1",
            &su,
        );
    }

    img
}

#[test]
fn iso9660_rock_ridge_joliet_and_ventoy_regions() {
    let rr_raw = build_iso_image(false);
    let vol = IsoVolume::mount(String::from("mem-rr"), SliceBlock(&rr_raw)).expect("mount RR ISO");
    assert_eq!(vol.vol_id, "CRANOS_ISO");
    assert!(!vol.use_joliet);
    let entries = vol.list_dir("/").unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].name, "RockRidgeFile.txt");
    let (data, total) = vol.read_file_range("/RockRidgeFile.txt", 0, 128).unwrap();
    assert_eq!(total, 24);
    assert_eq!(data, b"ISO9660-payload-verified");

    // Mount the same ISO split across two non-contiguous Ventoy regions.
    let mut disk = vec![0u8; rr_raw.len() + 4096];
    let split = 17 * 2048;
    disk[2048..2048 + split].copy_from_slice(&rr_raw[..split]);
    disk[4096 + split..4096 + rr_raw.len()].copy_from_slice(&rr_raw[split..]);
    let ventoy = VentoyRegionsReader {
        reader: SliceBlock(&disk),
        img_size: rr_raw.len() as u64,
        regions: vec![
            (0, 2048, split as u64),
            (
                split as u64,
                (4096 + split) as u64,
                (rr_raw.len() - split) as u64,
            ),
        ],
    };
    let v_vol = IsoVolume::mount(String::from("ventoy"), ventoy).expect("mount Ventoy ISO");
    let (v_data, _) = v_vol.read_file_range("/RockRidgeFile.txt", 0, 128).unwrap();
    assert_eq!(v_data, b"ISO9660-payload-verified");

    // Joliet SVD fallback when Rock Ridge is absent.
    let j_raw = build_iso_image(true);
    let j_vol =
        IsoVolume::mount(String::from("mem-joliet"), SliceBlock(&j_raw)).expect("mount Joliet ISO");
    assert!(j_vol.use_joliet);
    let j_entries = j_vol.list_dir("/").unwrap();
    assert_eq!(j_entries[0].name, "HelloWorld.txt");
}

// ============================================================================
// 6. ntfs: VBR, MFT USA fixups, $INDEX_ROOT dedup, resident & non-resident $DATA
// ============================================================================

fn apply_ntfs_usa_encode(rec: &mut [u8], usn: u16) {
    let usa_off = u16::from_le_bytes([rec[4], rec[5]]) as usize;
    let usa_cnt = u16::from_le_bytes([rec[6], rec[7]]) as usize;
    put_u16(rec, usa_off, usn);
    for i in 1..usa_cnt {
        let end = i * 512 - 2;
        let orig = u16::from_le_bytes([rec[end], rec[end + 1]]);
        put_u16(rec, usa_off + i * 2, orig);
        put_u16(rec, end, usn);
    }
}

fn append_resident_attr(rec: &mut [u8], mut off: usize, attr_type: u32, payload: &[u8]) -> usize {
    let hdr_len = 24usize;
    let total = (hdr_len + payload.len()).div_ceil(8) * 8;
    put_u32(rec, off, attr_type);
    put_u32(rec, off + 4, total as u32);
    rec[off + 8] = 0; // resident
    put_u32(rec, off + 16, payload.len() as u32);
    put_u16(rec, off + 20, hdr_len as u16);
    rec[off + hdr_len..off + hdr_len + payload.len()].copy_from_slice(payload);
    off += total;
    put_u32(rec, off, 0xFFFF_FFFF);
    off
}

fn append_non_resident_data_attr(
    rec: &mut [u8],
    mut off: usize,
    real_size: u64,
    lcn: u8,
    clusters: u8,
) -> usize {
    let run = [0x11u8, clusters, lcn, 0x00];
    let hdr_len = 64usize;
    let total = (hdr_len + run.len()).div_ceil(8) * 8;
    put_u32(rec, off, 0x80); // $DATA
    put_u32(rec, off + 4, total as u32);
    rec[off + 8] = 1; // non-resident
    put_u16(rec, off + 32, hdr_len as u16); // run offset
    put_u64(rec, off + 40, clusters as u64 * 4096); // alloc size
    put_u64(rec, off + 48, real_size); // data size
    rec[off + hdr_len..off + hdr_len + run.len()].copy_from_slice(&run);
    off += total;
    put_u32(rec, off, 0xFFFF_FFFF);
    off
}

fn init_mft_record(rec: &mut [u8], flags: u16) -> usize {
    rec[0..4].copy_from_slice(b"FILE");
    put_u16(rec, 4, 48); // USA offset
    put_u16(rec, 6, 3); // USA count (1 USN + 2 sectors for 1024B record)
    put_u16(rec, 20, 56); // first attribute offset
    put_u16(rec, 22, flags);
    put_u32(rec, 24, 1024);
    put_u32(rec, 28, 1024);
    56
}

fn build_ntfs_index_entry(mft_rec: u64, real_size: u64, flags: u32, ns: u8, name: &str) -> Vec<u8> {
    let utf16: Vec<u16> = name.encode_utf16().collect();
    let key_len = 66 + utf16.len() * 2;
    let entry_len = (16 + key_len).div_ceil(8) * 8;
    let mut e = vec![0u8; entry_len];
    put_u64(&mut e, 0, mft_rec);
    put_u16(&mut e, 8, entry_len as u16);
    put_u16(&mut e, 10, key_len as u16);
    put_u64(&mut e, 16 + 48, real_size);
    put_u32(&mut e, 16 + 56, flags);
    e[16 + 64] = utf16.len() as u8;
    e[16 + 65] = ns;
    for (i, ch) in utf16.iter().enumerate() {
        put_u16(&mut e, 16 + 66 + i * 2, *ch);
    }
    e
}

fn build_ntfs_image() -> Vec<u8> {
    const CLUS: usize = 4096;
    const MFT_REC: usize = 1024;
    // Clusters:
    // 0: VBR
    // 4..11: $MFT (32 records = 32 KiB = 8 clusters; user files start at record 24)
    // 12: non-resident data file (record 25)
    // 13..14: $LogFile restart pages (record 2)
    let mut img = vec![0u8; 20 * CLUS];

    // VBR at offset 0
    img[3..11].copy_from_slice(b"NTFS    ");
    put_u16(&mut img, 11, 512);
    img[13] = 8; // 8 sectors/cluster = 4096
    put_u64(&mut img, 48, 4); // mft_lcn = 4
    img[64] = (-10i8) as u8; // 2^10 = 1024B MFT record
    img[68] = 1; // 1 cluster index block
    img[510] = 0x55;
    img[511] = 0xAA;

    let mft_base = 4 * CLUS;

    // Record 0: $MFT itself (non-resident $DATA at LCN 4, 8 clusters)
    {
        let r = &mut img[mft_base..mft_base + MFT_REC];
        let off = init_mft_record(r, 0x0001);
        append_non_resident_data_attr(r, off, (8 * CLUS) as u64, 4, 8);
        apply_ntfs_usa_encode(r, 0x1001);
    }

    // Record 2: $LogFile (2 clusters at LCN 13)
    {
        img[13 * CLUS..13 * CLUS + 4].copy_from_slice(b"RSTR");
        let r = &mut img[mft_base + 2 * MFT_REC..mft_base + 3 * MFT_REC];
        let off = init_mft_record(r, 0x0001);
        append_non_resident_data_attr(r, off, (2 * CLUS) as u64, 13, 2);
        apply_ntfs_usa_encode(r, 0x1002);
    }

    // Record 3: $Volume with $VOLUME_NAME ("WIN_TEST") and $VOLUME_INFORMATION (clean flags=0)
    {
        let r = &mut img[mft_base + 3 * MFT_REC..mft_base + 4 * MFT_REC];
        let mut off = init_mft_record(r, 0x0001);
        let mut label_utf16 = Vec::new();
        for ch in "WIN_TEST".encode_utf16() {
            label_utf16.extend_from_slice(&ch.to_le_bytes());
        }
        off = append_resident_attr(r, off, 0x60, &label_utf16);
        let vol_info = [0u8; 12];
        append_resident_attr(r, off, 0x70, &vol_info);
        apply_ntfs_usa_encode(r, 0x1003);
    }

    // Record 5: Root directory with $INDEX_ROOT containing:
    // - Record 24 ("hello.txt", resident)
    // - Record 25 with BOTH DOS 8.3 ("BIGFIL~1.BIN", ns=2) and Win32 ("BigFileData.bin", ns=1)
    {
        let mut idx_root = vec![0u8; 32]; // 16B index root header + 16B node header
        put_u32(&mut idx_root, 16, 16); // entries_off relative to node header
        let e1 = build_ntfs_index_entry(24, 16, 0, 3, "hello.txt");
        let e2_dos = build_ntfs_index_entry(25, 4096, 0, 2, "BIGFIL~1.BIN");
        let e2_win = build_ntfs_index_entry(25, 4096, 0, 1, "BigFileData.bin");
        let mut end_ent = vec![0u8; 16];
        put_u16(&mut end_ent, 8, 16);
        put_u16(&mut end_ent, 12, 0x0002); // INDEX_ENTRY_END
        idx_root.extend_from_slice(&e1);
        idx_root.extend_from_slice(&e2_dos);
        idx_root.extend_from_slice(&e2_win);
        idx_root.extend_from_slice(&end_ent);
        let node_len = (idx_root.len() - 16) as u32;
        put_u32(&mut idx_root, 20, node_len);
        put_u32(&mut idx_root, 24, node_len);

        let r = &mut img[mft_base + 5 * MFT_REC..mft_base + 6 * MFT_REC];
        let off = init_mft_record(r, 0x0003);
        append_resident_attr(r, off, 0x90, &idx_root);
        apply_ntfs_usa_encode(r, 0x1005);
    }

    // Record 24: resident file "hello.txt"
    {
        let r = &mut img[mft_base + 24 * MFT_REC..mft_base + 25 * MFT_REC];
        let off = init_mft_record(r, 0x0001);
        append_resident_attr(r, off, 0x80, b"NTFS resident ok");
        apply_ntfs_usa_encode(r, 0x1006);
    }

    // Record 25: non-resident file "BigFileData.bin" at LCN 12 (4096 bytes)
    {
        img[12 * CLUS..12 * CLUS + 12].copy_from_slice(b"NONRES_NTFS!");
        let r = &mut img[mft_base + 25 * MFT_REC..mft_base + 26 * MFT_REC];
        let off = init_mft_record(r, 0x0001);
        append_non_resident_data_attr(r, off, 4096, 12, 1);
        apply_ntfs_usa_encode(r, 0x1007);
    }

    img
}

#[test]
fn ntfs_mount_dedup_resident_nonresident_and_places() {
    let raw = build_ntfs_image();
    let vol = NtfsVolume::mount(SliceBlock(&raw), 1, 0).expect("mount NTFS");
    assert_eq!(vol.label, "WIN_TEST");

    // DOS 8.3 alias "BIGFIL~1.BIN" must be deduplicated in favor of "BigFileData.bin".
    let entries = vol.list_dir("/").unwrap();
    assert_eq!(entries.len(), 2);
    assert!(
        entries
            .iter()
            .any(|e| e.name == "hello.txt" && e.size == 16)
    );
    assert!(
        entries
            .iter()
            .any(|e| e.name == "BigFileData.bin" && e.size == 4096)
    );

    let (res_bytes, res_sz) = vol.read_file_all("/hello.txt", 1024).unwrap();
    assert_eq!(res_sz, 16);
    assert_eq!(res_bytes, b"NTFS resident ok");

    let preview = format_text_preview("/ntfs0/hello.txt", res_sz, &res_bytes, 1, 5, 256);
    assert!(preview.contains("NTFS resident ok"));

    let (nr_bytes, nr_sz) = vol.read_file_range("/BigFileData.bin", 0, 12).unwrap();
    assert_eq!(nr_sz, 4096);
    assert_eq!(nr_bytes, b"NONRES_NTFS!");

    // Physical run placement + restart pages + windows_disk probe.
    let pl = ntfs_places(SliceBlock(&raw), 0, "/BigFileData.bin")
        .unwrap()
        .expect("places");
    assert_eq!(pl.size, 4096);
    assert_eq!(pl.parts, vec![(12 * 4096, 4096)]);

    let rstr = restart_pages(SliceBlock(&raw), 0).expect("restart pages");
    assert_eq!(&rstr[..4], b"RSTR");
    let _ = windows_disk(SliceBlock(&raw), 1, 0);
}

// ============================================================================
// 7. zim: OpenZIM v6.1 archive header, metadata, title search, redirects, HTML
// ============================================================================

fn build_zim_v6_image() -> Vec<u8> {
    // Entries sorted by (namespace, url):
    // 0: C / Hello   (content, mime 0 "text/html", cluster 0, blob 0, title "Hello CranOS")
    // 1: C / Hi      (redirect -> idx 0, title "Hi Alias")
    // 2: M / Title   (content, mime 1 "text/plain", cluster 0, blob 1, title "Title")
    let mime_list = b"text/html\0text/plain\0\0";

    // Build directory entries.
    let mut e0 = Vec::new();
    e0.extend_from_slice(&0u16.to_le_bytes()); // mime 0
    e0.push(0); // param_len
    e0.push(b'C'); // namespace
    e0.extend_from_slice(&0u32.to_le_bytes()); // revision
    e0.extend_from_slice(&0u32.to_le_bytes()); // cluster 0
    e0.extend_from_slice(&0u32.to_le_bytes()); // blob 0
    e0.extend_from_slice(b"Hello\0Hello CranOS\0");

    let mut e1 = Vec::new();
    e1.extend_from_slice(&0xFFFFu16.to_le_bytes()); // redirect
    e1.push(0);
    e1.push(b'C');
    e1.extend_from_slice(&0u32.to_le_bytes());
    e1.extend_from_slice(&0u32.to_le_bytes()); // redirect target = 0
    e1.extend_from_slice(b"Hi\0Hi Alias\0");

    let mut e2 = Vec::new();
    e2.extend_from_slice(&1u16.to_le_bytes()); // mime 1
    e2.push(0);
    e2.push(b'M');
    e2.extend_from_slice(&0u32.to_le_bytes());
    e2.extend_from_slice(&0u32.to_le_bytes()); // cluster 0
    e2.extend_from_slice(&1u32.to_le_bytes()); // blob 1
    e2.extend_from_slice(b"Title\0Title\0");

    // Cluster 0 (uncompressed, comp=1, non-extended 32-bit offsets):
    // blob 0: HTML article, blob 1: "CranOS Test Wiki"
    let blob0 = b"<h1>Hello CranOS</h1><p>Pure safe OpenZIM reader works.</p>";
    let blob1 = b"CranOS Test Wiki";
    let mut cluster0 = Vec::new();
    cluster0.push(1u8); // info byte: comp=1 (none), extended=false
    let off0 = 12u32; // 3 * 4-byte offsets
    let off1 = off0 + blob0.len() as u32;
    let off2 = off1 + blob1.len() as u32;
    cluster0.extend_from_slice(&off0.to_le_bytes());
    cluster0.extend_from_slice(&off1.to_le_bytes());
    cluster0.extend_from_slice(&off2.to_le_bytes());
    cluster0.extend_from_slice(blob0);
    cluster0.extend_from_slice(blob1);

    // Lay out sections cleanly after 80-byte header:
    let mime_pos = 80u64;
    let url_ptr_pos = mime_pos + mime_list.len() as u64;
    let title_ptr_pos = url_ptr_pos + 3 * 8;
    let cluster_ptr_pos = title_ptr_pos + 3 * 4;
    let e0_pos = cluster_ptr_pos + 8;
    let e1_pos = e0_pos + e0.len() as u64;
    let e2_pos = e1_pos + e1.len() as u64;
    let cluster0_pos = e2_pos + e2.len() as u64;

    let mut hdr = [0u8; 80];
    put_u32(&mut hdr, 0, 0x044D_495A); // ZIM\x04
    put_u16(&mut hdr, 4, 6); // major 6
    put_u16(&mut hdr, 6, 1); // minor 1
    put_u32(&mut hdr, 24, 3); // article_count
    put_u32(&mut hdr, 28, 1); // cluster_count
    put_u64(&mut hdr, 32, url_ptr_pos);
    put_u64(&mut hdr, 40, title_ptr_pos);
    put_u64(&mut hdr, 48, cluster_ptr_pos);
    put_u64(&mut hdr, 56, mime_pos);
    put_u32(&mut hdr, 64, 0); // main_page

    let mut img = Vec::new();
    img.extend_from_slice(&hdr);
    img.extend_from_slice(mime_list);
    // url_ptr table (3 * u64)
    img.extend_from_slice(&e0_pos.to_le_bytes());
    img.extend_from_slice(&e1_pos.to_le_bytes());
    img.extend_from_slice(&e2_pos.to_le_bytes());
    // title_ptr table (3 * u32, sorted by title: "Hello CranOS", "Hi Alias", "Title")
    img.extend_from_slice(&0u32.to_le_bytes());
    img.extend_from_slice(&1u32.to_le_bytes());
    img.extend_from_slice(&2u32.to_le_bytes());
    // cluster_ptr table (1 * u64)
    img.extend_from_slice(&cluster0_pos.to_le_bytes());
    img.extend_from_slice(&e0);
    img.extend_from_slice(&e1);
    img.extend_from_slice(&e2);
    img.extend_from_slice(&cluster0);
    img
}

#[test]
fn zim_open_search_redirect_and_decompress_errors() {
    let raw = build_zim_v6_image();
    let hdr_arr: &[u8; 80] = raw[..80].try_into().unwrap();
    let hdr = parse_header(hdr_arr).expect("parse ZIM header");
    assert_eq!((hdr.major, hdr.minor, hdr.article_count), (6, 1, 3));

    let mut zim =
        ZimArchive::open(SliceZimReader(&raw), "/zim/test.zim", "test.zim").expect("open ZIM");
    let info = zim.info();
    assert_eq!(info.title, "CranOS Test Wiki");
    assert_eq!(info.article_count, 3);

    // Title prefix search.
    let mut hits = Vec::new();
    zim.search_title_prefix_into("Hello", 5, &mut hits);
    assert!(!hits.is_empty());
    assert_eq!(hits[0].title, "Hello CranOS");
    assert_eq!(hits[0].path, "C/Hello");

    // Read article directly (HTML -> Markdown) and via redirect `C/Hi` -> `C/Hello`.
    let art = zim.read_article("C/Hello", 4096, 0, false).unwrap();
    assert_eq!(art.mime, "text/html");
    assert!(art.content.contains("Hello CranOS"));
    assert!(art.content.contains("Pure safe OpenZIM reader works."));

    let redir = zim.read_article("C/Hi", 4096, 0, true).unwrap();
    assert_eq!(redir.path, "C/Hello");
    assert!(redir.raw_bytes.starts_with(b"<h1>Hello CranOS</h1>"));

    // Decompressors fail closed on garbage input.
    let mut out = Vec::new();
    assert!(decompress_zstd_into(b"not-zstd", 4096, &mut out).is_err());
    assert!(decompress_xz_into(b"not-xz", 4096, &mut out).is_err());
}
