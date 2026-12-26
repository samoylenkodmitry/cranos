use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use cranos_runtime::fs_hotpath::{
    EXT4_EXT_MAGIC, ExfatDirScanner, ExfatDirSearch, ExfatRawEntry, Fat32ClusterRun,
    Fat32ClusterRunIter, Fat32DirSearch, Fat32LfnAccum, Fat32RawEntry, IsoRecordStep, NtfsAttrIter,
    NtfsDataRun, NtfsDataRunIter, apply_ntfs_usa_fixup, decode_gpt_type_guid,
    decode_iso9660_joliet_name, decode_ntfs_data_runs_into, decode_utf16_units_fast,
    decode_utf16le_fast, decode_utf16le_into, exfat_find_volume_label, ext4_range_start_index,
    ext4_upper_bound, fat32_find_entry_in_cluster, fat32_format_short_name,
    fat32_short_name_eq_ignore_ascii_case, find_ext4_dir_entry_in_block, find_ventoy_region,
    gpt_entry_name_ascii_push, iso9660_ascii_name_eq_ignore_ascii_case,
    iso9660_joliet_name_eq_ignore_ascii_case, iso9660_parse_rr_su_chunk,
    iso9660_rr_name_eq_ignore_ascii_case, ntfs_index_find_child, ntfs_non_resident_run_slice,
    ntfs_resident_payload, parse_ext4_extent_header, parse_ext4_extent_idx, parse_ext4_extent_leaf,
    parse_gpt_entry, parse_gpt_header, parse_iso9660_dir_record, plan_sector_dma_transfer,
    push_coalesced_disk_extent, utf16_units_eq_ignore_ascii_case, utf16le_eq_ascii,
    utf16le_eq_ignore_ascii_case,
};
use cranos_runtime::model_load::DiskExtent;

struct CountingAlloc;

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static ALLOC_LOCK: Mutex<()> = Mutex::new(());

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK_THIS_THREAD.try_with(Cell::get).unwrap_or(false) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACK_THIS_THREAD.try_with(Cell::get).unwrap_or(false) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs<F: FnOnce() -> R, R>(f: F) -> (R, usize, usize) {
    let _guard = ALLOC_LOCK.lock().unwrap();
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    TRACK_THIS_THREAD.with(|t| t.set(true));
    let out = f();
    TRACK_THIS_THREAD.with(|t| t.set(false));
    let count = ALLOC_COUNT.load(Ordering::SeqCst);
    let bytes = ALLOC_BYTES.load(Ordering::SeqCst);
    (out, count, bytes)
}

#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

fn encode_utf16le(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for u in s.encode_utf16() {
        out.extend_from_slice(&u.to_le_bytes());
    }
    out
}

fn build_ext4_leaf_block(extents: &[(u32, u16, u64, bool)]) -> Vec<u8> {
    let mut block = vec![0u8; 4096];
    block[0..2].copy_from_slice(&EXT4_EXT_MAGIC.to_le_bytes());
    block[2..4].copy_from_slice(&(extents.len() as u16).to_le_bytes());
    block[4..6].copy_from_slice(&340u16.to_le_bytes());
    block[6..8].copy_from_slice(&0u16.to_le_bytes());
    for (i, &(l_blk, count, p_blk, unwritten)) in extents.iter().enumerate() {
        let off = 12 + i * 12;
        block[off..off + 4].copy_from_slice(&l_blk.to_le_bytes());
        let raw_len = if unwritten { count + 32768 } else { count };
        block[off + 4..off + 6].copy_from_slice(&raw_len.to_le_bytes());
        block[off + 6..off + 8].copy_from_slice(&((p_blk >> 32) as u16).to_le_bytes());
        block[off + 8..off + 12].copy_from_slice(&(p_blk as u32).to_le_bytes());
    }
    block
}

fn build_ext4_dir_block(entries: &[(u32, &str)]) -> Vec<u8> {
    let mut block = vec![0u8; 4096];
    let mut pos = 0usize;
    for (idx, &(ino, name)) in entries.iter().enumerate() {
        let nb = name.as_bytes();
        let min_len = ((8 + nb.len()) + 3) & !3;
        let rec_len = if idx + 1 == entries.len() {
            block.len() - pos
        } else {
            min_len
        };
        block[pos..pos + 4].copy_from_slice(&ino.to_le_bytes());
        block[pos + 4..pos + 6].copy_from_slice(&(rec_len as u16).to_le_bytes());
        block[pos + 6] = nb.len() as u8;
        block[pos + 7] = 1;
        block[pos + 8..pos + 8 + nb.len()].copy_from_slice(nb);
        pos += rec_len;
    }
    block
}

fn build_ntfs_index_node(entries: &[(u64, u8, bool, &str)]) -> Vec<u8> {
    let mut node = Vec::new();
    // 16-byte index node header (entries_off=16, total_sz patched at end).
    node.extend_from_slice(&16u32.to_le_bytes());
    node.extend_from_slice(&0u32.to_le_bytes());
    node.extend_from_slice(&0u32.to_le_bytes());
    node.extend_from_slice(&0u32.to_le_bytes());

    for &(mft_ref, ns, is_dir, name) in entries {
        let name_u16 = encode_utf16le(name);
        let key_len = 66 + name_u16.len();
        let entry_len = ((16 + key_len) + 7) & !7;
        let start = node.len();
        node.resize(start + entry_len, 0);
        node[start..start + 8].copy_from_slice(&mft_ref.to_le_bytes());
        node[start + 8..start + 10].copy_from_slice(&(entry_len as u16).to_le_bytes());
        node[start + 10..start + 12].copy_from_slice(&(key_len as u16).to_le_bytes());
        node[start + 12..start + 16].copy_from_slice(&0u32.to_le_bytes());
        let k = &mut node[start + 16..start + 16 + key_len];
        if is_dir {
            k[56..60].copy_from_slice(&0x1000_0000u32.to_le_bytes());
        }
        k[64] = (name_u16.len() / 2) as u8;
        k[65] = ns;
        k[66..].copy_from_slice(&name_u16);
    }
    // Append INDEX_ENTRY_END marker (flags = 0x02).
    let end_start = node.len();
    node.resize(end_start + 16, 0);
    node[end_start + 8..end_start + 10].copy_from_slice(&16u16.to_le_bytes());
    node[end_start + 12..end_start + 16].copy_from_slice(&0x02u32.to_le_bytes());

    let total_sz = node.len() as u32;
    node[4..8].copy_from_slice(&total_sz.to_le_bytes());
    node
}

fn build_ntfs_mft_record(attrs: &[(u32, &str, bool, &[u8])]) -> Vec<u8> {
    let mut rec = vec![0u8; 1024];
    rec[0..4].copy_from_slice(b"FILE");
    let usa_off = 48u16;
    let usa_cnt = 3u16; // USN + 2 sectors (1024 B)
    let usn = 0x1357u16;
    rec[4..6].copy_from_slice(&usa_off.to_le_bytes());
    rec[6..8].copy_from_slice(&usa_cnt.to_le_bytes());
    let first_attr = 56u16;
    rec[20..22].copy_from_slice(&first_attr.to_le_bytes());
    rec[22..24].copy_from_slice(&0x01u16.to_le_bytes());

    let mut off = first_attr as usize;
    for &(ty, name, non_resident, payload) in attrs {
        let name_bytes = encode_utf16le(name);
        let name_units = (name_bytes.len() / 2) as u8;
        let hdr_base = if non_resident { 64usize } else { 24usize };
        let name_off = hdr_base;
        let data_off = ((name_off + name_bytes.len()) + 7) & !7;
        let attr_len = ((data_off + payload.len()) + 7) & !7;
        assert!(off + attr_len + 4 <= rec.len());
        rec[off..off + 4].copy_from_slice(&ty.to_le_bytes());
        rec[off + 4..off + 8].copy_from_slice(&(attr_len as u32).to_le_bytes());
        rec[off + 8] = u8::from(non_resident);
        rec[off + 9] = name_units;
        rec[off + 10..off + 12].copy_from_slice(&(name_off as u16).to_le_bytes());
        if non_resident {
            rec[off + 32..off + 34].copy_from_slice(&(data_off as u16).to_le_bytes());
            rec[off + 48..off + 56].copy_from_slice(&(4096u64 * 16).to_le_bytes());
        } else {
            rec[off + 16..off + 20].copy_from_slice(&(payload.len() as u32).to_le_bytes());
            rec[off + 20..off + 22].copy_from_slice(&(data_off as u16).to_le_bytes());
        }
        rec[off + name_off..off + name_off + name_bytes.len()].copy_from_slice(&name_bytes);
        rec[off + data_off..off + data_off + payload.len()].copy_from_slice(payload);
        off += attr_len;
    }
    rec[off..off + 4].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());

    // Apply USA fixup words (swap original last 2 bytes of each 512B sector with USN).
    rec[usa_off as usize..usa_off as usize + 2].copy_from_slice(&usn.to_le_bytes());
    for s in 1..usa_cnt as usize {
        let sec_end = s * 512 - 2;
        let orig = [rec[sec_end], rec[sec_end + 1]];
        rec[usa_off as usize + s * 2..usa_off as usize + s * 2 + 2].copy_from_slice(&orig);
        rec[sec_end..sec_end + 2].copy_from_slice(&usn.to_le_bytes());
    }
    rec
}

// Baseline reference helpers matching pre-optimization ext4/ntfs algorithms.
fn baseline_ext4_leaf_range_scan(
    node: &[u8],
    bs: u64,
    range_start: u64,
    range_end: u64,
) -> Vec<(u64, u64, u64, bool)> {
    let hdr = parse_ext4_extent_header(node).unwrap();
    let mut hits = Vec::new();
    for i in 0..hdr.entries {
        let leaf = parse_ext4_extent_leaf(node, i).unwrap();
        let ext_start = leaf.logical_block * bs;
        let ext_end = ext_start.saturating_add(leaf.block_count * bs);
        let ov_start = ext_start.max(range_start);
        let ov_end = ext_end.min(range_end);
        if ov_start < ov_end {
            hits.push((
                ov_start,
                ov_end,
                leaf.phys_block * bs + (ov_start - ext_start),
                leaf.unwritten,
            ));
        }
    }
    hits
}

fn optimized_ext4_leaf_range_scan(
    node: &[u8],
    bs: u64,
    range_start: u64,
    range_end: u64,
) -> Vec<(u64, u64, u64, bool)> {
    let hdr = parse_ext4_extent_header(node).unwrap();
    let start_idx = ext4_range_start_index(node, hdr.entries, range_start / bs);
    let mut hits = Vec::new();
    for i in start_idx..hdr.entries {
        let leaf = parse_ext4_extent_leaf(node, i).unwrap();
        let ext_start = leaf.logical_block * bs;
        if ext_start >= range_end {
            break;
        }
        let ext_end = ext_start.saturating_add(leaf.block_count * bs);
        let ov_start = ext_start.max(range_start);
        let ov_end = ext_end.min(range_end);
        if ov_start < ov_end {
            hits.push((
                ov_start,
                ov_end,
                leaf.phys_block * bs + (ov_start - ext_start),
                leaf.unwritten,
            ));
        }
    }
    hits
}

fn baseline_decode_utf16le(bytes: &[u8]) -> String {
    let mut units = Vec::with_capacity(bytes.len() / 2);
    let mut i = 0usize;
    while i + 1 < bytes.len() {
        units.push(u16::from_le_bytes([bytes[i], bytes[i + 1]]));
        i += 2;
    }
    String::from_utf16_lossy(&units)
}

fn baseline_ntfs_index_find_child(
    node: &[u8],
    target: &str,
    hide_meta: bool,
) -> Option<(u64, bool)> {
    if node.len() < 16 {
        return None;
    }
    let entries_off = u32::from_le_bytes(node[0..4].try_into().unwrap()) as usize;
    let total_sz = (u32::from_le_bytes(node[4..8].try_into().unwrap()) as usize).min(node.len());
    let mut pos = entries_off;
    while pos + 16 <= total_sz {
        let e = &node[pos..total_sz];
        let mft_ref = u64::from_le_bytes(e[0..8].try_into().unwrap()) & 0x0000_FFFF_FFFF_FFFF;
        let entry_len = u16::from_le_bytes(e[8..10].try_into().unwrap()) as usize;
        let key_len = u16::from_le_bytes(e[10..12].try_into().unwrap()) as usize;
        let flags = u32::from_le_bytes(e[12..16].try_into().unwrap());
        if entry_len < 16 || pos + entry_len > total_sz || (flags & 0x02) != 0 {
            break;
        }
        if key_len >= 66 && 16 + key_len <= entry_len {
            let k = &e[16..16 + key_len];
            let file_flags = u32::from_le_bytes(k[56..60].try_into().unwrap());
            let fn_len = k[64] as usize;
            if 66 + fn_len * 2 <= k.len() {
                let name = baseline_decode_utf16le(&k[66..66 + fn_len * 2]);
                let skip_meta = hide_meta && (mft_ref < 16 || name.starts_with('$'));
                if !name.is_empty()
                    && name != "."
                    && !skip_meta
                    && name.eq_ignore_ascii_case(target)
                {
                    return Some((mft_ref, (file_flags & 0x1000_0000) != 0));
                }
            }
        }
        pos += entry_len;
    }
    None
}

fn baseline_decode_data_runs(raw: &[u8]) -> Vec<NtfsDataRun> {
    let mut runs = Vec::new();
    let mut pos = 0usize;
    let mut cur_lcn: i64 = 0;
    while pos < raw.len() {
        let hdr = raw[pos];
        pos += 1;
        if hdr == 0 {
            break;
        }
        let len_sz = (hdr & 0x0F) as usize;
        let off_sz = ((hdr >> 4) & 0x0F) as usize;
        if len_sz == 0 || len_sz > 8 || off_sz > 8 || pos + len_sz + off_sz > raw.len() {
            break;
        }
        let mut clusters = 0u64;
        for i in 0..len_sz {
            clusters |= (raw[pos + i] as u64) << (i * 8);
        }
        pos += len_sz;
        let lcn = if off_sz == 0 {
            None
        } else {
            let mut delta = 0i64;
            for i in 0..off_sz {
                delta |= (raw[pos + i] as i64) << (i * 8);
            }
            let sign_bit = 1i64 << (off_sz * 8 - 1);
            if off_sz < 8 && (delta & sign_bit) != 0 {
                delta |= !((1i64 << (off_sz * 8)) - 1);
            }
            pos += off_sz;
            cur_lcn = cur_lcn.wrapping_add(delta);
            if cur_lcn >= 0 {
                Some(cur_lcn as u64)
            } else {
                None
            }
        };
        if clusters > 0 {
            runs.push(NtfsDataRun { lcn, clusters });
        }
    }
    runs
}

// ---------------------------------------------------------------------------
// 1. Bit-Exact Ext4 & NTFS Parity Tests
// ---------------------------------------------------------------------------

#[test]
fn ext4_extent_binary_search_coalescing_and_dir_lookup_match_reference() {
    // Full 340-entry 4 KiB leaf with sparse gaps + unwritten extents + 48-bit physical blocks.
    let mut extents = Vec::with_capacity(340);
    let mut l_blk = 10u32;
    let mut p_blk = 0x0001_0000_0100u64;
    for i in 0..340u32 {
        let count = ((i % 17) + 1) as u16;
        let unwritten = (i % 19) == 0;
        extents.push((l_blk, count, p_blk, unwritten));
        l_blk += u32::from(count) + if i % 7 == 0 { 3 } else { 0 };
        p_blk += u64::from(count) + if i % 5 == 0 { 11 } else { 0 };
    }
    let leaf_block = build_ext4_leaf_block(&extents);
    let bs = 4096u64;

    // Test 500 varied ranges (before first extent, exact boundaries, mid-extent, sparse holes, EOF).
    let mut rng = SplitMix64(0x1122_3344_5566_7788);
    let max_byte = u64::from(l_blk + 20) * bs;
    for _ in 0..500 {
        let a = rng.next_u64() % max_byte;
        let len = (rng.next_u64() % (200 * bs)) + 1;
        let b = a + len;
        assert_eq!(
            optimized_ext4_leaf_range_scan(&leaf_block, bs, a, b),
            baseline_ext4_leaf_range_scan(&leaf_block, bs, a, b)
        );
    }

    // Coalescing merges contiguous 128 MiB model extents while preserving gaps & unwritten boundaries.
    let mut coalesced = Vec::new();
    let chunk = 32768u64 * 4096;
    for i in 0..8u64 {
        push_coalesced_disk_extent(
            &mut coalesced,
            DiskExtent {
                file_off: i * chunk,
                disk_off: 0x10_0000 + i * chunk,
                len: chunk,
                zero: false,
            },
        );
    }
    assert_eq!(coalesced.len(), 1);
    assert_eq!(coalesced[0].len, 8 * chunk);

    // Non-contiguous disk jump splits into a second extent.
    push_coalesced_disk_extent(
        &mut coalesced,
        DiskExtent {
            file_off: 8 * chunk,
            disk_off: 0x999_0000_0000,
            len: chunk,
            zero: false,
        },
    );
    assert_eq!(coalesced.len(), 2);

    // Contiguous unwritten extents coalesce together, never with initialized extents.
    push_coalesced_disk_extent(
        &mut coalesced,
        DiskExtent {
            file_off: 9 * chunk,
            disk_off: 0,
            len: 4096,
            zero: true,
        },
    );
    push_coalesced_disk_extent(
        &mut coalesced,
        DiskExtent {
            file_off: 9 * chunk + 4096,
            disk_off: 0,
            len: 8192,
            zero: true,
        },
    );
    assert_eq!(coalesced.len(), 3);
    assert_eq!(coalesced[2].len, 12288);
    assert!(coalesced[2].zero);

    // Directory block lookup finds exact entry, skips deleted (ino=0), and rejects misses.
    let dir_blk = build_ext4_dir_block(&[
        (2, "."),
        (2, ".."),
        (0, "deleted.gguf"),
        (101, "cranos"),
        (202, "Qwen4-35B.gguf"),
        (303, "snapshots.img"),
    ]);
    assert_eq!(find_ext4_dir_entry_in_block(&dir_blk, b"cranos"), Some(101));
    assert_eq!(
        find_ext4_dir_entry_in_block(&dir_blk, b"Qwen4-35B.gguf"),
        Some(202)
    );
    assert_eq!(
        find_ext4_dir_entry_in_block(&dir_blk, b"snapshots.img"),
        Some(303)
    );
    assert_eq!(
        find_ext4_dir_entry_in_block(&dir_blk, b"deleted.gguf"),
        None
    );
    assert_eq!(find_ext4_dir_entry_in_block(&dir_blk, b"missing"), None);
}

#[test]
fn ntfs_streaming_runs_attrs_usa_fixup_utf16le_and_index_match_reference() {
    // 1. Streaming NTFS data-run decoder parity (positive, negative, multi-byte, sparse, terminator).
    let run_stream: &[u8] = &[
        0x32, 0x00, 0x04, 0x10, 0x20, 0x00, // 1024 clusters @ +0x2010
        0x21, 0x08, 0xF0, 0xFF, // 8 clusters @ -16 (sign-extended 2B negative delta)
        0x01, 0x40, // 64 sparse clusters (off_sz = 0)
        0x11, 0x05, 0x7F, // 5 clusters @ +127
        0x11, 0x03, 0x80, // 3 clusters @ -128
        0x00, // terminator
        0x11, 0x99, 0x01, // trailing garbage after terminator must be ignored
    ];
    let mut streamed = Vec::new();
    decode_ntfs_data_runs_into(run_stream, &mut streamed);
    let baseline = baseline_decode_data_runs(run_stream);
    assert_eq!(streamed, baseline);
    assert_eq!(streamed.len(), 5);
    assert_eq!(
        streamed[0],
        NtfsDataRun {
            lcn: Some(0x2010),
            clusters: 1024
        }
    );
    assert_eq!(
        streamed[1],
        NtfsDataRun {
            lcn: Some(0x2000),
            clusters: 8
        }
    );
    assert_eq!(
        streamed[2],
        NtfsDataRun {
            lcn: None,
            clusters: 64
        }
    );

    // 2. UTF-16LE fast decode & zero-alloc ASCII-case-insensitive match parity (ASCII, Unicode,
    //    surrogate pairs, lone surrogates, odd trailing byte).
    let samples: &[(&[u8], &str)] = &[
        (&encode_utf16le("hiberfil.sys"), "HIBERFIL.SYS"),
        (&encode_utf16le("System32"), "system32"),
        (&encode_utf16le("$I30"), "$I30"),
        (&encode_utf16le("Café-日本語-🚀.txt"), "CAFÉ-日本語-🚀.TXT"),
        (&[0x41, 0x00, 0x00, 0xD8, 0x42, 0x00], "a\u{FFFD}b"), // lone high surrogate
        (&[0x41, 0x00, 0x42, 0x00, 0xFF], "ab"),               // odd trailing byte ignored
        (&[], ""),
    ];
    let mut reuse = String::new();
    for &(raw, probe) in samples {
        let base_s = baseline_decode_utf16le(raw);
        let fast_s = decode_utf16le_fast(raw);
        decode_utf16le_into(raw, &mut reuse);
        assert_eq!(fast_s, base_s);
        assert_eq!(reuse, base_s);
        assert_eq!(
            utf16le_eq_ignore_ascii_case(raw, probe),
            base_s.eq_ignore_ascii_case(probe),
            "probe={probe}"
        );
        assert!(!utf16le_eq_ignore_ascii_case(raw, "definitely_wrong"));
    }
    assert!(utf16le_eq_ascii(&encode_utf16le("$I30"), "$I30"));
    assert!(!utf16le_eq_ascii(&encode_utf16le("$i30"), "$I30"));

    // 3. MFT USA fixup + zero-alloc NtfsAttrIter + resident/non-resident extraction.
    let mut mft = build_ntfs_mft_record(&[
        (0x60, "", false, &encode_utf16le("Windows")),
        (0x80, "", true, run_stream),
        (0xA0, "$I30", true, run_stream),
    ]);
    apply_ntfs_usa_fixup(&mut mft, b"FILE").unwrap();
    let attrs: Vec<_> = NtfsAttrIter::new(&mft).collect();
    assert_eq!(attrs.len(), 3);
    assert_eq!(
        decode_utf16le_fast(ntfs_resident_payload(&attrs[0]).unwrap()),
        "Windows"
    );
    assert!(attrs[1].name_utf16le.is_empty());
    let (runs_slice, real_sz) = ntfs_non_resident_run_slice(&attrs[1]).unwrap();
    assert_eq!(real_sz, 4096 * 16);
    assert_eq!(
        NtfsDataRunIter::new(runs_slice).collect::<Vec<_>>(),
        baseline
    );
    assert!(utf16le_eq_ascii(attrs[2].name_utf16le, "$I30"));

    // 4. NTFS index child search matches baseline including `hide_meta` and case folding.
    let idx_node = build_ntfs_index_node(&[
        (5, 3, true, "."),
        (0, 3, false, "$MFT"),
        (18, 3, false, "$ExtendMeta"),
        (42, 2, false, "HIBERF~1.SYS"),
        (42, 1, false, "hiberfil.sys"),
        (99, 1, true, "Windows"),
        (120, 1, false, "Café.dat"),
    ]);
    for target in [
        "$MFT",
        "$ExtendMeta",
        "HIBERFIL.SYS",
        "windows",
        "CAFÉ.DAT",
        "missing.bin",
        ".",
    ] {
        for hide_meta in [false, true] {
            assert_eq!(
                ntfs_index_find_child(&idx_node, target, hide_meta),
                baseline_ntfs_index_find_child(&idx_node, target, hide_meta),
                "target={target} hide_meta={hide_meta}"
            );
        }
    }
}

#[test]
fn adversarial_1000_malformed_ext4_and_ntfs_probes_never_panic() {
    let mut rng = SplitMix64(0xbadc_0ffe_e0dd_f00d);
    let mut buf = vec![0u8; 512];
    for probe in 0..1_000usize {
        let len = (rng.next_u64() as usize) % (buf.len() + 1);
        for chunk in buf[..len].chunks_mut(8) {
            let v = rng.next_u64().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
        // Inject occasional valid magics with corrupted counts/offsets/lengths.
        if probe % 4 == 0 && len >= 2 {
            buf[0..2].copy_from_slice(&EXT4_EXT_MAGIC.to_le_bytes());
        }
        if probe % 5 == 0 && len >= 4 {
            buf[0..4].copy_from_slice(b"FILE");
        }
        let slice = &buf[..len];

        if let Ok(hdr) = parse_ext4_extent_header(slice) {
            let _ = ext4_upper_bound(slice, hdr.entries, rng.next_u64());
            let _ = ext4_range_start_index(slice, hdr.entries, rng.next_u64());
            let _ = parse_ext4_extent_leaf(slice, hdr.entries.saturating_sub(1));
            let _ = parse_ext4_extent_idx(slice, hdr.entries.saturating_sub(1));
        }
        let _ = find_ext4_dir_entry_in_block(slice, b"vmlinuz");

        let mut run_count = 0usize;
        for run in NtfsDataRunIter::new(slice) {
            run_count += 1;
            black_box(run);
            if run_count > 1024 {
                break;
            }
        }
        for attr in NtfsAttrIter::new(slice) {
            let _ = ntfs_resident_payload(&attr);
            let _ = ntfs_non_resident_run_slice(&attr);
            let _ = utf16le_eq_ascii(attr.name_utf16le, "$I30");
        }
        let _ = ntfs_index_find_child(slice, "System32", true);
        let _ = utf16le_eq_ignore_ascii_case(slice, "Café");
        let mut mut_copy = slice.to_vec();
        let _ = apply_ntfs_usa_fixup(&mut mut_copy, b"FILE");
    }
}

// ---------------------------------------------------------------------------
// 2. Strict #[global_allocator] Zero Heap Allocation Proofs
// ---------------------------------------------------------------------------

#[test]
fn ext4_and_ntfs_hot_lookups_perform_zero_heap_allocations_over_10000_ops() {
    // Prepare ext4 340-entry extent leaf & 64-entry directory block.
    let extents: Vec<_> = (0..340u32)
        .map(|i| (i * 16, 16u16, u64::from(i) * 32 + 1000, false))
        .collect();
    let leaf_blk = build_ext4_leaf_block(&extents);
    let dir_names: Vec<String> = (0..64).map(|i| format!("entry_{i:03}.dat")).collect();
    let dir_pairs: Vec<(u32, &str)> = dir_names
        .iter()
        .enumerate()
        .map(|(i, s)| (i as u32 + 10, s.as_str()))
        .collect();
    let dir_blk = build_ext4_dir_block(&dir_pairs);

    // Prepare NTFS MFT record, data runs, and 128-entry index node.
    let run_stream: &[u8] = &[
        0x32, 0x00, 0x04, 0x10, 0x20, 0x00, 0x21, 0x08, 0xF0, 0xFF, 0x01, 0x40, 0x11, 0x05, 0x7F,
        0x00,
    ];
    let mut mft = build_ntfs_mft_record(&[
        (0x60, "", false, &encode_utf16le("Windows")),
        (0x80, "", true, run_stream),
        (0xA0, "$I30", true, run_stream),
    ]);
    apply_ntfs_usa_fixup(&mut mft, b"FILE").unwrap();

    let ntfs_names: Vec<String> = (0..128)
        .map(|i| format!("SystemComponent_{i:04}.dll"))
        .collect();
    let ntfs_entries: Vec<(u64, u8, bool, &str)> = ntfs_names
        .iter()
        .enumerate()
        .map(|(i, s)| (1000 + i as u64, 1, false, s.as_str()))
        .collect();
    let ntfs_idx = build_ntfs_index_node(&ntfs_entries);

    let (checksum, allocs, bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..10_000u64 {
            // Ext4 binary-search leaf lookup + directory block lookup.
            let hdr = parse_ext4_extent_header(&leaf_blk).unwrap();
            let target_blk = (i * 37) % (340 * 16);
            let idx = ext4_range_start_index(&leaf_blk, hdr.entries, target_blk);
            let leaf = parse_ext4_extent_leaf(&leaf_blk, idx).unwrap();
            acc = acc.wrapping_add(leaf.phys_block);
            if let Some(ino) = find_ext4_dir_entry_in_block(&dir_blk, b"entry_063.dat") {
                acc = acc.wrapping_add(u64::from(ino));
            }

            // NTFS MFT attr scan + streaming data-run decode + 128-entry index child lookup.
            for attr in NtfsAttrIter::new(&mft) {
                if attr.attr_type == 0x80
                    && attr.name_utf16le.is_empty()
                    && let Some((raw_runs, real_sz)) = ntfs_non_resident_run_slice(&attr)
                {
                    acc = acc.wrapping_add(real_sz);
                    for run in NtfsDataRunIter::new(raw_runs) {
                        acc = acc.wrapping_add(run.clusters);
                    }
                }
            }
            if let Some((mref, _)) =
                ntfs_index_find_child(&ntfs_idx, "SYSTEMCOMPONENT_0127.DLL", true)
            {
                acc = acc.wrapping_add(mref);
            }
        }
        black_box(acc)
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        allocs, 0,
        "10,000 ext4+NTFS metadata hot-path lookups must do 0 heap allocations, got {allocs} ({bytes} B)"
    );
    assert_eq!(bytes, 0);
}

// ---------------------------------------------------------------------------
// 3. Paired ABAB --release Benchmarks
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn bench_ext4_and_ntfs_hotpaths_abab() {
    // (a) Ext4 340-entry extent leaf range lookup (10,000 seeks): linear scan vs binary search.
    let extents: Vec<_> = (0..340u32)
        .map(|i| (i * 16, 16u16, u64::from(i) * 32 + 1000, false))
        .collect();
    let leaf_blk = build_ext4_leaf_block(&extents);
    let bs = 4096u64;
    let queries: Vec<(u64, u64)> = (0..10_000u64)
        .map(|i| {
            let start_blk = (i * 97 + 13) % (340 * 16);
            let s = start_blk * bs;
            (s, s + 4 * bs)
        })
        .collect();

    let run_ext4_base = || -> (u64, u128) {
        let t0 = Instant::now();
        let mut acc = 0u64;
        for &(s, e) in &queries {
            let hdr = parse_ext4_extent_header(&leaf_blk).unwrap();
            for i in 0..hdr.entries {
                let leaf = parse_ext4_extent_leaf(&leaf_blk, i).unwrap();
                let ext_start = leaf.logical_block * bs;
                let ext_end = ext_start.saturating_add(leaf.block_count * bs);
                let ov_start = ext_start.max(s);
                let ov_end = ext_end.min(e);
                if ov_start < ov_end {
                    acc = acc.wrapping_add(leaf.phys_block * bs + (ov_start - ext_start));
                }
            }
        }
        (black_box(acc), t0.elapsed().as_nanos())
    };
    let run_ext4_opt = || -> (u64, u128) {
        let t0 = Instant::now();
        let mut acc = 0u64;
        for &(s, e) in &queries {
            let hdr = parse_ext4_extent_header(&leaf_blk).unwrap();
            let start_idx = ext4_range_start_index(&leaf_blk, hdr.entries, s / bs);
            for i in start_idx..hdr.entries {
                let leaf = parse_ext4_extent_leaf(&leaf_blk, i).unwrap();
                let ext_start = leaf.logical_block * bs;
                if ext_start >= e {
                    break;
                }
                let ext_end = ext_start.saturating_add(leaf.block_count * bs);
                let ov_start = ext_start.max(s);
                let ov_end = ext_end.min(e);
                if ov_start < ov_end {
                    acc = acc.wrapping_add(leaf.phys_block * bs + (ov_start - ext_start));
                }
            }
        }
        (black_box(acc), t0.elapsed().as_nanos())
    };

    let mut ext4_a = [0u128; 2];
    let mut ext4_b = [0u128; 2];
    for p in 0..2 {
        let (acc_a, ns_a) = run_ext4_base();
        let (acc_b, ns_b) = run_ext4_opt();
        assert_eq!(acc_a, acc_b);
        ext4_a[p] = ns_a;
        ext4_b[p] = ns_b;
    }
    let ea = (ext4_a[0] + ext4_a[1]) as f64 / 2.0;
    let eb = (ext4_b[0] + ext4_b[1]) as f64 / 2.0;
    println!(
        "Ext4 10k 340-extent leaf seeks ABAB: baseline=[{:.3}ms, {:.3}ms] avg={:.3}ms ({:.1}ns/seek) | optimized=[{:.3}ms, {:.3}ms] avg={:.3}ms ({:.1}ns/seek) | speedup={:.2}x",
        ext4_a[0] as f64 / 1e6,
        ext4_a[1] as f64 / 1e6,
        ea / 1e6,
        ea / 10_000.0,
        ext4_b[0] as f64 / 1e6,
        ext4_b[1] as f64 / 1e6,
        eb / 1e6,
        eb / 10_000.0,
        ea / eb,
    );

    // (b) NTFS 1,000-entry directory child lookup (500 lookups): Vec<u16>+String baseline vs zero-alloc matcher.
    let ntfs_names: Vec<String> = (0..1_000)
        .map(|i| format!("WinSystemModule_{i:04}.dll"))
        .collect();
    let ntfs_entries: Vec<(u64, u8, bool, &str)> = ntfs_names
        .iter()
        .enumerate()
        .map(|(i, s)| (500 + i as u64, 1, false, s.as_str()))
        .collect();
    let ntfs_idx = build_ntfs_index_node(&ntfs_entries);
    let targets: Vec<String> = (0..500)
        .map(|i| format!("WINSYSTEMMODULE_{:04}.DLL", (i * 19 + 500) % 1000))
        .collect();

    let run_ntfs_base = || -> (u64, u128, usize) {
        let ((acc, ns), allocs, _) = measure_allocs(|| {
            let t0 = Instant::now();
            let mut acc = 0u64;
            for t in &targets {
                let (mref, _) = baseline_ntfs_index_find_child(&ntfs_idx, t, true).unwrap();
                acc = acc.wrapping_add(mref);
            }
            (black_box(acc), t0.elapsed().as_nanos())
        });
        (acc, ns, allocs)
    };
    let run_ntfs_opt = || -> (u64, u128, usize) {
        let ((acc, ns), allocs, _) = measure_allocs(|| {
            let t0 = Instant::now();
            let mut acc = 0u64;
            for t in &targets {
                let (mref, _) = ntfs_index_find_child(&ntfs_idx, t, true).unwrap();
                acc = acc.wrapping_add(mref);
            }
            (black_box(acc), t0.elapsed().as_nanos())
        });
        (acc, ns, allocs)
    };

    let mut ntfs_a = [0u128; 2];
    let mut ntfs_b = [0u128; 2];
    let mut ntfs_alloc_a = 0usize;
    let mut ntfs_alloc_b = 0usize;
    for p in 0..2 {
        let (acc_a, ns_a, aa) = run_ntfs_base();
        let (acc_b, ns_b, ab) = run_ntfs_opt();
        assert_eq!(acc_a, acc_b);
        ntfs_a[p] = ns_a;
        ntfs_b[p] = ns_b;
        ntfs_alloc_a = aa;
        ntfs_alloc_b = ab;
    }
    let na = (ntfs_a[0] + ntfs_a[1]) as f64 / 2.0;
    let nb = (ntfs_b[0] + ntfs_b[1]) as f64 / 2.0;
    println!(
        "NTFS 500 lookups in 1k-entry dir ABAB: baseline=[{:.3}ms, {:.3}ms] avg={:.3}ms ({} allocs) | optimized=[{:.3}ms, {:.3}ms] avg={:.3}ms ({} allocs) | speedup={:.2}x",
        ntfs_a[0] as f64 / 1e6,
        ntfs_a[1] as f64 / 1e6,
        na / 1e6,
        ntfs_alloc_a,
        ntfs_b[0] as f64 / 1e6,
        ntfs_b[1] as f64 / 1e6,
        nb / 1e6,
        ntfs_alloc_b,
        na / nb,
    );
}

// ---------------------------------------------------------------------------
// 4. FAT32, GPT, and AHCI Aligned-Interior DMA Parity, Fuzz, 0-Alloc & ABAB
// ---------------------------------------------------------------------------

fn build_lfn_slots(name: &str, csum: u8) -> Vec<[u8; 32]> {
    let mut units: Vec<u16> = name.encode_utf16().collect();
    let n_chunks = units.len().div_ceil(13);
    if !units.len().is_multiple_of(13) {
        units.push(0x0000);
        while !units.len().is_multiple_of(13) {
            units.push(0xFFFF);
        }
    }
    let offs = [1usize, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30];
    let mut out = Vec::with_capacity(n_chunks);
    for rev in (0..n_chunks).rev() {
        let mut e = [0u8; 32];
        e[0] = (rev + 1) as u8 | if rev + 1 == n_chunks { 0x40 } else { 0 };
        e[11] = 0x0F;
        e[13] = csum;
        let chunk = &units[rev * 13..(rev + 1) * 13];
        for (i, &o) in offs.iter().enumerate() {
            e[o..o + 2].copy_from_slice(&chunk[i].to_le_bytes());
        }
        out.push(e);
    }
    out
}

fn build_short_slot(short11: [u8; 11], attr: u8, first_cluster: u32, size: u32) -> [u8; 32] {
    let mut e = [0u8; 32];
    e[0..11].copy_from_slice(&short11);
    e[11] = attr;
    e[20..22].copy_from_slice(&((first_cluster >> 16) as u16).to_le_bytes());
    e[26..28].copy_from_slice(&((first_cluster & 0xFFFF) as u16).to_le_bytes());
    e[28..32].copy_from_slice(&size.to_le_bytes());
    e
}

fn baseline_fat32_decode_and_find(
    clusters: &[(u64, &[u8])],
    target: &str,
) -> Option<Fat32RawEntry> {
    let mut lfn_parts: Vec<(u8, String)> = Vec::new();
    let mut entries: Vec<(String, Fat32RawEntry)> = Vec::new();
    let offs = [1usize, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30];
    'outer: for &(base, cbuf) in clusters {
        let mut off = 0usize;
        while off + 32 <= cbuf.len() {
            let d = &cbuf[off..off + 32];
            if d[0] == 0x00 {
                break 'outer;
            }
            if d[0] == 0xE5 {
                lfn_parts.clear();
                off += 32;
                continue;
            }
            let attr = d[11];
            if attr == 0x0F {
                if (d[0] & 0x40) != 0 {
                    lfn_parts.clear();
                }
                let seq = d[0] & 0x3F;
                let mut units = Vec::new();
                for &o in &offs {
                    let ch = u16::from_le_bytes([d[o], d[o + 1]]);
                    if ch == 0x0000 || ch == 0xFFFF {
                        break;
                    }
                    units.push(ch);
                }
                lfn_parts.push((seq, String::from_utf16_lossy(&units)));
                off += 32;
                continue;
            }
            if (attr & 0x08) != 0 {
                lfn_parts.clear();
                off += 32;
                continue;
            }
            let name = if !lfn_parts.is_empty() {
                lfn_parts.sort_by_key(|p| p.0);
                let mut full = String::new();
                for (_, s) in lfn_parts.drain(..) {
                    full.push_str(&s);
                }
                full
            } else {
                let b = core::str::from_utf8(&d[0..8]).unwrap_or("").trim_end();
                let ext = core::str::from_utf8(&d[8..11]).unwrap_or("").trim_end();
                if ext.is_empty() {
                    String::from(b)
                } else {
                    format!("{b}.{ext}")
                }
            };
            if name != "." && name != ".." {
                let hi = u32::from(u16::from_le_bytes([d[20], d[21]]));
                let lo = u32::from(u16::from_le_bytes([d[26], d[27]]));
                entries.push((
                    name,
                    Fat32RawEntry {
                        is_dir: (attr & 0x10) != 0,
                        first_cluster: (hi << 16) | lo,
                        size: u32::from_le_bytes([d[28], d[29], d[30], d[31]]),
                        entry_disk_byte: base + off as u64,
                    },
                ));
            }
            off += 32;
        }
    }
    entries
        .into_iter()
        .find(|(n, _)| n.eq_ignore_ascii_case(target))
        .map(|(_, e)| e)
}

fn optimized_fat32_find(clusters: &[(u64, &[u8])], target: &str) -> Option<Fat32RawEntry> {
    let mut lfn = Fat32LfnAccum::new();
    for &(base, cbuf) in clusters {
        match fat32_find_entry_in_cluster(base, cbuf, &mut lfn, target) {
            Fat32DirSearch::Found(e) => return Some(e),
            Fat32DirSearch::EndOfDir => return None,
            Fat32DirSearch::Continue => {}
        }
    }
    None
}

#[test]
fn fat32_lfn_short_name_dir_search_and_cluster_runs_match_reference() {
    let mut raw_slots: Vec<[u8; 32]> = vec![
        // Standard "." and ".." entries (must be skipped).
        build_short_slot(*b".          ", 0x10, 2, 0),
        build_short_slot(*b"..         ", 0x10, 0, 0),
        // Volume label (must clear any preceding LFN fragments and be skipped).
        build_short_slot(*b"CRANOS_ESP ", 0x08, 0, 0),
        // Orphan LFN fragment (power loss before short entry) followed by a fresh 0x40 LFN start.
        build_lfn_slots("ORPHAN_GARBAGE_FRAGMENT.TMP", 0x11)[0],
    ];
    for s in build_lfn_slots("CranOS-Kernel-Candidate-v2026.efi", 0x22) {
        raw_slots.push(s);
    }
    raw_slots.push(build_short_slot(*b"CRANOS~1EFI", 0x20, 42, 18_432_000));
    // Deleted LFN + deleted short entry.
    let mut del_lfn = build_lfn_slots("DeletedConfig.cfg", 0x33)[0];
    del_lfn[0] = 0xE5;
    raw_slots.push(del_lfn);
    let mut del_short = build_short_slot(*b"DELETE~1CFG", 0x20, 50, 123);
    del_short[0] = 0xE5;
    raw_slots.push(del_short);
    // Pure 8.3 entries (with and without extension).
    raw_slots.push(build_short_slot(*b"LINUX   CFG", 0x20, 77, 1024));
    raw_slots.push(build_short_slot(*b"README     ", 0x20, 78, 512));
    raw_slots.push(build_short_slot(*b"EFI        ", 0x10, 80, 0));
    // Max-length 255-character LFN (20 chunks!).
    let max_name = format!("{}.bin", "A".repeat(251));
    for s in build_lfn_slots(&max_name, 0x44) {
        raw_slots.push(s);
    }
    raw_slots.push(build_short_slot(*b"AAAAAA~1BIN", 0x20, 99, 65_536));
    // Non-ASCII + surrogate pair LFN.
    for s in build_lfn_slots("Café-日本語-🚀.dat", 0x55) {
        raw_slots.push(s);
    }
    raw_slots.push(build_short_slot(*b"CAFE~1  DAT", 0x20, 105, 4096));

    // Split across TWO 512-byte clusters so the next multi-chunk LFN straddles the cluster boundary!
    while raw_slots.len() < 15 {
        raw_slots.push([0xE5; 32]);
    }
    // Pad to slot 15 (last slot of cluster 0 = 16 slots), placing LFN chunk 2 at slot 15
    // and LFN chunk 1 + short entry at slots 16..17 (cluster 1!).
    let cross_slots = build_lfn_slots("CrossClusterBoundaryFile.cfg", 0x66);
    assert!(cross_slots.len() >= 2);
    // Make sure slot 15 holds the first LFN slot of `cross_slots`.
    let need_pad = (16 - (raw_slots.len() % 16)) % 16;
    if need_pad > 1 {
        for _ in 0..(need_pad - 1) {
            raw_slots.push([0xE5; 32]);
        }
    }
    for s in cross_slots {
        raw_slots.push(s);
    }
    raw_slots.push(build_short_slot(*b"CROSSC~1CFG", 0x20, 120, 8192));
    // End-of-directory marker followed by a decoy entry that must NEVER be seen.
    raw_slots.push([0x00; 32]);
    raw_slots.push(build_short_slot(*b"DECOY   TXT", 0x20, 999, 999));

    let raw_bytes: Vec<u8> = raw_slots.iter().flat_map(|s| s.iter().copied()).collect();
    let cluster_bytes = 512usize;
    let mut padded = raw_bytes.clone();
    padded.resize(padded.len().next_multiple_of(cluster_bytes), 0);
    let clusters: Vec<(u64, &[u8])> = padded
        .chunks(cluster_bytes)
        .enumerate()
        .map(|(i, c)| (0x10_0000 + (i as u64) * 4096, c))
        .collect();

    let probes = [
        ".",
        "..",
        "CRANOS_ESP",
        "ORPHAN_GARBAGE_FRAGMENT.TMP",
        "cranos-kernel-candidate-v2026.efi",
        "CRANOS~1.EFI",
        "DeletedConfig.cfg",
        "linux.cfg",
        "LINUX.CFG",
        "readme",
        "efi",
        &max_name,
        &max_name.to_ascii_lowercase(),
        "CAFÉ-日本語-🚀.DAT",
        "crossclusterboundaryfile.cfg",
        "DECOY.TXT",
        "nonexistent.bin",
    ];
    for p in probes {
        assert_eq!(
            optimized_fat32_find(&clusters, p),
            baseline_fat32_decode_and_find(&clusters, p),
            "FAT32 parity mismatch for probe={p}"
        );
    }
    assert!(optimized_fat32_find(&clusters, "crossclusterboundaryfile.cfg").is_some());
    assert!(optimized_fat32_find(&clusters, "DECOY.TXT").is_none());
    assert!(optimized_fat32_find(&clusters, ".").is_none());
    assert!(optimized_fat32_find(&clusters, "..").is_none());

    // Verify 8.3 short-name matcher parity directly across edge cases (including UTF-8 targets).
    for raw in [
        *b"LINUX   CFG",
        *b"README     ",
        *b"A       B  ",
        *b"12345678XYZ",
    ] {
        let formatted = fat32_format_short_name(&raw);
        for probe in [
            formatted.as_str(),
            &formatted.to_ascii_lowercase(),
            "linux.cfg",
            "readme",
            "readme.",
            "éééééééé.xyz",
            "",
        ] {
            assert_eq!(
                fat32_short_name_eq_ignore_ascii_case(&raw, probe),
                formatted.eq_ignore_ascii_case(probe),
            );
        }
    }

    // Verify contiguous cluster-run coalescing (unbounded, capped, and u32::MAX no-wrap).
    let chain = [2u32, 3, 4, 5, 10, 11, 20, u32::MAX, 0, 1];
    let runs: Vec<_> = Fat32ClusterRunIter::new(&chain).collect();
    assert_eq!(
        runs,
        vec![
            Fat32ClusterRun {
                start_cluster: 2,
                count: 4
            },
            Fat32ClusterRun {
                start_cluster: 10,
                count: 2
            },
            Fat32ClusterRun {
                start_cluster: 20,
                count: 1
            },
            Fat32ClusterRun {
                start_cluster: u32::MAX,
                count: 1
            },
            Fat32ClusterRun {
                start_cluster: 0,
                count: 2
            },
        ]
    );
    let capped: Vec<_> = Fat32ClusterRunIter::with_max_run(&[2, 3, 4, 5, 6], 2).collect();
    assert_eq!(
        capped,
        vec![
            Fat32ClusterRun {
                start_cluster: 2,
                count: 2
            },
            Fat32ClusterRun {
                start_cluster: 4,
                count: 2
            },
            Fat32ClusterRun {
                start_cluster: 6,
                count: 1
            },
        ]
    );
    assert!(Fat32ClusterRunIter::new(&[]).next().is_none());
}

#[test]
fn gpt_header_entries_and_ahci_dma_transfer_plan_match_reference() {
    // 1. GPT header parsing + clamping + invalid magic rejection.
    let mut sec = [0u8; 512];
    assert!(parse_gpt_header(&sec).is_none());
    sec[0..8].copy_from_slice(b"EFI PART");
    sec[72..80].copy_from_slice(&2u64.to_le_bytes());
    sec[80..84].copy_from_slice(&128u32.to_le_bytes()); // clamped to 32
    sec[84..88].copy_from_slice(&128u32.to_le_bytes());
    let hdr = parse_gpt_header(&sec).unwrap();
    assert_eq!(hdr.part_lba, 2);
    assert_eq!(hdr.num_parts, 32);
    assert_eq!(hdr.entry_size, 128);

    // 2. All 7 GPT type GUID labels + partition entry fields + zero-alloc ASCII name push.
    let cases: &[([u8; 16], &str)] = &[
        (
            [
                0x28, 0x73, 0x2A, 0xC1, 0x1F, 0xF8, 0xD2, 0x11, 0xBA, 0x4B, 0x00, 0xA0, 0xC9, 0x3E,
                0xC9, 0x3B,
            ],
            "EFI System",
        ),
        (
            [
                0xAF, 0x3D, 0xC6, 0x0F, 0x83, 0x84, 0x72, 0x47, 0x8E, 0x79, 0x3D, 0x69, 0xD8, 0x47,
                0x7D, 0xE4,
            ],
            "Linux Data",
        ),
        (
            [
                0x6D, 0xFD, 0x57, 0x06, 0xAB, 0xA4, 0xC4, 0x43, 0x84, 0xE5, 0x09, 0x33, 0xC8, 0x4B,
                0x4F, 0x4F,
            ],
            "Linux Swap",
        ),
        (
            [
                0xA2, 0xA0, 0xD0, 0xEB, 0xE5, 0xB9, 0x33, 0x44, 0x87, 0xC0, 0x68, 0xB6, 0xB7, 0x26,
                0x99, 0xC7,
            ],
            "Windows/NTFS",
        ),
        (
            [
                0x16, 0xE3, 0xC9, 0xE3, 0x5C, 0x0B, 0xB8, 0x4D, 0x81, 0x7D, 0xF9, 0x2D, 0xF0, 0x02,
                0x15, 0xAE,
            ],
            "MS Reserved",
        ),
        (
            [
                0xA4, 0xBB, 0x94, 0xDE, 0xD1, 0x06, 0x40, 0x4D, 0xA1, 0x6A, 0xBF, 0xD5, 0x01, 0x79,
                0xD6, 0xAC,
            ],
            "Win Recovery",
        ),
        ([0x11; 16], "GPT Part"),
    ];
    assert!(parse_gpt_entry(&[0u8; 128]).is_none());
    for &(type_guid, expected_kind) in cases {
        let mut entry = [0u8; 128];
        entry[0..16].copy_from_slice(&type_guid);
        entry[16..32].copy_from_slice(&[0xAB; 16]);
        entry[32..40].copy_from_slice(&2048u64.to_le_bytes());
        entry[40..48].copy_from_slice(&4095u64.to_le_bytes());
        let name_utf16 = encode_utf16le("CranOS-ESP\u{00E9}!");
        entry[56..56 + name_utf16.len()].copy_from_slice(&name_utf16);
        let parsed = parse_gpt_entry(&entry).unwrap();
        assert_eq!(parsed.kind, expected_kind);
        assert_eq!(parsed.guid, [0xAB; 16]);
        assert_eq!(parsed.start_lba, 2048);
        assert_eq!(parsed.end_lba, 4095);
        assert_eq!(decode_gpt_type_guid(&type_guid), expected_kind);
        let mut name_out = String::new();
        gpt_entry_name_ascii_push(&entry, &mut name_out);
        assert_eq!(name_out, "CranOS-ESP!");
    }

    // 3. AHCI aligned-interior DMA transfer planner exact byte simulation over 500 random cases.
    let disk: Vec<u8> = (0..65_536usize)
        .map(|i| (i.wrapping_mul(37) ^ (i >> 5)) as u8)
        .collect();
    let mut rng = SplitMix64(0x5A5A_1234_ABCD_9876);
    for case in 0..500usize {
        let ss = if case % 3 == 0 { 4096usize } else { 512usize };
        let byte_off = (rng.next_u64() as usize % (disk.len() - 1)) as u64;
        let max_len = disk.len() - byte_off as usize;
        let len = (rng.next_u64() as usize) % (max_len + 1);
        let dst_phys = 0x20_0000u64 + (rng.next_u64() & 0xF);
        let dma_reachable = (case % 5) != 0;

        let plan = plan_sector_dma_transfer(byte_off, len, ss, dst_phys, dma_reachable);
        assert_eq!(
            plan.head_bytes + plan.aligned_sectors * ss + plan.tail_bytes,
            len
        );
        if plan.aligned_sectors > 0 {
            assert!(dma_reachable);
            assert_eq!((byte_off + plan.head_bytes as u64) % (ss as u64), 0);
            assert_eq!(
                plan.aligned_lba,
                (byte_off + plan.head_bytes as u64) / (ss as u64)
            );
            assert_eq!(plan.aligned_dst_off, plan.head_bytes);
            assert_eq!((dst_phys + plan.aligned_dst_off as u64) & 3, 0);
            assert!(plan.head_bytes < ss);
            assert!(plan.tail_bytes < ss);
        }

        // Execute the exact 3-part transfer and confirm 0 differing bytes vs direct slice copy.
        let mut out = vec![0u8; len];
        if plan.head_bytes > 0 {
            out[..plan.head_bytes]
                .copy_from_slice(&disk[byte_off as usize..byte_off as usize + plan.head_bytes]);
        }
        if plan.aligned_sectors > 0 {
            let src_start = (plan.aligned_lba as usize) * ss;
            let bytes = plan.aligned_sectors * ss;
            out[plan.aligned_dst_off..plan.aligned_dst_off + bytes]
                .copy_from_slice(&disk[src_start..src_start + bytes]);
        }
        if plan.tail_bytes > 0 {
            let tail_rel = plan.head_bytes + plan.aligned_sectors * ss;
            out[tail_rel..tail_rel + plan.tail_bytes].copy_from_slice(
                &disk[byte_off as usize + tail_rel..byte_off as usize + tail_rel + plan.tail_bytes],
            );
        }
        assert_eq!(out, &disk[byte_off as usize..byte_off as usize + len]);
    }

    // Explicit large unaligned read: 10 MiB + 17 B starting at 512 + 128 bounces ONLY 384 B + 145 B!
    let plan = plan_sector_dma_transfer(512 + 128, 10 * 1024 * 1024 + 17, 512, 0x400_0000, true);
    assert_eq!(plan.head_bytes, 384);
    assert_eq!(plan.aligned_lba, 2);
    assert_eq!(plan.aligned_sectors, 20_479);
    assert_eq!(plan.tail_bytes, 145);

    // Odd offset making interior dst_phys odd MUST fall back to bounce-all safely.
    let odd = plan_sector_dma_transfer(513, 64 * 1024, 512, 0x400_0000, true);
    assert_eq!(odd.aligned_sectors, 0);
    assert_eq!(odd.head_bytes, 64 * 1024);
}

#[test]
fn adversarial_1000_malformed_fat32_gpt_and_dma_probes_never_panic() {
    let mut rng = SplitMix64(0xFACE_B00C_1234_5678);
    let mut buf = vec![0u8; 512];
    let mut lfn = Fat32LfnAccum::new();
    let mut name_out = String::new();

    for probe in 0..1_000usize {
        let len = (rng.next_u64() as usize) % (buf.len() + 1);
        for chunk in buf[..len].chunks_mut(8) {
            let v = rng.next_u64().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
        // Inject occasional LFN attribute bytes and GPT magics with random seq/lengths.
        if probe % 3 == 0 && len >= 32 {
            buf[11] = 0x0F;
        }
        if probe % 5 == 0 && len >= 8 {
            buf[0..8].copy_from_slice(b"EFI PART");
        }
        let slice = &buf[..len];

        lfn.clear();
        let _ = fat32_find_entry_in_cluster(0, slice, &mut lfn, "LINUX.CFG");
        if !lfn.is_empty() {
            lfn.decode_into(&mut name_out);
            let _ = lfn.eq_ignore_ascii_case("Café-Test");
        }
        let _ = fat32_short_name_eq_ignore_ascii_case(slice, "LINUX.CFG");
        let _ = parse_gpt_header(slice);
        let _ = parse_gpt_entry(slice);
        name_out.clear();
        gpt_entry_name_ascii_push(slice, &mut name_out);

        let off = rng.next_u64();
        let xfer_len = (rng.next_u64() as usize) & 0x00FF_FFFF;
        let ss = match probe % 4 {
            0 => 0,
            1 => 512,
            2 => 4096,
            _ => 13,
        };
        let plan = plan_sector_dma_transfer(off, xfer_len, ss, rng.next_u64(), (probe & 1) == 0);
        assert_eq!(
            plan.head_bytes + plan.aligned_sectors * ss + plan.tail_bytes,
            xfer_len
        );
    }
}

#[test]
fn fat32_gpt_and_dma_hotpaths_perform_zero_heap_allocations_over_10000_ops() {
    // Build a 128-entry FAT32 LFN directory (256+ 32-byte slots across 256*32 = 8 KiB).
    let mut slots: Vec<[u8; 32]> = Vec::new();
    for i in 0..128u32 {
        let fname = format!("CranOS_BootAsset_Module_{i:04}.efi");
        for s in build_lfn_slots(&fname, (i as u8).wrapping_mul(17)) {
            slots.push(s);
        }
        let short = format!("ASSET{i:03}EFI");
        let mut s11 = [b' '; 11];
        s11.copy_from_slice(short.as_bytes());
        slots.push(build_short_slot(s11, 0x20, 100 + i, 4096 * (i + 1)));
    }
    slots.push([0x00; 32]);
    let dir_bytes: Vec<u8> = slots.iter().flat_map(|s| s.iter().copied()).collect();

    // Build a 64-cluster chain + valid GPT header & entry.
    let chain: Vec<u32> = (0..64u32)
        .map(|i| if i < 32 { 10 + i } else { 200 + (i - 32) })
        .collect();
    let mut gpt_hdr = [0u8; 512];
    gpt_hdr[0..8].copy_from_slice(b"EFI PART");
    gpt_hdr[72..80].copy_from_slice(&2u64.to_le_bytes());
    gpt_hdr[80..84].copy_from_slice(&32u32.to_le_bytes());
    gpt_hdr[84..88].copy_from_slice(&128u32.to_le_bytes());
    let mut gpt_ent = [0u8; 128];
    gpt_ent[0..16].copy_from_slice(&[
        0x28, 0x73, 0x2A, 0xC1, 0x1F, 0xF8, 0xD2, 0x11, 0xBA, 0x4B, 0x00, 0xA0, 0xC9, 0x3E, 0xC9,
        0x3B,
    ]);
    gpt_ent[32..40].copy_from_slice(&2048u64.to_le_bytes());
    gpt_ent[40..48].copy_from_slice(&1_048_575u64.to_le_bytes());

    let (checksum, allocs, bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        let mut lfn = Fat32LfnAccum::new();
        for i in 0..10_000u64 {
            lfn.clear();
            if let Fat32DirSearch::Found(e) = fat32_find_entry_in_cluster(
                0x10_0000,
                &dir_bytes,
                &mut lfn,
                "CRANOS_BOOTASSET_MODULE_0127.EFI",
            ) {
                acc = acc.wrapping_add(u64::from(e.first_cluster));
            }
            for run in Fat32ClusterRunIter::new(&chain) {
                acc = acc.wrapping_add(u64::from(run.start_cluster) + run.count as u64);
            }
            if let Some(h) = parse_gpt_header(&gpt_hdr) {
                acc = acc.wrapping_add(h.part_lba);
            }
            if let Some(e) = parse_gpt_entry(&gpt_ent) {
                acc = acc.wrapping_add(e.start_lba);
            }
            let p = plan_sector_dma_transfer(
                512 + (i % 4) * 128,
                1_048_576 + 17,
                512,
                0x400_0000,
                true,
            );
            acc = acc.wrapping_add(p.aligned_sectors as u64);
        }
        black_box(acc)
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        allocs, 0,
        "10,000 FAT32/GPT/DMA hot-path ops must do 0 heap allocations, got {allocs} ({bytes} B)"
    );
    assert_eq!(bytes, 0);
}

#[test]
#[ignore]
fn bench_fat32_and_storage_hotpaths_abab() {
    // 256-entry LFN+8.3 FAT32 directory across 4 KiB clusters; 500 lookups (baseline decode-all vs zero-alloc).
    let mut slots: Vec<[u8; 32]> = Vec::new();
    for i in 0..256u32 {
        let fname = format!("CranOS_Update_Artifact_Slot_{i:04}.efi");
        for s in build_lfn_slots(&fname, (i as u8).wrapping_mul(31)) {
            slots.push(s);
        }
        let short = format!("UPDT{i:04}EFI");
        let mut s11 = [b' '; 11];
        s11.copy_from_slice(short.as_bytes());
        slots.push(build_short_slot(s11, 0x20, 200 + i, 8192 * (i + 1)));
    }
    slots.push([0x00; 32]);
    let mut dir_bytes: Vec<u8> = slots.iter().flat_map(|s| s.iter().copied()).collect();
    dir_bytes.resize(dir_bytes.len().next_multiple_of(4096), 0);
    let clusters: Vec<(u64, &[u8])> = dir_bytes
        .chunks(4096)
        .enumerate()
        .map(|(i, c)| (0x20_0000 + (i as u64) * 4096, c))
        .collect();
    let targets: Vec<String> = (0..500)
        .map(|i| {
            format!(
                "CRANOS_UPDATE_ARTIFACT_SLOT_{:04}.EFI",
                (i * 23 + 128) % 256
            )
        })
        .collect();

    let run_fat32_base = || -> (u64, u128, usize) {
        let ((acc, ns), allocs, _) = measure_allocs(|| {
            let t0 = Instant::now();
            let mut acc = 0u64;
            for t in &targets {
                let e = baseline_fat32_decode_and_find(&clusters, t).unwrap();
                acc = acc.wrapping_add(u64::from(e.first_cluster));
            }
            (black_box(acc), t0.elapsed().as_nanos())
        });
        (acc, ns, allocs)
    };
    let run_fat32_opt = || -> (u64, u128, usize) {
        let ((acc, ns), allocs, _) = measure_allocs(|| {
            let t0 = Instant::now();
            let mut acc = 0u64;
            for t in &targets {
                let e = optimized_fat32_find(&clusters, t).unwrap();
                acc = acc.wrapping_add(u64::from(e.first_cluster));
            }
            (black_box(acc), t0.elapsed().as_nanos())
        });
        (acc, ns, allocs)
    };

    let mut fa = [0u128; 2];
    let mut fb = [0u128; 2];
    let mut fa_allocs = 0usize;
    let mut fb_allocs = 0usize;
    for p in 0..2 {
        let (acc_a, ns_a, aa) = run_fat32_base();
        let (acc_b, ns_b, ab) = run_fat32_opt();
        assert_eq!(acc_a, acc_b);
        fa[p] = ns_a;
        fb[p] = ns_b;
        fa_allocs = aa;
        fb_allocs = ab;
    }
    let avg_a = (fa[0] + fa[1]) as f64 / 2.0;
    let avg_b = (fb[0] + fb[1]) as f64 / 2.0;
    println!(
        "FAT32 500 lookups in 256-entry LFN dir ABAB: baseline=[{:.3}ms, {:.3}ms] avg={:.3}ms ({} allocs) | optimized=[{:.3}ms, {:.3}ms] avg={:.3}ms ({} allocs) | speedup={:.2}x",
        fa[0] as f64 / 1e6,
        fa[1] as f64 / 1e6,
        avg_a / 1e6,
        fa_allocs,
        fb[0] as f64 / 1e6,
        fb[1] as f64 / 1e6,
        avg_b / 1e6,
        fb_allocs,
        avg_a / avg_b,
    );
}

// ---------------------------------------------------------------------------
// 5. exFAT & ISO-9660 / Joliet / Rock Ridge / Ventoy Parity, Fuzz, 0-Alloc & ABAB
// ---------------------------------------------------------------------------

fn encode_utf16be(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for u in s.encode_utf16() {
        out.extend_from_slice(&u.to_be_bytes());
    }
    out
}

fn build_exfat_entry_set(
    name: &str,
    is_dir: bool,
    size: u64,
    valid_size: u64,
    first_cluster: u32,
    no_fat_chain: bool,
) -> Vec<[u8; 32]> {
    let units: Vec<u16> = name.encode_utf16().collect();
    let n_c1 = units.len().div_ceil(15).max(1);
    let sec_count = (1 + n_c1) as u8;
    let mut out = Vec::with_capacity(1 + sec_count as usize);

    // 0x85 File directory entry.
    let mut f = [0u8; 32];
    f[0] = 0x85;
    f[1] = sec_count;
    let attrs: u16 = if is_dir { 0x10 } else { 0x20 };
    f[4..6].copy_from_slice(&attrs.to_le_bytes());
    out.push(f);

    // 0xC0 Stream Extension entry.
    let mut st = [0u8; 32];
    st[0] = 0xC0;
    st[1] = if no_fat_chain { 0x03 } else { 0x01 };
    st[3] = units.len() as u8;
    st[8..16].copy_from_slice(&valid_size.to_le_bytes());
    st[20..24].copy_from_slice(&first_cluster.to_le_bytes());
    st[24..32].copy_from_slice(&size.to_le_bytes());
    out.push(st);

    // 0xC1 FileName entries (15 UTF-16LE chars each).
    for chunk_idx in 0..n_c1 {
        let mut nm = [0u8; 32];
        nm[0] = 0xC1;
        for k in 0..15 {
            let pos = chunk_idx * 15 + k;
            if pos >= units.len() {
                break;
            }
            nm[2 + k * 2..4 + k * 2].copy_from_slice(&units[pos].to_le_bytes());
        }
        out.push(nm);
    }
    out
}

fn baseline_exfat_decode_and_find(raw: &[u8], target: &str) -> Option<ExfatRawEntry> {
    let slots = raw.len() / 32;
    let mut entries: Vec<(String, ExfatRawEntry)> = Vec::new();
    let mut i = 0usize;
    while i < slots {
        let e = &raw[i * 32..(i + 1) * 32];
        if e[0] == 0x00 {
            break;
        }
        if e[0] == 0x85 {
            let sec = e[1] as usize;
            if sec >= 2 && i + sec < slots {
                let attrs = u16::from_le_bytes([e[4], e[5]]);
                let st = &raw[(i + 1) * 32..(i + 2) * 32];
                if st[0] == 0xC0 {
                    let no_chain = (st[1] & 0x02) != 0;
                    let name_len = st[3] as usize;
                    let valid_size = u64::from_le_bytes(st[8..16].try_into().unwrap());
                    let first_cl = u32::from_le_bytes(st[20..24].try_into().unwrap());
                    let size = u64::from_le_bytes(st[24..32].try_into().unwrap());
                    let mut units = Vec::with_capacity(name_len);
                    for s_idx in 2..=sec {
                        let nm = &raw[(i + s_idx) * 32..(i + s_idx + 1) * 32];
                        if nm[0] != 0xC1 {
                            break;
                        }
                        for k in 0..15 {
                            if units.len() >= name_len {
                                break;
                            }
                            units.push(u16::from_le_bytes([nm[2 + k * 2], nm[3 + k * 2]]));
                        }
                    }
                    let name = String::from_utf16_lossy(&units);
                    if !name.is_empty() {
                        entries.push((
                            name,
                            ExfatRawEntry {
                                is_dir: (attrs & 0x10) != 0,
                                size,
                                valid_size: valid_size.min(size),
                                first_cluster: first_cl,
                                no_fat_chain: no_chain,
                            },
                        ));
                    }
                }
                i += sec + 1;
                continue;
            }
        }
        i += 1;
    }
    entries
        .into_iter()
        .find(|(n, _)| n.eq_ignore_ascii_case(target))
        .map(|(_, e)| e)
}

fn build_iso_dir_record(ext_lba: u32, ext_len: u32, flags: u8, id: &[u8], su: &[u8]) -> Vec<u8> {
    let pad = usize::from(id.len().is_multiple_of(2));
    let rlen = 33 + id.len() + pad + su.len();
    assert!(rlen <= 255);
    let mut rec = vec![0u8; rlen];
    rec[0] = rlen as u8;
    rec[2..6].copy_from_slice(&ext_lba.to_le_bytes());
    rec[10..14].copy_from_slice(&ext_len.to_le_bytes());
    rec[25] = flags;
    rec[32] = id.len() as u8;
    rec[33..33 + id.len()].copy_from_slice(id);
    rec[33 + id.len() + pad..].copy_from_slice(su);
    rec
}

fn baseline_decode_utf16be(raw: &[u8]) -> String {
    let mut units = Vec::with_capacity(raw.len() / 2);
    for pair in raw.as_chunks::<2>().0 {
        units.push(u16::from_be_bytes(*pair));
    }
    let s = String::from_utf16_lossy(&units);
    String::from(s.split(';').next().unwrap_or(&s).trim_end_matches('.'))
}

fn baseline_iso_joliet_find(buf: &[u8], bs: usize, target: &str) -> Option<(u64, u64, bool)> {
    let mut pos = 0usize;
    let mut out: Vec<(String, u64, u64, bool)> = Vec::new();
    while pos < buf.len() {
        let rlen = buf[pos] as usize;
        if rlen == 0 {
            pos = ((pos / bs) + 1) * bs;
            continue;
        }
        if rlen < 34 || pos + rlen > buf.len() {
            break;
        }
        let rec = &buf[pos..pos + rlen];
        pos += rlen;
        let id_len = rec[32] as usize;
        if 33 + id_len > rlen {
            continue;
        }
        let id = &rec[33..33 + id_len];
        if id_len == 1 && (id[0] == 0 || id[0] == 1) {
            continue;
        }
        let ext_off = u64::from(u32::from_le_bytes(rec[2..6].try_into().unwrap())) * (bs as u64);
        let ext_len = u64::from(u32::from_le_bytes(rec[10..14].try_into().unwrap()));
        let is_dir = (rec[25] & 0x02) != 0;
        let name = baseline_decode_utf16be(id);
        if !name.is_empty() {
            out.push((name, ext_off, ext_len, is_dir));
        }
    }
    out.into_iter()
        .find(|(n, _, _, _)| n.eq_ignore_ascii_case(target))
        .map(|(_, o, l, d)| (o, l, d))
}

fn optimized_iso_joliet_find(buf: &[u8], bs: usize, target: &str) -> Option<(u64, u64, bool)> {
    let mut pos = 0usize;
    while pos < buf.len() {
        match parse_iso9660_dir_record(buf, pos, bs) {
            IsoRecordStep::End => break,
            IsoRecordStep::Skip(next) => pos = next,
            IsoRecordStep::Record(rec, next) => {
                pos = next;
                if iso9660_joliet_name_eq_ignore_ascii_case(rec.id, target) {
                    return Some((rec.ext_off, rec.ext_len, rec.is_dir));
                }
            }
        }
    }
    None
}

#[test]
fn exfat_dir_scanner_volume_label_and_cross_cluster_parity() {
    let mut slots: Vec<[u8; 32]> = Vec::new();
    // 0x83 Volume Label entry ("VENTOY_DATA").
    let mut lbl = [0u8; 32];
    lbl[0] = 0x83;
    let label_units: Vec<u16> = "VENTOY_DATA".encode_utf16().collect();
    lbl[1] = label_units.len() as u8;
    for (k, &u) in label_units.iter().enumerate() {
        lbl[2 + k * 2..4 + k * 2].copy_from_slice(&u.to_le_bytes());
    }
    slots.push(lbl);
    // Deleted 0x05 entry (ignored).
    let mut del = [0u8; 32];
    del[0] = 0x05;
    slots.push(del);
    // Normal files + directory + Unicode + 255-char filename + entry set crossing 512B cluster boundary!
    slots.extend(build_exfat_entry_set("cranos", true, 4096, 4096, 10, true));
    slots.extend(build_exfat_entry_set(
        "Qwen4-35B-A3B-Q4_K_M.gguf",
        false,
        21_000_000_000,
        20_000_000_000,
        42,
        true,
    ));
    slots.extend(build_exfat_entry_set(
        "Café-日本語-🚀.zim",
        false,
        5_000_000,
        5_000_000,
        77,
        false,
    ));
    // Pad so the next multi-slot entry set straddles slot 15 / slot 16 (512B boundary)!
    while slots.len() % 16 != 15 {
        slots.push([0x05; 32]);
    }
    slots.extend(build_exfat_entry_set(
        "CrossCluster_Ventoy_CranOS_Image.iso",
        false,
        900_000_000,
        900_000_000,
        120,
        false,
    ));
    // End marker + decoy entry after 0x00 (must never be seen).
    slots.push([0x00; 32]);
    slots.extend(build_exfat_entry_set("DECOY.BIN", false, 99, 99, 999, true));

    let mut raw: Vec<u8> = slots.iter().flat_map(|s| s.iter().copied()).collect();
    raw.resize(raw.len().next_multiple_of(512), 0);

    assert_eq!(
        exfat_find_volume_label(&raw).as_deref(),
        Some("VENTOY_DATA")
    );

    for probe in [
        "CRANOS",
        "qwen4-35b-a3b-q4_k_m.gguf",
        "CAFé-日本語-🚀.ZIM",
        "CAFÉ-日本語-🚀.ZIM",
        "crosscluster_ventoy_cranos_image.iso",
        "DECOY.BIN",
        "missing.txt",
    ] {
        let mut scanner = ExfatDirScanner::new();
        let mut opt = None;
        for chunk in raw.chunks(512) {
            match scanner.scan_cluster(chunk, probe) {
                ExfatDirSearch::Found(e) => {
                    opt = Some(e);
                    break;
                }
                ExfatDirSearch::EndOfDir => break,
                ExfatDirSearch::Continue => {}
            }
        }
        assert_eq!(
            opt,
            baseline_exfat_decode_and_find(&raw, probe),
            "exFAT parity mismatch for probe={probe}"
        );
    }
    let units: Vec<u16> = "Café-🚀.dat".encode_utf16().collect();
    assert_eq!(decode_utf16_units_fast(&units), "Café-🚀.dat");
    assert!(utf16_units_eq_ignore_ascii_case(&units, "CAFé-🚀.DAT"));
    assert!(!utf16_units_eq_ignore_ascii_case(&units, "CAFÉ-🚀.DAT"));
}

#[test]
fn iso9660_joliet_rock_ridge_and_ventoy_region_lookup_match_reference() {
    // 1. ISO-9660 ASCII `;1` and trailing `.` stripping + non-UTF-8 lossy match.
    assert!(iso9660_ascii_name_eq_ignore_ascii_case(
        b"VMLINUZ.;1",
        "vmlinuz"
    ));
    assert!(iso9660_ascii_name_eq_ignore_ascii_case(
        b"CRANOS.EFI;1",
        "cranos.efi"
    ));
    assert!(iso9660_ascii_name_eq_ignore_ascii_case(
        b"README..",
        "readme"
    ));
    assert!(!iso9660_ascii_name_eq_ignore_ascii_case(b";1", ""));
    assert!(iso9660_ascii_name_eq_ignore_ascii_case(
        b"A\xFFB;1",
        "a\u{FFFD}b"
    ));

    // 2. Joliet UTF-16BE decoding & zero-alloc matching parity (ASCII, Unicode, surrogate, ;1, trailing .).
    let joliet_samples: &[(&[u8], &str)] = &[
        (&encode_utf16be("Qwen4-35B.gguf;1"), "qwen4-35b.gguf"),
        (&encode_utf16be("README..;1"), "readme"),
        (
            &encode_utf16be("Café-日本語-🚀.zim;1"),
            "CAFÉ-日本語-🚀.ZIM",
        ),
        (
            &[0x00, b'A', 0xD8, 0x00, 0x00, b'B', 0x00, b';', 0x00, b'1'],
            "a\u{FFFD}b",
        ),
    ];
    for &(raw, probe) in joliet_samples {
        let base = baseline_decode_utf16be(raw);
        let fast = decode_iso9660_joliet_name(raw);
        assert_eq!(fast, base);
        assert_eq!(
            iso9660_joliet_name_eq_ignore_ascii_case(raw, probe),
            base.eq_ignore_ascii_case(probe),
            "Joliet mismatch for probe={probe}"
        );
    }

    // 3. Rock Ridge NM + CE extraction onto stack [u8; 256].
    let mut su = Vec::new();
    // NM fragment "CranOS-" (5 + 7 = 12 bytes)
    su.extend_from_slice(&[b'N', b'M', 12, 1, 0]);
    su.extend_from_slice(b"CranOS-");
    // CE pointing to block 50, offset 16, length 64 (28 bytes)
    let mut ce = [0u8; 28];
    ce[0] = b'C';
    ce[1] = b'E';
    ce[2] = 28;
    ce[3] = 1;
    ce[4..8].copy_from_slice(&50u32.to_le_bytes());
    ce[12..16].copy_from_slice(&16u32.to_le_bytes());
    ce[20..24].copy_from_slice(&64u32.to_le_bytes());
    su.extend_from_slice(&ce);

    let mut name_buf = [0u8; 256];
    let mut name_len = 0usize;
    let next_ce = iso9660_parse_rr_su_chunk(&su, 2048, &mut name_buf, &mut name_len);
    assert_eq!(next_ce, Some((50 * 2048 + 16, 64)));
    let mut su2 = Vec::new();
    su2.extend_from_slice(&[b'N', b'M', 5 + 8, 1, 0]);
    su2.extend_from_slice(b"Live.efi");
    su2.extend_from_slice(&[b'S', b'T', 4, 1]);
    let next_ce2 = iso9660_parse_rr_su_chunk(&su2, 2048, &mut name_buf, &mut name_len);
    assert_eq!(next_ce2, None);
    assert!(iso9660_rr_name_eq_ignore_ascii_case(
        &name_buf[..name_len],
        "cranos-live.efi"
    ));

    // 4. Multi-sector Joliet directory record scan with padding zeros + `.` / `..` markers.
    let mut dir = Vec::new();
    dir.extend_from_slice(&build_iso_dir_record(10, 2048, 0x02, &[0], &[]));
    dir.extend_from_slice(&build_iso_dir_record(10, 2048, 0x02, &[1], &[]));
    dir.extend_from_slice(&build_iso_dir_record(
        20,
        4096,
        0x02,
        &encode_utf16be("models"),
        &[],
    ));
    // Pad end of sector 0 with zeros; place next record in sector 1!
    dir.resize(2048, 0);
    dir.extend_from_slice(&build_iso_dir_record(
        100,
        65_536,
        0x00,
        &encode_utf16be("CranOS-Kernel.efi;1"),
        &[],
    ));
    dir.resize(4096, 0);

    for probe in ["MODELS", "cranos-kernel.efi", "missing"] {
        assert_eq!(
            optimized_iso_joliet_find(&dir, 2048, probe),
            baseline_iso_joliet_find(&dir, 2048, probe),
            "ISO dir mismatch for probe={probe}"
        );
    }

    // 5. Ventoy binary-search region lookup matches linear scan across gaps and boundaries.
    let regions = [
        (0u64, 0x10_0000u64, 4096u64),
        (4096, 0x90_0000, 8192),
        (20_000, 0xF0_0000, 4096),
    ];
    for probe in [
        0u64, 4095, 4096, 12_287, 12_288, 19_999, 20_000, 24_095, 24_096,
    ] {
        let lin = regions
            .iter()
            .copied()
            .find(|&(s, _, l)| probe >= s && probe < s + l);
        assert_eq!(find_ventoy_region(&regions, probe), lin);
    }
}

#[test]
fn adversarial_1000_malformed_exfat_and_iso9660_probes_never_panic() {
    let mut rng = SplitMix64(0x9988_7766_5544_3322);
    let mut buf = vec![0u8; 512];
    let mut rr_buf = [0u8; 256];

    for probe in 0..1_000usize {
        let len = (rng.next_u64() as usize) % (buf.len() + 1);
        for chunk in buf[..len].chunks_mut(8) {
            let v = rng.next_u64().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
        if probe % 3 == 0 && len >= 32 {
            buf[0] = 0x85;
            buf[1] = (rng.next_u64() & 0xFF) as u8;
        }
        let slice = &buf[..len];

        let mut scanner = ExfatDirScanner::new();
        let _ = scanner.scan_cluster(slice, "Qwen4.gguf");
        let _ = exfat_find_volume_label(slice);

        let _ = iso9660_ascii_name_eq_ignore_ascii_case(slice, "VMLINUZ");
        let _ = iso9660_joliet_name_eq_ignore_ascii_case(slice, "Café-🚀");
        let _ = decode_iso9660_joliet_name(slice);
        let mut rr_len = 0usize;
        let _ = iso9660_parse_rr_su_chunk(slice, 2048, &mut rr_buf, &mut rr_len);
        let _ = iso9660_rr_name_eq_ignore_ascii_case(&rr_buf[..rr_len], "CranOS.efi");

        let mut pos = 0usize;
        for _ in 0..64 {
            match parse_iso9660_dir_record(slice, pos, if probe % 5 == 0 { 0 } else { 2048 }) {
                IsoRecordStep::End => break,
                IsoRecordStep::Skip(n) | IsoRecordStep::Record(_, n) => pos = n,
            }
        }
    }
}

#[test]
fn exfat_and_iso9660_hot_lookups_perform_zero_heap_allocations_over_10000_ops() {
    // 64-entry exFAT directory buffer.
    let mut exfat_slots: Vec<[u8; 32]> = Vec::new();
    for i in 0..64u32 {
        let name = format!("CranOS_Model_Shard_{i:04}.gguf");
        exfat_slots.extend(build_exfat_entry_set(
            &name,
            false,
            1_000_000,
            1_000_000,
            10 + i,
            true,
        ));
    }
    exfat_slots.push([0x00; 32]);
    let exfat_bytes: Vec<u8> = exfat_slots.iter().flat_map(|s| s.iter().copied()).collect();

    // 64-entry Joliet ISO-9660 directory across 2048B sectors.
    let mut iso_dir = Vec::new();
    for i in 0..64u32 {
        let rec = build_iso_dir_record(
            100 + i,
            4096,
            0x00,
            &encode_utf16be(&format!("CranOS_Asset_{i:04}.dat;1")),
            &[],
        );
        if (iso_dir.len() % 2048) + rec.len() > 2048 {
            iso_dir.resize(iso_dir.len().next_multiple_of(2048), 0);
        }
        iso_dir.extend_from_slice(&rec);
    }
    iso_dir.resize(iso_dir.len().next_multiple_of(2048), 0);

    let regions: Vec<(u64, u64, u64)> = (0..64u64)
        .map(|i| (i * 65_536, 0x100_0000 + i * 131_072, 65_536))
        .collect();

    let (checksum, allocs, bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..10_000u64 {
            let mut scanner = ExfatDirScanner::new();
            if let ExfatDirSearch::Found(e) =
                scanner.scan_cluster(&exfat_bytes, "CRANOS_MODEL_SHARD_0063.GGUF")
            {
                acc = acc.wrapping_add(u64::from(e.first_cluster));
            }
            if let Some((off, _, _)) =
                optimized_iso_joliet_find(&iso_dir, 2048, "CRANOS_ASSET_0063.DAT")
            {
                acc = acc.wrapping_add(off);
            }
            if let Some((_, disk_s, _)) = find_ventoy_region(&regions, (i * 4096) % (64 * 65_536)) {
                acc = acc.wrapping_add(disk_s);
            }
        }
        black_box(acc)
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        allocs, 0,
        "10,000 exFAT+ISO9660+Ventoy hot-path ops must do 0 heap allocs, got {allocs} ({bytes} B)"
    );
    assert_eq!(bytes, 0);
}

#[test]
#[ignore]
fn bench_exfat_and_iso9660_hotpaths_abab() {
    // (a) exFAT 500 lookups in 256-entry directory: baseline decode-all vs zero-alloc ExfatDirScanner.
    let mut exfat_slots: Vec<[u8; 32]> = Vec::new();
    for i in 0..256u32 {
        let name = format!("Ventoy_CranOS_Bundle_{i:04}.gguf");
        exfat_slots.extend(build_exfat_entry_set(
            &name,
            false,
            4_000_000,
            4_000_000,
            100 + i,
            true,
        ));
    }
    exfat_slots.push([0x00; 32]);
    let exfat_raw: Vec<u8> = exfat_slots.iter().flat_map(|s| s.iter().copied()).collect();
    let exfat_targets: Vec<String> = (0..500)
        .map(|i| format!("VENTOY_CRANOS_BUNDLE_{:04}.GGUF", (i * 17 + 100) % 256))
        .collect();

    let mut ex_a = [0u128; 2];
    let mut ex_b = [0u128; 2];
    let mut ex_aa = 0usize;
    let mut ex_ab = 0usize;
    for p in 0..2 {
        let ((acc_a, ns_a), aa, _) = measure_allocs(|| {
            let t0 = Instant::now();
            let mut acc = 0u64;
            for t in &exfat_targets {
                let e = baseline_exfat_decode_and_find(&exfat_raw, t).unwrap();
                acc = acc.wrapping_add(u64::from(e.first_cluster));
            }
            (black_box(acc), t0.elapsed().as_nanos())
        });
        let ((acc_b, ns_b), ab, _) = measure_allocs(|| {
            let t0 = Instant::now();
            let mut acc = 0u64;
            for t in &exfat_targets {
                let mut sc = ExfatDirScanner::new();
                let ExfatDirSearch::Found(e) = sc.scan_cluster(&exfat_raw, t) else {
                    panic!("expected exFAT hit");
                };
                acc = acc.wrapping_add(u64::from(e.first_cluster));
            }
            (black_box(acc), t0.elapsed().as_nanos())
        });
        assert_eq!(acc_a, acc_b);
        ex_a[p] = ns_a;
        ex_b[p] = ns_b;
        ex_aa = aa;
        ex_ab = ab;
    }
    let avg_exa = (ex_a[0] + ex_a[1]) as f64 / 2.0;
    let avg_exb = (ex_b[0] + ex_b[1]) as f64 / 2.0;
    println!(
        "exFAT 500 lookups in 256-entry dir ABAB: baseline=[{:.3}ms, {:.3}ms] avg={:.3}ms ({} allocs) | optimized=[{:.3}ms, {:.3}ms] avg={:.3}ms ({} allocs) | speedup={:.2}x",
        ex_a[0] as f64 / 1e6,
        ex_a[1] as f64 / 1e6,
        avg_exa / 1e6,
        ex_aa,
        ex_b[0] as f64 / 1e6,
        ex_b[1] as f64 / 1e6,
        avg_exb / 1e6,
        ex_ab,
        avg_exa / avg_exb,
    );

    // (b) ISO-9660 Joliet 500 lookups in 256-entry directory: baseline decode-all vs zero-alloc scan.
    let mut iso_dir = Vec::new();
    for i in 0..256u32 {
        let rec = build_iso_dir_record(
            200 + i,
            8192,
            0x00,
            &encode_utf16be(&format!("CranOS_LiveAsset_{i:04}.bin;1")),
            &[],
        );
        if (iso_dir.len() % 2048) + rec.len() > 2048 {
            iso_dir.resize(iso_dir.len().next_multiple_of(2048), 0);
        }
        iso_dir.extend_from_slice(&rec);
    }
    iso_dir.resize(iso_dir.len().next_multiple_of(2048), 0);
    let iso_targets: Vec<String> = (0..500)
        .map(|i| format!("CRANOS_LIVEASSET_{:04}.BIN", (i * 19 + 128) % 256))
        .collect();

    let mut iso_a = [0u128; 2];
    let mut iso_b = [0u128; 2];
    let mut iso_aa = 0usize;
    let mut iso_ab = 0usize;
    for p in 0..2 {
        let ((acc_a, ns_a), aa, _) = measure_allocs(|| {
            let t0 = Instant::now();
            let mut acc = 0u64;
            for t in &iso_targets {
                let (o, _, _) = baseline_iso_joliet_find(&iso_dir, 2048, t).unwrap();
                acc = acc.wrapping_add(o);
            }
            (black_box(acc), t0.elapsed().as_nanos())
        });
        let ((acc_b, ns_b), ab, _) = measure_allocs(|| {
            let t0 = Instant::now();
            let mut acc = 0u64;
            for t in &iso_targets {
                let (o, _, _) = optimized_iso_joliet_find(&iso_dir, 2048, t).unwrap();
                acc = acc.wrapping_add(o);
            }
            (black_box(acc), t0.elapsed().as_nanos())
        });
        assert_eq!(acc_a, acc_b);
        iso_a[p] = ns_a;
        iso_b[p] = ns_b;
        iso_aa = aa;
        iso_ab = ab;
    }
    let avg_ia = (iso_a[0] + iso_a[1]) as f64 / 2.0;
    let avg_ib = (iso_b[0] + iso_b[1]) as f64 / 2.0;
    println!(
        "ISO-9660 Joliet 500 lookups in 256-entry dir ABAB: baseline=[{:.3}ms, {:.3}ms] avg={:.3}ms ({} allocs) | optimized=[{:.3}ms, {:.3}ms] avg={:.3}ms ({} allocs) | speedup={:.2}x",
        iso_a[0] as f64 / 1e6,
        iso_a[1] as f64 / 1e6,
        avg_ia / 1e6,
        iso_aa,
        iso_b[0] as f64 / 1e6,
        iso_b[1] as f64 / 1e6,
        avg_ib / 1e6,
        iso_ab,
        avg_ia / avg_ib,
    );
}
