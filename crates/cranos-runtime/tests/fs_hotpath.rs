use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use cranos_runtime::fs_hotpath::{
    EXT4_EXT_MAGIC, NtfsAttrIter, NtfsDataRun, NtfsDataRunIter, apply_ntfs_usa_fixup,
    decode_ntfs_data_runs_into, decode_utf16le_fast, decode_utf16le_into, ext4_range_start_index,
    ext4_upper_bound, find_ext4_dir_entry_in_block, ntfs_index_find_child,
    ntfs_non_resident_run_slice, ntfs_resident_payload, parse_ext4_extent_header,
    parse_ext4_extent_idx, parse_ext4_extent_leaf, push_coalesced_disk_extent, utf16le_eq_ascii,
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
