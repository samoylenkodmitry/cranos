use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use cranos_runtime::fs_hotpath::fat32_format_short_name;
use cranos_runtime::snapshot_store_init::format_size_human;
use cranos_runtime::storage_fs_hotpath::{
    ContainerEtcMarkers, ContainerRootMarkers, Ext4DirEntryIter, NtfsIndexEntryIter,
    NvmeControllerHealthRef, NvmeSmartDecoded, PathComponents, TextPreviewWindow,
    ascii_contains_ignore_case, fat32_decode_lfn_sequence_into, fat32_format_short_name_into,
    find_ext4_dir_entry_multi_block, is_preferred_fat32_data_label, parse_ntfs_volume_path,
    peek_gguf_metadata_borrowed, scan_ext4_etc_markers, scan_ext4_root_markers, trim_nvme_ascii,
    write_disk_full_message_into, write_disk_low_space_message_into, write_fat32_full_path_into,
    write_fat32_summary_line_into, write_found_programs_toast_into, write_ntfs_summary_line_into,
    write_ntfs_text_preview_into, write_numbered_text_lines_into, write_nvme_error_log_into,
    write_nvme_self_test_log_body_into, write_nvme_smart_alert_into, write_nvme_smart_and_gpt_into,
};

// ============================================================================
// Thread-Isolated Counting Global Allocator
// ============================================================================

struct CountingAlloc;

static TRACKED_TID: AtomicU64 = AtomicU64::new(0);
static NEXT_TID: AtomicU64 = AtomicU64::new(1);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static REALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

std::thread_local! {
    static LOCAL_TID: u64 = NEXT_TID.fetch_add(1, Ordering::Relaxed);
}

fn current_tid() -> u64 {
    LOCAL_TID.with(|id| *id)
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let tracked = TRACKED_TID.load(Ordering::Relaxed);
        if tracked != 0 && tracked == current_tid() {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let tracked = TRACKED_TID.load(Ordering::Relaxed);
        if tracked != 0 && tracked == current_tid() {
            REALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

static ALLOC_MEASUREMENT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    let _guard = ALLOC_MEASUREMENT_LOCK.lock().unwrap();
    let tid = current_tid();
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    REALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    TRACKED_TID.store(tid, Ordering::SeqCst);
    let result = f();
    TRACKED_TID.store(0, Ordering::SeqCst);
    (
        result,
        ALLOC_COUNT.load(Ordering::SeqCst),
        REALLOC_COUNT.load(Ordering::SeqCst),
        ALLOC_BYTES.load(Ordering::SeqCst),
    )
}

// ============================================================================
// Fixture Builders
// ============================================================================

fn build_ext4_dir_block(entries: &[(u32, &[u8])], block_size: usize) -> Vec<u8> {
    let mut blk = vec![0u8; block_size];
    let mut pos = 0usize;
    for (idx, &(ino, name)) in entries.iter().enumerate() {
        let min_len = (8 + name.len()).next_multiple_of(4);
        let rec_len = if idx + 1 == entries.len() {
            block_size - pos
        } else {
            min_len
        };
        blk[pos..pos + 4].copy_from_slice(&ino.to_le_bytes());
        blk[pos + 4..pos + 6].copy_from_slice(&(rec_len as u16).to_le_bytes());
        blk[pos + 6] = name.len() as u8;
        blk[pos + 7] = 1;
        blk[pos + 8..pos + 8 + name.len()].copy_from_slice(name);
        pos += rec_len;
    }
    blk
}

fn build_gguf_header(name: &str, arch: &str) -> Vec<u8> {
    let mut hdr = Vec::with_capacity(512);
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&0u64.to_le_bytes());
    hdr.extend_from_slice(&2u64.to_le_bytes());
    let push_kv = |dst: &mut Vec<u8>, k: &[u8], v: &[u8]| {
        dst.extend_from_slice(&(k.len() as u64).to_le_bytes());
        dst.extend_from_slice(k);
        dst.extend_from_slice(&8u32.to_le_bytes());
        dst.extend_from_slice(&(v.len() as u64).to_le_bytes());
        dst.extend_from_slice(v);
    };
    push_kv(&mut hdr, b"general.name", name.as_bytes());
    push_kv(&mut hdr, b"general.architecture", arch.as_bytes());
    hdr
}

fn build_fat32_lfn_entries(name: &str) -> Vec<[u8; 32]> {
    let units: Vec<u16> = name.encode_utf16().collect();
    let chunks = units.len().div_ceil(13).max(1);
    let offs = [1usize, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30];
    let mut entries = Vec::with_capacity(chunks);
    for seq in (1..=chunks).rev() {
        let mut e = [0u8; 32];
        e[0] = (seq as u8) | if seq == chunks { 0x40 } else { 0 };
        e[11] = 0x0F;
        let base = (seq - 1) * 13;
        for (slot, &off) in offs.iter().enumerate() {
            let idx = base + slot;
            let val: u16 = if idx < units.len() {
                units[idx]
            } else if idx == units.len() {
                0x0000
            } else {
                0xFFFF
            };
            e[off..off + 2].copy_from_slice(&val.to_le_bytes());
        }
        entries.push(e);
    }
    entries
}

fn build_ntfs_index_node(items: &[(u64, u8, bool, u64, &str)]) -> Vec<u8> {
    let mut body = Vec::new();
    for &(mft_ref, ns, is_dir, size, name) in items {
        let utf16: Vec<u16> = name.encode_utf16().collect();
        let key_len = 66 + utf16.len() * 2;
        let entry_len = (16 + key_len).next_multiple_of(8);
        let mut e = vec![0u8; entry_len];
        e[0..8].copy_from_slice(&mft_ref.to_le_bytes());
        e[8..10].copy_from_slice(&(entry_len as u16).to_le_bytes());
        e[10..12].copy_from_slice(&(key_len as u16).to_le_bytes());
        let k = &mut e[16..16 + key_len];
        k[48..56].copy_from_slice(&size.to_le_bytes());
        let flags: u32 = if is_dir { 0x1000_0000 } else { 0x20 };
        k[56..60].copy_from_slice(&flags.to_le_bytes());
        k[64] = utf16.len() as u8;
        k[65] = ns;
        for (i, u) in utf16.iter().enumerate() {
            k[66 + i * 2..66 + i * 2 + 2].copy_from_slice(&u.to_le_bytes());
        }
        body.extend_from_slice(&e);
    }
    // Append INDEX_ENTRY_END
    let mut end_ent = [0u8; 16];
    end_ent[8..10].copy_from_slice(&16u16.to_le_bytes());
    end_ent[12..16].copy_from_slice(&2u32.to_le_bytes());
    body.extend_from_slice(&end_ent);

    let total_sz = 16 + body.len();
    let mut node = Vec::with_capacity(total_sz);
    node.extend_from_slice(&16u32.to_le_bytes()); // entries_off
    node.extend_from_slice(&(total_sz as u32).to_le_bytes()); // total_sz
    node.extend_from_slice(&(total_sz as u32).to_le_bytes()); // alloc_sz
    node.extend_from_slice(&0u32.to_le_bytes());
    node.extend_from_slice(&body);
    node
}

fn build_nvme_smart_page(
    crit: u8,
    temp_c: i32,
    spare: u8,
    spare_th: u8,
    wear: u8,
    media_err: u64,
    err_logs: u64,
) -> [u8; 512] {
    let mut b = [0u8; 512];
    b[0] = crit;
    let temp_k = (temp_c + 273) as u16;
    b[1..3].copy_from_slice(&temp_k.to_le_bytes());
    b[3] = spare;
    b[4] = spare_th;
    b[5] = wear;
    b[32..40].copy_from_slice(&4_000_000u64.to_le_bytes());
    b[48..56].copy_from_slice(&2_500_000u64.to_le_bytes());
    b[112..120].copy_from_slice(&180u64.to_le_bytes());
    b[128..136].copy_from_slice(&3200u64.to_le_bytes());
    b[144..152].copy_from_slice(&4u64.to_le_bytes());
    b[160..168].copy_from_slice(&media_err.to_le_bytes());
    b[176..184].copy_from_slice(&err_logs.to_le_bytes());
    b
}

fn build_nvme_error_log() -> [u8; 1024] {
    let mut raw = [0u8; 1024];
    // Slot 0: active error
    let e0 = &mut raw[0..64];
    e0[0..8].copy_from_slice(&7u64.to_le_bytes());
    e0[8..10].copy_from_slice(&1u16.to_le_bytes()); // sqid
    e0[10..12].copy_from_slice(&0x42u16.to_le_bytes()); // cmdid
    let raw_status: u16 = ((0x02u16 << 8) | 0x81u16) << 1; // sct=2, sc=0x81
    e0[12..14].copy_from_slice(&raw_status.to_le_bytes());
    e0[14..16].copy_from_slice(&0x10u16.to_le_bytes()); // param_loc
    e0[16..24].copy_from_slice(&0x1234_5678u64.to_le_bytes()); // lba
    e0[24..28].copy_from_slice(&1u32.to_le_bytes()); // nsid
    raw
}

fn build_nvme_self_test_log() -> [u8; 564] {
    let mut b = [0u8; 564];
    b[0] = 0; // idle
    b[1] = 0;
    for r in 0..8usize {
        b[4 + r * 28] = 0x0F; // unused
    }
    // Rec 0: short PASS
    let r0 = &mut b[4..32];
    r0[0] = 1 << 4; // short + PASS
    r0[1] = 0;
    r0[2] = 0;
    r0[4..12].copy_from_slice(&1234u64.to_le_bytes());
    // Rec 1: extended FAIL with valid fail_lba
    let r1 = &mut b[32..60];
    r1[0] = (2 << 4) | 7; // extended + FAIL-SEGMENT
    r1[1] = 3;
    r1[2] = 0x02;
    r1[4..12].copy_from_slice(&1235u64.to_le_bytes());
    r1[16..24].copy_from_slice(&0xDEAD_BEEFu64.to_le_bytes());
    b
}

// ============================================================================
// Baseline Reference Implementations (for Parity & ABAB Benchmarks)
// ============================================================================

fn baseline_ext4_list_dir(data: &[u8], bs: usize) -> Vec<(String, u32)> {
    let mut out = Vec::new();
    let bs = bs.max(1024);
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let entry_ino =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        let rec_len = u16::from_le_bytes([data[pos + 4], data[pos + 5]]) as usize;
        let name_len = data[pos + 6] as usize;
        if rec_len < 8 || pos + rec_len > data.len() {
            let next_blk = (pos / bs + 1) * bs;
            if next_blk >= data.len() {
                break;
            }
            pos = next_blk;
            continue;
        }
        if entry_ino != 0
            && name_len > 0
            && pos + 8 + name_len <= data.len()
            && let Ok(name) = core::str::from_utf8(&data[pos + 8..pos + 8 + name_len])
            && name != "."
            && name != ".."
        {
            out.push((String::from(name), entry_ino));
        }
        pos += rec_len;
    }
    out
}

fn baseline_fat32_lfn_decode(entries: &[[u8; 32]]) -> String {
    let mut lfn_parts: Vec<(u8, String)> = Vec::new();
    let offs = [1usize, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30];
    for d in entries {
        if d[0] == 0x00 || d[0] == 0xE5 {
            lfn_parts.clear();
            continue;
        }
        if d[11] == 0x0F {
            if d[0] & 0x40 != 0 {
                lfn_parts.clear();
            }
            let seq = d[0] & 0x3F;
            let mut seg = String::new();
            for &o in &offs {
                let ch = u16::from_le_bytes([d[o], d[o + 1]]);
                if ch == 0x0000 || ch == 0xFFFF {
                    break;
                }
                if let Some(c) = char::from_u32(u32::from(ch)) {
                    seg.push(c);
                }
            }
            lfn_parts.push((seq, seg));
        }
    }
    lfn_parts.sort_by_key(|p| p.0);
    let mut full = String::new();
    for (_, s) in lfn_parts {
        full.push_str(&s);
    }
    full
}

fn baseline_nvme_smart_and_gpt(
    entries: &[NvmeControllerHealthRef<'_>],
    disk_count: usize,
    gpt: &str,
) -> String {
    let le_u128_lo = |bytes: &[u8]| -> u64 { u64::from_le_bytes(bytes[..8].try_into().unwrap()) };
    if entries.is_empty() {
        return String::from("no NVMe controllers present");
    }
    let mut out = format!(
        "NVMe SMART & Storage Audit ({} ctrl / {} ns):\n",
        entries.len(),
        disk_count
    );
    for c in entries {
        if let Some((state, _)) = c.unavailable_state {
            out.push_str(&format!(
                "  [nvme{}] '{}' sn='{}' state={state}\n",
                c.index, c.model, c.serial
            ));
            continue;
        }
        out.push_str(&format!(
            "  [nvme{}] {:02x}:{:02x}.{} '{}' fw='{}' sn='{}'\n",
            c.index, c.pci_loc.0, c.pci_loc.1, c.pci_loc.2, c.model, c.firmware, c.serial
        ));
        if let Some(b) = c.smart {
            let crit = b[0];
            let temp_k = u16::from_le_bytes([b[1], b[2]]);
            let temp_c = (temp_k as i32) - 273;
            let spare = b[3];
            let spare_th = b[4];
            let used_pct = b[5];
            let read_gib = (le_u128_lo(&b[32..48]) as u128 * 512_000) / (1024 * 1024 * 1024);
            let write_gib = (le_u128_lo(&b[48..64]) as u128 * 512_000) / (1024 * 1024 * 1024);
            let power_cycles = le_u128_lo(&b[112..128]);
            let power_hrs = le_u128_lo(&b[128..144]);
            let unsafe_sd = le_u128_lo(&b[144..160]);
            let media_err = le_u128_lo(&b[160..176]);
            let err_logs = le_u128_lo(&b[176..192]);
            out.push_str(&format!(
                "    SMART: crit={:#x} temp={}C spare={}% (thr {}%) wear={}% | read={}GiB written={}GiB | hrs={} cyc={} unsafe={} media_err={} err_log={}\n",
                crit, temp_c, spare, spare_th, used_pct, read_gib, write_gib, power_hrs, power_cycles, unsafe_sd, media_err, err_logs
            ));
        } else {
            out.push_str("    SMART: unavailable\n");
        }
    }
    out.push_str(gpt);
    out
}

fn baseline_nvme_error_log(entries: &[NvmeControllerHealthRef<'_>]) -> String {
    let le_u128_lo = |bytes: &[u8]| -> u64 { u64::from_le_bytes(bytes[..8].try_into().unwrap()) };
    if entries.is_empty() {
        return String::from("no NVMe controllers present");
    }
    let mut out = String::from("NVMe Error Information Log (Admin Log Page 0x01):\n");
    for c in entries {
        if c.unavailable_state.is_some() {
            continue;
        }
        out.push_str(&format!("  [nvme{}] '{}':\n", c.index, c.model));
        let Some(raw) = c.error_log else {
            out.push_str("    error log page 0x01 unavailable\n");
            continue;
        };
        let mut shown = 0usize;
        for idx in 0..16usize {
            let e = &raw[idx * 64..(idx + 1) * 64];
            let err_cnt = le_u128_lo(&e[0..8]);
            if err_cnt == 0 {
                continue;
            }
            let sqid = u16::from_le_bytes([e[8], e[9]]);
            let cmdid = u16::from_le_bytes([e[10], e[11]]);
            let status = u16::from_le_bytes([e[12], e[13]]) >> 1;
            let sc = status & 0xFF;
            let sct = (status >> 8) & 0x7;
            let param_loc = u16::from_le_bytes([e[14], e[15]]);
            let lba = le_u128_lo(&e[16..24]);
            let nsid = u32::from_le_bytes([e[24], e[25], e[26], e[27]]);
            out.push_str(&format!(
                "    #{} cnt={} ns={} lba={:#x} ({}) sct={} sc={:#04x} sq={} cid={} loc={:#x}\n",
                idx, err_cnt, nsid, lba, lba, sct, sc, sqid, cmdid, param_loc
            ));
            shown += 1;
        }
        if shown == 0 {
            out.push_str("    0 logged error entries\n");
        }
    }
    out
}

// ============================================================================
// 1. Ext4 Path, Multi-Block Dir, Container Markers, GGUF, and Text Parity
// ============================================================================

#[test]
fn ext4_dir_path_gguf_and_text_bit_exact_parity() {
    // 1a. PathComponents parity (inline & >32 overflow)
    let deep = (0..40)
        .map(|i| format!("d{i}"))
        .collect::<Vec<_>>()
        .join("/");
    for path in [
        "",
        "/",
        "///a//./b/../c/d/",
        "../../../etc/./hosts",
        "/usr/lib/firmware/nvidia",
        deep.as_str(),
    ] {
        let mut expected: Vec<&str> = Vec::new();
        for part in path.split('/') {
            if part.is_empty() || part == "." {
                continue;
            }
            if part == ".." {
                expected.pop();
            } else {
                expected.push(part);
            }
        }
        assert_eq!(PathComponents::parse(path).as_slice(), expected.as_slice());
    }

    // 1b. Multi-block ext4 dir scanning & container markers
    let mut root_buf = build_ext4_dir_block(
        &[
            (2, b"."),
            (2, b".."),
            (0, b"deleted"),
            (11, b"lost+found"),
            (12, b"apps"),
            (13, b"etc"),
        ],
        4096,
    );
    root_buf.extend_from_slice(&build_ext4_dir_block(
        &[(14, b"vfs_ro"), (15, b"cran-open-v1"), (16, b"usr")],
        4096,
    ));

    let base_entries = baseline_ext4_list_dir(&root_buf, 4096);
    let iter_entries: Vec<(String, u32)> = Ext4DirEntryIter::new(&root_buf, 4096)
        .filter_map(|(ino, n)| Some((String::from(core::str::from_utf8(n).ok()?), ino)))
        .collect();
    assert_eq!(iter_entries, base_entries);
    assert_eq!(
        find_ext4_dir_entry_multi_block(&root_buf, 4096, b"vfs_ro"),
        Some(14)
    );
    assert_eq!(
        find_ext4_dir_entry_multi_block(&root_buf, 4096, b"missing"),
        None
    );
    assert_eq!(
        scan_ext4_root_markers(&root_buf, 4096),
        ContainerRootMarkers {
            apps_ino: Some(12),
            etc_ino: Some(13),
            has_cran_open_v1: true,
            has_windows_folder: false,
        }
    );
    root_buf.extend_from_slice(&build_ext4_dir_block(&[(17, b"prefix")], 4096));
    assert!(scan_ext4_root_markers(&root_buf, 4096).has_windows_folder);

    let etc_buf = build_ext4_dir_block(
        &[
            (13, b"."),
            (2, b".."),
            (20, b"cran-guest"),
            (21, b"cran-home-v1"),
            (22, b"cran-audio-v1"),
            (23, b"cran-vfs-ro-v1"),
            (24, b"cran-venus-core"),
            (25, b"cran-vr-audio"),
            (26, b"passwd"),
        ],
        4096,
    );
    assert_eq!(
        scan_ext4_etc_markers(&etc_buf, 4096),
        ContainerEtcMarkers {
            is_guest: true,
            has_home: true,
            has_audio: true,
            has_vfs_ro: true,
            has_venus_core: true,
            has_vr_audio: true,
        }
    );

    // 1c. Case-insensitive ASCII substring search
    for (h, n) in [
        ("Qwen3.5-35B-A3B.gguf", "qwen"),
        ("Qwen3.5-35B-A3B.gguf", "A3B.GGUF"),
        ("Qwen3.5-35B-A3B.gguf", "llama"),
        ("short", "longer_needle"),
        ("anything", ""),
        ("ERROR: nvme0 timeout", "NVME0"),
    ] {
        assert_eq!(
            ascii_contains_ignore_case(h, n),
            h.to_ascii_lowercase().contains(&n.to_ascii_lowercase())
        );
    }

    // 1d. GGUF header metadata peeking
    let hdr = build_gguf_header("  Qwen3.5-35B  ", " qwen3moe ");
    assert_eq!(
        peek_gguf_metadata_borrowed(&hdr),
        ("Qwen3.5-35B", "qwen3moe")
    );
    assert_eq!(peek_gguf_metadata_borrowed(b"NOT_GGUF"), ("", ""));

    // 1e. Numbered text line streaming parity
    let sample_text = (1..=30)
        .map(|i| format!("line number {i} payload"))
        .collect::<Vec<_>>()
        .join("\n");
    for (start_line, max_lines, max_bytes) in
        [(1usize, 20usize, 4096usize), (5, 10, 120), (100, 10, 1024)]
    {
        let mut expected = String::new();
        let skip = start_line.saturating_sub(1);
        for (idx, line) in sample_text
            .lines()
            .skip(skip)
            .take(max_lines.clamp(1, 200))
            .enumerate()
        {
            let entry = format!("{}: {}\n", skip + idx + 1, line);
            if expected.len() + entry.len() > max_bytes {
                expected.push_str("...[truncated]\n");
                break;
            }
            expected.push_str(&entry);
        }
        if expected.is_empty() {
            expected.push_str("(empty or past end of file)");
        }
        let mut got = String::new();
        write_numbered_text_lines_into(
            &sample_text,
            TextPreviewWindow {
                start_line,
                max_lines,
                max_bytes,
            },
            "...[truncated]\n",
            Some("(empty or past end of file)"),
            &mut got,
        );
        assert_eq!(got, expected);
    }
}

// ============================================================================
// 2. FAT32 & NTFS Bit-Exact Parity
// ============================================================================

#[test]
fn fat32_and_ntfs_bit_exact_parity() {
    // 2a. FAT32 label matching, full path, short name, LFN decode, summary line
    for lbl in [
        "CRANOS",
        " cranOs ",
        "cranOS_data",
        "CRANOSDATA",
        "ESP",
        "WIN11",
    ] {
        let up = lbl.trim().to_ascii_uppercase();
        let expected = matches!(up.as_str(), "CRANOS" | "CRANOS_DATA" | "CRANOSDATA");
        assert_eq!(is_preferred_fat32_data_label(lbl), expected);
    }

    let mut out = String::new();
    write_fat32_full_path_into("esp", 0, " /EFI//cranos/LINUX.CFG ", &mut out);
    assert_eq!(out, "/esp0/EFI/cranos/LINUX.CFG");

    for raw11 in [
        b"LINUX   CFG",
        b"README     ",
        b"BOOTX64 EFI",
        b"A       B  ",
    ] {
        out.clear();
        fat32_format_short_name_into(raw11, &mut out);
        assert_eq!(out, fat32_format_short_name(raw11));
    }

    for name in [
        "VeryLongFilenameForCranOSBootstrap.efi",
        "日本語_file_name.bin",
        "short.txt",
    ] {
        let entries = build_fat32_lfn_entries(name);
        out.clear();
        fat32_decode_lfn_sequence_into(&entries, &mut out);
        assert_eq!(out, baseline_fat32_lfn_decode(&entries));
        assert_eq!(out, name);
    }

    out.clear();
    write_fat32_summary_line_into(&[(0, 1)], &[(1, 2), (2, 1)], &mut out);
    assert_eq!(
        out,
        "1 FAT32 ESP(s) esp0(nvme0p1) | 2 data: data0(nvme1p2) data1(nvme2p1)"
    );

    out.clear();
    write_fat32_summary_line_into(&[], &[], &mut out);
    assert_eq!(out, "no FAT32 volume mounted");

    // 2b. NTFS index iterator, path parser, summary line, lossy text preview
    let node = build_ntfs_index_node(&[
        (5, 1, true, 0, "."),
        (3, 1, false, 0, "$Volume"),
        (42, 2, false, 1024, "CYBERP~1.EXE"),
        (42, 1, false, 1024, "Cyberpunk2077.exe"),
        (43, 1, true, 0, "SteamLibrary"),
    ]);
    let seen: Vec<(u64, u8, bool, u64)> = NtfsIndexEntryIter::new(&node, true)
        .map(|e| (e.mft_ref, e.namespace, e.is_dir, e.real_size))
        .collect();
    assert_eq!(
        seen,
        vec![(42, 2, false, 1024), (42, 1, false, 1024), (43, 1, true, 0)]
    );

    assert_eq!(parse_ntfs_volume_path("/ntfs"), Ok((None, "/")));
    assert_eq!(
        parse_ntfs_volume_path("/ntfs0/Windows/System32"),
        Ok((Some(0), "/Windows/System32"))
    );
    assert_eq!(
        parse_ntfs_volume_path("ntfs2:/Steam/steamapps"),
        Ok((Some(2), "/Steam/steamapps"))
    );
    assert_eq!(
        parse_ntfs_volume_path("/ntfs/ntfs1/Games"),
        Ok((Some(1), "/Games"))
    );
    assert!(parse_ntfs_volume_path("/ext4/foo").is_err());

    out.clear();
    write_ntfs_summary_line_into(&[(0, 3, "Windows"), (1, 1, "")], &mut out);
    assert_eq!(
        out,
        "2 NTFS vol(s): ntfs0('Windows',nvme0p3) ntfs1(nvme1p1)"
    );

    let raw_bytes = b"line one\ninvalid \xFF\x80 utf8\nthird line\n";
    let text_lossy = String::from_utf8_lossy(raw_bytes);
    let mut expected_preview = String::from("NTFS file /ntfs0/log.txt (35 B):\n");
    for (idx, line) in text_lossy.lines().enumerate() {
        expected_preview.push_str(&format!("{}: {}\n", idx + 1, line));
    }
    let mut lossy_scratch = String::new();
    out.clear();
    write_ntfs_text_preview_into(
        "/ntfs0/log.txt",
        35,
        raw_bytes,
        TextPreviewWindow {
            start_line: 1,
            max_lines: 50,
            max_bytes: 4096,
        },
        &mut lossy_scratch,
        &mut out,
    );
    assert_eq!(out, expected_preview);
}

// ============================================================================
// 3. NVMe Identify / SMART / Error Log / Self-Test & Disk Message Parity
// ============================================================================

#[test]
fn nvme_and_disk_messages_bit_exact_parity() {
    assert_eq!(trim_nvme_ascii(b"  1B2QEXM7  \0\0"), "1B2QEXM7");
    assert_eq!(
        trim_nvme_ascii(b"Samsung 990 PRO\xFFgarbage"),
        "Samsung 990 PRO"
    );

    let smart_ok = build_nvme_smart_page(0, 42, 100, 10, 3, 0, 0);
    let smart_warn = build_nvme_smart_page(0, 74, 80, 10, 82, 0, 2);
    let smart_crit = build_nvme_smart_page(0x04, 55, 5, 10, 95, 3, 9);
    let err_log = build_nvme_error_log();
    let empty_err_log = [0u8; 1024];

    let decoded = NvmeSmartDecoded::parse(&smart_ok).unwrap();
    assert_eq!(decoded.temp_c, 42);
    assert_eq!(decoded.spare, 100);
    assert_eq!(decoded.media_err, 0);

    let entries = [
        NvmeControllerHealthRef {
            index: 0,
            pci_loc: (1, 0, 0),
            model: "Samsung SSD 990 PRO 2TB",
            firmware: "4B2QJXD7",
            serial: "S73WNJ0X123456",
            unavailable_state: None,
            smart: Some(&smart_ok),
            error_log: Some(&empty_err_log),
        },
        NvmeControllerHealthRef {
            index: 1,
            pci_loc: (2, 0, 0),
            model: "WD_BLACK SN850X",
            firmware: "620361WD",
            serial: "WDS200T2X0E",
            unavailable_state: None,
            smart: Some(&smart_warn),
            error_log: Some(&err_log),
        },
        NvmeControllerHealthRef {
            index: 2,
            pci_loc: (3, 0, 0),
            model: "Failing SSD",
            firmware: "0.1",
            serial: "FAIL001",
            unavailable_state: None,
            smart: Some(&smart_crit),
            error_log: None,
        },
        NvmeControllerHealthRef {
            index: 3,
            pci_loc: (4, 0, 0),
            model: "Offline SSD",
            firmware: "1.0",
            serial: "OFF001",
            unavailable_state: Some(("recovering", false)),
            smart: None,
            error_log: None,
        },
    ];

    let mut out = String::new();
    write_nvme_smart_and_gpt_into(&entries, 4, "  Disk 0...\n", &mut out);
    assert_eq!(
        out,
        baseline_nvme_smart_and_gpt(&entries, 4, "  Disk 0...\n")
    );

    out.clear();
    write_nvme_error_log_into(&entries, &mut out);
    assert_eq!(out, baseline_nvme_error_log(&entries));

    for (entry, prefix) in [
        (&entries[0], "[OK]"),
        (&entries[1], "[WARN]"),
        (&entries[2], "[CRITICAL]"),
        (&entries[3], "[CRITICAL]"),
    ] {
        out.clear();
        write_nvme_smart_alert_into(entry, &mut out);
        assert!(out.starts_with(prefix), "got={out}");
    }

    let st_log = build_nvme_self_test_log();
    out.clear();
    write_nvme_self_test_log_body_into(&st_log, &mut out);
    assert_eq!(
        out,
        "    current: idle (0%)\n    rec#0: type=short result=PASS seg=0 poh=1234h\n    rec#1: type=extended result=FAIL-SEGMENT seg=3 poh=1235h fail_lba=0xdeadbeef\n"
    );

    // Disk toast & low-space message parity
    for (n, expected) in [
        (0, "Found 0 programs"),
        (1, "Found 1 program"),
        (7, "Found 7 programs"),
    ] {
        out.clear();
        write_found_programs_toast_into(n, &mut out);
        assert_eq!(out, expected);
    }
    for free in [
        0u64,
        512 * 1024,
        64 << 20,
        1 << 30,
        (15 << 30) / 10,
        250 << 30,
    ] {
        out.clear();
        write_disk_low_space_message_into("Main Disk", free, &mut out);
        assert_eq!(
            out,
            format!(
                "Main Disk has {} left. Programs cannot save on a full disk.",
                format_size_human(free)
            )
        );
    }
    out.clear();
    write_disk_full_message_into("Main Disk", &mut out);
    assert_eq!(out, "Main Disk is full. Delete files or empty the trash.");
}

// ============================================================================
// 4. Zero-Allocation Steady-State Proof (10,000 Ops Each -> (0, 0, 0))
// ============================================================================

#[test]
fn zero_alloc_steady_state_10000_ops() {
    let root_buf = build_ext4_dir_block(
        &[
            (2, b"."),
            (2, b".."),
            (12, b"apps"),
            (13, b"etc"),
            (14, b"vfs_ro"),
            (15, b"cran-open-v1"),
        ],
        4096,
    );
    let etc_buf = build_ext4_dir_block(
        &[
            (20, b"cran-guest"),
            (21, b"cran-home-v1"),
            (22, b"cran-vfs-ro-v1"),
        ],
        4096,
    );
    let gguf_hdr = build_gguf_header("Qwen3.5-35B", "qwen3moe");
    let (_, a, r, b) = measure_allocs(|| {
        for _ in 0..10_000 {
            let comps = PathComponents::parse("/usr/lib/firmware/nvidia/../nvidia/570");
            let found = find_ext4_dir_entry_multi_block(&root_buf, 4096, b"vfs_ro");
            let rm = scan_ext4_root_markers(&root_buf, 4096);
            let em = scan_ext4_etc_markers(&etc_buf, 4096);
            let hit = ascii_contains_ignore_case("CranOS_NVMe_ErrorLog_0x01", "nvme_errorlog");
            let gg = peek_gguf_metadata_borrowed(&gguf_hdr);
            black_box((comps.as_slice().len(), found, rm, em, hit, gg));
        }
    });
    assert_eq!((a, r, b), (0, 0, 0), "ext4 hot paths allocated");

    let lfn_entries = build_fat32_lfn_entries("VeryLongCranOSBootImage.efi");
    let mut out = String::with_capacity(4096);
    let (_, a, r, b) = measure_allocs(|| {
        for _ in 0..10_000 {
            out.clear();
            fat32_decode_lfn_sequence_into(&lfn_entries, &mut out);
            fat32_format_short_name_into(b"BOOTX64 EFI", &mut out);
            write_fat32_full_path_into("esp", 0, "/EFI/cranos/LINUX.CFG", &mut out);
            write_fat32_summary_line_into(&[(0, 1)], &[(1, 2)], &mut out);
            let pref = is_preferred_fat32_data_label("CRANOS_DATA");
            black_box((out.len(), pref));
        }
    });
    assert_eq!((a, r, b), (0, 0, 0), "fat32 hot paths allocated");

    let ntfs_node = build_ntfs_index_node(&[
        (42, 1, false, 1024, "Cyberpunk2077.exe"),
        (43, 1, true, 0, "SteamLibrary"),
    ]);
    let raw_ntfs_text = b"boot ok\ngame shader cache warmed\n";
    let mut lossy_scratch = String::with_capacity(256);
    let (_, a, r, b) = measure_allocs(|| {
        for _ in 0..10_000 {
            let count = NtfsIndexEntryIter::new(&ntfs_node, true).count();
            let parsed = parse_ntfs_volume_path("/ntfs0/Steam/steamapps/common");
            out.clear();
            write_ntfs_summary_line_into(&[(0, 3, "Windows")], &mut out);
            write_ntfs_text_preview_into(
                "/ntfs0/log.txt",
                33,
                raw_ntfs_text,
                TextPreviewWindow {
                    start_line: 1,
                    max_lines: 10,
                    max_bytes: 1024,
                },
                &mut lossy_scratch,
                &mut out,
            );
            black_box((count, parsed.is_ok(), out.len()));
        }
    });
    assert_eq!((a, r, b), (0, 0, 0), "ntfs hot paths allocated");

    let smart_ok = build_nvme_smart_page(0, 44, 100, 10, 2, 0, 0);
    let err_log = build_nvme_error_log();
    let st_log = build_nvme_self_test_log();
    let nvme_entries = [NvmeControllerHealthRef {
        index: 0,
        pci_loc: (1, 0, 0),
        model: "Samsung SSD 990 PRO 2TB",
        firmware: "4B2QJXD7",
        serial: "S73WNJ0X123456",
        unavailable_state: None,
        smart: Some(&smart_ok),
        error_log: Some(&err_log),
    }];
    let (_, a, r, b) = measure_allocs(|| {
        for _ in 0..10_000 {
            let fw = trim_nvme_ascii(b"4B2QJXD7\0\0  ");
            out.clear();
            write_nvme_smart_and_gpt_into(&nvme_entries, 1, "  Disk 0\n", &mut out);
            write_nvme_smart_alert_into(&nvme_entries[0], &mut out);
            write_nvme_error_log_into(&nvme_entries, &mut out);
            write_nvme_self_test_log_body_into(&st_log, &mut out);
            write_found_programs_toast_into(3, &mut out);
            write_disk_low_space_message_into("Main Disk", 1500 << 20, &mut out);
            write_disk_full_message_into("Main Disk", &mut out);
            black_box((fw.len(), out.len()));
        }
    });
    assert_eq!((a, r, b), (0, 0, 0), "nvme/disk hot paths allocated");
}

// ============================================================================
// 5. Adversarial Probes (600+ Malformed Inputs -> 0 Panics)
// ============================================================================

#[test]
fn adversarial_probes_600_plus_zero_panics() {
    let mut probes = 0usize;
    let mut out = String::new();

    // 5a. 160 corrupt FAT32 LFN sequences (bad seq, lone surrogates, short slices)
    for i in 0u16..160 {
        let mut entry = [0u8; 32];
        entry[0] = (i & 0xFF) as u8;
        entry[11] = if i % 5 == 0 { 0x00 } else { 0x0F };
        // Inject lone UTF-16 surrogates (0xD800..0xDFFF) and garbage
        let unit: u16 = 0xD800 + (i * 17) % 0x0800;
        entry[1..3].copy_from_slice(&unit.to_le_bytes());
        entry[3..5].copy_from_slice(&(0xDC00u16 ^ i).to_le_bytes());
        out.clear();
        fat32_decode_lfn_sequence_into(&[entry], &mut out);
        out.clear();
        fat32_format_short_name_into(&entry[..(i as usize % 12)], &mut out);
        probes += 1;
    }

    // 5b. 160 hostile NTFS index nodes & paths
    for i in 0usize..160 {
        let mut buf = vec![0u8; i.min(128)];
        if buf.len() >= 16 {
            buf[0..4].copy_from_slice(&((i * 7) as u32).to_le_bytes());
            buf[4..8].copy_from_slice(&((i * 13) as u32).to_le_bytes());
        }
        if buf.len() >= 32 {
            buf[24..26].copy_from_slice(&((i % 9) as u16).to_le_bytes()); // bad entry_len 0..8
            buf[26..28].copy_from_slice(&255u16.to_le_bytes()); // oversized key_len
        }
        let _ = NtfsIndexEntryIter::new(&buf, i % 2 == 0).count();
        let bad_path = format!("/ntfs{}/../../\0bad_{i}", "9".repeat((i % 25) + 1));
        let _ = parse_ntfs_volume_path(&bad_path);
        probes += 1;
    }

    // 5c. 160 malformed ext4 dir blocks & GGUF headers
    for i in 0usize..160 {
        let mut buf = vec![0u8; (i * 11).min(512)];
        if buf.len() >= 8 {
            buf[0..4].copy_from_slice(&((i as u32) + 1).to_le_bytes());
            let rec_len = match i % 4 {
                0 => 0u16,
                1 => 3u16,
                2 => u16::MAX,
                _ => 12u16,
            };
            buf[4..6].copy_from_slice(&rec_len.to_le_bytes());
            buf[6] = 255; // overflowing name_len
        }
        let _ = find_ext4_dir_entry_multi_block(&buf, i % 3 * 512, b"target");
        let _ = scan_ext4_root_markers(&buf, i % 2 * 4096);
        let _ = scan_ext4_etc_markers(&buf, 0);

        let mut gguf = b"GGUF".to_vec();
        gguf.resize(24 + (i % 64), (i & 0xFF) as u8);
        let _ = peek_gguf_metadata_borrowed(&gguf);
        probes += 1;
    }

    // 5d. 160 malformed NVMe identify / SMART / error-log / self-test buffers
    for i in 0usize..160 {
        let mut raw = vec![(i as u8).wrapping_mul(37); i * 4];
        if !raw.is_empty() {
            raw[0] = 0xFF; // invalid UTF-8 lead byte
        }
        let _ = trim_nvme_ascii(&raw);
        let _ = NvmeSmartDecoded::parse(&raw);
        out.clear();
        write_nvme_self_test_log_body_into(&raw, &mut out);
        let c = NvmeControllerHealthRef {
            index: i,
            pci_loc: (0, 0, 0),
            model: "M",
            firmware: "F",
            serial: "S",
            unavailable_state: None,
            smart: None,
            error_log: Some(&raw),
        };
        out.clear();
        write_nvme_error_log_into(&[c], &mut out);
        probes += 1;
    }

    assert!(
        probes >= 600,
        "expected >=600 adversarial probes, ran {probes}"
    );
}

// ============================================================================
// 6. Paired ABAB `--release` Benchmarks (Fast, Runs in Debug & Release)
// ============================================================================

#[test]
fn paired_abab_release_benchmarks() {
    let scale = if cfg!(debug_assertions) { 1 } else { 20 };

    struct BenchRow {
        name: &'static str,
        a1_us: f64,
        b1_us: f64,
        a2_us: f64,
        b2_us: f64,
        base_allocs: usize,
        base_bytes: usize,
        opt_allocs: usize,
        opt_bytes: usize,
    }

    fn run_abab(
        name: &'static str,
        mut baseline: impl FnMut(),
        mut optimized: impl FnMut(),
    ) -> BenchRow {
        baseline();
        optimized();

        let ((), ba, br, bb) = measure_allocs(&mut baseline);
        let ((), oa, or, ob) = measure_allocs(&mut optimized);

        let t = Instant::now();
        baseline();
        let a1_us = t.elapsed().as_secs_f64() * 1e6;

        let t = Instant::now();
        optimized();
        let b1_us = t.elapsed().as_secs_f64() * 1e6;

        let t = Instant::now();
        baseline();
        let a2_us = t.elapsed().as_secs_f64() * 1e6;

        let t = Instant::now();
        optimized();
        let b2_us = t.elapsed().as_secs_f64() * 1e6;

        BenchRow {
            name,
            a1_us,
            b1_us,
            a2_us,
            b2_us,
            base_allocs: ba + br,
            base_bytes: bb,
            opt_allocs: oa + or,
            opt_bytes: ob,
        }
    }

    let mut rows = Vec::new();

    // 1. Ext4 container root/etc scan + grep substring search
    {
        let root_buf = build_ext4_dir_block(
            &[
                (2, b"."),
                (2, b".."),
                (10, b"bin"),
                (11, b"lib"),
                (12, b"apps"),
                (13, b"etc"),
                (14, b"vfs_ro"),
                (15, b"cran-open-v1"),
                (16, b"usr"),
                (17, b"var"),
            ],
            4096,
        );
        let etc_buf = build_ext4_dir_block(
            &[
                (20, b"cran-guest"),
                (21, b"cran-home-v1"),
                (22, b"cran-audio-v1"),
                (23, b"cran-vfs-ro-v1"),
                (24, b"cran-venus-core"),
                (25, b"cran-vr-audio"),
                (26, b"hosts"),
                (27, b"resolv.conf"),
            ],
            4096,
        );
        let lines = [
            "INFO [kernel] booted cleanly in 120ms",
            "WARN [nvme0] temperature spike detected on controller 0",
            "INFO [desktop] compositor frame 144Hz steady",
            "ERR [storage] SMART critical warning cleared",
        ];
        let iters = 250 * scale;
        rows.push(run_abab(
            "ext4_container_scan_and_grep",
            || {
                for _ in 0..iters {
                    let root = baseline_ext4_list_dir(&root_buf, 4096);
                    let apps = root.iter().find(|(n, _)| n == "apps").map(|(_, i)| *i);
                    let etc = baseline_ext4_list_dir(&etc_buf, 4096);
                    let guest = etc.iter().any(|(n, _)| n == "cran-guest");
                    let pat = "nvme0".to_ascii_lowercase();
                    let hits = lines
                        .iter()
                        .filter(|l| l.to_ascii_lowercase().contains(&pat))
                        .count();
                    black_box((apps, guest, hits));
                }
            },
            || {
                for _ in 0..iters {
                    let rm = scan_ext4_root_markers(&root_buf, 4096);
                    let em = scan_ext4_etc_markers(&etc_buf, 4096);
                    let hits = lines
                        .iter()
                        .filter(|l| ascii_contains_ignore_case(l, "nvme0"))
                        .count();
                    black_box((rm.apps_ino, em.is_guest, hits));
                }
            },
        ));
    }

    // 2. FAT32 LFN decode + short name + label check + full path
    {
        let lfn = build_fat32_lfn_entries("CranOS_Persistent_Snapshot_Ledger_01.dat");
        let mut out = String::with_capacity(256);
        let iters = 500 * scale;
        rows.push(run_abab(
            "fat32_lfn_decode_and_path",
            || {
                for _ in 0..iters {
                    let name = baseline_fat32_lfn_decode(&lfn);
                    let short = fat32_format_short_name(b"BOOTX64 EFI");
                    let pref = matches!(
                        "CRANOS_DATA".trim().to_ascii_uppercase().as_str(),
                        "CRANOS" | "CRANOS_DATA" | "CRANOSDATA"
                    );
                    let mut p = format!("/esp{}", 0);
                    for part in "/EFI/cranos/LINUX.CFG".split('/').filter(|s| !s.is_empty()) {
                        p.push('/');
                        p.push_str(part);
                    }
                    black_box((name.len(), short.len(), pref, p.len()));
                }
            },
            || {
                for _ in 0..iters {
                    out.clear();
                    fat32_decode_lfn_sequence_into(&lfn, &mut out);
                    fat32_format_short_name_into(b"BOOTX64 EFI", &mut out);
                    let pref = is_preferred_fat32_data_label("CRANOS_DATA");
                    write_fat32_full_path_into("esp", 0, "/EFI/cranos/LINUX.CFG", &mut out);
                    black_box((out.len(), pref));
                }
            },
        ));
    }

    // 3. NTFS text preview & summary streaming
    {
        let raw_text = (1..=40)
            .map(|i| format!("ntfs_game_asset_{i}: shader_blob_{i}.dxil loaded ok"))
            .collect::<Vec<_>>()
            .join("\n");
        let raw_bytes = raw_text.as_bytes();
        let mut lossy = String::with_capacity(raw_bytes.len());
        let mut out = String::with_capacity(4096);
        let iters = 250 * scale;
        rows.push(run_abab(
            "ntfs_text_preview_and_summary",
            || {
                for _ in 0..iters {
                    let text = String::from_utf8_lossy(raw_bytes);
                    let mut s =
                        format!("NTFS file {} ({} B):\n", "/ntfs0/game.log", raw_bytes.len());
                    for (idx, line) in text.lines().take(40).enumerate() {
                        let next = format!("{}: {}\n", idx + 1, line);
                        if s.len() + next.len() > 4096 {
                            s.push_str("... [truncated]\n");
                            break;
                        }
                        s.push_str(&next);
                    }
                    black_box(s.len());
                }
            },
            || {
                for _ in 0..iters {
                    out.clear();
                    write_ntfs_text_preview_into(
                        "/ntfs0/game.log",
                        raw_bytes.len() as u64,
                        raw_bytes,
                        TextPreviewWindow {
                            start_line: 1,
                            max_lines: 40,
                            max_bytes: 4096,
                        },
                        &mut lossy,
                        &mut out,
                    );
                    black_box(out.len());
                }
            },
        ));
    }

    // 4. NVMe SMART + Error Log streaming
    {
        let smart_ok = build_nvme_smart_page(0, 44, 100, 10, 2, 0, 0);
        let smart_warn = build_nvme_smart_page(0, 72, 90, 10, 81, 0, 1);
        let err_log = build_nvme_error_log();
        let entries = [
            NvmeControllerHealthRef {
                index: 0,
                pci_loc: (1, 0, 0),
                model: "Samsung SSD 990 PRO 2TB",
                firmware: "4B2QJXD7",
                serial: "S73WNJ0X123456",
                unavailable_state: None,
                smart: Some(&smart_ok),
                error_log: Some(&err_log),
            },
            NvmeControllerHealthRef {
                index: 1,
                pci_loc: (2, 0, 0),
                model: "WD_BLACK SN850X 4TB",
                firmware: "620361WD",
                serial: "WDS400T2X0E",
                unavailable_state: None,
                smart: Some(&smart_warn),
                error_log: Some(&err_log),
            },
        ];
        let mut out = String::with_capacity(4096);
        let iters = 250 * scale;
        rows.push(run_abab(
            "nvme_smart_and_error_log_report",
            || {
                for _ in 0..iters {
                    let s1 = baseline_nvme_smart_and_gpt(&entries, 2, "  Disk 0\n");
                    let s2 = baseline_nvme_error_log(&entries);
                    black_box((s1.len(), s2.len()));
                }
            },
            || {
                for _ in 0..iters {
                    out.clear();
                    write_nvme_smart_and_gpt_into(&entries, 2, "  Disk 0\n", &mut out);
                    write_nvme_error_log_into(&entries, &mut out);
                    black_box(out.len());
                }
            },
        ));
    }

    println!("\n=== Stream 201 Paired ABAB Benchmarks (scale={scale}) ===");
    for r in &rows {
        let a_mean = 0.5 * (r.a1_us + r.a2_us);
        let b_mean = 0.5 * (r.b1_us + r.b2_us);
        let speedup = a_mean / b_mean;
        println!(
            "{}: A1={:.1}us B1={:.1}us A2={:.1}us B2={:.1}us | mean {:.1}us -> {:.1}us ({:.2}x) | allocs {} ({} B) -> {} ({} B)",
            r.name,
            r.a1_us,
            r.b1_us,
            r.a2_us,
            r.b2_us,
            a_mean,
            b_mean,
            speedup,
            r.base_allocs,
            r.base_bytes,
            r.opt_allocs,
            r.opt_bytes,
        );
        assert_eq!(r.opt_allocs, 0, "{} must do 0 steady-state allocs", r.name);
        #[cfg(not(debug_assertions))]
        assert!(speedup > 1.2, "{} speedup too low: {:.2}x", r.name, speedup);
    }
}
