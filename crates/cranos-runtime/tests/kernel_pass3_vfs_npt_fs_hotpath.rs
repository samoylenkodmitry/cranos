#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::fs_hotpath::exfat_find_volume_label;
use cranos_runtime::kernel_fs_xhci_wgpu_dflash_pass2_hotpath::ntfs_dedup_find_slot;
use cranos_runtime::kernel_pass3_vfs_npt_fs_hotpath::{
    ExfatLabelScan, Fat32ShortNameBuf, NtfsDedupIndex, decode_trimmed_lossy,
    decode_trimmed_lossy_into, exfat_scan_volume_label_chunk, format_fat32_full_path_stack,
    format_text_slice_into, npt_range_word_masks, npt_unmap_2m_batch_run,
    npt_visit_set_bits_in_word, pack_readdir_names_page_into, parse_prefixed_vol_path,
    vfs_needs_lease_snapshot, vfs_replace_payload_capacity,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::write_numbered_line_into;
use cranos_runtime::storage_fs_hotpath::write_fat32_full_path_into;
use cranos_runtime::vfs_bridge::{VfsDirEntry, pack_readdir_page, pack_readdir_page_into};

struct CountingAlloc;

thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static REALLOCS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = TRACK.try_with(|t| {
            if t.get() {
                let _ = ALLOCS.try_with(|a| a.set(a.get() + 1));
                let _ = BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        let _ = TRACK.try_with(|t| {
            if t.get() {
                let _ = ALLOCS.try_with(|a| a.set(a.get() + 1));
                let _ = BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = TRACK.try_with(|t| {
            if t.get() {
                let _ = REALLOCS.try_with(|r| r.set(r.get() + 1));
                let _ = BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        out
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    ALLOCS.with(|a| a.set(0));
    REALLOCS.with(|r| r.set(0));
    BYTES.with(|b| b.set(0));
    TRACK.with(|t| t.set(true));
    let res = f();
    TRACK.with(|t| t.set(false));
    let a = ALLOCS.with(Cell::get);
    let r = REALLOCS.with(Cell::get);
    let b = BYTES.with(Cell::get);
    (res, a, r, b)
}

fn verify_allocator_canary() {
    let (_, a, _, b) = measure_allocs(|| {
        let bx = Box::new([0xA5u8; 64]);
        let bx = black_box(bx);
        black_box(bx[0])
    });
    assert!(
        a >= 1 && b >= 64,
        "CountingAlloc canary failed: allocs={a}, bytes={b}"
    );
}

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn ref_format_text_slice(
    raw: &[u8],
    total: u64,
    start_line: usize,
    max_lines: usize,
    max_bytes: usize,
) -> String {
    let text = String::from_utf8_lossy(raw);
    let skip = start_line.saturating_sub(1);
    let mut out = String::with_capacity(raw.len().min(max_bytes));
    for (idx, line) in text.lines().skip(skip).take(max_lines).enumerate() {
        let prev_len = out.len();
        write_numbered_line_into(&mut out, skip + idx + 1, line);
        if out.len() > max_bytes && prev_len > 0 {
            out.truncate(prev_len);
            out.push_str("... (truncated)\n");
            break;
        }
    }
    if out.is_empty() && total == 0 {
        out.push_str("(empty file)\n");
    }
    out
}

fn ref_range_all_mapped(words: &[u64], first: usize, last: usize) -> bool {
    for bit in first..=last {
        if (words[bit >> 6] & (1u64 << (bit & 63))) == 0 {
            return false;
        }
    }
    true
}

fn ref_range_any_mapped(words: &[u64], first: usize, last: usize) -> bool {
    for bit in first..=last {
        if (words[bit >> 6] & (1u64 << (bit & 63))) != 0 {
            return true;
        }
    }
    false
}

fn fast_range_all_mapped(words: &[u64], first: usize, last: usize) -> bool {
    let (w_first, w_last, head_mask, tail_mask) = npt_range_word_masks(first, last);
    if w_first == w_last {
        return (words[w_first] & head_mask) == head_mask;
    }
    if (words[w_first] & head_mask) != head_mask {
        return false;
    }
    for &w in &words[(w_first + 1)..w_last] {
        if w != u64::MAX {
            return false;
        }
    }
    (words[w_last] & tail_mask) == tail_mask
}

fn fast_range_any_mapped(words: &[u64], first: usize, last: usize) -> bool {
    let (w_first, w_last, head_mask, tail_mask) = npt_range_word_masks(first, last);
    if w_first == w_last {
        return (words[w_first] & head_mask) != 0;
    }
    if (words[w_first] & head_mask) != 0 {
        return true;
    }
    for &w in &words[(w_first + 1)..w_last] {
        if w != 0 {
            return true;
        }
    }
    (words[w_last] & tail_mask) != 0
}

fn build_exfat_label_entry(label: &str) -> [u8; 32] {
    let mut e = [0u8; 32];
    e[0] = 0x83;
    let units: Vec<u16> = label.encode_utf16().take(11).collect();
    e[1] = units.len() as u8;
    for (k, &u) in units.iter().enumerate() {
        e[2 + k * 2..4 + k * 2].copy_from_slice(&u.to_le_bytes());
    }
    e
}

#[test]
fn parity_vfs_npt_ntfs_fat32_exfat_iso_exact() {
    // 1. VFS readdir names packer vs pack_readdir_page_into
    let sample_names = [
        "",
        ".",
        "..",
        "bad/slash.txt",
        "nul\0name.txt",
        "wifi.cfg",
        "README.md",
        "report.pdf",
        "photo_001.png",
        ".tmp.save.1",
        "document-final-v2.docx",
        "notes.txt",
        "data.csv",
    ];
    let entries: Vec<VfsDirEntry> = sample_names
        .iter()
        .map(|&n| VfsDirEntry {
            name: String::from(n),
            is_dir: false,
            size: 0,
        })
        .collect();
    let mut ref_buf = Vec::new();
    let mut opt_buf = Vec::from([0xDEu8, 0xAD, 0xBE, 0xEF]);
    for cap in [0usize, 12, 32, 64, 128, 4096] {
        for cursor in [0u64, 1, 2, 5, 10, 99, u64::MAX] {
            let ref_next = pack_readdir_page_into(&entries, cursor, cap, &mut ref_buf);
            let opt_next = pack_readdir_names_page_into(sample_names, cursor, cap, &mut opt_buf);
            assert_eq!(opt_next, ref_next, "cursor mismatch cap={cap} cur={cursor}");
            assert_eq!(opt_buf, ref_buf, "bytes mismatch cap={cap} cur={cursor}");
        }
    }
    assert!(vfs_needs_lease_snapshot(true, false));
    assert!(!vfs_needs_lease_snapshot(true, true));
    assert!(!vfs_needs_lease_snapshot(false, false));
    assert!(!vfs_needs_lease_snapshot(false, true));
    assert_eq!(vfs_replace_payload_capacity(10, 5, 7), 34);

    // 2. NPT word range masks, sparse set-bit visitor, and 2 MiB batch unmap run
    let mut rng = XorShift64(0x5EED_CAFE_1234_5678);
    let patterns = [
        [0u64; 4],
        [u64::MAX; 4],
        [
            0x0000_0000_FFFF_0001,
            u64::MAX,
            0x8000_0000_0000_0001,
            0x0000_0001_0000_0000,
        ],
        [
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
        ],
    ];
    for words in &patterns {
        for first in 0..=195usize {
            for last in first..=195usize {
                assert_eq!(
                    fast_range_all_mapped(words, first, last),
                    ref_range_all_mapped(words, first, last),
                    "all_mapped mismatch first={first} last={last}"
                );
                assert_eq!(
                    fast_range_any_mapped(words, first, last),
                    ref_range_any_mapped(words, first, last),
                    "any_mapped mismatch first={first} last={last}"
                );
            }
        }
    }
    for total_bits in [0usize, 1, 63, 64, 65, 127, 128, 195, 256] {
        let mut got = Vec::new();
        for (wi, &w) in patterns[3].iter().enumerate() {
            npt_visit_set_bits_in_word(wi, w, total_bits, |b| got.push(b));
        }
        let mut want = Vec::new();
        for bit in 0..total_bits {
            if (patterns[3][bit >> 6] & (1u64 << (bit & 63))) != 0 {
                want.push(bit);
            }
        }
        assert_eq!(got, want, "visit_set_bits mismatch total_bits={total_bits}");
    }
    assert_eq!(npt_unmap_2m_batch_run(0, 0), 0);
    assert_eq!(npt_unmap_2m_batch_run(0, (1 << 21) - 1), 0);
    assert_eq!(npt_unmap_2m_batch_run(0, 1 << 21), 1);
    assert_eq!(npt_unmap_2m_batch_run(500, 32 << 21), 12);
    assert_eq!(npt_unmap_2m_batch_run(10, 50 << 21), 50);
    assert_eq!(npt_unmap_2m_batch_run(512, 100 << 21), 0);

    // 3. NTFS hybrid inline/hash dedup index vs linear oracle across inline + spill + large dir
    for dir_size in [0usize, 1, 16, 31, 32, 33, 64, 128, 512, 2048] {
        let mut ref_keys: Vec<(u64, u8)> = Vec::new();
        let mut idx = NtfsDedupIndex::new();
        for i in 0..dir_size {
            let mft = ((i as u64) * 37 + 5) ^ ((i as u64 & 7) << 40);
            let ns = if i % 3 == 0 { 2 } else { 1 };
            assert_eq!(idx.find(mft), None);
            assert_eq!(ntfs_dedup_find_slot(&ref_keys, mft), None);
            let slot = ref_keys.len();
            ref_keys.push((mft, ns));
            idx.insert(mft, ns, slot);
            assert_eq!(idx.find(mft), Some((slot, ns)));
            // Simulate DOS 8.3 alias followed by Win32 long name upgrade.
            if ns == 2 {
                let (s, prev_ns) = idx.find(mft).unwrap();
                assert_eq!(s, slot);
                assert_eq!(prev_ns, 2);
                assert!(idx.update_namespace(mft, 1));
                ref_keys[slot].1 = 1;
                assert_eq!(idx.find(mft), Some((slot, 1)));
            }
        }
        assert_eq!(idx.len(), ref_keys.len());
        for (slot, &(mft, ns)) in ref_keys.iter().enumerate() {
            assert_eq!(ntfs_dedup_find_slot(&ref_keys, mft), Some(slot));
            assert_eq!(idx.find(mft), Some((slot, ns)));
        }
        idx.clear();
        assert!(idx.is_empty());
        assert_eq!(idx.find(5), None);
    }

    // 4. FAT32 stack path formatter vs write_fat32_full_path_into + Fat32ShortNameBuf
    let mut heap_path = String::new();
    let mut stack_buf = [0u8; 256];
    for (kind, index, rel) in [
        ("esp", 0usize, "/"),
        ("esp", 0, ""),
        ("esp", 1, "EFI/BOOT/BOOTX64.EFI"),
        ("data", 0, "  ///captures//2026/shot.png///  "),
        ("data", 12, "a/b/c/d"),
        ("esp", 999, "cranos/config.toml"),
    ] {
        heap_path.clear();
        write_fat32_full_path_into(kind, index, rel, &mut heap_path);
        let got = format_fat32_full_path_stack(kind, index, rel, &mut stack_buf)
            .expect("normal path fits 256B stack");
        assert_eq!(got, heap_path);
    }
    let long_rel = "a".repeat(260);
    assert!(format_fat32_full_path_stack("esp", 0, &long_rel, &mut stack_buf).is_none());

    let mut sbuf = Fat32ShortNameBuf::<64>::new();
    assert!(sbuf.is_empty());
    for i in 0..150u16 {
        let mut raw = *b"FILE0000TXT";
        raw[4] = b'0' + ((i / 100) % 10) as u8;
        raw[5] = b'0' + ((i / 10) % 10) as u8;
        raw[6] = b'0' + (i % 10) as u8;
        sbuf.push(raw);
        assert_eq!(sbuf.len(), i as usize + 1);
        assert!(sbuf.contains(&raw));
    }
    assert!(!sbuf.contains(b"MISSING    "));

    // 5. exFAT chunked volume label scan vs exfat_find_volume_label
    let mut cluster = vec![0x81u8; 8192]; // non-zero non-label bitmap/upcase bytes
    cluster[4096 + 64..4096 + 96].copy_from_slice(&build_exfat_label_entry("VENTOY_USB"));
    let ref_lbl = exfat_find_volume_label(&cluster);
    assert_eq!(ref_lbl.as_deref(), Some("VENTOY_USB"));
    assert_eq!(
        exfat_scan_volume_label_chunk(&cluster[..4096]),
        ExfatLabelScan::Continue
    );
    assert_eq!(
        exfat_scan_volume_label_chunk(&cluster[4096..8192]),
        ExfatLabelScan::Found(String::from("VENTOY_USB"))
    );
    // Early 0x00 EndOfDir in chunk 0 stops before chunk 1.
    cluster[32] = 0x00;
    assert_eq!(exfat_find_volume_label(&cluster), None);
    assert_eq!(
        exfat_scan_volume_label_chunk(&cluster[..4096]),
        ExfatLabelScan::EndOfDir
    );

    // 6. Streaming format_text_slice_into & decode_trimmed_lossy_into exact byte parity
    let text_cases: &[&[u8]] = &[
        b"",
        b"\n",
        b"\r\n",
        b"hello",
        b"hello\n",
        b"hello\r\nworld\r\n",
        b"line1\r\r\nline2\rmid\n\nline5",
        b"trailing_cr_at_eof\r",
        b"double_cr_at_eof\r\r",
        b"bad\xFFbyte\nnext\xC0\xAFline\r\n",
        b"\xF0\x9F\x9A\x80 rocket\n\xF0\x9F\x9A\npartial\r\xFF\nend\x80",
        b"a\nb\nc\nd\ne\nf\ng\nh\ni\nj\n",
    ];
    let mut got_txt = String::from("dirty-prefix-must-clear");
    for &raw in text_cases {
        for total in [0u64, raw.len() as u64 + 10] {
            for start_line in [0usize, 1, 2, 5, 20] {
                for max_lines in [0usize, 1, 3, 20] {
                    for max_bytes in [0usize, 8, 24, 128, 4096] {
                        let want =
                            ref_format_text_slice(raw, total, start_line, max_lines, max_bytes);
                        format_text_slice_into(
                            raw,
                            total,
                            start_line,
                            max_lines,
                            max_bytes,
                            &mut got_txt,
                        );
                        assert_eq!(
                            got_txt, want,
                            "text slice mismatch total={total} start={start_line} lines={max_lines} bytes={max_bytes}"
                        );
                    }
                }
            }
        }
    }

    let trim_cases: &[&[u8]] = &[
        b"",
        b"   \t\r\n  ",
        b"  CRANOS_ISO  ",
        b"\xC2\xA0  ventoy/cranos.iso \xE3\x80\x80",
        b"  \xFFbad\xFE  ",
        b"\x80\x81\x82",
        b"  valid\xE2\x9C\xA8  ",
    ];
    let mut trimmed = String::from("dirty");
    for &raw in trim_cases {
        let want = String::from(String::from_utf8_lossy(raw).trim());
        decode_trimmed_lossy_into(raw, &mut trimmed);
        assert_eq!(trimmed, want);
        assert_eq!(decode_trimmed_lossy(raw), want);
    }

    // 7. parse_prefixed_vol_path parity
    assert_eq!(
        parse_prefixed_vol_path("/iso0/models/q.gguf", "iso", "p", "m", "i"),
        Ok((0, "/models/q.gguf"))
    );
    assert_eq!(
        parse_prefixed_vol_path("  iso12:dir/file  ", "iso", "p", "m", "i"),
        Ok((12, "dir/file"))
    );
    assert_eq!(
        parse_prefixed_vol_path("/exfat3", "exfat", "p", "m", "i"),
        Ok((3, "/"))
    );
    assert_eq!(
        parse_prefixed_vol_path("exfat0:", "exfat", "p", "m", "i"),
        Ok((0, "/"))
    );
}

#[test]
fn adversarial_probes_600_plus_fail_closed() {
    let mut probes = 0usize;
    let mut rng = XorShift64(0xBAD_C0DE_0000_0340);

    // 1. 120+ adversarial VFS readdir names & pagination bounds
    let hostile_names = [
        "",
        ".",
        "..",
        "/",
        "/etc/passwd",
        "a/b",
        "bad\0file",
        "\0",
        "wifi_secrets.txt",
        "normal.txt",
    ];
    let mut out_bytes = Vec::new();
    for cap in [0usize, 1, 11, 12, 20, 64, usize::MAX] {
        for cursor in [0u64, 1, 2, 10, u32::MAX as u64, u64::MAX] {
            let _ = pack_readdir_names_page_into(hostile_names, cursor, cap, &mut out_bytes);
            assert!(out_bytes.len() <= cap);
            probes += 1;
        }
    }
    let giant_name = "x".repeat(70_000);
    let _ = pack_readdir_names_page_into([giant_name.as_str(), "ok.txt"], 0, 128, &mut out_bytes);
    assert_eq!(out_bytes.len(), 12 + "ok.txt".len());
    probes += 1;

    // 2. 100+ adversarial NPT bitmask / word / batch probes
    for wi in [0usize, 1, usize::MAX / 64, usize::MAX] {
        let mut count = 0usize;
        npt_visit_set_bits_in_word(
            wi,
            u64::MAX,
            wi.saturating_mul(64).saturating_add(7),
            |_| {
                count += 1;
            },
        );
        assert!(count <= 64);
        probes += 1;
    }
    for i2 in [0usize, 1, 255, 511, 512, 1024, usize::MAX] {
        for rem in [0u64, 1, (1 << 21) - 1, 1 << 21, 512 << 21, u64::MAX] {
            let run = npt_unmap_2m_batch_run(i2, rem);
            if i2 >= 512 {
                assert_eq!(run, 0);
            } else {
                assert!(i2 + run <= 512);
            }
            probes += 1;
        }
    }
    for step in 0..60usize {
        let first = (rng.next_u64() as usize) % 256;
        let last = first + ((rng.next_u64() as usize) % (256 - first));
        let (wf, wl, hm, tm) = npt_range_word_masks(first, last);
        assert!(wf <= wl);
        assert_ne!(hm, 0);
        assert_ne!(tm, 0);
        let _ = step;
        probes += 1;
    }

    // 3. 80+ adversarial NTFS dedup probes (sentinel u64::MAX, colliding patterns, rapid churn)
    let mut dedup = NtfsDedupIndex::new();
    assert_eq!(dedup.find(u64::MAX), None);
    assert!(!dedup.update_namespace(u64::MAX, 1));
    dedup.insert(u64::MAX, 1, 0);
    assert!(dedup.is_empty());
    probes += 3;
    for k in 0..80u64 {
        let key = k.wrapping_mul(1 << 12);
        dedup.insert(key, 2, k as usize);
        assert_eq!(dedup.find(key), Some((k as usize, 2)));
        assert!(dedup.update_namespace(key, 3));
        assert_eq!(dedup.find(key), Some((k as usize, 3)));
        probes += 1;
    }

    // 4. 80+ adversarial FAT32 stack path boundary probes
    for buf_len in 0..=40usize {
        let mut small = vec![0u8; buf_len];
        let res = format_fat32_full_path_stack("esp", 0, "EFI/BOOT/BOOTX64.EFI", &mut small);
        let expected = "/esp0/EFI/BOOT/BOOTX64.EFI";
        if buf_len < expected.len() {
            assert!(res.is_none());
        } else {
            assert_eq!(res, Some(expected));
        }
        probes += 1;
    }
    for idx in [0usize, 1, 9, 10, 999999, usize::MAX] {
        let mut tiny = [0u8; 8];
        let _ = format_fat32_full_path_stack("data", idx, "x", &mut tiny);
        let mut big = [0u8; 256];
        let mut want = String::new();
        write_fat32_full_path_into("data", idx, "///a///b///", &mut want);
        assert_eq!(
            format_fat32_full_path_stack("data", idx, "///a///b///", &mut big),
            Some(want.as_str())
        );
        probes += 1;
    }

    // 5. 60+ adversarial exFAT label chunks (misaligned lengths, oversized n=255, lone surrogates)
    for len in 0..=40usize {
        let buf = vec![0x83u8; len];
        let res = exfat_scan_volume_label_chunk(&buf);
        if len < 32 {
            assert_eq!(res, ExfatLabelScan::Continue);
        } else {
            assert!(matches!(res, ExfatLabelScan::Found(_)));
        }
        probes += 1;
    }
    let mut bad_surrogate = [0u8; 32];
    bad_surrogate[0] = 0x83;
    bad_surrogate[1] = 255; // hostile length > 11 must clamp to 11
    for k in 0..11 {
        bad_surrogate[2 + k * 2..4 + k * 2].copy_from_slice(&0xD800u16.to_le_bytes());
    }
    assert!(matches!(
        exfat_scan_volume_label_chunk(&bad_surrogate),
        ExfatLabelScan::Found(_)
    ));
    probes += 1;

    // 6. 200+ fuzzed binary/UTF-8 text preview & trimmed lossy probes (exact parity with std!)
    let mut got = String::new();
    let mut buf = Vec::with_capacity(96);
    for case in 0..200usize {
        let len = (rng.next_u64() as usize) % 96;
        buf.clear();
        for _ in 0..len {
            let v = rng.next_u64();
            let b = match v % 8 {
                0 => b'\n',
                1 => b'\r',
                2 => b' ',
                3 => 0xFF,
                4 => 0xC2,
                5 => 0x80,
                _ => (v as u8).max(1),
            };
            buf.push(b);
        }
        let start = (case % 4) + 1;
        let max_l = (case % 5) + 1;
        let max_b = ((case % 6) + 1) * 16;
        format_text_slice_into(&buf, buf.len() as u64, start, max_l, max_b, &mut got);
        let want = ref_format_text_slice(&buf, buf.len() as u64, start, max_l, max_b);
        assert_eq!(got, want, "fuzz text slice mismatch case={case}");

        decode_trimmed_lossy_into(&buf, &mut got);
        let want_trim = String::from(String::from_utf8_lossy(&buf).trim());
        assert_eq!(got, want_trim, "fuzz trimmed lossy mismatch case={case}");
        probes += 2;
    }

    // 7. Hostile prefixed volume paths
    for bad in [
        "",
        "/",
        "///",
        "/iso",
        "/iso/",
        "/iso:",
        "/iso-1/a",
        "/ISO0/a",
        "/exfat",
        "/exfat999999999999999999999999999999/a",
        "vol0/a",
    ] {
        assert!(parse_prefixed_vol_path(bad, "iso", "p", "m", "i").is_err());
        assert!(parse_prefixed_vol_path(bad, "exfat", "p", "m", "i").is_err());
        probes += 2;
    }

    assert!(probes >= 600, "expected >= 600 probes, ran {probes}");
}

#[test]
fn zero_alloc_canary_and_steady_state_10k_proof() {
    verify_allocator_canary();

    let names = ["README.md", "notes.txt", "report.pdf", "photo.png", "a.rs"];
    let mut readdir_out = Vec::with_capacity(512);
    let mut stack_path = [0u8; 256];
    let mut text_out = String::with_capacity(512);
    let mut trim_out = String::with_capacity(64);
    let mut exfat_chunk = [0x81u8; 4096];
    exfat_chunk[128] = 0x00; // EndOfDir after 4 non-label entries
    let sample_raw = b"first line\r\nsecond \xFF line\nthird line\nfourth line\n";
    let sample_pvd = b"  CRANOS_LIVE_2026  \xFF  ";
    let npt_words = [0x0101_0000_0000_0005u64, 0, 0x8000_0000_0000_0001u64, 0];

    // Warm up reusable caller buffers once.
    let _ = pack_readdir_names_page_into(names, 0, 512, &mut readdir_out);
    format_text_slice_into(sample_raw, 48, 1, 10, 512, &mut text_out);
    decode_trimmed_lossy_into(sample_pvd, &mut trim_out);

    let (acc, a, r, b) = measure_allocs(|| {
        let mut acc = 0u64;
        for iter in 0..10_000u64 {
            // VFS readdir packer
            let next = pack_readdir_names_page_into(names, 0, 512, &mut readdir_out);
            acc = acc.wrapping_add(readdir_out.len() as u64 ^ next as u64);

            // NPT bitmask & sparse scan & 2M batch run
            let (wf, wl, hm, tm) = npt_range_word_masks(3, 190);
            acc = acc.wrapping_add((wf + wl) as u64 ^ hm ^ tm);
            for (wi, &w) in npt_words.iter().enumerate() {
                npt_visit_set_bits_in_word(wi, w, 256, |bit| acc = acc.wrapping_add(bit as u64));
            }
            acc = acc.wrapping_add(npt_unmap_2m_batch_run((iter as usize) & 511, 64 << 21) as u64);

            // NTFS inline dedup (<= 32 entries: 0 heap allocs!)
            let mut dedup = NtfsDedupIndex::new();
            for k in 0..16u64 {
                dedup.insert(k + 10, 2, k as usize);
                if let Some((slot, _)) = dedup.find(k + 10) {
                    acc = acc.wrapping_add(slot as u64);
                }
            }

            // FAT32 stack path + inline short-name buf (<= 64 entries: 0 heap allocs!)
            if let Some(p) =
                format_fat32_full_path_stack("esp", 0, "EFI/BOOT/BOOTX64.EFI", &mut stack_path)
            {
                acc = acc.wrapping_add(p.len() as u64);
            }
            let mut sbuf = Fat32ShortNameBuf::<64>::new();
            for k in 0..12u8 {
                let mut raw = *b"FILE0000TXT";
                raw[7] = b'0' + (k % 10);
                sbuf.push(raw);
            }
            acc = acc.wrapping_add(sbuf.len() as u64);

            // exFAT chunk label scan + volume path parse + streaming lossy text + trimmed lossy
            let lbl = exfat_scan_volume_label_chunk(&exfat_chunk);
            acc = acc.wrapping_add(u64::from(lbl == ExfatLabelScan::EndOfDir));
            if let Ok((v, tail)) =
                parse_prefixed_vol_path("/iso0/models/q.gguf", "iso", "p", "m", "i")
            {
                acc = acc.wrapping_add(v as u64 + tail.len() as u64);
            }
            format_text_slice_into(sample_raw, 48, 1, 10, 512, &mut text_out);
            acc = acc.wrapping_add(text_out.len() as u64);
            decode_trimmed_lossy_into(sample_pvd, &mut trim_out);
            acc = acc.wrapping_add(trim_out.len() as u64);
        }
        black_box(acc)
    });
    assert_ne!(acc, 0);
    assert_eq!(
        (a, r, b),
        (0, 0, 0),
        "steady-state 10k hot loop must be (0, 0, 0), got ({a}, {r}, {b})"
    );
}

fn run_abab(
    name: &str,
    mut base_fn: impl FnMut() -> u64,
    mut opt_fn: impl FnMut() -> u64,
) -> (f64, f64, f64) {
    let ck_b0 = black_box(base_fn());
    let ck_o0 = black_box(opt_fn());
    assert_ne!(ck_b0, 0, "{name}: checksum must be non-zero");
    assert_eq!(ck_b0, ck_o0, "{name}: baseline vs opt checksum mismatch");

    let mut base_us = [0.0f64; 4];
    let mut opt_us = [0.0f64; 4];
    for i in 0..4 {
        let t0 = Instant::now();
        let cb = black_box(base_fn());
        let tb = t0.elapsed().as_secs_f64() * 1e6;
        let t1 = Instant::now();
        let co = black_box(opt_fn());
        let to = t1.elapsed().as_secs_f64() * 1e6;
        assert_eq!(cb, co, "{name}: iter {i} checksum mismatch");
        base_us[i] = tb;
        opt_us[i] = to;
    }
    base_us.sort_by(f64::total_cmp);
    opt_us.sort_by(f64::total_cmp);
    let med_b = 0.5 * (base_us[1] + base_us[2]);
    let med_o = 0.5 * (opt_us[1] + opt_us[2]);
    let speedup = med_b / med_o.max(1e-9);
    println!(
        "[ABAB] {name:<36} base={med_b:9.1} us  opt={med_o:9.1} us  speedup={speedup:5.2}x  ck={ck_o0:#018x}"
    );
    (med_b, med_o, speedup)
}

#[test]
fn paired_abab_pass3_benchmarks() {
    let release = !cfg!(debug_assertions);
    let scale = if release { 1usize } else { 10 };

    // Bench 1: NTFS large directory deduplication (4,096 files + 1,024 DOS 8.3 aliases)
    let n_files = if release { 4_096usize } else { 256 };
    let mut dir_events: Vec<(u64, u8)> = Vec::with_capacity(n_files + n_files / 4);
    for i in 0..n_files {
        let mft = (i as u64) * 19 + 32;
        if i % 4 == 0 {
            dir_events.push((mft, 2)); // DOS 8.3 alias first
        }
        dir_events.push((mft, 1)); // Win32 long name
    }
    let ntfs_iters = if release { 20 } else { 2 };
    run_abab(
        "ntfs_dedup_system32_4096",
        || {
            let mut h = 0u64;
            for _ in 0..ntfs_iters {
                let mut keys: Vec<(u64, u8)> = Vec::with_capacity(16);
                for &(mft, ns) in black_box(&dir_events) {
                    if let Some(slot) = ntfs_dedup_find_slot(&keys, mft) {
                        if keys[slot].1 == 2 && ns != 2 {
                            keys[slot].1 = ns;
                        }
                        h = h.wrapping_add(slot as u64);
                    } else {
                        let slot = keys.len();
                        keys.push((mft, ns));
                        h = h.wrapping_add(slot as u64);
                    }
                }
            }
            h
        },
        || {
            let mut h = 0u64;
            for _ in 0..ntfs_iters {
                let mut dedup = NtfsDedupIndex::new();
                let mut count = 0usize;
                for &(mft, ns) in black_box(&dir_events) {
                    if let Some((slot, prev_ns)) = dedup.find(mft) {
                        if prev_ns == 2 && ns != 2 {
                            dedup.update_namespace(mft, ns);
                        }
                        h = h.wrapping_add(slot as u64);
                    } else {
                        let slot = count;
                        count += 1;
                        dedup.insert(mft, ns, slot);
                        h = h.wrapping_add(slot as u64);
                    }
                }
            }
            h
        },
    );

    // Bench 2: NPT sparse mapped-chunk scan (16 GiB VM = 8,192 chunks, 64 chunks mapped)
    let total_chunks = 8_192usize;
    let mut sparse_words = vec![0u64; total_chunks / 64];
    for i in 0..64usize {
        let bit = i * 127 + 3;
        sparse_words[bit >> 6] |= 1u64 << (bit & 63);
    }
    let npt_iters = 20_000 / scale;
    run_abab(
        "npt_sparse_visit_8192_chunks",
        || {
            let mut h = 0u64;
            for _ in 0..npt_iters {
                let words = black_box(sparse_words.as_slice());
                for chunk_idx in 0..total_chunks {
                    if (words[chunk_idx >> 6] & (1u64 << (chunk_idx & 63))) != 0 {
                        h = h.wrapping_add((chunk_idx as u64) << 21);
                    }
                }
            }
            h
        },
        || {
            let mut h = 0u64;
            for _ in 0..npt_iters {
                let words = black_box(sparse_words.as_slice());
                for (wi, &w) in words.iter().enumerate() {
                    npt_visit_set_bits_in_word(wi, w, total_chunks, |chunk_idx| {
                        h = h.wrapping_add((chunk_idx as u64) << 21);
                    });
                }
            }
            h
        },
    );

    // Bench 3: exFAT/ISO streaming text preview on 128 KiB file with non-UTF-8 byte
    let mut raw_128k = Vec::with_capacity(128 * 1024);
    for line_no in 0..2_048usize {
        raw_128k.extend_from_slice(b"kernel log line payload entry ");
        raw_128k.push(b'0' + (line_no % 10) as u8);
        if line_no == 5 || line_no == 1000 {
            raw_128k.push(0xFF);
        }
        raw_128k.extend_from_slice(b" ok\r\n");
    }
    let mut txt_out = String::with_capacity(4096);
    let (_, old_txt_a, _, old_txt_b) = measure_allocs(|| {
        black_box(ref_format_text_slice(
            &raw_128k,
            raw_128k.len() as u64,
            1,
            32,
            2048,
        ))
    });
    format_text_slice_into(&raw_128k, raw_128k.len() as u64, 1, 32, 2048, &mut txt_out);
    let (_, new_txt_a, _, new_txt_b) = measure_allocs(|| {
        format_text_slice_into(&raw_128k, raw_128k.len() as u64, 1, 32, 2048, &mut txt_out);
        black_box(txt_out.len())
    });
    assert_eq!(new_txt_a, 0);
    assert!(old_txt_b > 64 * 1024);
    let txt_iters = 500 / scale;
    run_abab(
        "exfat_format_text_128k_lossy",
        || {
            let mut h = 0u64;
            for _ in 0..txt_iters {
                let s =
                    ref_format_text_slice(black_box(&raw_128k), raw_128k.len() as u64, 1, 32, 2048);
                h = h.wrapping_add(fnv1a_bytes(s.as_bytes()));
            }
            h
        },
        || {
            let mut h = 0u64;
            for _ in 0..txt_iters {
                format_text_slice_into(
                    black_box(&raw_128k),
                    raw_128k.len() as u64,
                    1,
                    32,
                    2048,
                    &mut txt_out,
                );
                h = h.wrapping_add(fnv1a_bytes(txt_out.as_bytes()));
            }
            h
        },
    );
    println!(
        "[ALLOC] exfat_format_text_128k_lossy       old=({old_txt_a} allocs, {old_txt_b} B) -> new=({new_txt_a} allocs, {new_txt_b} B)"
    );

    // Bench 4: FAT32 stack full_path vs heap full_path on write-queue lookup
    let mut fat_stack = [0u8; 256];
    let fat_iters = 50_000 / scale;
    let (_, old_fat_a, _, old_fat_b) = measure_allocs(|| {
        let mut s = String::with_capacity(12 + 24);
        write_fat32_full_path_into("esp", 0, "EFI/BOOT/BOOTX64.EFI", &mut s);
        black_box(s)
    });
    let (_, new_fat_a, _, new_fat_b) = measure_allocs(|| {
        black_box(format_fat32_full_path_stack(
            "esp",
            0,
            "EFI/BOOT/BOOTX64.EFI",
            &mut fat_stack,
        ))
    });
    assert_eq!(new_fat_a, 0);
    run_abab(
        "fat32_full_path_stack_queue_chk",
        || {
            let mut h = 0u64;
            for _ in 0..fat_iters {
                let mut s = String::with_capacity(12 + 24);
                write_fat32_full_path_into("esp", 0, black_box("EFI/BOOT/BOOTX64.EFI"), &mut s);
                h = h.wrapping_add(fnv1a_bytes(s.as_bytes()));
            }
            h
        },
        || {
            let mut h = 0u64;
            for _ in 0..fat_iters {
                let s = format_fat32_full_path_stack(
                    "esp",
                    0,
                    black_box("EFI/BOOT/BOOTX64.EFI"),
                    &mut fat_stack,
                )
                .unwrap();
                h = h.wrapping_add(fnv1a_bytes(s.as_bytes()));
            }
            h
        },
    );
    println!(
        "[ALLOC] fat32_full_path_stack_queue_chk    old=({old_fat_a} allocs, {old_fat_b} B) -> new=({new_fat_a} allocs, {new_fat_b} B)"
    );

    // Bench 5: VFS document ReadDir packing (zero intermediate Vec<VfsDirEntry> + String allocs)
    let doc_names: [&str; 24] = [
        "report.md",
        "draft.md",
        ".report.md.tmp1",
        "appendix.txt",
        "summary.pdf",
        "figure1.png",
        "figure2.png",
        "data_2026.csv",
        "budget.xlsx",
        "notes_final.txt",
        "changelog.md",
        "manifest.json",
        "schema.sql",
        "query.sql",
        "index.html",
        "styles.css",
        "main.rs",
        "lib.rs",
        "Cargo.toml",
        "LICENSE",
        "README.md",
        "TODO.md",
        "design.svg",
        "slides.pdf",
    ];
    let (_, old_vfs_a, _, old_vfs_b) = measure_allocs(|| {
        let files: Vec<_> = doc_names
            .iter()
            .map(|&n| VfsDirEntry {
                name: String::from(n),
                is_dir: false,
                size: 0,
            })
            .collect();
        black_box(pack_readdir_page(&files, 0, 4096))
    });
    let (_, new_vfs_a, _, new_vfs_b) = measure_allocs(|| {
        let mut packed = Vec::with_capacity(doc_names.len() * 40 + 16);
        let next = pack_readdir_names_page_into(doc_names, 0, 4096, &mut packed);
        black_box((packed, next))
    });
    assert_eq!(new_vfs_a, 1);
    assert!(old_vfs_a >= 25);
    let vfs_iters = 8_000 / scale;
    run_abab(
        "vfs_pack_readdir_names_24_docs",
        || {
            let mut h = 0u64;
            for _ in 0..vfs_iters {
                let files: Vec<_> = black_box(&doc_names)
                    .iter()
                    .map(|&n| VfsDirEntry {
                        name: String::from(n),
                        is_dir: false,
                        size: 0,
                    })
                    .collect();
                let (packed, next) = pack_readdir_page(&files, 0, 4096);
                h = h.wrapping_add(fnv1a_bytes(&packed) ^ next as u64);
            }
            h
        },
        || {
            let mut h = 0u64;
            for _ in 0..vfs_iters {
                let mut packed = Vec::with_capacity(doc_names.len() * 40 + 16);
                let next =
                    pack_readdir_names_page_into(*black_box(&doc_names), 0, 4096, &mut packed);
                h = h.wrapping_add(fnv1a_bytes(&packed) ^ next as u64);
            }
            h
        },
    );
    println!(
        "[ALLOC] vfs_pack_readdir_names_24_docs     old=({old_vfs_a} allocs, {old_vfs_b} B) -> new=({new_vfs_a} allocs, {new_vfs_b} B)"
    );

    // Bench 6: ISO 9660 / Ventoy trimmed lossy decode (single-pass vs double-alloc)
    let raw_ventoy = b"  /iso/cranos-2026-\xFF-nightly.iso   ";
    let mut iso_out = String::with_capacity(64);
    let iso_iters = 30_000 / scale;
    run_abab(
        "iso_decode_trimmed_lossy",
        || {
            let mut h = 0u64;
            for _ in 0..iso_iters {
                let s = String::from(String::from_utf8_lossy(black_box(raw_ventoy)).trim());
                h = h.wrapping_add(fnv1a_bytes(s.as_bytes()));
            }
            h
        },
        || {
            let mut h = 0u64;
            for _ in 0..iso_iters {
                decode_trimmed_lossy_into(black_box(raw_ventoy), &mut iso_out);
                h = h.wrapping_add(fnv1a_bytes(iso_out.as_bytes()));
            }
            h
        },
    );
}
