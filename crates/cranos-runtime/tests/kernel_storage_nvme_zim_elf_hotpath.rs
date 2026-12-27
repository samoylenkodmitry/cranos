use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::fs_hotpath::gpt_entry_name_ascii_push;
use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::{
    ExfatSummaryEntry, StorageSubsystemCounts, ZimClusterHeader, ZimClusterSpanError,
    append_elf_exceeds_kib_err_into, append_elf_gate_mismatch_err_into,
    append_elf_registry_full_err_into, append_exfat_summary_line_into, append_fs_joined_path_into,
    append_iso_ventoy_exfat_src_into, append_iso_ventoy_regions_src_into,
    append_iso_ventoy_unmatched_into, append_nvme_ctrl_banner_into,
    append_nvme_gpt_disk_header_into, append_nvme_gpt_part_line_into,
    append_nvme_self_test_started_into, append_prefixed_debug_err_into,
    append_prefixed_str_err_into, append_storage_summary_json_into, append_task_persist_into,
    append_vfs_doc_path_into, append_vol_joined_path_into, append_zim_cluster_too_large_into,
    append_zim_unsupported_comp_into, elf_store_encoded_len, encode_task_persist_stack,
    fat32_cluster_disk_byte, format_nvme_bdf_tag_stack, parse_exfat_vbr, parse_fat32_bpb,
    parse_iso9660_joliet_svd, parse_iso9660_pvd, parse_ventoy_img_loc_regions_into,
    parse_ventoy_os_param, parse_zim_cluster_header, validate_zim_cluster_span,
    visit_elf_store_entries, visit_zim_mime_list, write_elf_exceeds_kib_err_into,
    write_elf_gate_mismatch_err_into, write_elf_registry_full_err_into,
    write_exfat_summary_line_into, write_fs_joined_path_into, write_iso_ventoy_exfat_src_into,
    write_iso_ventoy_regions_src_into, write_iso_ventoy_unmatched_into,
    write_nvme_ctrl_banner_into, write_nvme_gpt_disk_header_into, write_nvme_gpt_part_line_into,
    write_nvme_self_test_started_into, write_prefixed_debug_err_into, write_prefixed_str_err_into,
    write_storage_summary_json_into, write_task_persist_into, write_vfs_doc_path_into,
    write_vfs_doc_payload_into, write_vfs_doc_replace_payload_into,
    write_vfs_one_file_payload_into, write_vol_joined_path_into, write_zim_cluster_too_large_into,
    write_zim_unsupported_comp_into,
};
use cranos_runtime::xapian_hwid_hotpath::{
    ELF_STORE_MAX_ELF_BYTES, encode_elf_store_into, verify_elf_store_header,
};

struct CountingAlloc;

thread_local! {
    static TLS_COUNTING: Cell<bool> = const { Cell::new(false) };
    static TLS_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static TLS_REALLOCS: Cell<usize> = const { Cell::new(0) };
    static TLS_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TLS_COUNTING.try_with(|c| {
            if c.get() {
                let _ = TLS_ALLOCS.try_with(|n| n.set(n.get().saturating_add(1)));
                let _ = TLS_BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TLS_COUNTING.try_with(|c| {
            if c.get() {
                let _ = TLS_REALLOCS.try_with(|n| n.set(n.get().saturating_add(1)));
                let _ = TLS_BYTES.try_with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TLS_COUNTING.try_with(|c| {
            if c.get() {
                let _ = TLS_ALLOCS.try_with(|n| n.set(n.get().saturating_add(1)));
                let _ = TLS_BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }
}

struct AllocGuard;

impl Drop for AllocGuard {
    fn drop(&mut self) {
        let _ = TLS_COUNTING.try_with(|c| c.set(false));
    }
}

fn measure_allocs<F: FnOnce() -> R, R>(f: F) -> (R, (usize, usize, usize)) {
    // Pre-initialize all thread-local slots before enabling counting.
    TLS_ALLOCS.with(|n| n.set(0));
    TLS_REALLOCS.with(|n| n.set(0));
    TLS_BYTES.with(|b| b.set(0));
    TLS_COUNTING.with(|c| c.set(true));
    let _guard = AllocGuard;
    let res = f();
    TLS_COUNTING.with(|c| c.set(false));
    let counts = (
        TLS_ALLOCS.with(Cell::get),
        TLS_REALLOCS.with(Cell::get),
        TLS_BYTES.with(Cell::get),
    );
    (res, counts)
}

const VENTOY_GUID: [u8; 16] = [
    0x20, 0x20, 0x77, 0x77, 0x77, 0x2e, 0x76, 0x65, 0x6e, 0x74, 0x6f, 0x79, 0x2e, 0x6e, 0x65, 0x74,
];

fn make_gpt_entry_with_name(name: &str) -> [u8; 128] {
    let mut e = [0u8; 128];
    for (i, ch) in name.encode_utf16().take(36).enumerate() {
        e[56 + i * 2..56 + i * 2 + 2].copy_from_slice(&ch.to_le_bytes());
    }
    e
}

fn make_valid_iso_pvd(root_lba: u32, root_len: u32) -> [u8; 2048] {
    let mut pvd = [0u8; 2048];
    pvd[0] = 1;
    pvd[1..6].copy_from_slice(b"CD001");
    pvd[6] = 1;
    pvd[128..130].copy_from_slice(&2048u16.to_le_bytes());
    pvd[158..162].copy_from_slice(&root_lba.to_le_bytes());
    pvd[166..170].copy_from_slice(&root_len.to_le_bytes());
    pvd
}

fn make_valid_joliet_svd(esc: &[u8; 3], root_lba: u32, root_len: u32) -> [u8; 2048] {
    let mut vd = [0u8; 2048];
    vd[0] = 2;
    vd[1..6].copy_from_slice(b"CD001");
    vd[88..91].copy_from_slice(esc);
    vd[158..162].copy_from_slice(&root_lba.to_le_bytes());
    vd[166..170].copy_from_slice(&root_len.to_le_bytes());
    vd
}

fn make_valid_ventoy_os_param(
    img_path: &str,
    part_id: u16,
    disk_size: u64,
    img_size: u64,
) -> [u8; 512] {
    let mut raw = [0u8; 512];
    raw[0..16].copy_from_slice(&VENTOY_GUID);
    raw[17..33].copy_from_slice(&[
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 9, 10, 11, 12, 13, 14, 15, 16,
    ]);
    raw[33..41].copy_from_slice(&disk_size.to_le_bytes());
    raw[41..43].copy_from_slice(&part_id.to_le_bytes());
    let pb = img_path.as_bytes();
    let take = pb.len().min(383);
    raw[45..45 + take].copy_from_slice(&pb[..take]);
    raw[429..437].copy_from_slice(&img_size.to_le_bytes());
    raw[481..485].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    let sum = raw.iter().copied().fold(0u8, u8::wrapping_add);
    raw[16] = 0u8.wrapping_sub(sum);
    raw
}

fn make_valid_ventoy_img_loc(regions: &[(u32, u32, u64)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(28 + regions.len() * 16);
    out.extend_from_slice(&VENTOY_GUID);
    out.extend_from_slice(&2048u32.to_le_bytes());
    out.extend_from_slice(&512u32.to_le_bytes());
    out.extend_from_slice(&(regions.len() as u32).to_le_bytes());
    for &(cnt, img_s, disk_s) in regions {
        out.extend_from_slice(&cnt.to_le_bytes());
        out.extend_from_slice(&img_s.to_le_bytes());
        out.extend_from_slice(&disk_s.to_le_bytes());
    }
    out
}

fn make_valid_exfat_vbr(
    bps_shift: u8,
    spc_shift: u8,
    fat_off: u32,
    heap_off: u32,
    clusters: u32,
    root: u32,
) -> [u8; 512] {
    let mut vbr = [0u8; 512];
    vbr[3..11].copy_from_slice(b"EXFAT   ");
    vbr[80..84].copy_from_slice(&fat_off.to_le_bytes());
    vbr[88..92].copy_from_slice(&heap_off.to_le_bytes());
    vbr[92..96].copy_from_slice(&clusters.to_le_bytes());
    vbr[96..100].copy_from_slice(&root.to_le_bytes());
    vbr[108] = bps_shift;
    vbr[109] = spc_shift;
    vbr[510] = 0x55;
    vbr[511] = 0xAA;
    vbr
}

fn make_valid_fat32_bpb(
    secs_per_clus: u8,
    rsvd_secs: u16,
    num_fats: u8,
    tot32: u32,
    fat32_secs: u32,
    root_cluster: u32,
) -> [u8; 512] {
    let mut bpb = [0u8; 512];
    bpb[11..13].copy_from_slice(&512u16.to_le_bytes());
    bpb[13] = secs_per_clus;
    bpb[14..16].copy_from_slice(&rsvd_secs.to_le_bytes());
    bpb[16] = num_fats;
    bpb[32..36].copy_from_slice(&tot32.to_le_bytes());
    bpb[36..40].copy_from_slice(&fat32_secs.to_le_bytes());
    bpb[44..48].copy_from_slice(&root_cluster.to_le_bytes());
    bpb[510] = 0x55;
    bpb[511] = 0xAA;
    bpb
}

fn fnv_mix(mut h: u64, bytes: &[u8]) -> u64 {
    let (chunks, rem) = bytes.as_chunks::<8>();
    for chunk in chunks {
        h = h.rotate_left(5) ^ u64::from_le_bytes(*chunk);
        h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    for &b in rem {
        h = h.rotate_left(5) ^ u64::from(b);
        h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    h
}

#[derive(Debug)]
struct SampleDebugErr {
    code: u32,
    tag: &'static str,
}

#[test]
fn parity_prefix_preservation_and_overwrite_all_helpers() {
    let mut buf = String::new();

    // 1. NVMe helpers
    for (bus, dev, func) in [
        (0u8, 0u8, 0u8),
        (0x04, 0x00, 0),
        (0xFF, 0x1F, 7),
        (0xAB, 0xCD, 12),
        (0x12, 0x34, 255),
    ] {
        let mut stack = [0u8; 16];
        let got = format_nvme_bdf_tag_stack(bus, dev, func, &mut stack);
        let want = format!("[nvme] {bus:02x}:{dev:02x}.{func}");
        assert_eq!(got, want);
    }

    for extended in [false, true] {
        let want = format!(
            "started {} NVMe Device Self-Test on nvme{} '{}' (poll with self_test_log)",
            if extended { "Extended" } else { "Short" },
            2,
            "Samsung SSD 990 PRO 2TB"
        );
        buf.clear();
        buf.push_str("PREFIX:");
        append_nvme_self_test_started_into(extended, 2, "Samsung SSD 990 PRO 2TB", &mut buf);
        assert_eq!(buf, format!("PREFIX:{want}"));
        buf.clear();
        buf.push_str("STALE_DATA");
        write_nvme_self_test_started_into(extended, 2, "Samsung SSD 990 PRO 2TB", &mut buf);
        assert_eq!(buf, want);
    }

    let want_disk = "  Disk 1 (nvme0n1, 1863 GiB, 512B/sec):\n";
    buf.clear();
    buf.push_str("PREFIX:");
    append_nvme_gpt_disk_header_into(1, 0, 1, 1863, 512, &mut buf);
    assert_eq!(buf, format!("PREFIX:{want_disk}"));
    buf.push_str("STALE");
    write_nvme_gpt_disk_header_into(1, 0, 1, 1863, 512, &mut buf);
    assert_eq!(buf, want_disk);

    let raw_gpt = make_gpt_entry_with_name("EFI System Partition");
    let mut want_part = format!(
        "    p{}: {:12} {:>7} MiB (LBA {}..{}) '",
        1, "EFI System", 512, 2048, 1050623
    );
    gpt_entry_name_ascii_push(&raw_gpt, &mut want_part);
    want_part.push_str("'\n");
    buf.clear();
    buf.push_str("PREFIX:");
    append_nvme_gpt_part_line_into(1, "EFI System", 512, 2048, 1050623, &raw_gpt, &mut buf);
    assert_eq!(buf, format!("PREFIX:{want_part}"));
    write_nvme_gpt_part_line_into(1, "EFI System", 512, 2048, 1050623, &raw_gpt, &mut buf);
    assert_eq!(buf, want_part);

    let want_banner = "  [nvme0] 'WD_BLACK SN850X':\n";
    buf.clear();
    buf.push_str("PREFIX:");
    append_nvme_ctrl_banner_into(0, "WD_BLACK SN850X", &mut buf);
    assert_eq!(buf, format!("PREFIX:{want_banner}"));
    write_nvme_ctrl_banner_into(0, "WD_BLACK SN850X", &mut buf);
    assert_eq!(buf, want_banner);

    // 2. ZIM helpers
    assert_eq!(
        parse_zim_cluster_header(0x15),
        Ok(ZimClusterHeader {
            comp: 5,
            extended: true
        })
    );
    assert_eq!(
        parse_zim_cluster_header(0x04),
        Ok(ZimClusterHeader {
            comp: 4,
            extended: false
        })
    );
    assert_eq!(
        validate_zim_cluster_span(100, 1025, 16 * 1024 * 1024),
        Ok(924)
    );

    let mime_raw = b"text/html\0image/png\0\xFF\xFE\0\0ignored\0";
    let mut mimes = Vec::new();
    let visited = visit_zim_mime_list(mime_raw, 16, |m| mimes.push(m));
    assert_eq!(visited, 3);
    assert_eq!(
        mimes,
        ["text/html", "image/png", "application/octet-stream"]
    );

    let want_too_large = "compressed cluster too large (17825792 B)";
    buf.clear();
    buf.push_str("PREFIX:");
    append_zim_cluster_too_large_into(17_825_792, &mut buf);
    assert_eq!(buf, format!("PREFIX:{want_too_large}"));
    write_zim_cluster_too_large_into(17_825_792, &mut buf);
    assert_eq!(buf, want_too_large);

    let want_comp = "unsupported ZIM cluster compression 9";
    buf.clear();
    buf.push_str("PREFIX:");
    append_zim_unsupported_comp_into(9, &mut buf);
    assert_eq!(buf, format!("PREFIX:{want_comp}"));
    write_zim_unsupported_comp_into(9, &mut buf);
    assert_eq!(buf, want_comp);

    let want_str_err = "ESP persist failed: disk full";
    buf.clear();
    buf.push_str("PREFIX:");
    append_prefixed_str_err_into("ESP persist failed: ", "disk full", &mut buf);
    assert_eq!(buf, format!("PREFIX:{want_str_err}"));
    write_prefixed_str_err_into("ESP persist failed: ", "disk full", &mut buf);
    assert_eq!(buf, want_str_err);

    let dbg_err = SampleDebugErr {
        code: 42,
        tag: "corrupt",
    };
    assert_eq!((dbg_err.code, dbg_err.tag), (42, "corrupt"));
    let want_dbg = format!("zstd decode: {dbg_err:?}");
    buf.clear();
    buf.push_str("PREFIX:");
    append_prefixed_debug_err_into("zstd decode: ", &dbg_err, &mut buf);
    assert_eq!(buf, format!("PREFIX:{want_dbg}"));
    write_prefixed_debug_err_into("zstd decode: ", &dbg_err, &mut buf);
    assert_eq!(buf, want_dbg);

    // 3. ISO 9660 & Ventoy helpers
    let pvd = make_valid_iso_pvd(24, 4096);
    let parsed_pvd = parse_iso9660_pvd(&pvd).expect("valid PVD");
    assert_eq!(parsed_pvd.block_size, 2048);
    assert_eq!(parsed_pvd.root_offset, 24 * 2048);
    assert_eq!(parsed_pvd.root_len, 4096);

    for esc in [b"%/@", b"%/C", b"%/E"] {
        let svd = make_valid_joliet_svd(esc, 32, 6144);
        let j = parse_iso9660_joliet_svd(&svd, 2048).expect("valid Joliet SVD");
        assert_eq!(j.root_offset, 32 * 2048);
        assert_eq!(j.root_len, 6144);
    }

    let os_param = make_valid_ventoy_os_param("/cranos-live.iso", 1, 64_000_000_000, 1_234_567_890);
    let parsed_v = parse_ventoy_os_param(&os_param, &VENTOY_GUID).expect("valid VentoyOsParam");
    assert_eq!(parsed_v.part_id, 1);
    assert_eq!(parsed_v.disk_size, 64_000_000_000);
    assert_eq!(parsed_v.img_size, 1_234_567_890);
    assert_eq!(
        &os_param[45..45 + parsed_v.img_path_len],
        b"/cranos-live.iso"
    );

    let loc = make_valid_ventoy_img_loc(&[(10, 20, 4000), (5, 0, 1000), (8, 10, 2000)]);
    let mut regions = vec![(999, 999, 999)];
    assert!(parse_ventoy_img_loc_regions_into(
        &loc,
        &VENTOY_GUID,
        &mut regions
    ));
    assert_eq!(
        regions,
        vec![
            (0, 1000 * 512, 5 * 2048),
            (10 * 2048, 2000 * 512, 8 * 2048),
            (20 * 2048, 4000 * 512, 10 * 2048),
        ]
    );

    let want_unmatched = "detected path='/cranos.iso' (backing disk not matched)";
    buf.clear();
    buf.push_str("PREFIX:");
    append_iso_ventoy_unmatched_into("/cranos.iso", &mut buf);
    assert_eq!(buf, format!("PREFIX:{want_unmatched}"));
    write_iso_ventoy_unmatched_into("/cranos.iso", &mut buf);
    assert_eq!(buf, want_unmatched);

    let want_vreg = "ventoy:disk2:/cranos.iso (3 extent(s))";
    buf.clear();
    buf.push_str("PREFIX:");
    append_iso_ventoy_regions_src_into(2, "/cranos.iso", 3, &mut buf);
    assert_eq!(buf, format!("PREFIX:{want_vreg}"));
    write_iso_ventoy_regions_src_into(2, "/cranos.iso", 3, &mut buf);
    assert_eq!(buf, want_vreg);

    let want_vexf = "ventoy-exfat:disk2p1:/cranos.iso";
    buf.clear();
    buf.push_str("PREFIX:");
    append_iso_ventoy_exfat_src_into(2, 1, "/cranos.iso", &mut buf);
    assert_eq!(buf, format!("PREFIX:{want_vexf}"));
    write_iso_ventoy_exfat_src_into(2, 1, "/cranos.iso", &mut buf);
    assert_eq!(buf, want_vexf);

    for (base, name, want) in [
        ("/", "qwen.gguf", "/qwen.gguf"),
        ("/models", "qwen.gguf", "/models/qwen.gguf"),
    ] {
        buf.clear();
        buf.push_str("PREFIX:");
        append_fs_joined_path_into(base, name, &mut buf);
        assert_eq!(buf, format!("PREFIX:{want}"));
        write_fs_joined_path_into(base, name, &mut buf);
        assert_eq!(buf, want);
    }

    for (prefix, idx, base, name, want) in [
        ("iso", 0, "/", "wiki.zim", "/iso0/wiki.zim"),
        (
            "iso",
            1,
            "/cranos/kiwix",
            "wiki.zim",
            "/iso1/cranos/kiwix/wiki.zim",
        ),
        ("exfat", 2, "/", "cranos.iso", "/exfat2/cranos.iso"),
        ("exfat", 0, "/kiwix", "arch.zim", "/exfat0/kiwix/arch.zim"),
    ] {
        buf.clear();
        buf.push_str("PREFIX:");
        append_vol_joined_path_into(prefix, idx, base, name, &mut buf);
        assert_eq!(buf, format!("PREFIX:{want}"));
        write_vol_joined_path_into(prefix, idx, base, name, &mut buf);
        assert_eq!(buf, want);
    }

    // 4. exFAT helpers
    let vbr = make_valid_exfat_vbr(9, 6, 128, 2048, 65_536, 4);
    let parsed_exfat = parse_exfat_vbr(&vbr, 1_048_576).expect("valid exFAT VBR");
    assert_eq!(parsed_exfat.cluster_size, 32_768);
    assert_eq!(parsed_exfat.fat_byte_start, 1_048_576 + 128 * 512);
    assert_eq!(parsed_exfat.heap_byte_start, 1_048_576 + 2048 * 512);
    assert_eq!(parsed_exfat.cluster_count, 65_536);
    assert_eq!(parsed_exfat.root_cluster, 4);

    buf.clear();
    buf.push_str("PREFIX:");
    append_exfat_summary_line_into(core::iter::empty(), &mut buf);
    assert_eq!(buf, "PREFIX:0 exFAT vol(s)");
    write_exfat_summary_line_into(core::iter::empty(), &mut buf);
    assert_eq!(buf, "0 exFAT vol(s)");

    let exfat_entries = [
        ExfatSummaryEntry {
            vol_idx: 0,
            label: "VENTOY",
            disk_name: "usb0",
            part_num: 1,
        },
        ExfatSummaryEntry {
            vol_idx: 1,
            label: "MEDIA",
            disk_name: "nvme1n1",
            part_num: 2,
        },
    ];
    let want_exfat_sum = "2 exFAT vol(s): exfat0('VENTOY',usb0p1) exfat1('MEDIA',nvme1n1p2)";
    buf.clear();
    buf.push_str("PREFIX:");
    append_exfat_summary_line_into(exfat_entries.iter().copied(), &mut buf);
    assert_eq!(buf, format!("PREFIX:{want_exfat_sum}"));
    write_exfat_summary_line_into(exfat_entries.iter().copied(), &mut buf);
    assert_eq!(buf, want_exfat_sum);

    // 5. FAT32 & VFS-RO helpers
    let bpb = make_valid_fat32_bpb(8, 32, 2, 1_048_576, 1024, 2);
    let parsed_fat = parse_fat32_bpb(&bpb, 1_048_576).expect("valid FAT32 BPB");
    assert_eq!(parsed_fat.cluster_bytes, 4096);
    assert_eq!(parsed_fat.fat_byte_start, 1_048_576 + 32 * 512);
    assert_eq!(parsed_fat.fat_bytes, 1024 * 512);
    assert_eq!(parsed_fat.data_byte_start, 1_048_576 + (32 + 2048) * 512);
    assert_eq!(
        fat32_cluster_disk_byte(
            parsed_fat.data_byte_start,
            parsed_fat.cluster_bytes,
            parsed_fat.total_clusters,
            2
        ),
        Some(parsed_fat.data_byte_start)
    );
    assert_eq!(
        fat32_cluster_disk_byte(
            parsed_fat.data_byte_start,
            parsed_fat.cluster_bytes,
            parsed_fat.total_clusters,
            5
        ),
        Some(parsed_fat.data_byte_start + 3 * 4096)
    );

    buf.clear();
    buf.push_str("PREFIX:");
    append_vfs_doc_path_into("/home/user/docs", "notes.md", &mut buf);
    assert_eq!(buf, "PREFIX:/home/user/docs/notes.md");
    write_vfs_doc_path_into("/home/user/docs", "notes.md", &mut buf);
    assert_eq!(buf, "/home/user/docs/notes.md");

    let mut payload = vec![0xAA; 16];
    let plen = write_vfs_one_file_payload_into("/docs/a.txt", b"hello", &mut payload);
    assert_eq!(plen, 11);
    assert_eq!(payload, b"/docs/a.txthello");
    let plen2 = write_vfs_doc_payload_into("/docs", Some("a.txt"), b"world", &mut payload);
    assert_eq!(plen2, 11);
    assert_eq!(payload, b"/docs/a.txtworld");
    let plen3 = write_vfs_doc_payload_into("/docs", None, b"", &mut payload);
    assert_eq!(plen3, 5);
    assert_eq!(payload, b"/docs");
    let aux0 = write_vfs_doc_replace_payload_into("/docs", ".tmp1", "report.txt", &mut payload);
    assert_eq!(aux0, 11);
    assert_eq!(payload, b"/docs/.tmp1/docs/report.txt");

    // 6. ELF store, tasks persist & nested storage summary JSON
    let mods = [
        ("alpha", &b"\x7fELFmod1"[..]),
        ("beta_2", &b"\x7fELFmodule_two"[..]),
    ];
    let expected_len = elf_store_encoded_len(mods.iter().map(|&(n, b)| (n, b.len()))).expect("len");
    let mut encoded = Vec::with_capacity(expected_len);
    encode_elf_store_into(mods.iter().copied(), &mut encoded).expect("encode");
    assert_eq!(encoded.len(), expected_len);
    let (count, entry_payload) = verify_elf_store_header(&encoded).expect("header");
    assert_eq!(count, 2);
    let mut decoded_mods = Vec::new();
    visit_elf_store_entries(entry_payload, count, |name, bytes| {
        decoded_mods.push((name, bytes));
        Ok(())
    })
    .expect("visit");
    assert_eq!(decoded_mods, mods);

    let want_cap = format!("ELF exceeds {} KiB cap", ELF_STORE_MAX_ELF_BYTES >> 10);
    buf.clear();
    buf.push_str("PREFIX:");
    append_elf_exceeds_kib_err_into(ELF_STORE_MAX_ELF_BYTES, &mut buf);
    assert_eq!(buf, format!("PREFIX:{want_cap}"));
    write_elf_exceeds_kib_err_into(ELF_STORE_MAX_ELF_BYTES, &mut buf);
    assert_eq!(buf, want_cap);

    let want_gate = "verification gate mismatch: got rax=7, want 42";
    buf.clear();
    buf.push_str("PREFIX:");
    append_elf_gate_mismatch_err_into(7, 42, &mut buf);
    assert_eq!(buf, format!("PREFIX:{want_gate}"));
    write_elf_gate_mismatch_err_into(7, 42, &mut buf);
    assert_eq!(buf, want_gate);

    let want_full = "module registry full (max 16)";
    buf.clear();
    buf.push_str("PREFIX:");
    append_elf_registry_full_err_into(16, &mut buf);
    assert_eq!(buf, format!("PREFIX:{want_full}"));
    write_elf_registry_full_err_into(16, &mut buf);
    assert_eq!(buf, want_full);

    let mut task_stack = [0u8; 4100];
    let framed = encode_task_persist_stack(0x1234_5678, b"cpu=60", &mut task_stack).expect("stack");
    assert_eq!(framed, b"\x78\x56\x34\x12cpu=60");
    let mut task_vec = vec![0xFF, 0xEE];
    append_task_persist_into(0x1234_5678, b"cpu=60", &mut task_vec);
    assert_eq!(task_vec, b"\xFF\xEE\x78\x56\x34\x12cpu=60");
    write_task_persist_into(0x1234_5678, b"cpu=60", &mut task_vec);
    assert_eq!(task_vec, framed);

    let counts = StorageSubsystemCounts {
        nvme_disks: 2,
        fat32_esp: 1,
        fat32_data: 1,
        exfat_vols: 2,
        iso_vols: 1,
        zim_archives: 5,
        elf_modules: 3,
    };
    let want_counts = "{\"nvme_disks\":2,\"fat32_esp\":1,\"fat32_data\":1,\"exfat_vols\":2,\"iso_vols\":1,\"zim_archives\":5,\"elf_modules\":3}";
    buf.clear();
    buf.push_str("PREFIX:");
    counts.append_json_into(&mut buf);
    assert_eq!(buf, format!("PREFIX:{want_counts}"));
    counts.write_json_into(&mut buf);
    assert_eq!(buf, want_counts);

    let want_env = format!("{{\"ok\":true,\"counts\":{want_counts}}}");
    buf.clear();
    buf.push_str("PREFIX:");
    append_storage_summary_json_into(true, &counts, &mut buf);
    assert_eq!(buf, format!("PREFIX:{want_env}"));
    buf.push_str("STALE");
    write_storage_summary_json_into(true, &counts, &mut buf);
    assert_eq!(buf, want_env);
}

#[test]
fn adversarial_probes_fail_closed_storage_fs_parsers() {
    let mut denied = 0usize;

    // 1. Exhaustive 256-value ZIM cluster header probe (192 invalid comp nibbles rejected).
    for byte in 0u8..=255 {
        let comp = byte & 0x0F;
        match parse_zim_cluster_header(byte) {
            Ok(h) => {
                assert!(matches!(comp, 0 | 1 | 4 | 5));
                assert_eq!(h.comp, comp);
                assert_eq!(h.extended, (byte & 0x10) != 0);
            }
            Err(bad) => {
                assert!(!matches!(comp, 0 | 1 | 4 | 5));
                assert_eq!(bad, comp);
                denied += 1;
            }
        }
    }

    // 2. ZIM cluster span overflow/inversion/empty probes (100 probes).
    for i in 0u64..100 {
        let res = match i % 4 {
            0 => validate_zim_cluster_span(1000 + i, 1000 + i, 1024),
            1 => validate_zim_cluster_span(1000 + i + 1, 1000 + i, 1024),
            2 => validate_zim_cluster_span(0, 1026 + i, 1024),
            _ => validate_zim_cluster_span(0, u64::MAX - i, 16 * 1024 * 1024),
        };
        assert!(res.is_err());
        if i % 4 == 0 {
            assert_eq!(res, Err(ZimClusterSpanError::Empty));
        } else if i % 4 == 1 {
            assert_eq!(res, Err(ZimClusterSpanError::Inverted));
        } else {
            assert!(matches!(res, Err(ZimClusterSpanError::TooLarge(_))));
        }
        denied += 1;
    }

    // 3. ISO 9660 PVD & Joliet SVD malformed probes (120 probes).
    let good_pvd = make_valid_iso_pvd(20, 2048);
    let good_svd = make_valid_joliet_svd(b"%/E", 24, 2048);
    for i in 0usize..120 {
        if i < 40 {
            let len = (i * 47) % 2048;
            assert!(parse_iso9660_pvd(&good_pvd[..len]).is_none());
            assert!(parse_iso9660_joliet_svd(&good_svd[..len], 2048).is_none());
        } else if i < 80 {
            let mut bad = good_pvd;
            match i % 5 {
                0 => bad[0] = 2,
                1 => bad[1] = b'X',
                2 => bad[6] = 2,
                3 => bad[128..130].copy_from_slice(&4096u16.to_le_bytes()),
                _ => bad[128..130].copy_from_slice(&0u16.to_le_bytes()),
            }
            assert!(parse_iso9660_pvd(&bad).is_none());
        } else {
            let mut bad = good_svd;
            match i % 4 {
                0 => bad[0] = 1,
                1 => bad[2] = b'Z',
                2 => bad[88..91].copy_from_slice(b"%/X"),
                _ => assert!(parse_iso9660_joliet_svd(&bad, 0).is_none()),
            }
            if i % 4 != 3 {
                assert!(parse_iso9660_joliet_svd(&bad, 2048).is_none());
            }
        }
        denied += 1;
    }

    // 4. Ventoy OS param & image location probes (120 probes).
    let good_ventoy = make_valid_ventoy_os_param("/boot.iso", 1, 1_000_000, 500_000);
    let mut reg_out = vec![(1, 2, 3)];
    for i in 0usize..120 {
        if i < 60 {
            let mut bad = good_ventoy;
            let idx = (i * 7) % 512;
            bad[idx] ^= 0x01;
            assert!(parse_ventoy_os_param(&bad, &VENTOY_GUID).is_none());
        } else {
            reg_out.push((7, 8, 9));
            let ok = match i % 5 {
                0 => parse_ventoy_img_loc_regions_into(&[0u8; 27], &VENTOY_GUID, &mut reg_out),
                1 => {
                    let mut bad = make_valid_ventoy_img_loc(&[(1, 0, 0)]);
                    bad[0] ^= 0xFF;
                    parse_ventoy_img_loc_regions_into(&bad, &VENTOY_GUID, &mut reg_out)
                }
                2 => {
                    let mut bad = make_valid_ventoy_img_loc(&[(1, 0, 0)]);
                    bad[16..20].copy_from_slice(&0u32.to_le_bytes());
                    parse_ventoy_img_loc_regions_into(&bad, &VENTOY_GUID, &mut reg_out)
                }
                3 => {
                    let mut bad = make_valid_ventoy_img_loc(&[(1, 0, 0)]);
                    bad[24..28].copy_from_slice(&0u32.to_le_bytes());
                    parse_ventoy_img_loc_regions_into(&bad, &VENTOY_GUID, &mut reg_out)
                }
                _ => {
                    let bad = make_valid_ventoy_img_loc(&[(1, 0, u64::MAX)]);
                    parse_ventoy_img_loc_regions_into(&bad, &VENTOY_GUID, &mut reg_out)
                }
            };
            assert!(!ok);
            assert!(reg_out.is_empty());
        }
        denied += 1;
    }

    // 5. exFAT VBR & FAT32 BPB / cluster bounds probes (160 probes).
    let good_exfat = make_valid_exfat_vbr(9, 6, 128, 2048, 65_536, 4);
    let good_fat32 = make_valid_fat32_bpb(8, 32, 2, 1_048_576, 1024, 2);
    for i in 0usize..160 {
        if i < 80 {
            let mut bad = good_exfat;
            match i % 8 {
                0 => bad[3] = b'X',
                1 => bad[510] = 0,
                2 => bad[108] = 8,
                3 => bad[108] = 13,
                4 => {
                    bad[108] = 12;
                    bad[109] = 14;
                }
                5 => bad[92..96].copy_from_slice(&1u32.to_le_bytes()),
                6 => bad[96..100].copy_from_slice(&1u32.to_le_bytes()),
                _ => bad[88..92].copy_from_slice(&128u32.to_le_bytes()),
            }
            assert!(parse_exfat_vbr(&bad, 0).is_none());
        } else {
            let mut bad = good_fat32;
            match i % 8 {
                0 => bad[511] = 0,
                1 => bad[11..13].copy_from_slice(&1024u16.to_le_bytes()),
                2 => bad[13] = 3,
                3 => bad[16] = 0,
                4 => bad[17..19].copy_from_slice(&512u16.to_le_bytes()),
                5 => bad[32..36].copy_from_slice(&10_000u32.to_le_bytes()),
                6 => bad[36..40].copy_from_slice(&10u32.to_le_bytes()),
                _ => {
                    assert!(fat32_cluster_disk_byte(4096, 4096, 100_000, 1).is_none());
                    assert!(fat32_cluster_disk_byte(4096, 4096, 100_000, 100_002).is_none());
                    assert!(fat32_cluster_disk_byte(u64::MAX - 10, 4096, 100_000, 10).is_none());
                }
            }
            if i % 8 != 7 {
                assert!(parse_fat32_bpb(&bad, 0).is_none());
            }
        }
        denied += 1;
    }

    // 6. ELF store & tasks stack persistence fail-closed probes (108 probes).
    let oversized_task = vec![b'A'; 4097];
    let mut task_stack = [0u8; 4100];
    assert!(encode_task_persist_stack(0, &oversized_task, &mut task_stack).is_none());
    denied += 1;
    assert!(elf_store_encoded_len([("a", usize::MAX)].into_iter()).is_none());
    denied += 1;

    for i in 0usize..106 {
        let bad_payload: Vec<u8> = match i % 6 {
            0 => vec![1, 0], // truncated name len
            1 => {
                let mut v = 10u32.to_le_bytes().to_vec();
                v.extend_from_slice(b"short");
                v
            }
            2 => {
                let mut v = 2u32.to_le_bytes().to_vec();
                v.extend_from_slice(&[0xFF, 0xFE]);
                v
            }
            3 => {
                let mut v = 7u32.to_le_bytes().to_vec();
                v.extend_from_slice(b"../evil");
                v.extend_from_slice(&0u32.to_le_bytes());
                v
            }
            4 => {
                let mut v = 3u32.to_le_bytes().to_vec();
                v.extend_from_slice(b"mod");
                v.extend_from_slice(&((ELF_STORE_MAX_ELF_BYTES as u32) + 1).to_le_bytes());
                v
            }
            _ => {
                let mut v = 3u32.to_le_bytes().to_vec();
                v.extend_from_slice(b"mod");
                v.extend_from_slice(&16u32.to_le_bytes());
                v.extend_from_slice(b"only5");
                v
            }
        };
        assert!(visit_elf_store_entries(&bad_payload, 1, |_, _| Ok(())).is_err());
        denied += 1;
    }

    assert!(
        denied >= 800,
        "expected >= 800 adversarial probes, got {denied}"
    );
}

#[test]
fn zero_alloc_steady_state_canary() {
    let raw_gpt = make_gpt_entry_with_name("CranOS Boot ESP");
    let pvd = make_valid_iso_pvd(24, 4096);
    let svd = make_valid_joliet_svd(b"%/E", 30, 8192);
    let ventoy_os =
        make_valid_ventoy_os_param("/cranos-live.iso", 1, 64_000_000_000, 1_234_567_890);
    let ventoy_loc = make_valid_ventoy_img_loc(&[(10, 20, 4000), (5, 0, 1000), (8, 10, 2000)]);
    let exfat_vbr = make_valid_exfat_vbr(9, 6, 128, 2048, 65_536, 4);
    let fat32_bpb = make_valid_fat32_bpb(8, 32, 2, 1_048_576, 1024, 2);
    let exfat_entries = [
        ExfatSummaryEntry {
            vol_idx: 0,
            label: "VENTOY",
            disk_name: "usb0",
            part_num: 1,
        },
        ExfatSummaryEntry {
            vol_idx: 1,
            label: "DATA",
            disk_name: "nvme0n1",
            part_num: 3,
        },
    ];
    let mime_raw = b"text/html\0text/css\0application/javascript\0image/png\0\0";
    let mods = [
        ("fib", &b"\x7fELF0123456789"[..]),
        ("sum", &b"\x7fELFabcdef"[..]),
    ];
    let mut encoded_elf = Vec::new();
    encode_elf_store_into(mods.iter().copied(), &mut encoded_elf).expect("encode");
    let (elf_count, elf_payload) = verify_elf_store_header(&encoded_elf).expect("verify");
    let counts = StorageSubsystemCounts {
        nvme_disks: 2,
        fat32_esp: 1,
        fat32_data: 1,
        exfat_vols: 2,
        iso_vols: 1,
        zim_archives: 4,
        elf_modules: 2,
    };

    // Pre-warm all reusable scratch buffers before measuring.
    let mut text_buf = String::with_capacity(512);
    let mut payload_buf = Vec::with_capacity(512);
    let mut regions_buf: Vec<(u64, u64, u64)> = Vec::with_capacity(8);
    let mut tag_buf = [0u8; 16];
    let mut task_buf = [0u8; 4100];

    let (checksum, allocs) = measure_allocs(|| {
        let mut chk = 0x517C_C1B7_2722_0A95u64;
        for i in 0usize..1_000 {
            let tag = format_nvme_bdf_tag_stack(
                (i & 0xFF) as u8,
                ((i >> 3) & 0x1F) as u8,
                (i & 7) as u8,
                &mut tag_buf,
            );
            chk = fnv_mix(chk, tag.as_bytes());

            write_nvme_self_test_started_into(
                (i & 1) != 0,
                i & 3,
                "Samsung 990 PRO",
                &mut text_buf,
            );
            chk = fnv_mix(chk, text_buf.as_bytes());
            write_nvme_gpt_disk_header_into(i & 3, 0, 1, 1863, 512, &mut text_buf);
            append_nvme_gpt_part_line_into(
                1,
                "EFI System",
                512,
                2048,
                1_050_623,
                &raw_gpt,
                &mut text_buf,
            );
            append_nvme_ctrl_banner_into(0, "Samsung 990 PRO", &mut text_buf);
            chk = fnv_mix(chk, text_buf.as_bytes());

            let hdr = parse_zim_cluster_header(0x15).expect("hdr");
            let span =
                validate_zim_cluster_span(100, 1024 + (i as u64), 16 * 1024 * 1024).expect("span");
            let mut mlen = 0usize;
            let mc = visit_zim_mime_list(mime_raw, 16, |m| mlen += m.len());
            chk = chk.rotate_left(5)
                ^ ((hdr.comp as u64) + (span as u64) + (mc as u64) + (mlen as u64));
            write_zim_cluster_too_large_into(17_000_000 + i, &mut text_buf);
            append_zim_unsupported_comp_into(7, &mut text_buf);
            chk = fnv_mix(chk, text_buf.as_bytes());

            let p = parse_iso9660_pvd(&pvd).expect("pvd");
            let j = parse_iso9660_joliet_svd(&svd, p.block_size).expect("svd");
            let vo = parse_ventoy_os_param(&ventoy_os, &VENTOY_GUID).expect("vo");
            assert!(parse_ventoy_img_loc_regions_into(
                &ventoy_loc,
                &VENTOY_GUID,
                &mut regions_buf
            ));
            chk = chk.rotate_left(5) ^ (j.root_offset ^ vo.img_size ^ regions_buf.len() as u64);
            write_iso_ventoy_regions_src_into(0, "/cranos.iso", regions_buf.len(), &mut text_buf);
            append_iso_ventoy_exfat_src_into(0, 1, "/cranos.iso", &mut text_buf);
            append_iso_ventoy_unmatched_into("/cranos.iso", &mut text_buf);
            append_vol_joined_path_into("iso", 0, "/cranos/kiwix", "wiki.zim", &mut text_buf);
            chk = fnv_mix(chk, text_buf.as_bytes());

            let ev = parse_exfat_vbr(&exfat_vbr, 1_048_576).expect("exfat");
            write_exfat_summary_line_into(exfat_entries.iter().copied(), &mut text_buf);
            append_fs_joined_path_into("/models", "qwen.gguf", &mut text_buf);
            chk = fnv_mix(chk.rotate_left(5) ^ ev.heap_byte_start, text_buf.as_bytes());

            let fb = parse_fat32_bpb(&fat32_bpb, 1_048_576).expect("fat32");
            let off = fat32_cluster_disk_byte(
                fb.data_byte_start,
                fb.cluster_bytes,
                fb.total_clusters,
                2 + (i as u32 & 63),
            )
            .expect("off");
            write_vfs_doc_path_into("/home/docs", "draft.md", &mut text_buf);
            let pl = write_vfs_doc_payload_into(
                "/home/docs",
                Some("draft.md"),
                b"payload-bytes",
                &mut payload_buf,
            );
            let ax = write_vfs_doc_replace_payload_into(
                "/home/docs",
                ".tmp",
                "draft.md",
                &mut payload_buf,
            );
            chk = fnv_mix(
                chk.rotate_left(5) ^ off ^ u64::from(pl) ^ u64::from(ax),
                &payload_buf,
            );

            let elen =
                elf_store_encoded_len(mods.iter().map(|&(n, b)| (n, b.len()))).expect("elen");
            let mut visited_bytes = 0usize;
            visit_elf_store_entries(elf_payload, elf_count, |n, b| {
                visited_bytes += n.len() + b.len();
                Ok(())
            })
            .expect("visit");
            write_elf_exceeds_kib_err_into(ELF_STORE_MAX_ELF_BYTES, &mut text_buf);
            append_elf_gate_mismatch_err_into(i as u64, 42, &mut text_buf);
            append_elf_registry_full_err_into(16, &mut text_buf);
            append_prefixed_str_err_into("ESP persist failed: ", "busy", &mut text_buf);
            let framed = encode_task_persist_stack(
                0xDEAD_BEEF ^ (i as u32),
                b"cpu=45;gpu=52",
                &mut task_buf,
            )
            .expect("task");
            write_storage_summary_json_into(true, &counts, &mut text_buf);
            chk = fnv_mix(
                chk.rotate_left(5) ^ (elen as u64) ^ (visited_bytes as u64),
                framed,
            );
            chk = fnv_mix(chk, text_buf.as_bytes());
        }
        chk
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        allocs,
        (0, 0, 0),
        "expected (0, 0, 0) allocations across 15,000+ steady-state storage hot-path ops, got {allocs:?}"
    );
}

struct AbabResult {
    name: &'static str,
    iters: usize,
    median_a_ns: u128,
    median_b_ns: u128,
    allocs_a: (usize, usize, usize),
    allocs_b: (usize, usize, usize),
}

fn run_paired_abab<FA, FB>(
    name: &'static str,
    iters: usize,
    mut run_a: FA,
    mut run_b: FB,
) -> AbabResult
where
    FA: FnMut(usize) -> u64,
    FB: FnMut(usize) -> u64,
{
    // Warm up caches/predictors briefly.
    let _ = black_box(run_a(0));
    let _ = black_box(run_b(0));

    let mut times_a = [0u128; 2];
    let mut times_b = [0u128; 2];
    let mut allocs_a = (0, 0, 0);
    let mut allocs_b = (0, 0, 0);

    for round in 0..2 {
        let t0 = Instant::now();
        let (ca, aa) = measure_allocs(|| {
            let mut s = 0x517C_C1B7_2722_0A95u64;
            for i in 0..iters {
                s = s.rotate_left(5) ^ black_box(run_a(i));
            }
            s
        });
        times_a[round] = t0.elapsed().as_nanos();
        allocs_a = aa;

        let t1 = Instant::now();
        let (cb, ab) = measure_allocs(|| {
            let mut s = 0x517C_C1B7_2722_0A95u64;
            for i in 0..iters {
                s = s.rotate_left(5) ^ black_box(run_b(i));
            }
            s
        });
        times_b[round] = t1.elapsed().as_nanos();
        allocs_b = ab;

        assert_eq!(
            ca, cb,
            "parity mismatch in ABAB benchmark {name} round {round}"
        );
    }

    assert!(allocs_a.0 > 0, "baseline A in {name} must allocate");
    assert_eq!(
        allocs_b,
        (0, 0, 0),
        "optimized B in {name} must perform (0, 0, 0) allocs"
    );

    AbabResult {
        name,
        iters,
        median_a_ns: (times_a[0] + times_a[1]) / 2,
        median_b_ns: (times_b[0] + times_b[1]) / 2,
        allocs_a,
        allocs_b,
    }
}

#[test]
fn paired_abab_microbenchmarks() {
    let raw_gpt = make_gpt_entry_with_name("CranOS Boot ESP");
    let mime_raw = b"text/html\0text/css\0application/javascript\0image/png\0image/webp\0\0";
    let ventoy_loc =
        make_valid_ventoy_img_loc(&[(10, 20, 4000), (5, 0, 1000), (8, 10, 2000), (12, 30, 6000)]);
    let exfat_entries = [
        ExfatSummaryEntry {
            vol_idx: 0,
            label: "VENTOY",
            disk_name: "usb0",
            part_num: 1,
        },
        ExfatSummaryEntry {
            vol_idx: 1,
            label: "DATA",
            disk_name: "nvme0n1",
            part_num: 3,
        },
        ExfatSummaryEntry {
            vol_idx: 2,
            label: "MODELS",
            disk_name: "nvme1n1",
            part_num: 1,
        },
    ];
    let mods = [
        ("alpha_mod", &b"\x7fELF0123456789abcdef"[..]),
        ("beta_mod", &b"\x7fELFfedcba9876543210"[..]),
    ];
    let mut encoded_elf = Vec::new();
    encode_elf_store_into(mods.iter().copied(), &mut encoded_elf).expect("encode");
    let (elf_count, elf_payload) = verify_elf_store_header(&encoded_elf).expect("verify");
    let counts = StorageSubsystemCounts {
        nvme_disks: 2,
        fat32_esp: 1,
        fat32_data: 1,
        exfat_vols: 3,
        iso_vols: 1,
        zim_archives: 6,
        elf_modules: 2,
    };

    let mut results = Vec::new();

    // 1. NVMe BDF + GPT report + ctrl banner + self-test
    let mut b_str = String::with_capacity(512);
    let mut b_tag = [0u8; 16];
    let nvme_model = black_box("Samsung 990 PRO");
    results.push(run_paired_abab(
        "nvme_bdf_gpt_banner_selftest",
        4_000,
        |i| {
            let bus = (i & 0xFF) as u8;
            let dev = ((i >> 3) & 0x1F) as u8;
            let func = (i & 7) as u8;
            let tag = format!("[nvme] {bus:02x}:{dev:02x}.{func}");
            let mut out = String::new();
            let _ = writeln!(
                out,
                "  Disk {} (nvme{}n{}, {} GiB, {}B/sec):",
                i & 3,
                0,
                1,
                1863,
                512
            );
            let _ = write!(
                out,
                "    p{}: {:12} {:>7} MiB (LBA {}..{}) '",
                1, "EFI System", 512, 2048, 1_050_623
            );
            gpt_entry_name_ascii_push(&raw_gpt, &mut out);
            out.push_str("'\n");
            let _ = writeln!(out, "  [nvme{}] '{}':", 0, nvme_model);
            let st = format!(
                "started {} NVMe Device Self-Test on nvme{} '{}' (poll with self_test_log)",
                if (i & 1) != 0 { "Extended" } else { "Short" },
                i & 3,
                nvme_model
            );
            fnv_mix(
                fnv_mix(fnv_mix(0, tag.as_bytes()), out.as_bytes()),
                st.as_bytes(),
            )
        },
        |i| {
            let bus = (i & 0xFF) as u8;
            let dev = ((i >> 3) & 0x1F) as u8;
            let func = (i & 7) as u8;
            let tag = format_nvme_bdf_tag_stack(bus, dev, func, &mut b_tag);
            write_nvme_gpt_disk_header_into(i & 3, 0, 1, 1863, 512, &mut b_str);
            append_nvme_gpt_part_line_into(
                1,
                "EFI System",
                512,
                2048,
                1_050_623,
                &raw_gpt,
                &mut b_str,
            );
            append_nvme_ctrl_banner_into(0, nvme_model, &mut b_str);
            let h1 = fnv_mix(fnv_mix(0, tag.as_bytes()), b_str.as_bytes());
            write_nvme_self_test_started_into((i & 1) != 0, i & 3, nvme_model, &mut b_str);
            fnv_mix(h1, b_str.as_bytes())
        },
    ));

    // 2. ZIM MIME walker + cluster error writers
    let mut b_zim = String::with_capacity(128);
    results.push(run_paired_abab(
        "zim_mime_and_cluster_errs",
        4_000,
        |i| {
            let mut mimes = Vec::new();
            let mut p = 0usize;
            while p < mime_raw.len() {
                let rel = mime_raw[p..]
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(mime_raw.len() - p);
                if rel == 0 {
                    break;
                }
                mimes.push(String::from(
                    core::str::from_utf8(&mime_raw[p..p + rel])
                        .unwrap_or("application/octet-stream"),
                ));
                p += rel + 1;
            }
            let mut h = 0u64;
            for m in &mimes {
                h = fnv_mix(h, m.as_bytes());
            }
            let e1 = format!("compressed cluster too large ({} B)", 17_000_000 + i);
            let e2 = format!("unsupported ZIM cluster compression {}", (i & 15) as u8);
            fnv_mix(fnv_mix(h, e1.as_bytes()), e2.as_bytes())
        },
        |i| {
            let mut h = 0u64;
            let _ = visit_zim_mime_list(mime_raw, 1024, |m| {
                h = fnv_mix(h, m.as_bytes());
            });
            write_zim_cluster_too_large_into(17_000_000 + i, &mut b_zim);
            h = fnv_mix(h, b_zim.as_bytes());
            write_zim_unsupported_comp_into((i & 15) as u8, &mut b_zim);
            fnv_mix(h, b_zim.as_bytes())
        },
    ));

    // 3. ISO 9660 + Ventoy extent table & path formatting
    let mut b_iso = String::with_capacity(256);
    let mut b_reg = Vec::with_capacity(8);
    results.push(run_paired_abab(
        "iso9660_ventoy_regions_and_paths",
        4_000,
        |i| {
            let img_ss = u32::from_le_bytes(ventoy_loc[16..20].try_into().unwrap()) as u64;
            let disk_ss = u32::from_le_bytes(ventoy_loc[20..24].try_into().unwrap()) as u64;
            let count = u32::from_le_bytes(ventoy_loc[24..28].try_into().unwrap()) as usize;
            let mut regions = Vec::with_capacity(count);
            for k in 0..count {
                let off = 28 + k * 16;
                let cnt = u32::from_le_bytes(ventoy_loc[off..off + 4].try_into().unwrap()) as u64;
                let img_s =
                    u32::from_le_bytes(ventoy_loc[off + 4..off + 8].try_into().unwrap()) as u64;
                let disk_s = u64::from_le_bytes(ventoy_loc[off + 8..off + 16].try_into().unwrap());
                regions.push((img_s * img_ss, disk_s * disk_ss, cnt * img_ss));
            }
            regions.sort_unstable_by_key(|&(s, _, _)| s);
            let s1 = format!(
                "ventoy:disk{}:{} ({} extent(s))",
                i & 3,
                "/cranos-live.iso",
                regions.len()
            );
            let s2 = format!("/iso{}{}/{}", i & 3, "/cranos/kiwix", "wikipedia_en.zim");
            let mut h = regions[0].1 ^ regions[regions.len() - 1].0;
            h = fnv_mix(h, s1.as_bytes());
            fnv_mix(h, s2.as_bytes())
        },
        |i| {
            assert!(parse_ventoy_img_loc_regions_into(
                &ventoy_loc,
                &VENTOY_GUID,
                &mut b_reg
            ));
            write_iso_ventoy_regions_src_into(i & 3, "/cranos-live.iso", b_reg.len(), &mut b_iso);
            let mut h = b_reg[0].1 ^ b_reg[b_reg.len() - 1].0;
            h = fnv_mix(h, b_iso.as_bytes());
            write_vol_joined_path_into(
                "iso",
                i & 3,
                "/cranos/kiwix",
                "wikipedia_en.zim",
                &mut b_iso,
            );
            fnv_mix(h, b_iso.as_bytes())
        },
    ));

    // 4. exFAT summary line + model/ZIM path formatting
    let mut b_exf = String::with_capacity(256);
    results.push(run_paired_abab(
        "exfat_summary_and_paths",
        4_000,
        |i| {
            let mut out = String::with_capacity(24 + exfat_entries.len() * 32);
            let _ = write!(out, "{} exFAT vol(s):", exfat_entries.len());
            for v in &exfat_entries {
                let _ = write!(
                    out,
                    " exfat{}('{}',{}p{})",
                    v.vol_idx, v.label, v.disk_name, v.part_num
                );
            }
            let p1 = format!("{}/{}", "/models", "qwen3-32b.gguf");
            let p2 = format!("/exfat{}{}/{}", i & 3, "/kiwix", "archwiki.zim");
            fnv_mix(
                fnv_mix(fnv_mix(0, out.as_bytes()), p1.as_bytes()),
                p2.as_bytes(),
            )
        },
        |i| {
            write_exfat_summary_line_into(exfat_entries.iter().copied(), &mut b_exf);
            let h1 = fnv_mix(0, b_exf.as_bytes());
            write_fs_joined_path_into("/models", "qwen3-32b.gguf", &mut b_exf);
            let h2 = fnv_mix(h1, b_exf.as_bytes());
            write_vol_joined_path_into("exfat", i & 3, "/kiwix", "archwiki.zim", &mut b_exf);
            fnv_mix(h2, b_exf.as_bytes())
        },
    ));

    // 5. VFS-RO document single-pass payload + replace payload (vs temp String + clone)
    let write_data = [0x5Au8; 512];
    let mut b_pay = Vec::with_capacity(1024);
    results.push(run_paired_abab(
        "vfs_ro_doc_write_and_replace_payload",
        4_000,
        |i| {
            let folder = "/home/user/projects/cranos/docs";
            let name = if (i & 1) == 0 {
                "design.md"
            } else {
                "notes.md"
            };
            let mut path = String::with_capacity(folder.len() + 1 + name.len());
            path.push_str(folder);
            path.push('/');
            path.push_str(name);
            let cloned_data = write_data.to_vec();
            let mut p1 = path.into_bytes();
            let l1 = p1.len() as u32;
            p1.reserve_exact(cloned_data.len());
            p1.extend_from_slice(&cloned_data);

            let mut old_p = String::with_capacity(folder.len() + 6);
            old_p.push_str(folder);
            old_p.push('/');
            old_p.push_str(".tmp1");
            let mut new_p = String::with_capacity(folder.len() + 1 + name.len());
            new_p.push_str(folder);
            new_p.push('/');
            new_p.push_str(name);
            let mut p2 = Vec::with_capacity(old_p.len() + new_p.len());
            p2.extend_from_slice(old_p.as_bytes());
            let l2 = p2.len() as u32;
            p2.extend_from_slice(new_p.as_bytes());
            let h1 = fnv_mix(u64::from(l1), &p1);
            fnv_mix(h1 ^ u64::from(l2), &p2)
        },
        |i| {
            let folder = "/home/user/projects/cranos/docs";
            let name = if (i & 1) == 0 {
                "design.md"
            } else {
                "notes.md"
            };
            let l1 = write_vfs_doc_payload_into(folder, Some(name), &write_data, &mut b_pay);
            let h1 = fnv_mix(u64::from(l1), &b_pay);
            let l2 = write_vfs_doc_replace_payload_into(folder, ".tmp1", name, &mut b_pay);
            fnv_mix(h1 ^ u64::from(l2), &b_pay)
        },
    ));

    // 6. ELF store walker + error writers + tasks stack CRC32 framing + nested JSON envelope
    let mut b_elf = String::with_capacity(256);
    let mut b_task = [0u8; 4100];
    let task_text = b"cpu_temp=54;gpu_temp=48;power_w=31;clock_mhz=4200\n";
    results.push(run_paired_abab(
        "elf_store_tasks_and_summary_json",
        4_000,
        |i| {
            let mut pos = 0usize;
            let mut h = 0u64;
            for _ in 0..elf_count {
                let nlen = u32::from_le_bytes(elf_payload[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                let name = String::from(core::str::from_utf8(&elf_payload[pos..pos + nlen]).unwrap());
                pos += nlen;
                let elen = u32::from_le_bytes(elf_payload[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                let bytes = elf_payload[pos..pos + elen].to_vec();
                pos += elen;
                h = fnv_mix(fnv_mix(h, name.as_bytes()), &bytes);
            }
            let err = format!("verification gate mismatch: got rax={}, want {}", i as u64, 42u64);
            let mut framed = Vec::with_capacity(4 + task_text.len());
            framed.extend_from_slice(&(0x1234_5678u32 ^ (i as u32)).to_le_bytes());
            framed.extend_from_slice(task_text);
            let summary = format!(
                "{{\"ok\":true,\"counts\":{{\"nvme_disks\":{},\"fat32_esp\":{},\"fat32_data\":{},\"exfat_vols\":{},\"iso_vols\":{},\"zim_archives\":{},\"elf_modules\":{}}}}}",
                counts.nvme_disks,
                counts.fat32_esp,
                counts.fat32_data,
                counts.exfat_vols,
                counts.iso_vols,
                counts.zim_archives,
                counts.elf_modules,
            );
            fnv_mix(fnv_mix(fnv_mix(h, err.as_bytes()), &framed), summary.as_bytes())
        },
        |i| {
            let mut h = 0u64;
            visit_elf_store_entries(elf_payload, elf_count, |name, bytes| {
                h = fnv_mix(fnv_mix(h, name.as_bytes()), bytes);
                Ok(())
            })
            .expect("visit");
            write_elf_gate_mismatch_err_into(i as u64, 42, &mut b_elf);
            h = fnv_mix(h, b_elf.as_bytes());
            let framed = encode_task_persist_stack(0x1234_5678u32 ^ (i as u32), task_text, &mut b_task).expect("stack");
            h = fnv_mix(h, framed);
            write_storage_summary_json_into(true, &counts, &mut b_elf);
            fnv_mix(h, b_elf.as_bytes())
        },
    ));

    println!("\n=== Stream 304 Paired ABAB Microbenchmarks ===");
    let mut total_allocs_eliminated = 0usize;
    let mut total_bytes_eliminated = 0usize;
    for r in &results {
        let speedup = r.median_a_ns as f64 / (r.median_b_ns.max(1) as f64);
        total_allocs_eliminated += r.allocs_a.0;
        total_bytes_eliminated += r.allocs_a.2;
        println!(
            "{:<38} | iters={:<5} | A={:>8.1} us ({:>6} allocs, {:>8} B) | B={:>7.1} us ({},{},{}) | {:>5.2}x",
            r.name,
            r.iters,
            r.median_a_ns as f64 / 1000.0,
            r.allocs_a.0,
            r.allocs_a.2,
            r.median_b_ns as f64 / 1000.0,
            r.allocs_b.0,
            r.allocs_b.1,
            r.allocs_b.2,
            speedup
        );
    }
    println!(
        "TOTAL eliminated per ABAB round: {} allocs / {:.2} MB -> (0, 0, 0)\n",
        total_allocs_eliminated,
        total_bytes_eliminated as f64 / (1024.0 * 1024.0)
    );
}
