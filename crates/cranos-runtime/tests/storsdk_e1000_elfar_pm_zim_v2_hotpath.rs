use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;
use std::collections::BTreeSet;
use std::hint::black_box;
use std::sync::Mutex;
use std::time::Instant;

use cranos_runtime::elf_archive::{
    ARCHIVE_MAGIC, Archive, ArchiveIndex, ArchiveWriteMember, ArchiveWriterScratch,
    DemandResolution, DemandScratch, ExtractedMemberRef, GroupMode, MEMBER_HEADER_SIZE,
    MemberSymbolSummary, SymbolTableFormat, resolve_demand_across_archives,
    resolve_demand_across_archives_into, write_gnu_archive, write_gnu_archive_64,
    write_gnu_archive_into,
};
use cranos_runtime::focus_contract::HostWindowId;
use cranos_runtime::proc_macro_sandbox::{
    AllowedToolchainBinary, DEFAULT_SOURCE_DATE_EPOCH, ExecutionRing, ExpansionCacheKey,
    InvocationSpec, MAX_EXPANSION_CACHE_ENTRIES, MacroExecKind, MacroExpansionCache,
    ProcMacroSandbox, ProcMacroSandboxConfig, SandboxDecision, SandboxIoOp, decode_policy,
    encode_policy, encode_policy_into, run_selftest as pm_selftest, scrub_build_env,
    scrub_build_env_digest, scrub_build_env_into,
};
use cranos_runtime::storage_driver_sdk::{
    DEFAULT_STORAGE_WATCHDOG_MS, IommuDomainId, STORAGE_SECTOR_BYTES, StorageBlockDeviceSpec,
    StorageDeviceId, StorageDeviceRole, StorageDriverId, StorageIoCompletion, StorageIoOp,
    StorageIoOutcome, StorageMediationHub, StorageMediationStats, run_selftest as stor_selftest,
};
use cranos_runtime::surface::{FOCUS, MOTION, RESIZE};
use cranos_runtime::virtual_e1000::{VirtualE1000, ethernet_crc32};
use cranos_runtime::virtual_nvme::NvmeGuestMem;
use cranos_runtime::window_protocol_v2::{
    DEFAULT_SESSION_BYTE_BUDGET, META_FLAG_HAS_FRAME, META_FLAG_RESIZABLE, MetaOpV2, MetaResultV2,
    PLACE, PixelFormatV2, PresentResultV2, PresentV2, SCALE_1X_MILLI, STATE_ACTIVATED,
    WM_V2_VERSION, WindowMetaV2, WindowSurfaceTableV2,
};
use cranos_runtime::zim_core::{
    HtmlMarkdownScratch, MAX_DIR_ENTRY_READ, ZIM_MAGIC, ZimHeaderError, find_url_exact_with,
    html_to_markdown, html_to_markdown_into, parse_dir_entry, parse_header, replace_spaces_into,
    slice_chars_window, slice_chars_window_into, write_json_escaped,
};

struct CountingAlloc;

static COUNT_ACTIVE: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static ALLOC_LOCK: Mutex<()> = Mutex::new(());

std::thread_local! {
    static TRACK_THREAD: Cell<bool> = const { Cell::new(false) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_ACTIVE.load(Ordering::Relaxed) && TRACK_THREAD.try_with(Cell::get).unwrap_or(false)
        {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNT_ACTIVE.load(Ordering::Relaxed) && TRACK_THREAD.try_with(Cell::get).unwrap_or(false)
        {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    let _guard = ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    ALLOC_CALLS.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    TRACK_THREAD.with(|t| t.set(true));
    COUNT_ACTIVE.store(true, Ordering::SeqCst);
    let out = f();
    COUNT_ACTIVE.store(false, Ordering::SeqCst);
    TRACK_THREAD.with(|t| t.set(false));
    (
        out,
        ALLOC_CALLS.load(Ordering::SeqCst),
        ALLOC_BYTES.load(Ordering::SeqCst),
    )
}

struct TestGuestMem {
    bytes: Vec<u8>,
}

impl TestGuestMem {
    fn new(size: usize) -> Self {
        Self {
            bytes: vec![0u8; size],
        }
    }
}

impl NvmeGuestMem for TestGuestMem {
    fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
        let s = gpa as usize;
        let Some(e) = s.checked_add(dst.len()) else {
            return false;
        };
        if e > self.bytes.len() {
            return false;
        }
        dst.copy_from_slice(&self.bytes[s..e]);
        true
    }

    fn write_gpa(&mut self, gpa: u64, src: &[u8]) -> bool {
        let s = gpa as usize;
        let Some(e) = s.checked_add(src.len()) else {
            return false;
        };
        if e > self.bytes.len() {
            return false;
        }
        self.bytes[s..e].copy_from_slice(src);
        true
    }
}

fn make_elf64_x86_obj(extra: usize) -> Vec<u8> {
    let mut buf = vec![0u8; 64 + extra];
    buf[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    buf[4] = 2;
    buf[5] = 1;
    buf[6] = 1;
    buf[16..18].copy_from_slice(&1u16.to_le_bytes());
    buf[18..20].copy_from_slice(&62u16.to_le_bytes());
    buf
}

fn build_bsd_sorted_archive(member_count: usize, obj_payload: &[u8]) -> Vec<u8> {
    // Emit symbols sorted in reverse member-offset order (`sym_000` -> last member) to stress
    // non-monotonic BSD __.SYMDEF SORTED offset verification.
    let member_step = MEMBER_HEADER_SIZE + obj_payload.len() + (obj_payload.len() & 1);
    let mut strtab = Vec::with_capacity(member_count * 12);
    let mut sym_name_offsets = Vec::with_capacity(member_count);
    for i in 0..member_count {
        sym_name_offsets.push(strtab.len() as u32);
        strtab.extend_from_slice(format!("sym_{i:04}\0").as_bytes());
    }
    let bsd_name = b"__.SYMDEF SORTED\0\0\0\0"; // 20 bytes (4-byte aligned)
    let ranlib_bytes = member_count * 8;
    let symdef_body_len = bsd_name.len() + 4 + ranlib_bytes + 4 + strtab.len();
    let symdef_padded = symdef_body_len + (symdef_body_len & 1);
    let first_member_off = ARCHIVE_MAGIC.len() + MEMBER_HEADER_SIZE + symdef_padded;

    let mut out = Vec::with_capacity(first_member_off + member_count * member_step + 64);
    out.extend_from_slice(ARCHIVE_MAGIC);

    let mut sym_hdr = [b' '; MEMBER_HEADER_SIZE];
    sym_hdr[..6].copy_from_slice(b"#1/20 ");
    sym_hdr[16] = b'0';
    sym_hdr[28] = b'0';
    sym_hdr[34] = b'0';
    sym_hdr[40..46].copy_from_slice(b"100644");
    let slen = format!("{symdef_body_len}");
    sym_hdr[48..48 + slen.len()].copy_from_slice(slen.as_bytes());
    sym_hdr[58] = b'`';
    sym_hdr[59] = b'\n';
    out.extend_from_slice(&sym_hdr);
    out.extend_from_slice(bsd_name);
    out.extend_from_slice(&(ranlib_bytes as u32).to_le_bytes());
    for (i, &sym_off) in sym_name_offsets.iter().enumerate() {
        let rev_idx = member_count - 1 - i;
        let off = (first_member_off + rev_idx * member_step) as u32;
        out.extend_from_slice(&sym_off.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.extend_from_slice(&(strtab.len() as u32).to_le_bytes());
    out.extend_from_slice(&strtab);
    if (symdef_body_len & 1) != 0 {
        out.push(b'\n');
    }

    for i in 0..member_count {
        let mut hdr = [b' '; MEMBER_HEADER_SIZE];
        let name = format!("m_{i:04}.o/");
        hdr[..name.len()].copy_from_slice(name.as_bytes());
        hdr[16] = b'0';
        hdr[28] = b'0';
        hdr[34] = b'0';
        hdr[40..46].copy_from_slice(b"100644");
        let sz = format!("{}", obj_payload.len());
        hdr[48..48 + sz.len()].copy_from_slice(sz.as_bytes());
        hdr[58] = b'`';
        hdr[59] = b'\n';
        out.extend_from_slice(&hdr);
        out.extend_from_slice(obj_payload);
        if (obj_payload.len() & 1) != 0 {
            out.push(b'\n');
        }
    }
    out
}

fn ref_write_json_escaped(out: &mut String, s: &str) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0C' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let b = c as u8;
                out.push_str("\\u00");
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0F) as usize] as char);
            }
            c => out.push(c),
        }
    }
}

fn make_win_meta(op: MetaOpV2, local_win_id: u32, host_token: u64) -> WindowMetaV2 {
    let mut title = [0u8; 64];
    title[..9].copy_from_slice(b"Workspace");
    let mut app_id = [0u8; 48];
    app_id[..12].copy_from_slice(b"org.cranos.w");
    WindowMetaV2 {
        version: WM_V2_VERSION,
        op: op as u32,
        local_win_id,
        parent_local_id: 0,
        launch_id: 1,
        kind: 0,
        modal_scope: 0,
        flags: META_FLAG_HAS_FRAME | META_FLAG_RESIZABLE,
        min_w: 200,
        min_h: 150,
        max_w: 3840,
        max_h: 2160,
        anchor_x: 0,
        anchor_y: 0,
        anchor_w: 0,
        anchor_h: 0,
        host_token,
        configure_serial: 0,
        title,
        app_id,
        reserved: [0u8; 8],
    }
}

fn make_win_present(local_win_id: u32, host_token: u64, seq: u64, w: u32, h: u32) -> PresentV2 {
    PresentV2 {
        version: WM_V2_VERSION,
        local_win_id,
        host_token,
        commit_seq: seq,
        pixels_gva: 0x1000_0000,
        pixel_format: PixelFormatV2::Argb8888Premul as u32,
        stride_bytes: w * 4,
        raster_w: w,
        raster_h: h,
        logical_buffer_w: w,
        logical_buffer_h: h,
        geom_x: 4,
        geom_y: 4,
        geom_w: w - 8,
        geom_h: h - 8,
        opaque_flags: 0,
        request: 0,
    }
}

#[test]
fn storage_driver_sdk_reset_scratch_hint_slot_and_json_zero_allocs() {
    let report = stor_selftest();
    assert!(report.passed);

    let mut report_json = String::with_capacity(512);
    report.write_json_into(&mut report_json);
    assert!(report_json.contains("\"passed\":true"));
    assert!(report_json.contains("\"final_committed_crc32\":\"0x"));

    let mut hub = StorageMediationHub::new();
    let dev = StorageDeviceId(11);
    hub.register_device(StorageBlockDeviceSpec {
        device_id: dev,
        role: StorageDeviceRole::SecondaryData,
        sector_size: STORAGE_SECTOR_BYTES,
        total_sectors: 64,
        label: String::from("stor-hotpath"),
    })
    .unwrap();
    let dom = IommuDomainId(7);
    hub.activate_iommu_domain(dom);
    let drv = StorageDriverId(3);
    hub.register_driver(drv, Some(dom), DEFAULT_STORAGE_WATCHDOG_MS)
        .unwrap();

    // Check lowest-free-slot parity under interleaved revokes!
    let g0 = hub.grant_range(drv, dev, 0, 8, true).unwrap();
    let g1 = hub.grant_range(drv, dev, 8, 8, true).unwrap();
    let g2 = hub.grant_range(drv, dev, 16, 8, true).unwrap();
    assert_eq!(
        (g0.handle.slot(), g1.handle.slot(), g2.handle.slot()),
        (0, 1, 2)
    );
    hub.revoke_range_grant(g0.handle).unwrap();
    let g_reused = hub.grant_range(drv, dev, 24, 8, true).unwrap();
    assert_eq!(g_reused.handle.slot(), 0);
    hub.revoke_range_grant(g1.handle).unwrap();
    hub.revoke_range_grant(g2.handle).unwrap();
    hub.revoke_range_grant(g_reused.handle).unwrap();

    let d0 = hub.allocate_dma_lease(drv, 0x10_0000, 4096).unwrap();
    let d1 = hub.allocate_dma_lease(drv, 0x20_0000, 4096).unwrap();
    hub.release_dma_lease(drv, d0.handle).unwrap();
    let d_reused = hub.allocate_dma_lease(drv, 0x10_0000, 4096).unwrap();
    assert_eq!(d_reused.handle.slot(), 0);
    hub.release_dma_lease(drv, d1.handle).unwrap();
    hub.release_dma_lease(drv, d_reused.handle).unwrap();

    // Warm power-loss cycle scratch + JSON buffer once before measuring.
    let mut status_json = String::with_capacity(512);
    let mut io_buf = Vec::with_capacity(8);
    let sector = [0xABu8; STORAGE_SECTOR_BYTES];

    let warm_cycle =
        |hub: &mut StorageMediationHub, json: &mut String, out: &mut Vec<StorageIoCompletion>| {
            let g = hub.grant_range(drv, dev, 0, 16, true).unwrap();
            let d = hub.allocate_dma_lease(drv, 0x10_0000, 4096).unwrap();
            hub.write_dma_buffer(drv, d.handle, 0, &sector).unwrap();
            hub.submit_io(
                drv,
                g.handle,
                StorageIoOp::Write {
                    lba: 0,
                    sector_count: 1,
                    dma_lease: d.handle,
                    dma_offset: 0,
                },
                100,
            )
            .unwrap();
            assert_eq!(hub.process_all_io_into(drv, out), 1);
            assert!(matches!(
                out[0].result,
                Ok(StorageIoOutcome::WriteCached { .. })
            ));
            let rep = hub.inject_power_loss(dev).unwrap();
            assert_eq!(rep.revoked_grants, 1);
            assert_eq!(rep.revoked_dma_leases, 1);
            hub.restart_driver(drv, Some(dom)).unwrap();
            hub.write_status_json_into(json);
            report.write_json_into(json);
        };
    warm_cycle(&mut hub, &mut status_json, &mut io_buf);

    let (_, allocs, bytes) = measure_allocs(|| {
        for _ in 0..1_000 {
            warm_cycle(&mut hub, &mut status_json, &mut io_buf);
        }
    });
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "StorageMediationHub steady-state grant/DMA/IO/power-loss/JSON must allocate 0 bytes"
    );
}

#[test]
fn virtual_e1000_snapshot_into_loopback_pool_and_rx_mask_zero_allocs() {
    let mut nic = VirtualE1000::new(true);
    let mut mem = TestGuestMem::new(1024 * 1024);

    // Setup 64 RX & 64 TX descriptors + secondary RA[1] MAC filter + loopback BMCR bit.
    nic.write32(0x2800, 0x1000, &mut mem, |_| {});
    nic.write32(0x2808, 64 * 16, &mut mem, |_| {});
    for i in 0..64u64 {
        let mut d = [0u8; 16];
        d[0..8].copy_from_slice(&(0x1_0000 + i * 2048).to_le_bytes());
        mem.write_gpa(0x1000 + i * 16, &d);
    }
    nic.write32(0x2810, 0, &mut mem, |_| {});
    nic.write32(0x2818, 63, &mut mem, |_| {});
    nic.write32(0x0100, (1 << 1) | (1 << 15) | (1 << 26), &mut mem, |_| {}); // EN | BAM | SECRC

    // Register secondary MAC address in RA[1] (`02:11:22:33:44:55`).
    nic.write32(
        0x5408,
        u32::from_le_bytes([0x02, 0x11, 0x22, 0x33]),
        &mut mem,
        |_| {},
    );
    nic.write32(
        0x540C,
        u32::from(u16::from_le_bytes([0x44, 0x55])) | (1 << 31),
        &mut mem,
        |_| {},
    );

    nic.write32(0x3800, 0x2000, &mut mem, |_| {});
    nic.write32(0x3808, 64 * 16, &mut mem, |_| {});
    nic.write32(0x3810, 0, &mut mem, |_| {});
    nic.write32(0x3818, 0, &mut mem, |_| {});
    nic.write32(0x0400, (1 << 1) | (1 << 3), &mut mem, |_| {}); // EN | PSP

    // Snapshot parity check + roundtrip via decode_snapshot.
    let mut snap_into = Vec::with_capacity(2048);
    nic.encode_snapshot_into(&mut snap_into);
    assert_eq!(snap_into, nic.encode_snapshot());
    let restored = VirtualE1000::decode_snapshot(&snap_into).unwrap();
    assert_eq!(restored.encode_snapshot(), snap_into);

    // Enable PHY loopback and warm loopback pool + caller buffer.
    let bmcr_loop = (1u32 << 26) | (1u32 << 21) | (1u32 << 14); // WRITE | PHY=1 | REG=0 | BMCR_LOOPBACK=0x4000
    let _ = bmcr_loop;
    nic.write32(0x0020, (1 << 26) | (1 << 21) | 0x5140, &mut mem, |_| {});

    let mut pkt = vec![0x33u8; 64];
    pkt[0..6].copy_from_slice(&[0x02, 0x11, 0x22, 0x33, 0x44, 0x55]); // matches RA[1]
    pkt[6..12].copy_from_slice(&[0x52, 0x54, 0x00, 0xAA, 0xBB, 0xCC]);
    pkt[12..14].copy_from_slice(&0x0800u16.to_be_bytes());
    mem.write_gpa(0x5_0000, &pkt);
    assert_eq!(
        ethernet_crc32(&pkt),
        cranos_runtime::block_volume::crc32_ieee(&pkt)
    );

    let mut rx_out = Vec::with_capacity(2048);
    let mut tx_tail = 0u32;
    let mut rx_tail = 63u32;
    let mut step_loopback = |nic: &mut VirtualE1000, mem: &mut TestGuestMem| {
        let gpa = 0x2000 + u64::from(tx_tail) * 16;
        let mut d = [0u8; 16];
        d[0..8].copy_from_slice(&0x5_0000u64.to_le_bytes());
        d[8..10].copy_from_slice(&(pkt.len() as u16).to_le_bytes());
        d[11] = (1 << 0) | (1 << 3);
        mem.write_gpa(gpa, &d);
        tx_tail = (tx_tail + 1) & 63;
        nic.write32(0x3818, tx_tail, mem, |_| {});
        assert!(nic.pop_loopback_rx_into(&mut rx_out));
        assert_eq!(rx_out, pkt);

        assert!(nic.receive_frame(&rx_out, mem));
        rx_tail = (rx_tail + 1) & 63;
        nic.write32(0x2818, rx_tail, mem, |_| {});
        let _ = nic.read32(0x00C0);
        nic.encode_snapshot_into(&mut snap_into);
    };

    // Warm loopback_pool + tx.buf once.
    step_loopback(&mut nic, &mut mem);
    step_loopback(&mut nic, &mut mem);

    let (_, allocs, bytes) = measure_allocs(|| {
        for _ in 0..1_000 {
            step_loopback(&mut nic, &mut mem);
        }
    });
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "VirtualE1000 loopback pool + RX bitset + encode_snapshot_into must allocate 0 bytes"
    );

    // Check decode_snapshot restores RA[1] filtering cleanly.
    let mut restored_live = VirtualE1000::decode_snapshot(&snap_into).unwrap();
    assert!(restored_live.receive_frame(&pkt, &mut mem));
    let unknown_dst = [0x02u8, 0x99, 0x88, 0x77, 0x66, 0x55];
    let mut missed = pkt.clone();
    missed[0..6].copy_from_slice(&unknown_dst);
    let rx_before = restored_live.total_rx_frames();
    assert!(restored_live.receive_frame(&missed, &mut mem)); // filtered -> true without incrementing RX frames!
    assert_eq!(restored_live.total_rx_frames(), rx_before);
}

#[test]
fn elf_archive_parse_write_into_index_into_and_demand_parity_zero_allocs() {
    let obj_a = make_elf64_x86_obj(15); // odd length 79
    let obj_b = make_elf64_x86_obj(24); // even length 88

    // 1. BSD reverse-offset sorted archive stress + zero-alloc parse.
    let bsd_bytes = build_bsd_sorted_archive(160, &obj_a);
    let parsed_bsd = Archive::parse(&bsd_bytes).unwrap();
    assert_eq!(parsed_bsd.symbol_table_format(), SymbolTableFormat::Bsd32);
    assert_eq!(parsed_bsd.member_count(), 160);
    assert_eq!(parsed_bsd.symbol_count(), 160);
    assert_eq!(parsed_bsd.iter_symbols().count(), 160);
    assert_eq!(parsed_bsd.iter_members().count(), 160);

    let (_, parse_allocs, parse_bytes) = measure_allocs(|| {
        for _ in 0..200 {
            let a = Archive::parse(&bsd_bytes).unwrap();
            assert_eq!(a.symbol_count(), 160);
        }
    });
    assert_eq!((parse_allocs, parse_bytes), (0, 0));

    // 2. GNU archive writer parity (`write_gnu_archive` / `_64` vs `write_gnu_archive_into`) + zero-allocs.
    let members = [
        ArchiveWriteMember {
            name: "short_a.o",
            data: &obj_a,
            defined_symbols: &["alpha_fn", "beta_fn"],
        },
        ArchiveWriteMember {
            name: "very_long_crate_codegen_unit.0.rcgu.o",
            data: &obj_b,
            defined_symbols: &["gamma_fn", "alpha_fn"],
        },
        ArchiveWriteMember {
            name: "tail.o",
            data: &obj_a,
            defined_symbols: &["omega_fn"],
        },
    ];
    let mut writer_scratch = ArchiveWriterScratch::new();
    let mut out_ar = Vec::with_capacity(2048);
    for use_64 in [false, true] {
        write_gnu_archive_into(&members, use_64, &mut writer_scratch, &mut out_ar).unwrap();
        let expected = if use_64 {
            write_gnu_archive_64(&members).unwrap()
        } else {
            write_gnu_archive(&members).unwrap()
        };
        assert_eq!(out_ar, expected);
    }

    let (_, wr_allocs, wr_bytes) = measure_allocs(|| {
        for _ in 0..1_000 {
            write_gnu_archive_into(&members, false, &mut writer_scratch, &mut out_ar).unwrap();
        }
    });
    assert_eq!(
        (wr_allocs, wr_bytes),
        (0, 0),
        "write_gnu_archive_into steady state must allocate 0 bytes"
    );

    // 3. Demand resolution parity with backward-lexicographical dependencies across Ordered & StartEndGroup!
    let lib_a_bytes = write_gnu_archive(&[
        ArchiveWriteMember {
            name: "a1.o",
            data: &obj_a,
            defined_symbols: &["zz_entry", "bb_mid"],
        },
        ArchiveWriteMember {
            name: "a2.o",
            data: &obj_b,
            defined_symbols: &["aa_leaf"],
        },
    ])
    .unwrap();
    let lib_b_bytes = write_gnu_archive(&[ArchiveWriteMember {
        name: "b1.o",
        data: &obj_a,
        defined_symbols: &["cc_peer"],
    }])
    .unwrap();
    let ar_a = Archive::parse(&lib_a_bytes).unwrap();
    let ar_b = Archive::parse(&lib_b_bytes).unwrap();
    let mut idx_a = ArchiveIndex::build(&ar_a).unwrap();
    let mut idx_b = ArchiveIndex::build(&ar_b).unwrap();
    let (_, idx_allocs, idx_bytes) = measure_allocs(|| {
        for _ in 0..500 {
            idx_a.build_into(&ar_a).unwrap();
            idx_b.build_into(&ar_b).unwrap();
        }
    });
    assert_eq!((idx_allocs, idx_bytes), (0, 0));

    let resolve_cb =
        |ar_idx: usize, m: cranos_runtime::elf_archive::ArchiveMember<'_>| match (ar_idx, m.name) {
            (0, "a1.o") => MemberSymbolSummary {
                defined: vec!["zz_entry", "bb_mid"],
                undefined: vec!["cc_peer", "aa_leaf"], // `aa_leaf` < `zz_entry` tests scan_floor rewind!
            },
            (0, "a2.o") => MemberSymbolSummary {
                defined: vec!["aa_leaf"],
                undefined: vec!["missing_sym"],
            },
            (1, "b1.o") => MemberSymbolSummary {
                defined: vec!["cc_peer"],
                undefined: vec!["bb_mid"],
            },
            _ => MemberSymbolSummary::default(),
        };

    for mode in [GroupMode::Ordered, GroupMode::StartEndGroup] {
        let mut dem_scratch = DemandScratch::new();
        let mut dem_out = DemandResolution::default();
        resolve_demand_across_archives_into(
            &[&idx_a, &idx_b],
            &["zz_entry"],
            &[],
            mode,
            resolve_cb,
            &mut dem_scratch,
            &mut dem_out,
        );
        let ref_dem =
            resolve_demand_across_archives(&[&idx_a, &idx_b], &["zz_entry"], &[], mode, resolve_cb);
        assert_eq!(dem_out, ref_dem);
    }

    // Re-run steady state with zero-alloc callback (`&'static [&'static str]` pre-built slices or empty vec!).
    let mut dem_scratch = DemandScratch::new();
    let mut dem_out = DemandResolution::default();
    let zero_alloc_cb = |ar_idx: usize, m: cranos_runtime::elf_archive::ArchiveMember<'_>| {
        let _ = (ar_idx, m.name);
        MemberSymbolSummary::default()
    };
    resolve_demand_across_archives_into(
        &[&idx_a, &idx_b],
        &["zz_entry", "cc_peer", "aa_leaf"],
        &[],
        GroupMode::StartEndGroup,
        zero_alloc_cb,
        &mut dem_scratch,
        &mut dem_out,
    );
    let (_, dem_allocs, dem_bytes) = measure_allocs(|| {
        for _ in 0..1_000 {
            resolve_demand_across_archives_into(
                &[&idx_a, &idx_b],
                &["zz_entry", "cc_peer", "aa_leaf"],
                &[],
                GroupMode::StartEndGroup,
                zero_alloc_cb,
                &mut dem_scratch,
                &mut dem_out,
            );
        }
    });
    assert_eq!(
        (dem_allocs, dem_bytes),
        (0, 0),
        "resolve_demand_across_archives_into steady state must allocate 0 bytes"
    );
}

#[test]
fn proc_macro_sandbox_scrub_digest_cache_tag_ascii_path_and_json_zero_allocs() {
    let report = pm_selftest();
    assert!(report.passed);

    let env_dup = [
        ("CARGO_PKG_NAME", "pkg_old"),
        ("SECRET_KEY", "sk_live_abc"),
        ("CARGO_FEATURE_GPU", "0"),
        ("CARGO_PKG_NAME", "pkg_new"), // duplicate last-write-wins!
        ("HOME", "/root"),
        ("CARGO_FEATURE_GPU", "1"),
        ("BAD_CR", "x\ny"), // unsafe newline stripped!
        ("CARGO_PKG_VERSION", "1.2.3"),
    ];
    for strict in [true, false] {
        let ref_env = scrub_build_env(&env_dup, strict, DEFAULT_SOURCE_DATE_EPOCH);
        let (digest, stripped) =
            scrub_build_env_digest(&env_dup, strict, DEFAULT_SOURCE_DATE_EPOCH);
        assert_eq!(digest, ref_env.digest);
        assert_eq!(stripped, ref_env.stripped_count);
        assert_eq!(
            ref_env.vars.get("CARGO_PKG_NAME").map(String::as_str),
            Some("pkg_new")
        );

        let mut env_into = ref_env.clone();
        scrub_build_env_into(&env_dup, strict, DEFAULT_SOURCE_DATE_EPOCH, &mut env_into);
        assert_eq!(env_into, ref_env);
    }

    let cfg = ProcMacroSandboxConfig::default();
    let mut cfg_buf = Vec::with_capacity(64);
    encode_policy_into(&cfg, &mut cfg_buf).unwrap();
    assert_eq!(cfg_buf, encode_policy(&cfg).unwrap());
    assert_eq!(decode_policy(&cfg_buf), Ok(cfg));

    let mut sb = ProcMacroSandbox::new(cfg).unwrap();
    let tool_sha = [0x42u8; 32];
    sb.allow_toolchain_binary(AllowedToolchainBinary::new("rustc", tool_sha).unwrap())
        .unwrap();
    let inv = sb
        .begin_invocation(InvocationSpec {
            ring: ExecutionRing::Ring3,
            kind: MacroExecKind::BuildScript,
            binary_sha256: [0x11u8; 32],
            crate_src_root: "/work/crate",
            sysroot_dir: "/sysroot/rust",
            out_dir: Some("/work/out"),
            dep_include_roots: &["/work/inc"],
        })
        .unwrap();

    // Fill 64 expansion cache slots.
    let (env_digest, _) = scrub_build_env_digest(&env_dup, true, DEFAULT_SOURCE_DATE_EPOCH);
    let mut hit_key = None;
    for i in 0..MAX_EXPANSION_CACHE_ENTRIES {
        let mut tok = [0x33u8; 32];
        tok[0..4].copy_from_slice(&(i as u32 + 1).to_le_bytes());
        let key = ExpansionCacheKey {
            macro_elf_sha256: [0x21u8; 32],
            input_tokens_sha256: tok,
            env_digest,
        };
        if i == 37 {
            hit_key = Some(key);
        }
        sb.store_expansion(key, [0x77u8; 32], 128 + i as u64, i as u64)
            .unwrap();
    }
    let hit_key = hit_key.unwrap();
    let miss_key = ExpansionCacheKey {
        macro_elf_sha256: [0x21u8; 32],
        input_tokens_sha256: [0xEEu8; 32],
        env_digest,
    };
    let mut rep_json = String::with_capacity(512);
    let mut st_json = String::with_capacity(512);
    report.write_json_into(&mut rep_json);
    sb.write_status_json_into(&mut st_json);
    assert!(rep_json.contains("\"passed\":true"));
    assert!(st_json.contains("\"cache_entries\":64"));

    let (_, allocs, bytes) = measure_allocs(|| {
        for i in 0..2_000u64 {
            let (d, sc) = scrub_build_env_digest(&env_dup, true, DEFAULT_SOURCE_DATE_EPOCH);
            assert_eq!((d, sc), (env_digest, 3));
            assert_eq!(
                sb.authorize_sandbox_io(
                    inv,
                    SandboxIoOp::ReadFile {
                        path: "/work/crate/src/lib.rs",
                        resolved_target: Some("/work/inc/hdr.h"),
                    },
                ),
                SandboxDecision::Allow
            );
            assert!(sb.lookup_expansion(&hit_key, 100 + i).is_some());
            assert!(sb.lookup_expansion(&miss_key, 100 + i).is_none());
            encode_policy_into(&cfg, &mut cfg_buf).unwrap();
            report.write_json_into(&mut rep_json);
            sb.write_status_json_into(&mut st_json);
        }
    });
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "proc_macro_sandbox digest, cache, ASCII paths, and JSON must allocate 0 bytes"
    );
}

#[test]
fn zim_core_swar_json_escape_find_byte_and_slice_chars_into_parity_zero_allocs() {
    // Exhaustive SWAR mod-8 lane parity for `write_json_escaped`.
    let specials = [
        b'"', b'\\', b'\n', b'\r', b'\t', 0x08, 0x0C, 0x00, 0x1F, 0x7F,
    ];
    let mut fast_out = String::with_capacity(256);
    let mut ref_out = String::with_capacity(256);

    for lead in 0..20usize {
        for &sp in &specials {
            let mut sample = String::from(&"abcdefgh0123456789xy"[..lead]);
            sample.push(sp as char);
            sample.push_str("Привет🦀Z");
            fast_out.clear();
            ref_out.clear();
            write_json_escaped(&mut fast_out, &sample);
            ref_write_json_escaped(&mut ref_out, &sample);
            assert_eq!(fast_out, ref_out, "mismatch at lead={lead} byte={sp:#x}");
        }
    }
    // Check SWAR 0x80+0x1F and 0x80+0x20 multi-byte UTF-8 boundary cases (`\u{0080}` = 0xC2 0x80).
    let mut utf8_edge = String::from("123456\u{0080}\x1F_tail_\u{00FF}\"ok\"");
    fast_out.clear();
    ref_out.clear();
    write_json_escaped(&mut fast_out, &utf8_edge);
    ref_write_json_escaped(&mut ref_out, &utf8_edge);
    assert_eq!(fast_out, ref_out);
    utf8_edge.clear();

    // Check `slice_chars_window_into` parity vs `slice_chars_window` (ASCII + multi-byte UTF-8).
    let mut win_out = String::with_capacity(256);
    for text in [
        "hello world ZIM test string 0123456789",
        "Привет мир 🚀 CranOS ZIM 🦀 article",
    ] {
        for off in [0, 3, 7, 100] {
            for lim in [0, 5, 16, 100] {
                let n = slice_chars_window_into(text, off, lim, &mut win_out);
                let (rn, rs) = slice_chars_window(text, off, lim);
                assert_eq!((n, win_out.as_str()), (rn, rs.as_str()));
            }
        }
    }

    // Build sorted synthetic ZIM entries for zero-alloc `find_url_exact_with`.
    let urls = ["Aardvark", "CranOS", "Zebra", "alpha_mid", "zeta_page"];
    let mut entries_raw: Vec<Vec<u8>> = Vec::new();
    for (idx, u) in urls.iter().enumerate() {
        let mut rec = vec![0u8; 16];
        rec[0..2].copy_from_slice(&0u16.to_le_bytes());
        rec[3] = b'A';
        rec[8..12].copy_from_slice(&(idx as u32).to_le_bytes());
        rec[12..16].copy_from_slice(&0u32.to_le_bytes());
        rec.extend_from_slice(u.as_bytes());
        rec.push(0);
        rec.extend_from_slice(format!("Title {u}\0").as_bytes());
        entries_raw.push(rec);
    }
    let mut scratch_dir = [0u8; MAX_DIR_ENTRY_READ];
    assert_eq!(
        find_url_exact_with(
            entries_raw.len() as u32,
            'A',
            "CranOS",
            &mut scratch_dir,
            |idx, dst| -> Result<usize, ()> {
                let src = &entries_raw[idx as usize];
                dst[..src.len()].copy_from_slice(src);
                Ok(src.len())
            }
        ),
        Some(1)
    );
    let parsed_1 = parse_dir_entry(&entries_raw[1]).unwrap();
    assert_eq!(parsed_1.url, b"CranOS");

    // HTML -> Markdown & SWAR zero-alloc steady state.
    let html = "<h1>CranOS</h1><p>Fast &amp; safe ZIM <a href=\"https://example.org\">docs</a> with &lt;tags&gt;.</p>";
    let mut md_scratch = HtmlMarkdownScratch::new();
    let mut md_out = String::with_capacity(256);
    html_to_markdown_into(html, 256, &mut md_scratch, &mut md_out);
    assert_eq!(md_out, html_to_markdown(html, 256));

    let mut slug_out = String::with_capacity(128);
    let long_json_in =
        "CranOS Wikipedia ZIM body line 0123456789 with \"quotes\" and \\slashes\\\n";
    let (_, allocs, bytes) = measure_allocs(|| {
        for _ in 0..2_000 {
            fast_out.clear();
            write_json_escaped(&mut fast_out, long_json_in);
            html_to_markdown_into(html, 256, &mut md_scratch, &mut md_out);
            replace_spaces_into("Hello World From CranOS", &mut slug_out);
            let _ = slice_chars_window_into("Привет мир 🚀 CranOS", 2, 8, &mut win_out);
            let _ = find_url_exact_with(
                entries_raw.len() as u32,
                'A',
                "Zebra",
                &mut scratch_dir,
                |idx, dst| -> Result<usize, ()> {
                    let src = &entries_raw[idx as usize];
                    dst[..src.len()].copy_from_slice(src);
                    Ok(src.len())
                },
            );
        }
    });
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "zim_core SWAR & *_into hot paths must allocate 0 bytes"
    );
}

#[test]
fn window_protocol_v2_buffer_recycle_present_copy_and_queue_zero_allocs() {
    let mut tbl = WindowSurfaceTableV2::new(DEFAULT_SESSION_BYTE_BUDGET);
    let mut ref_tbl = WindowSurfaceTableV2::new(DEFAULT_SESSION_BYTE_BUDGET);
    let meta = make_win_meta(MetaOpV2::Map, 1, 0);
    let MetaResultV2::Mapped {
        host_id,
        host_token,
    } = tbl.handle_meta(&meta, || HostWindowId(1))
    else {
        panic!("map failed");
    };
    let MetaResultV2::Mapped {
        host_id: ref_host,
        host_token: ref_tok,
    } = ref_tbl.handle_meta(&meta, || HostWindowId(1))
    else {
        panic!("ref map failed");
    };
    assert_eq!((host_id, host_token), (ref_host, ref_tok));

    let (w, h) = (128u32, 64u32);
    let src_bytes: Vec<u8> = (0..(w * h * 4) as usize)
        .map(|i| ((i * 7 + 13) & 0xFF) as u8)
        .collect();
    let mut crop_fast = Vec::with_capacity((w * h * 4) as usize);

    // Warm pool with 2 frames + initial queue events so VecDeque capacity is warmed.
    for seq in 1..=2u64 {
        let p = make_win_present(1, host_token, seq, w, h);
        assert_eq!(
            tbl.present_copy(&p, &src_bytes),
            PresentResultV2::Accepted {
                host_id,
                commit_seq: seq
            }
        );
        let fast_ref = tbl.latch_front_ref(host_id).unwrap();
        let (fw, fh) = fast_ref.crop_visible_geometry_into(&mut crop_fast).unwrap();

        assert_eq!(
            ref_tbl.present(&p, src_bytes.clone()),
            PresentResultV2::Accepted {
                host_id,
                commit_seq: seq
            }
        );
        let ref_arc = ref_tbl.latch_front(ref_host).unwrap();
        let ref_crop = ref_arc.crop_visible_geometry().unwrap();
        assert_eq!((fw, fh), (ref_crop.width, ref_crop.height));
        assert_eq!(crop_fast, ref_crop.pixels);
        assert_eq!(tbl.retained_bytes(), ref_tbl.retained_bytes());
    }

    assert!(tbl.push_event(host_id, PLACE, 10, 20, SCALE_1X_MILLI, STATE_ACTIVATED));
    assert!(tbl.push_event(host_id, RESIZE, 200, 150, SCALE_1X_MILLI, STATE_ACTIVATED));
    assert!(tbl.push_event(host_id, MOTION, 5, 6, SCALE_1X_MILLI, 0));
    while tbl.has_pending_events() {
        let _ = tbl.poll_event();
    }

    let (_, allocs, bytes) = measure_allocs(|| {
        for frame_i in 3..2_003u64 {
            let p = make_win_present(1, host_token, frame_i, w, h);
            assert_eq!(
                tbl.present_copy(&p, &src_bytes),
                PresentResultV2::Accepted {
                    host_id,
                    commit_seq: frame_i
                }
            );
            let f = tbl.latch_front_ref(host_id).unwrap();
            assert!(f.crop_visible_geometry_into(&mut crop_fast).is_some());

            // Drive O(1) PLACE/RESIZE/MOTION queue fast-paths!
            assert!(tbl.push_event(host_id, PLACE, 10, 20, SCALE_1X_MILLI, STATE_ACTIVATED));
            assert!(tbl.push_event(host_id, MOTION, 50, 60, SCALE_1X_MILLI, 0));
            assert!(tbl.push_event(host_id, MOTION, 52, 64, SCALE_1X_MILLI, 0));
            assert!(tbl.push_event(host_id, FOCUS, 1, 0, SCALE_1X_MILLI, STATE_ACTIVATED));
            let _ = tbl.poll_event();
            let _ = tbl.poll_event();
            let _ = tbl.poll_event();
        }
    });
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "WindowSurfaceTableV2 60 Hz present_copy + latch_front_ref + events must allocate 0 bytes"
    );

    // Budget overflow must fail closed without altering existing pending/front buffers.
    let small_budget = 1024;
    let mut b_tbl = WindowSurfaceTableV2::new(small_budget);
    assert!(matches!(
        b_tbl.handle_meta(&meta, || HostWindowId(1)),
        MetaResultV2::Mapped { .. }
    ));
    let mut p_over = make_win_present(1, 1, 1, 32, 32);
    p_over.geom_w = 24;
    p_over.geom_h = 24;
    let over_buf = vec![0u8; 32 * 32 * 4];
    assert_eq!(
        b_tbl.present_copy(&p_over, &over_buf),
        PresentResultV2::RejectedBudgetExceeded
    );
    assert_eq!(b_tbl.retained_bytes(), 0);
}

#[test]
fn adversarial_probes_660_across_all_6_modules_fail_closed_zero_panics() {
    let mut rng = 0xD1CE_CAFE_BEEF_9001u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    // 1. 110 Storage SDK adversarial probes.
    let mut hub = StorageMediationHub::new();
    let boot = StorageDeviceId(1);
    hub.register_device(StorageBlockDeviceSpec {
        device_id: boot,
        role: StorageDeviceRole::BootDisk,
        sector_size: STORAGE_SECTOR_BYTES,
        total_sectors: 32,
        label: String::from("boot"),
    })
    .unwrap();
    let drv = StorageDriverId(1);
    hub.register_driver(drv, None, DEFAULT_STORAGE_WATCHDOG_MS)
        .unwrap();
    for i in 0..110u64 {
        assert!(hub.grant_range(drv, boot, i, 1, true).is_err());
        assert!(hub.allocate_dma_lease(drv, i * 4096, 4096).is_err());
        assert!(
            hub.inject_power_loss(StorageDeviceId((i + 99) as u32))
                .is_err()
        );
    }

    // 2. 110 VirtualE1000 adversarial probes (bad snapshots, jumbo frames, disabled DMA).
    let mut nic = VirtualE1000::new(false);
    let mut mem = TestGuestMem::new(4096);
    for i in 0..110usize {
        let len = (next_u64() % 128) as usize;
        let mut raw = vec![0u8; len];
        for b in &mut raw {
            *b = (next_u64() & 0xFF) as u8;
        }
        assert!(VirtualE1000::decode_snapshot(&raw).is_err());
        let short = [0xFFu8; 8];
        assert!(nic.receive_frame(&short, &mut mem));
        let jumbo = vec![0xAAu8; 2048 + i];
        let _ = nic.receive_frame(&jumbo, &mut mem);
    }

    // 3. 110 ELF Archive corrupt/truncated/thin blobs.
    for i in 0..110usize {
        let len = (next_u64() % 200) as usize;
        let mut raw = vec![0u8; len];
        for b in &mut raw {
            *b = (next_u64() & 0xFF) as u8;
        }
        if i % 5 == 0 && raw.len() >= 8 {
            raw[..8].copy_from_slice(b"!<thin>\n");
        }
        if Archive::parse(&raw).is_ok() && raw != *ARCHIVE_MAGIC {
            panic!("corrupt archive unexpectedly parsed at {i}");
        }
    }

    // 4. 110 Proc-Macro Sandbox hostile escapes + corrupt CRNPMX01 blobs.
    let mut sb = ProcMacroSandbox::default();
    let inv = sb
        .begin_invocation(InvocationSpec {
            ring: ExecutionRing::Ring3,
            kind: MacroExecKind::ProcMacro,
            binary_sha256: [0x12u8; 32],
            crate_src_root: "/work/c",
            sysroot_dir: "/sysroot/rust",
            out_dir: None,
            dep_include_roots: &[],
        })
        .unwrap();
    for i in 0..110usize {
        let mut raw = vec![0u8; (next_u64() % 64) as usize];
        for b in &mut raw {
            *b = (next_u64() & 0xFF) as u8;
        }
        assert!(decode_policy(&raw).is_err());
        let bad_path = match i % 4 {
            0 => "/work/c/../etc/passwd",
            1 => "/work/c/\u{202E}evil",
            2 => "relative/path",
            _ => "/etc/shadow",
        };
        assert!(matches!(
            sb.authorize_sandbox_io(
                inv,
                SandboxIoOp::ReadFile {
                    path: bad_path,
                    resolved_target: None,
                },
            ),
            SandboxDecision::Deny(_)
        ));
    }

    // 5. 110 ZIM Core malformed headers/dirents/HTML/JSON escapes.
    let mut md_scratch = HtmlMarkdownScratch::new();
    let mut md_out = String::new();
    let mut esc_out = String::new();
    for i in 0..110usize {
        let mut hdr = [0u8; 80];
        hdr[0..4].copy_from_slice(&(ZIM_MAGIC ^ 0x10).to_le_bytes());
        assert_eq!(parse_header(&hdr), Err(ZimHeaderError::BadMagic));
        let len = (next_u64() % 48) as usize;
        let mut raw = vec![0u8; len];
        for b in &mut raw {
            *b = ((next_u64() % 95) + 1) as u8;
        }
        let _ = parse_dir_entry(&raw);
        let hostile_html = format!("<!-- unclosed <script>{i} <a href='x'>&amp;&bad;");
        html_to_markdown_into(&hostile_html, 128, &mut md_scratch, &mut md_out);
        esc_out.clear();
        write_json_escaped(&mut esc_out, &hostile_html);
    }

    // 6. 110 Window Protocol V2 malformed META/PRESENT/stale tokens.
    let mut tbl = WindowSurfaceTableV2::new(DEFAULT_SESSION_BYTE_BUDGET);
    for i in 0..110u64 {
        let mut raw_meta = [0u8; 200];
        for b in &mut raw_meta {
            *b = (next_u64() & 0xFF) as u8;
        }
        let _ = WindowMetaV2::from_bytes(&raw_meta);
        let mut raw_pres = [0u8; 80];
        for b in &mut raw_pres {
            *b = (next_u64() & 0xFF) as u8;
        }
        let _ = PresentV2::from_bytes(&raw_pres);
        let bad_p = make_win_present(1, 9999 + i, i + 1, 64, 64);
        assert_eq!(
            tbl.present_copy(&bad_p, &[0u8; 64 * 64 * 4]),
            PresentResultV2::RejectedStaleToken
        );
    }
}

fn ref_resolve_demand<'a, F>(
    archives: &[&ArchiveIndex<'a>],
    initial_undefined: &[&'a str],
    initial_defined: &[&'a str],
    mode: GroupMode,
    mut member_symbols_fn: F,
) -> DemandResolution<'a>
where
    F: FnMut(usize, cranos_runtime::elf_archive::ArchiveMember<'a>) -> MemberSymbolSummary<'a>,
{
    let mut defined: BTreeSet<&'a str> = initial_defined.iter().copied().collect();
    let mut unresolved: BTreeSet<&'a str> = initial_undefined
        .iter()
        .copied()
        .filter(|sym| !defined.contains(sym))
        .collect();
    let mut extracted_flags: Vec<Vec<bool>> = archives
        .iter()
        .map(|idx| vec![false; idx.members().len()])
        .collect();
    let mut extracted = Vec::new();
    loop {
        let mut group_progress = false;
        for (archive_index, archive) in archives.iter().enumerate() {
            loop {
                let mut picked = None;
                for &sym in &unresolved {
                    if let Some((member_index, member)) = archive.lookup_symbol(sym)
                        && !extracted_flags[archive_index][member_index]
                    {
                        picked = Some((member_index, member));
                        break;
                    }
                }
                let Some((member_index, member)) = picked else {
                    break;
                };
                extracted_flags[archive_index][member_index] = true;
                group_progress = true;
                extracted.push(ExtractedMemberRef {
                    archive_index,
                    member_index,
                    header_offset: member.header_offset,
                });
                let summary = member_symbols_fn(archive_index, member);
                for sym in summary.defined {
                    defined.insert(sym);
                    unresolved.remove(sym);
                }
                for sym in summary.undefined {
                    if !defined.contains(sym) {
                        unresolved.insert(sym);
                    }
                }
            }
        }
        if mode == GroupMode::Ordered || !group_progress || unresolved.is_empty() {
            break;
        }
    }
    DemandResolution {
        extracted,
        unresolved: unresolved.into_iter().collect(),
    }
}

fn bench_abab<S, FA, FB>(label: &str, state: &mut S, mut baseline: FA, mut opt: FB)
where
    FA: FnMut(&mut S) -> u64,
    FB: FnMut(&mut S) -> u64,
{
    let mut a_ns = [0u128; 2];
    let mut b_ns = [0u128; 2];
    let mut ca = 0u64;
    let mut cb = 0u64;
    for pair in 0..2 {
        let t0 = Instant::now();
        ca ^= baseline(state);
        a_ns[pair] = t0.elapsed().as_nanos();
        let t1 = Instant::now();
        cb ^= opt(state);
        b_ns[pair] = t1.elapsed().as_nanos();
    }
    assert_eq!(ca, cb, "{label}: baseline vs opt checksum mismatch");
    let a_us = (a_ns[0] + a_ns[1]) as f64 / 2_000.0;
    let b_us = (b_ns[0] + b_ns[1]) as f64 / 2_000.0;
    let speedup = a_us / b_us.max(0.001);
    println!(
        "[ABAB] {label}: before={a_us:.1} us -> after={b_us:.1} us => {speedup:.2}x (pairs_ns: A={a_ns:?} B={b_ns:?})"
    );
}

#[test]
#[ignore = "paired --release ABAB benchmark across all 6 modules"]
fn bench_stream227_storsdk_e1000_elfar_pm_zim_v2_abab() {
    // 1. Storage Driver SDK: status JSON `format!` vs `write_json_into` + `process_all_io_into`
    let _rep = stor_selftest();
    let stats = StorageMediationStats {
        registered_devices: 4,
        active_drivers: 3,
        active_range_grants: 8,
        active_dma_leases: 4,
        active_dma_bytes: 65_536,
        in_flight_requests: 12,
        completed_reads: 1_000_000,
        completed_writes: 500_000,
        completed_flushes: 20_000,
        completed_discards: 1_000,
        denied_requests: 42,
        unauthorized_accesses: 0,
        power_loss_events: 5,
        controller_resets: 2,
        media_errors_delivered: 1,
        watchdog_expiries: 0,
        revoked_grants: 10,
        revoked_dma_leases: 6,
        aborted_requests: 3,
    };
    let mut stor_json = String::with_capacity(512);
    bench_abab(
        "stor_status_json_30k",
        &mut stor_json,
        |_| {
            let mut acc = 0u64;
            for _ in 0..30_000 {
                let s = format!(
                    "{{\"registered_devices\":{},\"active_drivers\":{},\"active_range_grants\":{},\"active_dma_leases\":{},\"active_dma_bytes\":{},\"in_flight_requests\":{},\"completed_reads\":{},\"completed_writes\":{},\"completed_flushes\":{},\"completed_discards\":{},\"denied_requests\":{},\"unauthorized_accesses\":{},\"revoked_grants\":{},\"revoked_dma_leases\":{},\"aborted_requests\":{}}}",
                    stats.registered_devices,
                    stats.active_drivers,
                    stats.active_range_grants,
                    stats.active_dma_leases,
                    stats.active_dma_bytes,
                    stats.in_flight_requests,
                    stats.completed_reads,
                    stats.completed_writes,
                    stats.completed_flushes,
                    stats.completed_discards,
                    stats.denied_requests,
                    stats.unauthorized_accesses,
                    stats.revoked_grants,
                    stats.revoked_dma_leases,
                    stats.aborted_requests,
                );
                acc = acc.wrapping_add(black_box(s.len() as u64));
            }
            acc
        },
        |json| {
            let mut acc = 0u64;
            for _ in 0..30_000 {
                stats.write_json_into(json);
                acc = acc.wrapping_add(black_box(json.len() as u64));
            }
            acc
        },
    );

    let mut hub = StorageMediationHub::new();
    let dev = StorageDeviceId(1);
    hub.register_device(StorageBlockDeviceSpec {
        device_id: dev,
        role: StorageDeviceRole::SecondaryData,
        sector_size: STORAGE_SECTOR_BYTES,
        total_sectors: 64,
        label: String::from("b"),
    })
    .unwrap();
    let dom = IommuDomainId(1);
    hub.activate_iommu_domain(dom);
    let drv = StorageDriverId(1);
    hub.register_driver(drv, Some(dom), DEFAULT_STORAGE_WATCHDOG_MS)
        .unwrap();
    let g = hub.grant_range(drv, dev, 0, 16, true).unwrap();
    let d = hub.allocate_dma_lease(drv, 0x10_0000, 4096).unwrap();
    let io_vec = Vec::with_capacity(32);
    let mut stor_state = (hub, io_vec);
    bench_abab(
        "stor_io_batch_10k",
        &mut stor_state,
        |(hub, _)| {
            let mut acc = 0u64;
            for i in 0..10_000u64 {
                hub.submit_io(
                    drv,
                    g.handle,
                    StorageIoOp::Read {
                        lba: 0,
                        sector_count: 1,
                        dma_lease: d.handle,
                        dma_offset: 0,
                    },
                    i,
                )
                .unwrap();
                let v = hub.process_all_io(drv);
                acc = acc.wrapping_add(black_box(v.len() as u64));
            }
            acc
        },
        |(hub, io_vec)| {
            let mut acc = 0u64;
            for i in 0..10_000u64 {
                hub.submit_io(
                    drv,
                    g.handle,
                    StorageIoOp::Read {
                        lba: 0,
                        sector_count: 1,
                        dma_lease: d.handle,
                        dma_offset: 0,
                    },
                    i,
                )
                .unwrap();
                let n = hub.process_all_io_into(drv, io_vec);
                acc = acc.wrapping_add(black_box(n as u64));
            }
            acc
        },
    );

    // 2a. VirtualE1000: encode_snapshot vs encode_snapshot_into
    let mut nic = VirtualE1000::new(true);
    let mut e1000_snap = Vec::with_capacity(2048);
    let mut snap_state = (&nic, e1000_snap);
    bench_abab(
        "e1000_encode_snapshot_10k",
        &mut snap_state,
        |(nic, _)| {
            let mut acc = 0u64;
            for _ in 0..10_000 {
                let b = nic.encode_snapshot();
                acc = acc.wrapping_add(black_box(b.len() as u64));
            }
            acc
        },
        |(nic, buf)| {
            let mut acc = 0u64;
            for _ in 0..10_000 {
                nic.encode_snapshot_into(buf);
                acc = acc.wrapping_add(black_box(buf.len() as u64));
            }
            acc
        },
    );
    e1000_snap = snap_state.1;
    let _ = e1000_snap.len();

    // 2b. VirtualE1000: loopback pop_loopback_rx vs pop_loopback_rx_into
    let mut mem = TestGuestMem::new(1024 * 1024);
    nic.write32(0x3800, 0x2000, &mut mem, |_| {});
    nic.write32(0x3808, 64 * 16, &mut mem, |_| {});
    nic.write32(0x3810, 0, &mut mem, |_| {});
    nic.write32(0x3818, 0, &mut mem, |_| {});
    nic.write32(0x0400, (1 << 1) | (1 << 3), &mut mem, |_| {});
    nic.write32(0x0020, (1 << 26) | (1 << 21) | 0x5140, &mut mem, |_| {});
    let tx_pkt = vec![0x44u8; 1500];
    mem.write_gpa(0x5_0000, &tx_pkt);
    let mut nic_lb_a = nic.clone();
    let mut nic_lb_b = nic;
    let lb_rx_buf = Vec::with_capacity(2048);
    let mut lb_state = (
        &mut mem,
        &mut nic_lb_a,
        0u32,
        &mut nic_lb_b,
        0u32,
        lb_rx_buf,
    );
    bench_abab(
        "e1000_loopback_tx_rx_10k",
        &mut lb_state,
        |(m, na, ta, _, _, _)| {
            let mut acc = 0u64;
            for _ in 0..10_000 {
                let gpa = 0x2000 + u64::from(*ta) * 16;
                let mut d = [0u8; 16];
                d[0..8].copy_from_slice(&0x5_0000u64.to_le_bytes());
                d[8..10].copy_from_slice(&(tx_pkt.len() as u16).to_le_bytes());
                d[11] = (1 << 0) | (1 << 3);
                m.write_gpa(gpa, &d);
                *ta = (*ta + 1) & 63;
                na.write32(0x3818, *ta, *m, |_| {});
                let v = na.pop_loopback_rx().unwrap();
                acc = acc.wrapping_add(black_box(v.len() as u64));
            }
            acc
        },
        |(m, _, _, nb, tb, buf)| {
            let mut acc = 0u64;
            for _ in 0..10_000 {
                let gpa = 0x2000 + u64::from(*tb) * 16;
                let mut d = [0u8; 16];
                d[0..8].copy_from_slice(&0x5_0000u64.to_le_bytes());
                d[8..10].copy_from_slice(&(tx_pkt.len() as u16).to_le_bytes());
                d[11] = (1 << 0) | (1 << 3);
                m.write_gpa(gpa, &d);
                *tb = (*tb + 1) & 63;
                nb.write32(0x3818, *tb, *m, |_| {});
                assert!(nb.pop_loopback_rx_into(buf));
                acc = acc.wrapping_add(black_box(buf.len() as u64));
            }
            acc
        },
    );

    // 3a. ELF Archive: write_gnu_archive vs write_gnu_archive_into (48 members with long names)
    let obj_bench = make_elf64_x86_obj(32);
    let names_long: Vec<String> = (0..48)
        .map(|i| format!("mod_long_codegen_unit_name_{i:03}.rcgu.o"))
        .collect();
    let syms_vec: Vec<String> = (0..48).map(|i| format!("exported_symbol_{i:03}")).collect();
    let sym_refs: Vec<[&str; 1]> = syms_vec.iter().map(|s| [s.as_str()]).collect();
    let w_members: Vec<ArchiveWriteMember<'_>> = (0..48)
        .map(|i| ArchiveWriteMember {
            name: names_long[i].as_str(),
            data: &obj_bench,
            defined_symbols: &sym_refs[i],
        })
        .collect();
    let mut w_scratch = ArchiveWriterScratch::new();
    let mut w_out = Vec::with_capacity(16 * 1024);
    let mut w_state = (&mut w_scratch, &mut w_out);
    bench_abab(
        "elfar_write_gnu_48members_2k",
        &mut w_state,
        |_| {
            let mut acc = 0u64;
            for _ in 0..2_000 {
                let b = write_gnu_archive(&w_members).unwrap();
                acc = acc.wrapping_add(black_box(b.len() as u64));
            }
            acc
        },
        |(sc, out)| {
            let mut acc = 0u64;
            for _ in 0..2_000 {
                write_gnu_archive_into(&w_members, false, sc, out).unwrap();
                acc = acc.wrapping_add(black_box(out.len() as u64));
            }
            acc
        },
    );

    // 3b. ELF Archive: demand resolution BTreeSet O(E*|U|*log S) vs scan_floor + DemandScratch
    let big_ar_a = write_gnu_archive(&w_members[..24]).unwrap();
    let big_ar_b = write_gnu_archive(&w_members[24..]).unwrap();
    let p_a = Archive::parse(&big_ar_a).unwrap();
    let p_b = Archive::parse(&big_ar_b).unwrap();
    let ix_a = ArchiveIndex::build(&p_a).unwrap();
    let ix_b = ArchiveIndex::build(&p_b).unwrap();
    let init_undef: Vec<&str> = (0..48).map(|i| syms_vec[i].as_str()).collect();
    let mut d_scratch = DemandScratch::new();
    let mut d_out = DemandResolution::default();
    let mut d_state = (&mut d_scratch, &mut d_out);
    let dem_cb =
        |_: usize, m: cranos_runtime::elf_archive::ArchiveMember<'_>| MemberSymbolSummary {
            defined: vec![],
            undefined: if m.name.ends_with("000.rcgu.o") {
                vec![syms_vec[40].as_str()]
            } else {
                vec![]
            },
        };
    bench_abab(
        "elfar_resolve_demand_2k",
        &mut d_state,
        |_| {
            let mut acc = 0u64;
            for _ in 0..2_000 {
                let res = ref_resolve_demand(
                    &[&ix_a, &ix_b],
                    &init_undef,
                    &[],
                    GroupMode::StartEndGroup,
                    dem_cb,
                );
                acc = acc.wrapping_add(black_box(res.extracted.len() as u64));
            }
            acc
        },
        |(sc, out)| {
            let mut acc = 0u64;
            for _ in 0..2_000 {
                resolve_demand_across_archives_into(
                    &[&ix_a, &ix_b],
                    &init_undef,
                    &[],
                    GroupMode::StartEndGroup,
                    dem_cb,
                    sc,
                    out,
                );
                acc = acc.wrapping_add(black_box(out.extracted.len() as u64));
            }
            acc
        },
    );

    // 4a. Proc-Macro Sandbox: scrub_build_env (BTreeMap + Strings) vs scrub_build_env_digest (0 alloc)
    let env_in = [
        ("CARGO_MANIFEST_DIR", "/work/mycrate"),
        ("CARGO_PKG_NAME", "mycrate"),
        ("CARGO_PKG_VERSION", "0.9.1"),
        ("PROFILE", "release"),
        ("OPT_LEVEL", "3"),
        ("HOST", "x86_64-unknown-linux-gnu"),
        ("TARGET", "x86_64-cranos"),
        ("CARGO_FEATURE_DEFAULT", "1"),
        ("CARGO_FEATURE_STD", "1"),
        ("HOME", "/root"),
        ("GH_TOKEN", "secret"),
        ("SSH_AUTH_SOCK", "/tmp/sock"),
    ];
    let mut pm_dummy = 0u64;
    bench_abab(
        "pm_scrub_env_digest_10k",
        &mut pm_dummy,
        |_| {
            let mut acc = 0u64;
            for _ in 0..10_000 {
                let res = scrub_build_env(black_box(&env_in), true, DEFAULT_SOURCE_DATE_EPOCH);
                acc = acc.wrapping_add(u64::from(res.digest.0[0]));
            }
            acc
        },
        |_| {
            let mut acc = 0u64;
            for _ in 0..10_000 {
                let (d, _) =
                    scrub_build_env_digest(black_box(&env_in), true, DEFAULT_SOURCE_DATE_EPOCH);
                acc = acc.wrapping_add(u64::from(d.0[0]));
            }
            acc
        },
    );

    // 4b. Proc-Macro Sandbox: 64-entry MacroExpansionCache linear full-key scan vs u64 tag filter
    let mut cache = MacroExpansionCache::new();
    let (ed, _) = scrub_build_env_digest(&env_in, true, DEFAULT_SOURCE_DATE_EPOCH);
    let mut linear_keys = Vec::with_capacity(MAX_EXPANSION_CACHE_ENTRIES);
    for i in 0..MAX_EXPANSION_CACHE_ENTRIES {
        let mut t = [0x11u8; 32];
        t[0] = (i + 1) as u8;
        let k = ExpansionCacheKey {
            macro_elf_sha256: [0x22u8; 32],
            input_tokens_sha256: t,
            env_digest: ed,
        };
        linear_keys.push(k);
        cache
            .insert(k, [0x55u8; 32], 1024, 65536, i as u64)
            .unwrap();
    }
    let miss_k = ExpansionCacheKey {
        macro_elf_sha256: [0x22u8; 32],
        input_tokens_sha256: [0xFFu8; 32],
        env_digest: ed,
    };
    let mut cache_state = (cache, linear_keys);
    bench_abab(
        "pm_cache_miss_64_slots_50k",
        &mut cache_state,
        |(_, keys)| {
            let mut acc = 0u64;
            for _ in 0..50_000 {
                if black_box(keys.as_slice())
                    .iter()
                    .any(|k| k == black_box(&miss_k))
                {
                    acc += 1;
                }
            }
            acc
        },
        |(c, _)| {
            let mut acc = 0u64;
            for i in 0..50_000u64 {
                if c.lookup(black_box(&miss_k), i).is_some() {
                    acc += 1;
                }
            }
            acc
        },
    );

    // 5. ZIM Core: write_json_escaped 4KiB (byte loop vs SWAR 8-byte) & slice_chars_window_into
    let big_zim_txt = "CranOS is a bare-metal microkernel desktop running native Cranpose UI and offline Wikipedia ZIM Knowledge. ".repeat(40);
    let z_buf = String::with_capacity(8192);
    let mut z_state = (String::with_capacity(8192), z_buf);
    bench_abab(
        "zim_write_json_escaped_4kb_20k",
        &mut z_state,
        |(out, _)| {
            let mut acc = 0u64;
            for _ in 0..20_000 {
                out.clear();
                ref_write_json_escaped(out, black_box(&big_zim_txt));
                acc = acc.wrapping_add(black_box(out.len() as u64));
            }
            acc
        },
        |(_, out)| {
            let mut acc = 0u64;
            for _ in 0..20_000 {
                out.clear();
                write_json_escaped(out, black_box(&big_zim_txt));
                acc = acc.wrapping_add(black_box(out.len() as u64));
            }
            acc
        },
    );

    // 6. Window Protocol V2: allocating present/latch/crop vs zero-alloc present_copy/latch_front_ref/crop_into
    let mut tbl_a = WindowSurfaceTableV2::new(DEFAULT_SESSION_BYTE_BUDGET);
    let mut tbl_b = WindowSurfaceTableV2::new(DEFAULT_SESSION_BYTE_BUDGET);
    let w_meta = make_win_meta(MetaOpV2::Map, 1, 0);
    let MetaResultV2::Mapped {
        host_id: ha,
        host_token: ta,
    } = tbl_a.handle_meta(&w_meta, || HostWindowId(1))
    else {
        panic!();
    };
    let MetaResultV2::Mapped {
        host_id: hb,
        host_token: tb,
    } = tbl_b.handle_meta(&w_meta, || HostWindowId(1))
    else {
        panic!();
    };
    let pix = vec![0x5Au8; 1280 * 720 * 4]; // 720p desktop window frame (~3.69 MiB)
    let p_warm = make_win_present(1, tb, 1, 1280, 720);
    tbl_b.present_copy(&p_warm, &pix);
    let _ = tbl_b.latch_front_ref(hb);
    let p_warm2 = make_win_present(1, tb, 2, 1280, 720);
    tbl_b.present_copy(&p_warm2, &pix);
    let _ = tbl_b.latch_front_ref(hb);

    let crop_out = Vec::with_capacity(1280 * 720 * 4);
    let mut win_state = (tbl_a, 1u64, tbl_b, 3u64, crop_out);
    bench_abab(
        "winv2_present_latch_720p_400",
        &mut win_state,
        |(ta_tbl, sa, _, _, _)| {
            let mut acc = 0u64;
            for _ in 0..400 {
                let p = make_win_present(1, ta, *sa, 1280, 720);
                *sa += 1;
                let buf = pix.clone();
                assert!(matches!(
                    ta_tbl.present(&p, buf),
                    PresentResultV2::Accepted { .. }
                ));
                let arc = ta_tbl.latch_front(ha).unwrap();
                let cropped = arc.crop_visible_geometry().unwrap();
                acc = acc.wrapping_add(black_box(cropped.pixels.len() as u64));
            }
            acc
        },
        |(_, _, tb_tbl, sb, crop_out)| {
            let mut acc = 0u64;
            for _ in 0..400 {
                let p = make_win_present(1, tb, *sb, 1280, 720);
                *sb += 1;
                assert!(matches!(
                    tb_tbl.present_copy(&p, &pix),
                    PresentResultV2::Accepted { .. }
                ));
                let f = tb_tbl.latch_front_ref(hb).unwrap();
                let (w, h) = f.crop_visible_geometry_into(crop_out).unwrap();
                acc = acc.wrapping_add(black_box(u64::from(w) * u64::from(h) * 4));
            }
            acc
        },
    );
}
