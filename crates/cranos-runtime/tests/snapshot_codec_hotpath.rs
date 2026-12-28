use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use std::alloc::System;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use cranos_runtime::guest_acpi::GuestAcpiConfig;
use cranos_runtime::guest_eth::{GUEST_MAC, GuestEthBridge};
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::guest_tcp::LocalTcpServer;
use cranos_runtime::ioapic::VirtualIoapic;
use cranos_runtime::kept_memory::Rules;
use cranos_runtime::linux_base;
use cranos_runtime::program_note::{ProgramNote, use_now};
use cranos_runtime::time_zone::Zone;
use cranos_runtime::virtual_e1000::VirtualE1000;
use cranos_runtime::virtual_nvme::{
    COW_PAGE_BYTES, CowRun, FrozenCowLayer, LayerBuilder, NvmeNamespaceSpec, VirtualNvme,
};
use cranos_runtime::virtual_pci::VirtualPciBus;
use cranos_runtime::virtual_xhci::VirtualXhci;
use cranos_runtime::vlapic::VirtualLapic;
use cranos_runtime::vm_snapshot::{
    DeviceSnapshot, LapicSnapshot, MAX_SNAPSHOT_STORE_SLOTS, PlatformSnapshot,
    SNAPSHOT_COOKIE_VERSION_V2, SegmentSnapshot, SmpVcpuSnapshot, SnapshotChunkDesc,
    SnapshotCookie, SnapshotImage, SnapshotManifest, SnapshotStoreIndex, SnapshotStoreSlot,
    VcpuSnapshot, VirtioDevSnapshot, VirtioQueueSnapshot, app_slot, decode_disk_header,
    decode_manifest, decode_store_index, encode_disk_header, encode_disk_header_into,
    encode_disk_snapshot, encode_manifest, encode_manifest_into, encode_packed_header,
    encode_packed_header_into, encode_store_index, sha256_chunk,
};
use cranos_runtime::win_platform::{
    AcpiPm, BOCHS_FB_GPA, BochsVbe, FwCfg, HyperVState, Ps2Controller, VirtualCmos, VirtualHpet,
};
use cranos_runtime::win_snapshot::{
    StoredWindows, TemplateOrigin, WIN_GUEST_LAYOUT_VERSION, WIN_STORE_DATA_OFFSET,
    WIN_VMCB_SAVE_BYTES, WinChunkDesc, WinClockAnchor, WinCloneAllocator, WinDiskHeader,
    WinSnapshotBlockDevice, WinSnapshotManifest, WinSnapshotPayload, WinSnapshotStore,
    WinSourceFingerprint, WinStoreCipher, WinStoreIndex, WinStoreKeyHeader, WinStoreSlot,
    WinVcpuState, decode_disk_header as win_decode_disk_header,
    decode_store_index as win_decode_store_index, encode_disk_header as win_encode_disk_header,
    encode_store_index as win_encode_store_index, sha256_bytes,
};
use cranos_runtime::zygote::{SavedApp, SavedGroup};

std::thread_local! {
    static COUNT_HOT_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static HOT_ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static HOT_REALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static HOT_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

struct CountingAllocator;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_HOT_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            let _ = HOT_ALLOC_CALLS.try_with(|c| c.set(c.get() + 1));
            let _ = HOT_ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNT_HOT_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            let _ = HOT_REALLOC_CALLS.try_with(|c| c.set(c.get() + 1));
            let _ = HOT_ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, (usize, usize, usize)) {
    HOT_ALLOC_CALLS.with(|c| c.set(0));
    HOT_REALLOC_CALLS.with(|c| c.set(0));
    HOT_ALLOC_BYTES.with(|b| b.set(0));
    COUNT_HOT_ALLOCS.with(|flag| flag.set(true));
    let out = f();
    COUNT_HOT_ALLOCS.with(|flag| flag.set(false));
    (
        out,
        (
            HOT_ALLOC_CALLS.with(Cell::get),
            HOT_REALLOC_CALLS.with(Cell::get),
            HOT_ALLOC_BYTES.with(Cell::get),
        ),
    )
}

fn measure_no_alloc<R>(label: &str, f: impl FnOnce() -> R) -> R {
    let (out, stats) = measure_allocs(f);
    assert_eq!(
        stats,
        (0, 0, 0),
        "{label}: expected zero heap allocations, observed (allocs, reallocs, bytes)={stats:?}"
    );
    out
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn sample_v5_manifest(chunk_count: usize) -> SnapshotManifest {
    let vcpus: Vec<VcpuSnapshot> = (0..4)
        .map(|id| VcpuSnapshot {
            vcpu_id: id,
            rax: 0x1000_0000 + u64::from(id),
            rip: 0xFFFF_FFFF_8100_0000 + u64::from(id) * 16,
            rsp: 0xFFFF_8880_0100_0000,
            rflags: 0x246,
            cr0: 0x8005_0033,
            cr3: 0x0000_0000_0820_0000,
            cr4: 0x0000_06F8,
            efer: 0x0000_0D01,
            cs: SegmentSnapshot {
                selector: 0x10,
                attrib: 0x029B,
                limit: 0xFFFF_FFFF,
                base: 0,
            },
            xcr0: 0x207,
            xsave: vec![0x5Au8.wrapping_add(id); 2688],
            ..VcpuSnapshot::default()
        })
        .collect();

    let chunks: Vec<SnapshotChunkDesc> = (0..chunk_count)
        .map(|i| SnapshotChunkDesc {
            chunk_idx: (i * 2) as u32,
            gpa: (i as u64) * (4 << 20),
            byte_len: 2 << 20,
            sha256: [((i * 13 + 7) & 0xFF) as u8; 32],
        })
        .collect();

    let virtio_devs: Vec<VirtioDevSnapshot> = (0..4)
        .map(|i| VirtioDevSnapshot {
            base_gpa: 0xD000_0000 + (i as u64) * 0x1000,
            device_id: (i as u32) + 1,
            feat_lo: 1 << 5,
            queue_count: 3,
            dev_feat_sel: 1,
            drv_feat_sel: 1,
            drv_feat: [1 << 5, 1],
            queue_sel: 0,
            status: 0x0F,
            irq_status: 0,
            queues: [
                VirtioQueueSnapshot {
                    num: 64,
                    ready: true,
                    desc: 0x0120_0000,
                    driver: 0x0120_1000,
                    device: 0x0120_2000,
                    last_avail: 17,
                    used_idx: 17,
                },
                VirtioQueueSnapshot::default(),
                VirtioQueueSnapshot::default(),
            ],
        })
        .collect();

    let smp_vcpus: Vec<SmpVcpuSnapshot> = (0u64..4)
        .map(|id| {
            let apic_base = 0xFEE0_0900 + id * 0x100;
            SmpVcpuSnapshot {
                apic_base,
                x2apic: true,
                lapic: LapicSnapshot {
                    apic_base,
                    timer_init: 100_000,
                    ..LapicSnapshot::default()
                },
                timer_remaining_tsc: 500_000,
                timer_period_tsc: 3_500_000,
                isr: [0, 1, 0, 0],
                irr: [0, 0, 4, 0],
                initialized: true,
                halted: id != 0,
                capturing: id == 0,
            }
        })
        .collect();

    SnapshotManifest {
        name: String::from("linux/chrome-shared-bench"),
        mem_mib: 8192,
        tsc_hz: 3_500_000_000,
        vcpus,
        device: DeviceSnapshot {
            pic_master_imr: 0xF8,
            pic_slave_imr: 0xFF,
            pic_master_vec: 0x20,
            pic_slave_vec: 0x28,
            uart_ier: 0x01,
            uart_lcr: 0x03,
        },
        chunks,
        platform: Some(PlatformSnapshot {
            pic_icw_step: 0,
            pic_has_icw4: true,
            uart_mcr: 0x0B,
            uart_scr: 0x42,
            pit_access: 3,
            pit_periodic: true,
            pit_period: 14_000_000,
            capture_tsc: 0x0000_0123_4567_89AB,
            lapic: LapicSnapshot::default(),
            cookie_gpa: 0x0412_3000,
            cookie_gva: 0x7F00_0001_0000,
            virtio_devs,
            smp_vcpus,
            app_key: String::from("pkg_a/zygote+venus~0123456789abcdef"),
            image: SnapshotImage {
                size: 943_718_400,
                superblock_sha256: [0x7B; 32],
            },
            home_write_seq: 99,
            group: Some(SavedGroup {
                capabilities: 7,
                next_app_id: 12,
                apps: vec![
                    SavedApp {
                        app_id: 1,
                        guest_pid: 41,
                        program: String::from("writer"),
                        label: String::from("Notes"),
                    },
                    SavedApp {
                        app_id: 2,
                        guest_pid: 42,
                        program: String::from("browser"),
                        label: String::from("Docs"),
                    },
                    SavedApp {
                        app_id: 3,
                        guest_pid: 43,
                        program: String::from("calc"),
                        label: String::from("Sheet"),
                    },
                ],
            }),
        }),
    }
}

fn sample_store_index_30() -> SnapshotStoreIndex {
    const MIB: u64 = 1 << 20;
    let mut idx = SnapshotStoreIndex {
        seq: 42,
        clean: (0..8).map(|i| 0xDEAD_0000 + i).collect(),
        ..Default::default()
    };
    idx.add_copy(
        SnapshotStoreSlot {
            app_key: String::from(linux_base::KEY),
            offset: 2 * MIB,
            byte_len: 120 * MIB,
            image_size: 943_718_400,
            mem_mib: 2048,
            chunk_count: 60,
            vcpu_count: 4,
            ..Default::default()
        },
        10,
        false,
    );
    idx.add_copy(
        SnapshotStoreSlot {
            app_key: String::from("base:desktop"),
            offset: 130 * MIB,
            byte_len: 140 * MIB,
            image_size: 943_718_400,
            mem_mib: 2048,
            chunk_count: 70,
            vcpu_count: 4,
            ..Default::default()
        },
        11,
        false,
    );
    let mut off = 280 * MIB;
    for i in 0..14 {
        let key = format!("prep/app-{i:02}~01234567");
        idx.add_copy(
            SnapshotStoreSlot {
                app_key: key.clone(),
                offset: off,
                byte_len: 40 * MIB,
                image_size: 943_718_400,
                mem_mib: 2048,
                chunk_count: 20,
                vcpu_count: 2,
                ..Default::default()
            },
            100 + i,
            true,
        );
        if i % 3 == 0 {
            use_now(&mut idx.notes, &key);
        }
        off += 44 * MIB;
    }
    for i in 0..14 {
        let key = format!("user/app-{i:02}~89abcdef");
        idx.add_copy(
            SnapshotStoreSlot {
                app_key: key.clone(),
                offset: off,
                byte_len: 60 * MIB,
                image_size: 943_718_400,
                home_write_seq: i + 1,
                mem_mib: 2048,
                chunk_count: 30,
                vcpu_count: 4,
                ..Default::default()
            },
            200 + i,
            false,
        );
        if i < 2 {
            idx.held.push(key);
        }
        off += 64 * MIB;
    }
    idx.notes.push(ProgramNote {
        key: String::from("candidate/app~fedcba98"),
        version: 300,
        mib: 80,
        prepared: false,
        holds_card: false,
        refused: 0,
        settings: 1,
        installed: true,
        used: 99,
    });
    idx
}

struct MemBlockDevice {
    data: Vec<u8>,
}

impl MemBlockDevice {
    fn new(bytes: usize) -> Self {
        Self {
            data: vec![0u8; bytes],
        }
    }
}

impl WinSnapshotBlockDevice for MemBlockDevice {
    fn capacity_bytes(&self) -> u64 {
        self.data.len() as u64
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), &'static str> {
        let start = offset as usize;
        let end = start.checked_add(dst.len()).ok_or("read overflow")?;
        if end > self.data.len() {
            return Err("read out of bounds");
        }
        dst.copy_from_slice(&self.data[start..end]);
        Ok(())
    }

    fn write_at(&mut self, offset: u64, src: &[u8]) -> Result<(), &'static str> {
        let start = offset as usize;
        let end = start.checked_add(src.len()).ok_or("write overflow")?;
        if end > self.data.len() {
            return Err("write out of bounds");
        }
        self.data[start..end].copy_from_slice(src);
        Ok(())
    }

    fn flush(&mut self) -> Result<(), &'static str> {
        Ok(())
    }
}

fn clean_win_source() -> WinSourceFingerprint {
    WinSourceFingerprint {
        firmware_sha256: sha256_bytes(b"ovmf-bench-image-v1"),
        disk_rev_tag: String::from("len=134465208832:hdr=0123456789abcdef"),
        total_sectors: 262_627_361,
        mem_mib: 4096,
        guest_layout_version: WIN_GUEST_LAYOUT_VERSION,
        origin: TemplateOrigin::CleanManagedImage,
    }
}

fn sample_win_manifest(source: WinSourceFingerprint) -> WinSnapshotManifest {
    let ram_layout = GuestRamLayout::new(4096 << 20);
    let acpi_cfg = GuestAcpiConfig::new(1, ram_layout);
    let now_ns = 210_000_000_000u64;
    let tsc_hz = 3_500_000_000u64;
    let mut vmcb_save = vec![0u8; WIN_VMCB_SAVE_BYTES];
    vmcb_save[0x178..0x180].copy_from_slice(&0xFFFF_F800_1234_5678u64.to_le_bytes());

    WinSnapshotManifest {
        source: source.clone(),
        clock: WinClockAnchor {
            guest_tsc: 700_000_000_000,
            guest_elapsed_ns: 200_000_000_000,
            tsc_hz,
        },
        vcpu: WinVcpuState {
            rax: 0xDEAD_BEEF,
            vmcb_save,
            xcr0: 0x7,
            xsave: vec![0xA5; 576],
            ..WinVcpuState::default()
        },
        lapic: VirtualLapic::new(0, tsc_hz).snapshot_state(700_000_000_000),
        bochs_fb_gpa: BOCHS_FB_GPA,
        fw_varstore: vec![0x5A; 4096],
        pci_blob: VirtualPciBus::new().encode_snapshot(),
        vbe_blob: BochsVbe::new().encode_snapshot(),
        nvme_blob: VirtualNvme::new_namespace_specs(vec![NvmeNamespaceSpec::from_identity(
            source.total_sectors,
            b"clean-win11-base",
        )])
        .encode_snapshot(),
        xhci_blob: VirtualXhci::new().encode_snapshot(),
        e1000_blob: VirtualE1000::new(true).encode_snapshot(),
        eth_bridge_blob: GuestEthBridge::new(GUEST_MAC).encode_snapshot(),
        ioapic_blob: VirtualIoapic::new(0).encode_snapshot(),
        hpet_blob: VirtualHpet::new(10_000_000_000).encode_snapshot(now_ns),
        acpi_pm_blob: AcpiPm::new(10_000_000_000).encode_snapshot(now_ns),
        cmos_blob: VirtualCmos::new(ram_layout, 1).encode_snapshot(),
        hyperv_blob: HyperVState::new(10_000_000_000, tsc_hz).encode_snapshot(now_ns),
        ps2_blob: Ps2Controller::new().encode_snapshot(),
        fw_cfg_blob: FwCfg::new(&acpi_cfg).encode_snapshot(),
        legacy_misc_blob: vec![0x02, 0x00, 0x08],
        ram_chunks: (0..4)
            .map(|i| WinChunkDesc {
                chunk_idx: i,
                gpa: u64::from(i) * (2 << 20),
                byte_len: 16 * 1024,
                sha256: [0; 32],
            })
            .collect(),
        fb_chunks: vec![
            WinChunkDesc {
                chunk_idx: 0,
                gpa: BOCHS_FB_GPA,
                byte_len: 8192,
                sha256: [0; 32],
            },
            WinChunkDesc {
                chunk_idx: 1,
                gpa: BOCHS_FB_GPA + (2 << 20),
                byte_len: 8192,
                sha256: [0; 32],
            },
        ],
        cow_pages: Vec::new(),
    }
}

fn sample_stored_windows(num_runs: usize) -> StoredWindows {
    let mut disk0 = Vec::with_capacity(num_runs);
    let mut first = 0u64;
    for i in 0..num_runs {
        let pages = ((i % 4) + 1) as u32;
        disk0.push(CowRun {
            first,
            pages,
            dropped: i % 5 == 0,
        });
        first += u64::from(pages) + 2;
    }
    StoredWindows {
        processor: [0x42; 32],
        manifest: sample_win_manifest(clean_win_source()),
        others: Vec::new(),
        network_card: true,
        agent: Some(LocalTcpServer::new(47701)),
        disks: vec![disk0, Vec::new()],
    }
}

fn sample_cow_layer(page_count: usize) -> FrozenCowLayer {
    FrozenCowLayer::from_pages((0..page_count).map(|i| {
        let mut page = [0u8; COW_PAGE_BYTES];
        page.fill((i & 0xFF) as u8);
        ((i as u64) * 3, page)
    }))
}

#[test]
fn bit_exact_wire_format_parity_and_corruption_guards() {
    let manifest = sample_v5_manifest(128);
    let m_bytes = encode_manifest(&manifest).unwrap();
    assert_eq!(
        hex(&sha256_chunk(&m_bytes)),
        "1f90d11729c994ee7efbf8a3729939c791db3e562799f057ec4fa9446be05c34"
    );
    assert_eq!(decode_manifest(&m_bytes).unwrap(), manifest);

    // Every manifest version v1..v5 roundtrips cleanly via encode_manifest_into too.
    let mut m_v1 = sample_v5_manifest(4);
    m_v1.platform = None;
    let mut m_v2 = sample_v5_manifest(4);
    if let Some(ref mut p) = m_v2.platform {
        p.group = None;
        p.image = SnapshotImage::default();
        p.smp_vcpus.clear();
        p.app_key.clear();
        p.home_write_seq = 0;
    }
    let mut m_v3 = sample_v5_manifest(4);
    if let Some(ref mut p) = m_v3.platform {
        p.group = None;
        p.image.superblock_sha256 = [0; 32];
    }
    let mut m_v4 = sample_v5_manifest(4);
    if let Some(ref mut p) = m_v4.platform {
        p.group = None;
    }
    let mut scratch = Vec::new();
    for variant in [&m_v1, &m_v2, &m_v3, &m_v4, &manifest] {
        let expected = encode_manifest(variant).unwrap();
        encode_manifest_into(variant, &mut scratch).unwrap();
        assert_eq!(scratch, expected);
        assert_eq!(&decode_manifest(&scratch).unwrap(), variant);
    }

    // Truncated buffers at every length fail closed.
    for cut in [0usize, 11, 40, m_bytes.len() - 33, m_bytes.len() - 1] {
        assert!(decode_manifest(&m_bytes[..cut]).is_err());
    }

    let (disk_hdr, disk_offs) = encode_disk_header(&manifest).unwrap();
    assert_eq!(
        hex(&sha256_chunk(&disk_hdr)),
        "2cc7c6c515484432b667736f37c6e40559500b8fb9b1cc5e6337d654efd842d1"
    );
    let mut hdr_scratch = Vec::new();
    let mut offs_scratch = Vec::new();
    encode_disk_header_into(&manifest, &mut hdr_scratch, &mut offs_scratch).unwrap();
    assert_eq!(hdr_scratch, disk_hdr);
    assert_eq!(offs_scratch, disk_offs);
    let d_dec = decode_disk_header(&disk_hdr).unwrap();
    assert_eq!(d_dec.manifest, manifest);
    assert_eq!(d_dec.chunk_offsets, disk_offs);

    // Non-empty disk snapshot packaging roundtrips with chunk verification.
    let small = sample_v5_manifest(2);
    let chunk_raw = vec![0x77u8; 2 << 20];
    let mut small_valid = small;
    for c in &mut small_valid.chunks {
        c.sha256 = sha256_chunk(&chunk_raw);
    }
    let packed_disk = encode_disk_snapshot(&small_valid, &[&chunk_raw, &chunk_raw]).unwrap();
    assert_eq!(
        decode_disk_header(&packed_disk).unwrap().manifest,
        small_valid
    );

    let stored_lens: Vec<u32> = (0..128)
        .map(|i| if i % 2 == 0 { 4096 } else { 8192 })
        .collect();
    let (packed_hdr, packed_offs) = encode_packed_header(&manifest, &stored_lens).unwrap();
    assert_eq!(
        hex(&sha256_chunk(&packed_hdr)),
        "3e091e83b71f72ad78a64ded0846ada9b7225ff4c734678b8f99a327f0adf1f9"
    );
    encode_packed_header_into(&manifest, &stored_lens, &mut hdr_scratch, &mut offs_scratch)
        .unwrap();
    assert_eq!(hdr_scratch, packed_hdr);
    assert_eq!(offs_scratch, packed_offs);
    let p_dec = decode_disk_header(&packed_hdr).unwrap();
    assert_eq!(p_dec.manifest, manifest);
    assert_eq!(p_dec.chunk_offsets, packed_offs);
    assert_eq!(p_dec.stored, stored_lens);

    let idx = sample_store_index_30();
    let idx_page = encode_store_index(&idx).unwrap();
    assert_eq!(
        hex(&sha256_chunk(&idx_page)),
        "5133e6dd06c053467f5eb79e1547c0141a4571a1ffd813fefc59b2adec379f96"
    );
    let idx_dec = decode_store_index(&idx_page).unwrap();
    assert_eq!(
        (&idx_dec.slots, &idx_dec.clean, idx_dec.seq, idx_dec.wiping),
        (&idx.slots, &idx.clean, idx.seq, idx.wiping)
    );

    let cookie = SnapshotCookie {
        flags: 3,
        restore_gen: 9,
        epoch_secs: 1_798_000_000,
        rng64: [1, 2, 3, 4],
        launch_program: String::from("chrome"),
        launch_home: String::from("dir"),
        launch_flags: String::from("web,audio"),
        open_url: String::from("https://example.com"),
        open_file: String::from("/home/user/doc.pdf"),
        launch_mounts: String::from("work:rw"),
        launch_share_group: String::from("grp0"),
        zone: Some(Zone::UTC),
    };
    let cookie_bytes = cookie
        .encode_for_version(SNAPSHOT_COOKIE_VERSION_V2)
        .unwrap();
    assert_eq!(
        hex(&sha256_chunk(&cookie_bytes)),
        "5ffc36bbdd3d5ead374367fe5d7fbbca45098a2d5e60b52bee95a49d727ceec4"
    );

    let stored_win = sample_stored_windows(256);
    let sw_bytes = stored_win.encode().unwrap();
    assert_eq!(
        hex(&sha256_chunk(&sw_bytes)),
        "5b808cd88b1ae46294d1b5bf78fc907582adea0fcba5fd179365757dc3ac2333"
    );
    let mut sw_scratch = Vec::new();
    stored_win.encode_into(&mut sw_scratch).unwrap();
    assert_eq!(sw_scratch, sw_bytes);

    // Maliciously forged large CowRun count on a short buffer must reject cleanly without OOM.
    let mut forged = sw_bytes[..sw_bytes.len() - 256 * 13].to_vec();
    let tail_pos = forged.len() - 4;
    forged[tail_pos..tail_pos + 4].copy_from_slice(&(1u32 << 20).to_le_bytes());
    assert!(StoredWindows::decode(&forged).is_err());

    let win_hdr = WinDiskHeader {
        version: 1,
        manifest_len: 12345,
        manifest_sha256: [0xAB; 32],
        total_len: 64 * 1024,
        key_header: WinStoreKeyHeader {
            cipher: WinStoreCipher::Aes256GcmKeyWrap,
            key_id: [0x1A; 16],
            reserved: [0; 32],
            wrap_nonce: [0x2B; 12],
            wrapped_key: [0x3C; 48],
        },
    };
    let win_hdr_bytes = win_encode_disk_header(&win_hdr).unwrap();
    assert_eq!(
        hex(&sha256_chunk(&win_hdr_bytes)),
        "dc3b2557c645a52a171ff99fc0090e852d40bec27dee960d2d1ef6089268c985"
    );
    assert_eq!(win_decode_disk_header(&win_hdr_bytes).unwrap(), win_hdr);

    let win_idx = WinStoreIndex {
        generation: 77,
        active: Some(WinStoreSlot {
            half: 1,
            offset: WIN_STORE_DATA_OFFSET + (1 << 20),
            byte_len: 64 * 1024,
            manifest_sha256: [0xEF; 32],
            key_header: win_hdr.key_header,
        }),
    };
    let win_idx_bytes = win_encode_store_index(&win_idx);
    assert_eq!(
        hex(&sha256_chunk(&win_idx_bytes)),
        "bff8c2e02c4cb3c60f8ea918fbfef9b6b7b3497b733f5f95637047ec97a9dd62"
    );
    assert_eq!(win_decode_store_index(&win_idx_bytes).unwrap(), win_idx);

    assert_eq!(
        app_slot("bench/app", Some("/home/a")).len(),
        "bench/app~".len() + 16
    );
}

#[test]
fn zero_allocation_steady_state_proofs() {
    // 1. vm_snapshot manifest + CRANDSK2 + CRANDSK3 _into steady state (0 heap allocations)
    let manifest = sample_v5_manifest(512);
    let stored_lens: Vec<u32> = (0..512)
        .map(|i| if i % 2 == 0 { 4096 } else { 8192 })
        .collect();
    let mut man_buf = Vec::new();
    let mut hdr_buf = Vec::new();
    let mut off_buf = Vec::new();
    encode_manifest_into(&manifest, &mut man_buf).unwrap();
    encode_disk_header_into(&manifest, &mut hdr_buf, &mut off_buf).unwrap();
    encode_packed_header_into(&manifest, &stored_lens, &mut hdr_buf, &mut off_buf).unwrap();

    measure_no_alloc("vm_snapshot::encode_manifest_into x1000", || {
        for _ in 0..1_000 {
            encode_manifest_into(black_box(&manifest), &mut man_buf).unwrap();
            black_box(man_buf.len());
        }
    });
    measure_no_alloc("vm_snapshot::encode_disk_header_into x1000", || {
        for _ in 0..500 {
            encode_disk_header_into(black_box(&manifest), &mut hdr_buf, &mut off_buf).unwrap();
            encode_packed_header_into(
                black_box(&manifest),
                &stored_lens,
                &mut hdr_buf,
                &mut off_buf,
            )
            .unwrap();
            black_box((hdr_buf.len(), off_buf.len()));
        }
    });

    // 2. SnapshotCookie v1 & v2 stack encode (0 heap allocations)
    let cookie_v1 = SnapshotCookie {
        flags: 1,
        restore_gen: 7,
        epoch_secs: 1_800_000_000,
        rng64: [11, 22, 33, 44],
        launch_program: String::from("editor"),
        launch_home: String::from("dir"),
        launch_flags: String::from("venus"),
        open_url: String::new(),
        open_file: String::from("/home/notes.md"),
        launch_mounts: String::new(),
        launch_share_group: String::new(),
        zone: None,
    };
    let cookie_v2 = SnapshotCookie {
        launch_mounts: String::from("docs:rw"),
        launch_share_group: String::from("grp"),
        zone: None,
        ..cookie_v1.clone()
    };
    measure_no_alloc("SnapshotCookie::encode & encode_v2 x5000", || {
        for _ in 0..5_000 {
            black_box(cookie_v1.encode().unwrap()[0]);
            black_box(cookie_v2.encode_v2().unwrap()[0]);
        }
    });

    // 3. SnapshotStoreIndex planners + CRANIDX1 no-notes encode (0 heap allocations)
    let mut planner_idx = sample_store_index_30();
    let mut no_notes_idx = planner_idx.clone();
    no_notes_idx.notes.clear();
    measure_no_alloc("SnapshotStoreIndex read-only & free planners x1000", || {
        for _ in 0..1_000 {
            let f = planner_idx.find_free_region(4096 << 20, 128 << 20, None);
            let p = planner_idx.can_prepare(1600 << 20, "candidate/app~fedcba98", 300);
            let free = planner_idx.free_place(4096 << 20, 64 << 20, "nonexistent/app", false);
            let beside = planner_idx.place_beside(4096 << 20, 64 << 20, "user/app-00~89abcdef");
            let page = encode_store_index(&no_notes_idx).unwrap();
            black_box((f, p, free, beside, page[0]));
        }
    });

    // 4. Windows disk header + index encoding (0 heap allocations)
    let win_hdr = WinDiskHeader {
        version: 1,
        manifest_len: 12345,
        manifest_sha256: [0xAB; 32],
        total_len: 64 * 1024,
        key_header: WinStoreKeyHeader {
            cipher: WinStoreCipher::Aes256GcmKeyWrap,
            key_id: [0x1A; 16],
            reserved: [0; 32],
            wrap_nonce: [0x2B; 12],
            wrapped_key: [0x3C; 48],
        },
    };
    let win_idx = WinStoreIndex {
        generation: 99,
        active: Some(WinStoreSlot {
            half: 1,
            offset: WIN_STORE_DATA_OFFSET,
            byte_len: 64 * 1024,
            manifest_sha256: [0xCD; 32],
            key_header: win_hdr.key_header,
        }),
    };
    measure_no_alloc(
        "win_snapshot encode_disk_header & encode_store_index x5000",
        || {
            for _ in 0..5_000 {
                black_box(win_encode_disk_header(&win_hdr).unwrap()[0]);
                black_box(win_encode_store_index(&win_idx)[0]);
            }
        },
    );
}

#[test]
fn planner_corner_cases_multi_nsid_dropped_cow_and_small_manifest() {
    const MIB: u64 = 1 << 20;

    // 1. linux_base upgrade retires old `base:old-*` slots ONLY on success, keeping index untouched
    //    when sibling base containers prevent fitting, and evicting unheld kept apps when needed.
    let mut base_idx = SnapshotStoreIndex::default();
    base_idx.add(SnapshotStoreSlot {
        app_key: String::from("base:old-a"),
        offset: 2 * MIB,
        byte_len: 10 * MIB,
        ..Default::default()
    });
    base_idx.add(SnapshotStoreSlot {
        app_key: String::from("base:@windows"),
        offset: 12 * MIB,
        byte_len: 16 * MIB,
        ..Default::default()
    });
    let snap = base_idx.clone();
    assert_eq!(
        base_idx.make_room(32 * MIB, 20 * MIB, linux_base::KEY),
        None
    );
    assert_eq!(base_idx, snap);
    let (at, removed) = base_idx
        .make_room(32 * MIB, 10 * MIB, linux_base::KEY)
        .unwrap();
    assert_eq!(at, 2 * MIB);
    assert_eq!(removed, vec!["base:old-a"]);

    // 2. Fallback path (> 64 slots) preserves planner correctness cleanly.
    let mut huge = SnapshotStoreIndex::default();
    for i in 0..66u64 {
        huge.slots.push(SnapshotStoreSlot {
            app_key: format!("slot/{i:02}"),
            offset: (2 + i * 2) * MIB,
            byte_len: MIB,
            generation: i + 1,
            ..Default::default()
        });
    }
    assert_eq!(
        huge.find_free_region(1024 * MIB, 2 * MIB, None),
        Some(134 * MIB)
    );

    // 3. `begin_wipe` + `next_free` with base system mark preservation and idempotency.
    let mut wipe_idx = sample_store_index_30();
    let r = Rules::new(vec![(String::from("prep/app-01~01234567"), false)]);
    let removed_wipe = wipe_idx.begin_wipe(&r).unwrap();
    assert_eq!(removed_wipe, vec!["prep/app-01~01234567"]);
    assert_eq!(wipe_idx.begin_wipe(&r), None);
    assert!(wipe_idx.next_free(4096 * MIB, 0, 64 * MIB).is_some());

    // 4. Multi-NSID FrozenCowLayer with interleaved dropped runs + small (<4 KiB) manifest write/restore.
    let runs = vec![
        CowRun {
            first: 1,
            pages: 2,
            dropped: false,
        },
        CowRun {
            first: 3,
            pages: 3,
            dropped: true,
        },
        CowRun {
            first: 6,
            pages: 1,
            dropped: false,
        },
    ];
    let mut b1 = LayerBuilder::new(runs.clone());
    assert!(b1.add(&[0x11; COW_PAGE_BYTES]));
    assert!(b1.add(&[0x22; COW_PAGE_BYTES]));
    assert!(b1.add(&[0x66; COW_PAGE_BYTES]));
    let layer1 = Arc::new(b1.finish().unwrap());
    let layer2 = Arc::new(sample_cow_layer(4));

    let src = clean_win_source();
    let mut tiny_manifest = sample_win_manifest(src.clone());
    tiny_manifest.vcpu.xsave.clear();
    tiny_manifest.fw_varstore.clear();
    tiny_manifest.ram_chunks.truncate(1);
    tiny_manifest.fb_chunks.clear();
    tiny_manifest.pci_blob.clear();
    tiny_manifest.vbe_blob.clear();
    tiny_manifest.nvme_blob.clear();
    tiny_manifest.xhci_blob.clear();
    tiny_manifest.e1000_blob.clear();
    tiny_manifest.eth_bridge_blob.clear();
    tiny_manifest.ioapic_blob.clear();
    tiny_manifest.hpet_blob.clear();
    tiny_manifest.acpi_pm_blob.clear();
    tiny_manifest.cmos_blob.clear();
    tiny_manifest.hyperv_blob.clear();
    tiny_manifest.ps2_blob.clear();
    tiny_manifest.fw_cfg_blob.clear();
    tiny_manifest.legacy_misc_blob.clear();
    assert!(
        cranos_runtime::win_snapshot::encode_manifest(&tiny_manifest)
            .unwrap()
            .len()
            <= 3900
    );

    let mut cows = BTreeMap::new();
    cows.insert(1u32, Arc::clone(&layer1));
    cows.insert(2u32, Arc::clone(&layer2));

    let mut dev = MemBlockDevice::new((WIN_STORE_DATA_OFFSET as usize) + 4 * 1024 * 1024);
    WinSnapshotStore::write_all(
        &mut dev,
        WinSnapshotPayload {
            manifest: tiny_manifest,
            ram_chunks: vec![vec![0x33; 16 * 1024]],
            fb_chunks: Vec::new(),
            base_cow_layers: cows,
        },
    )
    .unwrap();
    let mut alloc = WinCloneAllocator::new(10, 20);
    let restored = WinSnapshotStore::restore_clone(&dev, &src, true, &mut alloc).unwrap();
    assert_eq!(*restored.base_cow_layers.get(&1).unwrap(), layer1);
    assert_eq!(*restored.base_cow_layers.get(&2).unwrap(), layer2);
    assert_eq!(restored.ram_chunks[0].2, vec![0x33; 16 * 1024]);
    assert!(restored.fb_chunks.is_empty());
    assert_eq!(MAX_SNAPSHOT_STORE_SLOTS, 32);
}

#[test]
fn bench_snapshot_codecs_and_planners() {
    // 1. vm_snapshot manifest + disk header encode/decode (512 chunks)
    let manifest = sample_v5_manifest(512);
    let mut man_buf = Vec::new();
    encode_manifest_into(&manifest, &mut man_buf).unwrap();
    let (_, (enc_m_allocs, _, _)) = measure_allocs(|| encode_manifest(&manifest).unwrap());
    let (_, (enc_m_into_allocs, _, _)) =
        measure_allocs(|| encode_manifest_into(&manifest, &mut man_buf).unwrap());
    let (sample_dh, (enc_dh_allocs, _, _)) =
        measure_allocs(|| encode_disk_header(&manifest).unwrap());
    let mut dh_buf = Vec::new();
    let mut dh_offs = Vec::new();
    encode_disk_header_into(&manifest, &mut dh_buf, &mut dh_offs).unwrap();
    let (_, (enc_dh_into_allocs, _, _)) =
        measure_allocs(|| encode_disk_header_into(&manifest, &mut dh_buf, &mut dh_offs).unwrap());

    let n_man = if cfg!(debug_assertions) {
        16usize
    } else {
        1_000usize
    };
    let t0 = Instant::now();
    for _ in 0..n_man {
        let b = encode_manifest(black_box(&manifest)).unwrap();
        let d = decode_manifest(black_box(&b)).unwrap();
        black_box(d.chunks.len());
    }
    let man_us = t0.elapsed().as_secs_f64() * 1e6 / n_man as f64;

    let t1 = Instant::now();
    for _ in 0..n_man {
        let (h, o) = encode_disk_header(black_box(&manifest)).unwrap();
        let d = decode_disk_header(black_box(&h)).unwrap();
        black_box((d.header_bytes, o.len()));
    }
    let dh_us = t1.elapsed().as_secs_f64() * 1e6 / n_man as f64;
    eprintln!(
        "BENCH cransnp1_512({n_man}): {man_us:.2} us/op (enc_allocs={enc_m_allocs}, into_allocs={enc_m_into_allocs}); crandsk2_512({n_man}): {dh_us:.2} us/op (enc_allocs={enc_dh_allocs}, into_allocs={enc_dh_into_allocs}, bytes={})",
        sample_dh.0.len()
    );

    // 2. SnapshotStoreIndex planners + CRANIDX1 encode/decode (30 slots)
    let base_idx = sample_store_index_30();
    let mut single_copy = base_idx.clone();
    let (_, (free_allocs, _, _)) =
        measure_allocs(|| base_idx.find_free_region(4096 << 20, 128 << 20, None));
    let (_, (can_prep_allocs, _, _)) =
        measure_allocs(|| base_idx.can_prepare(1600 << 20, "candidate/app~fedcba98", 300));
    let (_, (make_room_allocs, _, _)) =
        measure_allocs(|| single_copy.make_room(1800 << 20, 200 << 20, "user/new-app~12345678"));
    let (_, (idx_enc_allocs, _, _)) = measure_allocs(|| encode_store_index(&base_idx).unwrap());
    let n_idx = if cfg!(debug_assertions) {
        64usize
    } else {
        10_000usize
    };
    let mut indices = vec![base_idx.clone(); n_idx];
    let t2 = Instant::now();
    for copy in &mut indices {
        let r = copy.make_room(1800 << 20, 200 << 20, "user/new-app~12345678");
        let p = copy.can_prepare(1600 << 20, "candidate/app~fedcba98", 300);
        let f = copy.find_free_region(4096 << 20, 128 << 20, None);
        black_box((r, p, f));
    }
    let idx_us = t2.elapsed().as_secs_f64() * 1e6 / n_idx as f64;
    let t3 = Instant::now();
    for _ in 0..n_idx {
        let page = encode_store_index(black_box(&base_idx)).unwrap();
        let dec = decode_store_index(black_box(&page)).unwrap();
        black_box(dec.slots.len());
    }
    let idx_codec_us = t3.elapsed().as_secs_f64() * 1e6 / n_idx as f64;
    eprintln!(
        "BENCH store_planner({n_idx}): {idx_us:.2} us/op (free_allocs={free_allocs}, can_prep_allocs={can_prep_allocs}, make_room_only_allocs={make_room_allocs}); cranidx1({n_idx}): {idx_codec_us:.2} us/op (enc_allocs={idx_enc_allocs})"
    );

    // 3. StoredWindows encode/decode (4,096 CowRuns)
    let sw = sample_stored_windows(4096);
    let (sw_raw, (sw_enc_allocs, _, _)) = measure_allocs(|| sw.encode().unwrap());
    let mut sw_buf = Vec::new();
    sw.encode_into(&mut sw_buf).unwrap();
    let (_, (sw_into_allocs, _, _)) = measure_allocs(|| sw.encode_into(&mut sw_buf).unwrap());
    let n_sw = if cfg!(debug_assertions) {
        16usize
    } else {
        500usize
    };
    let t4 = Instant::now();
    for _ in 0..n_sw {
        let b = sw.encode().unwrap();
        let d = StoredWindows::decode(black_box(&b)).unwrap();
        black_box(d.disks.len());
    }
    let sw_us = t4.elapsed().as_secs_f64() * 1e6 / n_sw as f64;
    let t4_enc = Instant::now();
    for _ in 0..n_sw {
        sw.encode_into(&mut sw_buf).unwrap();
        black_box(sw_buf.len());
    }
    let sw_enc_us = t4_enc.elapsed().as_secs_f64() * 1e6 / n_sw as f64;
    eprintln!(
        "BENCH stored_win_4096runs({n_sw}): roundtrip={sw_us:.2} us/op, encode_into={sw_enc_us:.2} us/op (enc_allocs={sw_enc_allocs}, into_allocs={sw_into_allocs}, bytes={})",
        sw_raw.len()
    );

    // 4. WinSnapshotStore codecs + write_all/restore_clone (256 CoW pages)
    let win_hdr = WinDiskHeader {
        version: 1,
        manifest_len: 12345,
        manifest_sha256: [0xAB; 32],
        total_len: 64 * 1024,
        key_header: WinStoreKeyHeader::plaintext(),
    };
    let win_idx = WinStoreIndex::default();
    let (_, (wh_allocs, _, _)) = measure_allocs(|| win_encode_disk_header(&win_hdr).unwrap());
    let (_, (wi_allocs, _, _)) = measure_allocs(|| win_encode_store_index(&win_idx));
    let n_wh = if cfg!(debug_assertions) {
        256usize
    } else {
        50_000usize
    };
    let t5 = Instant::now();
    for _ in 0..n_wh {
        let b = win_encode_disk_header(black_box(&win_hdr)).unwrap();
        let idx = win_encode_store_index(black_box(&win_idx));
        black_box((b[0], idx[0]));
    }
    let wh_us = t5.elapsed().as_secs_f64() * 1e6 / n_wh as f64;

    let src = clean_win_source();
    let layer = Arc::new(sample_cow_layer(256));
    let mut base_cow = BTreeMap::new();
    base_cow.insert(1u32, layer);
    let base_payload = WinSnapshotPayload {
        manifest: sample_win_manifest(src.clone()),
        ram_chunks: vec![vec![0xAA; 16 * 1024]; 4],
        fb_chunks: vec![vec![0xBB; 8192]; 2],
        base_cow_layers: base_cow,
    };
    let mut dev = MemBlockDevice::new((WIN_STORE_DATA_OFFSET as usize) + 8 * 1024 * 1024);
    let mut alloc = WinCloneAllocator::new(1, 1);
    let n_ws = if cfg!(debug_assertions) {
        4usize
    } else {
        100usize
    };
    let payloads = vec![base_payload; n_ws];
    let t6 = Instant::now();
    for payload in payloads {
        WinSnapshotStore::write_all(&mut dev, payload).unwrap();
        let restored = WinSnapshotStore::restore_clone(&dev, &src, true, &mut alloc).unwrap();
        black_box(restored.base_cow_layers.len());
    }
    let ws_us = t6.elapsed().as_secs_f64() * 1e6 / n_ws as f64;
    eprintln!(
        "BENCH win_hdr_idx({n_wh}): {wh_us:.3} us/op (wh_allocs={wh_allocs}, wi_allocs={wi_allocs}); win_store_256cow({n_ws}): {ws_us:.2} us/op"
    );
}
