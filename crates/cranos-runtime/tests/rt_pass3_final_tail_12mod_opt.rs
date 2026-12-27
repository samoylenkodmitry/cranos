#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::capture_pipeline::{
    CaptureEnvironment, CaptureLedgerSnapshot, CapturePipeline, CaptureSavePolicy, CaptureSource,
    ScreenshotRequest, decode_ledger, decode_ledger_into, encode_ledger_snapshot_into,
};
use cranos_runtime::compositor::{
    CompositorScene, PixelRect, SurfaceContentDirty, SurfaceDamageTracker, SurfaceLayerInput,
    WindowMapSpec, WindowProvider,
};
use cranos_runtime::cow_snapshot_pool::{
    AccessMode, CowSnapshotPool, DeterministicNvmeStore, Gfn, PAGE_SIZE_4K, SnapshotBackingStore,
    SnapshotBaseDescriptor, SnapshotBaseId, SnapshotGuestKind,
};
use cranos_runtime::document::{Change, Document, Plan, Step};
use cranos_runtime::focus_contract::{HostWindowId, RunId};
use cranos_runtime::gpu_service::ClientGrant;
use cranos_runtime::hotkeys::{
    HotkeyAction, HotkeyBinding, HotkeyChord, HotkeyModifiers, KeyboardSwitch, default_hotkeys,
    default_hotkeys_into, match_default_hotkey,
};
use cranos_runtime::iommu_domain::PCI_CMD_MEM_SPACE;
use cranos_runtime::nvenc_bridge::{
    GUEST_NVENC_HDR_BYTES, GUEST_NVENC_MAGIC, GUEST_NVENC_VERSION, GUEST_OP_HELLO, NvencBridge,
};
use cranos_runtime::pci_passthrough::{
    AccessWidth, BarKind, BarSpec, HostConfigBackend, PassthroughFuncSpec, PciAddress,
    PciPassthroughBus,
};
use cranos_runtime::resource_quota::{
    HostCapacity, RebalanceReport, ResourceArbiter, WorkloadClass, WorkloadId, WorkloadSpec,
};
use cranos_runtime::system_config::{BootApp, BuiltinBootApp, SystemConfig, stream_save_outcome};
use cranos_runtime::update_acceptance::{
    EspFile, FaultInjectingBootStore, UpdateMachine, WriteFaultKind, WriteFaultRule,
    build_test_kernel_elf, run_update_acceptance_suite,
};
use cranos_runtime::vfs_bridge::Vfs2Request;
use cranos_runtime::vulkan::{
    FlatHandleMap, VN_CMD_CREATE_INSTANCE, VkResult, VramSubAllocator, decode_venus_replies,
    decode_venus_replies_into, encode_venus_reply,
};
use cranos_runtime::worker::Workspace;

struct CountingAlloc;

thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static REALLOCS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = TRACK.try_with(|t| {
            if t.get() {
                ALLOCS.with(|c| c.set(c.get() + 1));
                BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let ptr = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = TRACK.try_with(|t| {
            if t.get() {
                REALLOCS.with(|r| r.set(r.get() + 1));
                BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        let _ = TRACK.try_with(|t| {
            if t.get() {
                ALLOCS.with(|c| c.set(c.get() + 1));
                BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        ptr
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, (usize, usize, usize)) {
    ALLOCS.with(|c| c.set(0));
    REALLOCS.with(|r| r.set(0));
    BYTES.with(|b| b.set(0));
    TRACK.with(|t| t.set(true));
    let out = f();
    TRACK.with(|t| t.set(false));
    (
        out,
        (
            ALLOCS.with(Cell::get),
            REALLOCS.with(Cell::get),
            BYTES.with(Cell::get),
        ),
    )
}

fn verify_allocator_canary() {
    let (bx, (allocs, _reallocs, bytes)) = measure_allocs(|| black_box(Box::new([0xA5u8; 64])));
    assert!(allocs >= 1, "allocator canary did not observe allocation");
    assert!(bytes >= 64, "allocator canary bytes too small: {bytes}");
    assert_eq!(bx[0], 0xA5);
    assert_eq!(bx[63], 0xA5);
    drop(black_box(bx));
}

struct DummyPciBackend;

impl HostConfigBackend for DummyPciBackend {
    fn write_pci_command(&mut self, _addr: PciAddress, _cmd: u16) {}
}

fn make_pci_bus_with_bars() -> PciPassthroughBus {
    let mut cfg = [0u8; 256];
    cfg[0..2].copy_from_slice(&0x10DEu16.to_le_bytes());
    cfg[2..4].copy_from_slice(&0x1E84u16.to_le_bytes());
    let spec0 = PassthroughFuncSpec {
        guest_dev: 2,
        guest_func: 0,
        host_addr: PciAddress {
            bus: 1,
            dev: 0,
            func: 0,
        },
        vendor_id: 0x10DE,
        device_id: 0x1E84,
        revision_id: 0xA1,
        prog_if: 0,
        subclass: 0,
        class_code: 0x03,
        subsys_vendor_id: 0x10DE,
        subsys_id: 0x1E84,
        interrupt_pin: 1,
        bars: vec![
            BarSpec {
                index: 0,
                kind: BarKind::Mem32 {
                    prefetchable: false,
                },
                host_base: 0xB000_0000,
                size: 0x0100_0000,
            },
            BarSpec {
                index: 1,
                kind: BarKind::Mem64 { prefetchable: true },
                host_base: 0x20_0000_0000,
                size: 0x1000_0000,
            },
        ],
        rom: Some((0xB400_0000, 0x0008_0000)),
        msi: None,
        msix: None,
        config_snapshot: cfg,
    };
    let spec1 = PassthroughFuncSpec {
        guest_dev: 3,
        guest_func: 0,
        host_addr: PciAddress {
            bus: 1,
            dev: 0,
            func: 1,
        },
        vendor_id: 0x10DE,
        device_id: 0x10F8,
        revision_id: 0xA1,
        prog_if: 0,
        subclass: 0x03,
        class_code: 0x04,
        subsys_vendor_id: 0x10DE,
        subsys_id: 0x10F8,
        interrupt_pin: 2,
        bars: vec![BarSpec {
            index: 0,
            kind: BarKind::Mem32 {
                prefetchable: false,
            },
            host_base: 0xB200_0000,
            size: 0x0001_0000,
        }],
        rom: None,
        msi: None,
        msix: None,
        config_snapshot: cfg,
    };
    let mut bus = PciPassthroughBus::new(vec![spec0, spec1], true).unwrap();
    let mut backend = DummyPciBackend;
    // Program non-overlapping guest BAR bases above 1 GiB RAM and enable MEM_SPACE.
    let addr0 = PciAddress {
        bus: 0,
        dev: 2,
        func: 0,
    };
    bus.config_write(addr0, 0x10, AccessWidth::Dword, 0x8000_0000, &mut backend);
    bus.config_write(addr0, 0x14, AccessWidth::Dword, 0x9000_0000, &mut backend);
    bus.config_write(addr0, 0x18, AccessWidth::Dword, 0x0000_0000, &mut backend);
    bus.config_write(addr0, 0x30, AccessWidth::Dword, 0x8400_0001, &mut backend);
    bus.config_write(
        addr0,
        0x04,
        AccessWidth::Word,
        u32::from(PCI_CMD_MEM_SPACE),
        &mut backend,
    );
    let addr1 = PciAddress {
        bus: 0,
        dev: 3,
        func: 0,
    };
    bus.config_write(addr1, 0x10, AccessWidth::Dword, 0x8200_0000, &mut backend);
    bus.config_write(
        addr1,
        0x04,
        AccessWidth::Word,
        u32::from(PCI_CMD_MEM_SPACE),
        &mut backend,
    );
    bus
}

fn build_guest_nvenc_hello(seq: u64) -> [u8; GUEST_NVENC_HDR_BYTES] {
    let mut hdr = [0u8; GUEST_NVENC_HDR_BYTES];
    hdr[0..4].copy_from_slice(&GUEST_NVENC_MAGIC.to_le_bytes());
    hdr[4..6].copy_from_slice(&GUEST_NVENC_VERSION.to_le_bytes());
    hdr[6..8].copy_from_slice(&GUEST_OP_HELLO.to_le_bytes());
    hdr[8..12].copy_from_slice(&0u32.to_le_bytes());
    hdr[12..16].copy_from_slice(&0u32.to_le_bytes());
    hdr[16..24].copy_from_slice(&seq.to_le_bytes());
    hdr
}

fn make_quota_broker() -> ResourceArbiter {
    let cap = HostCapacity::from_hardware(16 * 1024, 8);
    let mut broker = ResourceArbiter::new(cap);
    broker
        .register_in_place(WorkloadSpec::from_host(
            WorkloadId(1),
            "desktop",
            WorkloadClass::ProtectedHost,
            &cap,
        ))
        .unwrap();
    broker
        .register_in_place(
            WorkloadSpec::from_host(
                WorkloadId(2),
                "linux-fg",
                WorkloadClass::FocusedForeground,
                &cap,
            )
            .with_resident_mib(2048),
        )
        .unwrap();
    broker
        .register_in_place(
            WorkloadSpec::from_host(
                WorkloadId(3),
                "bg-build",
                WorkloadClass::ActiveBackground,
                &cap,
            )
            .with_resident_mib(1024),
        )
        .unwrap();
    broker
}

fn make_sample_capture_ledger(receipt_count: usize) -> String {
    let policy = CaptureSavePolicy::with_root("/data0/Captures").unwrap();
    let mut pipe = CapturePipeline::new(policy).unwrap();
    let env = CaptureEnvironment {
        vr_eye_dims: None,
        desktop_displays: &[(0, 1920, 1080)],
        surfaces: &[],
    };
    let payload = [0x89u8; 64];
    for i in 0..receipt_count {
        let _ = pipe
            .capture_screenshot(
                ScreenshotRequest {
                    source: CaptureSource::DesktopDisplay {
                        display_id: 0,
                        crop: None,
                    },
                    unix_secs: 1_700_000_000 + i as u64,
                    now_ms: 1_000 + i as u64 * 10,
                    free_bytes_remaining: 512 * 1024 * 1024,
                    payload_bytes: &payload,
                    redaction_applied: false,
                },
                &env,
            )
            .unwrap();
    }
    pipe.encode_ledger()
}

fn make_venus_replies_stream(count: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(count * 32);
    for i in 0..count {
        let words = [i as u32, (i as u32).wrapping_mul(3), 0xDEAD_0000 + i as u32];
        encode_venus_reply(&mut raw, VN_CMD_CREATE_INSTANCE, VkResult::Success, &words);
    }
    raw
}

fn make_surfaces(n: usize) -> Vec<SurfaceLayerInput> {
    (0..n)
        .map(|i| SurfaceLayerInput {
            id: (i + 1) as u64,
            dst_x: (i as i32) * 32,
            dst_y: (i as i32) * 20,
            width: 320,
            height: 200,
            transparent: i % 3 == 0,
            content_dirty: SurfaceContentDirty::Clean,
        })
        .collect()
}

#[test]
fn equivalence_all_twelve_modules() {
    // 1. worker: insert_bytes overwrite reuse + rename + readdir_into
    let mut ws = Workspace::new(32, 64 * 1024);
    ws.insert("src/main.rs", b"fn main() {}".to_vec()).unwrap();
    ws.insert("src/lib.rs", b"pub fn a() {}".to_vec()).unwrap();
    ws.insert_bytes("src/main.rs", b"fn main() { 1; }").unwrap();
    assert_eq!(ws.get("src/main.rs"), Some(b"fn main() { 1; }".as_slice()));
    ws.rename("src/lib.rs", "src/mod.rs").unwrap();
    assert_eq!(ws.get("src/lib.rs"), None);
    assert_eq!(ws.get("src/mod.rs"), Some(b"pub fn a() {}".as_slice()));
    let mut dir_buf = Vec::new();
    ws.readdir_into("src", &mut dir_buf).unwrap();
    assert_eq!(dir_buf, ws.readdir("src").unwrap());

    // 2. update_acceptance: snapshot_disk_into + reset_from_store + full acceptance suite
    let rec = build_test_kernel_elf(b"rec-equiv", 262_144);
    let cand = build_test_kernel_elf(b"cand-equiv", 262_144);
    let mut store_a = FaultInjectingBootStore::new(rec.clone()).unwrap();
    store_a.write_file_copy(EspFile::TrialImage, &cand).unwrap();
    let snap_owned = store_a.snapshot_disk();
    let mut snap_reused = FaultInjectingBootStore::new(rec).unwrap();
    store_a.snapshot_disk_into(&mut snap_reused);
    assert_eq!(
        snap_owned.file(EspFile::TrialImage),
        snap_reused.file(EspFile::TrialImage)
    );
    let mut mach = UpdateMachine::from_store(snap_reused);
    mach.reset_from_store(&store_a);
    assert_eq!(
        mach.store.file(EspFile::TrialImage),
        store_a.file(EspFile::TrialImage)
    );
    // Unrelated armed fault must still allow clean write_file_copy; PowerCutTruncate truncates cleanly.
    mach.store.arm_write_fault(WriteFaultRule {
        target: Some(EspFile::TrialMeta),
        on_write_index: None,
        kind: WriteFaultKind::PowerCutTruncate { keep_bytes: 16 },
    });
    mach.store
        .write_file_copy(EspFile::TrialImage, &cand)
        .unwrap();
    assert!(
        mach.store
            .write_file_copy(EspFile::TrialMeta, &[0x5Au8; 64])
            .is_err()
    );
    assert_eq!(mach.store.file(EspFile::TrialMeta).unwrap().len(), 16);
    let suite = run_update_acceptance_suite();
    assert!(
        suite.all_passed(),
        "suite failed: {:?}",
        suite.failure_detail
    );

    // 3. system_config: stream_save_outcome, BootApp::write_encoded, effective_hotkeys_into, match_hotkey, encode roundtrip
    let ok_out = stream_save_outcome("Applied 120 Hz", Ok(()));
    assert!(ok_out.persisted);
    assert_eq!(ok_out.message, "Applied 120 Hz");
    let err_out = stream_save_outcome("Applied 120 Hz", Err("ESP read-only"));
    assert!(!err_out.persisted);
    assert_eq!(
        err_out.message,
        "Applied 120 Hz (session only: ESP read-only)"
    );
    assert_eq!(err_out.warning.as_deref(), Some("ESP read-only"));

    let mut enc_app = String::new();
    BootApp::Builtin(BuiltinBootApp::Files)
        .write_encoded(&mut enc_app)
        .unwrap();
    assert_eq!(enc_app, "builtin:files");
    enc_app.clear();
    BootApp::Container(String::from("arch/firefox"))
        .write_encoded(&mut enc_app)
        .unwrap();
    assert_eq!(enc_app, "container:arch/firefox");
    enc_app.clear();
    BootApp::App(String::from("my-app"))
        .write_encoded(&mut enc_app)
        .unwrap();
    assert_eq!(enc_app, "app:my-app");

    let mut cfg = SystemConfig::default();
    let mut hk_into = Vec::new();
    cfg.effective_hotkeys_into(&mut hk_into);
    assert_eq!(hk_into, cfg.effective_hotkeys());
    assert_eq!(
        cfg.match_hotkey(
            HotkeyModifiers {
                alt: true,
                ..HotkeyModifiers::none()
            },
            "SPACE",
        ),
        Some((HotkeyAction::OpenLauncher, true))
    );
    assert_eq!(
        cfg.match_hotkey(
            HotkeyModifiers {
                meta: true,
                ..HotkeyModifiers::none()
            },
            "space",
        ),
        Some((HotkeyAction::SwitchKeyboard, true))
    );
    cfg.set_hotkey(HotkeyBinding {
        id: String::from("custom_term"),
        chord: HotkeyChord::parse("Ctrl+Alt+T").unwrap(),
        action: HotkeyAction::OpenBuiltin(BuiltinBootApp::Terminal),
        intercept_in_guest: true,
    })
    .unwrap();
    cfg.set_hotkey(HotkeyBinding {
        id: String::from("keyboard"),
        chord: HotkeyChord::parse("Alt+Shift+Space").unwrap(),
        action: HotkeyAction::SwitchKeyboard,
        intercept_in_guest: true,
    })
    .unwrap();
    let mut raw_cfg = Vec::new();
    cfg.encode_into(&mut raw_cfg).unwrap();
    let decoded_cfg = SystemConfig::decode(&raw_cfg).unwrap();
    assert_eq!(decoded_cfg.effective_hotkeys(), cfg.effective_hotkeys());

    // 4. cow_snapshot_pool: flat sorted DeterministicNvmeStore + 128-GFN unsorted validate + pool
    let mut nvme = DeterministicNvmeStore::new();
    let mut custom_page = [0x3Cu8; PAGE_SIZE_4K];
    nvme.insert_page(SnapshotBaseId(1), Gfn(5), custom_page);
    custom_page[0] = 0x7E;
    nvme.insert_page(SnapshotBaseId(1), Gfn(5), custom_page);
    let mut read_back = [0u8; PAGE_SIZE_4K];
    nvme.read_base_page(SnapshotBaseId(1), Gfn(5), &mut read_back)
        .unwrap();
    assert_eq!(read_back, custom_page);
    let unsorted_hot: Vec<Gfn> = (0..128u64).rev().map(Gfn).collect();
    let base_desc = SnapshotBaseDescriptor {
        base_id: SnapshotBaseId(1),
        guest_kind: SnapshotGuestKind::LinuxBase,
        total_gfns: 256,
        backing_nvme_blocks: 256,
        hot_working_set: unsorted_hot,
        digest_sha256: [0x11; 32],
    };
    base_desc.validate().unwrap();
    let mut pool = CowSnapshotPool::new(64).unwrap();
    pool.register_base(base_desc).unwrap();
    let fork1 = pool.fork_from_base(SnapshotBaseId(1)).unwrap();
    pool.read_page_into(fork1, Gfn(5), &nvme, &mut read_back)
        .unwrap();
    assert_eq!(read_back, custom_page);
    pool.verify_conservation().unwrap();

    // 5. vulkan: FlatHandleMap grow + VramSubAllocator + decode_venus_replies_into parity
    let mut map: FlatHandleMap<u64, u32> = FlatHandleMap::new();
    for i in 1..=64u64 {
        assert_eq!(map.insert(i, (i * 10) as u32), None);
    }
    for i in 1..=64u64 {
        assert_eq!(map.get(&i), Some(&((i * 10) as u32)));
    }
    let mut vram = VramSubAllocator::new(1024 * 1024);
    let blk = vram.alloc(4096, 256).unwrap();
    vram.free(blk).unwrap();
    let replies_raw = make_venus_replies_stream(16);
    let rep_owned = decode_venus_replies(&replies_raw).unwrap();
    let mut rep_into = Vec::new();
    let n_rep = decode_venus_replies_into(&replies_raw, &mut rep_into).unwrap();
    assert_eq!(n_rep, 16);
    assert_eq!(rep_owned, rep_into);

    // 6. resource_quota: rebalance_into == rebalance
    let mut broker = make_quota_broker();
    let rep_q_owned = broker.rebalance();
    let mut rep_q_into = rep_q_owned.clone();
    broker.rebalance_into(&mut rep_q_into);
    assert_eq!(rep_q_owned, rep_q_into);

    // 7. hotkeys: default_hotkeys_into, KeyboardSwitch::binding_into/matches, write_encoded_value_with
    let mut def_hk = Vec::new();
    default_hotkeys_into(&mut def_hk);
    assert_eq!(def_hk, default_hotkeys());
    let ks = KeyboardSwitch::Standard;
    let mut ks_slot = def_hk[0].clone();
    assert!(ks.binding_into(&mut ks_slot));
    assert_eq!(Some(ks_slot.clone()), ks.binding());
    assert!(ks.matches(
        HotkeyModifiers {
            meta: true,
            ..HotkeyModifiers::none()
        },
        "Space"
    ));
    assert_eq!(
        match_default_hotkey(
            HotkeyModifiers {
                ctrl: true,
                shift: true,
                ..HotkeyModifiers::none()
            },
            "V"
        ),
        Some((HotkeyAction::ToggleClipboard, true))
    );
    let mut streamed = String::new();
    ks_slot
        .write_encoded_value_with(|p| streamed.push_str(p))
        .unwrap();
    assert_eq!(streamed, ks_slot.encode_value().unwrap());

    // 8. document: plan_into Create on existing doc, Unlink on Document, take_waste_into
    let mut doc = Document::new("notes.txt", "notes.txt", 42);
    let mut plan = Plan {
        step: Step::Nothing,
        change: Change::None,
    };
    let create_existing = Vfs2Request::Create {
        path: String::from("notes.txt"),
        mode: 0o644,
        flags: 0,
    };
    doc.plan_into("notes.txt", &create_existing, &mut plan)
        .unwrap();
    assert_eq!(plan, doc.plan("notes.txt", &create_existing).unwrap());
    let unlink_doc = Vfs2Request::Unlink {
        path: String::from("notes.txt"),
    };
    doc.plan_into("notes.txt", &unlink_doc, &mut plan).unwrap();
    assert_eq!(plan.step, Step::Nothing);
    let mut waste = Vec::new();
    doc.take_waste_into(&mut waste);
    assert!(waste.is_empty());

    // 9. pci_passthrough: active_mmio_mappings_inline == active_mmio_mappings_into == active_mmio_mappings
    let pci_bus = make_pci_bus_with_bars();
    let maps_owned = pci_bus.active_mmio_mappings(1024 * 1024 * 1024);
    let mut maps_into = Vec::new();
    let mut claimed = Vec::new();
    pci_bus.active_mmio_mappings_into(1024 * 1024 * 1024, &mut maps_into, &mut claimed);
    let mut maps_inline = Vec::new();
    pci_bus.active_mmio_mappings_inline(1024 * 1024 * 1024, &mut maps_inline);
    assert_eq!(maps_owned.len(), 4);
    assert_eq!(maps_owned, maps_into);
    assert_eq!(maps_owned, maps_inline);

    // 10. nvenc_bridge: drain_guest_tx_vec == drain_guest_tx + invalidate_resource inline queue
    let grant = ClientGrant {
        service_generation: 1,
        client_generation: 10,
    };
    let mut bridge_a = NvencBridge::new(true);
    let mut bridge_b = NvencBridge::new(true);
    bridge_a.register_client(grant).unwrap();
    bridge_b.register_client(grant).unwrap();
    let hello = build_guest_nvenc_hello(1);
    bridge_a.push_guest_rx(grant, &hello, |_, _| None).unwrap();
    bridge_b.push_guest_rx(grant, &hello, |_, _| None).unwrap();
    let tx_owned = bridge_a.drain_guest_tx(grant, 128);
    let mut tx_vec = Vec::new();
    let tx_n = bridge_b.drain_guest_tx_vec(grant, 128, &mut tx_vec);
    assert_eq!(tx_n, tx_owned.len());
    assert_eq!(tx_vec, tx_owned);
    bridge_b.invalidate_resource(grant, 7);

    // 11. capture_pipeline: decode_ledger_into == decode_ledger across repeated reloads
    let ledger_raw = make_sample_capture_ledger(12);
    let cap_owned = decode_ledger(&ledger_raw).unwrap();
    let mut cap_into = CaptureLedgerSnapshot {
        next_receipt_id: 1,
        receipts: Vec::new(),
    };
    decode_ledger_into(&ledger_raw, &mut cap_into).unwrap();
    assert_eq!(cap_owned, cap_into);
    let smaller_raw = make_sample_capture_ledger(4);
    let cap_small = decode_ledger(&smaller_raw).unwrap();
    decode_ledger_into(&smaller_raw, &mut cap_into).unwrap();
    assert_eq!(cap_small, cap_into);

    // 12. compositor: SurfaceDamageTracker::sync_surfaces (steady, add, remove, reorder) & abort_frame_into
    let mut tracker = SurfaceDamageTracker::new(1920, 1080);
    let mut surfaces = make_surfaces(8);
    let d_add = tracker.sync_surfaces(&surfaces);
    assert!(d_add.is_some());
    assert_eq!(tracker.sync_surfaces(&surfaces), None);
    // Z-order swap of overlapping surfaces 0 and 1 must report intersection damage
    surfaces.swap(0, 1);
    let d_swap = tracker.sync_surfaces(&surfaces);
    assert!(d_swap.is_some());
    // Remove last surface must report its bounds
    let removed = surfaces.pop().unwrap();
    let d_rm = tracker.sync_surfaces(&surfaces);
    assert_eq!(
        d_rm,
        PixelRect::clip_signed(
            removed.dst_x,
            removed.dst_y,
            removed.dst_x + removed.width as i32,
            removed.dst_y + removed.height as i32,
            1920,
            1080,
        )
    );

    let mut scene = CompositorScene::new(1920, 1080);
    assert!(scene.map_window(WindowMapSpec {
        id: HostWindowId(1),
        run_id: RunId(1),
        menu_owner: None,
        provider: WindowProvider::Native { node_id: 1 },
        title: String::from("win"),
        dst_x: 10,
        dst_y: 10,
        width: 200,
        height: 120,
        translucent: false,
        opacity: 255,
        backdrop_blur_radius: 0,
    }));
    let mut layers = Vec::new();
    let sub = scene.begin_frame_into(&mut layers).unwrap();
    let mut freed = Vec::new();
    let aborted = scene.abort_frame_into(sub, &mut freed).unwrap();
    assert_eq!(aborted.0, sub.gpu_fence);
}

#[test]
fn adversarial_probes_fail_closed() {
    let mut probes = 0usize;

    // 1. worker: path traversal, readonly overwrite, nonexistent readdir (60 probes)
    let mut ws = Workspace::new(8, 1024);
    ws.insert_input("ro.txt", b"fixed".to_vec()).unwrap();
    for i in 0..30usize {
        let bad = if i % 2 == 0 { "../escape" } else { "/abs/path" };
        assert!(ws.insert_bytes(bad, b"x").is_err());
        probes += 1;
    }
    let mut out_dir = Vec::new();
    for i in 0..30usize {
        if i % 2 == 0 {
            assert!(ws.insert_bytes("ro.txt", b"mutate").is_err());
        } else {
            assert!(ws.readdir_into("missing_dir", &mut out_dir).is_err());
        }
        probes += 1;
    }

    // 2. update_acceptance: invalid recovery ELF & faulted writes (50 probes)
    for i in 0..50usize {
        let bad_elf = vec![i as u8; 128];
        assert!(FaultInjectingBootStore::new(bad_elf).is_err());
        probes += 1;
    }

    // 3. system_config: invalid BootApp / invalid hotkey / corrupt CRNCFG01 (60 probes)
    let mut s = String::new();
    for i in 0..30usize {
        let bad_key = format!("bad key {i}");
        assert!(BootApp::Container(bad_key).write_encoded(&mut s).is_err());
        probes += 1;
    }
    for i in 0..30u8 {
        let bad_raw = vec![i; 32];
        assert!(SystemConfig::decode(&bad_raw).is_err());
        probes += 1;
    }

    // 4. cow_snapshot_pool: duplicate unsorted GFNs & out-of-range GFNs & fail_on (60 probes)
    for i in 0..30u64 {
        let mut hot: Vec<Gfn> = (0..80).rev().map(Gfn).collect();
        hot.push(Gfn(i % 80));
        let desc = SnapshotBaseDescriptor {
            base_id: SnapshotBaseId(1),
            guest_kind: SnapshotGuestKind::LinuxBase,
            total_gfns: 128,
            backing_nvme_blocks: 128,
            hot_working_set: hot,
            digest_sha256: [0x22; 32],
        };
        assert!(desc.validate().is_err());
        probes += 1;
    }
    let mut nvme = DeterministicNvmeStore::new();
    let mut page = [0u8; PAGE_SIZE_4K];
    for i in 0..30u64 {
        nvme.set_fail_on(Some((SnapshotBaseId(1), Gfn(i))));
        assert!(
            nvme.read_base_page(SnapshotBaseId(1), Gfn(i), &mut page)
                .is_err()
        );
        probes += 1;
    }

    // 5. vulkan: truncated / malformed Venus reply streams (60 probes)
    let mut reps = Vec::new();
    for i in 1..=60usize {
        let mut bad = vec![0xFFu8; (i % 11) + 1];
        if i % 3 == 0 {
            bad = vec![0u8; 12];
            bad[8..12].copy_from_slice(&999u32.to_le_bytes());
        }
        assert!(decode_venus_replies_into(&bad, &mut reps).is_err());
        assert!(reps.is_empty());
        probes += 1;
    }

    // 6. resource_quota: duplicate workload id & empty name & unknown focus (50 probes)
    let mut broker = make_quota_broker();
    for i in 0..50u64 {
        if i % 2 == 0 {
            assert!(broker.set_focus_in_place(WorkloadId(999 + i)).is_err());
        } else {
            let dup = WorkloadSpec::from_host(
                WorkloadId(1),
                "dup",
                WorkloadClass::ActiveBackground,
                &HostCapacity::from_hardware(16 * 1024, 8),
            );
            assert!(broker.register_in_place(dup).is_err());
        }
        probes += 1;
    }

    // 7. hotkeys: invalid binding id / unsupported key / bad chord (60 probes)
    for i in 0..60usize {
        let bad = HotkeyBinding {
            id: if i % 2 == 0 {
                String::new()
            } else {
                String::from("bad|id")
            },
            chord: HotkeyChord {
                mods: HotkeyModifiers::none(),
                key: String::from("space"),
            },
            action: HotkeyAction::Screenshot,
            intercept_in_guest: true,
        };
        assert!(bad.write_encoded_value_with(|_| {}).is_err());
        probes += 1;
    }

    // 8. document: O_EXCL on existing doc, Unlink missing, invalid rename flags (60 probes)
    let mut doc = Document::new("doc.txt", "doc.txt", 1);
    let mut plan = Plan {
        step: Step::Nothing,
        change: Change::None,
    };
    let excl = Vfs2Request::Create {
        path: String::from("doc.txt"),
        mode: 0o644,
        flags: 0x80, // O_EXCL
    };
    let miss_unlink = Vfs2Request::Unlink {
        path: String::from("nope.txt"),
    };
    for i in 0..60usize {
        if i % 3 == 0 {
            assert!(doc.plan_into("doc.txt", &excl, &mut plan).is_err());
        } else if i % 3 == 1 {
            assert!(doc.plan_into("nope.txt", &miss_unlink, &mut plan).is_err());
        } else {
            assert!(
                doc.plan_rename_into("doc.txt", "b.txt", 0xFFFF, &mut plan)
                    .is_err()
            );
        }
        probes += 1;
    }

    // 9. pci_passthrough: colliding BAR excluded fail-closed (40 probes)
    let bus = make_pci_bus_with_bars();
    let mut maps = Vec::new();
    for i in 0..40u64 {
        // RAM covering 0..3 GiB must exclude all 0x8000_0000..0xA000_0000 BARs fail-closed.
        bus.active_mmio_mappings_inline((3 * 1024 * 1024 * 1024) + i * 4096, &mut maps);
        assert!(maps.is_empty());
        probes += 1;
    }

    // 10. nvenc_bridge: bad magic/version taints client fail-closed (40 probes)
    for i in 0..40u64 {
        let g = ClientGrant {
            service_generation: 1,
            client_generation: 100 + i,
        };
        let mut br = NvencBridge::new(true);
        br.register_client(g).unwrap();
        let bad = [0xDEu8; GUEST_NVENC_HDR_BYTES];
        assert!(br.push_guest_rx(g, &bad, |_, _| None).is_err());
        assert!(br.is_client_tainted(g));
        probes += 1;
    }

    // 11. capture_pipeline: bad magic / CRC mismatch / non-monotonic ids (60 probes)
    let mut snap = CaptureLedgerSnapshot {
        next_receipt_id: 1,
        receipts: Vec::new(),
    };
    for i in 0..60usize {
        let bad = if i % 2 == 0 {
            "BADMAGIC\ncrc32=00000000\nNEXT_ID 1\n"
        } else {
            "CRNCAP01\ncrc32=deadbeef\nNEXT_ID 2\nRECEIPT 1 screenshot_png display:0 /data0/a.png 100 100 0 10 0000000000000000000000000000000000000000000000000000000000000000 0 none none\n"
        };
        assert!(decode_ledger_into(bad, &mut snap).is_err());
        probes += 1;
    }

    // 12. compositor: stale abort_frame_into rejected fail-closed (40 probes)
    let mut scene = CompositorScene::new(1920, 1080);
    let mut freed = Vec::new();
    let mut layers = Vec::new();
    scene.mark_background_dirty(PixelRect::new(0, 0, 100, 100));
    let sub = scene.begin_frame_into(&mut layers).unwrap();
    assert!(scene.abort_frame_into(sub, &mut freed).is_some());
    for _ in 0..40 {
        assert!(scene.abort_frame_into(sub, &mut freed).is_none());
        probes += 1;
    }

    assert!(probes >= 600, "expected >= 600 probes, got {probes}");
}

#[test]
fn steady_state_zero_alloc_proof() {
    verify_allocator_canary();

    // 1. worker: insert_bytes overwrite + readdir_into -> (0, 0, 0)
    let mut ws = Workspace::new(32, 64 * 1024);
    ws.insert("src/main.rs", vec![b'a'; 128]).unwrap();
    ws.insert("src/util.rs", vec![b'b'; 128]).unwrap();
    let mut dir_buf = Vec::with_capacity(256);
    ws.readdir_into("src", &mut dir_buf).unwrap();
    let (_, stats) = measure_allocs(|| {
        for _ in 0..500 {
            ws.insert_bytes("src/main.rs", &[b'c'; 96]).unwrap();
            ws.readdir_into("src", &mut dir_buf).unwrap();
            black_box(dir_buf.len());
        }
    });
    assert_eq!(stats, (0, 0, 0), "worker steady state allocated: {stats:?}");

    // 2. update_acceptance: snapshot_disk_into + reset_from_store + write_file_copy -> (0, 0, 0)
    let rec = build_test_kernel_elf(b"rec-zero", 262_144);
    let cand = build_test_kernel_elf(b"cand-zero", 262_144);
    let mut src_store = FaultInjectingBootStore::new(rec.clone()).unwrap();
    src_store
        .write_file_copy(EspFile::TrialImage, &cand)
        .unwrap();
    let mut mach = UpdateMachine::from_store(src_store.snapshot_disk());
    mach.reset_from_store(&src_store);
    let (_, stats) = measure_allocs(|| {
        for _ in 0..100 {
            mach.reset_from_store(&src_store);
            mach.store
                .write_file_copy(EspFile::TrialImage, &cand)
                .unwrap();
            black_box(mach.store.write_count());
        }
    });
    assert_eq!(
        stats,
        (0, 0, 0),
        "update_acceptance steady state allocated: {stats:?}"
    );

    // 3. system_config + 7. hotkeys: effective_hotkeys_into + match_hotkey + encode_into + default_hotkeys_into + KeyboardSwitch -> (0, 0, 0)
    let mut cfg = SystemConfig::default();
    cfg.set_hotkey(HotkeyBinding {
        id: String::from("term"),
        chord: HotkeyChord::parse("Ctrl+Alt+T").unwrap(),
        action: HotkeyAction::OpenBuiltin(BuiltinBootApp::Terminal),
        intercept_in_guest: true,
    })
    .unwrap();
    cfg.set_hotkey(HotkeyBinding {
        id: String::from("keyboard"),
        chord: HotkeyChord::parse("Meta+Space").unwrap(),
        action: HotkeyAction::SwitchKeyboard,
        intercept_in_guest: true,
    })
    .unwrap();
    let mut hk_out = Vec::with_capacity(8);
    cfg.effective_hotkeys_into(&mut hk_out);
    let mut def_hk = Vec::with_capacity(8);
    default_hotkeys_into(&mut def_hk);
    let mut cfg_bytes = Vec::with_capacity(2048);
    cfg.encode_into(&mut cfg_bytes).unwrap();
    let mut app_buf = String::with_capacity(64);
    let boot_app = BootApp::Container(String::from("arch/firefox"));
    let ks = KeyboardSwitch::Standard;
    let mut ks_slot = hk_out[0].clone();
    let (_, stats) = measure_allocs(|| {
        for _ in 0..500 {
            cfg.effective_hotkeys_into(&mut hk_out);
            default_hotkeys_into(&mut def_hk);
            let hit = cfg.match_hotkey(
                HotkeyModifiers {
                    ctrl: true,
                    alt: true,
                    ..HotkeyModifiers::none()
                },
                "T",
            );
            let def_hit = match_default_hotkey(
                HotkeyModifiers {
                    meta: true,
                    ..HotkeyModifiers::none()
                },
                "l",
            );
            let ks_ok = ks.binding_into(&mut ks_slot);
            cfg.encode_into(&mut cfg_bytes).unwrap();
            app_buf.clear();
            boot_app.write_encoded(&mut app_buf).unwrap();
            black_box((
                hk_out.len(),
                def_hk.len(),
                hit,
                def_hit,
                ks_ok,
                cfg_bytes.len(),
                app_buf.len(),
            ));
        }
    });
    assert_eq!(
        stats,
        (0, 0, 0),
        "system_config + hotkeys steady state allocated: {stats:?}"
    );

    // 4. cow_snapshot_pool: DeterministicNvmeStore overwrite + read_base_page + unsorted 128-GFN validate + read_page_into -> (0, 0, 0)
    let mut nvme = DeterministicNvmeStore::new();
    let page_a = [0x44u8; PAGE_SIZE_4K];
    nvme.insert_page(SnapshotBaseId(1), Gfn(3), page_a);
    let unsorted_hot: Vec<Gfn> = (0..128u64).rev().map(Gfn).collect();
    let desc = SnapshotBaseDescriptor {
        base_id: SnapshotBaseId(1),
        guest_kind: SnapshotGuestKind::LinuxBase,
        total_gfns: 256,
        backing_nvme_blocks: 256,
        hot_working_set: unsorted_hot,
        digest_sha256: [0x33; 32],
    };
    let mut pool = CowSnapshotPool::new(64).unwrap();
    pool.register_base(desc.clone()).unwrap();
    let fork1 = pool.fork_from_base(SnapshotBaseId(1)).unwrap();
    let mut page_out = [0u8; PAGE_SIZE_4K];
    pool.read_page_into(fork1, Gfn(3), &nvme, &mut page_out)
        .unwrap();
    let (_, stats) = measure_allocs(|| {
        for _ in 0..200 {
            nvme.insert_page_ref(SnapshotBaseId(1), Gfn(3), &page_a);
            desc.validate().unwrap();
            pool.read_page_into(fork1, Gfn(3), &nvme, &mut page_out)
                .unwrap();
            pool.verify_conservation().unwrap();
            black_box((
                page_out[0],
                pool.enforce_access(fork1, Gfn(3), AccessMode::Read).is_ok(),
            ));
        }
    });
    assert_eq!(
        stats,
        (0, 0, 0),
        "cow_snapshot_pool steady state allocated: {stats:?}"
    );

    // 5. vulkan: decode_venus_replies_into + FlatHandleMap lookup/update -> (0, 0, 0)
    let replies_raw = make_venus_replies_stream(16);
    let mut rep_out = Vec::with_capacity(16);
    decode_venus_replies_into(&replies_raw, &mut rep_out).unwrap();
    let mut map: FlatHandleMap<u64, u32> = FlatHandleMap::new();
    for i in 1..=32u64 {
        map.insert(i, i as u32);
    }
    let (_, stats) = measure_allocs(|| {
        for i in 0..500u32 {
            let n = decode_venus_replies_into(&replies_raw, &mut rep_out).unwrap();
            map.insert(1, i);
            black_box((n, map.get(&1)));
        }
    });
    assert_eq!(stats, (0, 0, 0), "vulkan steady state allocated: {stats:?}");

    // 6. resource_quota: rebalance_into -> (0, 0, 0)
    let mut broker = make_quota_broker();
    let mut q_rep: RebalanceReport = broker.rebalance();
    broker.rebalance_into(&mut q_rep);
    let (_, stats) = measure_allocs(|| {
        for _ in 0..500 {
            broker.rebalance_into(&mut q_rep);
            black_box(q_rep.total_non_protected_target_mib);
        }
    });
    assert_eq!(
        stats,
        (0, 0, 0),
        "resource_quota steady state allocated: {stats:?}"
    );

    // 8. document: plan_into Create on existing doc -> (0, 0, 0)
    let mut doc = Document::new("report.md", "report.md", 9);
    let create_req = Vfs2Request::Create {
        path: String::from("report.md"),
        mode: 0o644,
        flags: 0,
    };
    let mut plan = Plan {
        step: Step::Same(String::with_capacity(64)),
        change: Change::None,
    };
    doc.plan_into("report.md", &create_req, &mut plan).unwrap();
    let (_, stats) = measure_allocs(|| {
        for _ in 0..1_000 {
            doc.plan_into("report.md", &create_req, &mut plan).unwrap();
            black_box(&plan);
        }
    });
    assert_eq!(
        stats,
        (0, 0, 0),
        "document steady state allocated: {stats:?}"
    );

    // 9. pci_passthrough: active_mmio_mappings_inline -> (0, 0, 0)
    let pci_bus = make_pci_bus_with_bars();
    let mut maps = Vec::with_capacity(16);
    pci_bus.active_mmio_mappings_inline(1024 * 1024 * 1024, &mut maps);
    let (_, stats) = measure_allocs(|| {
        for _ in 0..1_000 {
            pci_bus.active_mmio_mappings_inline(1024 * 1024 * 1024, &mut maps);
            black_box(maps.len());
        }
    });
    assert_eq!(
        stats,
        (0, 0, 0),
        "pci_passthrough steady state allocated: {stats:?}"
    );

    // 10. nvenc_bridge: push_guest_rx HELLO + drain_guest_tx_vec -> (0, 0, 0)
    let grant = ClientGrant {
        service_generation: 1,
        client_generation: 20,
    };
    let mut bridge = NvencBridge::new(true);
    bridge.register_client(grant).unwrap();
    let hello = build_guest_nvenc_hello(1);
    let mut tx_vec = Vec::with_capacity(128);
    bridge.push_guest_rx(grant, &hello, |_, _| None).unwrap();
    let _ = bridge.drain_guest_tx_vec(grant, 128, &mut tx_vec);
    let (_, stats) = measure_allocs(|| {
        for seq in 2..502u64 {
            let pkt = build_guest_nvenc_hello(seq);
            bridge.push_guest_rx(grant, &pkt, |_, _| None).unwrap();
            let n = bridge.drain_guest_tx_vec(grant, 128, &mut tx_vec);
            black_box(n);
        }
    });
    assert_eq!(
        stats,
        (0, 0, 0),
        "nvenc_bridge steady state allocated: {stats:?}"
    );

    // 11. capture_pipeline: decode_ledger_into + encode_ledger_snapshot_into -> (0, 0, 0)
    let ledger_raw = make_sample_capture_ledger(16);
    let mut cap_snap = CaptureLedgerSnapshot {
        next_receipt_id: 1,
        receipts: Vec::with_capacity(16),
    };
    decode_ledger_into(&ledger_raw, &mut cap_snap).unwrap();
    let mut body_scratch = String::with_capacity(ledger_raw.len() + 128);
    let mut enc_out = String::with_capacity(ledger_raw.len() + 128);
    encode_ledger_snapshot_into(&cap_snap, &mut body_scratch, &mut enc_out);
    let (_, stats) = measure_allocs(|| {
        for _ in 0..200 {
            decode_ledger_into(&ledger_raw, &mut cap_snap).unwrap();
            encode_ledger_snapshot_into(&cap_snap, &mut body_scratch, &mut enc_out);
            black_box((cap_snap.receipts.len(), enc_out.len()));
        }
    });
    assert_eq!(
        stats,
        (0, 0, 0),
        "capture_pipeline steady state allocated: {stats:?}"
    );

    // 12. compositor: SurfaceDamageTracker::sync_surfaces + CompositorScene::abort_frame_into -> (0, 0, 0)
    let mut tracker = SurfaceDamageTracker::new(1920, 1080);
    let surfaces = make_surfaces(16);
    // Warm both double-buffered surface Vecs (`surfaces` and `next_surfaces_scratch`).
    let _ = tracker.sync_surfaces(&surfaces);
    let _ = tracker.sync_surfaces(&surfaces);
    let mut scene = CompositorScene::new(1920, 1080);
    let mut layers = Vec::with_capacity(8);
    let mut freed = Vec::with_capacity(8);
    scene.mark_background_dirty(PixelRect::new(0, 0, 64, 64));
    let sub0 = scene.begin_frame_into(&mut layers).unwrap();
    let _ = scene.abort_frame_into(sub0, &mut freed);
    let (_, stats) = measure_allocs(|| {
        for _ in 0..1_000 {
            let d = tracker.sync_surfaces(&surfaces);
            let sub = scene.begin_frame_into(&mut layers).unwrap();
            let ab = scene.abort_frame_into(sub, &mut freed).unwrap();
            black_box((d, ab));
        }
    });
    assert_eq!(
        stats,
        (0, 0, 0),
        "compositor steady state allocated: {stats:?}"
    );
}

fn run_abab(name: &str, iters: usize, mut baseline: impl FnMut(), mut optimized: impl FnMut()) {
    for _ in 0..4 {
        baseline();
        optimized();
    }
    let mut base_ns = 0u128;
    let mut opt_ns = 0u128;
    let mut base_allocs = 0usize;
    let mut opt_allocs = 0usize;
    for round in 0..4 {
        if round % 2 == 0 {
            let t0 = Instant::now();
            let (_, (a, r, _)) = measure_allocs(|| {
                for _ in 0..iters {
                    baseline();
                }
            });
            base_ns += t0.elapsed().as_nanos();
            base_allocs += a + r;

            let t1 = Instant::now();
            let (_, (a, r, _)) = measure_allocs(|| {
                for _ in 0..iters {
                    optimized();
                }
            });
            opt_ns += t1.elapsed().as_nanos();
            opt_allocs += a + r;
        } else {
            let t1 = Instant::now();
            let (_, (a, r, _)) = measure_allocs(|| {
                for _ in 0..iters {
                    optimized();
                }
            });
            opt_ns += t1.elapsed().as_nanos();
            opt_allocs += a + r;

            let t0 = Instant::now();
            let (_, (a, r, _)) = measure_allocs(|| {
                for _ in 0..iters {
                    baseline();
                }
            });
            base_ns += t0.elapsed().as_nanos();
            base_allocs += a + r;
        }
    }
    let b_ms = base_ns as f64 / 1_000_000.0;
    let o_ms = opt_ns as f64 / 1_000_000.0;
    let speedup = if o_ms > 0.0 { b_ms / o_ms } else { 0.0 };
    println!(
        "ABAB {name:36} | base={b_ms:7.2} ms ({base_allocs:7} allocs) | opt={o_ms:7.2} ms ({opt_allocs:7} allocs) | {speedup:6.2}x"
    );
}

#[test]
fn paired_abab_microbenchmarks() {
    // 1. worker: insert(data.to_vec()) vs insert_bytes(&data)
    let mut ws_a = Workspace::new(32, 64 * 1024);
    let mut ws_b = Workspace::new(32, 64 * 1024);
    let payload = [0xABu8; 512];
    ws_a.insert("src/main.rs", payload.to_vec()).unwrap();
    ws_b.insert("src/main.rs", payload.to_vec()).unwrap();
    run_abab(
        "worker_insert_bytes_overwrite",
        5_000,
        || {
            ws_a.insert("src/main.rs", payload.to_vec()).unwrap();
            black_box(ws_a.total_bytes());
        },
        || {
            ws_b.insert_bytes("src/main.rs", &payload).unwrap();
            black_box(ws_b.total_bytes());
        },
    );

    // 2. update_acceptance: snapshot_disk() vs reset_from_store()
    let rec = build_test_kernel_elf(b"rec-bench", 262_144);
    let cand = build_test_kernel_elf(b"cand-bench", 262_144);
    let mut src_store = FaultInjectingBootStore::new(rec).unwrap();
    src_store
        .write_file_copy(EspFile::TrialImage, &cand)
        .unwrap();
    let mut mach_reused = UpdateMachine::from_store(src_store.snapshot_disk());
    run_abab(
        "update_acc_reset_from_store_256k",
        100,
        || {
            let m = UpdateMachine::from_store(src_store.snapshot_disk());
            black_box(m.store.write_count());
        },
        || {
            mach_reused.reset_from_store(&src_store);
            black_box(mach_reused.store.write_count());
        },
    );

    // 3. system_config: effective_hotkeys() vs match_hotkey() (zero-alloc keypress lookup)
    let cfg = SystemConfig::default();
    let mods = HotkeyModifiers {
        alt: true,
        ..HotkeyModifiers::none()
    };
    run_abab(
        "syscfg_match_hotkey_vs_effective",
        4_000,
        || {
            let hit = cfg
                .effective_hotkeys()
                .into_iter()
                .find(|b| b.chord.matches(mods, "space"));
            black_box(hit.is_some());
        },
        || {
            let hit = cfg.match_hotkey(mods, "space");
            black_box(hit.is_some());
        },
    );

    // 4. cow_snapshot_pool: heap-sort 128-GFN descriptor validate vs stack-sort validate + flat store
    let unsorted_hot: Vec<Gfn> = (0..128u64).rev().map(Gfn).collect();
    let base_desc = SnapshotBaseDescriptor {
        base_id: SnapshotBaseId(1),
        guest_kind: SnapshotGuestKind::LinuxBase,
        total_gfns: 256,
        backing_nvme_blocks: 256,
        hot_working_set: unsorted_hot,
        digest_sha256: [0x11; 32],
    };
    let mut nvme = DeterministicNvmeStore::new();
    let page = [0x55u8; PAGE_SIZE_4K];
    let mut btree: BTreeMap<(SnapshotBaseId, Gfn), Vec<u8>> = BTreeMap::new();
    for i in 0..8u64 {
        nvme.insert_page_ref(SnapshotBaseId(1), Gfn(i * 4), &page);
        btree.insert((SnapshotBaseId(1), Gfn(i * 4)), page.to_vec());
    }
    let mut page_out_a = [0u8; PAGE_SIZE_4K];
    let mut page_out_b = [0u8; PAGE_SIZE_4K];
    run_abab(
        "cow_validate128_and_nvme_store",
        1_500,
        || {
            let mut sorted: Vec<u64> = base_desc.hot_working_set.iter().map(|g| g.0).collect();
            sorted.sort_unstable();
            let dup = sorted.windows(2).any(|w| w[0] == w[1]);
            btree.insert((SnapshotBaseId(1), Gfn(12)), page.to_vec());
            if let Some(p) = btree.get(&(SnapshotBaseId(1), Gfn(12))) {
                page_out_a.copy_from_slice(p);
            }
            black_box((dup, page_out_a[0]));
        },
        || {
            base_desc.validate().unwrap();
            nvme.insert_page_ref(SnapshotBaseId(1), Gfn(12), &page);
            nvme.read_base_page(SnapshotBaseId(1), Gfn(12), &mut page_out_b)
                .unwrap();
            black_box(page_out_b[0]);
        },
    );

    // 5. vulkan: decode_venus_replies vs decode_venus_replies_into
    let replies_raw = make_venus_replies_stream(16);
    let mut rep_out = Vec::with_capacity(16);
    decode_venus_replies_into(&replies_raw, &mut rep_out).unwrap();
    run_abab(
        "vulkan_decode_venus_replies_16",
        2_000,
        || {
            let r = decode_venus_replies(&replies_raw).unwrap();
            black_box(r.len());
        },
        || {
            let n = decode_venus_replies_into(&replies_raw, &mut rep_out).unwrap();
            black_box((n, rep_out.len()));
        },
    );

    // 6. resource_quota: rebalance() vs rebalance_into()
    let mut broker_a = make_quota_broker();
    let mut broker_b = make_quota_broker();
    let mut q_rep = broker_b.rebalance();
    run_abab(
        "quota_rebalance_into_vs_owned",
        2_000,
        || {
            let r = broker_a.rebalance();
            black_box(r.total_non_protected_target_mib);
        },
        || {
            broker_b.rebalance_into(&mut q_rep);
            black_box(q_rep.total_non_protected_target_mib);
        },
    );

    // 7. hotkeys: default_hotkeys() vs default_hotkeys_into()
    let mut hk_out = Vec::with_capacity(8);
    default_hotkeys_into(&mut hk_out);
    run_abab(
        "hotkeys_default_hotkeys_into",
        4_000,
        || {
            let v = default_hotkeys();
            black_box(v.len());
        },
        || {
            default_hotkeys_into(&mut hk_out);
            black_box(hk_out.len());
        },
    );

    // 8. document: plan(Create existing) vs plan_into(Create existing)
    let mut doc_a = Document::new("report.md", "report.md", 1);
    let mut doc_b = Document::new("report.md", "report.md", 1);
    let create_req = Vfs2Request::Create {
        path: String::from("report.md"),
        mode: 0o644,
        flags: 0,
    };
    let mut plan = Plan {
        step: Step::Same(String::with_capacity(64)),
        change: Change::None,
    };
    doc_b
        .plan_into("report.md", &create_req, &mut plan)
        .unwrap();
    run_abab(
        "document_plan_into_create_exist",
        5_000,
        || {
            let p = doc_a.plan("report.md", &create_req).unwrap();
            black_box(p);
        },
        || {
            doc_b
                .plan_into("report.md", &create_req, &mut plan)
                .unwrap();
            black_box(&plan);
        },
    );

    // 9. pci_passthrough: active_mmio_mappings vs active_mmio_mappings_inline
    let pci_bus = make_pci_bus_with_bars();
    let mut maps = Vec::with_capacity(8);
    pci_bus.active_mmio_mappings_inline(1024 * 1024 * 1024, &mut maps);
    run_abab(
        "pci_active_mmio_mappings_inline",
        4_000,
        || {
            let v = pci_bus.active_mmio_mappings(1024 * 1024 * 1024);
            black_box(v.len());
        },
        || {
            pci_bus.active_mmio_mappings_inline(1024 * 1024 * 1024, &mut maps);
            black_box(maps.len());
        },
    );

    // 10. nvenc_bridge: drain_guest_tx vs drain_guest_tx_vec
    let grant = ClientGrant {
        service_generation: 1,
        client_generation: 30,
    };
    let mut br_a = NvencBridge::new(true);
    let mut br_b = NvencBridge::new(true);
    br_a.register_client(grant).unwrap();
    br_b.register_client(grant).unwrap();
    let hello = build_guest_nvenc_hello(1);
    let mut tx_vec = Vec::with_capacity(128);
    run_abab(
        "nvenc_bridge_drain_guest_tx_vec",
        3_000,
        || {
            br_a.push_guest_rx(grant, &hello, |_, _| None).unwrap();
            let v = br_a.drain_guest_tx(grant, 128);
            black_box(v.len());
        },
        || {
            br_b.push_guest_rx(grant, &hello, |_, _| None).unwrap();
            let n = br_b.drain_guest_tx_vec(grant, 128, &mut tx_vec);
            black_box(n);
        },
    );

    // 11. capture_pipeline: decode_ledger vs decode_ledger_into (16 receipts)
    let ledger_raw = make_sample_capture_ledger(16);
    let mut cap_snap = CaptureLedgerSnapshot {
        next_receipt_id: 1,
        receipts: Vec::with_capacity(16),
    };
    decode_ledger_into(&ledger_raw, &mut cap_snap).unwrap();
    run_abab(
        "capture_decode_ledger_into_16",
        1_000,
        || {
            let s = decode_ledger(&ledger_raw).unwrap();
            black_box(s.receipts.len());
        },
        || {
            decode_ledger_into(&ledger_raw, &mut cap_snap).unwrap();
            black_box(cap_snap.receipts.len());
        },
    );

    // 12. compositor: O(N^2) naive surface diff vs O(N) bitmask + fast-path sync_surfaces (32 surfaces)
    let mut tracker = SurfaceDamageTracker::new(1920, 1080);
    let surfaces = make_surfaces(32);
    let _ = tracker.sync_surfaces(&surfaces);
    run_abab(
        "compositor_sync_surfaces_32_60hz",
        3_000,
        || {
            // Replicates previous O(N^2) triple-pass behavior on unchanged 32-surface frame
            let mut dmg: Option<PixelRect> = None;
            for old in &surfaces {
                if !surfaces.iter().any(|n| n.id == old.id) {
                    dmg = PixelRect::clip_signed(
                        old.dst_x,
                        old.dst_y,
                        old.dst_x + 1,
                        old.dst_y + 1,
                        1920,
                        1080,
                    );
                }
            }
            let mut prev = [0usize; 32];
            for (i, inp) in surfaces.iter().enumerate() {
                prev[i] = surfaces.iter().position(|s| s.id == inp.id).unwrap();
            }
            for i in 0..surfaces.len() {
                for j in (i + 1)..surfaces.len() {
                    if prev[i] > prev[j] {
                        dmg = Some(PixelRect::new(0, 0, 1, 1));
                    }
                }
            }
            black_box(dmg);
        },
        || {
            let d = tracker.sync_surfaces(&surfaces);
            black_box(d);
        },
    );
}
