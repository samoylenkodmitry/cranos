#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::ops::Range;
use std::time::Instant;

use cranos_runtime::builder::{
    BuildBackend, Builds, PreparedOutputs, RAM_MAX_FILE_BYTES, application_failure_into,
    preflight_ram_writes, preflight_ram_writes_borrowed_into, preflight_ram_writes_into,
    prepare_build_outputs, prepare_build_outputs_into,
};
use cranos_runtime::dev_acceptance::{
    AcceptanceSuiteReport, run_acceptance_suite, run_acceptance_suite_into, write_status_json_into,
};
use cranos_runtime::dev_loop::{
    DEV_STORE_BANKS, DevCaller, DevLedger, DevOp, DevStoreIo, MAX_DEV_RECEIPTS,
    MAX_SOURCE_SNAPSHOTS, NewReceipt, SourceSnapshotStore, restore_ledger_from,
    restore_ledger_from_slices_into,
};
use cranos_runtime::flight_recorder::{
    BootHistoryLedger, FLIGHT_STORE_BANKS, FlightEventKind, FlightRecorder, FlightSnapshot,
    FlightStoreIo, SafeModePolicy, restore_two_bank, restore_two_bank_from_slices_into,
    run_selftest,
};
use cranos_runtime::gpu_driver_sdk::{
    GpuDriverHarness, GpuDriverId, GpuDriverManifest, MAX_FIRMWARE_RPC_PAYLOAD,
    RPC_OP_PRIVILEGED_BASE, RPC_OP_QUERY_CAPS, SimulatedGpuDevice,
};
use cranos_runtime::gpu_protocol::{
    FrameHeader, FrameRef, NvencInitReq, Opcode, PfnRun, ServiceBackingRegions, WireStatus,
};
use cranos_runtime::gpu_service::{BlobCacheMode, host_nvenc_channel_gen};
use cranos_runtime::host_nvenc::{HostNvencEvent, HostNvencPool, write_scatter_gather_rows};
use cranos_runtime::iommu_domain::{
    FlrResult, IommuEventLog, IommuHardware, IsolationSession, PciFuncInfo,
    PciFunctionReservationTable, QuarantineReason, ReadWindow, TeardownReset,
};
use cranos_runtime::shader_handles::{ShaderHandleRegistry, encode_crnv_bytes_for_sm};
use cranos_runtime::wgsl_pipeline::{
    ParsedWgslHttpInput, ShaderCompilePolicy, WgslCompileRequest, bind_session_shader,
    bind_session_shader_into, parse_compile_wgsl_http_input, parse_compile_wgsl_http_input_into,
    validate_wgsl_request,
};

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

// ---------- Helpers: IOMMU Mock Hardware ----------

struct MockIommuHw {
    enabled: bool,
    released_lock: bool,
    quarantined: bool,
    flr_calls: usize,
    flushes: usize,
    window: Option<ReadWindow>,
}

impl MockIommuHw {
    fn new() -> Self {
        Self {
            enabled: false,
            released_lock: false,
            quarantined: false,
            flr_calls: 0,
            flushes: 0,
            window: None,
        }
    }
}

impl IommuHardware for MockIommuHw {
    fn is_enabled(&self) -> bool {
        self.enabled
    }

    fn read_pci_command(&mut self, _func: PciFuncInfo) -> u16 {
        0x0007
    }

    fn write_pci_command(&mut self, _func: PciFuncInfo, _cmd: u16) {}

    fn quiesce_dma(&mut self, _func: PciFuncInfo) -> bool {
        true
    }

    fn flr_func_silenced(&mut self, func: PciFuncInfo) -> Result<FlrResult, String> {
        self.flr_calls += 1;
        Ok(FlrResult {
            vendor: func.vendor,
            device: func.device,
            elapsed_ms: 1,
            trans_pending_cleared: true,
        })
    }

    fn program_and_enable(
        &mut self,
        _funcs: &[PciFuncInfo],
        _guest_hpa: u64,
        _guest_bytes: usize,
    ) -> Result<(), String> {
        self.enabled = true;
        Ok(())
    }

    fn write_passthrough_dtes(&mut self, _devids: &[u16]) {}

    fn flush_devids_sync(&mut self, _devids: &[u16]) -> bool {
        self.flushes += 1;
        true
    }

    fn write_read_window(&mut self, window: Option<ReadWindow>) -> Result<(), String> {
        self.window = window;
        Ok(())
    }

    fn read_event_log(&self) -> IommuEventLog {
        IommuEventLog {
            count: 0,
            first: None,
        }
    }

    fn clear_io_page_tables(&mut self) {}

    fn restore_iommu_registers(&mut self) {
        self.enabled = false;
    }

    fn release_busy_lock(&mut self) {
        self.released_lock = true;
    }

    fn quarantine_ram(&mut self, _guest_hpa: u64, _guest_bytes: usize, _reason: QuarantineReason) {
        self.quarantined = true;
    }
}

fn sample_pci_func(bus: u8, dev: u8, func: u8) -> PciFuncInfo {
    PciFuncInfo {
        bus,
        dev,
        func,
        vendor: 0x10DE,
        device: 0x1E84,
        flr_supported: true,
    }
}

// ---------- Helpers: DevStoreIo / FlightStoreIo ----------

struct TwoBankDevIo {
    b0: Option<Vec<u8>>,
    b1: Option<Vec<u8>>,
}

impl DevStoreIo for TwoBankDevIo {
    fn read_bank(&self, name: &str) -> Result<Option<Vec<u8>>, String> {
        if name == DEV_STORE_BANKS[0] {
            Ok(self.b0.clone())
        } else if name == DEV_STORE_BANKS[1] {
            Ok(self.b1.clone())
        } else {
            Ok(None)
        }
    }

    fn write_bank(&self, _name: &str, _data: &[u8]) -> Result<(), String> {
        Ok(())
    }
}

struct TwoBankFlightIo {
    b0: Option<Vec<u8>>,
    b1: Option<Vec<u8>>,
}

impl FlightStoreIo for TwoBankFlightIo {
    fn read_bank(&self, path: &str) -> Result<Option<Vec<u8>>, String> {
        if path == FLIGHT_STORE_BANKS[0] {
            Ok(self.b0.clone())
        } else if path == FLIGHT_STORE_BANKS[1] {
            Ok(self.b1.clone())
        } else {
            Ok(None)
        }
    }

    fn write_bank(&self, _path: &str, _data: &[u8]) -> Result<(), String> {
        Ok(())
    }
}

// ---------- Helpers: Host NVENC ----------

fn encode_alloc_resp_bytes(slot_generation: u64, mapped_size: u64, runs: &[PfnRun]) -> Vec<u8> {
    let mut out = Vec::with_capacity(24 + runs.len() * 16);
    out.extend_from_slice(&slot_generation.to_le_bytes());
    out.extend_from_slice(&mapped_size.to_le_bytes());
    out.extend_from_slice(&(BlobCacheMode::Cached as u32).to_le_bytes());
    out.extend_from_slice(&(runs.len() as u32).to_le_bytes());
    for run in runs {
        out.extend_from_slice(&run.guest_pfn.to_le_bytes());
        out.extend_from_slice(&run.page_count.to_le_bytes());
    }
    out
}

fn make_nvenc_pool_ready() -> (HostNvencPool, u32) {
    let mut pool = HostNvencPool::new();
    pool.attach_backing(
        ServiceBackingRegions {
            service_ram_hpa: 0x1_0000_0000,
            service_ram_bytes: 16 * 1024 * 1024,
            gpu_bar1: None,
        },
        1,
    );
    pool.set_nvenc_available(true);
    let init_req = NvencInitReq {
        width: 128,
        height: 64,
        fps_num: 60,
        fps_den: 1,
        bitrate_bps: 4_000_000,
        max_bitrate_bps: 6_000_000,
        codec: 0,
        format: 0,
    };
    pool.init_channel(0, init_req).unwrap();
    let tx = pool.pop_service_tx_frame().unwrap();
    let cgen = host_nvenc_channel_gen(0).unwrap();
    pool.handle_service_frame_ref(
        FrameRef {
            header: FrameHeader {
                opcode: Opcode::NvencInit,
                status_or_flags: WireStatus::Ok as u32,
                payload_len: 0,
                client_generation: cgen,
                seq: tx.header.seq,
            },
            payload: &[],
        },
        |_| Ok(()),
    )
    .unwrap();
    let _ = pool.pop_event();
    (pool, cgen)
}

fn make_gpu_host_active() -> (
    GpuDriverHarness,
    cranos_runtime::gpu_driver_sdk::GpuCapabilityToken,
) {
    let mut host = GpuDriverHarness::new(GpuDriverId(1), SimulatedGpuDevice::new_turing());
    let manifest = GpuDriverManifest::default_turing("nv-sim", [0x11; 32], 0);
    let (tok, _db) = host.start(manifest, 1_000).unwrap();
    (host, tok)
}

fn make_sample_crnv(sm: u32) -> Vec<u8> {
    let hdr = [0u32; 32];
    let code = [0x90u8; 64];
    encode_crnv_bytes_for_sm(sm, 5, 16, &hdr, &code)
}

#[test]
fn equivalence_all_eight_modules() {
    // 1. dev_acceptance: run_acceptance_suite_into matches run_acceptance_suite
    let rep_owned = run_acceptance_suite();
    assert!(rep_owned.all_passed());
    assert_eq!(rep_owned.passed, 10);
    let mut rep_reused = AcceptanceSuiteReport {
        passed: 0,
        total: 0,
        receipt_count: 0,
        chain_verified: false,
        ledger_generation: 0,
        registry_generation: 0,
        linux_guest_launches: 0,
        network_calls: 0,
        leaked_grants: 0,
        restored_drivers: 0,
        policy_denials_logged: 0,
        tasks: Vec::new(),
    };
    run_acceptance_suite_into(&mut rep_reused);
    assert_eq!(rep_owned, rep_reused);
    run_acceptance_suite_into(&mut rep_reused);
    assert_eq!(rep_owned, rep_reused);

    // 2. iommu_domain: InlineBdfSet (inline 1..=32 + overflow 33..=48) & IsolationSession inline funcs
    let mut table = PciFunctionReservationTable::new();
    for i in 0..48u8 {
        let bdf = (i / 8, i % 8, 0);
        table.try_reserve(bdf, false).unwrap();
        assert!(table.is_reserved(bdf));
        assert!(table.try_reserve(bdf, false).is_err());
    }
    for i in (0..48u8).step_by(2) {
        let bdf = (i / 8, i % 8, 0);
        table.release(bdf);
        assert!(!table.is_reserved(bdf));
    }
    table.quarantine((1, 1, 0));
    assert!(table.is_quarantined((1, 1, 0)));
    assert!(table.try_reserve((1, 1, 0), false).is_err());

    let func = sample_pci_func(1, 0, 0);
    let mut sess =
        IsolationSession::attach_driver(MockIommuHw::new(), func, 0x2000_0000, 4096 * 4).unwrap();
    sess.enable_isolated_bus_master_no_intx();
    sess.open_read_window(ReadWindow::new(0x4000_0000, 2 * 1024 * 1024).unwrap())
        .unwrap();
    assert!(sess.close_read_window());
    let outcome = sess.release_with_reset(TeardownReset::FlrSupportedFuncs);
    assert!(outcome.summary.detach_wait_ok);
    assert_eq!(outcome.summary.devids, vec![func.devid()]);
    assert_eq!(outcome.flr_outcomes.len(), 1);

    // 3. host_nvenc: flat sorted pinned_ranges + seen_slot_generations alloc/overlap/free/realloc
    let (mut pool, cgen) = make_nvenc_pool_ready();
    let expected_bytes = 512u64 * 64;
    let mapped_size = (expected_bytes + 4095) & !4095;
    let pages = mapped_size / 4096;

    pool.alloc_slot(0, 0, 512).unwrap();
    let tx0 = pool.pop_service_tx_frame().unwrap();
    let resp0 = encode_alloc_resp_bytes(
        10,
        mapped_size,
        &[PfnRun {
            guest_pfn: 0x100,
            page_count: pages,
        }],
    );
    pool.handle_service_frame_ref(
        FrameRef {
            header: FrameHeader {
                opcode: Opcode::NvencAllocHostSlot,
                status_or_flags: WireStatus::Ok as u32,
                payload_len: resp0.len() as u32,
                client_generation: cgen,
                seq: tx0.header.seq,
            },
            payload: &resp0,
        },
        |_| Ok(()),
    )
    .unwrap();
    assert!(matches!(
        pool.pop_event(),
        Some(HostNvencEvent::SlotAllocated { result: Ok(_), .. })
    ));
    assert_eq!(pool.pinned_span_count(), 1);

    // Overlapping slot 1 must fail closed against flat pinned_ranges
    pool.alloc_slot(0, 1, 512).unwrap();
    let tx1 = pool.pop_service_tx_frame().unwrap();
    let resp_overlap = encode_alloc_resp_bytes(
        11,
        mapped_size,
        &[PfnRun {
            guest_pfn: 0x100 + pages - 1,
            page_count: pages,
        }],
    );
    pool.handle_service_frame_ref(
        FrameRef {
            header: FrameHeader {
                opcode: Opcode::NvencAllocHostSlot,
                status_or_flags: WireStatus::Ok as u32,
                payload_len: resp_overlap.len() as u32,
                client_generation: cgen,
                seq: tx1.header.seq,
            },
            payload: &resp_overlap,
        },
        |_| Ok(()),
    )
    .unwrap();
    assert!(matches!(
        pool.pop_event(),
        Some(HostNvencEvent::SlotAllocated { result: Err(_), .. })
    ));

    // Free slot 0 and confirm pinned_ranges drops to 0
    pool.free_slot(0, 0).unwrap();
    let tx_free = pool.pop_service_tx_frame().unwrap();
    pool.handle_service_frame_ref(
        FrameRef {
            header: FrameHeader {
                opcode: Opcode::NvencFreeHostSlot,
                status_or_flags: WireStatus::Ok as u32,
                payload_len: 0,
                client_generation: cgen,
                seq: tx_free.header.seq,
            },
            payload: &[],
        },
        |_| Ok(()),
    )
    .unwrap();
    assert_eq!(pool.pinned_span_count(), 0);

    // 4. dev_loop: snapshot eviction wrap + ledger rotate_left wrap + restore_ledger_from_slices_into
    let mut snaps = SourceSnapshotStore::new();
    for i in 0..(MAX_SOURCE_SNAPSHOTS + 4) {
        let body = format!("fn v{i}() {{}}");
        let _ = snaps
            .create_snapshot_borrowed_id(None, &[("lib.rs", Some(body.as_bytes()))])
            .unwrap();
    }
    assert_eq!(snaps.len(), MAX_SOURCE_SNAPSHOTS);

    let mut ledger1 = DevLedger::new();
    ledger1.set_generation(1);
    for i in 0..(MAX_DEV_RECEIPTS + 5) {
        let _ = ledger1.record_receipt_id(NewReceipt {
            timestamp_ns: 1_000 + i as u64,
            op: DevOp::TestRun,
            caller: DevCaller::User,
            ok: true,
            policy_denied: false,
            subject: "driver",
            input_sha256: None,
            artifact_sha256: Some([0xAA; 32]),
            parent_receipt_id: None,
            detail: "pass",
        });
    }
    ledger1.verify_chain().unwrap();
    let enc1 = ledger1.encode().unwrap();
    let mut ledger2 = ledger1.clone();
    ledger2.set_generation(2);
    let _ = ledger2.record_receipt_id(NewReceipt {
        timestamp_ns: 99_999,
        op: DevOp::BuildSubmit,
        caller: DevCaller::User,
        ok: true,
        policy_denied: false,
        subject: "driver",
        input_sha256: None,
        artifact_sha256: Some([0xBB; 32]),
        parent_receipt_id: None,
        detail: "ok",
    });
    let enc2 = ledger2.encode().unwrap();

    let dev_io = TwoBankDevIo {
        b0: Some(enc1.clone()),
        b1: Some(enc2.clone()),
    };
    let restored_io = restore_ledger_from(&dev_io);
    let mut restored_into = DevLedger::new();
    let (active_b, corrupt_b) =
        restore_ledger_from_slices_into(Some(&enc1), Some(&enc2), &mut restored_into);
    assert_eq!(active_b, Some(1));
    assert_eq!(corrupt_b, 0);
    assert_eq!(restored_io.active_bank, active_b);
    assert_eq!(restored_io.ledger.generation(), restored_into.generation());
    assert_eq!(
        restored_io.ledger.chain_head_hash(),
        restored_into.chain_head_hash()
    );

    // 5. gpu_driver_sdk: send_firmware_rpc_into matches send_firmware_rpc
    let (mut gpu_a, tok_a) = make_gpu_host_active();
    let (mut gpu_b, tok_b) = make_gpu_host_active();
    let resp_owned = gpu_a
        .send_firmware_rpc(tok_a, RPC_OP_QUERY_CAPS, &[1, 2, 3, 4], 2_000)
        .unwrap();
    let mut rpc_buf = Vec::new();
    let (seq_b, st_b) = gpu_b
        .send_firmware_rpc_into(tok_b, RPC_OP_QUERY_CAPS, &[1, 2, 3, 4], 2_000, &mut rpc_buf)
        .unwrap();
    assert_eq!(seq_b, resp_owned.seq);
    assert_eq!(st_b, resp_owned.status);
    assert_eq!(rpc_buf, resp_owned.payload);

    // 6. flight_recorder: run_selftest + restore_two_bank_from_slices_into parity
    let selftest = run_selftest().unwrap();
    assert!(selftest.boot_loop_safe_mode_verified);
    assert!(selftest.two_bank_recovery_verified);

    let policy = SafeModePolicy::default();
    let mut rec = FlightRecorder::new(1);
    rec.record(100, 0, FlightEventKind::BootMilestone, 1, 2, 3);
    let mut fl_ledger = BootHistoryLedger::new();
    let _ = fl_ledger.begin_boot(1_000, &[], policy).unwrap();
    let s1 = FlightSnapshot::capture(1, policy, &fl_ledger, &rec);
    let b0 = s1.encode().unwrap();
    rec.record(200, 1, FlightEventKind::BootMilestone, 2, 3, 4);
    let s2 = FlightSnapshot::capture(2, policy, &fl_ledger, &rec);
    let b1 = s2.encode().unwrap();
    let fl_io = TwoBankFlightIo {
        b0: Some(b0.clone()),
        b1: Some(b1.clone()),
    };
    let rest_fl_io = restore_two_bank(&fl_io);
    let mut rest_fl_into = FlightSnapshot::empty();
    let (fl_bank, fl_corrupt) =
        restore_two_bank_from_slices_into(Some(&b0), Some(&b1), &mut rest_fl_into);
    assert_eq!(fl_bank, Some(1));
    assert_eq!(fl_corrupt, 0);
    assert_eq!(rest_fl_io.active_bank, fl_bank);
    assert_eq!(rest_fl_io.snapshot.as_ref().unwrap(), &rest_fl_into);

    // Valid-CRC higher-generation bank with structurally corrupt event kind must fall back
    // cleanly to intact lower-generation bank 0 without corrupting `rest_fl_into`.
    let mut bad_higher = b1.clone();
    // Corrupt event kind byte of first event (body ends with 2 * 40 bytes of events).
    let ev_kind_off = bad_higher.len() - 4 - 40 + 18;
    bad_higher[ev_kind_off] = 0xFE;
    let body_len = bad_higher.len() - 4;
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in &bad_higher[..body_len] {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    let fixed_crc = !crc;
    bad_higher[body_len..].copy_from_slice(&fixed_crc.to_le_bytes());
    let (fb_bank, fb_corrupt) =
        restore_two_bank_from_slices_into(Some(&b0), Some(&bad_higher), &mut rest_fl_into);
    assert_eq!(fb_bank, Some(0));
    assert_eq!(fb_corrupt, 1);
    assert_eq!(rest_fl_into, s1);
    // And valid-CRC structurally-corrupt lower-gen bank must still be counted in `corrupt_banks`.
    let mut bad_lower = b0.clone();
    let ev0_kind_off = bad_lower.len() - 4 - 40 + 18;
    bad_lower[ev0_kind_off] = 0xFE;
    let bl_len = bad_lower.len() - 4;
    let mut crc0 = 0xFFFF_FFFFu32;
    for &byte in &bad_lower[..bl_len] {
        crc0 ^= u32::from(byte);
        for _ in 0..8 {
            crc0 = if (crc0 & 1) != 0 {
                (crc0 >> 1) ^ 0xEDB8_8320
            } else {
                crc0 >> 1
            };
        }
    }
    bad_lower[bl_len..].copy_from_slice(&(!crc0).to_le_bytes());
    let (fb_bank2, fb_corrupt2) =
        restore_two_bank_from_slices_into(Some(&bad_lower), Some(&b1), &mut rest_fl_into);
    assert_eq!(fb_bank2, Some(1));
    assert_eq!(fb_corrupt2, 1);
    assert_eq!(rest_fl_into, s2);

    // 7. wgsl_pipeline: bind_session_shader_into matches bind_session_shader
    let wgsl_src = "@compute @workgroup_size(1) fn main() {}";
    let vreq = validate_wgsl_request(
        WgslCompileRequest {
            surface_id: 7,
            source: wgsl_src,
            stage: "compute",
            entry: "main",
            requested_sm: Some(75),
            policy: ShaderCompilePolicy::Standard,
        },
        Some(75),
    )
    .unwrap();
    let crnv = make_sample_crnv(75);
    let mut reg_a: ShaderHandleRegistry<u32> = ShaderHandleRegistry::new(Some(75), 0x1234);
    let mut reg_b: ShaderHandleRegistry<u32> = ShaderHandleRegistry::new(Some(75), 0x1234);
    let (bind_a, rec_a) =
        bind_session_shader(&mut reg_a, &vreq, Some(0x9999), &crnv, |b| Ok(b.sm)).unwrap();
    let mut pack_scratch = Vec::new();
    let (bind_b, rec_b) = bind_session_shader_into(
        &mut reg_b,
        &vreq,
        Some(0x9999),
        &crnv,
        &mut pack_scratch,
        |b| Ok(b.sm),
    )
    .unwrap();
    assert_eq!(bind_a, bind_b);
    assert_eq!(rec_a, rec_b);

    // 8. builder: 128 KiB log tail parity + preflight_ram_writes_borrowed_into + Builds::publish
    let mut big_log = vec![b'A'; 128 * 1024];
    big_log[128 * 1024 - 12..].copy_from_slice(b"TAIL_OK_1234");
    let files = vec![
        (String::from(".vm_log.txt"), big_log),
        (String::from(".vm_status.txt"), b"0\n".to_vec()),
        (String::from("app.elf"), b"\x7fELF\x02\x01\x01\x00".to_vec()),
        (String::from("note.txt"), b"hello ram".to_vec()),
    ];
    let prep_owned = prepare_build_outputs(&files, None);
    let mut prep_into = PreparedOutputs::default();
    prepare_build_outputs_into(&files, None, &mut prep_into);
    assert_eq!(prep_owned, prep_into);
    assert!(
        prep_into
            .log_tail
            .as_deref()
            .unwrap()
            .ends_with("TAIL_OK_1234")
    );

    let ex_owned = vec![String::from("/ram/a.txt")];
    let wr_owned = vec![
        (String::from("a.txt"), String::from("updated")),
        (String::from("b.txt"), String::from("created")),
    ];
    let pf_owned = preflight_ram_writes(&ex_owned, &wr_owned).unwrap();
    let mut pf_borrowed = Vec::new();
    preflight_ram_writes_borrowed_into(
        &["/ram/a.txt"],
        &[("a.txt", "updated"), ("b.txt", "created")],
        &mut pf_borrowed,
    )
    .unwrap();
    assert_eq!(pf_owned, pf_borrowed);

    let mut builds = Builds::new();
    let g1 = builds.begin();
    builds
        .publish_with_backend(g1, BuildBackend::NativeProcess, files.clone(), None)
        .unwrap();
    let g2 = builds.begin();
    // Missing declared kernel must fail cleanly without clobbering state
    assert!(
        builds
            .publish_with_backend(
                g2,
                BuildBackend::NativeProcess,
                files.clone(),
                Some(String::from("missing.efi"))
            )
            .is_err()
    );
    builds
        .publish_with_backend(g2, BuildBackend::NativeProcess, files, None)
        .unwrap();
}

#[test]
fn adversarial_probes_fail_closed() {
    let mut probes = 0usize;

    // 1. iommu_domain: global quarantine & double reserve across 100 probes
    let mut tbl = PciFunctionReservationTable::new();
    for i in 0..50u8 {
        assert!(tbl.try_reserve((0, i % 32, 0), true).is_err());
        probes += 1;
    }
    for i in 0..50u8 {
        let bdf = (i / 8, i % 8, 1);
        tbl.try_reserve(bdf, false).unwrap();
        assert!(tbl.try_reserve(bdf, false).is_err());
        probes += 1;
    }

    // 2. host_nvenc: duplicate slot_generation & invalid scatter-gather geometry (80 probes)
    let (mut pool, cgen) = make_nvenc_pool_ready();
    let expected_bytes = 512u64 * 64;
    let mapped_size = (expected_bytes + 4095) & !4095;
    let pages = mapped_size / 4096;
    pool.alloc_slot(0, 0, 512).unwrap();
    let tx0 = pool.pop_service_tx_frame().unwrap();
    let r0 = encode_alloc_resp_bytes(
        77,
        mapped_size,
        &[PfnRun {
            guest_pfn: 0x200,
            page_count: pages,
        }],
    );
    pool.handle_service_frame_ref(
        FrameRef {
            header: FrameHeader {
                opcode: Opcode::NvencAllocHostSlot,
                status_or_flags: WireStatus::Ok as u32,
                payload_len: r0.len() as u32,
                client_generation: cgen,
                seq: tx0.header.seq,
            },
            payload: &r0,
        },
        |_| Ok(()),
    )
    .unwrap();
    let _ = pool.pop_event();
    for i in 0..80usize {
        let span = 0x1000..0x1000 + i as u64;
        assert!(
            write_scatter_gather_rows(
                core::slice::from_ref(&span),
                256,
                4,
                256,
                256,
                &[0; 16],
                |_, _| {}
            )
            .is_err()
        );
        probes += 1;
    }

    // 3. dev_loop: corrupted two-bank slices & invalid paths (100 probes)
    let mut dev_out = DevLedger::new();
    for i in 0..50u8 {
        let bad0 = vec![i; 40];
        let bad1 = vec![i ^ 0xFF; 40];
        let (bank, corrupt) =
            restore_ledger_from_slices_into(Some(&bad0), Some(&bad1), &mut dev_out);
        assert_eq!(bank, None);
        assert_eq!(corrupt, 2);
        probes += 1;
    }
    let mut snaps = SourceSnapshotStore::new();
    for i in 0..50usize {
        let bad_path = format!("../escape_{i}.rs");
        assert!(
            snaps
                .create_snapshot_borrowed_id(None, &[(bad_path.as_str(), Some(b"x"))])
                .is_err()
        );
        probes += 1;
    }

    // 4. gpu_driver_sdk: denied privileged opcodes & oversized payloads (80 probes)
    let (mut gpu, tok) = make_gpu_host_active();
    let mut rpc_buf = Vec::new();
    for i in 0..40u16 {
        assert!(
            gpu.send_firmware_rpc_into(tok, RPC_OP_PRIVILEGED_BASE + i, &[], 5_000, &mut rpc_buf)
                .is_err()
        );
        probes += 1;
    }
    let big = vec![0xAB; MAX_FIRMWARE_RPC_PAYLOAD + 1];
    for i in 0..40u64 {
        assert!(
            gpu.send_firmware_rpc_into(tok, RPC_OP_QUERY_CAPS, &big, 5_000 + i, &mut rpc_buf)
                .is_err()
        );
        probes += 1;
    }

    // 5. flight_recorder: torn/truncated CRNFLT01 slices (80 probes)
    let mut fl_out = FlightSnapshot::empty();
    for i in 0..80u8 {
        let bad = vec![i; 80];
        let (bank, corrupt) =
            restore_two_bank_from_slices_into(Some(&bad), Some(&bad), &mut fl_out);
        assert_eq!(bank, None);
        assert_eq!(corrupt, 2);
        probes += 1;
    }

    // 6. wgsl_pipeline: invalid integers / malformed JSON (80 probes)
    let mut parsed = ParsedWgslHttpInput {
        surface_id: 0,
        wgsl: String::new(),
        stage: String::new(),
        entry: String::new(),
        sm: None,
        policy: ShaderCompilePolicy::Standard,
    };
    for i in 0..40usize {
        let q = format!("surface_id=not_a_num_{i}&stage=compute");
        assert!(
            parse_compile_wgsl_http_input_into(&q, "@compute fn main(){}", &mut parsed).is_err()
        );
        probes += 1;
    }
    for i in 0..40usize {
        let body = format!("{{\"surface_id\":1,\"sm\":\"bad_{i}\",\"wgsl\":\"x\"}}");
        assert!(parse_compile_wgsl_http_input_into("", &body, &mut parsed).is_err());
        probes += 1;
    }

    // 7. builder: empty & oversized /ram preflight rejections (60 probes)
    let mut pf_out = Vec::new();
    let oversized_body = "x".repeat(RAM_MAX_FILE_BYTES + 1);
    for i in 0..60usize {
        if i % 3 == 0 {
            assert!(preflight_ram_writes_borrowed_into(&[], &[("", "data")], &mut pf_out).is_err());
        } else if i % 3 == 1 {
            assert!(
                preflight_ram_writes_borrowed_into(&[], &[("/ram/", "data")], &mut pf_out).is_err()
            );
        } else {
            assert!(
                preflight_ram_writes_borrowed_into(
                    &[],
                    &[("too_big.txt", oversized_body.as_str())],
                    &mut pf_out,
                )
                .is_err()
            );
        }
        probes += 1;
    }

    assert!(probes >= 500, "expected >= 500 probes, got {probes}");
}

#[test]
fn steady_state_zero_alloc_proof() {
    verify_allocator_canary();

    // 1. iommu_domain: cold PciFunctionReservationTable::new() + 16 BDF reserve/check/release -> (0,0,0)!
    let (_, stats) = measure_allocs(|| {
        let mut tbl = PciFunctionReservationTable::new();
        for round in 0..500u16 {
            for dev in 0..16u8 {
                let bdf = ((round & 3) as u8, dev, 0);
                tbl.try_reserve(bdf, false).unwrap();
                assert!(tbl.is_reserved(bdf));
            }
            for dev in 0..16u8 {
                let bdf = ((round & 3) as u8, dev, 0);
                tbl.release(bdf);
            }
        }
        black_box(tbl.is_reserved((0, 0, 0)));
    });
    assert_eq!(
        stats,
        (0, 0, 0),
        "iommu_domain cold reserve/release allocated: {stats:?}"
    );

    // 2. dev_loop: full ring record_receipt_id + verify_chain + restore_ledger_from_slices_into
    let mut ledger = DevLedger::new();
    ledger.set_generation(1);
    for i in 0..(MAX_DEV_RECEIPTS + 2) {
        let _ = ledger.record_receipt_id(NewReceipt {
            timestamp_ns: i as u64,
            op: DevOp::TestRun,
            caller: DevCaller::User,
            ok: true,
            policy_denied: false,
            subject: "sim-sensor",
            input_sha256: None,
            artifact_sha256: Some([0x22; 32]),
            parent_receipt_id: None,
            detail: "steady-state-ok",
        });
    }
    let bank0 = ledger.encode().unwrap();
    let mut bank1_ledger = ledger.clone();
    bank1_ledger.set_generation(2);
    let bank1 = bank1_ledger.encode().unwrap();
    let mut restored_dev = DevLedger::new();
    let _ = restore_ledger_from_slices_into(Some(&bank0), Some(&bank1), &mut restored_dev);
    let (_, stats) = measure_allocs(|| {
        for i in 0..200u64 {
            let id = ledger.record_receipt_id(NewReceipt {
                timestamp_ns: 10_000 + i,
                op: DevOp::TestRun,
                caller: DevCaller::User,
                ok: true,
                policy_denied: false,
                subject: "sim-sensor",
                input_sha256: None,
                artifact_sha256: Some([0x22; 32]),
                parent_receipt_id: None,
                detail: "steady-state-ok",
            });
            let (b, c) =
                restore_ledger_from_slices_into(Some(&bank0), Some(&bank1), &mut restored_dev);
            black_box((id, b, c, restored_dev.generation()));
        }
    });
    assert_eq!(
        stats,
        (0, 0, 0),
        "dev_loop steady state allocated: {stats:?}"
    );

    // 3. gpu_driver_sdk: send_firmware_rpc_into
    let (mut gpu, tok) = make_gpu_host_active();
    let mut rpc_buf = Vec::with_capacity(64);
    let _ = gpu
        .send_firmware_rpc_into(tok, RPC_OP_QUERY_CAPS, &[1, 2, 3, 4], 1_000, &mut rpc_buf)
        .unwrap();
    let (_, stats) = measure_allocs(|| {
        for i in 0..2_000u64 {
            let (seq, st) = gpu
                .send_firmware_rpc_into(
                    tok,
                    RPC_OP_QUERY_CAPS,
                    &[1, 2, 3, 4],
                    2_000 + i,
                    &mut rpc_buf,
                )
                .unwrap();
            black_box((seq, st, rpc_buf.len()));
        }
    });
    assert_eq!(
        stats,
        (0, 0, 0),
        "gpu_driver_sdk steady state allocated: {stats:?}"
    );

    // 4. flight_recorder: capture_into + encode_into + restore_two_bank_from_slices_into
    let policy = SafeModePolicy::default();
    let mut rec = FlightRecorder::new(1);
    for i in 0..32u64 {
        rec.record(i * 100, 0, FlightEventKind::BootMilestone, i as u32, i, 0);
    }
    let mut fl_ledger = BootHistoryLedger::new();
    let _ = fl_ledger.begin_boot(1_000, &[], policy).unwrap();
    let mut snap = FlightSnapshot::empty();
    snap.capture_into(1, policy, &fl_ledger, &rec);
    let mut enc_b0 = Vec::with_capacity(4096);
    snap.encode_into(&mut enc_b0).unwrap();
    let mut enc_b1 = Vec::with_capacity(4096);
    snap.capture_into(2, policy, &fl_ledger, &rec);
    snap.encode_into(&mut enc_b1).unwrap();
    let mut fl_restored = FlightSnapshot::empty();
    let _ = restore_two_bank_from_slices_into(Some(&enc_b0), Some(&enc_b1), &mut fl_restored);
    let (_, stats) = measure_allocs(|| {
        for i in 0..500u64 {
            snap.capture_into(2 + i, policy, &fl_ledger, &rec);
            snap.encode_into(&mut enc_b1).unwrap();
            let (b, c) =
                restore_two_bank_from_slices_into(Some(&enc_b0), Some(&enc_b1), &mut fl_restored);
            black_box((b, c, fl_restored.generation));
        }
    });
    assert_eq!(
        stats,
        (0, 0, 0),
        "flight_recorder steady state allocated: {stats:?}"
    );

    // 5. wgsl_pipeline: parse_compile_wgsl_http_input_into + validate_wgsl_request
    let json_body = r#"{"surface_id":7,"stage":"compute","entry":"main","sm":75,"policy":"standard","wgsl":"@compute @workgroup_size(1) fn main() {}"}"#;
    let mut parsed = ParsedWgslHttpInput {
        surface_id: 0,
        wgsl: String::with_capacity(128),
        stage: String::with_capacity(32),
        entry: String::with_capacity(32),
        sm: None,
        policy: ShaderCompilePolicy::Standard,
    };
    parse_compile_wgsl_http_input_into("", json_body, &mut parsed).unwrap();
    let (_, stats) = measure_allocs(|| {
        for _ in 0..2_000 {
            parse_compile_wgsl_http_input_into("", json_body, &mut parsed).unwrap();
            let req = validate_wgsl_request(
                WgslCompileRequest {
                    surface_id: parsed.surface_id,
                    source: &parsed.wgsl,
                    stage: &parsed.stage,
                    entry: &parsed.entry,
                    requested_sm: parsed.sm,
                    policy: parsed.policy,
                },
                Some(75),
            )
            .unwrap();
            black_box(req.wgsl_hash);
        }
    });
    assert_eq!(
        stats,
        (0, 0, 0),
        "wgsl_pipeline steady state allocated: {stats:?}"
    );

    // 6. builder: prepare_build_outputs_into (128 KiB log) + preflight_ram_writes_borrowed_into + application_failure_into
    let big_log = vec![b'X'; 128 * 1024];
    let files = vec![
        (String::from(".vm_log.txt"), big_log),
        (String::from(".vm_status.txt"), b"1\n".to_vec()),
        (String::from("out.txt"), b"payload".to_vec()),
    ];
    let mut prep = PreparedOutputs::default();
    prepare_build_outputs_into(&files, None, &mut prep);
    let mut pf_out = Vec::with_capacity(8);
    preflight_ram_writes_borrowed_into(
        &["/ram/a.txt", "/ram/b.txt"],
        &[("a.txt", "hello"), ("c.txt", "world")],
        &mut pf_out,
    )
    .unwrap();
    let mut fail_msg = String::with_capacity(128);
    assert!(application_failure_into("app", &files, &mut fail_msg));
    let (_, stats) = measure_allocs(|| {
        for _ in 0..1_000 {
            prepare_build_outputs_into(&files, None, &mut prep);
            preflight_ram_writes_borrowed_into(
                &["/ram/a.txt", "/ram/b.txt"],
                &[("a.txt", "hello"), ("c.txt", "world")],
                &mut pf_out,
            )
            .unwrap();
            let failed = application_failure_into("app", &files, &mut fail_msg);
            black_box((prep.artifact_lines.len(), pf_out.len(), failed));
        }
    });
    assert_eq!(
        stats,
        (0, 0, 0),
        "builder steady state allocated: {stats:?}"
    );

    // 7. dev_acceptance: write_status_json_into + host_nvenc write_scatter_gather_rows
    let report = run_acceptance_suite();
    let mut json_out = String::with_capacity(4096);
    write_status_json_into(Some(&report), 1, &mut json_out);
    let ranges = [0x1000u64..0x2000, 0x4000..0x5000];
    let pixels = vec![0x5Au8; 4096];
    let (_, stats) = measure_allocs(|| {
        for i in 0..1_000u64 {
            write_status_json_into(Some(&report), 1 + i, &mut json_out);
            let mut copied = 0usize;
            write_scatter_gather_rows(&ranges, 256, 16, 256, 256, &pixels, |_, s| {
                copied += s.len();
            })
            .unwrap();
            black_box((json_out.len(), copied));
        }
    });
    assert_eq!(
        stats,
        (0, 0, 0),
        "dev_acceptance + host_nvenc steady state allocated: {stats:?}"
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
        "ABAB {name:34} | base={b_ms:7.2} ms ({base_allocs:7} allocs) | opt={o_ms:7.2} ms ({opt_allocs:7} allocs) | {speedup:6.2}x"
    );
}

#[test]
fn paired_abab_microbenchmarks() {
    // 1. iommu_domain: heap Vec<u32> BDF reserve/release vs inline PciFunctionReservationTable
    run_abab(
        "iommu_bdf_reserve_release_16",
        3_000,
        || {
            let mut active: Vec<u32> = Vec::new();
            for dev in 0..16u32 {
                let k = dev << 8;
                if let Err(pos) = active.binary_search(&k) {
                    active.insert(pos, k);
                }
            }
            for dev in 0..16u32 {
                let k = dev << 8;
                if let Ok(pos) = active.binary_search(&k) {
                    active.remove(pos);
                }
            }
            black_box(active.len());
        },
        || {
            let mut tbl = PciFunctionReservationTable::new();
            for dev in 0..16u8 {
                tbl.try_reserve((0, dev, 0), false).unwrap();
            }
            for dev in 0..16u8 {
                tbl.release((0, dev, 0));
            }
            black_box(tbl.is_reserved((0, 0, 0)));
        },
    );

    // 2. host_nvenc: BTreeMap<u64, Range<u64>> vs sorted Vec<Range<u64>> overlap+insert+remove
    let mut flat_ranges: Vec<Range<u64>> = Vec::with_capacity(16);
    run_abab(
        "host_nvenc_pinned_ranges_8",
        4_000,
        || {
            let mut map: BTreeMap<u64, Range<u64>> = BTreeMap::new();
            for i in 0..8u64 {
                let r = (i * 0x10000)..(i * 0x10000 + 0x4000);
                let ov = map
                    .range(..r.end)
                    .next_back()
                    .is_some_and(|(_, e)| e.end > r.start);
                if !ov {
                    map.insert(r.start, r);
                }
            }
            for i in 0..8u64 {
                map.remove(&(i * 0x10000));
            }
            black_box(map.len());
        },
        || {
            for i in 0..8u64 {
                let r = (i * 0x10000)..(i * 0x10000 + 0x4000);
                let pos = flat_ranges.partition_point(|e| e.start < r.end);
                let ov = pos > 0 && flat_ranges[pos - 1].end > r.start;
                if !ov {
                    let ipos = flat_ranges.partition_point(|e| e.start < r.start);
                    flat_ranges.insert(ipos, r);
                }
            }
            for i in 0..8u64 {
                let start = i * 0x10000;
                if let Ok(pos) = flat_ranges.binary_search_by_key(&start, |r| r.start) {
                    flat_ranges.remove(pos);
                }
            }
            black_box(flat_ranges.len());
        },
    );

    // 3. dev_loop: restore_ledger_from (io + owned decode) vs restore_ledger_from_slices_into
    let mut ledger = DevLedger::new();
    ledger.set_generation(1);
    for i in 0..32u64 {
        let _ = ledger.record_receipt_id(NewReceipt {
            timestamp_ns: 1_000 + i,
            op: DevOp::TestRun,
            caller: DevCaller::User,
            ok: true,
            policy_denied: false,
            subject: "sim-sensor",
            input_sha256: None,
            artifact_sha256: Some([0x33; 32]),
            parent_receipt_id: None,
            detail: "ok",
        });
    }
    let b0 = ledger.encode().unwrap();
    ledger.set_generation(2);
    let b1 = ledger.encode().unwrap();
    let dev_io = TwoBankDevIo {
        b0: Some(b0.clone()),
        b1: Some(b1.clone()),
    };
    let mut dev_out = DevLedger::new();
    let _ = restore_ledger_from_slices_into(Some(&b0), Some(&b1), &mut dev_out);
    run_abab(
        "dev_loop_restore_slices_into",
        300,
        || {
            let r = restore_ledger_from(&dev_io);
            black_box(r.ledger.generation());
        },
        || {
            let (b, _) = restore_ledger_from_slices_into(Some(&b0), Some(&b1), &mut dev_out);
            black_box((b, dev_out.generation()));
        },
    );

    // 4. gpu_driver_sdk: send_firmware_rpc vs send_firmware_rpc_into
    let (mut gpu_a, tok_a) = make_gpu_host_active();
    let (mut gpu_b, tok_b) = make_gpu_host_active();
    let mut rpc_buf = Vec::with_capacity(64);
    let _ = gpu_b
        .send_firmware_rpc_into(tok_b, RPC_OP_QUERY_CAPS, &[1, 2, 3, 4], 1_000, &mut rpc_buf)
        .unwrap();
    run_abab(
        "gpu_sdk_firmware_rpc_into",
        5_000,
        || {
            let r = gpu_a
                .send_firmware_rpc(tok_a, RPC_OP_QUERY_CAPS, &[1, 2, 3, 4], 2_000)
                .unwrap();
            black_box(r.payload.len());
        },
        || {
            let (seq, _) = gpu_b
                .send_firmware_rpc_into(
                    tok_b,
                    RPC_OP_QUERY_CAPS,
                    &[1, 2, 3, 4],
                    2_000,
                    &mut rpc_buf,
                )
                .unwrap();
            black_box((seq, rpc_buf.len()));
        },
    );

    // 5. flight_recorder: restore_two_bank vs restore_two_bank_from_slices_into
    let policy = SafeModePolicy::default();
    let mut rec = FlightRecorder::new(1);
    for i in 0..64u64 {
        rec.record(i * 100, 0, FlightEventKind::BootMilestone, i as u32, i, 0);
    }
    let mut fl_ledger = BootHistoryLedger::new();
    let _ = fl_ledger.begin_boot(1_000, &[], policy).unwrap();
    let s1 = FlightSnapshot::capture(1, policy, &fl_ledger, &rec);
    let fl_b0 = s1.encode().unwrap();
    let s2 = FlightSnapshot::capture(2, policy, &fl_ledger, &rec);
    let fl_b1 = s2.encode().unwrap();
    let fl_io = TwoBankFlightIo {
        b0: Some(fl_b0.clone()),
        b1: Some(fl_b1.clone()),
    };
    let mut fl_out = FlightSnapshot::empty();
    let _ = restore_two_bank_from_slices_into(Some(&fl_b0), Some(&fl_b1), &mut fl_out);
    run_abab(
        "flight_restore_two_bank_slices",
        1_000,
        || {
            let r = restore_two_bank(&fl_io);
            black_box(r.active_bank);
        },
        || {
            let (b, _) = restore_two_bank_from_slices_into(Some(&fl_b0), Some(&fl_b1), &mut fl_out);
            black_box((b, fl_out.generation));
        },
    );

    // 6. wgsl_pipeline: parse_compile_wgsl_http_input vs parse_compile_wgsl_http_input_into
    let json_body = r#"{"surface_id":7,"stage":"compute","entry":"main","sm":75,"policy":"standard","wgsl":"@compute @workgroup_size(1) fn main() {}"}"#;
    let mut parsed = ParsedWgslHttpInput {
        surface_id: 0,
        wgsl: String::with_capacity(128),
        stage: String::with_capacity(32),
        entry: String::with_capacity(32),
        sm: None,
        policy: ShaderCompilePolicy::Standard,
    };
    parse_compile_wgsl_http_input_into("", json_body, &mut parsed).unwrap();
    run_abab(
        "wgsl_parse_http_input_into",
        3_000,
        || {
            let r = parse_compile_wgsl_http_input("", json_body).unwrap();
            black_box(r.wgsl.len());
        },
        || {
            parse_compile_wgsl_http_input_into("", json_body, &mut parsed).unwrap();
            black_box(parsed.wgsl.len());
        },
    );

    // 7. builder: prepare_build_outputs (128 KiB log) vs prepare_build_outputs_into
    let big_log = vec![b'L'; 128 * 1024];
    let files = vec![
        (String::from(".vm_log.txt"), big_log),
        (String::from(".vm_status.txt"), b"0\n".to_vec()),
        (String::from("note.txt"), b"hello".to_vec()),
    ];
    let mut prep = PreparedOutputs::default();
    prepare_build_outputs_into(&files, None, &mut prep);
    run_abab(
        "builder_prepare_128k_log_into",
        1_500,
        || {
            let p = prepare_build_outputs(&files, None);
            black_box(p.artifact_lines.len());
        },
        || {
            prepare_build_outputs_into(&files, None, &mut prep);
            black_box(prep.artifact_lines.len());
        },
    );

    // 8. builder: preflight_ram_writes (owned inputs+out) vs preflight_ram_writes_borrowed_into
    let mut pf_out = Vec::with_capacity(8);
    preflight_ram_writes_borrowed_into(
        &["/ram/a.txt", "/ram/b.txt"],
        &[("a.txt", "alpha"), ("c.txt", "gamma")],
        &mut pf_out,
    )
    .unwrap();
    run_abab(
        "builder_preflight_borrowed_into",
        3_000,
        || {
            let ex = vec![String::from("/ram/a.txt"), String::from("/ram/b.txt")];
            let wr = vec![
                (String::from("a.txt"), String::from("alpha")),
                (String::from("c.txt"), String::from("gamma")),
            ];
            let r = preflight_ram_writes(&ex, &wr).unwrap();
            black_box(r.len());
        },
        || {
            preflight_ram_writes_borrowed_into(
                &["/ram/a.txt", "/ram/b.txt"],
                &[("a.txt", "alpha"), ("c.txt", "gamma")],
                &mut pf_out,
            )
            .unwrap();
            black_box(pf_out.len());
        },
    );

    // 9. wgsl_pipeline: bind_session_shader vs bind_session_shader_into (reusable CRNP pack scratch)
    let vreq = validate_wgsl_request(
        WgslCompileRequest {
            surface_id: 7,
            source: "@compute @workgroup_size(1) fn main() {}",
            stage: "compute",
            entry: "main",
            requested_sm: Some(75),
            policy: ShaderCompilePolicy::Standard,
        },
        Some(75),
    )
    .unwrap();
    let crnv = make_sample_crnv(75);
    let mut reg_a: ShaderHandleRegistry<u32> = ShaderHandleRegistry::new(Some(75), 0x1234);
    let mut reg_b: ShaderHandleRegistry<u32> = ShaderHandleRegistry::new(Some(75), 0x1234);
    let mut pack_scratch = Vec::with_capacity(512);
    let _ = bind_session_shader_into(&mut reg_b, &vreq, None, &crnv, &mut pack_scratch, |b| {
        Ok(b.sm)
    })
    .unwrap();
    run_abab(
        "wgsl_bind_session_shader_into",
        1_500,
        || {
            let (b, _) = bind_session_shader(&mut reg_a, &vreq, None, &crnv, |b| Ok(b.sm)).unwrap();
            black_box(b.handle);
        },
        || {
            let (b, _) =
                bind_session_shader_into(&mut reg_b, &vreq, None, &crnv, &mut pack_scratch, |b| {
                    Ok(b.sm)
                })
                .unwrap();
            black_box(b.handle);
        },
    );

    // 10. dev_acceptance: run_acceptance_suite vs run_acceptance_suite_into (reusing report & strings)
    let mut acc_rep = run_acceptance_suite();
    run_abab(
        "dev_acceptance_suite_into",
        10,
        || {
            let r = run_acceptance_suite();
            black_box(r.passed);
        },
        || {
            run_acceptance_suite_into(&mut acc_rep);
            black_box(acc_rep.passed);
        },
    );

    // Sanity check for preflight_ram_writes_into
    let ex_s = vec![String::from("/ram/a.txt")];
    let wr_s = vec![(String::from("a.txt"), String::from("alpha"))];
    preflight_ram_writes_into(&ex_s, &wr_s, &mut pf_out).unwrap();
}
