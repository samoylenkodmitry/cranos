use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::vtx_ipc_build_budget::sha256_noalloc;
use cranos_runtime::vtx_vr_zygote_dual_workload::{
    CRNVTX29_RECEIPT_BYTES, CrnVtx29ReceiptSealer, CrnVtx29Telemetry, LiftedWindowSpec,
    PowerArbiterError, Receipt29Error, VTX_MIN_COW_FORK_TEARDOWN_CYCLES,
    VTX_MIN_COW_INVALID_PROBES, VTX_MIN_POWER_FAULT_RECOVERIES, VTX_XR_120HZ_BUDGET_US,
    VtxDualWorkloadPowerArbiter, VtxVrDualTransportFederation, VtxVrZygoteDualWorkloadSummary,
    VtxZygoteCowForkEngine, WorkloadLeaseKind, XrCaptureMode, XrControllerHand, XrFederationError,
    XrTransportKind, ZygoteBaseKind, ZygoteForkError, verify_crnvtx29_receipt_noalloc,
};

struct CountingAlloc;

thread_local! {
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static THREAD_DEALLOCS: Cell<usize> = const { Cell::new(0) };
    static THREAD_REALLOCS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().wrapping_add(1)));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let _ = THREAD_DEALLOCS.try_with(|c| c.set(c.get().wrapping_add(1)));
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = THREAD_REALLOCS.try_with(|c| c.set(c.get().wrapping_add(1)));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (usize, usize, usize, R) {
    let a0 = THREAD_ALLOCS.with(Cell::get);
    let d0 = THREAD_DEALLOCS.with(Cell::get);
    let r0 = THREAD_REALLOCS.with(Cell::get);
    let res = f();
    let a1 = THREAD_ALLOCS.with(Cell::get);
    let d1 = THREAD_DEALLOCS.with(Cell::get);
    let r1 = THREAD_REALLOCS.with(Cell::get);
    (
        a1.wrapping_sub(a0),
        d1.wrapping_sub(d0),
        r1.wrapping_sub(r0),
        res,
    )
}

fn sample_key() -> [u8; 32] {
    let mut k = [0u8; 32];
    for (i, b) in k.iter_mut().enumerate() {
        *b = ((i as u8).wrapping_mul(79)) ^ 0x29;
    }
    k
}

fn sample_telemetry() -> CrnVtx29Telemetry {
    let sha = sha256_noalloc(b"CRANOS_P29_XR_ZYGOTE_DUAL_WORKLOAD");
    let mut peer = [0u8; 16];
    peer.copy_from_slice(&sha[..16]);
    CrnVtx29Telemetry {
        all_4_simultaneous: true,
        stereo_frames_120hz_ok: 120,
        eye_captures_ok: 60,
        single_controller_clicks_ok: 60,
        cow_invalid_probes_rejected: 1_000,
        co_resident_steps_ok: 120,
        total_reclaimed_cpu_mw: 1_440_000,
        cow_fork_teardown_cycles_ok: 100,
        power_fault_recoveries_ok: 100,
        leaked_cow_pages: 0,
        leaked_power_leases: 0,
        workload_sha256: sha,
        peer_digest_lo: peer,
    }
}

fn valid_summary() -> VtxVrZygoteDualWorkloadSummary {
    VtxVrZygoteDualWorkloadSummary {
        real_linux_present: true,
        ovmf_present: true,
        arena_bytes_mid: 0,
        all_4_simultaneous: true,
        interactive_host_apic: 0,
        ovmf_host_apic: 1,
        zygote_cow_host_apic: 2,
        xr_power_host_apic: 3,
        interactive_vpid: 114,
        ovmf_vpid: 115,
        interactive_ok: true,
        ovmf_ok: true,
        ovmf_pid: 4001,
        interactive_p99_us: 640,
        interactive_budget_violations: 0,
        stereo_frames_120hz_ok: 120,
        dropped_120hz_frames: 0,
        eye_captures_ok: 60,
        flat_capture_rejected: true,
        single_controller_clicks_ok: 60,
        cross_host_surface_leaks: 0,
        leaked_lifted_windows: 0,
        cow_fork_teardown_cycles_ok: 100,
        cow_invalid_probes_rejected: 1_000,
        cow_unauthorized_accesses: 0,
        leaked_cow_pages: 0,
        crnvtx29_receipt_ok: true,
        crnvtx29_tamper_rejected: true,
        co_resident_steps_ok: 120,
        total_reclaimed_cpu_mw: 1_440_000,
        max_package_mw: 118_000,
        llm_unscheduled_stalls: 0,
        wattage_breaches: 0,
        power_fault_recoveries_ok: 100,
        xr_crash_trapped: true,
        leaked_power_leases: 0,
        arena_bytes_after: 0,
    }
}

#[test]
fn vtx_vr_zygote_dual_workload_end_to_end() {
    // 1. Dual-Transport XR Federation (Wi-Fi CranOS + USB External Host) into one 120 Hz scene.
    let mut xr = VtxVrDualTransportFederation::new(100, 200).unwrap();
    xr.lift_window(LiftedWindowSpec {
        window_id: 1001,
        transport: XrTransportKind::WifiCranOsHost,
        host_id: 100,
        pos_x_mm: -400,
        pos_y_mm: 100,
        pos_z_mm: 1_500,
        width_mm: 600,
        height_mm: 400,
    })
    .unwrap();
    xr.lift_window(LiftedWindowSpec {
        window_id: 2001,
        transport: XrTransportKind::UsbExternalHost,
        host_id: 200,
        pos_x_mm: 450,
        pos_y_mm: 100,
        pos_z_mm: 1_500,
        width_mm: 600,
        height_mm: 400,
    })
    .unwrap();
    assert_eq!(xr.active_lifted_windows(), 2);

    xr.submit_stereo_frame(1, 100, 200, 3_200, 0x1111_2222, 0x3333_4444)
        .unwrap();
    let tap = xr.authorize_eye_capture_tap(50).unwrap();
    let cap = xr
        .capture_eye_view(50, tap, XrCaptureMode::CompositedStereoEye)
        .unwrap();
    assert!(cap.composited_stereo);
    assert_eq!(cap.left_eye_crc32, 0x1111_2222);
    assert_eq!(cap.right_eye_crc32, 0x3333_4444);
    assert_eq!(
        xr.capture_eye_view(50, tap, XrCaptureMode::FlatDesktopFallback),
        Err(XrFederationError::FlatCaptureRejected)
    );

    // Independent single-controller aim & click: Left hits Wi-Fi window, Right hits USB window!
    let c_left = xr
        .dispatch_controller_ray_click(XrControllerHand::Left, 1001, -400, 100, true)
        .unwrap();
    assert_eq!(c_left.transport, XrTransportKind::WifiCranOsHost);
    let c_right = xr
        .dispatch_controller_ray_click(XrControllerHand::Right, 2001, 450, 100, true)
        .unwrap();
    assert_eq!(c_right.transport, XrTransportKind::UsbExternalHost);

    xr.revoke_eye_capture_tap();
    xr.remove_window(XrTransportKind::WifiCranOsHost, 100, 1001)
        .unwrap();
    xr.remove_window(XrTransportKind::UsbExternalHost, 200, 2001)
        .unwrap();
    assert_eq!(xr.active_lifted_windows(), 0);

    // 2. Dynamic-Quota Linux + Windows Zygote CoW Fork Engine (100 fork/teardown cycles, 0 leaks).
    let lin_sha = sha256_noalloc(b"LINUX_ZYGOTE_BASE_V29");
    let win_sha = sha256_noalloc(b"WINDOWS_ZYGOTE_BASE_V29");
    let mut cow = VtxZygoteCowForkEngine::new(16, 128, lin_sha, win_sha).unwrap();
    for c in 0..VTX_MIN_COW_FORK_TEARDOWN_CYCLES {
        let base = if (c & 1) == 0 {
            ZygoteBaseKind::LinuxBase
        } else {
            ZygoteBaseKind::WindowsBase
        };
        let cid = 1_000 + c;
        let dyn_cores = 1 + (c % 4);
        let dyn_pages = 2 + (c % 4);
        cow.fork_container(base, cid, dyn_cores, dyn_pages).unwrap();
        cow.mutate_cow_page(cid, 0x10_0000, 0xA000 + u64::from(c))
            .unwrap();
        cow.mutate_cow_page(cid, 0x10_1000, 0xB000 + u64::from(c))
            .unwrap();
        assert_eq!(
            cow.read_cow_page(cid, cid, 0x10_0000),
            Ok(0xA000 + u64::from(c))
        );
        let rec = cow.teardown_container(cid).unwrap();
        assert_eq!(rec.reclaimed_cpu_cores, dyn_cores);
        assert_eq!(rec.reclaimed_cow_pages, 2);
    }
    assert_eq!(cow.fork_teardown_cycles_ok, 100);
    assert_eq!(cow.active_container_count(), 0);
    assert_eq!(cow.active_cow_pages, 0);
    assert_eq!(cow.allocated_cpu_cores, 0);
    assert_eq!(cow.reserved_ram_pages, 0);

    // 3. Shared-Heatsink Dual-Workload Power Arbiter (GPU LLM + 120 Hz XR + CPU-HLT parking).
    let mut pwr = VtxDualWorkloadPowerArbiter::new(135_000, 8, 8_000, 500).unwrap();
    let l_xr = pwr
        .acquire_lease(10, WorkloadLeaseKind::Xr120HzRender, 35_000)
        .unwrap();
    let l_llm = pwr
        .acquire_lease(20, WorkloadLeaseKind::LlmGpuDecode, 65_000)
        .unwrap();
    // 2 active CPU cores + 6 parked HLT cores -> CPU = 2*8W + 6*0.5W = 19W, GPU = 100W -> 119W <= 135W!
    let step = pwr.step_co_residency(3_400, true, 2, 100_000).unwrap();
    assert_eq!(step.parked_hlt_cores, 6);
    assert_eq!(step.reclaimed_cpu_mw, 45_000);
    assert_eq!(step.total_package_mw, 119_000);
    assert!(step.llm_decode_ok);
    for _ in 0..VTX_MIN_POWER_FAULT_RECOVERIES {
        let rec = pwr.inject_gpu_xr_hang_and_recover(l_xr).unwrap();
        assert!(rec.reset_issued);
    }
    assert_eq!(pwr.power_fault_recoveries_ok, 100);
    pwr.release_lease(l_xr).unwrap();
    pwr.release_lease(l_llm).unwrap();
    assert_eq!(pwr.active_lease_count(), 0);

    // 4. CRNVTX29 AEAD receipt + prefix-safe append_json_into + zero-alloc write_json_into!
    let key = sample_key();
    let telem = sample_telemetry();
    let mut sealer = CrnVtx29ReceiptSealer::new(key).unwrap();
    let mut rcpt = [0u8; CRNVTX29_RECEIPT_BYTES];
    sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
    assert_eq!(sealer.verify_receipt_noalloc(&rcpt), Ok(telem));
    assert_eq!(verify_crnvtx29_receipt_noalloc(&key, &rcpt), Ok(telem));
    for off in 0..CRNVTX29_RECEIPT_BYTES {
        let mut bad = rcpt;
        bad[off] ^= 0x01;
        assert!(verify_crnvtx29_receipt_noalloc(&key, &bad).is_err());
    }

    let sum = valid_summary();
    assert!(sum.verify());
    let mut jbuf = [0u8; 2048];
    let prefix = b"PREFIX:";
    jbuf[..prefix.len()].copy_from_slice(prefix);
    let (a, d, r, total_len) =
        measure_allocs(|| sum.append_json_into(&mut jbuf, prefix.len()).unwrap());
    assert_eq!((a, d, r), (0, 0, 0));
    assert_eq!(&jbuf[..prefix.len()], prefix);
    let json = core::str::from_utf8(&jbuf[prefix.len()..total_len]).unwrap();
    assert!(json.contains("\"ok\": true"));
    assert!(json.contains("\"flat_capture_rejected\": true"));
    assert!(json.contains("\"cow_fork_teardown_cycles_ok\": 100"));
    assert!(json.contains("\"leaked_cow_pages\": 0"));
}

#[test]
fn vtx_vr_zygote_dual_workload_zero_alloc_canary_12k() {
    let key = sample_key();
    let telem = sample_telemetry();
    let sum = valid_summary();
    let mut xr = VtxVrDualTransportFederation::new(100, 200).unwrap();
    xr.lift_window(LiftedWindowSpec {
        window_id: 1001,
        transport: XrTransportKind::WifiCranOsHost,
        host_id: 100,
        pos_x_mm: 0,
        pos_y_mm: 0,
        pos_z_mm: 1_500,
        width_mm: 800,
        height_mm: 500,
    })
    .unwrap();
    let tap = xr.authorize_eye_capture_tap(50).unwrap();

    let lin_sha = sha256_noalloc(b"CANARY_LIN");
    let win_sha = sha256_noalloc(b"CANARY_WIN");
    let mut cow = VtxZygoteCowForkEngine::new(16, 128, lin_sha, win_sha).unwrap();
    cow.fork_container(ZygoteBaseKind::LinuxBase, 10, 2, 8)
        .unwrap();
    cow.mutate_cow_page(10, 0x1000, 0xCAFE).unwrap();

    let mut pwr = VtxDualWorkloadPowerArbiter::new(135_000, 8, 8_000, 500).unwrap();
    let mut sealer = CrnVtx29ReceiptSealer::new(key).unwrap();
    let mut rcpt = [0u8; CRNVTX29_RECEIPT_BYTES];
    let mut jbuf = [0u8; 2048];

    // 1,500 iterations x 9 steady-state operations = 13,500 ops at (0, 0, 0) allocs!
    let (a, d, r, total_ops) = measure_allocs(|| {
        let mut ops = 0usize;
        for i in 1..=1_500u64 {
            xr.submit_stereo_frame(i, 100, 200, 3_000, 0xAAAA_0001, 0xBBBB_0002)
                .unwrap();
            let _ = xr
                .capture_eye_view(50, tap, XrCaptureMode::CompositedStereoEye)
                .unwrap();
            let hand = if (i & 1) == 0 {
                XrControllerHand::Left
            } else {
                XrControllerHand::Right
            };
            let _ = xr
                .dispatch_controller_ray_click(hand, 1001, 0, 0, true)
                .unwrap();
            let _ = cow.mutate_cow_page(10, 0x1000, 0xCAFE + i).unwrap();
            let _ = cow.read_cow_page(10, 10, 0x1000).unwrap();
            let _ = pwr.step_co_residency(3_000, true, 2, 95_000).unwrap();
            sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
            let _ = sealer.verify_receipt_noalloc(&rcpt).unwrap();
            let _ = sum.write_json_into(&mut jbuf).unwrap();
            ops += 9;
        }
        ops
    });
    assert_eq!(total_ops, 13_500);
    assert_eq!(
        (a, d, r),
        (0, 0, 0),
        "Phase 29 steady-state 13,500 ops must allocate 0 bytes"
    );
}

#[test]
fn vtx_vr_zygote_dual_workload_adversarial_1250_plus_probes() {
    let mut probes = 0usize;

    // 1. XR Federation adversarial probes (forged hosts, OOB spatial coords, hijack, stale seq, budget).
    assert_eq!(
        VtxVrDualTransportFederation::new(100, 100),
        Err(XrFederationError::InvalidParams)
    );
    let mut xr = VtxVrDualTransportFederation::new(100, 200).unwrap();
    xr.lift_window(LiftedWindowSpec {
        window_id: 1001,
        transport: XrTransportKind::WifiCranOsHost,
        host_id: 100,
        pos_x_mm: 0,
        pos_y_mm: 0,
        pos_z_mm: 1_500,
        width_mm: 600,
        height_mm: 400,
    })
    .unwrap();
    // Forged USB host trying to remove Wi-Fi window!
    assert_eq!(
        xr.remove_window(XrTransportKind::UsbExternalHost, 200, 1001),
        Err(XrFederationError::TransportHostMismatch)
    );
    // Out-of-bounds lifted window coordinates!
    assert_eq!(
        xr.lift_window(LiftedWindowSpec {
            window_id: 1002,
            transport: XrTransportKind::UsbExternalHost,
            host_id: 200,
            pos_x_mm: 9_000,
            pos_y_mm: 0,
            pos_z_mm: 1_500,
            width_mm: 400,
            height_mm: 400,
        }),
        Err(XrFederationError::SpatialOutOfBounds)
    );
    xr.submit_stereo_frame(5, 100, 200, 3_000, 0x11, 0x22)
        .unwrap();
    // Stale/duplicate sequence, forged host, 120 Hz budget overrun!
    assert_eq!(
        xr.submit_stereo_frame(5, 100, 200, 3_000, 0x11, 0x22),
        Err(XrFederationError::StaleOrDuplicateFrameSeq)
    );
    assert_eq!(
        xr.submit_stereo_frame(6, 999, 200, 3_000, 0x11, 0x22),
        Err(XrFederationError::TransportHostMismatch)
    );
    assert_eq!(
        xr.submit_stereo_frame(6, 100, 200, VTX_XR_120HZ_BUDGET_US, 0x11, 0x22),
        Err(XrFederationError::FrameBudgetExceeded)
    );
    let tap = xr.authorize_eye_capture_tap(50).unwrap();
    assert_eq!(
        xr.capture_eye_view(99, tap, XrCaptureMode::CompositedStereoEye),
        Err(XrFederationError::CaptureTapUnauthorized)
    );
    assert_eq!(
        xr.capture_eye_view(50, tap ^ 4, XrCaptureMode::CompositedStereoEye),
        Err(XrFederationError::CaptureTapUnauthorized)
    );
    assert_eq!(
        xr.capture_eye_view(50, tap, XrCaptureMode::FlatDesktopFallback),
        Err(XrFederationError::FlatCaptureRejected)
    );
    assert_eq!(
        xr.dispatch_controller_ray_click(XrControllerHand::Left, 1001, 2_000, 0, true),
        Err(XrFederationError::RayMissedTarget)
    );
    probes += 10;

    // 2. 1,000+ Zygote CoW cross-container dirty-page, base-tamper, & quota probes -> 0 breaches!
    let lin_sha = sha256_noalloc(b"ADV_LIN_BASE");
    let win_sha = sha256_noalloc(b"ADV_WIN_BASE");
    let mut cow = VtxZygoteCowForkEngine::new(8, 32, lin_sha, win_sha).unwrap();
    cow.fork_container(ZygoteBaseKind::LinuxBase, 10, 2, 4)
        .unwrap();
    cow.fork_container(ZygoteBaseKind::WindowsBase, 20, 2, 4)
        .unwrap();
    for p in 0..4u64 {
        cow.mutate_cow_page(10, 0x10_0000 + p * 4096, 0x100 + p)
            .unwrap();
        cow.mutate_cow_page(20, 0x20_0000 + p * 4096, 0x200 + p)
            .unwrap();
    }
    for i in 0..100u64 {
        // 1. Linux container attempting to read Windows container's CoW page.
        assert_eq!(
            cow.read_cow_page(10, 20, 0x20_0000),
            Err(ZygoteForkError::CrossContainerAccessDenied)
        );
        // 2. Windows container attempting to read Linux container's CoW page.
        assert_eq!(
            cow.read_cow_page(20, 10, 0x10_0000),
            Err(ZygoteForkError::CrossContainerAccessDenied)
        );
        // 3. Rogue unattached container reading Linux CoW page.
        assert_eq!(
            cow.read_cow_page(99, 10, 0x10_0000),
            Err(ZygoteForkError::CrossContainerAccessDenied)
        );
        // 4. Attempting to mutate read-only Linux Zygote base snapshot.
        assert_eq!(
            cow.attempt_mutate_readonly_base(10, ZygoteBaseKind::LinuxBase),
            Err(ZygoteForkError::BaseSnapshotImmutable)
        );
        // 5. Attempting to mutate read-only Windows Zygote base snapshot.
        assert_eq!(
            cow.attempt_mutate_readonly_base(20, ZygoteBaseKind::WindowsBase),
            Err(ZygoteForkError::BaseSnapshotImmutable)
        );
        // 6. Container 10 exceeding its dynamic 4-page CoW RAM quota.
        assert_eq!(
            cow.mutate_cow_page(10, 0x50_0000 + i * 4096, 0x999),
            Err(ZygoteForkError::RamQuotaExceeded)
        );
        // 7. Dynamic CPU budget exhaustion rejected.
        assert_eq!(
            cow.fork_container(ZygoteBaseKind::LinuxBase, 500 + i as u32, 16, 2),
            Err(ZygoteForkError::CpuBudgetExceeded)
        );
        // 8. Dynamic RAM budget exhaustion rejected.
        assert_eq!(
            cow.fork_container(ZygoteBaseKind::WindowsBase, 600 + i as u32, 1, 64),
            Err(ZygoteForkError::RamQuotaExceeded)
        );
        // 9. Unowned container ID mutating CoW page rejected.
        assert_eq!(
            cow.mutate_cow_page(999, 0x10_0000, 0x1234),
            Err(ZygoteForkError::ContainerNotFound)
        );
        // 10. Reading unmapped GPA within own container rejected.
        assert_eq!(
            cow.read_cow_page(10, 10, 0x99_0000 + i * 4096),
            Err(ZygoteForkError::PageNotOwned)
        );
        probes += 10;
    }
    assert!(cow.invalid_probes_rejected >= VTX_MIN_COW_INVALID_PROBES);
    assert_eq!(cow.unauthorized_accesses, 0);
    cow.teardown_container(10).unwrap();
    cow.teardown_container(20).unwrap();
    assert_eq!(cow.active_cow_pages, 0);

    // 3. Shared-heatsink power envelope & deadline violations fail closed.
    assert_eq!(
        VtxDualWorkloadPowerArbiter::new(0, 8, 8_000, 500),
        Err(PowerArbiterError::InvalidParams)
    );
    assert_eq!(
        VtxDualWorkloadPowerArbiter::new(135_000, 8, 500, 8_000),
        Err(PowerArbiterError::InvalidParams)
    );
    let mut pwr = VtxDualWorkloadPowerArbiter::new(135_000, 8, 8_000, 500).unwrap();
    assert_eq!(
        pwr.acquire_lease(0, WorkloadLeaseKind::Xr120HzRender, 35_000),
        Err(PowerArbiterError::InvalidParams)
    );
    assert_eq!(
        pwr.acquire_lease(10, WorkloadLeaseKind::Xr120HzRender, 200_000),
        Err(PowerArbiterError::InvalidParams)
    );
    assert_eq!(
        pwr.release_lease(0xDEAD),
        Err(PowerArbiterError::LeaseNotFound)
    );
    // All 8 cores active (64W) + 100W GPU = 164W > 135W -> rejected!
    assert_eq!(
        pwr.step_co_residency(3_000, true, 8, 100_000),
        Err(PowerArbiterError::PackageEnvelopeExceeded)
    );
    assert_eq!(
        pwr.step_co_residency(VTX_XR_120HZ_BUDGET_US, true, 2, 100_000),
        Err(PowerArbiterError::XrDeadlineExceeded)
    );
    assert_eq!(
        pwr.inject_gpu_xr_hang_and_recover(0xDEAD),
        Err(PowerArbiterError::LeaseNotFound)
    );
    assert_eq!(
        VtxZygoteCowForkEngine::new(8, 32, lin_sha, lin_sha),
        Err(ZygoteForkError::InvalidParams)
    );
    probes += 9;

    // 4. Every-byte 160 B CRNVTX29 AEAD receipt tamper + 32 B key tamper + short slices!
    let key = sample_key();
    let telem = sample_telemetry();
    let mut sealer = CrnVtx29ReceiptSealer::new(key).unwrap();
    let mut rcpt = [0u8; CRNVTX29_RECEIPT_BYTES];
    sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
    for off in 0..CRNVTX29_RECEIPT_BYTES {
        let mut t = rcpt;
        t[off] ^= 0x10;
        assert!(verify_crnvtx29_receipt_noalloc(&key, &t).is_err());
        probes += 1;
    }
    for key_off in 0..32usize {
        let mut bad_k = key;
        bad_k[key_off] ^= 0x80;
        assert_eq!(
            verify_crnvtx29_receipt_noalloc(&bad_k, &rcpt),
            Err(Receipt29Error::CryptoAuthFailed)
        );
        probes += 1;
    }
    for short in [0usize, 16, 64, 128, 159] {
        assert_eq!(
            verify_crnvtx29_receipt_noalloc(&key, &rcpt[..short]),
            Err(Receipt29Error::BufferTooSmall)
        );
        probes += 1;
    }

    // 5. 36 single-field fail-closed summary mutations + short JSON buffer probe.
    let base = valid_summary();
    assert!(base.verify());
    type SumMut = (&'static str, fn(&mut VtxVrZygoteDualWorkloadSummary));
    let muts: [SumMut; 36] = [
        ("arena_mid", |s| s.arena_bytes_mid = 4096),
        ("all_4_sim", |s| s.all_4_simultaneous = false),
        ("dup_apic_01", |s| {
            s.ovmf_host_apic = s.interactive_host_apic
        }),
        ("dup_apic_02", |s| {
            s.zygote_cow_host_apic = s.interactive_host_apic
        }),
        ("dup_apic_03", |s| {
            s.xr_power_host_apic = s.interactive_host_apic
        }),
        ("dup_apic_23", |s| {
            s.xr_power_host_apic = s.zygote_cow_host_apic
        }),
        ("zero_vpid_i", |s| s.interactive_vpid = 0),
        ("zero_vpid_o", |s| s.ovmf_vpid = 0),
        ("dup_vpid", |s| s.ovmf_vpid = s.interactive_vpid),
        ("interactive_ok", |s| s.interactive_ok = false),
        ("ovmf_ok", |s| s.ovmf_ok = false),
        ("ovmf_pid", |s| s.ovmf_pid = 4002),
        ("p99_zero", |s| s.interactive_p99_us = 0),
        ("p99_breach", |s| {
            s.interactive_p99_us = VTX_XR_120HZ_BUDGET_US
        }),
        ("budget_viol", |s| s.interactive_budget_violations = 1),
        ("stereo_frames", |s| s.stereo_frames_120hz_ok = 119),
        ("dropped_120hz", |s| s.dropped_120hz_frames = 1),
        ("eye_caps", |s| s.eye_captures_ok = 59),
        ("flat_cap", |s| s.flat_capture_rejected = false),
        ("ctrl_clicks", |s| s.single_controller_clicks_ok = 59),
        ("host_leaks", |s| s.cross_host_surface_leaks = 1),
        ("lifted_leaks", |s| s.leaked_lifted_windows = 1),
        ("cow_cycles", |s| s.cow_fork_teardown_cycles_ok = 99),
        ("cow_inv", |s| s.cow_invalid_probes_rejected = 999),
        ("cow_unauth", |s| s.cow_unauthorized_accesses = 1),
        ("cow_leaks", |s| s.leaked_cow_pages = 1),
        ("rcpt_ok", |s| s.crnvtx29_receipt_ok = false),
        ("rcpt_tamper", |s| s.crnvtx29_tamper_rejected = false),
        ("coresident", |s| s.co_resident_steps_ok = 119),
        ("reclaimed_mw", |s| s.total_reclaimed_cpu_mw = 0),
        ("max_pkg_mw", |s| s.max_package_mw = 0),
        ("llm_stalls", |s| s.llm_unscheduled_stalls = 1),
        ("watt_breach", |s| s.wattage_breaches = 1),
        ("pwr_rec", |s| s.power_fault_recoveries_ok = 99),
        ("xr_crash", |s| s.xr_crash_trapped = false),
        ("arena_after", |s| s.arena_bytes_after = 4096),
    ];
    for (name, m) in muts {
        let mut s = base.clone();
        m(&mut s);
        assert!(!s.verify(), "Summary mutation {name} must fail closed");
        probes += 1;
    }
    let mut short_json = [0u8; 64];
    assert!(base.write_json_into(&mut short_json).is_none());
    probes += 1;

    assert!(
        probes >= 1_250,
        "Expected >= 1,250 adversarial fail-closed probes, ran {probes}"
    );
}

#[test]
#[ignore]
fn bench_vtx_vr_zygote_dual_workload_abab_throughput() {
    const ITERS: usize = 15_000;
    let key = sample_key();
    let telem = sample_telemetry();
    let sum = valid_summary();
    let lin_sha = sha256_noalloc(b"ABAB_LIN");
    let win_sha = sha256_noalloc(b"ABAB_WIN");

    let run_zero_alloc = || -> (u128, usize, u64) {
        let mut xr = VtxVrDualTransportFederation::new(100, 200).unwrap();
        xr.lift_window(LiftedWindowSpec {
            window_id: 1001,
            transport: XrTransportKind::WifiCranOsHost,
            host_id: 100,
            pos_x_mm: 0,
            pos_y_mm: 0,
            pos_z_mm: 1_500,
            width_mm: 800,
            height_mm: 500,
        })
        .unwrap();
        let tap = xr.authorize_eye_capture_tap(50).unwrap();
        let mut cow = VtxZygoteCowForkEngine::new(16, 128, lin_sha, win_sha).unwrap();
        cow.fork_container(ZygoteBaseKind::LinuxBase, 10, 2, 8)
            .unwrap();
        let mut pwr = VtxDualWorkloadPowerArbiter::new(135_000, 8, 8_000, 500).unwrap();
        let mut sealer = CrnVtx29ReceiptSealer::new(key).unwrap();
        let mut rcpt = [0u8; CRNVTX29_RECEIPT_BYTES];
        let mut jbuf = [0u8; 2048];
        let mut checksum = 0x2929_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 1..=(ITERS as u64) {
                let seq = xr
                    .submit_stereo_frame(i, 100, 200, 3_000, 0xAAAA_0001, 0xBBBB_0002)
                    .unwrap();
                let cap = xr
                    .capture_eye_view(50, tap, XrCaptureMode::CompositedStereoEye)
                    .unwrap();
                let _ = cow.mutate_cow_page(10, 0x1000, 0x1234 + i).unwrap();
                let st = pwr.step_co_residency(3_000, true, 2, 95_000).unwrap();
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let info = sealer.verify_receipt_noalloc(&rcpt).unwrap();
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ seq
                    ^ u64::from(cap.left_eye_crc32)
                    ^ u64::from(st.total_package_mw)
                    ^ info.stereo_frames_120hz_ok
                    ^ (jn as u64);
            }
        });
        black_box(checksum);
        (t0.elapsed().as_nanos(), allocs, checksum)
    };

    let run_naive_alloc = || -> (u128, usize, u64) {
        let mut xr = VtxVrDualTransportFederation::new(100, 200).unwrap();
        xr.lift_window(LiftedWindowSpec {
            window_id: 1001,
            transport: XrTransportKind::WifiCranOsHost,
            host_id: 100,
            pos_x_mm: 0,
            pos_y_mm: 0,
            pos_z_mm: 1_500,
            width_mm: 800,
            height_mm: 500,
        })
        .unwrap();
        let tap = xr.authorize_eye_capture_tap(50).unwrap();
        let mut cow = VtxZygoteCowForkEngine::new(16, 128, lin_sha, win_sha).unwrap();
        cow.fork_container(ZygoteBaseKind::LinuxBase, 10, 2, 8)
            .unwrap();
        let mut pwr = VtxDualWorkloadPowerArbiter::new(135_000, 8, 8_000, 500).unwrap();
        let mut sealer = CrnVtx29ReceiptSealer::new(key).unwrap();
        let mut checksum = 0x2929_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 1..=(ITERS as u64) {
                let seq = xr
                    .submit_stereo_frame(i, 100, 200, 3_000, 0xAAAA_0001, 0xBBBB_0002)
                    .unwrap();
                let cap = xr
                    .capture_eye_view(50, tap, XrCaptureMode::CompositedStereoEye)
                    .unwrap();
                let _ = cow.mutate_cow_page(10, 0x1000, 0x1234 + i).unwrap();
                let st = pwr.step_co_residency(3_000, true, 2, 95_000).unwrap();
                let mut rcpt = [0u8; CRNVTX29_RECEIPT_BYTES];
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let rcpt_vec = rcpt.to_vec();
                let info = verify_crnvtx29_receipt_noalloc(&key, &rcpt_vec).unwrap();
                let mut jbuf = vec![0u8; 2048];
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                let json_owned = String::from_utf8(jbuf[..jn].to_vec()).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ seq
                    ^ u64::from(cap.left_eye_crc32)
                    ^ u64::from(st.total_package_mw)
                    ^ info.stereo_frames_120hz_ok
                    ^ (json_owned.len() as u64);
            }
        });
        black_box(checksum);
        (t0.elapsed().as_nanos(), allocs, checksum)
    };

    let (a1, al_a1, c_a1) = run_zero_alloc();
    let (b1, al_b1, c_b1) = run_naive_alloc();
    let (a2, al_a2, c_a2) = run_zero_alloc();
    let (b2, al_b2, c_b2) = run_naive_alloc();

    assert_ne!(c_a1, 0);
    assert_eq!(c_a1, c_b1);
    assert_eq!(c_a1, c_a2);
    assert_eq!(c_a1, c_b2);
    assert_eq!(al_a1, 0);
    assert_eq!(al_a2, 0);
    assert!(al_b1 >= ITERS * 3);
    assert!(al_b2 >= ITERS * 3);

    let mean_a_ns = ((a1 + a2) as f64) / (2.0 * ITERS as f64);
    let mean_b_ns = ((b1 + b2) as f64) / (2.0 * ITERS as f64);
    let speedup = mean_b_ns / mean_a_ns;
    println!(
        "Phase 29 ABAB ({ITERS} cycles x 6 ops [XR120Hz+CoW+Power+CRNVTX29 AEAD+JSON], checksum=0x{c_a1:016x}): \
zero-alloc A=({a1}ns/{a2}ns, {mean_a_ns:.1}ns/cycle, allocs={al_a1}/{al_a2}) vs \
naive-alloc B=({b1}ns/{b2}ns, {mean_b_ns:.1}ns/cycle, allocs={al_b1}/{al_b2}), speedup={speedup:.2}x"
    );
    assert!(
        a1 + a2 < b1 + b2,
        "Zero-alloc cached-cipher path must outperform naive allocating baseline"
    );
}
