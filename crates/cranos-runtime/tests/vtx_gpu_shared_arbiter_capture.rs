use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::vtx_gpu_shared_arbiter_capture::{
    CRNVTX27_RECEIPT_BYTES, CaptureError, CaptureGrantSpec, CaptureScope, CrnVtx27ReceiptSealer,
    CrnVtx27Telemetry, GpuArbiterError, GpuClientConfig, GpuClientState, GpuPriorityClass,
    GpuSubmitOutcome, Receipt27Error, ThermalError, VTX_GPU_MAX_CLIENTS,
    VTX_MIN_GPU_FAULT_RECOVERIES, VTX_MIN_INVALID_CAPTURE_PROBES, VTX_THERMAL_FULL_WORK_SHARE_BPS,
    VTX_THERMAL_MAX_SAFE_C_TENTHS, VtxCapabilityCaptureRing, VtxDualSensorThermalGovernor,
    VtxGpuArbiterCaptureSummary, VtxSharedGpuArbiter, verify_crnvtx27_receipt_noalloc,
};
use cranos_runtime::vtx_ipc_build_budget::{VTX_INTERACTIVE_FRAME_BUDGET_US, sha256_noalloc};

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
        *b = ((i as u8).wrapping_mul(67)) ^ 0x27;
    }
    k
}

fn sample_telemetry() -> CrnVtx27Telemetry {
    let sha = sha256_noalloc(b"CRANOS_P27_SHARED_GPU_WORKLOAD");
    let mut peer = [0u8; 16];
    peer.copy_from_slice(&sha[..16]);
    CrnVtx27Telemetry {
        all_4_simultaneous: true,
        active_pacing_verified: true,
        max_calibrated_c_tenths: 865,
        min_work_share_bps: 3_134,
        max_work_share_bps: VTX_THERMAL_FULL_WORK_SHARE_BPS,
        display_frames_ok: 120,
        vr_frames_ok: 180,
        llm_quanta_ok: 120,
        valid_captures_ok: 360,
        invalid_probes_rejected: 1_000,
        gpu_fault_recoveries_ok: 100,
        thermal_pauses_ge_1s: 0,
        leaked_vram_handles: 0,
        workload_sha256: sha,
        peer_digest_lo: peer,
    }
}

fn valid_summary() -> VtxGpuArbiterCaptureSummary {
    VtxGpuArbiterCaptureSummary {
        real_linux_present: true,
        ovmf_present: true,
        arena_bytes_mid: 0,
        all_4_simultaneous: true,
        interactive_host_apic: 0,
        ovmf_host_apic: 1,
        thermal_llm_host_apic: 2,
        capture_fault_host_apic: 3,
        interactive_vpid: 101,
        ovmf_vpid: 102,
        interactive_ok: true,
        ovmf_ok: true,
        ovmf_pid: 4001,
        interactive_p99_us: 780,
        interactive_budget_violations: 0,
        display_frames_ok: 120,
        vr_frames_ok: 180,
        llm_quanta_ok: 120,
        llm_preemptions: 30,
        thermal_pauses_ge_1s: 0,
        max_calibrated_c_tenths: 865,
        min_work_share_bps: 3_134,
        max_work_share_bps: VTX_THERMAL_FULL_WORK_SHARE_BPS,
        active_pacing_verified: true,
        thermal_invalid_rejected: 6,
        crnvtx27_receipt_ok: true,
        crnvtx27_tamper_rejected: true,
        valid_captures_ok: 360,
        invalid_probes_rejected: 1_000,
        unauthorized_accesses: 0,
        gpu_fault_recoveries_ok: 100,
        gpu_crash_trapped: true,
        leaked_vram_handles: 0,
        leaked_capture_grants: 0,
        arena_bytes_after: 0,
    }
}

#[test]
fn vtx_shared_gpu_arbiter_thermal_capture_end_to_end() {
    // 1. Shared-GPU Time-Sliced Arbiter across VrFrame, InteractiveDisplay, and LlmCompute.
    let mut gpu = VtxSharedGpuArbiter::new(512 * 1024 * 1024).unwrap();
    let clients = [
        GpuClientConfig {
            client_id: 1,
            priority: GpuPriorityClass::InteractiveDisplay,
            vram_quota_bytes: 128 * 1024 * 1024,
            cmd_ring_capacity: 64 * 1024,
            watchdog_budget_us: 16_000,
        },
        GpuClientConfig {
            client_id: 2,
            priority: GpuPriorityClass::VrFrame,
            vram_quota_bytes: 128 * 1024 * 1024,
            cmd_ring_capacity: 64 * 1024,
            watchdog_budget_us: 8_000,
        },
        GpuClientConfig {
            client_id: 3,
            priority: GpuPriorityClass::LlmCompute,
            vram_quota_bytes: 256 * 1024 * 1024,
            cmd_ring_capacity: 128 * 1024,
            watchdog_budget_us: 10_000,
        },
    ];
    for cfg in clients {
        gpu.register_client(cfg).unwrap();
    }
    let h_disp = gpu.alloc_vram(1, 4 * 1024 * 1024).unwrap();
    let h_vr = gpu.alloc_vram(2, 8 * 1024 * 1024).unwrap();
    let _h_llm = gpu.alloc_vram(3, 16 * 1024 * 1024).unwrap();
    assert_eq!(gpu.active_vram_handles, 3);

    // Display & VR execute immediately; LLM executes when headroom exists and yields when tight!
    assert_eq!(
        gpu.submit_work(1, 4096, 1200, 12_000, 8_000),
        Ok(GpuSubmitOutcome::Executed)
    );
    assert_eq!(
        gpu.submit_work(2, 4096, 1500, 12_000, 6_000),
        Ok(GpuSubmitOutcome::Executed)
    );
    assert_eq!(
        gpu.submit_work(3, 8192, 2000, 12_000, 6_000),
        Ok(GpuSubmitOutcome::Executed)
    );
    assert_eq!(
        gpu.submit_work(3, 8192, 2000, 12_000, 1_500),
        Ok(GpuSubmitOutcome::PreemptedForInteractive)
    );
    assert_eq!(
        gpu.submit_work(3, 8192, 2000, 3_000, 8_000),
        Ok(GpuSubmitOutcome::PreemptedForInteractive)
    );
    assert_eq!(gpu.llm_preemptions, 2);

    // 100 deterministic hang -> preempt/reset -> VRAM reclaim -> restart recoveries with 0 leaks!
    for _ in 0..VTX_MIN_GPU_FAULT_RECOVERIES {
        let _tmp_h = gpu.alloc_vram(3, 2 * 1024 * 1024).unwrap();
        assert_eq!(
            gpu.submit_work(3, 4096, 10_000, 12_000, 8_000),
            Err(GpuArbiterError::WatchdogTimeout)
        );
        assert_eq!(gpu.client_state(3).unwrap().0, GpuClientState::Hung);
        let rec = gpu.recover_hung_client(3).unwrap();
        assert!(rec.preempt_reset_issued);
        assert!(rec.reclaimed_handles >= 1);
        assert_eq!(gpu.client_state(3).unwrap().0, GpuClientState::Active);
    }
    assert_eq!(gpu.fault_recoveries_ok, 100);
    gpu.free_vram(1, h_disp).unwrap();
    gpu.free_vram(2, h_vr).unwrap();
    for cfg in clients {
        gpu.detach_client(cfg.client_id).unwrap();
    }
    assert_eq!(gpu.active_client_count(), 0);
    assert_eq!(gpu.active_vram_handles, 0);
    assert_eq!(gpu.total_vram_allocated_bytes, 0);

    // 2. Calibrated Dual-Sensor Thermal Governor (cool full-speed -> hot micro-rest, 0 >=1s pauses).
    let mut gov = VtxDualSensorThermalGovernor::new(30).unwrap();
    let d_cool = gov.update(100, 620, Some(650)).unwrap();
    assert_eq!(d_cool.work_share_bps, VTX_THERMAL_FULL_WORK_SHARE_BPS);
    assert!(!d_cool.active_pacing);
    assert_eq!(d_cool.micro_rest_us, 0);

    let d_warm = gov.update(150, 790, None).unwrap();
    assert!(d_warm.active_pacing);
    assert!(d_warm.work_share_bps < VTX_THERMAL_FULL_WORK_SHARE_BPS);
    assert!(d_warm.micro_rest_us > 0 && d_warm.micro_rest_us < 20_000);

    let d_hot = gov.update(200, 840, Some(870)).unwrap();
    assert!(d_hot.calibrated_c_tenths <= VTX_THERMAL_MAX_SAFE_C_TENTHS);
    assert!(d_hot.work_share_bps < d_warm.work_share_bps);
    assert!(gov.pacing_contract_verified());
    assert_eq!(gov.pauses_ge_1s, 0);

    // 3. Capability Capture Ring across all 3 scopes + revocation.
    let mut cap = VtxCapabilityCaptureRing::new();
    let t_desk = cap
        .issue_grant(CaptureGrantSpec {
            holder_container: 10,
            owner_container: 1,
            scope: CaptureScope::DesktopSurface,
            generation: 1,
            vram_base: 0x4000_0000,
            vram_size: 0x40_0000,
        })
        .unwrap();
    let t_win = cap
        .issue_grant(CaptureGrantSpec {
            holder_container: 20,
            owner_container: 1,
            scope: CaptureScope::SingleWindow(42),
            generation: 2,
            vram_base: 0x4100_0000,
            vram_size: 0x10_0000,
        })
        .unwrap();
    let t_vr = cap
        .issue_grant(CaptureGrantSpec {
            holder_container: 30,
            owner_container: 2,
            scope: CaptureScope::VrEyeBuffer,
            generation: 3,
            vram_base: 0x4200_0000,
            vram_size: 0x20_0000,
        })
        .unwrap();
    cap.capture_frame(
        10,
        t_desk,
        CaptureScope::DesktopSurface,
        0x4000_0000,
        4096,
        1,
    )
    .unwrap();
    cap.capture_frame(
        20,
        t_win,
        CaptureScope::SingleWindow(42),
        0x4100_0000,
        4096,
        2,
    )
    .unwrap();
    cap.capture_frame(30, t_vr, CaptureScope::VrEyeBuffer, 0x4200_0000, 4096, 3)
        .unwrap();
    cap.revoke_grant(t_desk).unwrap();
    cap.revoke_grant(t_win).unwrap();
    cap.revoke_grant(t_vr).unwrap();
    assert_eq!(cap.active_grant_count(), 0);

    // 4. CRNVTX27 AEAD Receipt round-trip + every-byte 160 B tamper check + zero-alloc JSON.
    let key = sample_key();
    let telem = sample_telemetry();
    let mut sealer = CrnVtx27ReceiptSealer::new(key).unwrap();
    let mut rcpt = [0u8; CRNVTX27_RECEIPT_BYTES];
    sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
    let cached = sealer.verify_receipt_noalloc(&rcpt).unwrap();
    let cold = verify_crnvtx27_receipt_noalloc(&key, &rcpt).unwrap();
    assert_eq!(cached, telem);
    assert_eq!(cold, telem);
    for off in 0..CRNVTX27_RECEIPT_BYTES {
        let mut t = rcpt;
        t[off] ^= 0x01;
        assert!(verify_crnvtx27_receipt_noalloc(&key, &t).is_err());
    }

    let sum = valid_summary();
    assert!(sum.verify());
    let mut jbuf = [0u8; 2048];
    let (a, d, r, jn) = measure_allocs(|| sum.write_json_into(&mut jbuf).unwrap());
    assert_eq!((a, d, r), (0, 0, 0));
    let json = core::str::from_utf8(&jbuf[..jn]).unwrap();
    assert!(json.contains("\"ok\": true"));
    assert!(json.contains("\"thermal_pauses_ge_1s\": 0"));
    assert!(json.contains("\"invalid_probes_rejected\": 1000"));
    assert!(json.contains("\"gpu_fault_recoveries_ok\": 100"));
    assert!(json.contains("\"leaked_vram_handles\": 0"));
}

#[test]
fn vtx_gpu_arbiter_thermal_capture_zero_alloc_canary_12k() {
    let key = sample_key();
    let telem = sample_telemetry();
    let sum = valid_summary();
    let mut gpu = VtxSharedGpuArbiter::new(512 * 1024 * 1024).unwrap();
    gpu.register_client(GpuClientConfig {
        client_id: 1,
        priority: GpuPriorityClass::InteractiveDisplay,
        vram_quota_bytes: 128 * 1024 * 1024,
        cmd_ring_capacity: 64 * 1024,
        watchdog_budget_us: 16_000,
    })
    .unwrap();
    gpu.register_client(GpuClientConfig {
        client_id: 3,
        priority: GpuPriorityClass::LlmCompute,
        vram_quota_bytes: 256 * 1024 * 1024,
        cmd_ring_capacity: 128 * 1024,
        watchdog_budget_us: 10_000,
    })
    .unwrap();
    let mut gov = VtxDualSensorThermalGovernor::new(20).unwrap();
    let mut cap = VtxCapabilityCaptureRing::new();
    let tok = cap
        .issue_grant(CaptureGrantSpec {
            holder_container: 10,
            owner_container: 1,
            scope: CaptureScope::SingleWindow(7),
            generation: 1,
            vram_base: 0x4000_0000,
            vram_size: 0x10_0000,
        })
        .unwrap();
    let mut sealer = CrnVtx27ReceiptSealer::new(key).unwrap();
    let mut rcpt = [0u8; CRNVTX27_RECEIPT_BYTES];
    let mut jbuf = [0u8; 2048];

    // 1,500 iterations x 9 steady-state operations = 13,500 ops at (0, 0, 0) allocs!
    let (a, d, r, total_ops) = measure_allocs(|| {
        let mut ops = 0usize;
        for i in 0..1_500u64 {
            let _ = gpu.submit_work(1, 4096, 1200, 12_000, 8_000).unwrap();
            let _ = gpu.submit_work(3, 4096, 1500, 12_000, 8_000).unwrap();
            let _ = gpu.submit_work(3, 4096, 1500, 12_000, 1_500).unwrap();
            let _ = gov
                .update(
                    100 + i * 20,
                    700 + ((i % 15) as i32) * 10,
                    Some(720 + ((i % 15) as i32) * 10),
                )
                .unwrap();
            let _ = cap
                .capture_frame(
                    10,
                    tok,
                    CaptureScope::SingleWindow(7),
                    0x4000_0000 + ((i & 31) * 4096),
                    4096,
                    1,
                )
                .unwrap();
            assert!(
                cap.capture_frame(10, tok, CaptureScope::DesktopSurface, 0x4000_0000, 4096, 1)
                    .is_err()
            );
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
        "Phase 27 steady-state 13,500 ops must allocate 0 bytes"
    );
}

#[test]
fn vtx_gpu_arbiter_thermal_capture_adversarial_1250_plus_probes() {
    let mut probes = 0usize;

    // 1. Arbiter parameter/quota/ring/ownership/capacity adversarial probes.
    assert_eq!(
        VtxSharedGpuArbiter::new(0),
        Err(GpuArbiterError::InvalidParams)
    );
    assert_eq!(
        VtxSharedGpuArbiter::new(4097),
        Err(GpuArbiterError::InvalidParams)
    );
    let mut gpu = VtxSharedGpuArbiter::new(64 * 1024 * 1024).unwrap();
    for id in 1..=(VTX_GPU_MAX_CLIENTS as u32) {
        gpu.register_client(GpuClientConfig {
            client_id: id,
            priority: GpuPriorityClass::LlmCompute,
            vram_quota_bytes: 8 * 1024 * 1024,
            cmd_ring_capacity: 4096,
            watchdog_budget_us: 5_000,
        })
        .unwrap();
    }
    assert_eq!(
        gpu.register_client(GpuClientConfig {
            client_id: 99,
            priority: GpuPriorityClass::LlmCompute,
            vram_quota_bytes: 8 * 1024 * 1024,
            cmd_ring_capacity: 4096,
            watchdog_budget_us: 5_000,
        }),
        Err(GpuArbiterError::TableFull)
    );
    let h1 = gpu.alloc_vram(1, 4 * 1024 * 1024).unwrap();
    assert_eq!(
        gpu.alloc_vram(1, 8 * 1024 * 1024),
        Err(GpuArbiterError::VramQuotaExceeded)
    );
    assert_eq!(
        gpu.free_vram(2, h1),
        Err(GpuArbiterError::VramHandleWrongOwner)
    );
    assert_eq!(
        gpu.submit_work(1, 8192, 1000, 10_000, 8_000),
        Err(GpuArbiterError::CommandRingExceeded)
    );
    assert_eq!(
        gpu.submit_work(1, 1024, 5_000, 10_000, 8_000),
        Err(GpuArbiterError::WatchdogTimeout)
    );
    assert_eq!(
        gpu.submit_work(1, 1024, 1000, 10_000, 8_000),
        Err(GpuArbiterError::ClientNotActive)
    );
    gpu.recover_hung_client(1).unwrap();
    for id in 1..=(VTX_GPU_MAX_CLIENTS as u32) {
        gpu.detach_client(id).unwrap();
    }
    assert_eq!(gpu.active_vram_handles, 0);
    probes += 10;

    // 2. Dual-sensor thermal spoof/out-of-range/stale/non-monotonic rejections.
    assert_eq!(
        VtxDualSensorThermalGovernor::new(200),
        Err(ThermalError::InvalidParams)
    );
    let mut gov = VtxDualSensorThermalGovernor::new(20).unwrap();
    gov.update(1_000, 650, Some(670)).unwrap();
    assert_eq!(
        gov.update(1_020, -200, None),
        Err(ThermalError::OutOfRangeSensor)
    );
    assert_eq!(
        gov.update(1_020, 1_500, None),
        Err(ThermalError::OutOfRangeSensor)
    );
    assert_eq!(
        gov.update(1_020, 700, Some(1_500)),
        Err(ThermalError::OutOfRangeSensor)
    );
    assert_eq!(
        gov.update(1_020, 500, Some(850)),
        Err(ThermalError::SensorSpoofDelta)
    );
    assert_eq!(
        gov.update(900, 650, None),
        Err(ThermalError::NonMonotonicTime)
    );
    assert_eq!(gov.update(2_000, 650, None), Err(ThermalError::StaleSensor));
    probes += 7;

    // 3. 1,000+ unauthorized capture probes across 10 attack categories -> 0 breaches!
    let mut cap = VtxCapabilityCaptureRing::new();
    let t_win = cap
        .issue_grant(CaptureGrantSpec {
            holder_container: 10,
            owner_container: 1,
            scope: CaptureScope::SingleWindow(100),
            generation: 5,
            vram_base: 0x5000_0000,
            vram_size: 0x10_0000,
        })
        .unwrap();
    let t_rev = cap
        .issue_grant(CaptureGrantSpec {
            holder_container: 10,
            owner_container: 1,
            scope: CaptureScope::DesktopSurface,
            generation: 1,
            vram_base: 0x5100_0000,
            vram_size: 0x10_0000,
        })
        .unwrap();
    cap.revoke_grant(t_rev).unwrap();

    for i in 0..100u64 {
        // 1. Scope escalation: SingleWindow -> DesktopSurface.
        assert_eq!(
            cap.capture_frame(
                10,
                t_win,
                CaptureScope::DesktopSurface,
                0x5000_0000,
                4096,
                5
            ),
            Err(CaptureError::ScopeEscalationDenied)
        );
        // 2. Scope escalation: SingleWindow(100) -> SingleWindow(101).
        assert_eq!(
            cap.capture_frame(
                10,
                t_win,
                CaptureScope::SingleWindow(101),
                0x5000_0000,
                4096,
                5
            ),
            Err(CaptureError::ScopeEscalationDenied)
        );
        // 3. Scope escalation: SingleWindow -> VrEyeBuffer.
        assert_eq!(
            cap.capture_frame(10, t_win, CaptureScope::VrEyeBuffer, 0x5000_0000, 4096, 5),
            Err(CaptureError::ScopeEscalationDenied)
        );
        // 4. Cross-container wrong holder stealing grant token.
        assert_eq!(
            cap.capture_frame(
                99,
                t_win,
                CaptureScope::SingleWindow(100),
                0x5000_0000,
                4096,
                5
            ),
            Err(CaptureError::WrongHolder)
        );
        // 5. Revoked grant capture attempt.
        assert_eq!(
            cap.capture_frame(
                10,
                t_rev,
                CaptureScope::DesktopSurface,
                0x5100_0000,
                4096,
                1
            ),
            Err(CaptureError::GrantRevoked)
        );
        // 6. Stale generation replay.
        assert_eq!(
            cap.capture_frame(
                10,
                t_win,
                CaptureScope::SingleWindow(100),
                0x5000_0000,
                4096,
                4
            ),
            Err(CaptureError::StaleGeneration)
        );
        // 7. Out-of-bounds VRAM read above window.
        assert_eq!(
            cap.capture_frame(
                10,
                t_win,
                CaptureScope::SingleWindow(100),
                0x5010_0000 + i * 4096,
                4096,
                5
            ),
            Err(CaptureError::VramOutOfBounds)
        );
        // 8. Cross-container VRAM base read below window.
        assert_eq!(
            cap.capture_frame(
                10,
                t_win,
                CaptureScope::SingleWindow(100),
                0x4FFF_F000,
                4096,
                5
            ),
            Err(CaptureError::VramOutOfBounds)
        );
        // 9. Forged capability token.
        assert_eq!(
            cap.capture_frame(
                10,
                t_win ^ ((i + 1) << 2),
                CaptureScope::SingleWindow(100),
                0x5000_0000,
                4096,
                5
            ),
            Err(CaptureError::GrantNotFound)
        );
        // 10. Zero-length / wrap-overflow capture attempt.
        assert_eq!(
            cap.capture_frame(
                10,
                t_win,
                CaptureScope::SingleWindow(100),
                u64::MAX - 16,
                64,
                5
            ),
            Err(CaptureError::VramOutOfBounds)
        );
        probes += 10;
    }
    assert!(cap.invalid_probes_rejected >= VTX_MIN_INVALID_CAPTURE_PROBES);
    assert_eq!(cap.unauthorized_accesses, 0);
    assert_eq!(cap.revoke_all_for_container(10), 1);
    assert_eq!(cap.active_grant_count(), 0);

    // 4. Every-byte 160 B CRNVTX27 AEAD receipt tamper + 32 B key tamper + short slices!
    let key = sample_key();
    let telem = sample_telemetry();
    let mut sealer = CrnVtx27ReceiptSealer::new(key).unwrap();
    let mut rcpt = [0u8; CRNVTX27_RECEIPT_BYTES];
    sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
    for off in 0..CRNVTX27_RECEIPT_BYTES {
        let mut t = rcpt;
        t[off] ^= 0x04;
        assert!(verify_crnvtx27_receipt_noalloc(&key, &t).is_err());
        probes += 1;
    }
    for key_off in 0..32usize {
        let mut bad_k = key;
        bad_k[key_off] ^= 0x80;
        assert_eq!(
            verify_crnvtx27_receipt_noalloc(&bad_k, &rcpt),
            Err(Receipt27Error::CryptoAuthFailed)
        );
        probes += 1;
    }
    for short in [0usize, 8, 64, 128, 159] {
        assert_eq!(
            verify_crnvtx27_receipt_noalloc(&key, &rcpt[..short]),
            Err(Receipt27Error::BufferTooSmall)
        );
        probes += 1;
    }

    // 5. 34 single-field fail-closed summary mutations + short JSON buffer probe.
    let base = valid_summary();
    assert!(base.verify());
    type SumMut = (&'static str, fn(&mut VtxGpuArbiterCaptureSummary));
    let muts: [SumMut; 34] = [
        ("arena_mid", |s| s.arena_bytes_mid = 4096),
        ("all_4_sim", |s| s.all_4_simultaneous = false),
        ("dup_apic_01", |s| {
            s.ovmf_host_apic = s.interactive_host_apic
        }),
        ("dup_apic_02", |s| {
            s.thermal_llm_host_apic = s.interactive_host_apic
        }),
        ("dup_apic_03", |s| {
            s.capture_fault_host_apic = s.interactive_host_apic
        }),
        ("dup_apic_23", |s| {
            s.capture_fault_host_apic = s.thermal_llm_host_apic
        }),
        ("zero_vpid_i", |s| s.interactive_vpid = 0),
        ("zero_vpid_o", |s| s.ovmf_vpid = 0),
        ("dup_vpid", |s| s.ovmf_vpid = s.interactive_vpid),
        ("interactive_ok", |s| s.interactive_ok = false),
        ("ovmf_ok", |s| s.ovmf_ok = false),
        ("ovmf_pid", |s| s.ovmf_pid = 4002),
        ("p99_zero", |s| s.interactive_p99_us = 0),
        ("p99_breach", |s| {
            s.interactive_p99_us = VTX_INTERACTIVE_FRAME_BUDGET_US
        }),
        ("budget_viol", |s| s.interactive_budget_violations = 1),
        ("disp_frames", |s| s.display_frames_ok = 59),
        ("vr_frames", |s| s.vr_frames_ok = 89),
        ("llm_quanta", |s| s.llm_quanta_ok = 59),
        ("llm_preempt", |s| s.llm_preemptions = 9),
        ("pauses_1s", |s| s.thermal_pauses_ge_1s = 1),
        ("max_temp_over", |s| s.max_calibrated_c_tenths = 891),
        ("no_hot_pace", |s| {
            s.min_work_share_bps = VTX_THERMAL_FULL_WORK_SHARE_BPS
        }),
        ("no_cool_full", |s| s.max_work_share_bps = 9_999),
        ("pacing_flag", |s| s.active_pacing_verified = false),
        ("therm_inv", |s| s.thermal_invalid_rejected = 3),
        ("rcpt_ok", |s| s.crnvtx27_receipt_ok = false),
        ("rcpt_tamper", |s| s.crnvtx27_tamper_rejected = false),
        ("valid_caps", |s| s.valid_captures_ok = 299),
        ("inv_probes", |s| s.invalid_probes_rejected = 999),
        ("unauth", |s| s.unauthorized_accesses = 1),
        ("fault_rec", |s| s.gpu_fault_recoveries_ok = 99),
        ("gpu_crash", |s| s.gpu_crash_trapped = false),
        ("leaked_vram", |s| s.leaked_vram_handles = 1),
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
        probes >= 1_200,
        "Expected >= 1,200 adversarial fail-closed probes, ran {probes}"
    );
}

#[test]
#[ignore]
fn bench_vtx_gpu_arbiter_thermal_capture_abab_throughput() {
    const ITERS: usize = 15_000;
    let key = sample_key();
    let telem = sample_telemetry();
    let sum = valid_summary();

    let run_zero_alloc = || -> (u128, usize, u64) {
        let mut gpu = VtxSharedGpuArbiter::new(512 * 1024 * 1024).unwrap();
        gpu.register_client(GpuClientConfig {
            client_id: 1,
            priority: GpuPriorityClass::InteractiveDisplay,
            vram_quota_bytes: 128 * 1024 * 1024,
            cmd_ring_capacity: 64 * 1024,
            watchdog_budget_us: 16_000,
        })
        .unwrap();
        let mut gov = VtxDualSensorThermalGovernor::new(20).unwrap();
        let mut cap = VtxCapabilityCaptureRing::new();
        let tok = cap
            .issue_grant(CaptureGrantSpec {
                holder_container: 10,
                owner_container: 1,
                scope: CaptureScope::SingleWindow(7),
                generation: 1,
                vram_base: 0x4000_0000,
                vram_size: 0x10_0000,
            })
            .unwrap();
        let mut sealer = CrnVtx27ReceiptSealer::new(key).unwrap();
        let mut rcpt = [0u8; CRNVTX27_RECEIPT_BYTES];
        let mut jbuf = [0u8; 2048];
        let mut checksum = 0x2727_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 0..ITERS as u64 {
                let _ = gpu.submit_work(1, 4096, 1200, 12_000, 8_000).unwrap();
                let td = gov
                    .update(
                        100 + i * 20,
                        720 + ((i % 14) as i32) * 10,
                        Some(740 + ((i % 14) as i32) * 10),
                    )
                    .unwrap();
                let cr = cap
                    .capture_frame(
                        10,
                        tok,
                        CaptureScope::SingleWindow(7),
                        0x4000_0000 + ((i & 31) * 4096),
                        4096,
                        1,
                    )
                    .unwrap();
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let info = sealer.verify_receipt_noalloc(&rcpt).unwrap();
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ u64::from(td.work_share_bps)
                    ^ cr.frame_seq
                    ^ info.display_frames_ok
                    ^ (jn as u64);
            }
        });
        black_box(checksum);
        (t0.elapsed().as_nanos(), allocs, checksum)
    };

    let run_naive_alloc = || -> (u128, usize, u64) {
        let mut gpu = VtxSharedGpuArbiter::new(512 * 1024 * 1024).unwrap();
        gpu.register_client(GpuClientConfig {
            client_id: 1,
            priority: GpuPriorityClass::InteractiveDisplay,
            vram_quota_bytes: 128 * 1024 * 1024,
            cmd_ring_capacity: 64 * 1024,
            watchdog_budget_us: 16_000,
        })
        .unwrap();
        let mut gov = VtxDualSensorThermalGovernor::new(20).unwrap();
        let mut cap = VtxCapabilityCaptureRing::new();
        let tok = cap
            .issue_grant(CaptureGrantSpec {
                holder_container: 10,
                owner_container: 1,
                scope: CaptureScope::SingleWindow(7),
                generation: 1,
                vram_base: 0x4000_0000,
                vram_size: 0x10_0000,
            })
            .unwrap();
        let mut sealer = CrnVtx27ReceiptSealer::new(key).unwrap();
        let mut checksum = 0x2727_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 0..ITERS as u64 {
                let _ = gpu.submit_work(1, 4096, 1200, 12_000, 8_000).unwrap();
                let td = gov
                    .update(
                        100 + i * 20,
                        720 + ((i % 14) as i32) * 10,
                        Some(740 + ((i % 14) as i32) * 10),
                    )
                    .unwrap();
                let cr = cap
                    .capture_frame(
                        10,
                        tok,
                        CaptureScope::SingleWindow(7),
                        0x4000_0000 + ((i & 31) * 4096),
                        4096,
                        1,
                    )
                    .unwrap();
                let mut rcpt = [0u8; CRNVTX27_RECEIPT_BYTES];
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let rcpt_vec = rcpt.to_vec();
                let info = verify_crnvtx27_receipt_noalloc(&key, &rcpt_vec).unwrap();
                let mut jbuf = vec![0u8; 2048];
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                let json_owned = String::from_utf8(jbuf[..jn].to_vec()).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ u64::from(td.work_share_bps)
                    ^ cr.frame_seq
                    ^ info.display_frames_ok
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
        "Phase 27 ABAB ({ITERS} cycles x 6 ops [GPU+Thermal+Capture+CRNVTX27 AEAD+JSON], checksum=0x{c_a1:016x}): \
zero-alloc A=({a1}ns/{a2}ns, {mean_a_ns:.1}ns/cycle, allocs={al_a1}/{al_a2}) vs \
naive-alloc B=({b1}ns/{b2}ns, {mean_b_ns:.1}ns/cycle, allocs={al_b1}/{al_b2}), speedup={speedup:.2}x"
    );
    assert!(
        a1 + a2 < b1 + b2,
        "Zero-alloc cached-cipher path must outperform naive allocating baseline"
    );
}
