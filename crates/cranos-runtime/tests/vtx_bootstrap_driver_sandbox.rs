use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::vtx_bootstrap_driver_sandbox::{
    BootstrapError, BootstrapStage, CRNVTX26_RECEIPT_BYTES, DriverConfig, DriverFaultKind,
    DriverProfile, DriverSandboxError, DriverState, VTX_DRV_PERM_READ, VTX_DRV_PERM_RW,
    VTX_DRV_PERM_WRITE, VTX_MAX_DRIVER_INSTANCES, VTX_MIN_CLEAN_REPRO_BUILDS,
    VTX_MIN_DRIVER_FAULT_RECOVERIES, VTX_MIN_INVALID_DRIVER_PROBES, VtxBootstrapChain,
    VtxBootstrapDriverSandboxSummary, VtxDriverSandbox, compute_deterministic_stage_digest,
    verify_crnvtx26_receipt_noalloc,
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
    // Pre-touch thread-local cells before snapshotting so lazy TLS init cannot skew counts.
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
        *b = ((i as u8).wrapping_mul(41)) ^ 0x26;
    }
    k
}

fn valid_summary() -> VtxBootstrapDriverSandboxSummary {
    VtxBootstrapDriverSandboxSummary {
        real_linux_present: true,
        ovmf_present: true,
        arena_bytes_mid: 0,
        all_4_simultaneous: true,
        interactive_host_apic: 0,
        ovmf_host_apic: 1,
        bootstrap_host_apic: 2,
        driver_host_apic: 3,
        interactive_vpid: 95,
        ovmf_vpid: 96,
        interactive_ok: true,
        ovmf_ok: true,
        ovmf_pid: 4001,
        interactive_p99_us: 790,
        interactive_budget_violations: 0,
        clean_builds_identical: 3,
        stage_b_eq_c: true,
        distinct_provenance_verified: true,
        drift_rejected: true,
        tamper_rejected: true,
        crnvtx26_receipt_ok: true,
        crnvtx26_tamper_rejected: true,
        driver_profiles_tested: 3,
        valid_driver_ops_ok: 350,
        invalid_probes_rejected: 1_000,
        unauthorized_accesses: 0,
        fault_recoveries_ok: 100,
        driver_crash_trapped: true,
        leaked_grants: 0,
        leaked_dma_pages: 0,
        arena_bytes_after: 0,
    }
}

fn setup_complete_chain(key: [u8; 32], src: [u8; 32], host_cc: [u8; 32]) -> VtxBootstrapChain {
    let mut chain = VtxBootstrapChain::new(key, src).unwrap();
    let stage_a_out = compute_deterministic_stage_digest(&src, &host_cc, BootstrapStage::StageA, 0);
    let stage_b_out =
        compute_deterministic_stage_digest(&src, &stage_a_out, BootstrapStage::StageB, 0);
    let stage_c_out =
        compute_deterministic_stage_digest(&src, &stage_b_out, BootstrapStage::StageC, 0);
    assert_eq!(stage_b_out, stage_c_out);
    assert_ne!(stage_a_out, stage_b_out);

    for i in 1..=VTX_MIN_CLEAN_REPRO_BUILDS {
        assert_eq!(chain.record_clean_build(src, stage_b_out), Ok(i));
    }
    chain
        .record_stage_a(src, host_cc, stage_a_out, 1001, 1_700_000_001)
        .unwrap();
    chain
        .record_stage_b(src, stage_a_out, stage_b_out, 1002, 1_700_000_002)
        .unwrap();
    chain
        .record_stage_c(src, stage_b_out, stage_c_out, 1003, 1_700_000_003)
        .unwrap();
    assert!(chain.is_fixed_point_verified());
    chain
}

#[test]
fn vtx_bootstrap_chain_and_driver_sandbox_end_to_end() {
    let key = sample_key();
    let src = sha256_noalloc(b"CRANOS_TRACK_F_CLEAN_SOURCE_TREE_V26");
    let host_cc = sha256_noalloc(b"CRANOS_SEED_HOST_COMPILER_V26");
    let mut chain = setup_complete_chain(key, src, host_cc);

    let mut rcpt = [0u8; CRNVTX26_RECEIPT_BYTES];
    chain.encode_receipt_into(&mut rcpt).unwrap();
    let cached_info = chain.verify_receipt_noalloc(&rcpt).unwrap();
    let cold_info = verify_crnvtx26_receipt_noalloc(&key, &rcpt).unwrap();
    assert_eq!(cached_info, cold_info);
    assert_eq!(cold_info.clean_builds_identical, 3);
    assert!(cold_info.stage_b_eq_c);
    assert!(cold_info.distinct_provenance_verified);
    assert_eq!(cold_info.source_tree_sha256, src);
    assert_eq!(
        cold_info.stage_a_sha256,
        chain.stage_a().unwrap().output_sha256
    );
    assert_eq!(
        cold_info.fixed_point_sha256,
        chain.stage_c().unwrap().output_sha256
    );

    // Every single byte of the 160-byte AEAD CRNVTX26 receipt fails closed on tamper!
    for off in 0..CRNVTX26_RECEIPT_BYTES {
        let mut tampered = rcpt;
        tampered[off] ^= 0x01;
        assert!(
            verify_crnvtx26_receipt_noalloc(&key, &tampered).is_err(),
            "CRNVTX26 byte {off} tamper must fail closed"
        );
    }

    // Isolated peripheral driver sandbox across all 3 profiles.
    let mut sb = VtxDriverSandbox::new();
    let configs = [
        (
            DriverConfig {
                driver_id: 1,
                profile: DriverProfile::UsbHid,
                irq_vector: 0x41,
                irq_quota_per_epoch: 16,
                watchdog_budget_us: 10_000,
            },
            0xD100_0000u64,
            0x2000_0000u64,
        ),
        (
            DriverConfig {
                driver_id: 2,
                profile: DriverProfile::UsbSerial,
                irq_vector: 0x42,
                irq_quota_per_epoch: 16,
                watchdog_budget_us: 10_000,
            },
            0xD101_0000u64,
            0x2010_0000u64,
        ),
        (
            DriverConfig {
                driver_id: 3,
                profile: DriverProfile::NvmeBlock,
                irq_vector: 0x43,
                irq_quota_per_epoch: 32,
                watchdog_budget_us: 10_000,
            },
            0xD102_0000u64,
            0x2020_0000u64,
        ),
    ];
    for &(cfg, mmio, dma) in &configs {
        sb.register_driver(cfg).unwrap();
        sb.grant_mmio_bar(cfg.driver_id, mmio, 0x4000, VTX_DRV_PERM_RW)
            .unwrap();
        sb.grant_dma_window(cfg.driver_id, dma, 0x1_0000, VTX_DRV_PERM_RW)
            .unwrap();
    }
    assert_eq!(sb.active_driver_count(), 3);
    assert_eq!(sb.active_mmio_grants, 3);
    assert_eq!(sb.active_dma_grants, 3);
    assert_eq!(sb.active_dma_pages, 48);

    // Valid operations across all 3 drivers.
    for &(cfg, mmio, dma) in &configs {
        sb.check_mmio_access(cfg.driver_id, mmio, 4, false).unwrap();
        sb.check_mmio_access(cfg.driver_id, mmio + 8, 8, true)
            .unwrap();
        sb.check_dma_access(cfg.driver_id, dma, 4096, true).unwrap();
        sb.deliver_irq(cfg.driver_id, cfg.irq_vector).unwrap();
        sb.check_watchdog(cfg.driver_id, 500).unwrap();
    }

    // 100 fault-injected detach -> device reset -> restart cycles with zero leak!
    let faults = [
        DriverFaultKind::WatchdogTimeout,
        DriverFaultKind::InvalidMmioTrap,
        DriverFaultKind::DmaBoundsViolation,
        DriverFaultKind::IrqStorm,
        DriverFaultKind::GuestCrash,
    ];
    for c in 0..VTX_MIN_DRIVER_FAULT_RECOVERIES {
        let (cfg, mmio, dma) = configs[(c as usize) % configs.len()];
        let fault = faults[(c as usize) % faults.len()];
        let rec = sb
            .inject_fault_and_recover(
                cfg.driver_id,
                fault,
                Some((mmio, 0x4000, VTX_DRV_PERM_RW)),
                Some((dma, 0x1_0000, VTX_DRV_PERM_RW)),
            )
            .unwrap();
        assert!(rec.device_reset_issued);
        assert_eq!(rec.revoked_mmio_grants, 1);
        assert_eq!(rec.revoked_dma_grants, 1);
        assert_eq!(rec.reclaimed_dma_pages, 16);
        assert_eq!(
            sb.driver_state(cfg.driver_id).unwrap().0,
            DriverState::Running
        );
    }
    assert_eq!(sb.fault_recoveries_ok, 100);
    assert_eq!(sb.active_mmio_grants, 3);
    assert_eq!(sb.active_dma_grants, 3);
    assert_eq!(sb.active_dma_pages, 48);

    // Detach all 3 drivers -> exact 0 grants / 0 DMA pages!
    for &(cfg, _, _) in &configs {
        let rec = sb.detach_driver(cfg.driver_id).unwrap();
        assert!(rec.device_reset_issued);
    }
    assert_eq!(sb.active_driver_count(), 0);
    assert_eq!(sb.total_active_grants(), 0);
    assert_eq!(sb.active_dma_pages, 0);
    assert_eq!(sb.unauthorized_accesses, 0);

    // Zero-alloc JSON serializer produces valid JSON with all fields!
    let sum = valid_summary();
    assert!(sum.passed());
    let mut jbuf = [0u8; 2048];
    let (a, d, r, jn) = measure_allocs(|| sum.write_json_into(&mut jbuf).unwrap());
    assert_eq!((a, d, r), (0, 0, 0));
    let json = core::str::from_utf8(&jbuf[..jn]).unwrap();
    assert!(json.contains("\"ok\": true"));
    assert!(json.contains("\"stage_b_eq_c\": true"));
    assert!(json.contains("\"invalid_probes_rejected\": 1000"));
    assert!(json.contains("\"fault_recoveries_ok\": 100"));
    assert!(json.contains("\"leaked_grants\": 0"));
}

#[test]
fn vtx_bootstrap_driver_zero_alloc_steady_state_canary_12k() {
    let key = sample_key();
    let src = sha256_noalloc(b"CANARY_SOURCE_V26");
    let host_cc = sha256_noalloc(b"CANARY_HOST_CC_V26");
    let mut chain = setup_complete_chain(key, src, host_cc);
    let mut sb = VtxDriverSandbox::new();
    sb.register_driver(DriverConfig {
        driver_id: 7,
        profile: DriverProfile::NvmeBlock,
        irq_vector: 0x47,
        irq_quota_per_epoch: 100_000,
        watchdog_budget_us: 10_000,
    })
    .unwrap();
    sb.grant_mmio_bar(7, 0xD200_0000, 0x8000, VTX_DRV_PERM_RW)
        .unwrap();
    sb.grant_dma_window(7, 0x2200_0000, 0x4_0000, VTX_DRV_PERM_RW)
        .unwrap();

    let sum = valid_summary();
    let mut rcpt = [0u8; CRNVTX26_RECEIPT_BYTES];
    let mut jbuf = [0u8; 2048];

    // 1,500 iterations x 9 steady-state operations = 13,500 ops at (0, 0, 0) heap allocations!
    let (a, d, r, total_ops) = measure_allocs(|| {
        let mut ops = 0usize;
        for i in 0..1_500u64 {
            chain.encode_receipt_into(&mut rcpt).unwrap();
            let info = chain.verify_receipt_noalloc(&rcpt).unwrap();
            assert!(info.stage_b_eq_c);
            sb.check_mmio_access(7, 0xD200_0000 + ((i & 0xFF) * 8), 8, (i & 1) == 0)
                .unwrap();
            sb.check_dma_access(7, 0x2200_0000 + ((i & 0x3F) * 4096), 4096, (i & 1) == 1)
                .unwrap();
            sb.deliver_irq(7, 0x47).unwrap();
            sb.check_watchdog(7, 1_000).unwrap();
            assert!(sb.check_mmio_access(7, 0xD200_8000, 4, false).is_err());
            let _ = compute_deterministic_stage_digest(&src, &host_cc, BootstrapStage::StageC, 0);
            let _ = sum.write_json_into(&mut jbuf).unwrap();
            ops += 9;
        }
        ops
    });
    assert_eq!(total_ops, 13_500);
    assert_eq!(
        (a, d, r),
        (0, 0, 0),
        "Phase 26 steady-state 13,500 ops must allocate 0 bytes"
    );
}

#[test]
fn vtx_bootstrap_driver_adversarial_1200_plus_probes_and_100_fault_recoveries() {
    let key = sample_key();
    let src = sha256_noalloc(b"ADV_SOURCE_TREE_V26");
    let host_cc = sha256_noalloc(b"ADV_HOST_COMPILER_V26");
    let stage_a_out = compute_deterministic_stage_digest(&src, &host_cc, BootstrapStage::StageA, 0);
    let stage_b_out =
        compute_deterministic_stage_digest(&src, &stage_a_out, BootstrapStage::StageB, 0);
    let drifted =
        compute_deterministic_stage_digest(&src, &stage_a_out, BootstrapStage::StageB, 99);
    assert_ne!(stage_b_out, drifted);

    // 1. Bootstrap chain fail-closed rejections (params, order, source tamper, drift, dup provenance,
    //    incomplete receipt, every-byte 160 B AEAD tamper, 32 B key tamper, short buffers).
    assert_eq!(
        VtxBootstrapChain::new([0u8; 32], src),
        Err(BootstrapError::InvalidParams)
    );
    assert_eq!(
        VtxBootstrapChain::new(key, [0u8; 32]),
        Err(BootstrapError::InvalidParams)
    );
    let mut chain = VtxBootstrapChain::new(key, src).unwrap();
    let mut rcpt = [0u8; CRNVTX26_RECEIPT_BYTES];
    assert_eq!(
        chain.encode_receipt_into(&mut rcpt),
        Err(BootstrapError::IncompleteChain)
    );
    assert_eq!(
        chain.record_stage_b(src, stage_a_out, stage_b_out, 2, 200),
        Err(BootstrapError::OutOfOrderStage)
    );
    assert_eq!(
        chain.record_stage_c(src, stage_b_out, stage_b_out, 3, 300),
        Err(BootstrapError::OutOfOrderStage)
    );
    // Clean build drift & source mismatch rejection.
    assert_eq!(chain.record_clean_build(src, stage_b_out), Ok(1));
    assert_eq!(
        chain.record_clean_build(sha256_noalloc(b"TAMPERED_SRC"), stage_b_out),
        Err(BootstrapError::SourceTreeMismatch)
    );
    assert_eq!(
        chain.record_clean_build(src, drifted),
        Err(BootstrapError::NonDeterministicDrift)
    );
    assert_eq!(chain.record_clean_build(src, stage_b_out), Ok(2));
    assert_eq!(chain.record_clean_build(src, stage_b_out), Ok(3));

    // Stage A -> B -> C strict checks.
    assert_eq!(
        chain.record_stage_a(sha256_noalloc(b"BAD"), host_cc, stage_a_out, 10, 1000),
        Err(BootstrapError::SourceTreeMismatch)
    );
    chain
        .record_stage_a(src, host_cc, stage_a_out, 10, 1000)
        .unwrap();
    assert_eq!(
        chain.record_stage_b(src, host_cc, stage_b_out, 11, 1001),
        Err(BootstrapError::SourceTreeMismatch)
    );
    assert_eq!(
        chain.record_stage_b(src, stage_a_out, stage_b_out, 10, 1001),
        Err(BootstrapError::DuplicateProvenance)
    );
    assert_eq!(
        chain.record_stage_b(src, stage_a_out, stage_b_out, 11, 1000),
        Err(BootstrapError::DuplicateProvenance)
    );
    chain
        .record_stage_b(src, stage_a_out, stage_b_out, 11, 1001)
        .unwrap();
    assert_eq!(
        chain.record_stage_c(src, stage_a_out, stage_b_out, 12, 1002),
        Err(BootstrapError::SourceTreeMismatch)
    );
    assert_eq!(
        chain.record_stage_c(src, stage_b_out, stage_b_out, 11, 1002),
        Err(BootstrapError::DuplicateProvenance)
    );
    assert_eq!(
        chain.record_stage_c(src, stage_b_out, drifted, 12, 1002),
        Err(BootstrapError::StageEquivalenceMismatch)
    );
    chain
        .record_stage_c(src, stage_b_out, stage_b_out, 12, 1002)
        .unwrap();
    chain.encode_receipt_into(&mut rcpt).unwrap();

    for off in 0..CRNVTX26_RECEIPT_BYTES {
        let mut t = rcpt;
        t[off] ^= 0x02;
        assert!(verify_crnvtx26_receipt_noalloc(&key, &t).is_err());
    }
    for key_off in 0..32usize {
        let mut bad_k = key;
        bad_k[key_off] ^= 0x40;
        assert_eq!(
            verify_crnvtx26_receipt_noalloc(&bad_k, &rcpt),
            Err(BootstrapError::CryptoAuthFailed)
        );
    }
    assert_eq!(
        verify_crnvtx26_receipt_noalloc(&[0u8; 32], &rcpt),
        Err(BootstrapError::InvalidParams)
    );
    for short in [0usize, 1, 16, 128, 159] {
        assert_eq!(
            verify_crnvtx26_receipt_noalloc(&key, &rcpt[..short]),
            Err(BootstrapError::BufferTooSmall)
        );
    }

    // 2. Driver sandbox: 1,000+ invalid MMIO/DMA/IRQ/capability probes -> 0 unauthorized accesses!
    let mut sb = VtxDriverSandbox::new();
    assert_eq!(
        sb.register_driver(DriverConfig {
            driver_id: 0,
            profile: DriverProfile::UsbHid,
            irq_vector: 0x40,
            irq_quota_per_epoch: 8,
            watchdog_budget_us: 1000,
        }),
        Err(DriverSandboxError::InvalidParams)
    );
    assert_eq!(
        sb.register_driver(DriverConfig {
            driver_id: 1,
            profile: DriverProfile::UsbHid,
            irq_vector: 0x10,
            irq_quota_per_epoch: 8,
            watchdog_budget_us: 1000,
        }),
        Err(DriverSandboxError::InvalidParams)
    );
    sb.register_driver(DriverConfig {
        driver_id: 1,
        profile: DriverProfile::UsbHid,
        irq_vector: 0x41,
        irq_quota_per_epoch: 4,
        watchdog_budget_us: 5_000,
    })
    .unwrap();
    sb.register_driver(DriverConfig {
        driver_id: 2,
        profile: DriverProfile::UsbSerial,
        irq_vector: 0x42,
        irq_quota_per_epoch: 4,
        watchdog_budget_us: 5_000,
    })
    .unwrap();
    assert_eq!(
        sb.register_driver(DriverConfig {
            driver_id: 1,
            profile: DriverProfile::NvmeBlock,
            irq_vector: 0x43,
            irq_quota_per_epoch: 4,
            watchdog_budget_us: 5_000,
        }),
        Err(DriverSandboxError::DuplicateDriver)
    );

    sb.grant_mmio_bar(1, 0xD100_0000, 0x2000, VTX_DRV_PERM_READ)
        .unwrap();
    sb.grant_mmio_bar(2, 0xD101_0000, 0x2000, VTX_DRV_PERM_RW)
        .unwrap();
    // Cross-driver MMIO BAR overlap rejected!
    assert_eq!(
        sb.grant_mmio_bar(2, 0xD100_1000, 0x2000, VTX_DRV_PERM_RW),
        Err(DriverSandboxError::GrantOverlap)
    );
    sb.grant_dma_window(1, 0x3000_0000, 0x4000, VTX_DRV_PERM_READ)
        .unwrap();
    sb.grant_dma_window(2, 0x3001_0000, 0x4000, VTX_DRV_PERM_WRITE)
        .unwrap();
    assert_eq!(
        sb.grant_dma_window(2, 0x3000_2000, 0x4000, VTX_DRV_PERM_RW),
        Err(DriverSandboxError::GrantOverlap)
    );

    // Fire exactly 1,000 structured adversarial probes across 10 attack categories!
    for i in 0..100u64 {
        // 1. Out-of-bounds MMIO above driver 1's BAR.
        assert_eq!(
            sb.check_mmio_access(1, 0xD100_2000 + i * 4, 4, false),
            Err(DriverSandboxError::MmioUnauthorized)
        );
        // 2. Cross-driver MMIO snooping (driver 1 -> driver 2's BAR).
        assert_eq!(
            sb.check_mmio_access(1, 0xD101_0000 + (i % 16) * 4, 4, false),
            Err(DriverSandboxError::MmioUnauthorized)
        );
        // 3. Read-only MMIO BAR write attempt on driver 1.
        assert_eq!(
            sb.check_mmio_access(1, 0xD100_0000 + (i % 16) * 4, 4, true),
            Err(DriverSandboxError::MmioUnauthorized)
        );
        // 4. Unaligned MMIO access.
        assert_eq!(
            sb.check_mmio_access(2, 0xD101_0001 + i * 4, 4, false),
            Err(DriverSandboxError::MmioAlignmentInvalid)
        );
        // 5. Out-of-bounds DMA transfer above driver 1's window.
        assert_eq!(
            sb.check_dma_access(1, 0x3000_4000 + i * 64, 64, false),
            Err(DriverSandboxError::DmaUnauthorized)
        );
        // 6. Cross-driver DMA snooping (driver 1 -> driver 2's DMA window).
        assert_eq!(
            sb.check_dma_access(1, 0x3001_0000 + (i % 8) * 64, 64, false),
            Err(DriverSandboxError::DmaUnauthorized)
        );
        // 7. Read-only DMA write attempt on driver 1.
        assert_eq!(
            sb.check_dma_access(1, 0x3000_0000 + (i % 8) * 64, 64, true),
            Err(DriverSandboxError::DmaPermissionDenied)
        );
        // 8. Write-only DMA read attempt on driver 2.
        assert_eq!(
            sb.check_dma_access(2, 0x3001_0000 + (i % 8) * 64, 64, false),
            Err(DriverSandboxError::DmaPermissionDenied)
        );
        // 9. Unauthorized IRQ vector spoof (driver 1 firing driver 2's vector).
        assert_eq!(
            sb.deliver_irq(1, 0x42),
            Err(DriverSandboxError::IrqUnauthorized)
        );
        // 10. Non-existent rogue driver ID probe.
        assert_eq!(
            sb.check_mmio_access(999, 0xD100_0000, 4, false),
            Err(DriverSandboxError::DriverNotFound)
        );
    }
    assert!(sb.invalid_probes_rejected >= VTX_MIN_INVALID_DRIVER_PROBES);
    assert_eq!(sb.unauthorized_accesses, 0);

    // IRQ storm quota overrun + watchdog timeout -> Faulted blocks access until recovery!
    for _ in 0..4 {
        sb.deliver_irq(1, 0x41).unwrap();
    }
    assert_eq!(
        sb.deliver_irq(1, 0x41),
        Err(DriverSandboxError::IrqQuotaExceeded)
    );
    assert_eq!(
        sb.check_watchdog(1, 5_000),
        Err(DriverSandboxError::WatchdogExpired)
    );
    assert_eq!(sb.driver_state(1).unwrap().0, DriverState::Faulted);
    assert_eq!(
        sb.check_mmio_access(1, 0xD100_0000, 4, false),
        Err(DriverSandboxError::DriverNotRunning)
    );
    sb.inject_fault_and_recover(
        1,
        DriverFaultKind::WatchdogTimeout,
        Some((0xD100_0000, 0x2000, VTX_DRV_PERM_READ)),
        Some((0x3000_0000, 0x4000, VTX_DRV_PERM_READ)),
    )
    .unwrap();
    sb.check_mmio_access(1, 0xD100_0000, 4, false).unwrap();

    // Table capacity check.
    for id in 3..=(VTX_MAX_DRIVER_INSTANCES as u32) {
        sb.register_driver(DriverConfig {
            driver_id: id,
            profile: DriverProfile::NvmeBlock,
            irq_vector: 0x40 + id as u8,
            irq_quota_per_epoch: 8,
            watchdog_budget_us: 5_000,
        })
        .unwrap();
    }
    assert_eq!(
        sb.register_driver(DriverConfig {
            driver_id: 99,
            profile: DriverProfile::NvmeBlock,
            irq_vector: 0x60,
            irq_quota_per_epoch: 8,
            watchdog_budget_us: 5_000,
        }),
        Err(DriverSandboxError::TableFull)
    );
    for id in 1..=(VTX_MAX_DRIVER_INSTANCES as u32) {
        sb.detach_driver(id).unwrap();
    }
    assert_eq!(sb.active_driver_count(), 0);
    assert_eq!(sb.total_active_grants(), 0);
    assert_eq!(sb.active_dma_pages, 0);

    // 3. 31 single-field fail-closed VtxBootstrapDriverSandboxSummary mutations + short JSON!
    let base = valid_summary();
    assert!(base.passed());
    type SumMut = (&'static str, fn(&mut VtxBootstrapDriverSandboxSummary));
    let muts: [SumMut; 31] = [
        ("arena_mid", |s| s.arena_bytes_mid = 4096),
        ("all_4_sim", |s| s.all_4_simultaneous = false),
        ("dup_apic_01", |s| {
            s.ovmf_host_apic = s.interactive_host_apic
        }),
        ("dup_apic_02", |s| {
            s.bootstrap_host_apic = s.interactive_host_apic
        }),
        ("dup_apic_03", |s| {
            s.driver_host_apic = s.interactive_host_apic
        }),
        ("dup_apic_23", |s| {
            s.driver_host_apic = s.bootstrap_host_apic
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
        ("clean_builds", |s| s.clean_builds_identical = 2),
        ("stage_b_eq_c", |s| s.stage_b_eq_c = false),
        ("distinct_prov", |s| s.distinct_provenance_verified = false),
        ("drift_rej", |s| s.drift_rejected = false),
        ("tamper_rej", |s| s.tamper_rejected = false),
        ("rcpt_ok", |s| s.crnvtx26_receipt_ok = false),
        ("rcpt_tamper", |s| s.crnvtx26_tamper_rejected = false),
        ("profiles", |s| s.driver_profiles_tested = 2),
        ("valid_ops", |s| s.valid_driver_ops_ok = 299),
        ("invalid_probes", |s| s.invalid_probes_rejected = 999),
        ("unauth", |s| s.unauthorized_accesses = 1),
        ("recoveries", |s| s.fault_recoveries_ok = 99),
        ("crash_trapped", |s| s.driver_crash_trapped = false),
        ("leaked_grants", |s| s.leaked_grants = 1),
        ("leaked_dma", |s| s.leaked_dma_pages = 1),
        ("arena_after", |s| s.arena_bytes_after = 4096),
    ];
    for (name, m) in muts {
        let mut s = base.clone();
        m(&mut s);
        assert!(!s.passed(), "Summary mutation {name} must fail closed");
    }
    let mut short_json = [0u8; 64];
    assert!(base.write_json_into(&mut short_json).is_none());
}

#[test]
#[ignore]
fn bench_vtx_bootstrap_driver_abab_throughput() {
    const ITERS: usize = 15_000;
    let key = sample_key();
    let src = sha256_noalloc(b"ABAB_SOURCE_TREE_V26");
    let host_cc = sha256_noalloc(b"ABAB_HOST_COMPILER_V26");
    let sum = valid_summary();

    let run_zero_alloc = || -> (u128, usize, u64) {
        let mut chain = setup_complete_chain(key, src, host_cc);
        let mut sb = VtxDriverSandbox::new();
        sb.register_driver(DriverConfig {
            driver_id: 1,
            profile: DriverProfile::NvmeBlock,
            irq_vector: 0x41,
            irq_quota_per_epoch: 100_000,
            watchdog_budget_us: 10_000,
        })
        .unwrap();
        sb.grant_mmio_bar(1, 0xD100_0000, 0x4000, VTX_DRV_PERM_RW)
            .unwrap();
        sb.grant_dma_window(1, 0x2000_0000, 0x2_0000, VTX_DRV_PERM_RW)
            .unwrap();
        let mut rcpt = [0u8; CRNVTX26_RECEIPT_BYTES];
        let mut jbuf = [0u8; 2048];
        let mut checksum = 0x2626_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 0..ITERS as u64 {
                chain.encode_receipt_into(&mut rcpt).unwrap();
                let info = chain.verify_receipt_noalloc(&rcpt).unwrap();
                sb.check_mmio_access(1, 0xD100_0000 + ((i & 0xFF) * 8), 8, (i & 1) == 0)
                    .unwrap();
                sb.check_dma_access(1, 0x2000_0000 + ((i & 0x1F) * 4096), 4096, (i & 1) == 1)
                    .unwrap();
                sb.deliver_irq(1, 0x41).unwrap();
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ u64::from(info.clean_builds_identical)
                    ^ sb.valid_ops_ok
                    ^ (jn as u64);
            }
        });
        black_box(checksum);
        (t0.elapsed().as_nanos(), allocs, checksum)
    };

    let run_naive_alloc = || -> (u128, usize, u64) {
        let mut chain = setup_complete_chain(key, src, host_cc);
        let mut sb = VtxDriverSandbox::new();
        sb.register_driver(DriverConfig {
            driver_id: 1,
            profile: DriverProfile::NvmeBlock,
            irq_vector: 0x41,
            irq_quota_per_epoch: 100_000,
            watchdog_budget_us: 10_000,
        })
        .unwrap();
        sb.grant_mmio_bar(1, 0xD100_0000, 0x4000, VTX_DRV_PERM_RW)
            .unwrap();
        sb.grant_dma_window(1, 0x2000_0000, 0x2_0000, VTX_DRV_PERM_RW)
            .unwrap();
        let mut checksum = 0x2626_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 0..ITERS as u64 {
                let mut rcpt = [0u8; CRNVTX26_RECEIPT_BYTES];
                chain.encode_receipt_into(&mut rcpt).unwrap();
                let rcpt_vec = rcpt.to_vec();
                let info = verify_crnvtx26_receipt_noalloc(&key, &rcpt_vec).unwrap();
                sb.check_mmio_access(1, 0xD100_0000 + ((i & 0xFF) * 8), 8, (i & 1) == 0)
                    .unwrap();
                sb.check_dma_access(1, 0x2000_0000 + ((i & 0x1F) * 4096), 4096, (i & 1) == 1)
                    .unwrap();
                sb.deliver_irq(1, 0x41).unwrap();
                let mut jbuf = vec![0u8; 2048];
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                let json_owned = String::from_utf8(jbuf[..jn].to_vec()).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ u64::from(info.clean_builds_identical)
                    ^ sb.valid_ops_ok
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
        "Phase 26 ABAB ({ITERS} cycles x 6 ops [CRNVTX26 AEAD + MMIO/DMA/IRQ + JSON], checksum=0x{c_a1:016x}): \
zero-alloc A=({a1}ns/{a2}ns, {mean_a_ns:.1}ns/cycle, allocs={al_a1}/{al_a2}) vs \
naive-alloc B=({b1}ns/{b2}ns, {mean_b_ns:.1}ns/cycle, allocs={al_b1}/{al_b2}), speedup={speedup:.2}x"
    );
    assert!(
        a1 + a2 < b1 + b2,
        "Zero-alloc cached-cipher path must outperform naive allocating baseline"
    );
}
