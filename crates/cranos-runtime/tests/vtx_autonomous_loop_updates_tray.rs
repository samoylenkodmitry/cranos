use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::vtx_autonomous_loop_updates_tray::{
    AppDiscoverySpec, AppSourceKind, AppTrayError, AutonomousLoopError, AutonomousLoopStage,
    CRNVTX30_RECEIPT_BYTES, ContainerBindingPolicy, CrnVtx30ReceiptSealer, CrnVtx30Telemetry,
    KernelGenSlot, KernelUpdateError, Receipt30Error, VTX_KERNEL_SLOT_MAX_BYTES,
    VTX_MIN_AUTONOMOUS_DRIVER_TASKS, VTX_MIN_AUTONOMOUS_INVALID_PROBES,
    VTX_MIN_CONSECUTIVE_PROMOTIONS, VtxAutonomousLlmDriverLoop,
    VtxAutonomousLoopUpdatesTraySummary, VtxNativeAppTrayRegistry, VtxThreeGenKernelUpdateEngine,
    WindowDecorationMode, verify_crnvtx30_receipt_noalloc,
};
use cranos_runtime::vtx_ipc_build_budget::sha256_noalloc;
use cranos_runtime::vtx_vr_zygote_dual_workload::VTX_XR_120HZ_BUDGET_US;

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
        *b = ((i as u8).wrapping_mul(83)) ^ 0x30;
    }
    k
}

fn digest_u32(tag: u32) -> [u8; 32] {
    let mut b = [0u8; 12];
    b[0..8].copy_from_slice(b"CRNVTX30");
    b[8..12].copy_from_slice(&tag.to_le_bytes());
    sha256_noalloc(&b)
}

fn run_one_offline_driver_task(drv_loop: &mut VtxAutonomousLlmDriverLoop, task_id: u32) {
    let base_dma = 0x3000_0000u64 + u64::from(task_id) * 0x1_0000;
    let r1 = drv_loop
        .begin_task(task_id, 0x1234, 0x5600 + task_id as u16, base_dma, 0x4000)
        .unwrap();
    let r2 = drv_loop
        .advance_stage(
            &r1,
            AutonomousLoopStage::SourceSearch,
            digest_u32(task_id * 10 + 2),
        )
        .unwrap();
    let r3 = drv_loop
        .advance_stage(
            &r2,
            AutonomousLoopStage::SourcePatch,
            digest_u32(task_id * 10 + 3),
        )
        .unwrap();
    let r4 = drv_loop
        .advance_stage(
            &r3,
            AutonomousLoopStage::BuildSubmit,
            digest_u32(task_id * 10 + 4),
        )
        .unwrap();
    let r5 = drv_loop
        .advance_stage(
            &r4,
            AutonomousLoopStage::TestRun,
            digest_u32(task_id * 10 + 5),
        )
        .unwrap();
    let r6 = drv_loop
        .advance_stage(
            &r5,
            AutonomousLoopStage::DriverTrial,
            digest_u32(task_id * 10 + 6),
        )
        .unwrap();
    let _r7 = drv_loop
        .advance_stage(
            &r6,
            AutonomousLoopStage::DriverInstall,
            digest_u32(task_id * 10 + 7),
        )
        .unwrap();
}

fn sample_telemetry() -> CrnVtx30Telemetry {
    let sha = sha256_noalloc(b"CRANOS_P30_AUTONOMOUS_UPDATES_TRAY");
    let mut peer = [0u8; 16];
    peer.copy_from_slice(&sha[..16]);
    CrnVtx30Telemetry {
        all_4_simultaneous: true,
        network_disabled: true,
        recovery_immutable: true,
        autonomous_tasks_ok: 10,
        post_reboot_persisted_ok: 10,
        linux_builder_launches: 0,
        consecutive_promotions_ok: 10,
        torn_write_rollbacks_ok: 50,
        watchdog_rollbacks_ok: 50,
        invalid_probes_rejected: 1_000,
        tray_invocations_ok: 90,
        tray_spoofs_rejected: 30,
        workload_sha256: sha,
        peer_digest_lo: peer,
    }
}

fn valid_summary() -> VtxAutonomousLoopUpdatesTraySummary {
    VtxAutonomousLoopUpdatesTraySummary {
        real_linux_present: true,
        ovmf_present: true,
        arena_bytes_mid: 0,
        all_4_simultaneous: true,
        interactive_host_apic: 0,
        ovmf_host_apic: 1,
        autonomous_loop_host_apic: 2,
        kernel_update_host_apic: 3,
        interactive_vpid: 121,
        ovmf_vpid: 122,
        interactive_ok: true,
        ovmf_ok: true,
        ovmf_pid: 4001,
        interactive_p99_us: 610,
        interactive_budget_violations: 0,
        network_disabled: true,
        linux_builder_launches: 0,
        autonomous_tasks_ok: 10,
        post_reboot_persisted_ok: 10,
        invalid_probes_rejected: 1_000,
        unauthorized_accesses: 0,
        crnvtx30_receipt_ok: true,
        crnvtx30_tamper_rejected: true,
        consecutive_promotions_ok: 10,
        torn_write_rollbacks_ok: 50,
        watchdog_rollbacks_ok: 50,
        recovery_immutable: true,
        lost_stable_slots: 0,
        update_crash_trapped: true,
        tray_invocations_ok: 90,
        csd_negotiations_ok: 3,
        tray_spoofs_rejected: 30,
        csd_escalations_rejected: 20,
        leaked_app_slots: 0,
        leaked_tray_slots: 0,
        arena_bytes_after: 0,
    }
}

#[test]
fn vtx_autonomous_loop_updates_tray_end_to_end() {
    let key = sample_key();

    // 1. Track-F 10/10 offline autonomous USB peripheral driver cycles (0 Linux builders, offline!).
    let mut drv = VtxAutonomousLlmDriverLoop::new(key, true).unwrap();
    assert!(drv.network_disabled());
    for tid in 1..=VTX_MIN_AUTONOMOUS_DRIVER_TASKS {
        run_one_offline_driver_task(&mut drv, tid);
        // Verify driver persists and operates across simulated reboot with LLM UNLOADED!
        assert_eq!(drv.simulate_reboot_and_verify(tid, false), Ok(true));
        let dma_base = 0x3000_0000u64 + u64::from(tid) * 0x1_0000;
        drv.check_driver_dma_access(tid, dma_base, 4096).unwrap();
    }
    assert_eq!(drv.tasks_completed_ok, 10);
    assert_eq!(drv.post_reboot_persisted_ok, 10);
    assert_eq!(drv.linux_builder_launches, 0);
    assert_eq!(drv.installed_driver_count(), 10);

    // 2. Track-F 3-Gen Transactional Kernel Updates: 10 promotions + 100 torn/watchdog rollbacks!
    let rec_sha = digest_u32(1);
    let mut upd = VtxThreeGenKernelUpdateEngine::new(rec_sha, 64 * 1024 * 1024).unwrap();
    for g in 2..=(1 + u64::from(VTX_MIN_CONSECUTIVE_PROMOTIONS)) {
        let cand_sha = digest_u32(g as u32);
        upd.stage_candidate(g, cand_sha, 96 * 1024 * 1024, 2)
            .unwrap();
        upd.commit_durable_metadata(false).unwrap();
        assert_eq!(upd.boot_and_verify_candidate(cand_sha, true, false), Ok(g));
        assert!(upd.is_recovery_byte_immutable());
        assert_eq!(upd.stable().generation, g);
    }
    assert_eq!(upd.consecutive_promotions_ok, 10);
    let last_stable = *upd.stable();
    // 50 torn-write power-loss rollbacks + 50 hardware watchdog expiry rollbacks = 100/100!
    for i in 0..50u32 {
        let bad_sha = digest_u32(500 + i);
        upd.stage_candidate(100, bad_sha, 100 * 1024 * 1024, 1)
            .unwrap();
        assert_eq!(
            upd.commit_durable_metadata(true),
            Err(KernelUpdateError::TornWriteRolledBack)
        );
        assert_eq!(upd.active_slot, KernelGenSlot::Stable);
        assert_eq!(*upd.stable(), last_stable);

        upd.stage_candidate(100, bad_sha, 100 * 1024 * 1024, 1)
            .unwrap();
        upd.commit_durable_metadata(false).unwrap();
        assert_eq!(
            upd.boot_and_verify_candidate(bad_sha, true, true),
            Err(KernelUpdateError::WatchdogRollbackToStable)
        );
        assert_eq!(upd.active_slot, KernelGenSlot::Stable);
        assert_eq!(*upd.stable(), last_stable);
    }
    assert_eq!(upd.total_fault_rollbacks_ok(), 100);
    assert!(upd.is_recovery_byte_immutable());

    // 3. Multi-source app discovery & declarative system-bar tray + CSD borderless negotiation!
    let mut reg = VtxNativeAppTrayRegistry::new();
    let apps = [
        AppDiscoverySpec {
            app_id: 1,
            name_crc32: 0x1111_0001,
            source: AppSourceKind::NativeCranpose,
            binding: ContainerBindingPolicy::Any,
            csd_capable: true,
        },
        AppDiscoverySpec {
            app_id: 2,
            name_crc32: 0x2222_0002,
            source: AppSourceKind::LinuxContainer,
            binding: ContainerBindingPolicy::Shared(10),
            csd_capable: true,
        },
        AppDiscoverySpec {
            app_id: 3,
            name_crc32: 0x3333_0003,
            source: AppSourceKind::WindowsContainer,
            binding: ContainerBindingPolicy::Dedicated,
            csd_capable: false,
        },
    ];
    for a in apps {
        reg.register_app(a).unwrap();
        reg.register_tray_item(a.app_id, 100 + a.app_id, 0xABC0 + a.app_id, 4)
            .unwrap();
    }
    assert_eq!(
        reg.negotiate_csd_borderless(1, WindowDecorationMode::ClientSideBorderless),
        Ok(WindowDecorationMode::ClientSideBorderless)
    );
    assert_eq!(
        reg.negotiate_csd_borderless(2, WindowDecorationMode::ClientSideBorderless),
        Ok(WindowDecorationMode::ClientSideBorderless)
    );
    assert_eq!(
        reg.negotiate_csd_borderless(3, WindowDecorationMode::ClientSideBorderless),
        Err(AppTrayError::CsdPrivilegeEscalationDenied)
    );
    assert_eq!(
        reg.update_tray_item(3, 101, 0xDEAD, 2),
        Err(AppTrayError::CrossAppTraySpoofDenied)
    );
    assert_eq!(reg.invoke_tray_menu(101, 2), Ok(1));
    for a in apps {
        assert_eq!(reg.unregister_app(a.app_id), Ok(1));
    }
    assert_eq!(reg.active_app_count(), 0);
    assert_eq!(reg.active_tray_count(), 0);

    // 4. CRNVTX30 AEAD receipt + prefix-safe append_json_into + zero-alloc write_json_into!
    let telem = sample_telemetry();
    let mut sealer = CrnVtx30ReceiptSealer::new(key).unwrap();
    let mut rcpt = [0u8; CRNVTX30_RECEIPT_BYTES];
    sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
    assert_eq!(sealer.verify_receipt_noalloc(&rcpt), Ok(telem));
    assert_eq!(verify_crnvtx30_receipt_noalloc(&key, &rcpt), Ok(telem));
    for off in 0..CRNVTX30_RECEIPT_BYTES {
        let mut bad = rcpt;
        bad[off] ^= 0x01;
        assert!(verify_crnvtx30_receipt_noalloc(&key, &bad).is_err());
    }

    let sum = valid_summary();
    assert!(sum.verify());
    let mut jbuf = [0u8; 2048];
    let prefix = b"HDR30:";
    jbuf[..prefix.len()].copy_from_slice(prefix);
    let (a, d, r, total_len) =
        measure_allocs(|| sum.append_json_into(&mut jbuf, prefix.len()).unwrap());
    assert_eq!((a, d, r), (0, 0, 0));
    assert_eq!(&jbuf[..prefix.len()], prefix);
    let json = core::str::from_utf8(&jbuf[prefix.len()..total_len]).unwrap();
    assert!(json.contains("\"ok\": true"));
    assert!(json.contains("\"linux_builder_launches\": 0"));
    assert!(json.contains("\"consecutive_promotions_ok\": 10"));
    assert!(json.contains("\"recovery_immutable\": true"));
}

#[test]
fn vtx_autonomous_loop_updates_tray_zero_alloc_canary_12k() {
    let key = sample_key();
    let telem = sample_telemetry();
    let sum = valid_summary();

    let mut drv = VtxAutonomousLlmDriverLoop::new(key, true).unwrap();
    run_one_offline_driver_task(&mut drv, 1);

    let mut reg = VtxNativeAppTrayRegistry::new();
    reg.register_app(AppDiscoverySpec {
        app_id: 1,
        name_crc32: 0x1111_0001,
        source: AppSourceKind::NativeCranpose,
        binding: ContainerBindingPolicy::Any,
        csd_capable: true,
    })
    .unwrap();
    reg.register_tray_item(1, 101, 0xAAAA, 4).unwrap();

    let mut upd = VtxThreeGenKernelUpdateEngine::new(digest_u32(1), 64 * 1024 * 1024).unwrap();
    let mut sealer = CrnVtx30ReceiptSealer::new(key).unwrap();
    let mut rcpt = [0u8; CRNVTX30_RECEIPT_BYTES];
    let mut jbuf = [0u8; 2048];

    // 1,500 iterations x 9 steady-state ops = 13,500 ops at (0, 0, 0) heap allocations!
    let (a, d, r, total_ops) = measure_allocs(|| {
        let mut ops = 0usize;
        for i in 0..1_500u64 {
            drv.check_driver_dma_access(1, 0x3001_0000, 4096).unwrap();
            assert!(drv.check_driver_dma_access(1, 0x3001_4000, 4096).is_err());
            let _ = reg.invoke_tray_menu(101, (i % 4) as u8).unwrap();
            let _ = reg
                .negotiate_csd_borderless(1, WindowDecorationMode::ClientSideBorderless)
                .unwrap();
            upd.stage_candidate(2 + i, digest_u32(10 + i as u32), 64 * 1024 * 1024, 1)
                .unwrap();
            assert!(upd.commit_durable_metadata(true).is_err());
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
        "Phase 30 steady-state 13,500 ops must allocate 0 bytes"
    );
}

#[test]
fn vtx_autonomous_loop_updates_tray_adversarial_1250_plus_probes() {
    let key = sample_key();
    let mut probes = 0usize;

    // 1. Track-F Autonomous Driver Loop: 1,000+ forged-receipt, offline/builder, & DMA probes!
    assert_eq!(
        VtxAutonomousLlmDriverLoop::new(key, false).unwrap_err(),
        AutonomousLoopError::OfflineContractViolated
    );
    assert_eq!(
        VtxAutonomousLlmDriverLoop::new([0u8; 32], true).unwrap_err(),
        AutonomousLoopError::InvalidParams
    );
    let mut drv = VtxAutonomousLlmDriverLoop::new(key, true).unwrap();
    run_one_offline_driver_task(&mut drv, 1);
    run_one_offline_driver_task(&mut drv, 2);
    let active_r1 = drv
        .begin_task(3, 0x1234, 0x5603, 0x3003_0000, 0x4000)
        .unwrap();
    let mut forged = active_r1;
    forged.kernel_tag[0] ^= 0xFF;

    for i in 0..100u64 {
        // 1. Forged kernel receipt rejected.
        assert_eq!(
            drv.advance_stage(&forged, AutonomousLoopStage::SourceSearch, digest_u32(77)),
            Err(AutonomousLoopError::ForgedReceiptRejected)
        );
        // 2. Out-of-order stage jump (HardwareInspect -> DriverInstall) rejected.
        assert_eq!(
            drv.advance_stage(
                &active_r1,
                AutonomousLoopStage::DriverInstall,
                digest_u32(78)
            ),
            Err(AutonomousLoopError::OutOfOrderStage)
        );
        // 3. Linux builder VM launch forbidden.
        assert_eq!(
            drv.attempt_linux_builder_launch(),
            Err(AutonomousLoopError::LinuxBuilderForbidden)
        );
        // 4. Network egress forbidden while offline.
        assert_eq!(
            drv.attempt_network_egress(),
            Err(AutonomousLoopError::OfflineContractViolated)
        );
        // 5. Post-reboot verify rejected if LLM model is still loaded!
        assert_eq!(
            drv.simulate_reboot_and_verify(1, true),
            Err(AutonomousLoopError::LlmMustBeUnloadedForRebootVerify)
        );
        // 6. Out-of-bounds DMA above driver 1's window.
        assert_eq!(
            drv.check_driver_dma_access(1, 0x3001_4000 + i * 64, 64),
            Err(AutonomousLoopError::UnauthorizedDmaAccess)
        );
        // 7. Cross-driver DMA snooping (driver 1 -> driver 2's DMA range).
        assert_eq!(
            drv.check_driver_dma_access(1, 0x3002_0000 + (i & 15) * 64, 64),
            Err(AutonomousLoopError::UnauthorizedDmaAccess)
        );
        // 8. Uninstalled driver DMA access rejected.
        assert_eq!(
            drv.check_driver_dma_access(99, 0x3001_0000, 64),
            Err(AutonomousLoopError::DriverNotInstalled)
        );
        // 9. Overflow DMA length rejected.
        assert_eq!(
            drv.check_driver_dma_access(1, u64::MAX - 16, 64),
            Err(AutonomousLoopError::UnauthorizedDmaAccess)
        );
        // 10. Concurrent second task rejected while task 3 is active.
        assert_eq!(
            drv.begin_task(50 + i as u32, 0x1234, 0x9999, 0x4000_0000, 0x4000),
            Err(AutonomousLoopError::TaskAlreadyActive)
        );
        probes += 10;
    }
    assert!(drv.invalid_probes_rejected >= VTX_MIN_AUTONOMOUS_INVALID_PROBES);
    assert_eq!(drv.unauthorized_accesses, 0);
    assert_eq!(drv.linux_builder_launches, 0);
    drv.rollback_active_task().unwrap();
    probes += 2;

    // 2. 3-Gen Kernel Update Engine fail-closed contract checks.
    assert_eq!(
        VtxThreeGenKernelUpdateEngine::new(digest_u32(1), VTX_KERNEL_SLOT_MAX_BYTES + 1),
        Err(KernelUpdateError::ImageSizeContractViolated)
    );
    let mut upd = VtxThreeGenKernelUpdateEngine::new(digest_u32(1), 64 * 1024 * 1024).unwrap();
    assert_eq!(
        upd.attempt_mutate_recovery(),
        Err(KernelUpdateError::RecoverySlotImmutable)
    );
    assert_eq!(
        upd.stage_candidate(2, digest_u32(2), VTX_KERNEL_SLOT_MAX_BYTES + 4096, 1),
        Err(KernelUpdateError::ImageSizeContractViolated)
    );
    assert_eq!(
        upd.stage_candidate(1, digest_u32(2), 64 * 1024 * 1024, 1),
        Err(KernelUpdateError::RollbackGenerationViolation)
    );
    // Boot trial BEFORE durable metadata commit MUST fail closed!
    upd.stage_candidate(2, digest_u32(2), 64 * 1024 * 1024, 1)
        .unwrap();
    assert_eq!(
        upd.boot_and_verify_candidate(digest_u32(2), true, false),
        Err(KernelUpdateError::MetadataNotCommitted)
    );
    upd.commit_durable_metadata(false).unwrap();
    // Mismatched booted SHA-256 reverts Candidate -> Stable!
    assert_eq!(
        upd.boot_and_verify_candidate(digest_u32(999), true, false),
        Err(KernelUpdateError::PromotionVerificationFailed)
    );
    assert_eq!(upd.active_slot, KernelGenSlot::Stable);
    probes += 6;

    // 3. Tray spoofing & CSD privilege escalation probes.
    let mut reg = VtxNativeAppTrayRegistry::new();
    reg.register_app(AppDiscoverySpec {
        app_id: 1,
        name_crc32: 0x1111,
        source: AppSourceKind::NativeCranpose,
        binding: ContainerBindingPolicy::Any,
        csd_capable: true,
    })
    .unwrap();
    reg.register_app(AppDiscoverySpec {
        app_id: 2,
        name_crc32: 0x2222,
        source: AppSourceKind::WindowsContainer,
        binding: ContainerBindingPolicy::Dedicated,
        csd_capable: false,
    })
    .unwrap();
    reg.register_tray_item(1, 101, 0xCAFE, 2).unwrap();
    for _ in 0..20 {
        assert_eq!(
            reg.update_tray_item(2, 101, 0xBAD0, 1),
            Err(AppTrayError::CrossAppTraySpoofDenied)
        );
        assert_eq!(
            reg.negotiate_csd_borderless(2, WindowDecorationMode::ClientSideBorderless),
            Err(AppTrayError::CsdPrivilegeEscalationDenied)
        );
        probes += 2;
    }
    assert_eq!(
        reg.invoke_tray_menu(101, 2),
        Err(AppTrayError::MenuIndexOutOfBounds)
    );
    probes += 1;

    // 4. Every-byte 160 B CRNVTX30 AEAD receipt tamper + 32 B key tamper + short slices!
    let telem = sample_telemetry();
    let mut sealer = CrnVtx30ReceiptSealer::new(key).unwrap();
    let mut rcpt = [0u8; CRNVTX30_RECEIPT_BYTES];
    sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
    for off in 0..CRNVTX30_RECEIPT_BYTES {
        let mut t = rcpt;
        t[off] ^= 0x20;
        assert!(verify_crnvtx30_receipt_noalloc(&key, &t).is_err());
        probes += 1;
    }
    for key_off in 0..32usize {
        let mut bad_k = key;
        bad_k[key_off] ^= 0x80;
        assert_eq!(
            verify_crnvtx30_receipt_noalloc(&bad_k, &rcpt),
            Err(Receipt30Error::CryptoAuthFailed)
        );
        probes += 1;
    }
    for short in [0usize, 16, 64, 128, 159] {
        assert_eq!(
            verify_crnvtx30_receipt_noalloc(&key, &rcpt[..short]),
            Err(Receipt30Error::BufferTooSmall)
        );
        probes += 1;
    }

    // 5. 35 single-field fail-closed summary mutations + short JSON buffer probe.
    let base = valid_summary();
    assert!(base.verify());
    type SumMut = (&'static str, fn(&mut VtxAutonomousLoopUpdatesTraySummary));
    let muts: [SumMut; 35] = [
        ("arena_mid", |s| s.arena_bytes_mid = 4096),
        ("all_4_sim", |s| s.all_4_simultaneous = false),
        ("dup_apic_01", |s| {
            s.ovmf_host_apic = s.interactive_host_apic
        }),
        ("dup_apic_02", |s| {
            s.autonomous_loop_host_apic = s.interactive_host_apic
        }),
        ("dup_apic_03", |s| {
            s.kernel_update_host_apic = s.interactive_host_apic
        }),
        ("dup_apic_23", |s| {
            s.kernel_update_host_apic = s.autonomous_loop_host_apic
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
        ("net_enabled", |s| s.network_disabled = false),
        ("lin_builder", |s| s.linux_builder_launches = 1),
        ("auto_tasks", |s| s.autonomous_tasks_ok = 9),
        ("post_reboot", |s| s.post_reboot_persisted_ok = 9),
        ("inv_probes", |s| s.invalid_probes_rejected = 999),
        ("unauth", |s| s.unauthorized_accesses = 1),
        ("rcpt_ok", |s| s.crnvtx30_receipt_ok = false),
        ("rcpt_tamper", |s| s.crnvtx30_tamper_rejected = false),
        ("consec_promo", |s| s.consecutive_promotions_ok = 9),
        ("torn_rb", |s| s.torn_write_rollbacks_ok = 49),
        ("wd_rb", |s| s.watchdog_rollbacks_ok = 49),
        ("rec_mut", |s| s.recovery_immutable = false),
        ("lost_stable", |s| s.lost_stable_slots = 1),
        ("upd_crash", |s| s.update_crash_trapped = false),
        ("tray_inv", |s| s.tray_invocations_ok = 59),
        ("csd_neg", |s| s.csd_negotiations_ok = 2),
        ("tray_spoof", |s| s.tray_spoofs_rejected = 19),
        ("leaked_app", |s| s.leaked_app_slots = 1),
        ("leaked_tray", |s| s.leaked_tray_slots = 1),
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
fn bench_vtx_autonomous_loop_updates_tray_abab_throughput() {
    const ITERS: usize = 15_000;
    let key = sample_key();
    let telem = sample_telemetry();
    let sum = valid_summary();

    let run_zero_alloc = || -> (u128, usize, u64) {
        let mut drv = VtxAutonomousLlmDriverLoop::new(key, true).unwrap();
        run_one_offline_driver_task(&mut drv, 1);
        let upd = VtxThreeGenKernelUpdateEngine::new(digest_u32(1), 64 * 1024 * 1024).unwrap();
        let mut reg = VtxNativeAppTrayRegistry::new();
        reg.register_app(AppDiscoverySpec {
            app_id: 1,
            name_crc32: 0x1111,
            source: AppSourceKind::NativeCranpose,
            binding: ContainerBindingPolicy::Any,
            csd_capable: true,
        })
        .unwrap();
        reg.register_tray_item(1, 101, 0xAAAA, 4).unwrap();
        let mut sealer = CrnVtx30ReceiptSealer::new(key).unwrap();
        let mut rcpt = [0u8; CRNVTX30_RECEIPT_BYTES];
        let mut jbuf = [0u8; 2048];
        let mut checksum = 0x3030_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 0..ITERS as u64 {
                drv.check_driver_dma_access(1, 0x3001_0000, 4096).unwrap();
                let owner = reg.invoke_tray_menu(101, (i % 4) as u8).unwrap();
                let imm = u64::from(upd.is_recovery_byte_immutable());
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let info = sealer.verify_receipt_noalloc(&rcpt).unwrap();
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ u64::from(owner)
                    ^ imm
                    ^ u64::from(info.autonomous_tasks_ok)
                    ^ (jn as u64);
            }
        });
        black_box(checksum);
        (t0.elapsed().as_nanos(), allocs, checksum)
    };

    let run_naive_alloc = || -> (u128, usize, u64) {
        let mut drv = VtxAutonomousLlmDriverLoop::new(key, true).unwrap();
        run_one_offline_driver_task(&mut drv, 1);
        let upd = VtxThreeGenKernelUpdateEngine::new(digest_u32(1), 64 * 1024 * 1024).unwrap();
        let mut reg = VtxNativeAppTrayRegistry::new();
        reg.register_app(AppDiscoverySpec {
            app_id: 1,
            name_crc32: 0x1111,
            source: AppSourceKind::NativeCranpose,
            binding: ContainerBindingPolicy::Any,
            csd_capable: true,
        })
        .unwrap();
        reg.register_tray_item(1, 101, 0xAAAA, 4).unwrap();
        let mut sealer = CrnVtx30ReceiptSealer::new(key).unwrap();
        let mut checksum = 0x3030_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 0..ITERS as u64 {
                drv.check_driver_dma_access(1, 0x3001_0000, 4096).unwrap();
                let owner = reg.invoke_tray_menu(101, (i % 4) as u8).unwrap();
                let imm = u64::from(upd.is_recovery_byte_immutable());
                let mut rcpt = [0u8; CRNVTX30_RECEIPT_BYTES];
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let rcpt_vec = rcpt.to_vec();
                let info = verify_crnvtx30_receipt_noalloc(&key, &rcpt_vec).unwrap();
                let mut jbuf = vec![0u8; 2048];
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                let json_owned = String::from_utf8(jbuf[..jn].to_vec()).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ u64::from(owner)
                    ^ imm
                    ^ u64::from(info.autonomous_tasks_ok)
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
        "Phase 30 ABAB ({ITERS} cycles x 6 ops [DMA+Tray+3Gen+CRNVTX30 AEAD+JSON], checksum=0x{c_a1:016x}): \
zero-alloc A=({a1}ns/{a2}ns, {mean_a_ns:.1}ns/cycle, allocs={al_a1}/{al_a2}) vs \
naive-alloc B=({b1}ns/{b2}ns, {mean_b_ns:.1}ns/cycle, allocs={al_b1}/{al_b2}), speedup={speedup:.2}x"
    );
    assert!(
        a1 + a2 < b1 + b2,
        "Zero-alloc cached-cipher path must outperform naive allocating baseline"
    );
}
