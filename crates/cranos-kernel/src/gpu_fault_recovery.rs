#![forbid(unsafe_code)]
//! Kernel-side GPU fault containment diagnostics and bounded zero-leak self-test endpoints.

use alloc::string::String;

use crate::cpu;
use crate::sync::SpinMutex;
use cranos_runtime::gpu_fault_recovery::{
    ContainmentAction, FaultRecoveryConfig, FaultRecoveryError, GpuClientRole, GpuEngine,
    GpuFaultController, GpuFaultKind,
};
use cranos_runtime::gpu_vas::{
    GpuAccessKind, GpuClientId, GpuMapFlags, GpuMapRequest, GpuMemAperture, GpuPageSize,
    GpuPhysSpan, GpuVasConfig, GpuVasError, GpuVasManager,
};
use cranos_runtime::kernel_hda_i2c_pci_boot_hotpath::{
    GpuFaultSelftestMetrics, write_gpu_fault_selftest_err_json_into,
    write_gpu_fault_selftest_ok_json_into,
};

static FAULT_CTRL: SpinMutex<Option<GpuFaultController>> = SpinMutex::new(None);

fn with_fault_controller<R>(f: impl FnOnce(&mut GpuFaultController) -> R) -> R {
    let mut guard = FAULT_CTRL.lock();
    let ctrl = guard.get_or_insert_with(GpuFaultController::default);
    f(ctrl)
}

/// Returns a read-only JSON status snapshot of live GPU fault containment, quarantine counts,
/// per-role submission watchdog budgets, and the fixed-capacity fault ring ledger.
pub fn status_json() -> String {
    let now_ns = cpu::now_nanos();
    with_fault_controller(|ctrl| ctrl.status_json(now_ns))
}

/// Runs an isolated, bounded kernel-space verification of per-client GPU fault containment,
/// two-phase TLB-fenced reclamation, watchdog preemption, 3-strike quarantine, and zero-leak
/// sibling preservation without mutating live hardware or the global fault ledger.
pub fn run_selftest_json() -> String {
    match run_selftest_inner() {
        Ok(report) => report,
        Err(err) => {
            let mut out = String::with_capacity(96);
            write_gpu_fault_selftest_err_json_into(err, &mut out);
            out
        }
    }
}

fn run_selftest_inner() -> Result<String, &'static str> {
    const MIB: u64 = 1024 * 1024;
    const KIB: u64 = 1024;
    let pool_base = 0x0800_0000u64;
    let pool_pages = 8u64;

    let mut vas = GpuVasManager::new(GpuVasConfig::default())
        .map_err(|_| "vas init failed")?
        .with_pdb_pool(pool_base, pool_base + pool_pages * 4 * KIB)
        .map_err(|_| "pdb pool init failed")?;
    let mut ctrl = GpuFaultController::new(FaultRecoveryConfig::default())
        .map_err(|_| "fault controller init failed")?;

    let compositor = GpuClientId::new(1).map_err(|_| "client id")?;
    let llm = GpuClientId::new(2).map_err(|_| "client id")?;
    let hostile = GpuClientId::new(3).map_err(|_| "client id")?;
    let innocent = GpuClientId::new(4).map_err(|_| "client id")?;

    let mut now_ns = 1_000_000_000u64;
    let (vas_comp, _) = vas
        .create_vas_from_pool(compositor, "selftest-compositor")
        .map_err(|_| "compositor vas")?;
    let (vas_llm, _) = vas
        .create_vas_from_pool(llm, "selftest-llm")
        .map_err(|_| "llm vas")?;
    ctrl.register_client(
        compositor,
        vas_comp,
        GpuClientRole::DesktopCompositor,
        now_ns,
    )
    .map_err(|_| "register compositor")?;
    ctrl.register_client(llm, vas_llm, GpuClientRole::LlmCompute, now_ns)
        .map_err(|_| "register llm")?;

    let comp_buf = vas
        .map_auto(&GpuMapRequest {
            vas_id: vas_comp,
            phys: GpuPhysSpan::new(GpuMemAperture::Vram, 0x1000_0000, 2 * MIB)
                .map_err(|_| "comp span")?,
            page_size: GpuPageSize::Page2M,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        })
        .map_err(|_| "map compositor")?;
    let llm_buf = vas
        .map_auto(&GpuMapRequest {
            vas_id: vas_llm,
            phys: GpuPhysSpan::new(GpuMemAperture::Vram, 0x1020_0000, 2 * MIB)
                .map_err(|_| "llm span")?,
            page_size: GpuPageSize::Page2M,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        })
        .map_err(|_| "map llm")?;

    // Check 1: Xid 31 on hostile client quarantines VRAM/PDB until TLB flush and preserves siblings.
    let hostile_span =
        GpuPhysSpan::new(GpuMemAperture::Vram, 0x1040_0000, 2 * MIB).map_err(|_| "hostile span")?;
    let (vas_h1, _) = vas
        .create_vas_from_pool(hostile, "selftest-hostile-1")
        .map_err(|_| "hostile vas 1")?;
    ctrl.register_client(hostile, vas_h1, GpuClientRole::NativeShaderClient, now_ns)
        .map_err(|_| "register hostile 1")?;
    let h1_buf = vas
        .map_auto(&GpuMapRequest {
            vas_id: vas_h1,
            phys: hostile_span,
            page_size: GpuPageSize::Page2M,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        })
        .map_err(|_| "map hostile 1")?;
    let sub_comp = ctrl
        .submit(
            &mut vas,
            compositor,
            &[(comp_buf.gpu_va, 4096, GpuAccessKind::Write)],
            now_ns,
            None,
        )
        .map_err(|_| "submit compositor")?;
    let _sub_h1 = ctrl
        .submit(
            &mut vas,
            hostile,
            &[(h1_buf.gpu_va, 4096, GpuAccessKind::Write)],
            now_ns,
            None,
        )
        .map_err(|_| "submit hostile 1")?;

    let out1 = ctrl
        .handle_fault_begin(
            &mut vas,
            Some(hostile),
            GpuFaultKind::Xid31MmuPageFault {
                faulting_va: h1_buf.gpu_va + 2 * MIB,
                access: GpuAccessKind::Write,
                engine: GpuEngine::Graphics,
            },
            now_ns,
        )
        .map_err(|_| "handle xid31")?;
    if out1.siblings_preserved != 2 {
        return Err("siblings were not preserved on xid31");
    }
    let ticket1 = *out1
        .pending_tlb_tickets
        .first()
        .ok_or("missing xid31 tlb ticket")?;
    // Premature reuse of hostile VRAM before TLB flush must fail closed.
    if !matches!(
        vas.map_auto(&GpuMapRequest {
            vas_id: vas_llm,
            phys: hostile_span,
            page_size: GpuPageSize::Page2M,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        }),
        Err(GpuVasError::PhysicalRangeQuarantined { .. })
    ) {
        return Err("tlb quarantine did not block premature reuse");
    }
    let rec1 = ctrl
        .confirm_fault_tlb_invalidate(&mut vas, ticket1)
        .map_err(|_| "confirm xid31 tlb")?;
    if rec1.reclaimed_phys_bytes != 2 * MIB || !rec1.reclaimed_pdb {
        return Err("xid31 reclaim accounting mismatch");
    }
    ctrl.complete_submission(compositor, sub_comp)
        .map_err(|_| "compositor fence completion failed")?;

    // Check 2: Watchdog preemption on hung hostile client (strike 2) preserves LLM compute sibling.
    now_ns += 1_000_000;
    let (vas_h2, _) = vas
        .create_vas_from_pool(hostile, "selftest-hostile-2")
        .map_err(|_| "hostile vas 2")?;
    ctrl.register_client(hostile, vas_h2, GpuClientRole::NativeShaderClient, now_ns)
        .map_err(|_| "register hostile 2")?;
    let h2_buf = vas
        .map_auto(&GpuMapRequest {
            vas_id: vas_h2,
            phys: hostile_span,
            page_size: GpuPageSize::Page2M,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        })
        .map_err(|_| "map hostile 2")?;
    let sub_llm = ctrl
        .submit(
            &mut vas,
            llm,
            &[(llm_buf.gpu_va, 4096, GpuAccessKind::Write)],
            now_ns,
            None,
        )
        .map_err(|_| "submit llm")?;
    let _sub_hung = ctrl
        .submit(
            &mut vas,
            hostile,
            &[(h2_buf.gpu_va, 4096, GpuAccessKind::Execute)],
            now_ns,
            None,
        )
        .map_err(|_| "submit hung")?;
    now_ns += 300_000_000; // > 250 ms shader deadline, < 2000 ms LLM deadline
    let wd = ctrl.poll_watchdog_and_confirm(&mut vas, now_ns);
    if wd.len() != 1 || wd[0].siblings_preserved != 2 {
        return Err("watchdog preemption mismatch");
    }
    ctrl.complete_submission(llm, sub_llm)
        .map_err(|_| "llm fence completion failed after sibling hang")?;

    // Check 3: 3rd strike quarantines hostile client while unrelated innocent client succeeds.
    now_ns += 1_000_000;
    let (vas_h3, _) = vas
        .create_vas_from_pool(hostile, "selftest-hostile-3")
        .map_err(|_| "hostile vas 3")?;
    ctrl.register_client(hostile, vas_h3, GpuClientRole::NativeShaderClient, now_ns)
        .map_err(|_| "register hostile 3")?;
    let out3 = ctrl
        .handle_fault_and_confirm(
            &mut vas,
            Some(hostile),
            GpuFaultKind::Xid13GraphicsException {
                engine: GpuEngine::Graphics,
                detail: 0xDEAD,
            },
            now_ns,
        )
        .map_err(|_| "handle strike 3")?;
    if !matches!(
        out3.record.action,
        ContainmentAction::QuarantineClient {
            strike_count: 3,
            ..
        }
    ) {
        return Err("3rd strike did not trigger quarantine");
    }
    let (vas_tmp, _) = vas
        .create_vas_from_pool(hostile, "selftest-hostile-blocked")
        .map_err(|_| "tmp vas")?;
    if !matches!(
        ctrl.register_client(hostile, vas_tmp, GpuClientRole::NativeShaderClient, now_ns),
        Err(FaultRecoveryError::ClientQuarantined { .. })
    ) {
        return Err("quarantined client was not blocked");
    }
    let _ = vas.destroy_vas(vas_tmp).map_err(|_| "destroy tmp vas")?;

    // Innocent sibling opens VAS & completes work normally (zero global poisoning).
    let (vas_inn, _) = vas
        .create_vas_from_pool(innocent, "selftest-innocent")
        .map_err(|_| "innocent vas")?;
    ctrl.register_client(innocent, vas_inn, GpuClientRole::VenusGuest, now_ns)
        .map_err(|_| "register innocent")?;
    let inn_buf = vas
        .map_auto(&GpuMapRequest {
            vas_id: vas_inn,
            phys: hostile_span,
            page_size: GpuPageSize::Page2M,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        })
        .map_err(|_| "map innocent")?;
    let sub_inn = ctrl
        .submit(
            &mut vas,
            innocent,
            &[(inn_buf.gpu_va, 4096, GpuAccessKind::Write)],
            now_ns,
            None,
        )
        .map_err(|_| "submit innocent")?;
    ctrl.complete_submission(innocent, sub_inn)
        .map_err(|_| "complete innocent")?;

    // Clean teardown of remaining live test clients -> verify zero leaks.
    ctrl.unregister_client(compositor)
        .map_err(|_| "unregister compositor")?;
    ctrl.unregister_client(llm).map_err(|_| "unregister llm")?;
    ctrl.unregister_client(innocent)
        .map_err(|_| "unregister innocent")?;
    let _ = vas.destroy_vas(vas_comp).map_err(|_| "destroy comp")?;
    let _ = vas.destroy_vas(vas_llm).map_err(|_| "destroy llm")?;
    let _ = vas.destroy_vas(vas_inn).map_err(|_| "destroy inn")?;

    let vas_snap = vas.summary();
    let ctrl_snap = ctrl.summary(now_ns);
    let free_pdbs = vas.pdb_pool_available_pages().unwrap_or(0);
    if vas_snap.active_vases != 0
        || vas_snap.total_active_phys_leases != 0
        || vas_snap.total_quarantined_phys_leases != 0
        || vas_snap.pending_tlb_tickets != 0
        || free_pdbs != pool_pages
        || ctrl_snap.pending_tlb_reclaims != 0
    {
        return Err("non-zero resource leak detected after selftest");
    }

    let mut out = String::with_capacity(256);
    write_gpu_fault_selftest_ok_json_into(
        GpuFaultSelftestMetrics {
            checks_passed: 5,
            siblings_preserved: 2,
            faults_contained: ctrl_snap.total_faults,
            quarantined_clients: ctrl_snap.quarantined_clients,
            watchdog_timeouts: ctrl_snap.total_watchdog_timeouts,
            reclaimed_phys_bytes: ctrl_snap.total_reclaimed_phys_bytes,
            reclaimed_pdbs: ctrl_snap.total_reclaimed_pdbs,
        },
        &mut out,
    );
    Ok(out)
}
