use cranos_runtime::gpu_fault_recovery::{
    ContainmentAction, DEADLINE_DESKTOP_COMPOSITOR_NS, DEADLINE_LLM_COMPUTE_NS,
    DEADLINE_NATIVE_SHADER_NS, DEADLINE_VENUS_GUEST_NS, FaultRecoveryConfig, FaultRecoveryError,
    GpuClientRole, GpuEngine, GpuFaultController, GpuFaultKind, MAX_FAULT_RECORDS,
};
use cranos_runtime::gpu_vas::{
    GpuAccessKind, GpuClientId, GpuMapFlags, GpuMapRequest, GpuMemAperture, GpuPageSize,
    GpuPhysSpan, GpuVasConfig, GpuVasError, GpuVasManager,
};

const MIB: u64 = 1024 * 1024;
const KIB: u64 = 1024;

#[test]
fn xid_classification_and_containment_matrix_across_all_codes_and_roles() {
    let mut vas = GpuVasManager::new(GpuVasConfig::default())
        .unwrap()
        .with_pdb_pool(0x0400_0000, 0x0410_0000)
        .unwrap();
    let mut ctrl = GpuFaultController::new(FaultRecoveryConfig::default()).unwrap();

    // Verify raw Xid decoding for all 7 supported hardware codes plus unknown rejection.
    let decoded = [
        (13u32, GpuEngine::Graphics, 0u64, 0x100u32),
        (31, GpuEngine::Graphics, 0x10_2000_9000, 0),
        (32, GpuEngine::HostFifo, 0, 0x22),
        (43, GpuEngine::Graphics, 0, 0),
        (45, GpuEngine::CopyEngine, 0, 0),
        (69, GpuEngine::Graphics, 0, 0xC5C0),
        (79, GpuEngine::Bus, 0, 0xFFFF),
    ];
    for &(code, engine, va, detail) in &decoded {
        let kind = GpuFaultKind::from_raw_xid(code, engine, va, GpuAccessKind::Write, detail)
            .expect("supported Xid must decode");
        assert_eq!(kind.xid_code(), Some(code));
        assert_eq!(kind.is_device_wide(), code == 79);
        assert_eq!(kind.faulting_va(), (code == 31).then_some(va));
    }
    assert_eq!(
        GpuFaultKind::from_raw_xid(999, GpuEngine::Graphics, 0, GpuAccessKind::Read, 0),
        None
    );

    // Check role deadlines match policy budgets.
    assert_eq!(
        GpuClientRole::DesktopCompositor.default_deadline_ns(),
        DEADLINE_DESKTOP_COMPOSITOR_NS
    );
    assert_eq!(
        GpuClientRole::NativeShaderClient.default_deadline_ns(),
        DEADLINE_NATIVE_SHADER_NS
    );
    assert_eq!(
        GpuClientRole::VenusGuest.default_deadline_ns(),
        DEADLINE_VENUS_GUEST_NS
    );
    assert_eq!(
        GpuClientRole::LlmCompute.default_deadline_ns(),
        DEADLINE_LLM_COMPUTE_NS
    );

    // Exercise every per-client Xid (13, 31, 32, 43, 45, 69) across all 4 client roles.
    let roles = [
        GpuClientRole::DesktopCompositor,
        GpuClientRole::VenusGuest,
        GpuClientRole::NativeShaderClient,
        GpuClientRole::LlmCompute,
    ];
    let per_client_xids = [13u32, 31, 32, 43, 45, 69];
    let mut now_ns = 10_000_000_000u64;
    let mut next_cid = 10u64;

    // Keep one persistent healthy sibling alive throughout the matrix check.
    let sibling = GpuClientId::new(1).unwrap();
    let (sib_vas, _) = vas.create_vas_from_pool(sibling, "matrix-sibling").unwrap();
    ctrl.register_client(sibling, sib_vas, GpuClientRole::DesktopCompositor, now_ns)
        .unwrap();
    let sib_buf = vas
        .map_auto(&GpuMapRequest {
            vas_id: sib_vas,
            phys: GpuPhysSpan::new(GpuMemAperture::Vram, 0x2000_0000, 2 * MIB).unwrap(),
            page_size: GpuPageSize::Page2M,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        })
        .unwrap();

    for role in roles {
        for &code in &per_client_xids {
            let cid = GpuClientId::new(next_cid).unwrap();
            next_cid += 1;
            let (vid, _) = vas.create_vas_from_pool(cid, role.as_str()).unwrap();
            ctrl.register_client(cid, vid, role, now_ns).unwrap();
            let _buf = vas
                .map_auto(&GpuMapRequest {
                    vas_id: vid,
                    phys: GpuPhysSpan::new(GpuMemAperture::Vram, 0x2100_0000, 64 * KIB).unwrap(),
                    page_size: GpuPageSize::Page64K,
                    flags: GpuMapFlags::read_write(0),
                    allow_shared_ro: false,
                })
                .unwrap();

            let fault = GpuFaultKind::from_raw_xid(
                code,
                GpuEngine::Graphics,
                0x10_2000_4000,
                GpuAccessKind::Write,
                0xC5C0,
            )
            .unwrap();
            let predicted = ctrl
                .classify_action(Some(cid), Some(vid), fault, now_ns)
                .unwrap();
            assert_eq!(
                predicted,
                ContainmentAction::KillClientChannel {
                    client_id: cid,
                    vas_id: vid,
                    preserve_siblings: true,
                    preserve_scanout: true,
                }
            );

            let outcome = ctrl
                .handle_fault_and_confirm(&mut vas, Some(cid), fault, now_ns)
                .unwrap();
            assert_eq!(outcome.record.action, predicted);
            assert_eq!(outcome.siblings_preserved, 1);
            assert_eq!(outcome.record.reclaimed_phys_bytes, 64 * KIB);
            assert_eq!(outcome.record.reclaimed_pdbs, 1);
            assert!(!ctrl.is_client_active(cid));
            assert!(ctrl.is_client_active(sibling));
            now_ns += 1_000_000;
        }
    }

    // Sibling still submits and completes cleanly after 24 per-client faults.
    let sib_sub = ctrl
        .submit(
            &mut vas,
            sibling,
            &[(sib_buf.gpu_va, 4096, GpuAccessKind::Write)],
            now_ns,
            None,
        )
        .unwrap();
    ctrl.complete_submission(sibling, sib_sub).unwrap();

    // Bus-level hardware loss (Xid 79): structured device reset without panicking, preserving fallback.
    let xid79 = GpuFaultKind::Xid79FallenOffBus { detail: 0x00FF };
    assert_eq!(
        ctrl.classify_action(None, None, xid79, now_ns).unwrap(),
        ContainmentAction::ResetDeviceAndPreserveFallback {
            affected_clients: 1,
            fallback_display_active: true,
        }
    );
    let bus_out = ctrl
        .handle_fault_begin(&mut vas, None, xid79, now_ns)
        .unwrap();
    assert!(ctrl.is_device_lost());
    assert_eq!(bus_out.pending_tlb_tickets.len(), 1);
    // New client registration blocked while device reset is in progress.
    let (blocked_vas, _) = vas
        .create_vas_from_pool(GpuClientId(999), "blocked")
        .unwrap();
    assert_eq!(
        ctrl.register_client(
            GpuClientId(999),
            blocked_vas,
            GpuClientRole::NativeShaderClient,
            now_ns
        ),
        Err(FaultRecoveryError::DeviceLost)
    );
    vas.destroy_vas(blocked_vas).unwrap();

    // Completing bus reset confirms all pending TLB tickets and restores normal operation.
    let reset_rec = ctrl.confirm_device_reset(&mut vas).unwrap();
    assert!(!ctrl.is_device_lost());
    assert_eq!(reset_rec.confirmed_tickets, 1);
    assert_eq!(reset_rec.reclaimed_phys_bytes, 2 * MIB);
    assert_eq!(reset_rec.reclaimed_pdbs, 1);

    let snap = vas.summary();
    assert_eq!(snap.active_vases, 0);
    assert_eq!(snap.total_active_phys_leases, 0);
    assert_eq!(snap.total_quarantined_phys_leases, 0);
    assert_eq!(snap.pending_tlb_tickets, 0);
}

#[test]
fn watchdog_timeout_preempts_hung_client_while_healthy_siblings_complete_uninterrupted() {
    let pool_base = 0x0500_0000u64;
    let pool_pages = 8u64;
    let mut vas = GpuVasManager::new(GpuVasConfig::default())
        .unwrap()
        .with_pdb_pool(pool_base, pool_base + pool_pages * 4 * KIB)
        .unwrap();
    let mut ctrl = GpuFaultController::new(FaultRecoveryConfig::default()).unwrap();

    let comp = GpuClientId::new(1).unwrap();
    let venus = GpuClientId::new(2).unwrap();
    let llm = GpuClientId::new(3).unwrap();
    let hung = GpuClientId::new(4).unwrap();

    let t0 = 5_000_000_000u64;
    let (v_comp, _) = vas.create_vas_from_pool(comp, "desktop").unwrap();
    let (v_venus, _) = vas.create_vas_from_pool(venus, "venus").unwrap();
    let (v_llm, _) = vas.create_vas_from_pool(llm, "llm").unwrap();
    let (v_hung, _) = vas.create_vas_from_pool(hung, "hung-shader").unwrap();

    ctrl.register_client(comp, v_comp, GpuClientRole::DesktopCompositor, t0)
        .unwrap();
    ctrl.register_client(venus, v_venus, GpuClientRole::VenusGuest, t0)
        .unwrap();
    ctrl.register_client(llm, v_llm, GpuClientRole::LlmCompute, t0)
        .unwrap();
    ctrl.register_client(hung, v_hung, GpuClientRole::NativeShaderClient, t0)
        .unwrap();

    let map_vram = |vas: &mut GpuVasManager, vid, pa| {
        vas.map_auto(&GpuMapRequest {
            vas_id: vid,
            phys: GpuPhysSpan::new(GpuMemAperture::Vram, pa, 2 * MIB).unwrap(),
            page_size: GpuPageSize::Page2M,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        })
        .unwrap()
    };
    let h_comp = map_vram(&mut vas, v_comp, 0x3000_0000);
    let h_venus = map_vram(&mut vas, v_venus, 0x3020_0000);
    let h_llm = map_vram(&mut vas, v_llm, 0x3040_0000);
    let h_hung = map_vram(&mut vas, v_hung, 0x3060_0000);

    // Reject oversized custom deadline exceeding the client role's budget.
    assert_eq!(
        ctrl.submit(
            &mut vas,
            hung,
            &[(h_hung.gpu_va, 4096, GpuAccessKind::Execute)],
            t0,
            Some(DEADLINE_NATIVE_SHADER_NS + 1),
        ),
        Err(FaultRecoveryError::DeadlineExceedsRoleBudget {
            requested_ns: DEADLINE_NATIVE_SHADER_NS + 1,
            max_ns: DEADLINE_NATIVE_SHADER_NS,
        })
    );

    // All four clients submit work at t0.
    let s_comp = ctrl
        .submit(
            &mut vas,
            comp,
            &[(h_comp.gpu_va, 4096, GpuAccessKind::Write)],
            t0,
            None,
        )
        .unwrap();
    let s_venus = ctrl
        .submit(
            &mut vas,
            venus,
            &[(h_venus.gpu_va, 4096, GpuAccessKind::Write)],
            t0,
            None,
        )
        .unwrap();
    let s_llm = ctrl
        .submit(
            &mut vas,
            llm,
            &[(h_llm.gpu_va, 4096, GpuAccessKind::Write)],
            t0,
            None,
        )
        .unwrap();
    let s_hung = ctrl
        .submit(
            &mut vas,
            hung,
            &[(h_hung.gpu_va, 4096, GpuAccessKind::Execute)],
            t0,
            None,
        )
        .unwrap();

    // At t0 + 100 ms: interactive siblings complete cleanly, LLM is still computing, hung is stuck.
    ctrl.complete_submission(comp, s_comp).unwrap();
    ctrl.complete_submission(venus, s_venus).unwrap();
    assert!(ctrl.poll_watchdog(&mut vas, t0 + 100_000_000).is_empty());

    // At t0 + 260 ms: hung native shader exceeds 250 ms budget -> ONLY `hung` is preempted!
    // LLM compute (2000 ms budget) and interactive siblings remain completely untouched!
    let timed_out = ctrl.poll_watchdog(&mut vas, t0 + 260_000_000);
    assert_eq!(timed_out.len(), 1);
    assert_eq!(timed_out[0].record.client_id, Some(hung));
    assert_eq!(timed_out[0].aborted_submissions, 1);
    assert_eq!(timed_out[0].siblings_preserved, 3);
    assert_eq!(
        timed_out[0].record.fault,
        GpuFaultKind::SubmissionTimeout {
            submission_id: s_hung,
            elapsed_ns: 260_000_000,
            deadline_ns: DEADLINE_NATIVE_SHADER_NS,
        }
    );
    assert!(!ctrl.is_client_active(hung));
    assert!(ctrl.is_client_active(comp));
    assert!(ctrl.is_client_active(venus));
    assert!(ctrl.is_client_active(llm));

    // Before TLB invalidation confirmation, `hung`'s VRAM stays quarantined against premature reuse!
    let ticket = timed_out[0].pending_tlb_tickets[0];
    assert_eq!(
        vas.map_auto(&GpuMapRequest {
            vas_id: v_venus,
            phys: GpuPhysSpan::new(GpuMemAperture::Vram, 0x3060_0000, 2 * MIB).unwrap(),
            page_size: GpuPageSize::Page2M,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        }),
        Err(GpuVasError::PhysicalRangeQuarantined { ticket })
    );

    // Confirm hardware TLB flush -> releases VRAM + PDB cleanly!
    let reclaim = ctrl.confirm_fault_tlb_invalidate(&mut vas, ticket).unwrap();
    assert_eq!(reclaim.reclaimed_phys_bytes, 2 * MIB);
    assert!(reclaim.reclaimed_pdb);

    // Healthy LLM sibling finishes its long chunk cleanly, and desktop + Venus keep submitting!
    ctrl.complete_submission(llm, s_llm).unwrap();
    let s_comp_2 = ctrl
        .submit(
            &mut vas,
            comp,
            &[(h_comp.gpu_va, 8192, GpuAccessKind::Write)],
            t0 + 270_000_000,
            None,
        )
        .unwrap();
    ctrl.complete_submission(comp, s_comp_2).unwrap();
    assert_eq!(ctrl.client_completed_submissions(comp), Some(2));
    assert_eq!(ctrl.client_completed_submissions(venus), Some(1));
    assert_eq!(ctrl.client_completed_submissions(llm), Some(1));
}

#[test]
fn three_strike_client_quarantine_blocks_repeat_offender_with_zero_global_poisoning() {
    let mut vas = GpuVasManager::new(GpuVasConfig::default())
        .unwrap()
        .with_pdb_pool(0x0600_0000, 0x0602_0000)
        .unwrap();
    let cfg = FaultRecoveryConfig {
        quarantine_strikes: 3,
        fault_window_ns: 60_000_000_000,
        quarantine_cooldown_ns: 300_000_000_000,
        ..FaultRecoveryConfig::default()
    };
    let mut ctrl = GpuFaultController::new(cfg).unwrap();

    let repeat_offender = GpuClientId::new(77).unwrap();
    let innocent_a = GpuClientId::new(88).unwrap();
    let innocent_b = GpuClientId::new(99).unwrap();

    let mut now_ns = 100_000_000_000u64;
    let offender_span = GpuPhysSpan::new(GpuMemAperture::Vram, 0x4000_0000, 2 * MIB).unwrap();

    // Pre-existing healthy client `innocent_a` stays alive across all 3 strikes.
    let (v_a, _) = vas.create_vas_from_pool(innocent_a, "innocent-a").unwrap();
    ctrl.register_client(innocent_a, v_a, GpuClientRole::DesktopCompositor, now_ns)
        .unwrap();
    let h_a = vas
        .map_auto(&GpuMapRequest {
            vas_id: v_a,
            phys: GpuPhysSpan::new(GpuMemAperture::Vram, 0x4020_0000, 2 * MIB).unwrap(),
            page_size: GpuPageSize::Page2M,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        })
        .unwrap();

    // Strikes 1 and 2 kill only the channel and allow respawn; Xid 45 does NOT inflate strikes.
    for strike in 1..=3u32 {
        let (vid, _) = vas
            .create_vas_from_pool(repeat_offender, "repeat-offender")
            .unwrap();
        ctrl.register_client(
            repeat_offender,
            vid,
            GpuClientRole::NativeShaderClient,
            now_ns,
        )
        .unwrap();
        let _h = vas
            .map_auto(&GpuMapRequest {
                vas_id: vid,
                phys: offender_span,
                page_size: GpuPageSize::Page2M,
                flags: GpuMapFlags::read_write(0),
                allow_shared_ro: false,
            })
            .unwrap();

        let fault = match strike {
            1 => GpuFaultKind::Xid31MmuPageFault {
                faulting_va: 0x10_2099_0000,
                access: GpuAccessKind::Write,
                engine: GpuEngine::Graphics,
            },
            2 => GpuFaultKind::Xid32CorruptedPushbuffer {
                engine: GpuEngine::HostFifo,
                detail: 0xBAD0,
            },
            _ => GpuFaultKind::Xid13GraphicsException {
                engine: GpuEngine::Graphics,
                detail: 0x1313,
            },
        };
        let out = ctrl
            .handle_fault_and_confirm(&mut vas, Some(repeat_offender), fault, now_ns)
            .unwrap();
        assert_eq!(out.siblings_preserved, 1);
        if strike < 3 {
            assert!(matches!(
                out.record.action,
                ContainmentAction::KillClientChannel {
                    preserve_siblings: true,
                    preserve_scanout: true,
                    ..
                }
            ));
            assert!(!ctrl.is_quarantined(repeat_offender, now_ns));
        } else {
            assert_eq!(
                out.record.action,
                ContainmentAction::QuarantineClient {
                    client_id: repeat_offender,
                    vas_id: vid,
                    strike_count: 3,
                    quarantine_until_ns: now_ns + cfg.quarantine_cooldown_ns,
                    preserve_siblings: true,
                }
            );
            assert!(ctrl.is_quarantined(repeat_offender, now_ns));
        }
        now_ns += 5_000_000_000;
    }

    // Repeat offender respawn attempt is blocked during quarantine cooldown.
    let (v_blocked, _) = vas
        .create_vas_from_pool(repeat_offender, "respawn-attempt")
        .unwrap();
    assert!(matches!(
        ctrl.register_client(
            repeat_offender,
            v_blocked,
            GpuClientRole::NativeShaderClient,
            now_ns
        ),
        Err(FaultRecoveryError::ClientQuarantined {
            client_id,
            strike_count: 3,
            ..
        }) if client_id == repeat_offender
    ));
    vas.destroy_vas(v_blocked).unwrap();

    // Zero global poisoning: `innocent_a` keeps submitting AND brand-new `innocent_b` opens a fresh
    // VAS (even reusing the reclaimed offender VRAM!) and completes submissions normally.
    let s_a = ctrl
        .submit(
            &mut vas,
            innocent_a,
            &[(h_a.gpu_va, 4096, GpuAccessKind::Write)],
            now_ns,
            None,
        )
        .unwrap();
    ctrl.complete_submission(innocent_a, s_a).unwrap();

    let (v_b, _) = vas.create_vas_from_pool(innocent_b, "innocent-b").unwrap();
    ctrl.register_client(innocent_b, v_b, GpuClientRole::VenusGuest, now_ns)
        .unwrap();
    let h_b = vas
        .map_auto(&GpuMapRequest {
            vas_id: v_b,
            phys: offender_span,
            page_size: GpuPageSize::Page2M,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        })
        .unwrap();
    let s_b = ctrl
        .submit(
            &mut vas,
            innocent_b,
            &[(h_b.gpu_va, 4096, GpuAccessKind::Write)],
            now_ns,
            None,
        )
        .unwrap();
    ctrl.complete_submission(innocent_b, s_b).unwrap();

    // After cooldown elapses, offender quarantine expires cleanly.
    let after_cooldown = now_ns + cfg.quarantine_cooldown_ns + 1;
    assert!(!ctrl.is_quarantined(repeat_offender, after_cooldown));
}

#[test]
fn hundred_cycle_hostile_fault_storm_preserves_four_siblings_with_zero_leaks() {
    // Tight 12-page PDB pool across 100 hostile cycles + 4 persistent siblings proves 100% PDB
    // reclamation and zero leaks under continuous fault churn!
    let pool_base = 0x0700_0000u64;
    let pool_pages = 12u64;
    let mut vas = GpuVasManager::new(GpuVasConfig::default())
        .unwrap()
        .with_pdb_pool(pool_base, pool_base + pool_pages * 4 * KIB)
        .unwrap();
    let mut ctrl = GpuFaultController::new(FaultRecoveryConfig::default()).unwrap();

    // 4 persistent healthy sibling clients covering every role!
    let sibling_specs = [
        (1u64, GpuClientRole::DesktopCompositor, 0x5000_0000u64),
        (2u64, GpuClientRole::VenusGuest, 0x5020_0000u64),
        (3u64, GpuClientRole::NativeShaderClient, 0x5040_0000u64),
        (4u64, GpuClientRole::LlmCompute, 0x5060_0000u64),
    ];
    let mut now_ns = 1_000_000_000u64;
    let mut siblings = Vec::with_capacity(4);
    for (id, role, vram_base) in sibling_specs {
        let cid = GpuClientId::new(id).unwrap();
        let (vid, pdb) = vas.create_vas_from_pool(cid, role.as_str()).unwrap();
        ctrl.register_client(cid, vid, role, now_ns).unwrap();
        let handle = vas
            .map_auto(&GpuMapRequest {
                vas_id: vid,
                phys: GpuPhysSpan::new(GpuMemAperture::Vram, vram_base, 2 * MIB).unwrap(),
                page_size: GpuPageSize::Page2M,
                flags: GpuMapFlags::read_write(0),
                allow_shared_ro: false,
            })
            .unwrap();
        siblings.push((cid, vid, pdb, handle, vram_base));
    }

    // Reused physical VRAM & sysmem spans for every transient hostile client across all 100 cycles.
    let hostile_vram = GpuPhysSpan::new(GpuMemAperture::Vram, 0x5100_0000, 2 * MIB).unwrap();
    let hostile_sys =
        GpuPhysSpan::new(GpuMemAperture::SysmemCoherent, 0x6100_0000, 64 * KIB).unwrap();

    for cycle in 0..100u64 {
        let hostile_cid = GpuClientId::new(1000 + cycle).unwrap();
        let (hostile_vas, hostile_pdb) = vas
            .create_vas_from_pool(hostile_cid, "storm-hostile")
            .unwrap();
        for &(_, _, sib_pdb, _, _) in &siblings {
            assert_ne!(hostile_pdb, sib_pdb);
        }
        ctrl.register_client(
            hostile_cid,
            hostile_vas,
            GpuClientRole::NativeShaderClient,
            now_ns,
        )
        .unwrap();

        let hv = vas
            .map_auto(&GpuMapRequest {
                vas_id: hostile_vas,
                phys: hostile_vram,
                page_size: GpuPageSize::Page2M,
                flags: GpuMapFlags::read_write(0),
                allow_shared_ro: false,
            })
            .unwrap();
        let hs = vas
            .map_auto(&GpuMapRequest {
                vas_id: hostile_vas,
                phys: hostile_sys,
                page_size: GpuPageSize::Page64K,
                flags: GpuMapFlags::read_write_uncached(0),
                allow_shared_ro: false,
            })
            .unwrap();

        // All 4 healthy siblings submit concurrently with the hostile client.
        let mut sib_subs = Vec::with_capacity(4);
        for &(cid, _, _, handle, _) in &siblings {
            let sub = ctrl
                .submit(
                    &mut vas,
                    cid,
                    &[(handle.gpu_va, 4096, GpuAccessKind::Write)],
                    now_ns,
                    None,
                )
                .unwrap();
            sib_subs.push((cid, sub));
        }
        let _hostile_sub = ctrl
            .submit(
                &mut vas,
                hostile_cid,
                &[
                    (hv.gpu_va, 4096, GpuAccessKind::Write),
                    (hs.gpu_va, 4096, GpuAccessKind::Execute),
                ],
                now_ns,
                None,
            )
            .unwrap();

        // Complete the 4 healthy sibling submissions BEFORE triggering a watchdog timeout on cycle%4==3
        // so only the hung hostile client expires!
        if cycle % 4 == 3 {
            for (cid, sub) in sib_subs.drain(..) {
                ctrl.complete_submission(cid, sub).unwrap();
            }
            now_ns += DEADLINE_NATIVE_SHADER_NS + 5_000_000;
            let mut wd = ctrl.poll_watchdog(&mut vas, now_ns);
            assert_eq!(wd.len(), 1);
            let out = wd.pop().unwrap();
            assert_eq!(out.record.client_id, Some(hostile_cid));
            assert_eq!(out.siblings_preserved, 4);
            let ticket = out.pending_tlb_tickets[0];
            // Premature reuse blocked before TLB flush.
            assert_eq!(
                vas.map_auto(&GpuMapRequest {
                    vas_id: siblings[0].1,
                    phys: hostile_vram,
                    page_size: GpuPageSize::Page2M,
                    flags: GpuMapFlags::read_write(0),
                    allow_shared_ro: false,
                }),
                Err(GpuVasError::PhysicalRangeQuarantined { ticket })
            );
            let rec = ctrl.confirm_fault_tlb_invalidate(&mut vas, ticket).unwrap();
            assert_eq!(
                rec.reclaimed_phys_bytes,
                hostile_vram.size + hostile_sys.size
            );
            assert!(rec.reclaimed_pdb);
        } else {
            let fault = match cycle % 4 {
                0 => GpuFaultKind::Xid31MmuPageFault {
                    faulting_va: hv.gpu_va + 4 * MIB,
                    access: GpuAccessKind::Write,
                    engine: GpuEngine::Graphics,
                },
                1 => GpuFaultKind::Xid13GraphicsException {
                    engine: GpuEngine::Graphics,
                    detail: cycle as u32,
                },
                _ => GpuFaultKind::Xid32CorruptedPushbuffer {
                    engine: GpuEngine::HostFifo,
                    detail: (cycle as u32) | 0x8000,
                },
            };
            let out = ctrl
                .handle_fault_begin(&mut vas, Some(hostile_cid), fault, now_ns)
                .unwrap();
            assert_eq!(out.siblings_preserved, 4);
            let ticket = out.pending_tlb_tickets[0];
            // Complete all 4 healthy siblings right while the hostile client is in TLB quarantine!
            for (cid, sub) in sib_subs.drain(..) {
                ctrl.complete_submission(cid, sub).unwrap();
            }
            let rec = ctrl.confirm_fault_tlb_invalidate(&mut vas, ticket).unwrap();
            assert_eq!(
                rec.reclaimed_phys_bytes,
                hostile_vram.size + hostile_sys.size
            );
            assert!(rec.reclaimed_pdb);
        }

        // Verify all 4 healthy siblings suffered ZERO corruption, unchanged mappings & PDBs.
        for &(cid, vid, expected_pdb, handle, expected_vram) in &siblings {
            assert!(ctrl.is_client_active(cid));
            let acc = vas
                .validate_va_access(vid, handle.gpu_va, 4096, GpuAccessKind::Write)
                .unwrap();
            assert_eq!(acc.pdb_phys, expected_pdb);
            assert_eq!(acc.phys_addr, expected_vram);
        }

        // Verify zero leaked VASes, leases, pending tickets, or PDBs after every cycle!
        let vs = vas.summary();
        assert_eq!(vs.active_vases, 4);
        assert_eq!(vs.total_active_phys_leases, 4);
        assert_eq!(vs.total_quarantined_phys_leases, 0);
        assert_eq!(vs.pending_tlb_tickets, 0);
        assert_eq!(vas.pdb_pool_available_pages(), Some(pool_pages - 4));
        now_ns += 10_000_000;
    }

    // Verify ring ledger bounded at MAX_FAULT_RECORDS while total_faults == 100.
    let ctrl_snap = ctrl.summary(now_ns);
    assert_eq!(ctrl_snap.total_faults, 100);
    assert_eq!(ctrl_snap.total_kills, 100);
    assert_eq!(ctrl_snap.total_watchdog_timeouts, 25);
    assert_eq!(ctrl_snap.total_completed_submissions, 400);
    assert_eq!(ctrl_snap.total_aborted_submissions, 100);
    assert_eq!(ctrl_snap.total_reclaimed_pdbs, 100);
    assert_eq!(
        ctrl_snap.total_reclaimed_phys_bytes,
        100 * (hostile_vram.size + hostile_sys.size)
    );
    assert_eq!(ctrl_snap.pending_tlb_reclaims, 0);
    assert_eq!(ctrl.ledger().len(), MAX_FAULT_RECORDS);
    assert_eq!(ctrl.ledger().total_recorded(), 100);
    let recent = ctrl.ledger().chronological();
    assert_eq!(recent.len(), MAX_FAULT_RECORDS);
    assert_eq!(
        recent.first().unwrap().seq,
        100 - MAX_FAULT_RECORDS as u64 + 1
    );
    assert_eq!(recent.last().unwrap().seq, 100);

    // Structured JSON status renders cleanly with exact counters.
    let json = ctrl.status_json(now_ns);
    assert!(json.contains("\"ok\":true"));
    assert!(json.contains("\"total_faults\":100"));
    assert!(json.contains("\"total_watchdog_timeouts\":25"));
    assert!(json.contains("\"ledger_capacity\":64"));
    assert!(json.contains("\"ledger_len\":64"));

    // Cleanly tear down the 4 persistent siblings -> 100% zero leaks across the board!
    for &(cid, vid, _, _, _) in &siblings {
        ctrl.unregister_client(cid).unwrap();
        vas.destroy_vas(vid).unwrap();
    }
    let final_vas = vas.summary();
    assert_eq!(final_vas.active_vases, 0);
    assert_eq!(final_vas.total_active_mappings, 0);
    assert_eq!(final_vas.total_active_phys_leases, 0);
    assert_eq!(final_vas.total_quarantined_phys_leases, 0);
    assert_eq!(final_vas.pending_tlb_tickets, 0);
    assert_eq!(vas.pdb_pool_available_pages(), Some(pool_pages));
}

#[test]
fn reset_retries_all_pending_tickets_after_a_failed_confirmation() {
    let mut vas = GpuVasManager::new(GpuVasConfig::default())
        .unwrap()
        .with_pdb_pool(0x0400_0000, 0x0410_0000)
        .unwrap();
    let mut ctrl = GpuFaultController::default();

    for (id, role) in [
        (1, GpuClientRole::VenusGuest),
        (2, GpuClientRole::LlmCompute),
    ] {
        let client = GpuClientId::new(id).unwrap();
        let (vid, _) = vas.create_vas_from_pool(client, "retry-client").unwrap();
        ctrl.register_client(client, vid, role, 1).unwrap();
    }

    // Per-client fault against an unrelated VAS manager fails without mutating channel or strikes.
    let mut other = GpuVasManager::new(GpuVasConfig::default()).unwrap();
    let per_client_fault = GpuFaultKind::Xid13GraphicsException {
        engine: GpuEngine::Graphics,
        detail: 1,
    };
    assert!(
        ctrl.handle_fault_begin(&mut other, Some(GpuClientId(1)), per_client_fault, 2)
            .is_err()
    );
    assert!(ctrl.is_client_active(GpuClientId(1)));
    assert_eq!(ctrl.summary(2).total_faults, 0);

    // Bus-wide Xid 79 drains both clients and queues 2 pending TLB tickets.
    let loss = GpuFaultKind::Xid79FallenOffBus { detail: 0x00FF };
    let reset = ctrl.handle_fault_begin(&mut vas, None, loss, 3).unwrap();
    assert_eq!(reset.pending_tlb_tickets.len(), 2);

    // A failed confirmation against the wrong manager must keep the device lost and leave both
    // tickets outstanding for retry against the real manager.
    assert!(ctrl.confirm_device_reset(&mut other).is_err());
    assert!(ctrl.is_device_lost());
    assert_eq!(ctrl.summary(4).pending_tlb_reclaims, 2);

    // Retry against the real manager confirms both tickets and reclaims both PDBs with zero leaks.
    let report = ctrl.confirm_device_reset(&mut vas).unwrap();
    assert_eq!(report.confirmed_tickets, 2);
    assert_eq!(report.reclaimed_pdbs, 2);
    assert_eq!(ctrl.summary(5).pending_tlb_reclaims, 0);
    assert_eq!(vas.summary().pending_tlb_tickets, 0);
    assert!(!ctrl.is_device_lost());
}
