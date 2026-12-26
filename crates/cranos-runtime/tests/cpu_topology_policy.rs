use cranos_runtime::cpu_topology_policy::{
    AcousticGovernor, AcousticMode, CPU_TOPOLOGY_POLICY_MAGIC, CacheDomainId, CoreKind,
    CorePoolArbiter, CpuTopology, CpuTopologyPolicy, DieId, ENCODED_POLICY_BYTES, FanSample,
    LogicalCpu, PlacementRequest, TopologyError, WorkloadClass, run_selftest,
};

#[test]
fn topology_validation_rejects_malformed_inputs_fail_closed() {
    assert_eq!(
        CpuTopology::new(&[]),
        Err(TopologyError::InvalidLogicalCount)
    );

    // Core 0 must be Performance and primary thread.
    let eff_core0 = [LogicalCpu {
        logical_id: 0,
        apic_id: 0,
        physical_core_id: 0,
        smt_sibling: None,
        is_smt_secondary: false,
        kind: CoreKind::Efficiency,
        die_id: DieId(0),
        cache_domain: CacheDomainId(0),
    }];
    assert_eq!(
        CpuTopology::new(&eff_core0),
        Err(TopologyError::CoreZeroNotPerformance)
    );

    let sec_core0 = [LogicalCpu {
        logical_id: 0,
        apic_id: 0,
        physical_core_id: 0,
        smt_sibling: Some(1),
        is_smt_secondary: true,
        kind: CoreKind::Performance,
        die_id: DieId(0),
        cache_domain: CacheDomainId(0),
    }];
    assert_eq!(
        CpuTopology::new(&sec_core0),
        Err(TopologyError::CoreZeroMustBePrimaryThread)
    );

    // Asymmetric SMT sibling link must fail closed.
    let asym_smt = [
        LogicalCpu {
            logical_id: 0,
            apic_id: 0,
            physical_core_id: 0,
            smt_sibling: Some(1),
            is_smt_secondary: false,
            kind: CoreKind::Performance,
            die_id: DieId(0),
            cache_domain: CacheDomainId(0),
        },
        LogicalCpu {
            logical_id: 1,
            apic_id: 1,
            physical_core_id: 0,
            smt_sibling: None,
            is_smt_secondary: true,
            kind: CoreKind::Performance,
            die_id: DieId(0),
            cache_domain: CacheDomainId(0),
        },
    ];
    assert_eq!(
        CpuTopology::new(&asym_smt),
        Err(TopologyError::InvalidSmtSibling)
    );

    // Duplicate APIC IDs must fail closed.
    let dup_apic = [
        LogicalCpu {
            logical_id: 0,
            apic_id: 42,
            physical_core_id: 0,
            smt_sibling: None,
            is_smt_secondary: false,
            kind: CoreKind::Performance,
            die_id: DieId(0),
            cache_domain: CacheDomainId(0),
        },
        LogicalCpu {
            logical_id: 1,
            apic_id: 42,
            physical_core_id: 1,
            smt_sibling: None,
            is_smt_secondary: false,
            kind: CoreKind::Performance,
            die_id: DieId(0),
            cache_domain: CacheDomainId(0),
        },
    ];
    assert_eq!(
        CpuTopology::new(&dup_apic),
        Err(TopologyError::DuplicateApicId)
    );
}

#[test]
fn ryzen_3950x_llm_avoids_smt_siblings_prefers_ccd_locality_and_skips_reserved_holes() {
    let topo = CpuTopology::ryzen_9_3950x();
    assert_eq!(topo.logical_count(), 32);
    assert_eq!(topo.physical_core_count(), 16);
    assert_eq!(topo.cache_domain_count(), 4);
    assert_eq!(topo.die_count(), 2);
    assert!(topo.has_smt());
    assert!(topo.has_multiple_dies());
    assert!(!topo.has_hybrid_cores());

    let mut arbiter = CorePoolArbiter::new(topo, CpuTopologyPolicy::default()).unwrap();

    // Small 4-worker AVX2 batch fits inside CCX 0 (single cache domain, single CCD, SMT-free).
    let small = arbiter
        .plan_placement(PlacementRequest {
            class: WorkloadClass::LlmSimdWorker,
            desired_workers: 4,
            reserved_mask: 0,
            allow_smt_overflow: false,
        })
        .unwrap();
    assert_eq!(small.cpus(), &[0, 1, 2, 3]);
    assert_eq!(small.domains_spanned, 1);
    assert_eq!(small.dies_spanned, 1);
    assert!(small.smt_free);
    assert_eq!(small.smt_siblings_used, 0);

    // 8-worker AVX2 batch stays inside CCD 0 (2 CCXs, 1 die).
    let single_ccd = arbiter
        .plan_placement(PlacementRequest {
            class: WorkloadClass::LlmSimdWorker,
            desired_workers: 8,
            reserved_mask: 0,
            allow_smt_overflow: false,
        })
        .unwrap();
    assert_eq!(single_ccd.cpus(), &[0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(single_ccd.dies_spanned, 1);
    assert_eq!(single_ccd.domains_spanned, 2);
    assert!(single_ccd.smt_free);

    // Reserve dedicated AP slots {1, 2, 9}: even if caller asks for 24 workers with
    // allow_smt_overflow=true, default policy (smt_for_simd=false) strictly caps at all
    // 13 remaining physical cores and NEVER assigns SMT siblings 16..32!
    arbiter
        .reserve_mask((1u64 << 1) | (1u64 << 2) | (1u64 << 9))
        .unwrap();
    let sparse_llm = arbiter
        .plan_placement(PlacementRequest {
            class: WorkloadClass::LlmSimdWorker,
            desired_workers: 24,
            reserved_mask: 0,
            allow_smt_overflow: true,
        })
        .unwrap();
    assert_eq!(sparse_llm.count, 13);
    assert_eq!(sparse_llm.physical_cores_used, 13);
    assert!(sparse_llm.smt_free);
    assert_eq!(sparse_llm.smt_siblings_used, 0);
    assert_eq!(
        sparse_llm.cpus(),
        &[0, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15]
    );

    // Explicitly enabling smt_for_simd allows spilling onto SMT siblings strictly AFTER
    // all 13 physical cores are allocated.
    let smt_policy = CpuTopologyPolicy {
        smt_for_simd: true,
        ..CpuTopologyPolicy::default()
    };
    arbiter.set_policy(smt_policy).unwrap();
    let overflow_llm = arbiter
        .plan_placement(PlacementRequest {
            class: WorkloadClass::LlmSimdWorker,
            desired_workers: 18,
            reserved_mask: 0,
            allow_smt_overflow: true,
        })
        .unwrap();
    assert_eq!(overflow_llm.count, 18);
    assert_eq!(overflow_llm.physical_cores_used, 13);
    assert_eq!(overflow_llm.smt_siblings_used, 5);
    assert!(!overflow_llm.smt_free);
    // SMT siblings of reserved cores {1, 2, 9} -> {17, 18, 25} MUST remain untouched.
    assert_eq!(
        overflow_llm.cpu_mask & ((1u64 << 17) | (1u64 << 18) | (1u64 << 25)),
        0
    );
    assert_eq!(
        &overflow_llm.cpus()[..13],
        &[0, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15]
    );
}

#[test]
fn intel_hybrid_and_ryzen_isolate_background_builds_from_core0_and_realtime_vr() {
    // Intel Hybrid 6P/12T + 8E:
    let intel = CpuTopology::intel_hybrid_6p_8e();
    assert!(intel.has_hybrid_cores());
    assert_eq!(intel.perf_core_count(), 6);
    assert_eq!(intel.eff_core_count(), 8);

    let intel_arbiter = CorePoolArbiter::new(intel, CpuTopologyPolicy::default()).unwrap();

    // Desktop pins strictly to Core 0.
    let desktop = intel_arbiter
        .plan_placement(PlacementRequest {
            class: WorkloadClass::DesktopCore0,
            desired_workers: 4,
            reserved_mask: 0,
            allow_smt_overflow: false,
        })
        .unwrap();
    assert_eq!(desktop.cpus(), &[0]);

    // Realtime VR audio gets P-core primaries excluding Core 0.
    let vr = intel_arbiter
        .plan_placement(PlacementRequest {
            class: WorkloadClass::RealtimeVrAudio,
            desired_workers: 2,
            reserved_mask: 0,
            allow_smt_overflow: false,
        })
        .unwrap();
    assert_eq!(vr.cpus(), &[1, 2]);
    assert_eq!(vr.used_efficiency_cores, 0);
    assert!(vr.smt_free);

    // Background build/pack uses strictly E-cores (12..20) first!
    let bg_e = intel_arbiter
        .plan_placement(PlacementRequest {
            class: WorkloadClass::BackgroundBuildOrPack,
            desired_workers: 8,
            reserved_mask: 0,
            allow_smt_overflow: false,
        })
        .unwrap();
    assert_eq!(bg_e.cpus(), &[12, 13, 14, 15, 16, 17, 18, 19]);
    assert_eq!(bg_e.used_efficiency_cores, 8);
    assert_eq!(bg_e.cpu_mask & 1, 0);

    // Requesting 16 background workers still leaves min_interactive_reserve=2 P-cores untouched
    // (6 P-cores - 2 reserve = at most 4 extra P-cores alongside the 8 E-cores = 12 total).
    let bg_wide = intel_arbiter
        .plan_placement(PlacementRequest {
            class: WorkloadClass::BackgroundBuildOrPack,
            desired_workers: 16,
            reserved_mask: 0,
            allow_smt_overflow: false,
        })
        .unwrap();
    assert_eq!(bg_wide.count, 12);
    assert_eq!(bg_wide.used_efficiency_cores, 8);
    assert_eq!(
        bg_wide.cpu_mask & intel_arbiter.topology().core0_family_mask(),
        0
    );

    // Ryzen 9 3950X: background build targets CCD 1 (cores 8..15), staying 100% isolated from CCX 0.
    let ryzen_arbiter =
        CorePoolArbiter::new(CpuTopology::ryzen_9_3950x(), CpuTopologyPolicy::default()).unwrap();
    let ryzen_bg = ryzen_arbiter
        .plan_placement(PlacementRequest {
            class: WorkloadClass::BackgroundBuildOrPack,
            desired_workers: 8,
            reserved_mask: 0,
            allow_smt_overflow: false,
        })
        .unwrap();
    assert_eq!(ryzen_bg.cpus(), &[8, 9, 10, 11, 12, 13, 14, 15]);
    assert!(ryzen_bg.isolated_from_core0_ccx);
    assert_eq!(ryzen_bg.dies_spanned, 1);
    assert_eq!(ryzen_bg.cpu_mask & 1, 0);
}

#[test]
fn adversarial_core0_and_floor_over_reservation_attempts_are_denied() {
    let mut arbiter =
        CorePoolArbiter::new(CpuTopology::ryzen_9_3950x(), CpuTopologyPolicy::default()).unwrap();

    // 120 adversarial Core 0 / Core 0 sibling reservation attempts must ALL be denied.
    for round in 0..60u64 {
        let mask_core0 = 1u64 | (1u64 << ((round % 14) + 1));
        assert_eq!(
            arbiter.reserve_mask(mask_core0),
            Err(TopologyError::CoreZeroProtected)
        );
        let mask_core0_sib = (1u64 << 16) | (1u64 << ((round % 14) + 1));
        assert_eq!(
            arbiter.reserve_mask(mask_core0_sib),
            Err(TopologyError::CoreZeroProtected)
        );
    }
    assert_eq!(arbiter.denied_core0_reservations(), 120);
    assert_eq!(arbiter.reserved_mask(), 0);

    // Reserve 14 primary P-cores (slots 1..=14) -> leaves 2 free P-cores (0 and 15) == floor 2: OK.
    for slot in 1..=14u8 {
        arbiter.reserve_core(slot).unwrap();
    }
    // Reserving slot 15 would leave only 1 free P-core (< floor 2) -> MUST be denied!
    for _ in 0..20 {
        assert_eq!(
            arbiter.reserve_core(15),
            Err(TopologyError::InteractiveReserveFloorBreached)
        );
    }
    assert_eq!(arbiter.denied_floor_reservations(), 20);

    // Releasing one core allows reserving slot 15 cleanly.
    arbiter.release_core(14);
    arbiter.reserve_core(15).unwrap();
    assert_eq!(arbiter.reserved_mask() & (1u64 << 15), 1u64 << 15);
}

#[test]
fn acoustic_governor_suppresses_short_bursts_limits_slew_and_always_honors_95c_override() {
    let quiet_policy = CpuTopologyPolicy {
        acoustic_mode: AcousticMode::WhisperSilent,
        burst_dwell_ms: 1500,
        max_fan_pct_quiet: 45,
        critical_c: 95,
        ..CpuTopologyPolicy::default()
    };
    let env = quiet_policy.acoustic_envelope();
    assert_eq!(env.package_ppt_watts, 35);
    assert_eq!(env.max_fan_pct, 45);
    assert!(env.prefer_deep_cc6_coalescing);

    let mut gov = AcousticGovernor::new(env);

    // Idle baseline at 48C.
    let idle = gov.step(FanSample {
        now_ms: 0,
        cpu_c: 48,
        cpu_load_pct: 8,
        current_fan_pct: 20,
    });
    assert_eq!(idle.target_fan_pct, 20);
    assert!(!idle.burst_filtered);
    assert!(!idle.thermal_override);
    assert!(idle.deep_cc6_coalescing);

    // Brief 78C desktop click/compile spike lasting 1,200 ms (< 1,500 ms dwell): fan stays flat!
    let spike1 = gov.step(FanSample {
        now_ms: 500,
        cpu_c: 78,
        cpu_load_pct: 90,
        current_fan_pct: 20,
    });
    assert!(spike1.burst_filtered);
    assert_eq!(spike1.target_fan_pct, 20);

    let spike2 = gov.step(FanSample {
        now_ms: 1700,
        cpu_c: 78,
        cpu_load_pct: 90,
        current_fan_pct: 20,
    });
    assert!(spike2.burst_filtered);
    assert_eq!(spike2.target_fan_pct, 20);
    assert_eq!(gov.burst_suppressions(), 2);

    // Sustained past dwell (2,100 ms since elevated_since=500 -> 1,600 ms >= 1,500 ms):
    // ramps smoothly with slew rate clamp (max 4%/sec over 400 ms -> ceil(1.6) = 2% step).
    let sustained = gov.step(FanSample {
        now_ms: 2100,
        cpu_c: 82,
        cpu_load_pct: 95,
        current_fan_pct: 20,
    });
    assert!(!sustained.burst_filtered);
    assert!(sustained.slew_clamped);
    assert_eq!(sustained.target_fan_pct, 22);
    assert!(sustained.target_fan_pct <= env.max_fan_pct);

    // Cooling down ramps down slowly (3%/sec over 1,000 ms -> at most -3% step, here 22 -> 20).
    let cool = gov.step(FanSample {
        now_ms: 3100,
        cpu_c: 46,
        cpu_load_pct: 5,
        current_fan_pct: 22,
    });
    assert_eq!(cool.target_fan_pct, 20);

    // Critical 95C thermal emergency MUST immediately command 100% fan + safety PPT clamp,
    // bypassing WhisperSilent ceiling, dwell filter, and slew rate!
    let emergency = gov.step(FanSample {
        now_ms: 3200,
        cpu_c: 95,
        cpu_load_pct: 100,
        current_fan_pct: 20,
    });
    assert!(emergency.thermal_override);
    assert_eq!(emergency.target_fan_pct, 100);
    assert!(emergency.effective_ppt_watts <= 25);
    assert!(!emergency.deep_cc6_coalescing);
    assert_eq!(gov.thermal_overrides(), 1);

    // Sub-critical emergency bypass (88C) bypasses burst dwell immediately while still
    // obeying the smooth slew limiter and mode fan cap.
    let mut gov_bypass = AcousticGovernor::new(env);
    let _ = gov_bypass.step(FanSample {
        now_ms: 0,
        cpu_c: 50,
        cpu_load_pct: 10,
        current_fan_pct: 20,
    });
    let bypass = gov_bypass.step(FanSample {
        now_ms: 500,
        cpu_c: 88,
        cpu_load_pct: 95,
        current_fan_pct: 20,
    });
    assert!(!bypass.burst_filtered);
    assert!(!bypass.thermal_override);
    assert!(bypass.slew_clamped);
    assert_eq!(bypass.target_fan_pct, 22);
}

#[test]
fn uniform_smp_single_core_and_mode_envelopes_behave_safely() {
    let single = CpuTopology::uniform_smp(1).unwrap();
    let arbiter = CorePoolArbiter::new(single, CpuTopologyPolicy::default()).unwrap();

    let vr = arbiter
        .plan_placement(PlacementRequest {
            class: WorkloadClass::RealtimeVrAudio,
            desired_workers: 1,
            reserved_mask: 0,
            allow_smt_overflow: false,
        })
        .unwrap();
    assert_eq!(vr.cpus(), &[0]);

    // Single-core machine never gives Core 0 to background build/pack.
    let bg = arbiter
        .plan_placement(PlacementRequest {
            class: WorkloadClass::BackgroundBuildOrPack,
            desired_workers: 4,
            reserved_mask: 0,
            allow_smt_overflow: false,
        })
        .unwrap();
    assert_eq!(bg.count, 0);

    let balanced = CpuTopologyPolicy {
        acoustic_mode: AcousticMode::BalancedAuto,
        ..CpuTopologyPolicy::default()
    }
    .acoustic_envelope();
    let max_perf = CpuTopologyPolicy {
        acoustic_mode: AcousticMode::MaxPerformance,
        ..CpuTopologyPolicy::default()
    }
    .acoustic_envelope();
    assert!(balanced.package_ppt_watts < max_perf.package_ppt_watts);
    assert!(balanced.max_fan_pct < max_perf.max_fan_pct);
    assert!(balanced.prefer_deep_cc6_coalescing);
    assert!(!max_perf.prefer_deep_cc6_coalescing);
}

#[test]
fn crncpu01_policy_codec_round_trips_and_rejects_every_bit_flip_and_truncation() {
    let policy = CpuTopologyPolicy {
        acoustic_mode: AcousticMode::WhisperSilent,
        min_interactive_reserve: 3,
        burst_dwell_ms: 1850,
        max_fan_pct_quiet: 42,
        critical_c: 94,
        smt_for_simd: true,
    };

    let encoded = policy.encode();
    assert_eq!(encoded.len(), ENCODED_POLICY_BYTES);
    assert_eq!(&encoded[..8], &CPU_TOPOLOGY_POLICY_MAGIC);
    assert_eq!(CpuTopologyPolicy::decode(&encoded).unwrap(), policy);

    // Every single byte flip anywhere in the 24-byte record must fail closed!
    for byte_idx in 0..ENCODED_POLICY_BYTES {
        let mut tampered = encoded;
        tampered[byte_idx] ^= 0x40;
        assert_eq!(
            CpuTopologyPolicy::decode(&tampered),
            Err(TopologyError::CorruptPolicyRecord),
            "byte {byte_idx} flip must be rejected"
        );
        assert_eq!(
            CpuTopologyPolicy::decode_or_default(&tampered),
            CpuTopologyPolicy::default()
        );
    }

    // Truncated and oversized payloads must fail closed.
    assert_eq!(
        CpuTopologyPolicy::decode(&encoded[..ENCODED_POLICY_BYTES - 1]),
        Err(TopologyError::CorruptPolicyRecord)
    );
    let mut oversized = encoded.to_vec();
    oversized.push(0);
    assert_eq!(
        CpuTopologyPolicy::decode(&oversized),
        Err(TopologyError::CorruptPolicyRecord)
    );
}

#[test]
fn builtin_selftest_passes_all_invariants() {
    let report = run_selftest().expect("cpu topology policy selftest must pass");
    assert_eq!(report.ryzen_llm_physical_workers, 14);
    assert!(report.ryzen_llm_smt_free);
    assert!(report.ryzen_bg_isolated_from_core0_ccx);
    assert_eq!(report.intel_bg_efficiency_cores, 8);
    assert!(report.core0_denials >= 2);
    assert!(report.floor_denials >= 1);
    assert!(report.burst_filter_verified);
    assert!(report.critical_override_verified);
    assert!(report.codec_verified);
}
