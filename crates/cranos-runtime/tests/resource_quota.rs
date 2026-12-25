use cranos_runtime::resource_quota::{
    BalloonAction, HostCapacity, PressureLevel, ResourceArbiter, WorkloadClass, WorkloadId,
    WorkloadSpec, run_kernel_selftest,
};

#[test]
fn host_proportional_scaling_parity_across_8_16_and_64_gib_hosts() {
    let hosts = [(8_192u64, 4usize), (16_384, 8), (65_536, 16)];
    let mut last_desktop = 0u64;
    let mut last_service = 0u64;
    let mut last_pool = 0u64;
    let mut last_fg_soft = 0u64;
    let mut last_bg_vcpus = 0usize;

    for &(ram_mib, cores) in &hosts {
        let cap = HostCapacity::from_hardware(ram_mib, cores);
        assert_eq!(cap.usable_cores, cores);
        assert_eq!(
            cap.host_desktop_reserve_mib + cap.service_reserve_mib + cap.guest_pool_mib,
            ram_mib
        );
        assert!(cap.host_desktop_reserve_mib > last_desktop);
        assert!(cap.service_reserve_mib > last_service);
        assert!(cap.guest_pool_mib > last_pool);
        last_desktop = cap.host_desktop_reserve_mib;
        last_service = cap.service_reserve_mib;
        last_pool = cap.guest_pool_mib;

        let arb = ResourceArbiter::new(cap);
        assert_eq!(arb.pressure(), PressureLevel::Normal);

        let fg = cap.default_budget(WorkloadClass::FocusedForeground);
        let bg = cap.default_budget(WorkloadClass::ActiveBackground);
        let llm = cap.default_budget(WorkloadClass::LlmModel);
        assert!(fg.soft_cap_mib > last_fg_soft);
        assert!(fg.soft_cap_mib > bg.soft_cap_mib);
        assert!(llm.hard_cap_mib <= cap.guest_pool_mib);
        assert!(bg.max_vcpus > last_bg_vcpus);
        assert!(fg.max_vcpus >= 1 && fg.max_vcpus <= cap.usable_cores);
        last_fg_soft = fg.soft_cap_mib;
        last_bg_vcpus = bg.max_vcpus;

        for cls in WorkloadClass::ALL {
            let b = cap.default_budget(cls);
            assert!(b.min_floor_mib <= b.soft_cap_mib);
            assert!(b.soft_cap_mib <= b.hard_cap_mib);
            assert!(b.max_vcpus >= 1 && b.max_vcpus <= cap.usable_cores);
        }
    }

    // Even tiny degenerate hardware sizes must never underflow or panic.
    let tiny = HostCapacity::from_hardware(256, 0);
    assert_eq!(tiny.usable_cores, 1);
    assert_eq!(
        tiny.host_desktop_reserve_mib + tiny.service_reserve_mib + tiny.guest_pool_mib,
        256
    );
}

#[test]
fn multi_container_balloon_focus_shift_and_llm_load_unload_rebalance() {
    let cap = HostCapacity::from_hardware(32_768, 8);
    let mut arb = ResourceArbiter::new(cap);

    arb.register(WorkloadSpec::from_host(
        WorkloadId(1),
        "desktop",
        WorkloadClass::ProtectedHost,
        &cap,
    ))
    .unwrap();
    arb.register(
        WorkloadSpec::from_host(WorkloadId(2), "services", WorkloadClass::CoreService, &cap)
            .with_priority(95, true),
    )
    .unwrap();

    // Launch 1 -> 2 -> 4 containers each occupying 4 GiB resident RAM.
    let r1 = arb
        .register(
            WorkloadSpec::from_host(
                WorkloadId(10),
                "linux-1",
                WorkloadClass::FocusedForeground,
                &cap,
            )
            .with_resident_mib(4_096),
        )
        .unwrap();
    assert_eq!(r1.allocation(WorkloadId(10)).unwrap().balloon_target_mib, 0);
    assert_eq!(
        r1.allocation(WorkloadId(10)).unwrap().balloon_action,
        BalloonAction::Hold
    );

    arb.register(
        WorkloadSpec::from_host(
            WorkloadId(11),
            "linux-2",
            WorkloadClass::ActiveBackground,
            &cap,
        )
        .with_resident_mib(4_096)
        .with_priority(60, true), // e.g. audio/VR background workload
    )
    .unwrap();
    arb.register(
        WorkloadSpec::from_host(
            WorkloadId(12),
            "win-1",
            WorkloadClass::ActiveBackground,
            &cap,
        )
        .with_resident_mib(4_096),
    )
    .unwrap();
    let r4 = arb
        .register(
            WorkloadSpec::from_host(
                WorkloadId(13),
                "linux-3",
                WorkloadClass::ActiveBackground,
                &cap,
            )
            .with_resident_mib(4_096),
        )
        .unwrap();
    assert!(
        r4.effective_host_reserve_mib
            + r4.effective_service_reserve_mib
            + r4.total_non_protected_target_mib
            <= cap.total_ram_mib
    );

    // Load a 25 GiB (25_600 MiB) LLM alongside the 4 containers -> containers must inflate
    // balloons without starving protected host/service reserves or exceeding host RAM.
    let llm_spec =
        WorkloadSpec::from_host(WorkloadId(50), "qwen-25g", WorkloadClass::LlmModel, &cap)
            .with_ram_bounds(25_600, 25_600, 25_600)
            .with_resident_mib(25_600);
    let r_llm = arb.register(llm_spec).unwrap();
    assert!(matches!(
        r_llm.pressure,
        PressureLevel::Critical | PressureLevel::High
    ));
    assert_eq!(
        r_llm.allocation(WorkloadId(1)).unwrap().balloon_target_mib,
        0
    );
    assert_eq!(
        r_llm.allocation(WorkloadId(2)).unwrap().balloon_target_mib,
        0
    );
    assert!(
        r_llm.effective_host_reserve_mib
            + r_llm.effective_service_reserve_mib
            + r_llm.total_non_protected_target_mib
            <= cap.total_ram_mib
    );
    assert!(matches!(
        r_llm.allocation(WorkloadId(12)).unwrap().balloon_action,
        BalloonAction::Inflate { delta_mib } if delta_mib > 0
    ));
    assert!(r_llm.allocation(WorkloadId(12)).unwrap().balloon_target_mib > 0);
    assert!(
        r_llm.allocation(WorkloadId(10)).unwrap().target_ram_mib
            >= r_llm.allocation(WorkloadId(12)).unwrap().target_ram_mib
    );

    // Simulate containers obeying balloon down to current target, then unload the 25 GiB LLM:
    // containers immediately receive Deflate directives back to relaxed targets!
    for id in 10..=13u64 {
        let tgt = r_llm.allocation(WorkloadId(id)).unwrap().target_ram_mib;
        arb.update_resident(WorkloadId(id), tgt).unwrap();
    }
    let r_unloaded = arb.unregister(WorkloadId(50)).unwrap();
    assert!(matches!(
        r_unloaded.allocation(WorkloadId(12)).unwrap().balloon_action,
        BalloonAction::Deflate { delta_mib } if delta_mib > 0
    ));

    // Focus swap from linux-1 (10) -> win-1 (12): win-1 gains RAM & vCPU priority while
    // audio-sensitive linux-2 (11) retains a responsive CPU floor (>= 1 core, > 0 permille).
    let before_win = r_unloaded.allocation(WorkloadId(12)).unwrap().clone();
    let after_swap = arb.set_focus(WorkloadId(12)).unwrap();
    let after_win = after_swap.allocation(WorkloadId(12)).unwrap();
    let after_bg1 = after_swap.allocation(WorkloadId(10)).unwrap();
    let after_audio_bg = after_swap.allocation(WorkloadId(11)).unwrap();

    assert!(after_win.cpu_share_permille > before_win.cpu_share_permille);
    assert!(after_win.vcpu_cap >= before_win.vcpu_cap);
    assert!(after_win.cpu_share_permille > after_bg1.cpu_share_permille);
    assert!(after_audio_bg.vcpu_cap >= 1 && after_audio_bg.vcpu_cap <= cap.usable_cores);
    assert!(after_audio_bg.cpu_share_permille > 0);
    assert_eq!(
        after_swap
            .allocations
            .iter()
            .map(|a| a.cpu_share_permille)
            .sum::<u16>(),
        1_000
    );
}

#[test]
fn critical_oom_containment_never_selects_protected_host_or_core_service() {
    let cap = HostCapacity::from_hardware(8_192, 4);
    let mut arb = ResourceArbiter::new(cap);

    arb.register(WorkloadSpec::from_host(
        WorkloadId(1),
        "desktop",
        WorkloadClass::ProtectedHost,
        &cap,
    ))
    .unwrap();
    arb.register(WorkloadSpec::from_host(
        WorkloadId(2),
        "audio-ipc",
        WorkloadClass::CoreService,
        &cap,
    ))
    .unwrap();
    arb.register(
        WorkloadSpec::from_host(
            WorkloadId(10),
            "focused-app",
            WorkloadClass::FocusedForeground,
            &cap,
        )
        .with_resident_mib(2_500),
    )
    .unwrap();
    arb.register(
        WorkloadSpec::from_host(
            WorkloadId(20),
            "bg-worker",
            WorkloadClass::Ring3Worker,
            &cap,
        )
        .with_resident_mib(2_000),
    )
    .unwrap();
    arb.register(
        WorkloadSpec::from_host(
            WorkloadId(30),
            "bg-low-prio",
            WorkloadClass::ActiveBackground,
            &cap,
        )
        .with_resident_mib(2_000)
        .with_priority(10, false),
    )
    .unwrap();
    arb.register(
        WorkloadSpec::from_host(
            WorkloadId(40),
            "temp-overquota",
            WorkloadClass::TemporaryGuest,
            &cap,
        )
        .with_resident_mib(4_500),
    )
    .unwrap();

    assert_eq!(arb.pressure(), PressureLevel::Critical);

    // Deterministic order: over-quota TemporaryGuest first, then Ring3Worker/lowest-prio
    // ActiveBackground, NEVER FocusedForeground while background/workers remain, and NEVER
    // ProtectedHost or CoreService under ANY pressure.
    assert_eq!(arb.select_oom_victim(), Some(WorkloadId(40)));
    let ev1 = arb.evict_oom_victim().unwrap();
    assert_eq!(ev1.id, WorkloadId(40));

    let next_non_fg = arb.select_oom_victim().unwrap();
    assert_ne!(next_non_fg, WorkloadId(10));
    assert_ne!(next_non_fg, WorkloadId(1));
    assert_ne!(next_non_fg, WorkloadId(2));

    // Even if we force Critical OOM by growing focused-app past total RAM, protected workloads
    // survive cleanly and once only ProtectedHost + CoreService remain, victim selection returns None.
    arb.update_resident(WorkloadId(10), 9_000).unwrap();
    let evicted = arb.contain_oom();
    assert!(evicted.iter().all(|e| e.class.can_evict()));
    assert!(arb.last_report().allocation(WorkloadId(1)).is_some());
    assert!(arb.last_report().allocation(WorkloadId(2)).is_some());

    // Simulate oversized CoreService resident leaving zero evictables -> still NEVER killed!
    let mut prot_only = ResourceArbiter::new(HostCapacity::from_hardware(4_096, 4));
    prot_only
        .register(
            WorkloadSpec::from_host(
                WorkloadId(1),
                "desktop",
                WorkloadClass::ProtectedHost,
                &HostCapacity::from_hardware(4_096, 4),
            )
            .with_resident_mib(3_500),
        )
        .unwrap();
    prot_only
        .register(
            WorkloadSpec::from_host(
                WorkloadId(2),
                "svc",
                WorkloadClass::CoreService,
                &HostCapacity::from_hardware(4_096, 4),
            )
            .with_resident_mib(1_500),
        )
        .unwrap();
    assert_eq!(prot_only.select_oom_victim(), None);
    assert!(prot_only.contain_oom().is_empty());
    assert_eq!(prot_only.len(), 2);
}

#[test]
fn hundred_cycle_workload_churn_and_oom_storm_conserves_ram_and_vcpu_shares() {
    let cap = HostCapacity::from_hardware(16_384, 8);
    let mut arb = ResourceArbiter::new(cap);

    arb.register(WorkloadSpec::from_host(
        WorkloadId(1),
        "desktop",
        WorkloadClass::ProtectedHost,
        &cap,
    ))
    .unwrap();
    arb.register(WorkloadSpec::from_host(
        WorkloadId(2),
        "services",
        WorkloadClass::CoreService,
        &cap,
    ))
    .unwrap();

    for cycle in 0..100u64 {
        let base_id = 100 + cycle * 4;
        arb.register(
            WorkloadSpec::from_host(
                WorkloadId(base_id),
                &format!("fg-{cycle}"),
                WorkloadClass::FocusedForeground,
                &cap,
            )
            .with_resident_mib(2_048),
        )
        .unwrap();
        arb.register(
            WorkloadSpec::from_host(
                WorkloadId(base_id + 1),
                &format!("worker-{cycle}"),
                WorkloadClass::Ring3Worker,
                &cap,
            )
            .with_resident_mib(3_072),
        )
        .unwrap();
        arb.register(
            WorkloadSpec::from_host(
                WorkloadId(base_id + 2),
                &format!("temp-spike-{cycle}"),
                WorkloadClass::TemporaryGuest,
                &cap,
            )
            .with_resident_mib(14_000),
        )
        .unwrap();

        assert_eq!(arb.pressure(), PressureLevel::Critical);
        let evicted = arb.contain_oom();
        assert!(!evicted.is_empty());
        assert!(evicted.iter().all(|e| e.class.can_evict()));
        assert_ne!(arb.pressure(), PressureLevel::Critical);

        // Drain survivors other than ProtectedHost + CoreService to verify 0 leaked MiB/shares.
        let survivor_ids: Vec<WorkloadId> = arb
            .last_report()
            .allocations
            .iter()
            .filter(|a| !a.class.is_protected())
            .map(|a| a.id)
            .collect();
        for sid in survivor_ids {
            arb.unregister(sid).unwrap();
        }
        let clean = arb.rebalance();
        assert_eq!(clean.allocations.len(), 2);
        assert_eq!(clean.total_non_protected_resident_mib, 0);
        assert_eq!(clean.total_non_protected_target_mib, 0);
        assert_eq!(clean.total_balloon_reclaim_mib, 0);
        assert_eq!(clean.available_guest_mib, cap.guest_pool_mib);
        assert_eq!(
            clean
                .allocations
                .iter()
                .map(|a| a.cpu_share_permille)
                .sum::<u16>(),
            1_000
        );
    }

    let selftest = run_kernel_selftest().expect("kernel selftest passes");
    assert_eq!(selftest.leaked_ram_mib, 0);
    assert_eq!(selftest.leaked_vcpu_shares, 0);
    assert_eq!(selftest.protected_survivals, 2);
    assert!(arb.last_report().to_json().contains("\"ok\":true"));
}

#[test]
fn sixty_four_gib_runs_four_containers_and_25g_llm_while_focus_swap_rebalances_balloons() {
    // 64 GiB / 16c host cleanly accommodates desktop + services + 4 containers + 25 GiB LLM
    // without entering Critical OOM eviction, while balancing balloons on focus change.
    let cap64 = HostCapacity::from_hardware(65_536, 16);
    let mut arb64 = ResourceArbiter::new(cap64);
    arb64
        .register(WorkloadSpec::from_host(
            WorkloadId(1),
            "desktop",
            WorkloadClass::ProtectedHost,
            &cap64,
        ))
        .unwrap();
    arb64
        .register(WorkloadSpec::from_host(
            WorkloadId(2),
            "services",
            WorkloadClass::CoreService,
            &cap64,
        ))
        .unwrap();
    arb64
        .register(
            WorkloadSpec::from_host(WorkloadId(5), "llm-25g", WorkloadClass::LlmModel, &cap64)
                .with_ram_bounds(25_600, 25_600, 25_600)
                .with_resident_mib(25_600),
        )
        .unwrap();
    for id in 10..=13u64 {
        let cls = if id == 10 {
            WorkloadClass::FocusedForeground
        } else {
            WorkloadClass::ActiveBackground
        };
        let rep = arb64
            .register(
                WorkloadSpec::from_host(WorkloadId(id), &format!("c-{id}"), cls, &cap64)
                    .with_resident_mib(9_000),
            )
            .unwrap();
        assert!(
            rep.effective_host_reserve_mib
                + rep.effective_service_reserve_mib
                + rep.total_non_protected_target_mib
                <= cap64.total_ram_mib
        );
    }
    // Under 4 x 9 GiB (= 36 GiB) + 25 GiB LLM (= 61 GiB > 57.1 GiB pool), focus shift from 10->12
    // must deflate 12's balloon and inflate 10's balloon immediately without Critical OOM.
    let swapped = arb64.set_focus(WorkloadId(12)).unwrap();
    assert_eq!(
        swapped.allocation(WorkloadId(5)).unwrap().target_ram_mib,
        25_600
    );
    assert!(matches!(
        swapped.allocation(WorkloadId(12)).unwrap().balloon_action,
        BalloonAction::Deflate { delta_mib } if delta_mib > 0
    ));
    assert!(matches!(
        swapped.allocation(WorkloadId(10)).unwrap().balloon_action,
        BalloonAction::Inflate { delta_mib } if delta_mib > 0
    ));
}
