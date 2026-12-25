use cranos_boot_info::slots::LoaderTiming;
use cranos_runtime::boot_profile::{
    BootMilestones, BootModelPlan, BootProfile, COLD_BOOT_TARGET_MS, ColdBootTrace,
    FallbackPolicy, LoadPromptQueue, PreferredBackend, RawBootTrace, enforce_fallback_policy,
    parse_model_cfg, resolve_boot_config,
};

#[test]
fn model_cfg_parses_legacy_path_and_structured_profile_with_strict_validation() {
    let a = "vol0:/cranos/a.gguf";
    let b = "vol0:/cranos/b.gguf";

    // Unconfigured stays manual.
    assert_eq!(
        resolve_boot_config(false, None, [a, b].into_iter()),
        Ok(BootModelPlan::Manual)
    );

    // Legacy single-line path preserves exact default profile.
    assert_eq!(
        resolve_boot_config(false, Some(b.as_bytes()), [a, b].into_iter()),
        Ok(BootModelPlan::Discovered {
            index: 1,
            profile: BootProfile::new(),
        })
    );

    // Structured key=value MODEL.CFG with comments, profile, fallback policy, and open_chat=off.
    let cfg = b"# Configured workstation profile\n\
model=vol0:/cranos/a.gguf\n\
backend=gpu\n\
fallback=fail\n\
thinking=off\n\
tools=on\n\
open_chat=off\n";
    let plan = resolve_boot_config(false, Some(cfg), [a, b].into_iter()).unwrap();
    assert_eq!(
        plan,
        BootModelPlan::Discovered {
            index: 0,
            profile: BootProfile {
                backend: PreferredBackend::Gpu,
                fallback: FallbackPolicy::Fail,
                thinking: Some(false),
                tools: Some(true),
                open_chat: false,
            },
        }
    );

    // Preloaded takes precedence even when MODEL.CFG names a missing path.
    assert_eq!(
        resolve_boot_config(true, Some(b"vol0:/cranos/missing.gguf"), [a].into_iter()),
        Ok(BootModelPlan::Preloaded(BootProfile::new()))
    );

    // Preloaded still inherits valid profile options from MODEL.CFG when present.
    let preload_cfg = b"backend=cpu\nopen_chat=off\n";
    assert_eq!(
        resolve_boot_config(true, Some(preload_cfg), [a].into_iter()),
        Ok(BootModelPlan::Preloaded(BootProfile {
            backend: PreferredBackend::Cpu,
            fallback: FallbackPolicy::Cpu,
            thinking: None,
            tools: None,
            open_chat: false,
        }))
    );

    // Preloaded keeps preload identity priority when valid MODEL.CFG names another path + strict policy.
    let preload_strict = b"vol0:/cranos/other.gguf\nbackend=gpu\nfallback=fail\n";
    assert_eq!(
        resolve_boot_config(true, Some(preload_strict), [a].into_iter()),
        Ok(BootModelPlan::Preloaded(BootProfile {
            backend: PreferredBackend::Gpu,
            fallback: FallbackPolicy::Fail,
            thinking: None,
            tools: None,
            open_chat: true,
        }))
    );

    // Malformed policy in MODEL.CFG must surface even when preloaded instead of silently dropping strict policy.
    for bad_preload in [
        &b"backend=gpu\nfallback=fail\nbogus=1\n"[..],
        &b"backend=vulkan\nfallback=fail\n"[..],
        &b"backend=gpu\nfallback=retry\n"[..],
        &b"\xff\xfe"[..],
        &b"# comment only\n"[..],
    ] {
        assert!(
            resolve_boot_config(true, Some(bad_preload), [a].into_iter()).is_err(),
            "expected preloaded boot to surface malformed policy {:?}",
            String::from_utf8_lossy(bad_preload)
        );
    }

    // Corrupt, unknown, duplicate, missing-model, or ambiguous configs are rejected.
    for bad in [
        &b""[..],
        &b"# comment only\n"[..],
        &b"\xff\xfe"[..],
        &b"model=vol0:/cranos/a.gguf\nunknown=1\n"[..],
        &b"model=vol0:/cranos/a.gguf\nbackend=tpu\n"[..],
        &b"model=vol0:/cranos/a.gguf\nfallback=retry\n"[..],
        &b"model=vol0:/cranos/a.gguf\nbackend=cpu\nbackend=gpu\n"[..],
        &b"model=vol0:/cranos/a.gguf\nmodel=vol0:/cranos/b.gguf\n"[..],
        &b"backend=cpu\n"[..],
        &b"vol0:/cranos/missing.gguf"[..],
    ] {
        assert!(
            resolve_boot_config(false, Some(bad), [a, b].into_iter()).is_err(),
            "expected rejection for {:?}",
            String::from_utf8_lossy(bad)
        );
    }
    assert!(resolve_boot_config(false, Some(a.as_bytes()), [a, a].into_iter()).is_err());
    assert!(parse_model_cfg(&vec![b'a'; 1025]).is_err());
}

#[test]
fn fallback_policy_enforces_gpu_fail_and_allows_cpu_fallback() {
    let strict_gpu = BootProfile {
        backend: PreferredBackend::Gpu,
        fallback: FallbackPolicy::Fail,
        ..BootProfile::new()
    };
    assert_eq!(
        enforce_fallback_policy(strict_gpu, false, Some("gpu_compute_unavailable")),
        Err("gpu_compute_unavailable")
    );
    assert_eq!(enforce_fallback_policy(strict_gpu, true, None), Ok(()));

    let allow_cpu = BootProfile {
        backend: PreferredBackend::Gpu,
        fallback: FallbackPolicy::Cpu,
        ..BootProfile::new()
    };
    assert_eq!(
        enforce_fallback_policy(allow_cpu, false, Some("gpu_compute_unavailable")),
        Ok(())
    );
    let cpu_only = BootProfile {
        backend: PreferredBackend::Cpu,
        fallback: FallbackPolicy::Fail,
        ..BootProfile::new()
    };
    assert_eq!(
        enforce_fallback_policy(cpu_only, false, Some("configured_cpu_backend")),
        Ok(())
    );
}

#[test]
fn milestones_and_queued_prompt_track_readiness_recovery_and_cancellation() {
    let mut m = BootMilestones::new();
    m.mark_desktop_interactive(120);
    m.mark_desktop_interactive(999); // set once
    assert_eq!(m.desktop_interactive_ms, Some(120));

    m.mark_recovery("Model load cancelled", true);
    assert!(m.load_cancelled);
    assert_eq!(m.recovery_reason.as_deref(), Some("Model load cancelled"));

    m.mark_model_ready(450, true);
    assert_eq!(m.model_ready_ms, Some(450));
    assert_eq!(m.tools_ready_ms, Some(450));
    assert!(!m.load_cancelled);
    assert!(m.recovery_reason.is_none());

    m.mark_first_token(610);
    m.mark_first_token(900); // set once
    assert_eq!(m.first_token_ms, Some(610));

    m.mark_model_unloaded();
    assert_eq!(m.model_ready_ms, None);
    assert_eq!(m.tools_ready_ms, None);

    let mut q = LoadPromptQueue::new();
    assert!(q.enqueue("   ").is_err());
    q.enqueue("  hello world  ").unwrap();
    assert_eq!(q.enqueue("second prompt"), Err("a prompt is already queued"));
    assert_eq!(q.peek(), Some("hello world"));
    assert!(q.cancel());
    assert!(!q.cancel());
    assert_eq!(q.take_ready(), None);
    q.enqueue("first question").unwrap();
    assert_eq!(q.take_ready().as_deref(), Some("first question"));
    assert_eq!(q.take_ready(), None);
}

#[test]
fn cold_boot_trace_breaks_down_uefi_to_first_pixel_stages_and_handles_missing_handoff() {
    let hz = 3_000_000_000u64; // 3 GHz => 3000 ticks == 1 us
    let ms = |m: u64| m * 3_000_000;
    let raw = RawBootTrace {
        clock_source: String::from("CPUID"),
        tsc_hz: hz,
        has_efi_handoff: true,
        base_tsc: 1_000_000,
        kernel_entry_tsc: 1_000_000 + ms(220),
        uefi_timing: Some(LoaderTiming::new(
            1_000_000,
            1_000_000 + ms(30),
            1_000_000 + ms(60),
            1_000_000 + ms(140),
            1_000_000 + ms(150),
            1_000_000 + ms(215),
        )),
        phases: vec![
            ("cpu", 1_000_000 + ms(222)),
            ("memory", 1_000_000 + ms(225)),
            ("nvme", 1_000_000 + ms(245)),
            ("smp", 1_000_000 + ms(260)),
            ("frame", 1_000_000 + ms(310)),
            ("ready", 1_000_000 + ms(420)),
        ],
        nic_link_tsc: Some(1_000_000 + ms(330)),
        ipv4_ready_tsc: Some(1_000_000 + ms(390)),
        dhcp_ready_tsc: Some(1_000_000 + ms(390)),
        dns_configured_tsc: Some(1_000_000 + ms(390)),
        dns_resolved_tsc: Some(1_000_000 + ms(450)),
        snapshot_store_ready_tsc: Some(1_000_000 + ms(315)),
        snapshot_ready_tsc: Some(1_000_000 + ms(510)),
        snapshot_label: Some(String::from("base:@linux")),
        zygote_ready_tsc: Some(1_000_000 + ms(540)),
        first_app_pixel_tsc: Some(1_000_000 + ms(590)),
    };
    let trace = ColdBootTrace::from_raw(&raw);
    assert_eq!(trace.target_first_pixel_ms, COLD_BOOT_TARGET_MS);
    assert_eq!(trace.uefi_to_first_frame_ms, Some(310));
    assert_eq!(trace.within_1500ms_target, Some(true));

    assert_eq!(trace.milestones.efi_entry_us, Some(0));
    assert_eq!(trace.milestones.uefi_gop_us, Some(30_000));
    assert_eq!(trace.milestones.uefi_esp_us, Some(60_000));
    assert_eq!(trace.milestones.uefi_kernel_load_us, Some(140_000));
    assert_eq!(trace.milestones.uefi_paging_us, Some(150_000));
    assert_eq!(trace.milestones.uefi_exit_us, Some(215_000));
    assert_eq!(trace.milestones.kernel_entry_us, 220_000);
    assert_eq!(trace.milestones.smp_ready_us, Some(260_000));
    assert_eq!(trace.milestones.first_desktop_frame_us, Some(310_000));
    assert_eq!(trace.milestones.nic_link_us, Some(330_000));
    assert_eq!(trace.milestones.dhcp_ready_us, Some(390_000));
    assert_eq!(trace.milestones.dns_configured_us, Some(390_000));
    assert_eq!(trace.milestones.dns_resolved_us, Some(450_000));
    assert_eq!(trace.milestones.dns_ready_us, Some(450_000));
    assert_eq!(trace.milestones.snapshot_ready_us, Some(510_000));
    assert_eq!(trace.milestones.zygote_ready_us, Some(540_000));
    assert_eq!(trace.milestones.first_app_pixel_us, Some(590_000));

    let deltas = trace.stage_durations_us;
    assert_eq!(deltas.efi_total_us, Some(215_000));
    assert_eq!(deltas.uefi_to_kernel_entry_us, Some(5_000));
    assert_eq!(deltas.kernel_to_smp_us, Some(40_000));
    assert_eq!(deltas.smp_to_first_desktop_frame_us, Some(50_000));
    assert_eq!(deltas.efi_to_first_desktop_frame_us, Some(310_000));
    assert_eq!(deltas.nic_link_to_dhcp_us, Some(60_000));
    assert_eq!(deltas.efi_to_snapshot_ready_us, Some(510_000));
    assert_eq!(deltas.efi_to_zygote_ready_us, Some(540_000));
    assert_eq!(deltas.efi_to_first_app_pixel_us, Some(590_000));

    // Phases preserve monotonic sequence and exact interval deltas across UEFI + kernel.
    assert_eq!(trace.phases[0].name, "uefi_gop");
    assert_eq!(trace.phases[5].name, "entry");
    assert_eq!(trace.phases[5].delta_us, 5_000);
    assert_eq!(trace.phases.last().unwrap().name, "ready");
    assert!(trace.phases.windows(2).all(|w| w[0].at_us <= w[1].at_us));

    let json = trace.to_json();
    assert!(json.contains("\"clock_source\":\"CPUID\""));
    assert!(json.contains("\"uefi_to_first_frame_ms\":310"));
    assert!(json.contains("\"within_1500ms_target\":true"));
    assert!(json.contains("\"snapshot_label\":\"base:@linux\""));
    assert!(json.contains("\"first_app_pixel_us\":590000"));
    assert!(json.contains("\"name\":\"uefi_kernel\",\"at_us\":140000,\"delta_us\":80000"));

    // Without UEFI handoff, kernel entry is t=0 and UEFI target verdict stays null; over-budget flags false.
    let mut no_handoff = raw.clone();
    no_handoff.has_efi_handoff = false;
    no_handoff.base_tsc = raw.kernel_entry_tsc;
    no_handoff.uefi_timing = None;
    let legacy = ColdBootTrace::from_raw(&no_handoff);
    assert_eq!(legacy.uefi_to_first_frame_ms, None);
    assert_eq!(legacy.within_1500ms_target, None);
    assert_eq!(legacy.milestones.efi_entry_us, None);
    assert_eq!(legacy.milestones.kernel_entry_us, 0);
    assert_eq!(legacy.milestones.first_desktop_frame_us, Some(90_000));
    assert!(legacy.to_json().contains("\"within_1500ms_target\":null"));

    let mut slow = raw;
    slow.phases = vec![("frame", 1_000_000 + ms(1650))];
    let slow_trace = ColdBootTrace::from_raw(&slow);
    assert_eq!(slow_trace.uefi_to_first_frame_ms, Some(1650));
    assert_eq!(slow_trace.within_1500ms_target, Some(false));
}
