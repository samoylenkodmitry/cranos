use cranos_runtime::boot_profile::{
    BootMilestones, BootModelPlan, BootProfile, FallbackPolicy, LoadPromptQueue, PreferredBackend,
    enforce_fallback_policy, parse_model_cfg, resolve_boot_config,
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
