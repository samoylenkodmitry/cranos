// Host integration tests for Stream 48 (#5 / #1 / #2):
// shared-GPU thermal/Venus/VR co-existence pacer with hysteresis, deterministic KV-prefix
// reuse & invalidation across model switches/thinking/tools, lossless speculative draft
// parity audit + fail-closed fault latch, and 100-cycle churn + selftest.

use cranos_runtime::llm_runtime_policy::{
    CoexistenceInput, DraftParityFault, IDLE_MAX_STEP_BUDGET_US, KvInvalidationReason, KvPrefixKey,
    KvPrefixLedger, LlmCoexistencePacer, LlmPolicyError, MAX_DRAFT_DEPTH, MIN_DRAFT_DEPTH,
    SamplingMode, SpeculativeDraftController, ThermalZone, VENUS_MAX_STEP_BUDGET_US,
    VR_MAX_STEP_BUDGET_US, run_selftest,
};
use sha2::{Digest, Sha256};

fn hash(tag: &str) -> [u8; 32] {
    Sha256::digest(tag.as_bytes()).into()
}

#[test]
fn coexistence_pacing_matrix_venus_vr_and_thermal_hysteresis_zero_thrash() {
    let mut pacer = LlmCoexistencePacer::default();

    // 1. Idle desktop: <= 12 ms, speculative drafting allowed, generous expert cache target.
    let idle = pacer.evaluate(CoexistenceInput {
        gpu_temp_c: 75,
        cpu_temp_c: 68,
        gpu_power_mw: 75_000,
        active_venus_clients: 0,
        vr_streaming_active: false,
        vram_total_mib: 8192,
        vram_model_base_mib: 4096,
    });
    assert_eq!(idle.thermal_zone, ThermalZone::Normal);
    assert_eq!(idle.step_budget_us, IDLE_MAX_STEP_BUDGET_US);
    assert_eq!(idle.cooling_pause_ms, 0);
    assert!(idle.allow_speculative_draft);
    assert_eq!(idle.expert_cache_target_mib, 8192 - 4096 - 512);

    // 2. Two active Venus Chrome clients: strictly <= 8 ms step slice + reduced expert cache.
    let venus2 = pacer.evaluate(CoexistenceInput {
        gpu_temp_c: 75,
        cpu_temp_c: 72,
        gpu_power_mw: 92_000,
        active_venus_clients: 2,
        vr_streaming_active: false,
        vram_total_mib: 8192,
        vram_model_base_mib: 4096,
    });
    assert_eq!(venus2.thermal_zone, ThermalZone::Normal);
    assert!(venus2.step_budget_us <= VENUS_MAX_STEP_BUDGET_US);
    assert!(venus2.max_prefill_chunk < idle.max_prefill_chunk);
    assert!(venus2.expert_cache_target_mib < idle.expert_cache_target_mib);

    // 3. VR 120 Hz streaming: strictly <= 4 ms (and <= 8 ms), drafting paused to avoid bursts.
    let vr = pacer.evaluate(CoexistenceInput {
        gpu_temp_c: 75,
        cpu_temp_c: 72,
        gpu_power_mw: 95_000,
        active_venus_clients: 2,
        vr_streaming_active: true,
        vram_total_mib: 8192,
        vram_model_base_mib: 4096,
    });
    assert_eq!(vr.thermal_zone, ThermalZone::Normal);
    assert!(vr.step_budget_us <= VR_MAX_STEP_BUDGET_US);
    assert!(vr.step_budget_us <= VENUS_MAX_STEP_BUDGET_US);
    assert!(!vr.allow_speculative_draft);
    assert!(vr.expert_cache_target_mib < venus2.expert_cache_target_mib);

    // 4. Thermal ramp 75°C -> 88°C (smooth Backoff) -> 92°C (HardPause) -> 90/86/84°C (stays paused!) -> 82°C (Normal).
    let b88 = pacer.evaluate(CoexistenceInput {
        gpu_temp_c: 88,
        cpu_temp_c: 75,
        gpu_power_mw: 105_000,
        active_venus_clients: 2,
        vr_streaming_active: false,
        vram_total_mib: 8192,
        vram_model_base_mib: 4096,
    });
    assert_eq!(b88.thermal_zone, ThermalZone::Backoff);
    assert!(b88.step_budget_us > 0 && b88.step_budget_us <= VENUS_MAX_STEP_BUDGET_US);
    assert!(b88.cooling_pause_ms > 0);
    assert!(b88.preserve_model_weights && b88.preserve_venus_windows);

    let p92 = pacer.evaluate(CoexistenceInput {
        gpu_temp_c: 92,
        cpu_temp_c: 77,
        gpu_power_mw: 112_000,
        active_venus_clients: 2,
        vr_streaming_active: false,
        vram_total_mib: 8192,
        vram_model_base_mib: 4096,
    });
    assert_eq!(p92.thermal_zone, ThermalZone::HardPause);
    assert_eq!(p92.step_budget_us, 0);
    assert_eq!(p92.max_prefill_chunk, 0);
    assert!(!p92.allow_speculative_draft);
    assert!(p92.preserve_model_weights);
    assert!(p92.preserve_venus_windows);

    // Hysteresis holds HardPause without thrashing across 90°C, 88°C, 85°C, and 84°C.
    for hold_c in [90u8, 88, 85, 84] {
        let held = pacer.evaluate(CoexistenceInput {
            gpu_temp_c: hold_c,
            cpu_temp_c: 74,
            gpu_power_mw: 90_000,
            active_venus_clients: 2,
            vr_streaming_active: false,
            vram_total_mib: 8192,
            vram_model_base_mib: 4096,
        });
        assert_eq!(
            held.thermal_zone,
            ThermalZone::HardPause,
            "must remain in HardPause at {hold_c}°C until < 84°C"
        );
        assert_eq!(held.step_budget_us, 0);
    }

    // Cooling to 82°C cleanly resumes Normal with graphics-safe <= 8 ms slice and zero thrashing.
    let res82 = pacer.evaluate(CoexistenceInput {
        gpu_temp_c: 82,
        cpu_temp_c: 72,
        gpu_power_mw: 85_000,
        active_venus_clients: 2,
        vr_streaming_active: false,
        vram_total_mib: 8192,
        vram_model_base_mib: 4096,
    });
    assert_eq!(res82.thermal_zone, ThermalZone::Normal);
    assert!(res82.step_budget_us > 0 && res82.step_budget_us <= VENUS_MAX_STEP_BUDGET_US);
    assert_eq!(pacer.hard_pause_entries(), 1);
    assert_eq!(pacer.backoff_entries(), 1);
}

#[test]
fn kv_prefix_reuse_invalidation_across_model_switch_thinking_tools_and_eviction() {
    let mut kv = KvPrefixLedger::new(16).expect("create KV ledger");

    let key_q2 = KvPrefixKey {
        model_sha256: hash("qwen35-35b-q2_k"),
        system_prompt_sha256: hash("cranos-sys-v1"),
        tools_rev: 1,
        thinking_enabled: false,
        sampling_mode: SamplingMode::Greedy,
    };
    let key_cpu4b = KvPrefixKey {
        model_sha256: hash("qwen35-4b-cpu"),
        ..key_q2
    };
    let key_q4 = KvPrefixKey {
        model_sha256: hash("qwen35-35b-q4_k_m"),
        ..key_q2
    };
    let key_q4_think = KvPrefixKey {
        thinking_enabled: true,
        ..key_q4
    };
    let key_q4_tools2 = KvPrefixKey {
        tools_rev: 2,
        ..key_q4_think
    };
    let key_q4_nucleus = KvPrefixKey {
        sampling_mode: SamplingMode::Nucleus {
            top_p_bps: 9000,
            temp_milli: 700,
        },
        ..key_q4_tools2
    };

    // Initial Q2_K prompt + follow-up reusing exact LCP.
    let r1 = kv
        .plan_and_commit(key_q2, &[1, 2, 3, 4, 5, 6])
        .expect("initial Q2_K");
    assert_eq!(r1.reused_tokens, 0);
    assert_eq!(r1.prefill_tokens, 6);
    assert!(r1.full_reset);

    kv.append_generated_tokens(&[7, 8]).expect("append output");
    let r2 = kv
        .plan_and_commit(key_q2, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        .expect("reuse prefix");
    assert!(!r2.full_reset);
    assert_eq!(r2.reused_tokens, 8);
    assert_eq!(r2.prefill_tokens, 2);
    assert_eq!(r2.invalidation_reason, KvInvalidationReason::None);

    // Model switch Q2_K -> CPU 4B -> Q4_K_M: zero stale KV reuse on both transitions.
    let r3 = kv
        .plan_and_commit(key_cpu4b, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        .expect("switch to CPU 4B");
    assert!(r3.full_reset);
    assert_eq!(r3.reused_tokens, 0);
    assert_eq!(r3.prefill_tokens, 10);
    assert_eq!(r3.invalidation_reason, KvInvalidationReason::ModelChanged);

    let r4 = kv
        .plan_and_commit(key_q4, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        .expect("switch to Q4_K_M");
    assert!(r4.full_reset);
    assert_eq!(r4.reused_tokens, 0);
    assert_eq!(r4.invalidation_reason, KvInvalidationReason::ModelChanged);

    // Thinking toggle, tools revision bump, and sampling mode change each force full reset.
    let r5 = kv
        .plan_and_commit(key_q4_think, &[1, 2, 3, 4, 5, 6])
        .expect("thinking toggle");
    assert!(r5.full_reset);
    assert_eq!(r5.reused_tokens, 0);
    assert_eq!(
        r5.invalidation_reason,
        KvInvalidationReason::ThinkingToggled
    );

    let r6 = kv
        .plan_and_commit(key_q4_tools2, &[1, 2, 3, 4, 5, 6])
        .expect("tools rev bump");
    assert!(r6.full_reset);
    assert_eq!(r6.reused_tokens, 0);
    assert_eq!(
        r6.invalidation_reason,
        KvInvalidationReason::ToolsRevisionChanged
    );

    let r7 = kv
        .plan_and_commit(key_q4_nucleus, &[1, 2, 3, 4, 5, 6])
        .expect("sampling change");
    assert!(r7.full_reset);
    assert_eq!(r7.reused_tokens, 0);
    assert_eq!(
        r7.invalidation_reason,
        KvInvalidationReason::SamplingModeChanged
    );

    // Bounded context eviction: 22-token prompt into 16-token context evicts 6 head tokens cleanly.
    let long_prompt: Vec<u32> = (1..=22).collect();
    let r8 = kv
        .plan_and_commit(key_q4_nucleus, &long_prompt)
        .expect("bounded context eviction");
    assert_eq!(r8.evicted_tokens, 6);
    assert_eq!(r8.resulting_cached_len, 16);
    assert_eq!(kv.cached_tokens(), &(7..=22).collect::<Vec<u32>>()[..]);
    assert_eq!(
        r8.invalidation_reason,
        KvInvalidationReason::ContextWindowShifted
    );

    // Explicit invalidation clears active state completely.
    kv.invalidate();
    assert!(kv.active_key().is_none());
    assert!(kv.cached_tokens().is_empty());

    // Zero model SHA-256 fails closed.
    let bad_key = KvPrefixKey {
        model_sha256: [0u8; 32],
        ..key_q2
    };
    assert!(matches!(
        kv.plan_and_commit(bad_key, &[1, 2]),
        Err(LlmPolicyError::InvalidConfig(_))
    ));
}

#[test]
fn speculative_draft_hysteresis_parity_fault_and_100_cycle_churn() {
    let mut ctrl = SpeculativeDraftController::new(1);
    assert_eq!(ctrl.current_depth(), MIN_DRAFT_DEPTH);

    // 1. High-acceptance ramp across worker counts 1..=32 reaches MAX_DRAFT_DEPTH (7).
    for (round, workers) in [1u16, 2, 4, 8, 12, 16, 24, 32].into_iter().enumerate() {
        let d = ctrl.current_depth();
        let batch: Vec<u32> = (0..=u32::from(d))
            .map(|k| 500 + (round as u32) * 32 + k)
            .collect();
        let summary = ctrl
            .verify_lossless_speculative_round(&batch, &batch, d, d, workers, 64)
            .expect("lossless parity matches");
        assert!(summary.drafting_enabled);
        assert_eq!(summary.acceptance_bps, 10_000);
    }
    assert_eq!(ctrl.current_depth(), MAX_DRAFT_DEPTH);

    // 2. Low acceptance immediately reduces depth and arms cooldown hysteresis.
    let low = ctrl
        .verify_lossless_speculative_round(&[77, 88], &[77, 88], 7, 1, 16, 32)
        .expect("low acceptance still lossless");
    assert_eq!(low.next_depth, 5);
    assert_eq!(low.cooldown_remaining, 3);

    // During cooldown, moderate high acceptance (80%) decrements cooldown without thrashing depth back up.
    let cool_step = ctrl
        .verify_lossless_speculative_round(&[1, 2, 3, 4, 5], &[1, 2, 3, 4, 5], 5, 4, 16, 32)
        .expect("cooldown step");
    assert_eq!(cool_step.next_depth, 5);
    assert_eq!(cool_step.cooldown_remaining, 2);

    // 3. Inject single-token greedy mismatch -> immediately trips DraftParityFault & disables drafting fail-closed!
    let fault_err = ctrl
        .verify_lossless_speculative_round(&[10, 20, 999, 40], &[10, 20, 30, 40], 3, 3, 12, 16)
        .expect_err("divergence must fail closed");
    assert_eq!(
        fault_err,
        LlmPolicyError::DraftParityDivergence(DraftParityFault {
            round_index: 11,
            worker_count: 12,
            chunk_size: 16,
            position: 2,
            expected_token: 30,
            actual_token: 999,
        })
    );
    assert!(!ctrl.is_enabled());
    assert_eq!(ctrl.current_depth(), MIN_DRAFT_DEPTH);
    assert!(ctrl.fault_receipt().is_some());

    // Subsequent calls remain rejected fail-closed until explicit model reload reset.
    assert!(matches!(
        ctrl.verify_lossless_speculative_round(&[1, 2], &[1, 2], 1, 1, 4, 16),
        Err(LlmPolicyError::DraftDisabledByParityFault(_))
    ));

    ctrl.reset_after_model_reload(3);
    assert!(ctrl.is_enabled());
    assert!(ctrl.fault_receipt().is_none());

    // 4. 100-cycle combined pacer + KV + speculative churn.
    let mut pacer = LlmCoexistencePacer::default();
    let mut kv = KvPrefixLedger::new(256).expect("churn kv");
    for cycle in 0..100u64 {
        let gpu_temp = match cycle % 4 {
            0 => 76,
            1 => 87,
            2 => 92,
            _ => 81,
        };
        let venus = (cycle % 3) as u16;
        let vr = cycle % 10 == 0;
        let slice = pacer.evaluate(CoexistenceInput {
            gpu_temp_c: gpu_temp,
            cpu_temp_c: 72,
            gpu_power_mw: 95_000,
            active_venus_clients: venus,
            vr_streaming_active: vr,
            vram_total_mib: 8192,
            vram_model_base_mib: 4096,
        });
        if venus > 0 || vr {
            assert!(slice.step_budget_us <= VENUS_MAX_STEP_BUDGET_US);
        } else {
            assert!(slice.step_budget_us <= IDLE_MAX_STEP_BUDGET_US);
        }

        let key = KvPrefixKey {
            model_sha256: hash(if cycle % 5 == 0 { "m-a" } else { "m-b" }),
            system_prompt_sha256: hash("sys"),
            tools_rev: cycle / 25,
            thinking_enabled: (cycle / 10).is_multiple_of(2),
            sampling_mode: SamplingMode::Greedy,
        };
        let prompt: Vec<u32> = (0..12).map(|t| t + ((cycle % 3) as u32)).collect();
        let _ = kv.plan_and_commit(key, &prompt).expect("churn kv commit");

        let d = ctrl.current_depth();
        let accepted = if cycle % 7 == 0 { 0 } else { d };
        let emitted: Vec<u32> = (0..=u32::from(accepted))
            .map(|t| 10_000 + (cycle as u32) * 16 + t)
            .collect();
        let workers = ((cycle % 32) + 1) as u16;
        let chunk = (((cycle % 4) + 1) * 32) as u16;
        let _ = ctrl
            .verify_lossless_speculative_round(&emitted, &emitted, d, accepted, workers, chunk)
            .expect("churn lossless round");
    }
    assert_eq!(pacer.evaluations(), 100);
    assert_eq!(kv.stats().total_queries, 100);
    assert!(ctrl.is_enabled());

    // 5. Built-in kernel selftest entry point must pass all invariants.
    let report = run_selftest().expect("run_selftest passes");
    assert!(report.max_graphics_step_budget_us <= VENUS_MAX_STEP_BUDGET_US);
    assert!(report.thermal_hysteresis_verified);
    assert!(report.parity_fault_fail_closed_verified);
    assert_eq!(report.peak_draft_depth_reached, MAX_DRAFT_DEPTH);
    assert!(report.kv_invalidations_verified >= 4);
}
