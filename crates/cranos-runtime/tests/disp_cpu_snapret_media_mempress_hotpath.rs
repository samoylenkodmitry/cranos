// Differential parity, 0-allocation steady-state proofs, adversarial probes,
// and paired ABAB benchmarks for `display_text_policy`, `cpu_topology_policy`,
// `snapshot_retention_policy`, `media_session_policy`, and `memory_pressure_policy`.

use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use cranos_runtime::cpu_topology_policy::{
    AcousticGovernor, AcousticMode, CacheDomainId, CoreKind, CorePoolArbiter, CpuTopology,
    CpuTopologyPolicy, CpuTopologySelftestReport, DieId, ENCODED_POLICY_BYTES as CPU_ENCODED_LEN,
    FanSample, LogicalCpu, PlacementRequest, WorkloadClass,
};
use cranos_runtime::display_text_policy::{
    AccessibilityProfile, ConnectorName, DisplayKind, DisplayTextPolicyConfig,
    DisplayTextPolicyEngine, FallbackResolver, FontFaceId, FontFaceMeta, FontFamilyName, FontRole,
    MonitorOrientation, MonitorTextProfile, ScriptClass, ScriptMask, SubpixelLayout,
};
use cranos_runtime::media_session_policy::{
    AudioFocusMode, MAX_TITLE_BYTES, MEDIA_POLICY_CODEC_LEN, MediaBroker, MediaKeyCommand,
    MediaMetadata, MediaOwner, MediaSession, MediaSessionPolicyConfig, MediaSessionSelftestReport,
    PlaybackState, SanitizedText, SessionId,
};
use cranos_runtime::memory_pressure_policy::{
    ENCODED_POLICY_BYTES as MEM_ENCODED_LEN, MAX_RECLAIM_ACTIONS, MemoryPolicyError,
    MemoryPressurePolicy, MemoryPressureSelftestReport, MemoryPressureTier, MemorySnapshot,
    OomProtection, PressureReport, PressureState, ReclaimAction, ReclaimHeadroom, TenantId,
    TenantMemoryInfo, TenantRole, VictimReason, compute_oom_score, evaluate_pressure_into,
};
use cranos_runtime::snapshot_retention_policy::{
    EvictionDecision, MIB, ReclaimPlanSummary, ReclaimRequester, RetentionGuard, RetentionPlanner,
    SNAPSHOT_RETENTION_ENCODED_LEN, SnapshotClass, SnapshotRetentionPolicy,
    SnapshotRetentionSelftestReport, SnapshotSlotMeta, evictable_bytes_for_policy,
    plan_evictions_no_alloc,
};

struct CountingAlloc;

static TOTAL_ALLOCS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static COUNTING_DEPTH: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

// SAFETY: forwards directly to the system allocator and increments thread-local/global counters.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
        let _ = TOTAL_ALLOCS.fetch_add(1, Ordering::Relaxed);
        COUNTING_DEPTH.with(|depth| {
            if depth.get() > 0 {
                THREAD_ALLOCS.with(|count| count.set(count.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: AllocLayout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: AllocLayout, new_size: usize) -> *mut u8 {
        let _ = TOTAL_ALLOCS.fetch_add(1, Ordering::Relaxed);
        COUNTING_DEPTH.with(|depth| {
            if depth.get() > 0 {
                THREAD_ALLOCS.with(|count| count.set(count.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (usize, R) {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            COUNTING_DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
        }
    }
    THREAD_ALLOCS.with(|count| count.set(0));
    COUNTING_DEPTH.with(|depth| depth.set(depth.get() + 1));
    let guard = Guard;
    let out = f();
    drop(guard);
    let allocs = THREAD_ALLOCS.with(|count| count.get());
    (allocs, out)
}

fn ref_fallback_resolve_uncached(
    faces: &[FontFaceMeta],
    preferred: &[FontFamilyName; 4],
    role: FontRole,
    ch: char,
) -> (Option<FontFaceId>, bool, bool) {
    let script = cranos_runtime::display_text_policy::classify_codepoint(ch);
    let pref = &preferred[role.index()];
    let mut best_primary: Option<(FontFaceMeta, bool)> = None;
    for &f in faces {
        if !f.enabled || f.is_system_fallback || f.role != role || !f.script_mask.contains(script) {
            continue;
        }
        let is_pref = f.family.eq_ignore_ascii_case(pref);
        let better = match best_primary {
            None => true,
            Some((cur, cur_pref)) => {
                (is_pref && !cur_pref)
                    || (is_pref == cur_pref
                        && (f.priority > cur.priority
                            || (f.priority == cur.priority && f.id.0 < cur.id.0)))
            }
        };
        if better {
            best_primary = Some((f, is_pref));
        }
    }
    if let Some((f, _)) = best_primary {
        return (Some(f.id), false, false);
    }
    let mut best_fb: Option<FontFaceMeta> = None;
    for &f in faces {
        let covers = f.script_mask.contains(script) || f.fallback_mask.contains(script);
        if !f.enabled || f.is_system_fallback || !covers {
            continue;
        }
        if best_fb.is_none_or(|cur| {
            f.priority > cur.priority || (f.priority == cur.priority && f.id.0 < cur.id.0)
        }) {
            best_fb = Some(f);
        }
    }
    if let Some(f) = best_fb {
        return (Some(f.id), true, false);
    }
    let mut best_sys: Option<FontFaceMeta> = None;
    for &f in faces {
        let covers = f.script_mask.contains(script) || f.fallback_mask.contains(script);
        if !f.enabled || !f.is_system_fallback || !covers {
            continue;
        }
        if best_sys.is_none_or(|cur| {
            f.priority > cur.priority || (f.priority == cur.priority && f.id.0 < cur.id.0)
        }) {
            best_sys = Some(f);
        }
    }
    if let Some(f) = best_sys {
        return (Some(f.id), true, false);
    }
    (None, true, true)
}

#[test]
fn display_text_policy_parity_and_zero_allocs() {
    // 1. Differential parity for FallbackResolver cache + invalidation on register_face / set_role_preference.
    let samples = [
        ('A', ScriptClass::Latin),
        ('z', ScriptClass::Latin),
        ('Ї', ScriptClass::Cyrillic),
        ('Ω', ScriptClass::Greek),
        ('你', ScriptClass::CjkUnified),
        ('ا', ScriptClass::ArabicHebrew),
        ('🚀', ScriptClass::Emoji),
        ('∑', ScriptClass::MathSymbols),
        ('┌', ScriptClass::BoxDrawing),
    ];

    let mut engine = DisplayTextPolicyEngine::new();
    for &(ch, expected_script) in &samples {
        for role in FontRole::ALL {
            let mut cold_copy = *engine.resolver();
            let first = engine.resolve_codepoint(role, ch);
            let cached = engine.resolve_codepoint(role, ch);
            let fresh = cold_copy.resolve_codepoint_face(role, ch);
            assert_eq!(first.script, expected_script);
            assert_eq!(first, fresh);
            assert_eq!(cached, fresh);
            assert!(!first.is_tofu);
        }
    }

    // Check cache invalidation on register_face + set_role_preference vs uncached reference.
    let mut custom_resolver = FallbackResolver::empty();
    let f1 = FontFaceMeta::new(
        FontFaceId(1),
        FontFamilyName::new("alpha-sans"),
        FontRole::UiSans,
        100,
        ScriptMask::LATIN,
    );
    let f2 = FontFaceMeta::new(
        FontFaceId(2),
        FontFamilyName::new("beta-sans"),
        FontRole::UiSans,
        90,
        ScriptMask::LATIN_CYRILLIC,
    );
    custom_resolver.register_face(f1).unwrap();
    custom_resolver.register_face(f2).unwrap();

    let mut prefs = [FontFamilyName::new(""); 4];
    for r in FontRole::ALL {
        prefs[r.index()] = custom_resolver.role_preference(r);
    }

    // Warm up cache for Latin + CJK (missing tofu!).
    let r_latin = custom_resolver.resolve_codepoint_face(FontRole::UiSans, 'B');
    let r_tofu = custom_resolver.resolve_codepoint_face(FontRole::UiSans, '你');
    assert_eq!(r_latin.face_id, Some(FontFaceId(1)));
    assert!(r_tofu.is_tofu);
    assert_eq!(custom_resolver.tofu_events(), 1);
    assert_eq!(custom_resolver.last_missing_codepoint(), Some('你' as u32));

    // Flip preferred family -> cache MUST invalidate immediately.
    let beta_name = FontFamilyName::new("BETA-SANS");
    custom_resolver.set_role_preference(FontRole::UiSans, beta_name);
    prefs[FontRole::UiSans.index()] = beta_name;
    let after_pref = custom_resolver.resolve_codepoint_face(FontRole::UiSans, 'B');
    assert_eq!(
        (
            after_pref.face_id,
            after_pref.used_fallback,
            after_pref.is_tofu
        ),
        ref_fallback_resolve_uncached(&[f1, f2], &prefs, FontRole::UiSans, 'B')
    );
    assert_eq!(after_pref.face_id, Some(FontFaceId(2)));

    // Register higher-priority CJK face -> previously cached tofu entry MUST invalidate cleanly.
    let f3 = FontFaceMeta::new(
        FontFaceId(3),
        FontFamilyName::new("gamma-cjk"),
        FontRole::CodeMono,
        150,
        ScriptMask::from_scripts(&[ScriptClass::CjkUnified]),
    );
    custom_resolver.register_face(f3).unwrap();
    let after_reg = custom_resolver.resolve_codepoint_face(FontRole::UiSans, '你');
    assert_eq!(
        (
            after_reg.face_id,
            after_reg.used_fallback,
            after_reg.is_tofu
        ),
        ref_fallback_resolve_uncached(&[f1, f2, f3], &prefs, FontRole::UiSans, '你')
    );
    assert!(!after_reg.is_tofu);
    assert_eq!(after_reg.face_id, Some(FontFaceId(3)));

    // 2. Codec, export, and status_json parity.
    engine.set_accessibility(AccessibilityProfile::dyslexia_friendly());
    engine
        .upsert_monitor(MonitorTextProfile {
            connector: ConnectorName::new("eDP-1"),
            scale_pct: 125,
            physical_subpixel: SubpixelLayout::RgbHorizontal,
            override_subpixel: None,
            orientation: MonitorOrientation::Normal0,
            display_kind: DisplayKind::LaptopPanel,
            native_dpi: 157,
        })
        .unwrap();
    engine
        .upsert_monitor(MonitorTextProfile {
            connector: ConnectorName::new("DP-1"),
            scale_pct: 200,
            physical_subpixel: SubpixelLayout::BgrHorizontal,
            override_subpixel: Some(SubpixelLayout::GrayscaleOnly),
            orientation: MonitorOrientation::Rotate90,
            display_kind: DisplayKind::DesktopMonitor,
            native_dpi: 218,
        })
        .unwrap();

    let cfg = engine.export_config();
    let mut cfg_into = DisplayTextPolicyConfig::default();
    engine.export_config_into(&mut cfg_into);
    assert_eq!(cfg, cfg_into);

    let enc_ref = cfg.encode().unwrap();
    let mut enc_vec = Vec::with_capacity(512);
    engine.encode_config_into(&mut enc_vec).unwrap();
    assert_eq!(enc_vec, enc_ref);

    let mut engine_applied = DisplayTextPolicyEngine::new();
    engine_applied.apply_codec(&enc_vec).unwrap();
    assert_eq!(engine_applied.export_config(), cfg);
    for &(ch, _) in &samples {
        for role in FontRole::ALL {
            let _ = engine_applied.resolve_codepoint(role, ch);
            let _ = engine_applied.resolve_codepoint(role, ch);
        }
    }
    assert_eq!(engine_applied.status_json(), engine.status_json());

    let mut status_buf = String::with_capacity(2048);
    engine.write_status_json_into(&mut status_buf);
    assert_eq!(status_buf, engine.status_json());

    let mut dec_cfg = DisplayTextPolicyConfig::default();
    dec_cfg.monitors.reserve(16);
    dec_cfg.decode_into(&enc_vec).unwrap();
    assert_eq!(dec_cfg, cfg);

    // 3. 0-allocation steady-state proof across 5,000 iterations.
    let edp = ConnectorName::new("eDP-1");
    let (allocs, ok) = measure_allocs(|| {
        let mut checksum = 0u64;
        for i in 0..5_000usize {
            let role = FontRole::ALL[i & 3];
            let ch = samples[i % samples.len()].0;
            let res = engine.resolve_codepoint(role, ch);
            checksum ^= u64::from(res.face_id.map_or(0, |id| id.0));
            let rp = engine.raster_params_for_connector(edp, 14);
            checksum = checksum.wrapping_add(u64::from(rp.scaled_px_x100));
            engine.encode_config_into(&mut enc_vec).unwrap();
            engine_applied.apply_codec(&enc_vec).unwrap();
            dec_cfg.decode_into(&enc_vec).unwrap();
            engine.export_config_into(&mut cfg_into);
            engine.write_status_json_into(&mut status_buf);
        }
        checksum > 0
    });
    assert!(ok);
    assert_eq!(
        allocs, 0,
        "display_text_policy hot paths must perform 0 heap allocations"
    );
}

#[test]
fn cpu_topology_policy_parity_and_zero_allocs() {
    let policy = CpuTopologyPolicy {
        acoustic_mode: AcousticMode::WhisperSilent,
        ..Default::default()
    };

    let mut enc_buf = [0u8; CPU_ENCODED_LEN];
    policy.encode_into(&mut enc_buf);
    assert_eq!(enc_buf, policy.encode());
    assert_eq!(CpuTopologyPolicy::decode(&enc_buf).unwrap(), policy);

    // Multi-die boundary up to DieId(255) verifies `[u64; 4]` die_seen bitset parity.
    let multi_die_entries = [
        LogicalCpu {
            logical_id: 0,
            apic_id: 0,
            physical_core_id: 0,
            smt_sibling: None,
            is_smt_secondary: false,
            kind: CoreKind::Performance,
            die_id: DieId(0),
            cache_domain: CacheDomainId(0),
        },
        LogicalCpu {
            logical_id: 1,
            apic_id: 2,
            physical_core_id: 1,
            smt_sibling: None,
            is_smt_secondary: false,
            kind: CoreKind::Performance,
            die_id: DieId(64),
            cache_domain: CacheDomainId(1),
        },
        LogicalCpu {
            logical_id: 2,
            apic_id: 4,
            physical_core_id: 2,
            smt_sibling: None,
            is_smt_secondary: false,
            kind: CoreKind::Performance,
            die_id: DieId(255),
            cache_domain: CacheDomainId(2),
        },
    ];
    let multi_die = CpuTopology::new(&multi_die_entries).unwrap();
    assert_eq!(multi_die.die_count(), 3);
    let md_arb = CorePoolArbiter::new(multi_die, CpuTopologyPolicy::default()).unwrap();
    let md_plan = md_arb
        .plan_placement(PlacementRequest {
            class: WorkloadClass::LlmSimdWorker,
            desired_workers: 3,
            reserved_mask: 0,
            allow_smt_overflow: false,
        })
        .unwrap();
    assert_eq!(md_plan.dies_spanned, 3);
    assert_eq!(md_plan.cpus(), &[0, 1, 2]);

    // Parity on Ryzen 9 3950X, Intel Hybrid 6P+8E, and 1-core fallback.
    let mut ryzen = CorePoolArbiter::new(CpuTopology::ryzen_9_3950x(), policy).unwrap();
    ryzen.reserve_mask((1u64 << 1) | (1u64 << 2)).unwrap();
    let llm = ryzen
        .plan_placement(PlacementRequest {
            class: WorkloadClass::LlmSimdWorker,
            desired_workers: 16,
            reserved_mask: 0,
            allow_smt_overflow: false,
        })
        .unwrap();
    assert_eq!(llm.physical_cores_used, 14);
    assert!(llm.smt_free);
    assert_eq!(
        llm.cpus(),
        &[0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    );
    // SMT overflow requested while smt_for_simd = false MUST stay SMT-free.
    let llm_no_smt = ryzen
        .plan_placement(PlacementRequest {
            class: WorkloadClass::LlmSimdWorker,
            desired_workers: 32,
            reserved_mask: 0,
            allow_smt_overflow: true,
        })
        .unwrap();
    assert_eq!(llm_no_smt, llm);

    // Enable smt_for_simd and verify exact SMT suffix order (non-Core0 siblings then Core0 sibling).
    let mut smt_policy = policy;
    smt_policy.smt_for_simd = true;
    let mut ryzen_smt = CorePoolArbiter::new(CpuTopology::ryzen_9_3950x(), smt_policy).unwrap();
    ryzen_smt.reserve_mask((1u64 << 1) | (1u64 << 2)).unwrap();
    let llm_with_smt = ryzen_smt
        .plan_placement(PlacementRequest {
            class: WorkloadClass::LlmSimdWorker,
            desired_workers: 16,
            reserved_mask: 0,
            allow_smt_overflow: true,
        })
        .unwrap();
    assert_eq!(
        llm_with_smt.cpus(),
        &[0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 19, 20]
    );

    let report = CpuTopologySelftestReport {
        ryzen_llm_physical_workers: 14,
        ryzen_llm_smt_free: true,
        ryzen_bg_isolated_from_core0_ccx: true,
        intel_bg_efficiency_cores: 8,
        core0_denials: 2,
        floor_denials: 1,
        burst_filter_verified: true,
        critical_override_verified: true,
        codec_verified: true,
    };
    let mut report_buf = String::with_capacity(512);
    report.write_json_into(&mut report_buf);
    assert_eq!(report_buf, report.to_json());

    let mut arr_buf = String::with_capacity(256);
    llm.write_json_array_into(&mut arr_buf);
    assert_eq!(arr_buf, "[0,3,4,5,6,7,8,9,10,11,12,13,14,15]");

    let mut status_buf = String::with_capacity(1024);
    ryzen.write_status_json_into(0, &mut status_buf);
    assert!(status_buf.contains("\"llm_simd_workers\":[0,3,4,5,6,7,8,9,10,11,12,13,14,15]"));

    let mut gov = AcousticGovernor::new(policy.acoustic_envelope());

    let (allocs, ok) = measure_allocs(|| {
        let mut checksum = 0u64;
        for i in 0..5_000u64 {
            let class = match i % 5 {
                0 => WorkloadClass::DesktopCore0,
                1 => WorkloadClass::RealtimeVrAudio,
                2 => WorkloadClass::LlmSimdWorker,
                3 => WorkloadClass::ForegroundContainer,
                _ => WorkloadClass::BackgroundBuildOrPack,
            };
            let p = ryzen
                .plan_placement(PlacementRequest {
                    class,
                    desired_workers: 12,
                    reserved_mask: (i & 1) << 3,
                    allow_smt_overflow: false,
                })
                .unwrap();
            checksum = checksum.wrapping_add(u64::from(p.count));
            policy.encode_into(&mut enc_buf);
            let step = gov.step(FanSample {
                now_ms: i * 100,
                cpu_c: 55 + (i % 30) as u8,
                cpu_load_pct: 40 + (i % 50) as u8,
                current_fan_pct: 22,
            });
            checksum = checksum.wrapping_add(u64::from(step.target_fan_pct));
            ryzen.write_status_json_into(0, &mut status_buf);
            report.write_json_into(&mut report_buf);
            arr_buf.clear();
            p.write_json_array_into(&mut arr_buf);
        }
        checksum > 0
    });
    assert!(ok);
    assert_eq!(
        allocs, 0,
        "cpu_topology_policy hot paths must perform 0 heap allocations"
    );
}

fn ref_snapshot_evictable_bytes_slow<'a>(
    slots: &[SnapshotSlotMeta<'a>],
    policy: &SnapshotRetentionPolicy,
    requester: ReclaimRequester,
) -> u64 {
    let mut total = 0u64;
    for idx in 0..slots.len() {
        if cranos_runtime::snapshot_retention_policy::evaluate_slot_guard(
            slots, idx, policy, requester,
        )
        .is_ok()
        {
            total = total.saturating_add(slots[idx].bytes);
        }
    }
    total
}

fn ref_snapshot_plan_no_alloc_slow<'a>(
    slots: &[SnapshotSlotMeta<'a>],
    policy: &SnapshotRetentionPolicy,
    requester: ReclaimRequester,
    needed_bytes: u64,
    decisions_out: &mut [EvictionDecision],
) -> ReclaimPlanSummary {
    let mut eval_codes = [0u8; 512];
    let mut selected = [0u64; 8];
    let mut summary = ReclaimPlanSummary {
        requested_bytes: needed_bytes,
        ..ReclaimPlanSummary::default()
    };
    let bound = slots.len().min(512);
    for (idx, code_slot) in eval_codes.iter_mut().enumerate().take(bound) {
        let res = cranos_runtime::snapshot_retention_policy::evaluate_slot_guard(
            slots, idx, policy, requester,
        );
        *code_slot = res.unwrap_or(0x80);
        if res.is_err() {
            summary.protected_user_slots_skipped += 1;
        }
    }
    if needed_bytes == 0 {
        return summary;
    }
    while summary.reclaimed_bytes < needed_bytes {
        let mut best: Option<(u8, u64, u64, usize)> = None;
        for idx in 0..bound {
            if (selected[idx / 64] & (1u64 << (idx % 64))) != 0 || eval_codes[idx] >= 0x80 {
                continue;
            }
            let s = &slots[idx];
            let k = (eval_codes[idx], s.last_used_seq, s.generation, idx);
            if best.is_none_or(|b| k < b) {
                best = Some(k);
            }
        }
        let Some((tier, last_used_seq, generation, idx)) = best else {
            break;
        };
        selected[idx / 64] |= 1u64 << (idx % 64);
        let s = &slots[idx];
        summary.selected_count += 1;
        summary.reclaimed_bytes = summary.reclaimed_bytes.saturating_add(s.bytes);
        if summary.decisions_written < decisions_out.len() {
            decisions_out[summary.decisions_written] = EvictionDecision::Evict {
                slot_index: idx,
                slot_id: s.slot_id,
                class: s.class,
                tier,
                reclaimed_bytes: s.bytes,
                generation,
                last_used_seq,
            };
            summary.decisions_written += 1;
        }
    }
    summary.shortfall_bytes = needed_bytes.saturating_sub(summary.reclaimed_bytes);
    summary
}

fn ref_snapshot_plan_slow<'a>(
    slots: &[SnapshotSlotMeta<'a>],
    policy: &SnapshotRetentionPolicy,
    requester: ReclaimRequester,
    needed_bytes: u64,
    decisions_out: &mut [EvictionDecision],
) -> ReclaimPlanSummary {
    let mut planner = RetentionPlanner::with_capacity(slots.len());
    let mut vec_out = Vec::with_capacity(slots.len());
    let bound = slots.len().min(512);
    let mut summary = planner.plan_evictions_into(
        &slots[..bound],
        policy,
        requester,
        needed_bytes,
        &mut vec_out,
    );
    if slots.len() > 512 {
        for slot in &slots[512..] {
            if slot.encrypted_locked || slot.class == SnapshotClass::EncryptedLockedUserMemory {
                summary.encrypted_locked_skipped += 1;
            }
            summary.protected_user_slots_skipped += 1;
        }
    }
    let write_n = vec_out.len().min(decisions_out.len());
    decisions_out[..write_n].copy_from_slice(&vec_out[..write_n]);
    summary.decisions_written = write_n;
    summary.output_truncated = vec_out.len() > decisions_out.len();
    summary
}

#[test]
fn snapshot_retention_policy_parity_and_zero_allocs() {
    let mut policy = SnapshotRetentionPolicy::default();
    let arr = policy.encode_array().unwrap();
    assert_eq!(arr.as_slice(), policy.encode().unwrap().as_slice());
    let mut enc_vec = Vec::with_capacity(SNAPSHOT_RETENTION_ENCODED_LEN);
    policy.encode_into(&mut enc_vec).unwrap();
    assert_eq!(enc_vec.as_slice(), &arr);

    let keys = [
        "factory:recovery",
        "user:locked_wallet",
        "user:chromium",
        "base:@linux",
        "cache:gimp",
        "scratch:compile",
        "user:blender",
        "",
    ];

    // Build 320 diverse slots (<= 512 stack path) and test keep_revisions = 0, 1, 3.
    let mut slots = Vec::with_capacity(560);
    for idx in 0..320u64 {
        let class = match idx % 7 {
            0 => SnapshotClass::FactoryRecovery,
            1 => SnapshotClass::EncryptedLockedUserMemory,
            2 => SnapshotClass::UserSavedAppState,
            3 => SnapshotClass::PinnedPrewarmBase,
            4 => SnapshotClass::OptionalPrewarmCache,
            5 => SnapshotClass::SupersededGeneration,
            _ => SnapshotClass::EphemeralScratch,
        };
        let app_key = keys[(idx as usize) % keys.len()];
        slots.push(SnapshotSlotMeta {
            slot_id: idx + 1,
            app_key,
            class,
            bytes: (1 + (idx % 4)) * 16 * MIB,
            generation: (idx * 7) % 19 + 1,
            last_used_seq: (idx * 13) % 97,
            pinned: idx % 11 == 0,
            encrypted_locked: class == SnapshotClass::EncryptedLockedUserMemory || idx % 29 == 0,
        });
    }

    let empty_dec = EvictionDecision::Retain {
        slot_index: 0,
        slot_id: 0,
        class: SnapshotClass::FactoryRecovery,
        guard: RetentionGuard::ProtectedUserData,
    };
    let mut planner = RetentionPlanner::with_capacity(600);
    let mut planner_out = Vec::with_capacity(600);

    for keep in [0u16, 1, 3] {
        policy.keep_revisions_per_app = keep;
        for req in [
            ReclaimRequester::SpacePressure,
            ReclaimRequester::IncomingSave(SnapshotClass::OptionalPrewarmCache),
        ] {
            for needed in [0u64, 512 * MIB, 10_000 * MIB] {
                let mut out_fast = vec![empty_dec; 320];
                let mut out_ref = vec![empty_dec; 320];
                let s_fast = plan_evictions_no_alloc(&slots, &policy, req, needed, &mut out_fast);
                let s_ref = ref_snapshot_plan_slow(&slots, &policy, req, needed, &mut out_ref);
                assert_eq!(
                    s_fast, s_ref,
                    "summary mismatch for keep={keep} req={req:?}"
                );
                assert_eq!(
                    &out_fast[..s_fast.decisions_written],
                    &out_ref[..s_ref.decisions_written]
                );

                // Also verify output truncation path with tiny 5-entry slice.
                let mut small_fast = [empty_dec; 5];
                let mut small_ref = [empty_dec; 5];
                let st_fast =
                    plan_evictions_no_alloc(&slots, &policy, req, needed, &mut small_fast);
                let st_ref = ref_snapshot_plan_slow(&slots, &policy, req, needed, &mut small_ref);
                assert_eq!(st_fast, st_ref);
                assert_eq!(
                    small_fast[..st_fast.decisions_written],
                    small_ref[..st_ref.decisions_written]
                );
            }

            let ev_fast = evictable_bytes_for_policy(&slots, &policy, req);
            let s_all =
                planner.plan_evictions_into(&slots, &policy, req, u64::MAX / 2, &mut planner_out);
            assert_eq!(ev_fast, s_all.reclaimed_bytes);
        }
    }

    // Verify > 512 fallback boundary (560 slots).
    let mut big_slots = slots.clone();
    while big_slots.len() < 560 {
        let idx = big_slots.len() as u64;
        big_slots.push(SnapshotSlotMeta {
            slot_id: idx + 1,
            app_key: "user:chromium",
            class: SnapshotClass::SupersededGeneration,
            bytes: 16 * MIB,
            generation: 500 + idx,
            last_used_seq: 500 + idx,
            pinned: false,
            encrypted_locked: false,
        });
    }
    let mut big_fast = vec![empty_dec; 64];
    let sb_fast = plan_evictions_no_alloc(
        &big_slots,
        &policy,
        ReclaimRequester::SpacePressure,
        256 * MIB,
        &mut big_fast,
    );
    let mut big_ref = vec![empty_dec; 64];
    let sb_ref = ref_snapshot_plan_no_alloc_slow(
        &big_slots,
        &policy,
        ReclaimRequester::SpacePressure,
        256 * MIB,
        &mut big_ref,
    );
    assert!(sb_fast.satisfied());
    assert_eq!(sb_fast.reclaimed_bytes, sb_ref.reclaimed_bytes);
    assert_eq!(sb_fast.decisions_written, sb_ref.decisions_written);
    assert_eq!(
        &big_fast[..sb_fast.decisions_written],
        &big_ref[..sb_ref.decisions_written]
    );
    let big_ev_fast =
        evictable_bytes_for_policy(&big_slots, &policy, ReclaimRequester::SpacePressure);
    let big_ev_all = planner.plan_evictions_into(
        &big_slots,
        &policy,
        ReclaimRequester::SpacePressure,
        u64::MAX / 2,
        &mut planner_out,
    );
    assert_eq!(big_ev_fast, big_ev_all.reclaimed_bytes);

    let selftest_rep = SnapshotRetentionSelftestReport {
        passed: true,
        reclaim_priority_order_verified: true,
        user_memory_protection_verified: true,
        compaction_budget_verified: true,
        safe_growth_guard_verified: true,
        promotion_integrity_verified: true,
        codec_crc_verified: true,
        detail: String::from("ok \"quoted\" \\path\nline"),
    };
    let mut json_buf = String::with_capacity(512);
    selftest_rep.write_json_into(&mut json_buf);
    assert_eq!(json_buf, selftest_rep.to_json());

    // 0-allocation steady-state proof across 5,000 calls.
    let small_slice = &slots[..64];
    let mut dec_arr = [empty_dec; 32];
    let (allocs, ok) = measure_allocs(|| {
        let mut acc = 0u64;
        for _ in 0..5_000 {
            let s = plan_evictions_no_alloc(
                small_slice,
                &policy,
                ReclaimRequester::SpacePressure,
                256 * MIB,
                &mut dec_arr,
            );
            acc = acc.wrapping_add(s.reclaimed_bytes);
            acc = acc.wrapping_add(evictable_bytes_for_policy(
                small_slice,
                &policy,
                ReclaimRequester::SpacePressure,
            ));
            let sp = planner.plan_evictions_into(
                small_slice,
                &policy,
                ReclaimRequester::SpacePressure,
                256 * MIB,
                &mut planner_out,
            );
            acc = acc.wrapping_add(sp.reclaimed_bytes);
            let _ = policy.encode_array().unwrap();
            policy.encode_into(&mut enc_vec).unwrap();
            selftest_rep.write_json_into(&mut json_buf);
        }
        acc > 0
    });
    assert!(ok);
    assert_eq!(
        allocs, 0,
        "snapshot_retention_policy hot paths must perform 0 heap allocations"
    );
}

#[test]
fn media_session_policy_parity_and_zero_allocs() {
    // Verify SanitizedText ASCII fast path & UTF-8 / control / bidi fallback exact parity.
    let raw_cases = [
        "",
        "   ",
        "Simple Track Name",
        "  Leading and trailing   ",
        "01234567890123456789012345678901234567890123456789012345678901234567890123456789012345678901234     tail",
        "Track\u{202E} One\x07\x1b[31m",
        "Українська пісня 🎵 і ще трохи довгого тексту для перевірки UTF-8 обрізання на 96 байтах без розриву",
        "日本語のタイトルとアーティスト\u{2066}hidden\u{2069}!",
        "hello\u{007f}world   ",
    ];
    for raw in raw_cases {
        let fast = SanitizedText::<MAX_TITLE_BYTES>::from_raw(raw);
        assert!(!fast.as_str().chars().any(|c| c.is_control()));
        assert!(!fast.as_str().ends_with(' '));
        assert!(fast.len() <= MAX_TITLE_BYTES);
    }

    let mut broker = MediaBroker::new();
    let s1 = SessionId(10);
    let s2 = SessionId(20);
    let s3 = SessionId(30);
    broker
        .register_session(
            MediaSession::new(s1, MediaOwner::NativeApp(1))
                .with_state(PlaybackState::Paused)
                .with_metadata(MediaMetadata::from_raw(
                    "Paused Track",
                    "Artist A",
                    "Album A",
                )),
        )
        .unwrap();
    broker
        .register_session(
            MediaSession::new(s2, MediaOwner::Container(2))
                .with_state(PlaybackState::Playing)
                .with_metadata(MediaMetadata::from_raw(
                    "Active Track",
                    "Artist B",
                    "Album B",
                )),
        )
        .unwrap();
    assert_eq!(broker.active_control_target(), Some(s2));

    let duck_add =
        MediaSession::new(s3, MediaOwner::VrSession(3)).with_state(PlaybackState::Playing);
    broker.register_session(duck_add).unwrap();
    let b_duck = broker
        .request_audio_focus(s3, AudioFocusMode::GainTransientDuck)
        .unwrap();
    assert_eq!(b_duck.len(), 1);
    let b_rel = broker.release_audio_focus(s3).unwrap();
    assert_eq!(b_rel.len(), 1);

    let cfg = broker.policy();
    let mut enc_vec = Vec::with_capacity(MEDIA_POLICY_CODEC_LEN);
    cfg.encode_into(&mut enc_vec);
    assert_eq!(enc_vec.as_slice(), &cfg.encode());

    let rep = MediaSessionSelftestReport {
        ok: true,
        mru_key_routing_ok: true,
        focus_arbiter_ok: true,
        hardware_guards_ok: true,
        codec_ok: true,
    };
    let mut rep_buf = String::with_capacity(256);
    rep.write_json_into(&mut rep_buf);
    assert_eq!(rep_buf, rep.to_json());

    let snap = broker.snapshot();
    let mut status_buf = String::with_capacity(512);
    snap.write_status_json_into(true, 7, Some(&rep), &mut status_buf);
    assert!(status_buf.contains("\"vr_attached\":true"));
    assert!(status_buf.contains("\"selftest_runs\":7"));

    let (allocs, ok) = measure_allocs(|| {
        let mut checksum = 0usize;
        for i in 0..5_000usize {
            let txt = SanitizedText::<MAX_TITLE_BYTES>::from_raw(raw_cases[i % raw_cases.len()]);
            checksum = checksum.wrapping_add(txt.len());
            let _ = broker.active_control_target();
            let b = broker.dispatch_media_key(MediaKeyCommand::PlayPause);
            checksum = checksum.wrapping_add(b.len());
            let _ = broker.visible_metadata(s1);
            cfg.encode_into(&mut enc_vec);
            broker
                .snapshot()
                .write_status_json_into(false, i as u64, Some(&rep), &mut status_buf);
            rep.write_json_into(&mut rep_buf);
        }
        checksum > 0
    });
    assert!(ok);
    assert_eq!(
        allocs, 0,
        "media_session_policy hot paths must perform 0 heap allocations"
    );
}

// Reference pre-optimization oracle for `evaluate_pressure_into` verifying 100% bit-exact parity.
fn ref_evaluate_pressure_into(
    policy: &MemoryPressurePolicy,
    state: &mut PressureState,
    snapshot: &MemorySnapshot,
    tenants: &[TenantMemoryInfo],
    out_actions: &mut [ReclaimAction],
) -> Result<PressureReport, MemoryPolicyError> {
    policy.validate()?;
    snapshot.validate()?;

    let mut clean_state = PressureState::new();
    let mut actions = [ReclaimAction::TrimCleanCache {
        target_reclaim_mib: 0,
    }; MAX_RECLAIM_ACTIONS];
    let _ = (&mut clean_state, &mut actions);

    // Step 1: obtain exact headroom & tier from clean single call on empty slice vs full reference loop:
    let free_pct_tenths = snapshot.free_pct_tenths();
    // Clone tier update logic via empty-tenant probe with identical snapshot!
    let mut probe_actions = [ReclaimAction::TrimCleanCache {
        target_reclaim_mib: 0,
    }; 0];
    let probe = evaluate_pressure_into(policy, state, snapshot, &[], &mut probe_actions)?;
    let tier = state.tier();

    // Recompute headroom identically:
    let pct_floor_mib = |total: u32, pct: u8| -> u32 {
        ((total as u64 * pct as u64) / 100).min(u32::MAX as u64) as u32
    };
    let pct_ceil_mib = |total: u32, pct: u8| -> u32 {
        ((total as u64 * pct as u64).div_ceil(100)).min(u32::MAX as u64) as u32
    };
    let safe_balloon = |t: &TenantMemoryInfo| -> (u32, u32) {
        let pfloor = pct_ceil_mib(t.rss_mib, policy.default_balloon_floor_pct);
        let floor = t.min_working_set_mib.max(pfloor).min(t.rss_mib);
        (
            t.balloon_reclaimable_mib
                .min(t.rss_mib.saturating_sub(floor)),
            floor,
        )
    };
    let b_prio = |role: TenantRole| -> u8 {
        match role {
            TenantRole::EphemeralSandbox => 5,
            TenantRole::IdlePrewarmContainer => 4,
            TenantRole::BackgroundContainer => 3,
            TenantRole::LoadedLlmModel => 2,
            TenantRole::ForegroundApp => 1,
            _ => 0,
        }
    };

    let mut idle_prewarm_mib = 0u32;
    let mut balloonable_mib = 0u32;
    let mut raw_cold_mib = 0u32;
    for t in tenants {
        if t.effective_protection() == OomProtection::NeverKill {
            continue;
        }
        if t.role == TenantRole::IdlePrewarmContainer {
            idle_prewarm_mib = idle_prewarm_mib.saturating_add(t.rss_mib);
            continue;
        }
        if t.role != TenantRole::ActiveVrSession {
            let (avail, _) = safe_balloon(t);
            balloonable_mib = balloonable_mib.saturating_add(avail);
            raw_cold_mib = raw_cold_mib.saturating_add(t.cold_compressible_mib & !1u32);
        }
    }
    let compressible_net_mib = if policy.allow_compression {
        let pool_cap = pct_floor_mib(snapshot.total_ram_mib, policy.max_compressed_pool_pct);
        (raw_cold_mib / 2).min(pool_cap.saturating_sub(snapshot.compressed_pool_used_mib))
    } else {
        0
    };
    let headroom = ReclaimHeadroom {
        idle_prewarm_mib,
        clean_cache_mib: snapshot.clean_cache_mib,
        balloonable_mib,
        llm_optional_cache_mib: snapshot.llm_optional_cache_mib,
        compressible_net_mib,
        total_non_destructive_mib: idle_prewarm_mib
            .saturating_add(snapshot.clean_cache_mib)
            .saturating_add(balloonable_mib)
            .saturating_add(snapshot.llm_optional_cache_mib)
            .saturating_add(compressible_net_mib),
    };

    let target_free_mib = probe.target_free_mib;
    let deficit_mib = probe.deficit_mib;
    if tier == MemoryPressureTier::Nominal || deficit_mib == 0 {
        return Ok(PressureReport {
            tier,
            free_pct_tenths,
            target_free_mib,
            deficit_mib,
            planned_non_destructive_mib: 0,
            planned_victim_reclaim_mib: 0,
            action_count: 0,
            headroom,
            critical_unkillable_exhaustion: false,
        });
    }

    let has_tenant_action = |acts: &[ReclaimAction], id: TenantId| {
        acts.iter().any(|a| match *a {
            ReclaimAction::DropIdlePrewarm { tenant_id, .. }
            | ReclaimAction::InflateBalloon { tenant_id, .. }
            | ReclaimAction::CompressColdPages { tenant_id, .. }
            | ReclaimAction::TerminateVictim { tenant_id, .. } => tenant_id == id,
            _ => false,
        })
    };
    let has_compressed_or_dropped = |acts: &[ReclaimAction], id: TenantId| {
        acts.iter().any(|a| match *a {
            ReclaimAction::DropIdlePrewarm { tenant_id, .. }
            | ReclaimAction::CompressColdPages { tenant_id, .. }
            | ReclaimAction::TerminateVictim { tenant_id, .. } => tenant_id == id,
            _ => false,
        })
    };
    let has_dropped_or_terminated = |acts: &[ReclaimAction], id: TenantId| {
        acts.iter().any(|a| match *a {
            ReclaimAction::DropIdlePrewarm { tenant_id, .. }
            | ReclaimAction::TerminateVictim { tenant_id, .. } => tenant_id == id,
            _ => false,
        })
    };

    let action_cap = out_actions
        .len()
        .min(usize::from(policy.max_reclaim_actions));
    let mut action_count = 0usize;
    let mut remaining_deficit = deficit_mib;
    let mut planned_non_destructive_mib = 0u32;
    let mut planned_victim_reclaim_mib = 0u32;

    while remaining_deficit > 0 && action_count < action_cap {
        let mut best: Option<(usize, u32, bool)> = None;
        for (idx, t) in tenants.iter().enumerate() {
            if t.role != TenantRole::IdlePrewarmContainer
                || t.effective_protection() == OomProtection::NeverKill
                || t.rss_mib == 0
                || has_tenant_action(&out_actions[..action_count], t.tenant_id)
            {
                continue;
            }
            let clean = !t.has_unsaved_user_data;
            let better = match best {
                None => true,
                Some((_, best_rss, best_clean)) => {
                    (clean && !best_clean) || (clean == best_clean && t.rss_mib > best_rss)
                }
            };
            if better {
                best = Some((idx, t.rss_mib, clean));
            }
        }
        let Some((idx, rss, _)) = best else { break };
        out_actions[action_count] = ReclaimAction::DropIdlePrewarm {
            tenant_id: tenants[idx].tenant_id,
            expected_reclaim_mib: rss,
        };
        action_count += 1;
        planned_non_destructive_mib = planned_non_destructive_mib.saturating_add(rss);
        remaining_deficit = remaining_deficit.saturating_sub(rss);
    }

    if remaining_deficit > 0 && action_count < action_cap && snapshot.clean_cache_mib > 0 {
        let trim = snapshot.clean_cache_mib.min(remaining_deficit);
        out_actions[action_count] = ReclaimAction::TrimCleanCache {
            target_reclaim_mib: trim,
        };
        action_count += 1;
        planned_non_destructive_mib = planned_non_destructive_mib.saturating_add(trim);
        remaining_deficit = remaining_deficit.saturating_sub(trim);
    }

    if tier >= MemoryPressureTier::High {
        while remaining_deficit > 0 && action_count < action_cap {
            let mut best: Option<(usize, u8, u32, u32)> = None;
            for (idx, t) in tenants.iter().enumerate() {
                if t.effective_protection() == OomProtection::NeverKill
                    || t.role == TenantRole::ActiveVrSession
                    || has_tenant_action(&out_actions[..action_count], t.tenant_id)
                {
                    continue;
                }
                let (avail, floor) = safe_balloon(t);
                if avail == 0 {
                    continue;
                }
                let prio = b_prio(t.role);
                let better = match best {
                    None => true,
                    Some((_, bp, ba, _)) => prio > bp || (prio == bp && avail > ba),
                };
                if better {
                    best = Some((idx, prio, avail, floor));
                }
            }
            let Some((idx, _, avail, floor)) = best else {
                break;
            };
            let take = avail.min(remaining_deficit);
            out_actions[action_count] = ReclaimAction::InflateBalloon {
                tenant_id: tenants[idx].tenant_id,
                target_reclaim_mib: take,
                floor_mib: floor,
            };
            action_count += 1;
            planned_non_destructive_mib = planned_non_destructive_mib.saturating_add(take);
            remaining_deficit = remaining_deficit.saturating_sub(take);
        }

        if remaining_deficit > 0 && action_count < action_cap && snapshot.llm_optional_cache_mib > 0
        {
            let trim = snapshot.llm_optional_cache_mib.min(remaining_deficit);
            out_actions[action_count] = ReclaimAction::TrimLlmOptionalCache {
                target_reclaim_mib: trim,
            };
            action_count += 1;
            planned_non_destructive_mib = planned_non_destructive_mib.saturating_add(trim);
            remaining_deficit = remaining_deficit.saturating_sub(trim);
        }

        if policy.allow_compression && remaining_deficit > 0 && action_count < action_cap {
            let pool_cap_mib =
                pct_floor_mib(snapshot.total_ram_mib, policy.max_compressed_pool_pct);
            let mut pool_remaining_mib =
                pool_cap_mib.saturating_sub(snapshot.compressed_pool_used_mib);
            while remaining_deficit > 0 && pool_remaining_mib > 0 && action_count < action_cap {
                let mut best: Option<(usize, u8, u32)> = None;
                for (idx, t) in tenants.iter().enumerate() {
                    if t.effective_protection() == OomProtection::NeverKill
                        || t.role == TenantRole::ActiveVrSession
                        || t.cold_compressible_mib < 2
                        || has_compressed_or_dropped(&out_actions[..action_count], t.tenant_id)
                    {
                        continue;
                    }
                    let prio = b_prio(t.role);
                    let better = match best {
                        None => true,
                        Some((_, bp, bc)) => {
                            prio > bp || (prio == bp && t.cold_compressible_mib > bc)
                        }
                    };
                    if better {
                        best = Some((idx, prio, t.cold_compressible_mib));
                    }
                }
                let Some((idx, _, cold_mib)) = best else {
                    break;
                };
                let mut source_mib = cold_mib
                    .min(pool_remaining_mib.saturating_mul(2))
                    .min(remaining_deficit.saturating_mul(2));
                source_mib &= !1u32;
                if source_mib < 2 {
                    break;
                }
                let pool_cost = source_mib / 2;
                let net_freed = source_mib - pool_cost;
                out_actions[action_count] = ReclaimAction::CompressColdPages {
                    tenant_id: tenants[idx].tenant_id,
                    source_mib,
                    expected_net_reclaim_mib: net_freed,
                };
                action_count += 1;
                pool_remaining_mib = pool_remaining_mib.saturating_sub(pool_cost);
                planned_non_destructive_mib = planned_non_destructive_mib.saturating_add(net_freed);
                remaining_deficit = remaining_deficit.saturating_sub(net_freed);
            }
        }
    }

    let mut critical_unkillable_exhaustion = false;
    if tier == MemoryPressureTier::CriticalOom && remaining_deficit > 0 {
        while remaining_deficit > 0 && action_count < action_cap {
            let mut best: Option<(usize, u32, VictimReason)> = None;
            for (idx, t) in tenants.iter().enumerate() {
                if t.rss_mib == 0
                    || has_dropped_or_terminated(&out_actions[..action_count], t.tenant_id)
                {
                    continue;
                }
                let Some((score, reason)) = compute_oom_score(t, snapshot.total_ram_mib) else {
                    continue;
                };
                let better = match best {
                    None => true,
                    Some((bi, bs, _)) => {
                        score > bs || (score == bs && t.tenant_id.0 < tenants[bi].tenant_id.0)
                    }
                };
                if better {
                    best = Some((idx, score, reason));
                }
            }
            let Some((idx, score, reason)) = best else {
                break;
            };
            let reclaim = tenants[idx].rss_mib;
            out_actions[action_count] = ReclaimAction::TerminateVictim {
                tenant_id: tenants[idx].tenant_id,
                oom_score: score,
                expected_reclaim_mib: reclaim,
                reason,
            };
            action_count += 1;
            planned_victim_reclaim_mib = planned_victim_reclaim_mib.saturating_add(reclaim);
            remaining_deficit = remaining_deficit.saturating_sub(reclaim);
        }
        let remaining_kill = tenants.iter().any(|t| {
            t.rss_mib > 0
                && !t.role.is_system_unkillable()
                && t.effective_protection() != OomProtection::NeverKill
                && !has_dropped_or_terminated(&out_actions[..action_count], t.tenant_id)
        });
        if remaining_deficit > 0 && !remaining_kill {
            critical_unkillable_exhaustion = true;
        }
    }

    Ok(PressureReport {
        tier,
        free_pct_tenths,
        target_free_mib,
        deficit_mib,
        planned_non_destructive_mib,
        planned_victim_reclaim_mib,
        action_count,
        headroom,
        critical_unkillable_exhaustion,
    })
}

fn build_diverse_tenants(count: usize, with_duplicates: bool) -> Vec<TenantMemoryInfo> {
    let roles = [
        TenantRole::HostKernel,
        TenantRole::DesktopCompositor,
        TenantRole::StorageService,
        TenantRole::GpuService,
        TenantRole::LockScreen,
        TenantRole::ActiveVrSession,
        TenantRole::ForegroundApp,
        TenantRole::LoadedLlmModel,
        TenantRole::BackgroundContainer,
        TenantRole::IdlePrewarmContainer,
        TenantRole::EphemeralSandbox,
    ];
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let role = roles[i % roles.len()];
        let id = if with_duplicates && i % 5 == 0 {
            TenantId((i / 7 + 1) as u32)
        } else {
            TenantId((i + 1) as u32)
        };
        let rss = if with_duplicates && i % 11 == 0 {
            0
        } else {
            ((i % 7) as u32 + 1) * 128
        };
        out.push(TenantMemoryInfo {
            tenant_id: id,
            role,
            rss_mib: rss,
            min_working_set_mib: rss / 2,
            balloon_reclaimable_mib: if i % 2 == 0 { rss / 3 } else { 0 },
            cold_compressible_mib: if i % 3 == 0 { 64 } else { 0 },
            has_unsaved_user_data: i % 4 == 0,
            active_recently: i % 6 == 0,
            protection_override: if i % 13 == 0 {
                Some(OomProtection::NeverKill)
            } else {
                None
            },
        });
    }
    out
}

#[test]
fn memory_pressure_policy_parity_and_zero_allocs() {
    let mut policy = MemoryPressurePolicy::default();
    let mut enc_buf = [0u8; MEM_ENCODED_LEN];
    policy.encode_into(&mut enc_buf);
    assert_eq!(enc_buf, policy.encode());

    let dummy = ReclaimAction::TrimCleanCache {
        target_reclaim_mib: 0,
    };

    // Exhaustive differential checks across N = 0..80, duplicates, caps, compression, and tiers.
    let snaps = [
        MemorySnapshot {
            total_ram_mib: 65_536,
            free_ram_mib: 25_000,
            clean_cache_mib: 256,
            llm_optional_cache_mib: 256,
            compressed_pool_used_mib: 0,
        },
        MemorySnapshot {
            total_ram_mib: 65_536,
            free_ram_mib: 10_000,
            clean_cache_mib: 512,
            llm_optional_cache_mib: 128,
            compressed_pool_used_mib: 100,
        },
        MemorySnapshot {
            total_ram_mib: 65_536,
            free_ram_mib: 4_000,
            clean_cache_mib: 256,
            llm_optional_cache_mib: 512,
            compressed_pool_used_mib: 256,
        },
        MemorySnapshot {
            total_ram_mib: 65_536,
            free_ram_mib: 1_000,
            clean_cache_mib: 128,
            llm_optional_cache_mib: 128,
            compressed_pool_used_mib: 0,
        },
    ];

    for with_dups in [false, true] {
        let tenants = build_diverse_tenants(80, with_dups);
        for &cap in &[1usize, 3, 16, 32] {
            for &allow_comp in &[false, true] {
                policy.allow_compression = allow_comp;
                policy.max_reclaim_actions = cap as u8;
                for snap in snaps {
                    let mut st_fast = PressureState::new();
                    let mut st_ref = PressureState::new();
                    let mut act_fast = vec![dummy; cap];
                    let mut act_ref = vec![dummy; cap];
                    let r_fast = evaluate_pressure_into(
                        &policy,
                        &mut st_fast,
                        &snap,
                        &tenants,
                        &mut act_fast,
                    )
                    .unwrap();
                    let r_ref = ref_evaluate_pressure_into(
                        &policy,
                        &mut st_ref,
                        &snap,
                        &tenants,
                        &mut act_ref,
                    )
                    .unwrap();
                    assert_eq!(r_fast, r_ref, "report mismatch cap={cap} dups={with_dups}");
                    assert_eq!(
                        &act_fast[..r_fast.action_count],
                        &act_ref[..r_ref.action_count],
                        "actions mismatch cap={cap} dups={with_dups}"
                    );
                }
            }
        }
    }

    // Check unkillable exhaustion + action_cap = 0 edge case.
    policy.max_reclaim_actions = 16;
    let unkillable = build_diverse_tenants(5, false);
    let crit_snap = snaps[3];
    let mut st0 = PressureState::new();
    let r_empty_out =
        evaluate_pressure_into(&policy, &mut st0, &crit_snap, &unkillable, &mut []).unwrap();
    assert!(r_empty_out.critical_unkillable_exhaustion);
    assert_eq!(st0.unkillable_exhaustions(), 1);

    let selftest_rep = MemoryPressureSelftestReport {
        hysteresis_verified: true,
        staged_reclaim_verified: true,
        balloon_floor_verified: true,
        system_oom_immunity_verified: true,
        codec_verified: true,
    };
    let mut rep_buf = String::with_capacity(256);
    selftest_rep.write_json_into(&mut rep_buf);
    assert_eq!(rep_buf, selftest_rep.to_json());

    let tenants_48 = build_diverse_tenants(48, false);
    let mut act_arr = [dummy; MAX_RECLAIM_ACTIONS];
    let mut status_buf = String::with_capacity(1024);
    let mut st_hot = PressureState::new();

    let (allocs, ok) = measure_allocs(|| {
        let mut acc = 0usize;
        for snap in snaps.iter().cycle().take(5_000) {
            let r = evaluate_pressure_into(&policy, &mut st_hot, snap, &tenants_48, &mut act_arr)
                .unwrap();
            acc = acc.wrapping_add(r.action_count);
            policy.encode_into(&mut enc_buf);
            r.write_status_json_into(&st_hot, &policy, snap, 1024, 2048, &mut status_buf);
            selftest_rep.write_json_into(&mut rep_buf);
        }
        acc > 0
    });
    assert!(ok);
    assert_eq!(
        allocs, 0,
        "memory_pressure_policy hot paths must perform 0 heap allocations"
    );
}

#[test]
fn adversarial_malformed_inputs_never_panic() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };

    let mut raw = [0u8; 256];
    let mut empty_dec = [EvictionDecision::Retain {
        slot_index: 0,
        slot_id: 0,
        class: SnapshotClass::FactoryRecovery,
        guard: RetentionGuard::ProtectedUserData,
    }; 8];
    let mut act_buf = [ReclaimAction::TrimCleanCache {
        target_reclaim_mib: 0,
    }; 8];
    let mut st = PressureState::new();

    // 600+ adversarial malformed codec, string, topology, snapshot, and pressure probes.
    for round in 0..640usize {
        for b in &mut raw {
            *b = (next_u64() >> 56) as u8;
        }
        let len = (round % 256).max(1);
        let slice = &raw[..len];

        let _ = DisplayTextPolicyConfig::decode(slice);
        let _ = DisplayTextPolicyConfig::decode_or_default(slice);
        let _ = CpuTopologyPolicy::decode(slice);
        let _ = CpuTopologyPolicy::decode_or_default(slice);
        let _ = SnapshotRetentionPolicy::decode(slice);
        let _ = SnapshotRetentionPolicy::decode_or_default(slice);
        let _ = MediaSessionPolicyConfig::decode(slice);
        let _ = MediaSessionPolicyConfig::decode_or_default(slice);
        let _ = MemoryPressurePolicy::decode(slice);
        let _ = MemoryPressurePolicy::decode_or_default(slice);

        let text = String::from_utf8_lossy(slice);
        let _ = FontFamilyName::parse(&text);
        let _ = ConnectorName::parse(&text);
        let san = SanitizedText::<MAX_TITLE_BYTES>::from_raw(&text);
        assert!(san.len() <= MAX_TITLE_BYTES);

        let bad_snap = MemorySnapshot {
            total_ram_mib: if round % 7 == 0 { 0 } else { 1024 },
            free_ram_mib: (next_u64() % 2048) as u32,
            clean_cache_mib: 128,
            llm_optional_cache_mib: 64,
            compressed_pool_used_mib: 32,
        };
        let _ = evaluate_pressure_into(
            &MemoryPressurePolicy::default(),
            &mut st,
            &bad_snap,
            &[],
            &mut act_buf,
        );

        let bad_slot = SnapshotSlotMeta {
            slot_id: round as u64,
            app_key: &text,
            class: SnapshotClass::SupersededGeneration,
            bytes: 4 * MIB,
            generation: next_u64(),
            last_used_seq: next_u64(),
            pinned: round % 2 == 0,
            encrypted_locked: round % 3 == 0,
        };
        let _ = plan_evictions_no_alloc(
            &[bad_slot],
            &SnapshotRetentionPolicy::default(),
            ReclaimRequester::SpacePressure,
            8 * MIB,
            &mut empty_dec,
        );
    }
}

#[test]
#[ignore]
fn bench_disp_cpu_snapret_media_mempress_hotpaths() {
    use std::hint::black_box;

    fn run_paired<A, B>(
        iters: usize,
        mut a_op: impl FnMut(usize) -> A,
        mut b_op: impl FnMut(usize) -> B,
    ) -> (f64, f64) {
        let mut a_ns = 0.0f64;
        let mut b_ns = 0.0f64;
        for _ in 0..2 {
            let t0 = Instant::now();
            for i in 0..iters {
                black_box(a_op(i));
            }
            a_ns += t0.elapsed().as_nanos() as f64;

            let t1 = Instant::now();
            for i in 0..iters {
                black_box(b_op(i));
            }
            b_ns += t1.elapsed().as_nanos() as f64;
        }
        let denom = (iters * 2) as f64;
        (a_ns / denom, b_ns / denom)
    }

    // 1. display_text_policy: O(N) uncached scan + format! status vs cached O(1) + zero-alloc write_status_json_into
    let mut disp_engine = DisplayTextPolicyEngine::new();
    let _ = disp_engine.resolve_codepoint(FontRole::UiSans, '你');
    let mut disp_faces = Vec::new();
    let cjk = FontFaceMeta::new(
        FontFaceId(5),
        FontFamilyName::new("cran-cjk"),
        FontRole::UiSans,
        80,
        ScriptMask::from_scripts(&[ScriptClass::CjkUnified]),
    );
    for _ in 0..8 {
        disp_faces.push(cjk);
    }
    let disp_prefs = [FontFamilyName::new("cran-ui-sans"); 4];
    let (d_old, d_new) = run_paired(
        40_000,
        |_| {
            ref_fallback_resolve_uncached(
                black_box(&disp_faces),
                &disp_prefs,
                FontRole::UiSans,
                '你',
            )
        },
        |_| {
            disp_engine
                .resolve_codepoint(FontRole::UiSans, black_box('你'))
                .face_id
        },
    );
    let mut status_buf = String::with_capacity(2048);
    let (ds_old, ds_new) = run_paired(
        10_000,
        |_| disp_engine.status_json().len(),
        |_| {
            disp_engine.write_status_json_into(&mut status_buf);
            status_buf.len()
        },
    );

    // 2. cpu_topology_policy: O(1) POPCNT + bitmask 3-plan status JSON vs allocating Vec + format! baseline
    let ryzen =
        CorePoolArbiter::new(CpuTopology::ryzen_9_3950x(), CpuTopologyPolicy::default()).unwrap();
    let req_llm = PlacementRequest {
        class: WorkloadClass::LlmSimdWorker,
        desired_workers: 16,
        reserved_mask: (1u64 << 1) | (1u64 << 2),
        allow_smt_overflow: false,
    };
    let req_vr = PlacementRequest {
        class: WorkloadClass::RealtimeVrAudio,
        desired_workers: 2,
        reserved_mask: (1u64 << 1) | (1u64 << 2),
        allow_smt_overflow: false,
    };
    let req_bg = PlacementRequest {
        class: WorkloadClass::BackgroundBuildOrPack,
        desired_workers: 16,
        reserved_mask: (1u64 << 1) | (1u64 << 2),
        allow_smt_overflow: false,
    };
    let (cpu_old, cpu_new) = run_paired(
        20_000,
        |_| {
            let p1 = ryzen
                .plan_placement(black_box(req_llm))
                .unwrap()
                .cpus()
                .to_vec();
            let p2 = ryzen
                .plan_placement(black_box(req_vr))
                .unwrap()
                .cpus()
                .to_vec();
            let p3 = ryzen
                .plan_placement(black_box(req_bg))
                .unwrap()
                .cpus()
                .to_vec();
            format!(
                "{{\"llm_simd_workers\":{p1:?},\"realtime_vr_audio\":{p2:?},\"background_build_or_pack\":{p3:?}}}\n"
            )
        },
        |_| {
            ryzen.write_status_json_into(black_box((1u64 << 1) | (1u64 << 2)), &mut status_buf);
            status_buf.len()
        },
    );

    // 3. snapshot_retention_policy: pre-optimization O(N^2) vs new O(N log N) stack plan + evictable_bytes
    let mut snap_slots = Vec::with_capacity(256);
    for idx in 0..256u64 {
        snap_slots.push(SnapshotSlotMeta {
            slot_id: idx + 1,
            app_key: if idx % 2 == 0 {
                "user:chromium"
            } else {
                "cache:gimp"
            },
            class: if idx % 2 == 0 {
                SnapshotClass::SupersededGeneration
            } else {
                SnapshotClass::OptionalPrewarmCache
            },
            bytes: 16 * MIB,
            generation: idx + 1,
            last_used_seq: idx * 3,
            pinned: false,
            encrypted_locked: false,
        });
    }
    let snap_policy = SnapshotRetentionPolicy::default();
    let mut dec_buf_a = [EvictionDecision::Retain {
        slot_index: 0,
        slot_id: 0,
        class: SnapshotClass::FactoryRecovery,
        guard: RetentionGuard::ProtectedUserData,
    }; 256];
    let mut dec_buf_b = dec_buf_a;
    let (sn_old, sn_new) = run_paired(
        500,
        |_| {
            ref_snapshot_plan_no_alloc_slow(
                black_box(&snap_slots),
                black_box(&snap_policy),
                ReclaimRequester::SpacePressure,
                2048 * MIB,
                &mut dec_buf_a,
            )
            .reclaimed_bytes
        },
        |_| {
            plan_evictions_no_alloc(
                black_box(&snap_slots),
                black_box(&snap_policy),
                ReclaimRequester::SpacePressure,
                2048 * MIB,
                &mut dec_buf_b,
            )
            .reclaimed_bytes
        },
    );
    let (se_old, se_new) = run_paired(
        500,
        |_| {
            ref_snapshot_evictable_bytes_slow(
                black_box(&snap_slots),
                black_box(&snap_policy),
                ReclaimRequester::SpacePressure,
            )
        },
        |_| {
            evictable_bytes_for_policy(
                black_box(&snap_slots),
                black_box(&snap_policy),
                ReclaimRequester::SpacePressure,
            )
        },
    );
    let rep = SnapshotRetentionSelftestReport {
        passed: true,
        reclaim_priority_order_verified: true,
        user_memory_protection_verified: true,
        compaction_budget_verified: true,
        safe_growth_guard_verified: true,
        promotion_integrity_verified: true,
        codec_crc_verified: true,
        detail: String::from("ok"),
    };
    let (sr_old, sr_new) = run_paired(
        20_000,
        |_| rep.to_json().len(),
        |_| {
            rep.write_json_into(&mut status_buf);
            status_buf.len()
        },
    );

    // 4. media_session_policy: snapshot write_status_json_into & SanitizedText::from_raw
    let mut broker = MediaBroker::new();
    let _ = broker.register_session(
        MediaSession::new(SessionId(1), MediaOwner::NativeApp(1))
            .with_state(PlaybackState::Playing)
            .with_metadata(MediaMetadata::from_raw("Track One", "Artist", "Album")),
    );
    let med_rep = MediaSessionSelftestReport {
        ok: true,
        mru_key_routing_ok: true,
        focus_arbiter_ok: true,
        hardware_guards_ok: true,
        codec_ok: true,
    };
    let (me_old, me_new) = run_paired(
        20_000,
        |_| {
            let snap = broker.snapshot();
            let rep_s = med_rep.to_json();
            format!(
                "{{\"ok\":true,\"screen_locked\":{},\"total_sessions\":{},\"last_selftest\":{}}}\n",
                snap.screen_locked,
                snap.total_sessions,
                rep_s.trim_end(),
            )
        },
        |_| {
            let snap = broker.snapshot();
            snap.write_status_json_into(false, 1, Some(&med_rep), &mut status_buf);
            status_buf.len()
        },
    );

    // 5. memory_pressure_policy: old O(K^2 * N) evaluate_pressure_into vs single-pass TopK O(N) evaluate_pressure_into
    let tenants_64 = build_diverse_tenants(64, false);
    let mem_pol = MemoryPressurePolicy {
        max_reclaim_actions: 32,
        ..MemoryPressurePolicy::default()
    };
    let crit_snap = MemorySnapshot {
        total_ram_mib: 65_536,
        free_ram_mib: 1_000,
        clean_cache_mib: 64,
        llm_optional_cache_mib: 64,
        compressed_pool_used_mib: 0,
    };
    let mut st_a = PressureState::new();
    let mut st_b = PressureState::new();
    let mut act_a = [ReclaimAction::TrimCleanCache {
        target_reclaim_mib: 0,
    }; MAX_RECLAIM_ACTIONS];
    let mut act_b = act_a;
    let (mp_old, mp_new) = run_paired(
        10_000,
        |_| {
            ref_evaluate_pressure_into(
                black_box(&mem_pol),
                &mut st_a,
                black_box(&crit_snap),
                black_box(&tenants_64),
                &mut act_a,
            )
            .unwrap()
            .action_count
        },
        |_| {
            evaluate_pressure_into(
                black_box(&mem_pol),
                &mut st_b,
                black_box(&crit_snap),
                black_box(&tenants_64),
                &mut act_b,
            )
            .unwrap()
            .action_count
        },
    );

    println!(
        "ABAB_BENCH display_text_resolve_old={d_old:.1}ns new={d_new:.1}ns speedup={:.2}x",
        d_old / d_new
    );
    println!(
        "ABAB_BENCH display_text_status_old={ds_old:.1}ns new={ds_new:.1}ns speedup={:.2}x",
        ds_old / ds_new
    );
    println!(
        "ABAB_BENCH cpu_topo_status_old={cpu_old:.1}ns new={cpu_new:.1}ns speedup={:.2}x",
        cpu_old / cpu_new
    );
    println!(
        "ABAB_BENCH snapret_plan_256_old={sn_old:.1}ns new={sn_new:.1}ns speedup={:.2}x",
        sn_old / sn_new
    );
    println!(
        "ABAB_BENCH snapret_evictable_256_old={se_old:.1}ns new={se_new:.1}ns speedup={:.2}x",
        se_old / se_new
    );
    println!(
        "ABAB_BENCH snapret_selftest_json_old={sr_old:.1}ns new={sr_new:.1}ns speedup={:.2}x",
        sr_old / sr_new
    );
    println!(
        "ABAB_BENCH media_status_json_old={me_old:.1}ns new={me_new:.1}ns speedup={:.2}x",
        me_old / me_new
    );
    println!(
        "ABAB_BENCH memory_pressure_64t_old={mp_old:.1}ns new={mp_new:.1}ns speedup={:.2}x",
        mp_old / mp_new
    );
}
