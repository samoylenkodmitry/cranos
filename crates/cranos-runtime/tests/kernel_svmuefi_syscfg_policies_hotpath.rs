#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::build_graph::{
    BuildGraphSelftestReport, DEFAULT_MAX_CFGS, DEFAULT_MAX_ENVS, DEFAULT_MAX_RERUN_PATHS,
    MAX_WORKSPACE_PACKAGES, run_selftest as run_build_graph_selftest,
};
use cranos_runtime::config_backup_policy::{
    CONFIG_BACKUP_VERSION, ConfigBackupSelftestReport, ConfigDomain, MAX_BUNDLE_PAYLOAD_BYTES,
    MAX_RESET_CHALLENGE_TTL_SECS, MAX_SECTION_PAYLOAD_BYTES,
    run_selftest as run_config_backup_selftest,
};
use cranos_runtime::kernel_cfg_winbase_hotpath::{
    UefiProcessorsStatusView, write_uefi_processors_status_json_fmt,
};
use cranos_runtime::kernel_svmuefi_syscfg_policies_hotpath::{
    ConfigBackupStatusView, InlineFmtBuf, InlineUefiVcpuStates, MaintStatusView,
    SessionIdleStatusView, append_build_graph_selftest_json_into,
    append_build_graph_status_json_into, append_config_backup_selftest_json_into,
    append_config_backup_status_json_into, append_maint_selftest_json_into,
    append_maint_status_json_into, append_media_session_selftest_json_into,
    append_media_session_status_json_into, append_nvme_health_selftest_json_into,
    append_nvme_health_status_json_into, append_session_idle_policy_json_into,
    append_session_idle_selftest_json_into, append_session_idle_selftest_obj_into,
    append_trash_selftest_json_into, append_trash_status_json_into,
    append_uefi_core_waits_json_into, format_uefi_core_waits_inline,
};
use cranos_runtime::maintenance_sched_policy::{
    DEFAULT_THERMAL_PAUSE_C, MaintPolicyConfig, MaintSelftestReport, THERMAL_HYSTERESIS_C,
    run_selftest as run_maint_selftest,
};
use cranos_runtime::media_session_policy::{
    MediaBrokerSnapshot, MediaSessionPolicyConfig, MediaSessionSelftestReport, SessionId,
    run_selftest as run_media_selftest,
};
use cranos_runtime::nvme_health_policy::{
    DriveHealthTier, MAX_NVME_DRIVES, NvmeHealthPolicyConfig, NvmeHealthSelftestReport,
    NvmeMonitorSnapshot, run_selftest as run_nvme_selftest,
};
use cranos_runtime::session_idle_policy::{
    IDLE_POLICY_WIRE_BYTES, IdlePolicyConfig, IdleStage, IdleTimers, MAX_INHIBITOR_LEASES,
    SessionIdleSelftestReport, run_selftest as run_idle_selftest,
};
use cranos_runtime::trash_retention_policy::{
    MAX_RETENTION_DAYS, MAX_TRASH_MIB_PER_VOLUME, TrashPolicyConfig, TrashSelftestReport,
    run_selftest as run_trash_selftest,
};
use cranos_runtime::vcpu_sched::InitialVcpuState;

// ---------------------------------------------------------------------------
// Race-Free Thread-Local Counting Allocator (0 Global Atomics)
// ---------------------------------------------------------------------------

struct CountingAlloc;

thread_local! {
    static TLS_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static TLS_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TLS_ALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
        let _ = TLS_ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TLS_ALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
        let _ = TLS_ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(new_size)));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn touch_tls() {
    TLS_ALLOC_COUNT.with(|c| c.set(c.get()));
    TLS_ALLOC_BYTES.with(|b| b.set(b.get()));
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    touch_tls();
    TLS_ALLOC_COUNT.with(|c| c.set(0));
    TLS_ALLOC_BYTES.with(|b| b.set(0));
    let out = f();
    let count = TLS_ALLOC_COUNT.with(Cell::get);
    let bytes = TLS_ALLOC_BYTES.with(Cell::get);
    (out, count, bytes)
}

// ---------------------------------------------------------------------------
// Reference Oracle Helpers (Matching Legacy serde_json / format! Behavior)
// ---------------------------------------------------------------------------

enum OracleJson {
    Bool(bool),
    U64(u64),
    Str(String),
    Null,
    Obj(BTreeMap<&'static str, OracleJson>),
}

impl OracleJson {
    fn encode(&self) -> String {
        match self {
            Self::Bool(b) => String::from(if *b { "true" } else { "false" }),
            Self::U64(v) => format!("{v}"),
            Self::Str(s) => format!("\"{s}\""),
            Self::Null => String::from("null"),
            Self::Obj(map) => {
                let mut out = String::from("{");
                for (idx, (k, v)) in map.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    out.push('"');
                    out.push_str(k);
                    out.push_str("\":");
                    out.push_str(&v.encode());
                }
                out.push('}');
                out
            }
        }
    }
}

fn legacy_idle_selftest_obj(rep: &SessionIdleSelftestReport) -> OracleJson {
    let mut m = BTreeMap::new();
    m.insert("passed", OracleJson::Bool(rep.passed));
    m.insert(
        "staged_ladder_passed",
        OracleJson::Bool(rep.staged_ladder_passed),
    );
    m.insert(
        "scoped_inhibitors_passed",
        OracleJson::Bool(rep.scoped_inhibitors_passed),
    );
    m.insert(
        "anti_leak_security_passed",
        OracleJson::Bool(rep.anti_leak_security_passed),
    );
    m.insert(
        "safety_overrides_passed",
        OracleJson::Bool(rep.safety_overrides_passed),
    );
    m.insert(
        "persistence_passed",
        OracleJson::Bool(rep.persistence_passed),
    );
    OracleJson::Obj(m)
}

fn legacy_idle_timers_obj(t: &IdleTimers) -> OracleJson {
    let mut m = BTreeMap::new();
    m.insert("dim_secs", OracleJson::U64(u64::from(t.dim_secs)));
    m.insert("blank_secs", OracleJson::U64(u64::from(t.blank_secs)));
    m.insert(
        "lock_after_blank_secs",
        OracleJson::U64(u64::from(t.lock_after_blank_secs)),
    );
    m.insert("suspend_secs", OracleJson::U64(u64::from(t.suspend_secs)));
    OracleJson::Obj(m)
}

fn legacy_session_idle_policy_json(v: &SessionIdleStatusView<'_>) -> String {
    let mut cfg_map = BTreeMap::new();
    cfg_map.insert("ac_timers", legacy_idle_timers_obj(&v.config.ac_timers));
    cfg_map.insert(
        "battery_timers",
        legacy_idle_timers_obj(&v.config.battery_timers),
    );
    cfg_map.insert(
        "lock_on_suspend",
        OracleJson::Bool(v.config.lock_on_suspend),
    );
    cfg_map.insert(
        "allow_container_display_inhibit",
        OracleJson::Bool(v.config.allow_container_display_inhibit),
    );
    cfg_map.insert(
        "max_inhibitor_ttl_secs",
        OracleJson::U64(u64::from(v.config.max_inhibitor_ttl_secs)),
    );
    cfg_map.insert(
        "critical_battery_override_pct",
        OracleJson::U64(u64::from(v.config.critical_battery_override_pct)),
    );

    let mut inh_map = BTreeMap::new();
    inh_map.insert("active_count", OracleJson::U64(v.active_inhibitors as u64));
    inh_map.insert("total_acquired", OracleJson::U64(v.total_acquired));
    inh_map.insert("total_expired", OracleJson::U64(v.total_expired));
    inh_map.insert(
        "spoofed_scope_denied",
        OracleJson::U64(v.spoofed_scope_denied),
    );

    let mut tel_map = BTreeMap::new();
    tel_map.insert("ticks_evaluated", OracleJson::U64(v.ticks_evaluated));
    tel_map.insert(
        "critical_battery_overrides",
        OracleJson::U64(v.critical_battery_overrides),
    );

    let mut top = BTreeMap::new();
    top.insert("ok", OracleJson::Bool(true));
    top.insert(
        "policy_wire_bytes",
        OracleJson::U64(IDLE_POLICY_WIRE_BYTES as u64),
    );
    top.insert(
        "max_inhibitor_leases",
        OracleJson::U64(MAX_INHIBITOR_LEASES as u64),
    );
    top.insert(
        "current_stage",
        OracleJson::Str(String::from(v.current_stage.as_str())),
    );
    top.insert("config", OracleJson::Obj(cfg_map));
    top.insert("inhibitors", OracleJson::Obj(inh_map));
    top.insert("telemetry", OracleJson::Obj(tel_map));
    top.insert("selftest_runs", OracleJson::U64(v.selftest_runs));
    top.insert(
        "last_selftest",
        v.last_selftest
            .map(legacy_idle_selftest_obj)
            .unwrap_or(OracleJson::Null),
    );
    format!("{}\n", OracleJson::Obj(top).encode())
}

fn legacy_session_idle_selftest_json(rep: &SessionIdleSelftestReport) -> String {
    let mut top = BTreeMap::new();
    top.insert("ok", OracleJson::Bool(rep.passed));
    top.insert("report", legacy_idle_selftest_obj(rep));
    format!("{}\n", OracleJson::Obj(top).encode())
}

fn legacy_build_graph_status_json(runs: u64, last: Option<&BuildGraphSelftestReport>) -> String {
    let selftest_json = match last {
        Some(rep) => {
            let trimmed = rep.to_json();
            String::from(trimmed.trim_end())
        }
        None => String::from("null"),
    };
    format!(
        "{{\"ok\":true,\"offline_only\":true,\"host_target_isolation\":true,\"sandboxed_build_scripts\":true,\"sandboxed_proc_macros\":true,\"max_workspace_packages\":{},\"limits\":{{\"max_cfgs\":{},\"max_envs\":{},\"max_rerun_paths\":{}}},\"selftest_runs\":{},\"last_selftest\":{}}}\n",
        MAX_WORKSPACE_PACKAGES,
        DEFAULT_MAX_CFGS,
        DEFAULT_MAX_ENVS,
        DEFAULT_MAX_RERUN_PATHS,
        runs,
        selftest_json,
    )
}

fn legacy_build_graph_selftest_json(rep: &BuildGraphSelftestReport, runs: u64) -> String {
    let json = rep.to_json();
    match json.trim_end().strip_suffix('}') {
        Some(prefix) => format!("{prefix},\"runs\":{runs}}}\n"),
        None => json,
    }
}

fn legacy_maint_status_json(v: &MaintStatusView<'_>) -> String {
    let last_selftest = match v.last_report {
        Some(rep) => String::from(rep.to_json().trim_end()),
        None => String::from("null"),
    };
    format!(
        "{{\"ok\":true,\"enabled\":{},\"max_concurrent_jobs\":{},\"thermal_pause_c\":{},\"thermal_hysteresis_c\":{},\"default_thermal_ceiling_c\":{},\"env\":{{\"on_ac_power\":{},\"battery_pct\":{},\"cpu_c\":{},\"gpu_c\":{},\"vr_active\":{}}},\"selftest_runs\":{},\"last_selftest\":{}}}\n",
        v.policy.enabled,
        v.policy.max_concurrent_jobs,
        v.policy.global_thermal_pause_c,
        THERMAL_HYSTERESIS_C,
        DEFAULT_THERMAL_PAUSE_C,
        v.on_ac_power,
        v.battery_pct,
        v.cpu_c,
        v.gpu_c,
        v.vr_active,
        v.selftest_runs,
        last_selftest,
    )
}

fn legacy_maint_selftest_json(rep: &MaintSelftestReport, runs: u64) -> String {
    let json = rep.to_json();
    match json.trim_end().strip_suffix('}') {
        Some(prefix) => format!("{prefix},\"runs\":{runs}}}\n"),
        None => json,
    }
}

fn legacy_config_backup_status_json(v: &ConfigBackupStatusView<'_>) -> String {
    let last_selftest = match v.last_report {
        Some(rep) => String::from(rep.to_json().trim_end()),
        None => String::from("null"),
    };
    format!(
        "{{\"ok\":true,\"codec_magic\":\"CRNBCK01\",\"codec_version\":{},\"domains\":{},\"max_section_bytes\":{},\"max_bundle_bytes\":{},\"max_challenge_ttl_secs\":{},\"screen_locked\":{},\"user_data_preserved\":{{\"files\":{},\"saved_memory\":{},\"snapshots\":{},\"factory_wiped\":{}}},\"selftest_runs\":{},\"last_selftest\":{}}}\n",
        CONFIG_BACKUP_VERSION,
        ConfigDomain::ALL.len(),
        MAX_SECTION_PAYLOAD_BYTES,
        MAX_BUNDLE_PAYLOAD_BYTES,
        MAX_RESET_CHALLENGE_TTL_SECS,
        v.screen_locked,
        v.preserve_files,
        v.preserve_saved_memory,
        v.preserve_snapshots,
        v.factory_wiped,
        v.selftest_runs,
        last_selftest,
    )
}

fn legacy_config_backup_selftest_json(rep: &ConfigBackupSelftestReport, runs: u64) -> String {
    let json = rep.to_json();
    match json.trim_end().strip_suffix('}') {
        Some(prefix) => format!("{prefix},\"runs\":{runs}}}\n"),
        None => json,
    }
}

fn legacy_nvme_status_json(
    snap: &NvmeMonitorSnapshot,
    runs: u64,
    last: Option<&NvmeHealthSelftestReport>,
) -> String {
    let policy = snap.policy;
    let last_selftest = match last {
        Some(rep) => String::from(rep.to_json().trim_end()),
        None => String::from("null"),
    };
    format!(
        "{{\"ok\":true,\"codec_magic\":\"CRNNVM01\",\"max_nvme_drives\":{},\"warn_temp_c\":{},\"critical_temp_c\":{},\"thermal_hysteresis_c\":{},\"warn_release_temp_c\":{},\"wear_warn_pct\":{},\"media_error_ro_threshold\":{},\"max_sustained_write_mib_per_min\":{},\"auto_disable_prewarm_on_degraded\":{},\"tracked_drives\":{},\"worst_tier\":\"{}\",\"selftest_runs\":{},\"last_selftest\":{}}}\n",
        MAX_NVME_DRIVES,
        policy.warn_temp_c,
        policy.critical_temp_c,
        policy.thermal_hysteresis_c,
        policy.warn_release_temp_c(),
        policy.wear_warn_pct,
        policy.media_error_ro_threshold,
        policy.max_sustained_write_mib_per_min,
        policy.auto_disable_prewarm_on_degraded,
        snap.tracked_drives,
        snap.worst_tier.as_str(),
        runs,
        last_selftest,
    )
}

fn legacy_nvme_selftest_json(rep: &NvmeHealthSelftestReport, runs: u64) -> String {
    let json = rep.to_json();
    match json.trim_end().strip_suffix('}') {
        Some(prefix) => format!("{prefix},\"runs\":{runs}}}\n"),
        None => json,
    }
}

fn legacy_media_status_json(
    snap: &MediaBrokerSnapshot,
    vr_attached: bool,
    runs: u64,
    last: Option<&MediaSessionSelftestReport>,
) -> String {
    let last_selftest = match last {
        Some(rep) => String::from(rep.to_json().trim_end()),
        None => String::from("null"),
    };
    format!(
        "{{\"ok\":true,\"screen_locked\":{},\"vr_attached\":{},\"total_sessions\":{},\"active_sessions\":{},\"pause_on_output_unplug\":{},\"pause_on_lock\":{},\"redact_metadata_on_lock\":{},\"auto_resume_after_transient_call\":{},\"exclusive_media_focus\":{},\"transient_duck_pct\":{},\"selftest_runs\":{},\"last_selftest\":{}}}\n",
        snap.screen_locked,
        vr_attached,
        snap.total_sessions,
        snap.active_sessions,
        snap.policy.pause_on_output_unplug,
        snap.policy.pause_on_lock,
        snap.policy.redact_metadata_on_lock,
        snap.policy.auto_resume_after_transient_call,
        snap.policy.exclusive_media_focus,
        snap.policy.transient_duck_pct,
        runs,
        last_selftest,
    )
}

fn legacy_media_selftest_json(rep: &MediaSessionSelftestReport, runs: u64) -> String {
    let json = rep.to_json();
    match json.trim_end().strip_suffix('}') {
        Some(prefix) => format!("{prefix},\"runs\":{runs}}}\n"),
        None => json,
    }
}

fn legacy_trash_status_json(
    policy: &TrashPolicyConfig,
    lock_screen_active: bool,
    runs: u64,
    last: Option<&TrashSelftestReport>,
) -> String {
    let last_selftest = match last {
        Some(rep) => String::from(rep.to_json().trim_end()),
        None => String::from("null"),
    };
    format!(
        "{{\"ok\":true,\"codec_magic\":\"CRNTRH01\",\"trash_enabled\":{},\"retention_days\":{},\"max_retention_days\":{},\"max_trash_mib_per_volume\":{},\"max_allowed_trash_mib\":{},\"auto_prune_on_quota\":{},\"require_confirm_empty\":{},\"block_empty_while_locked\":{},\"lock_screen_active\":{},\"selftest_runs\":{},\"last_selftest\":{}}}\n",
        policy.trash_enabled,
        policy.retention_days,
        MAX_RETENTION_DAYS,
        policy.max_trash_mib_per_volume,
        MAX_TRASH_MIB_PER_VOLUME,
        policy.auto_prune_on_quota,
        policy.require_confirm_empty,
        policy.block_empty_while_locked,
        lock_screen_active,
        runs,
        last_selftest,
    )
}

fn legacy_trash_selftest_json(rep: &TrashSelftestReport, runs: u64) -> String {
    let json = rep.to_json();
    match json.trim_end().strip_suffix('}') {
        Some(prefix) => format!("{prefix},\"runs\":{runs}}}\n"),
        None => json,
    }
}

fn assert_prefix_preserved(label: &str, expected_body: &str, f: impl FnOnce(&mut String)) {
    const PREFIX: &str = "{\"outer\":42,\"payload\":";
    let mut buf = String::with_capacity(PREFIX.len() + expected_body.len() + 64);
    buf.push_str(PREFIX);
    f(&mut buf);
    assert!(
        buf.starts_with(PREFIX),
        "{label}: writer cleared or modified existing prefix!"
    );
    assert_eq!(
        &buf[PREFIX.len()..],
        expected_body,
        "{label}: appended body mismatch"
    );
}

// ---------------------------------------------------------------------------
// 1. Bit-Exact Parity + Prefix-Preservation Tests Across All Modules
// ---------------------------------------------------------------------------

#[test]
fn bit_exact_policy_status_selftest_and_prefix_preservation() {
    let bg_live = run_build_graph_selftest();
    assert!(bg_live.ok);
    let bg_edge = BuildGraphSelftestReport {
        ok: false,
        total_checks: 9,
        passed_checks: 4,
        waves: 3,
        units_planned: 17,
        incremental_cache_hits: 5,
        incremental_rebuilds: 12,
        rejected_invalid_cases: 2,
        detail: String::from("quote\"slash\\nl\ncr\rtab\tdel\x7fctl\x01end"),
    };
    for (runs, rep_opt) in [(0, None), (7, Some(&bg_live)), (999, Some(&bg_edge))] {
        let mut got = String::new();
        append_build_graph_status_json_into(&mut got, runs, rep_opt);
        let expected = legacy_build_graph_status_json(runs, rep_opt);
        assert_eq!(got, expected);
        assert_prefix_preserved("build_graph_status", &expected, |out| {
            append_build_graph_status_json_into(out, runs, rep_opt);
        });
    }
    for (runs, rep) in [(1, &bg_live), (42, &bg_edge)] {
        let mut got = String::new();
        append_build_graph_selftest_json_into(&mut got, rep, Some(runs), true);
        let expected = legacy_build_graph_selftest_json(rep, runs);
        assert_eq!(got, expected);
        assert_prefix_preserved("build_graph_selftest", &expected, |out| {
            append_build_graph_selftest_json_into(out, rep, Some(runs), true);
        });
    }

    let idle_live = run_idle_selftest();
    assert!(idle_live.passed);
    let idle_fail = SessionIdleSelftestReport {
        passed: false,
        staged_ladder_passed: true,
        scoped_inhibitors_passed: false,
        anti_leak_security_passed: true,
        safety_overrides_passed: false,
        persistence_passed: true,
    };
    let idle_cfg = IdlePolicyConfig {
        ac_timers: IdleTimers {
            dim_secs: 45,
            blank_secs: 90,
            lock_after_blank_secs: 15,
            suspend_secs: 1800,
        },
        battery_timers: IdleTimers {
            dim_secs: 10,
            blank_secs: 20,
            lock_after_blank_secs: 5,
            suspend_secs: 120,
        },
        lock_on_suspend: false,
        allow_container_display_inhibit: false,
        max_inhibitor_ttl_secs: 1800,
        critical_battery_override_pct: 9,
    };
    for stage in [
        IdleStage::Active,
        IdleStage::Dimmed,
        IdleStage::DisplayBlanked,
        IdleStage::Locked,
        IdleStage::SuspendPending,
    ] {
        for (runs, last) in [(0, None), (3, Some(&idle_live)), (77, Some(&idle_fail))] {
            let view = SessionIdleStatusView {
                current_stage: stage,
                config: &idle_cfg,
                active_inhibitors: 4,
                total_acquired: 19,
                total_expired: 15,
                spoofed_scope_denied: 2,
                ticks_evaluated: 987_654,
                critical_battery_overrides: 3,
                selftest_runs: runs,
                last_selftest: last,
            };
            let mut got = String::new();
            append_session_idle_policy_json_into(&mut got, &view);
            let expected = legacy_session_idle_policy_json(&view);
            assert_eq!(got, expected);
            assert_prefix_preserved("session_idle_policy", &expected, |out| {
                append_session_idle_policy_json_into(out, &view);
            });
        }
    }
    for rep in [&idle_live, &idle_fail] {
        let mut got = String::new();
        append_session_idle_selftest_json_into(&mut got, rep, true);
        let expected = legacy_session_idle_selftest_json(rep);
        assert_eq!(got, expected);
        assert_prefix_preserved("session_idle_selftest", &expected, |out| {
            append_session_idle_selftest_json_into(out, rep, true);
        });
        let obj_expected = legacy_idle_selftest_obj(rep).encode();
        assert_prefix_preserved("session_idle_selftest_obj", &obj_expected, |out| {
            append_session_idle_selftest_obj_into(out, rep);
        });
    }

    let maint_live = run_maint_selftest();
    assert!(maint_live.ok);
    let maint_fail = MaintSelftestReport {
        ok: false,
        gating_and_hysteresis_ok: true,
        checkpoint_resume_ok: false,
        priority_fairness_ok: true,
        codec_ok: false,
    };
    let maint_cfg = MaintPolicyConfig {
        enabled: false,
        max_concurrent_jobs: 2,
        global_thermal_pause_c: 82,
        ..MaintPolicyConfig::default_const()
    };
    for (runs, last) in [(0, None), (12, Some(&maint_live)), (55, Some(&maint_fail))] {
        let view = MaintStatusView {
            policy: &maint_cfg,
            on_ac_power: false,
            battery_pct: 42,
            cpu_c: 71,
            gpu_c: 64,
            vr_active: true,
            selftest_runs: runs,
            last_report: last,
        };
        let mut got = String::new();
        append_maint_status_json_into(&mut got, &view);
        let expected = legacy_maint_status_json(&view);
        assert_eq!(got, expected);
        assert_prefix_preserved("maint_status", &expected, |out| {
            append_maint_status_json_into(out, &view);
        });
    }
    for (runs, rep) in [(1, &maint_live), (8, &maint_fail)] {
        let mut got = String::new();
        append_maint_selftest_json_into(&mut got, rep, Some(runs), true);
        let expected = legacy_maint_selftest_json(rep, runs);
        assert_eq!(got, expected);
        assert_prefix_preserved("maint_selftest", &expected, |out| {
            append_maint_selftest_json_into(out, rep, Some(runs), true);
        });
    }

    let backup_live = run_config_backup_selftest();
    assert!(backup_live.ok);
    let backup_fail = ConfigBackupSelftestReport {
        ok: false,
        codec_integrity_ok: true,
        secret_guard_ok: false,
        atomic_rollback_ok: true,
        reset_guard_ok: false,
    };
    for (runs, last) in [(0, None), (4, Some(&backup_live)), (91, Some(&backup_fail))] {
        let view = ConfigBackupStatusView {
            screen_locked: true,
            preserve_files: true,
            preserve_saved_memory: false,
            preserve_snapshots: true,
            factory_wiped: true,
            selftest_runs: runs,
            last_report: last,
        };
        let mut got = String::new();
        append_config_backup_status_json_into(&mut got, &view);
        let expected = legacy_config_backup_status_json(&view);
        assert_eq!(got, expected);
        assert_prefix_preserved("config_backup_status", &expected, |out| {
            append_config_backup_status_json_into(out, &view);
        });
    }
    for (runs, rep) in [(1, &backup_live), (9, &backup_fail)] {
        let mut got = String::new();
        append_config_backup_selftest_json_into(&mut got, rep, Some(runs), true);
        let expected = legacy_config_backup_selftest_json(rep, runs);
        assert_eq!(got, expected);
        assert_prefix_preserved("config_backup_selftest", &expected, |out| {
            append_config_backup_selftest_json_into(out, rep, Some(runs), true);
        });
    }

    let nvme_live = run_nvme_selftest();
    assert!(nvme_live.ok);
    let nvme_fail = NvmeHealthSelftestReport {
        ok: false,
        thermal_hysteresis_ok: true,
        media_spare_escalation_ok: false,
        endurance_write_guard_ok: true,
        codec_integrity_ok: false,
        multi_drive_isolation_ok: true,
    };
    let nvme_snap = NvmeMonitorSnapshot {
        policy: NvmeHealthPolicyConfig {
            warn_temp_c: -5,
            critical_temp_c: 2,
            thermal_hysteresis_c: 10,
            wear_warn_pct: 91,
            media_error_ro_threshold: 4,
            max_sustained_write_mib_per_min: 12_345,
            auto_disable_prewarm_on_degraded: false,
        },
        tracked_drives: 3,
        healthy_drives: 1,
        wear_advisory_drives: 0,
        thermal_throttled_drives: 1,
        spare_degraded_drives: 1,
        critical_drives: 0,
        worst_tier: DriveHealthTier::SpareDegraded,
        any_urgent_backup_required: true,
        any_prewarm_writes_disabled: true,
        any_ro_remount_recommended: false,
        total_observed_media_errors: 17,
    };
    for (runs, last) in [(0, None), (6, Some(&nvme_live)), (44, Some(&nvme_fail))] {
        let mut got = String::new();
        append_nvme_health_status_json_into(&mut got, &nvme_snap, runs, last);
        let expected = legacy_nvme_status_json(&nvme_snap, runs, last);
        assert_eq!(got, expected);
        assert_prefix_preserved("nvme_status", &expected, |out| {
            append_nvme_health_status_json_into(out, &nvme_snap, runs, last);
        });
    }
    for (runs, rep) in [(1, &nvme_live), (13, &nvme_fail)] {
        let mut got = String::new();
        append_nvme_health_selftest_json_into(&mut got, rep, Some(runs), true);
        let expected = legacy_nvme_selftest_json(rep, runs);
        assert_eq!(got, expected);
        assert_prefix_preserved("nvme_selftest", &expected, |out| {
            append_nvme_health_selftest_json_into(out, rep, Some(runs), true);
        });
    }

    let media_live = run_media_selftest();
    assert!(media_live.ok);
    let media_fail = MediaSessionSelftestReport {
        ok: false,
        mru_key_routing_ok: false,
        focus_arbiter_ok: true,
        hardware_guards_ok: false,
        codec_ok: true,
    };
    let media_snap = MediaBrokerSnapshot {
        total_sessions: 6,
        active_sessions: 2,
        target_session: Some(SessionId(9)),
        screen_locked: true,
        transient_duck_holders: 1,
        transient_call_holders: 0,
        policy: MediaSessionPolicyConfig {
            pause_on_output_unplug: true,
            pause_on_lock: false,
            redact_metadata_on_lock: true,
            auto_resume_after_transient_call: false,
            exclusive_media_focus: true,
            transient_duck_pct: 35,
        },
    };
    for (runs, last) in [(0, None), (2, Some(&media_live)), (21, Some(&media_fail))] {
        let mut got = String::new();
        append_media_session_status_json_into(&mut got, &media_snap, true, runs, last);
        let expected = legacy_media_status_json(&media_snap, true, runs, last);
        assert_eq!(got, expected);
        let mut from_snap = String::new();
        media_snap.write_status_json_into(true, runs, last, &mut from_snap);
        assert_eq!(got, from_snap);
        assert_prefix_preserved("media_status", &expected, |out| {
            append_media_session_status_json_into(out, &media_snap, true, runs, last);
        });
    }
    for (runs, rep) in [(1, &media_live), (11, &media_fail)] {
        let mut got = String::new();
        append_media_session_selftest_json_into(&mut got, rep, Some(runs), true);
        let expected = legacy_media_selftest_json(rep, runs);
        assert_eq!(got, expected);
        assert_prefix_preserved("media_selftest", &expected, |out| {
            append_media_session_selftest_json_into(out, rep, Some(runs), true);
        });
    }

    let trash_live = run_trash_selftest();
    assert!(trash_live.ok);
    let trash_fail = TrashSelftestReport {
        ok: false,
        system_shield_ok: true,
        collision_restore_ok: false,
        isolation_and_locks_ok: true,
        retention_and_codec_ok: false,
    };
    let trash_cfg = TrashPolicyConfig {
        trash_enabled: false,
        retention_days: 90,
        max_trash_mib_per_volume: 4096,
        auto_prune_on_quota: false,
        require_confirm_empty: true,
        block_empty_while_locked: false,
    };
    for (runs, last) in [(0, None), (5, Some(&trash_live)), (33, Some(&trash_fail))] {
        let mut got = String::new();
        append_trash_status_json_into(&mut got, &trash_cfg, true, runs, last);
        let expected = legacy_trash_status_json(&trash_cfg, true, runs, last);
        assert_eq!(got, expected);
        assert_prefix_preserved("trash_status", &expected, |out| {
            append_trash_status_json_into(out, &trash_cfg, true, runs, last);
        });
    }
    for (runs, rep) in [(1, &trash_live), (15, &trash_fail)] {
        let mut got = String::new();
        append_trash_selftest_json_into(&mut got, rep, Some(runs), true);
        let expected = legacy_trash_selftest_json(rep, runs);
        assert_eq!(got, expected);
        assert_prefix_preserved("trash_selftest", &expected, |out| {
            append_trash_selftest_json_into(out, rep, Some(runs), true);
        });
    }
}

#[test]
fn uefi_inline_buffers_parity_spill_and_vcpu_states() {
    for (count, longest_us, us) in [
        (0u64, 0u64, 0u64),
        (7, 42, 199),
        (u64::MAX, u64::MAX - 1, 123_456_789_012_345_678),
    ] {
        let mut cw_map = BTreeMap::new();
        cw_map.insert("count", OracleJson::U64(count));
        cw_map.insert("us", OracleJson::U64(us));
        cw_map.insert("longest_us", OracleJson::U64(longest_us));
        let expected = OracleJson::Obj(cw_map).encode();

        let inline = format_uefi_core_waits_inline(count, longest_us, us);
        assert_eq!(inline.as_str(), expected);
        assert_eq!(inline.len(), expected.len());
        assert!(!inline.is_empty());

        let mut appended = String::new();
        append_uefi_core_waits_json_into(&mut appended, count, longest_us, us);
        assert_eq!(appended, expected);
        assert_prefix_preserved("uefi_core_waits", &expected, |out| {
            append_uefi_core_waits_json_into(out, count, longest_us, us);
        });
    }

    let procs_view = UefiProcessorsStatusView {
        count: Some(2),
        stored: Some(2),
        setting: 4,
        next: 2,
        guest_aps: 1,
        preparation: "ready\\in\"54ms\nok",
        lock_waits: 12,
        lock_wait_us: 345,
        longest_lock_wait_us: 99,
    };
    struct ProcsDisplay<'a>(&'a UefiProcessorsStatusView<'a>);
    impl fmt::Display for ProcsDisplay<'_> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write_uefi_processors_status_json_fmt(f, self.0)
        }
    }
    let display = ProcsDisplay(&procs_view);
    let expected = display.to_string();
    let mut stack_buf = InlineFmtBuf::<384>::new();
    let _ = fmt::write(&mut stack_buf, format_args!("{display}"));
    assert_eq!(stack_buf.as_str(), expected);

    // Exact N boundary and multi-chunk spill check.
    let mut exact = InlineFmtBuf::<8>::new();
    let _ = fmt::write(&mut exact, format_args!("12345678"));
    assert_eq!(exact.as_str(), "12345678");
    let mut spill = InlineFmtBuf::<8>::new();
    let _ = fmt::write(&mut spill, format_args!("123456"));
    let _ = fmt::write(&mut spill, format_args!("7890"));
    let _ = fmt::write(&mut spill, format_args!("abcdef"));
    assert_eq!(spill.as_str(), "1234567890abcdef");
    assert_eq!(spill.len(), 16);

    // Inline vCPU states up to 16 (zero heap) + spill > 16.
    for count in [0usize, 1, 2, 8, 16, 17, 64] {
        let states = InlineUefiVcpuStates::<16>::new_first_runnable(count);
        let slice = states.as_slice();
        assert_eq!(slice.len(), count);
        if count > 0 {
            assert_eq!(slice[0], InitialVcpuState::Runnable);
            assert!(slice[1..].iter().all(|&s| s == InitialVcpuState::Halted));
        }
    }
}

// ---------------------------------------------------------------------------
// 2. 640+ Adversarial Probes + (0, 0) Steady-State TLS Allocation Canary
// ---------------------------------------------------------------------------

#[test]
fn adversarial_probes_and_steady_state_zero_alloc_canary() {
    let mut buf = String::with_capacity(2048);
    let mut detail_buf = String::with_capacity(256);

    // 700 adversarial inputs across all formatters + boundaries + negative signed NVMe temps.
    for seed in 0u64..700 {
        detail_buf.clear();
        match seed % 7 {
            0 => detail_buf.push_str(""),
            1 => detail_buf.push_str("\x00\x01\x07\x1f\"\\\n\r\t\x7f\u{0085}"),
            2 => {
                for _ in 0..80 {
                    detail_buf.push('x');
                }
            }
            3 => detail_buf.push_str("{\"nested\":\"inject\",\"ok\":false}"),
            4 => detail_buf.push_str("\\\\\"\\\\\"\\n\\t"),
            5 => detail_buf.push_str("utf8-\u{00e9}-\u{202e}-cranos"),
            _ => detail_buf.push_str("steady-detail-ok"),
        }

        let bg = BuildGraphSelftestReport {
            ok: seed % 2 == 0,
            total_checks: (seed % 50) as usize,
            passed_checks: (seed % 47) as usize,
            waves: (seed % 11) as usize,
            units_planned: (seed % 512) as usize,
            incremental_cache_hits: (seed % 300) as usize,
            incremental_rebuilds: (seed % 200) as usize,
            rejected_invalid_cases: (seed % 19) as usize,
            detail: detail_buf.clone(),
        };
        buf.clear();
        append_build_graph_status_json_into(&mut buf, seed, Some(&bg));
        assert!(buf.starts_with("{\"ok\":true,") && buf.ends_with("}\n"));

        let idle_rep = SessionIdleSelftestReport {
            passed: seed % 3 == 0,
            staged_ladder_passed: seed % 2 == 0,
            scoped_inhibitors_passed: seed % 5 != 0,
            anti_leak_security_passed: seed % 7 != 0,
            safety_overrides_passed: seed % 11 != 0,
            persistence_passed: seed % 13 != 0,
        };
        let idle_cfg = IdlePolicyConfig::default();
        let stage = match seed % 5 {
            0 => IdleStage::Active,
            1 => IdleStage::Dimmed,
            2 => IdleStage::DisplayBlanked,
            3 => IdleStage::Locked,
            _ => IdleStage::SuspendPending,
        };
        let idle_view = SessionIdleStatusView {
            current_stage: stage,
            config: &idle_cfg,
            active_inhibitors: (seed % 32) as usize,
            total_acquired: seed.wrapping_mul(13),
            total_expired: seed.wrapping_mul(7),
            spoofed_scope_denied: seed % 9,
            ticks_evaluated: u64::MAX - (seed % 97),
            critical_battery_overrides: seed % 5,
            selftest_runs: seed,
            last_selftest: (seed % 4 != 0).then_some(&idle_rep),
        };
        buf.clear();
        append_session_idle_policy_json_into(&mut buf, &idle_view);
        assert!(buf.starts_with("{\"config\":") && buf.ends_with("}\n"));

        let nvme_rep = NvmeHealthSelftestReport {
            ok: seed % 2 == 1,
            thermal_hysteresis_ok: true,
            media_spare_escalation_ok: seed % 3 != 0,
            endurance_write_guard_ok: seed % 5 != 0,
            codec_integrity_ok: true,
            multi_drive_isolation_ok: seed % 7 != 0,
        };
        let nvme_snap = NvmeMonitorSnapshot {
            policy: NvmeHealthPolicyConfig {
                warn_temp_c: ((seed % 140) as i16) - 40,
                critical_temp_c: ((seed % 120) as i16) - 10,
                thermal_hysteresis_c: ((seed % 30) as i16) - 10,
                wear_warn_pct: (seed % 101) as u8,
                media_error_ro_threshold: (seed % 1000) as u32,
                max_sustained_write_mib_per_min: ((seed % 400_000) + 1) as u32,
                auto_disable_prewarm_on_degraded: seed % 2 == 0,
            },
            tracked_drives: (seed % 9) as usize,
            healthy_drives: (seed % 5) as usize,
            wear_advisory_drives: 0,
            thermal_throttled_drives: 0,
            spare_degraded_drives: 0,
            critical_drives: 0,
            worst_tier: match seed % 5 {
                0 => DriveHealthTier::Healthy,
                1 => DriveHealthTier::WearAdvisory,
                2 => DriveHealthTier::ThermalThrottleActive,
                3 => DriveHealthTier::SpareDegraded,
                _ => DriveHealthTier::CriticalFailureImminent,
            },
            any_urgent_backup_required: false,
            any_prewarm_writes_disabled: false,
            any_ro_remount_recommended: false,
            total_observed_media_errors: seed,
        };
        buf.clear();
        append_nvme_health_status_json_into(&mut buf, &nvme_snap, seed, Some(&nvme_rep));
        assert!(
            buf.starts_with("{\"ok\":true,\"codec_magic\":\"CRNNVM01\"") && buf.ends_with("}\n")
        );

        let vcpu_states = InlineUefiVcpuStates::<16>::new_first_runnable((seed % 17) as usize);
        assert_eq!(vcpu_states.as_slice().len(), (seed % 17) as usize);
    }

    // Pure TLS allocation canary: 2,000 cycles x 8 steady-state operations = 16,000 ops -> (0, 0).
    let bg_rep = run_build_graph_selftest();
    let idle_rep = run_idle_selftest();
    let idle_cfg = IdlePolicyConfig::default();
    let maint_rep = run_maint_selftest();
    let maint_cfg = MaintPolicyConfig::default_const();
    let backup_rep = run_config_backup_selftest();
    let nvme_rep = run_nvme_selftest();
    let nvme_snap = NvmeMonitorSnapshot {
        policy: NvmeHealthPolicyConfig::default(),
        tracked_drives: 2,
        healthy_drives: 2,
        wear_advisory_drives: 0,
        thermal_throttled_drives: 0,
        spare_degraded_drives: 0,
        critical_drives: 0,
        worst_tier: DriveHealthTier::Healthy,
        any_urgent_backup_required: false,
        any_prewarm_writes_disabled: false,
        any_ro_remount_recommended: false,
        total_observed_media_errors: 0,
    };
    let media_rep = run_media_selftest();
    let media_snap = MediaBrokerSnapshot {
        total_sessions: 3,
        active_sessions: 1,
        target_session: Some(SessionId(1)),
        screen_locked: false,
        transient_duck_holders: 0,
        transient_call_holders: 0,
        policy: MediaSessionPolicyConfig::default_const(),
    };
    let trash_rep = run_trash_selftest();
    let trash_cfg = TrashPolicyConfig::default_const();
    let procs_view = UefiProcessorsStatusView {
        count: Some(2),
        stored: Some(2),
        setting: 2,
        next: 2,
        guest_aps: 1,
        preparation: "ready",
        lock_waits: 3,
        lock_wait_us: 45,
        longest_lock_wait_us: 22,
    };
    struct ProcsDisp<'a>(&'a UefiProcessorsStatusView<'a>);
    impl fmt::Display for ProcsDisp<'_> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write_uefi_processors_status_json_fmt(f, self.0)
        }
    }
    let procs_disp = ProcsDisp(&procs_view);

    // Pre-warm caller buffer above combined 8-payload size (~4 KiB) so steady-state needs 0 reallocs,
    // and assert individual single-payload buffers (with_capacity(896)) allocate 0 times as well.
    let mut steady = String::with_capacity(8192);
    let mut single = String::with_capacity(896);

    let (checksum, alloc_count, alloc_bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for iter in 0u64..2_000 {
            single.clear();
            append_session_idle_policy_json_into(
                &mut single,
                &SessionIdleStatusView {
                    current_stage: IdleStage::Locked,
                    config: &idle_cfg,
                    active_inhibitors: 32,
                    total_acquired: u64::MAX,
                    total_expired: u64::MAX - 1,
                    spoofed_scope_denied: u64::MAX - 2,
                    ticks_evaluated: u64::MAX - iter,
                    critical_battery_overrides: u64::MAX,
                    selftest_runs: u64::MAX,
                    last_selftest: Some(&idle_rep),
                },
            );
            acc = acc.wrapping_add(single.len());

            steady.clear();
            append_build_graph_status_json_into(&mut steady, iter, Some(&bg_rep));
            append_build_graph_selftest_json_into(&mut steady, &bg_rep, Some(iter), true);
            append_session_idle_policy_json_into(
                &mut steady,
                &SessionIdleStatusView {
                    current_stage: IdleStage::Active,
                    config: &idle_cfg,
                    active_inhibitors: 2,
                    total_acquired: 10,
                    total_expired: 8,
                    spoofed_scope_denied: 1,
                    ticks_evaluated: iter,
                    critical_battery_overrides: 0,
                    selftest_runs: iter,
                    last_selftest: Some(&idle_rep),
                },
            );
            append_maint_status_json_into(
                &mut steady,
                &MaintStatusView {
                    policy: &maint_cfg,
                    on_ac_power: true,
                    battery_pct: 100,
                    cpu_c: 55,
                    gpu_c: 50,
                    vr_active: false,
                    selftest_runs: iter,
                    last_report: Some(&maint_rep),
                },
            );
            append_config_backup_status_json_into(
                &mut steady,
                &ConfigBackupStatusView {
                    screen_locked: false,
                    preserve_files: true,
                    preserve_saved_memory: true,
                    preserve_snapshots: true,
                    factory_wiped: false,
                    selftest_runs: iter,
                    last_report: Some(&backup_rep),
                },
            );
            append_nvme_health_status_json_into(&mut steady, &nvme_snap, iter, Some(&nvme_rep));
            append_media_session_status_json_into(
                &mut steady,
                &media_snap,
                false,
                iter,
                Some(&media_rep),
            );
            append_trash_status_json_into(&mut steady, &trash_cfg, false, iter, Some(&trash_rep));

            let cw = format_uefi_core_waits_inline(iter, iter + 5, iter + 50);
            let mut procs_buf = InlineFmtBuf::<384>::new();
            let _ = fmt::write(&mut procs_buf, format_args!("{procs_disp}"));
            let vcpus = InlineUefiVcpuStates::<16>::new_first_runnable(2);
            acc = acc
                .wrapping_add(steady.len())
                .wrapping_add(cw.len())
                .wrapping_add(procs_buf.len())
                .wrapping_add(vcpus.as_slice().len());
        }
        acc
    });
    assert!(checksum > 0);
    assert_eq!(
        (alloc_count, alloc_bytes),
        (0, 0),
        "steady-state hot paths must perform 0 heap allocations"
    );
}

// ---------------------------------------------------------------------------
// 3. Paired --release ABAB Microbenchmarks
// ---------------------------------------------------------------------------

fn run_paired_abab(
    name: &str,
    iters: usize,
    mut a_fn: impl FnMut() -> usize,
    mut b_fn: impl FnMut() -> usize,
) {
    // Warmup both paths once before timing.
    let mut check_a = a_fn();
    let mut check_b = b_fn();
    assert_eq!(check_a, check_b, "{name}: A/B checksum mismatch in warmup");

    let mut a_ns = [0f64; 2];
    let mut b_ns = [0f64; 2];
    for round in 0..2 {
        let ta = Instant::now();
        let mut sa = 0usize;
        for _ in 0..iters {
            sa = sa.wrapping_add(black_box(a_fn()));
        }
        a_ns[round] = ta.elapsed().as_nanos() as f64 / iters as f64;

        let tb = Instant::now();
        let mut sb = 0usize;
        for _ in 0..iters {
            sb = sb.wrapping_add(black_box(b_fn()));
        }
        b_ns[round] = tb.elapsed().as_nanos() as f64 / iters as f64;

        check_a = sa;
        check_b = sb;
        assert_eq!(check_a, check_b, "{name}: A/B checksum mismatch");
    }

    let a_avg = (a_ns[0] + a_ns[1]) * 0.5;
    let b_avg = (b_ns[0] + b_ns[1]) * 0.5;
    let speedup = a_avg / b_avg.max(0.01);
    eprintln!(
        "[abab] {name:34} A=({:.1}, {:.1}) avg {:.1} ns | B=({:.1}, {:.1}) avg {:.1} ns | speedup={:.2}x",
        a_ns[0], a_ns[1], a_avg, b_ns[0], b_ns[1], b_avg, speedup
    );
}

#[test]
fn paired_abab_zero_alloc_hotpath_benchmarks() {
    let bg_rep = run_build_graph_selftest();
    let idle_rep = run_idle_selftest();
    let idle_cfg = IdlePolicyConfig::default();
    let idle_view = SessionIdleStatusView {
        current_stage: IdleStage::DisplayBlanked,
        config: &idle_cfg,
        active_inhibitors: 3,
        total_acquired: 41,
        total_expired: 38,
        spoofed_scope_denied: 2,
        ticks_evaluated: 12_345,
        critical_battery_overrides: 1,
        selftest_runs: 7,
        last_selftest: Some(&idle_rep),
    };
    let maint_rep = run_maint_selftest();
    let maint_cfg = MaintPolicyConfig::default_const();
    let maint_view = MaintStatusView {
        policy: &maint_cfg,
        on_ac_power: true,
        battery_pct: 95,
        cpu_c: 54,
        gpu_c: 49,
        vr_active: false,
        selftest_runs: 3,
        last_report: Some(&maint_rep),
    };
    let backup_rep = run_config_backup_selftest();
    let backup_view = ConfigBackupStatusView {
        screen_locked: false,
        preserve_files: true,
        preserve_saved_memory: true,
        preserve_snapshots: true,
        factory_wiped: false,
        selftest_runs: 2,
        last_report: Some(&backup_rep),
    };
    let nvme_rep = run_nvme_selftest();
    let nvme_snap = NvmeMonitorSnapshot {
        policy: NvmeHealthPolicyConfig::default(),
        tracked_drives: 1,
        healthy_drives: 1,
        wear_advisory_drives: 0,
        thermal_throttled_drives: 0,
        spare_degraded_drives: 0,
        critical_drives: 0,
        worst_tier: DriveHealthTier::Healthy,
        any_urgent_backup_required: false,
        any_prewarm_writes_disabled: false,
        any_ro_remount_recommended: false,
        total_observed_media_errors: 0,
    };
    let media_rep = run_media_selftest();
    let media_snap = MediaBrokerSnapshot {
        total_sessions: 4,
        active_sessions: 1,
        target_session: Some(SessionId(2)),
        screen_locked: false,
        transient_duck_holders: 0,
        transient_call_holders: 0,
        policy: MediaSessionPolicyConfig::default_const(),
    };
    let trash_rep = run_trash_selftest();
    let trash_cfg = TrashPolicyConfig::default_const();

    let mut reuse_idle = String::with_capacity(1024);
    run_paired_abab(
        "session_idle_policy_json",
        10_000,
        || {
            let s = legacy_session_idle_policy_json(black_box(&idle_view));
            black_box(s.len())
        },
        || {
            reuse_idle.clear();
            append_session_idle_policy_json_into(&mut reuse_idle, black_box(&idle_view));
            black_box(reuse_idle.len())
        },
    );

    let mut reuse_bg = String::with_capacity(1024);
    run_paired_abab(
        "build_graph_status_and_selftest",
        10_000,
        || {
            let a = legacy_build_graph_status_json(7, Some(black_box(&bg_rep)));
            let b = legacy_build_graph_selftest_json(black_box(&bg_rep), 7);
            black_box(a.len() + b.len())
        },
        || {
            reuse_bg.clear();
            append_build_graph_status_json_into(&mut reuse_bg, 7, Some(black_box(&bg_rep)));
            let l1 = reuse_bg.len();
            reuse_bg.clear();
            append_build_graph_selftest_json_into(&mut reuse_bg, black_box(&bg_rep), Some(7), true);
            black_box(l1 + reuse_bg.len())
        },
    );

    let mut reuse_pol = String::with_capacity(1024);
    run_paired_abab(
        "5policy_status_selftest_batch",
        5_000,
        || {
            let a = legacy_maint_status_json(black_box(&maint_view));
            let b = legacy_config_backup_status_json(black_box(&backup_view));
            let c = legacy_nvme_status_json(black_box(&nvme_snap), 3, Some(&nvme_rep));
            let d = legacy_media_status_json(black_box(&media_snap), false, 3, Some(&media_rep));
            let e = legacy_trash_status_json(black_box(&trash_cfg), false, 3, Some(&trash_rep));
            black_box(a.len() + b.len() + c.len() + d.len() + e.len())
        },
        || {
            let mut total = 0usize;
            reuse_pol.clear();
            append_maint_status_json_into(&mut reuse_pol, black_box(&maint_view));
            total += reuse_pol.len();
            reuse_pol.clear();
            append_config_backup_status_json_into(&mut reuse_pol, black_box(&backup_view));
            total += reuse_pol.len();
            reuse_pol.clear();
            append_nvme_health_status_json_into(
                &mut reuse_pol,
                black_box(&nvme_snap),
                3,
                Some(&nvme_rep),
            );
            total += reuse_pol.len();
            reuse_pol.clear();
            append_media_session_status_json_into(
                &mut reuse_pol,
                black_box(&media_snap),
                false,
                3,
                Some(&media_rep),
            );
            total += reuse_pol.len();
            reuse_pol.clear();
            append_trash_status_json_into(
                &mut reuse_pol,
                black_box(&trash_cfg),
                false,
                3,
                Some(&trash_rep),
            );
            total += reuse_pol.len();
            black_box(total)
        },
    );

    let procs_view = UefiProcessorsStatusView {
        count: Some(2),
        stored: Some(2),
        setting: 2,
        next: 2,
        guest_aps: 1,
        preparation: "ready",
        lock_waits: 9,
        lock_wait_us: 120,
        longest_lock_wait_us: 40,
    };
    struct ProcsDisp<'a>(&'a UefiProcessorsStatusView<'a>);
    impl fmt::Display for ProcsDisp<'_> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write_uefi_processors_status_json_fmt(f, self.0)
        }
    }
    let procs_disp = ProcsDisp(&procs_view);

    run_paired_abab(
        "uefi_inline_procs_cw_vcpu_states",
        20_000,
        || {
            let p = black_box(&procs_disp).to_string();
            let cw = format!(
                "{{\"count\":{},\"longest_us\":{},\"us\":{}}}",
                9u64, 40u64, 120u64
            );
            let states: Vec<InitialVcpuState> = (0..black_box(2usize))
                .map(|id| {
                    if id == 0 {
                        InitialVcpuState::Runnable
                    } else {
                        InitialVcpuState::Halted
                    }
                })
                .collect();
            black_box(p.len() + cw.len() + states.len())
        },
        || {
            let mut p_buf = InlineFmtBuf::<384>::new();
            let _ = fmt::write(&mut p_buf, format_args!("{}", black_box(&procs_disp)));
            let cw = format_uefi_core_waits_inline(9, 40, 120);
            let states = InlineUefiVcpuStates::<16>::new_first_runnable(black_box(2usize));
            black_box(p_buf.len() + cw.len() + states.as_slice().len())
        },
    );
}
