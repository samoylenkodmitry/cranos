#![forbid(unsafe_code)]
//! Pure-safe (`#![forbid(unsafe_code)]`, `#![no_std]` + `alloc`) zero-allocation hot-path helpers
//! for kernel policy status/selftest serialization and UEFI status/vCPU-state assembly.
//!
//! Every `append_*_into` serializer appends directly to `out` without clearing existing contents,
//! allowing safe embedding inside outer JSON objects or multi-part payloads.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::build_graph::{
    BuildGraphSelftestReport, DEFAULT_MAX_CFGS, DEFAULT_MAX_ENVS, DEFAULT_MAX_RERUN_PATHS,
    MAX_WORKSPACE_PACKAGES,
};
use crate::config_backup_policy::{
    CONFIG_BACKUP_VERSION, ConfigBackupSelftestReport, ConfigDomain, MAX_BUNDLE_PAYLOAD_BYTES,
    MAX_RESET_CHALLENGE_TTL_SECS, MAX_SECTION_PAYLOAD_BYTES,
};
use crate::dev_loop::escape_json_control_space_into;
use crate::maintenance_sched_policy::{
    DEFAULT_THERMAL_PAUSE_C, MaintPolicyConfig, MaintSelftestReport, THERMAL_HYSTERESIS_C,
};
use crate::media_session_policy::{MediaBrokerSnapshot, MediaSessionSelftestReport};
use crate::nvme_health_policy::{MAX_NVME_DRIVES, NvmeHealthSelftestReport, NvmeMonitorSnapshot};
use crate::openai_sse::push_u64_dec;
use crate::session_idle_policy::{
    IDLE_POLICY_WIRE_BYTES, IdlePolicyConfig, IdleStage, MAX_INHIBITOR_LEASES,
    SessionIdleSelftestReport,
};
use crate::trash_retention_policy::{
    MAX_RETENTION_DAYS, MAX_TRASH_MIB_PER_VOLUME, TrashPolicyConfig, TrashSelftestReport,
};
use crate::vcpu_sched::InitialVcpuState;

#[inline]
fn ensure_spare(out: &mut String, additional: usize) {
    if out.capacity() - out.len() < additional {
        out.reserve(additional);
    }
}

#[inline]
fn push_bool(out: &mut String, val: bool) {
    out.push_str(if val { "true" } else { "false" });
}

#[inline]
fn push_i64_dec(out: &mut String, val: i64) {
    if val < 0 {
        out.push('-');
        push_u64_dec(out, val.unsigned_abs());
    } else {
        push_u64_dec(out, val as u64);
    }
}

// ---------------------------------------------------------------------------
// Stack-First Formatting & vCPU State Buffers (svm_uefi.rs)
// ---------------------------------------------------------------------------

/// Fixed-capacity stack `core::fmt::Write` buffer that avoids heap allocation while output fits
/// in `N` UTF-8 bytes, falling back cleanly to `Option<String>` if larger.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InlineFmtBuf<const N: usize> {
    buf: [u8; N],
    len: usize,
    overflow: Option<String>,
}

impl<const N: usize> Default for InlineFmtBuf<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> InlineFmtBuf<N> {
    /// Creates an empty stack-backed format buffer.
    #[inline]
    pub const fn new() -> Self {
        Self {
            buf: [0u8; N],
            len: 0,
            overflow: None,
        }
    }

    /// Returns the formatted UTF-8 string slice.
    #[inline]
    pub fn as_str(&self) -> &str {
        if let Some(ref s) = self.overflow {
            s.as_str()
        } else {
            core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
        }
    }

    /// Returns current formatted byte length.
    #[inline]
    pub fn len(&self) -> usize {
        self.overflow.as_ref().map_or(self.len, String::len)
    }

    /// Returns `true` when zero bytes have been written.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<const N: usize> fmt::Write for InlineFmtBuf<N> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        if let Some(ref mut spill) = self.overflow {
            spill.push_str(s);
            return Ok(());
        }
        let bytes = s.as_bytes();
        let new_len = self.len.saturating_add(bytes.len());
        if new_len <= N {
            self.buf[self.len..new_len].copy_from_slice(bytes);
            self.len = new_len;
        } else {
            let mut spill = String::with_capacity(new_len);
            if let Ok(prefix) = core::str::from_utf8(&self.buf[..self.len]) {
                spill.push_str(prefix);
            }
            spill.push_str(s);
            self.overflow = Some(spill);
            self.len = 0;
        }
        Ok(())
    }
}

/// Appends `svm_smp::core_waits_json` (`{"count":...,"longest_us":...,"us":...}`) in exact
/// alphabetical key order matching `serde_json::json!` without allocating a DOM map or clearing
/// `out`.
#[inline]
pub fn append_uefi_core_waits_json_into(out: &mut String, count: u64, longest_us: u64, us: u64) {
    ensure_spare(out, 96);
    out.push_str("{\"count\":");
    push_u64_dec(out, count);
    out.push_str(",\"longest_us\":");
    push_u64_dec(out, longest_us);
    out.push_str(",\"us\":");
    push_u64_dec(out, us);
    out.push('}');
}

/// Formats `svm_smp::core_waits_json` directly into a stack [`InlineFmtBuf`] (`96` bytes max for
/// three `u64` fields).
#[inline]
pub fn format_uefi_core_waits_inline(count: u64, longest_us: u64, us: u64) -> InlineFmtBuf<96> {
    let mut out = InlineFmtBuf::new();
    let _ = fmt::write(
        &mut out,
        format_args!("{{\"count\":{count},\"longest_us\":{longest_us},\"us\":{us}}}"),
    );
    out
}

/// Stack-backed initial vCPU state array (`[Runnable, Halted, ...]`) avoiding heap allocation up
/// to `N` vCPUs, spilling cleanly to `Vec` only when `count > N`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InlineUefiVcpuStates<const N: usize> {
    inline: [InitialVcpuState; N],
    len: usize,
    overflow: Option<Vec<InitialVcpuState>>,
}

impl<const N: usize> InlineUefiVcpuStates<N> {
    /// Initializes `count` vCPU states where vCPU `0` is `Runnable` and `1..count` are `Halted`.
    #[inline]
    pub fn new_first_runnable(count: usize) -> Self {
        if count <= N {
            let mut inline = [InitialVcpuState::Halted; N];
            if count > 0 {
                inline[0] = InitialVcpuState::Runnable;
            }
            Self {
                inline,
                len: count,
                overflow: None,
            }
        } else {
            let mut overflow = vec![InitialVcpuState::Halted; count];
            overflow[0] = InitialVcpuState::Runnable;
            Self {
                inline: [InitialVcpuState::Halted; N],
                len: 0,
                overflow: Some(overflow),
            }
        }
    }

    /// Borrows the initialized vCPU state slice.
    #[inline]
    pub fn as_slice(&self) -> &[InitialVcpuState] {
        if let Some(ref v) = self.overflow {
            v.as_slice()
        } else {
            &self.inline[..self.len]
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Offline Build Graph (`build_graph.rs`)
// ---------------------------------------------------------------------------

/// Appends [`BuildGraphSelftestReport`] JSON (with optional `runs` and optional trailing `'\n'`)
/// without clearing `out`.
pub fn append_build_graph_selftest_json_into(
    out: &mut String,
    rep: &BuildGraphSelftestReport,
    runs: Option<u64>,
    trailing_nl: bool,
) {
    ensure_spare(out, 240 + rep.detail.len());
    out.push_str("{\"ok\":");
    push_bool(out, rep.ok);
    out.push_str(",\"total_checks\":");
    push_u64_dec(out, rep.total_checks as u64);
    out.push_str(",\"passed_checks\":");
    push_u64_dec(out, rep.passed_checks as u64);
    out.push_str(",\"waves\":");
    push_u64_dec(out, rep.waves as u64);
    out.push_str(",\"units_planned\":");
    push_u64_dec(out, rep.units_planned as u64);
    out.push_str(",\"incremental_cache_hits\":");
    push_u64_dec(out, rep.incremental_cache_hits as u64);
    out.push_str(",\"incremental_rebuilds\":");
    push_u64_dec(out, rep.incremental_rebuilds as u64);
    out.push_str(",\"rejected_invalid_cases\":");
    push_u64_dec(out, rep.rejected_invalid_cases as u64);
    out.push_str(",\"detail\":\"");
    escape_json_control_space_into(out, &rep.detail);
    out.push('"');
    if let Some(r) = runs {
        out.push_str(",\"runs\":");
        push_u64_dec(out, r);
    }
    out.push('}');
    if trailing_nl {
        out.push('\n');
    }
}

/// Appends `/build/graph/status` JSON directly into `out` without clearing existing bytes.
pub fn append_build_graph_status_json_into(
    out: &mut String,
    selftest_runs: u64,
    last_report: Option<&BuildGraphSelftestReport>,
) {
    let extra = last_report.map_or(4, |rep| 240 + rep.detail.len());
    ensure_spare(out, 256 + extra);
    out.push_str(
        "{\"ok\":true,\"offline_only\":true,\"host_target_isolation\":true,\"sandboxed_build_scripts\":true,\"sandboxed_proc_macros\":true,\"max_workspace_packages\":",
    );
    push_u64_dec(out, MAX_WORKSPACE_PACKAGES as u64);
    out.push_str(",\"limits\":{\"max_cfgs\":");
    push_u64_dec(out, DEFAULT_MAX_CFGS as u64);
    out.push_str(",\"max_envs\":");
    push_u64_dec(out, DEFAULT_MAX_ENVS as u64);
    out.push_str(",\"max_rerun_paths\":");
    push_u64_dec(out, DEFAULT_MAX_RERUN_PATHS as u64);
    out.push_str("},\"selftest_runs\":");
    push_u64_dec(out, selftest_runs);
    out.push_str(",\"last_selftest\":");
    match last_report {
        Some(rep) => append_build_graph_selftest_json_into(out, rep, None, false),
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

// ---------------------------------------------------------------------------
// 2. Session Idle Policy (`session_idle_policy.rs`)
// ---------------------------------------------------------------------------

/// Borrowed snapshot for streaming `GET /power/idle/policy` JSON without `serde_json::json!`.
#[derive(Clone, Copy, Debug)]
pub struct SessionIdleStatusView<'a> {
    /// Current state machine stage.
    pub current_stage: IdleStage,
    /// Active idle policy configuration.
    pub config: &'a IdlePolicyConfig,
    /// Active wake-inhibitor lease count.
    pub active_inhibitors: usize,
    /// Cumulative leases acquired.
    pub total_acquired: u64,
    /// Cumulative expired leases.
    pub total_expired: u64,
    /// Cumulative spoofed-scope denials.
    pub spoofed_scope_denied: u64,
    /// Total idle state-machine ticks evaluated.
    pub ticks_evaluated: u64,
    /// Total critical-battery override activations.
    pub critical_battery_overrides: u64,
    /// Total selftest runs recorded.
    pub selftest_runs: u64,
    /// Last selftest report, if executed.
    pub last_selftest: Option<&'a SessionIdleSelftestReport>,
}

#[inline]
fn append_idle_timers_json_into(out: &mut String, t: &crate::session_idle_policy::IdleTimers) {
    out.push_str("{\"blank_secs\":");
    push_u64_dec(out, u64::from(t.blank_secs));
    out.push_str(",\"dim_secs\":");
    push_u64_dec(out, u64::from(t.dim_secs));
    out.push_str(",\"lock_after_blank_secs\":");
    push_u64_dec(out, u64::from(t.lock_after_blank_secs));
    out.push_str(",\"suspend_secs\":");
    push_u64_dec(out, u64::from(t.suspend_secs));
    out.push('}');
}

/// Appends [`SessionIdleSelftestReport`] JSON object in alphabetical `serde_json` key order
/// without clearing `out`.
pub fn append_session_idle_selftest_obj_into(out: &mut String, rep: &SessionIdleSelftestReport) {
    ensure_spare(out, 176);
    out.push_str("{\"anti_leak_security_passed\":");
    push_bool(out, rep.anti_leak_security_passed);
    out.push_str(",\"passed\":");
    push_bool(out, rep.passed);
    out.push_str(",\"persistence_passed\":");
    push_bool(out, rep.persistence_passed);
    out.push_str(",\"safety_overrides_passed\":");
    push_bool(out, rep.safety_overrides_passed);
    out.push_str(",\"scoped_inhibitors_passed\":");
    push_bool(out, rep.scoped_inhibitors_passed);
    out.push_str(",\"staged_ladder_passed\":");
    push_bool(out, rep.staged_ladder_passed);
    out.push('}');
}

/// Appends `POST /power/idle/selftest` JSON in alphabetical `serde_json` key order (with optional
/// trailing `'\n'`) without clearing `out`.
pub fn append_session_idle_selftest_json_into(
    out: &mut String,
    rep: &SessionIdleSelftestReport,
    trailing_nl: bool,
) {
    ensure_spare(out, 200);
    out.push_str("{\"ok\":");
    push_bool(out, rep.passed);
    out.push_str(",\"report\":");
    append_session_idle_selftest_obj_into(out, rep);
    out.push('}');
    if trailing_nl {
        out.push('\n');
    }
}

/// Appends `GET /power/idle/policy` JSON in exact alphabetical `serde_json` key order without
/// building temporary DOM maps or clearing `out`.
pub fn append_session_idle_policy_json_into(out: &mut String, v: &SessionIdleStatusView<'_>) {
    ensure_spare(out, 896);
    out.push_str("{\"config\":{\"ac_timers\":");
    append_idle_timers_json_into(out, &v.config.ac_timers);
    out.push_str(",\"allow_container_display_inhibit\":");
    push_bool(out, v.config.allow_container_display_inhibit);
    out.push_str(",\"battery_timers\":");
    append_idle_timers_json_into(out, &v.config.battery_timers);
    out.push_str(",\"critical_battery_override_pct\":");
    push_u64_dec(out, u64::from(v.config.critical_battery_override_pct));
    out.push_str(",\"lock_on_suspend\":");
    push_bool(out, v.config.lock_on_suspend);
    out.push_str(",\"max_inhibitor_ttl_secs\":");
    push_u64_dec(out, u64::from(v.config.max_inhibitor_ttl_secs));
    out.push_str("},\"current_stage\":\"");
    out.push_str(v.current_stage.as_str());
    out.push_str("\",\"inhibitors\":{\"active_count\":");
    push_u64_dec(out, v.active_inhibitors as u64);
    out.push_str(",\"spoofed_scope_denied\":");
    push_u64_dec(out, v.spoofed_scope_denied);
    out.push_str(",\"total_acquired\":");
    push_u64_dec(out, v.total_acquired);
    out.push_str(",\"total_expired\":");
    push_u64_dec(out, v.total_expired);
    out.push_str("},\"last_selftest\":");
    match v.last_selftest {
        Some(rep) => append_session_idle_selftest_obj_into(out, rep),
        None => out.push_str("null"),
    }
    out.push_str(",\"max_inhibitor_leases\":");
    push_u64_dec(out, MAX_INHIBITOR_LEASES as u64);
    out.push_str(",\"ok\":true,\"policy_wire_bytes\":");
    push_u64_dec(out, IDLE_POLICY_WIRE_BYTES as u64);
    out.push_str(",\"selftest_runs\":");
    push_u64_dec(out, v.selftest_runs);
    out.push_str(",\"telemetry\":{\"critical_battery_overrides\":");
    push_u64_dec(out, v.critical_battery_overrides);
    out.push_str(",\"ticks_evaluated\":");
    push_u64_dec(out, v.ticks_evaluated);
    out.push_str("}}\n");
}

// ---------------------------------------------------------------------------
// 3. Maintenance Scheduler Policy (`maintenance_sched_policy.rs`)
// ---------------------------------------------------------------------------

/// Borrowed snapshot for streaming `GET /system/maintenance/policy` JSON.
#[derive(Clone, Copy, Debug)]
pub struct MaintStatusView<'a> {
    /// Active maintenance policy configuration.
    pub policy: &'a MaintPolicyConfig,
    /// Whether system runs on AC power.
    pub on_ac_power: bool,
    /// Battery charge percentage.
    pub battery_pct: u8,
    /// CPU package temperature in Celsius (`0` if unavailable).
    pub cpu_c: u8,
    /// GPU temperature in Celsius (`0` if unavailable).
    pub gpu_c: u8,
    /// Whether a VR headset session is active.
    pub vr_active: bool,
    /// Number of selftest runs recorded.
    pub selftest_runs: u64,
    /// Optional last selftest report.
    pub last_report: Option<&'a MaintSelftestReport>,
}

/// Appends [`MaintSelftestReport`] JSON (with optional `runs` and optional trailing `'\n'`) without
/// clearing `out`.
pub fn append_maint_selftest_json_into(
    out: &mut String,
    rep: &MaintSelftestReport,
    runs: Option<u64>,
    trailing_nl: bool,
) {
    ensure_spare(out, 176);
    out.push_str("{\"ok\":");
    push_bool(out, rep.ok);
    out.push_str(",\"gating_and_hysteresis_ok\":");
    push_bool(out, rep.gating_and_hysteresis_ok);
    out.push_str(",\"checkpoint_resume_ok\":");
    push_bool(out, rep.checkpoint_resume_ok);
    out.push_str(",\"priority_fairness_ok\":");
    push_bool(out, rep.priority_fairness_ok);
    out.push_str(",\"codec_ok\":");
    push_bool(out, rep.codec_ok);
    if let Some(r) = runs {
        out.push_str(",\"runs\":");
        push_u64_dec(out, r);
    }
    out.push('}');
    if trailing_nl {
        out.push('\n');
    }
}

/// Appends `GET /system/maintenance/policy` JSON directly into `out` without clearing existing
/// bytes.
pub fn append_maint_status_json_into(out: &mut String, v: &MaintStatusView<'_>) {
    ensure_spare(out, 480);
    out.push_str("{\"ok\":true,\"enabled\":");
    push_bool(out, v.policy.enabled);
    out.push_str(",\"max_concurrent_jobs\":");
    push_u64_dec(out, u64::from(v.policy.max_concurrent_jobs));
    out.push_str(",\"thermal_pause_c\":");
    push_u64_dec(out, u64::from(v.policy.global_thermal_pause_c));
    out.push_str(",\"thermal_hysteresis_c\":");
    push_u64_dec(out, u64::from(THERMAL_HYSTERESIS_C));
    out.push_str(",\"default_thermal_ceiling_c\":");
    push_u64_dec(out, u64::from(DEFAULT_THERMAL_PAUSE_C));
    out.push_str(",\"env\":{\"on_ac_power\":");
    push_bool(out, v.on_ac_power);
    out.push_str(",\"battery_pct\":");
    push_u64_dec(out, u64::from(v.battery_pct));
    out.push_str(",\"cpu_c\":");
    push_u64_dec(out, u64::from(v.cpu_c));
    out.push_str(",\"gpu_c\":");
    push_u64_dec(out, u64::from(v.gpu_c));
    out.push_str(",\"vr_active\":");
    push_bool(out, v.vr_active);
    out.push_str("},\"selftest_runs\":");
    push_u64_dec(out, v.selftest_runs);
    out.push_str(",\"last_selftest\":");
    match v.last_report {
        Some(rep) => append_maint_selftest_json_into(out, rep, None, false),
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

// ---------------------------------------------------------------------------
// 4. Config Backup Policy (`config_backup_policy.rs`)
// ---------------------------------------------------------------------------

/// Borrowed snapshot for streaming `GET /system/backup/policy` JSON.
#[derive(Clone, Copy, Debug)]
pub struct ConfigBackupStatusView<'a> {
    /// Whether desktop lock screen is engaged.
    pub screen_locked: bool,
    /// Whether user files remain preserved.
    pub preserve_files: bool,
    /// Whether saved guest memory remains preserved.
    pub preserve_saved_memory: bool,
    /// Whether guest snapshots remain preserved.
    pub preserve_snapshots: bool,
    /// Whether factory wipe occurred.
    pub factory_wiped: bool,
    /// Number of selftest runs recorded.
    pub selftest_runs: u64,
    /// Optional last selftest report.
    pub last_report: Option<&'a ConfigBackupSelftestReport>,
}

/// Appends [`ConfigBackupSelftestReport`] JSON (with optional `runs` and optional trailing `'\n'`)
/// without clearing `out`.
pub fn append_config_backup_selftest_json_into(
    out: &mut String,
    rep: &ConfigBackupSelftestReport,
    runs: Option<u64>,
    trailing_nl: bool,
) {
    ensure_spare(out, 160);
    out.push_str("{\"ok\":");
    push_bool(out, rep.ok);
    out.push_str(",\"codec_integrity_ok\":");
    push_bool(out, rep.codec_integrity_ok);
    out.push_str(",\"secret_guard_ok\":");
    push_bool(out, rep.secret_guard_ok);
    out.push_str(",\"atomic_rollback_ok\":");
    push_bool(out, rep.atomic_rollback_ok);
    out.push_str(",\"reset_guard_ok\":");
    push_bool(out, rep.reset_guard_ok);
    if let Some(r) = runs {
        out.push_str(",\"runs\":");
        push_u64_dec(out, r);
    }
    out.push('}');
    if trailing_nl {
        out.push('\n');
    }
}

/// Appends `GET /system/backup/policy` JSON directly into `out` without clearing existing bytes.
pub fn append_config_backup_status_json_into(out: &mut String, v: &ConfigBackupStatusView<'_>) {
    ensure_spare(out, 512);
    out.push_str("{\"ok\":true,\"codec_magic\":\"CRNBCK01\",\"codec_version\":");
    push_u64_dec(out, u64::from(CONFIG_BACKUP_VERSION));
    out.push_str(",\"domains\":");
    push_u64_dec(out, ConfigDomain::ALL.len() as u64);
    out.push_str(",\"max_section_bytes\":");
    push_u64_dec(out, MAX_SECTION_PAYLOAD_BYTES as u64);
    out.push_str(",\"max_bundle_bytes\":");
    push_u64_dec(out, MAX_BUNDLE_PAYLOAD_BYTES as u64);
    out.push_str(",\"max_challenge_ttl_secs\":");
    push_u64_dec(out, MAX_RESET_CHALLENGE_TTL_SECS);
    out.push_str(",\"screen_locked\":");
    push_bool(out, v.screen_locked);
    out.push_str(",\"user_data_preserved\":{\"files\":");
    push_bool(out, v.preserve_files);
    out.push_str(",\"saved_memory\":");
    push_bool(out, v.preserve_saved_memory);
    out.push_str(",\"snapshots\":");
    push_bool(out, v.preserve_snapshots);
    out.push_str(",\"factory_wiped\":");
    push_bool(out, v.factory_wiped);
    out.push_str("},\"selftest_runs\":");
    push_u64_dec(out, v.selftest_runs);
    out.push_str(",\"last_selftest\":");
    match v.last_report {
        Some(rep) => append_config_backup_selftest_json_into(out, rep, None, false),
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

// ---------------------------------------------------------------------------
// 5. NVMe Health Policy (`nvme_health_policy.rs`)
// ---------------------------------------------------------------------------

/// Appends [`NvmeHealthSelftestReport`] JSON (with optional `runs` and optional trailing `'\n'`)
/// without clearing `out`.
pub fn append_nvme_health_selftest_json_into(
    out: &mut String,
    rep: &NvmeHealthSelftestReport,
    runs: Option<u64>,
    trailing_nl: bool,
) {
    ensure_spare(out, 208);
    out.push_str("{\"ok\":");
    push_bool(out, rep.ok);
    out.push_str(",\"thermal_hysteresis_ok\":");
    push_bool(out, rep.thermal_hysteresis_ok);
    out.push_str(",\"media_spare_escalation_ok\":");
    push_bool(out, rep.media_spare_escalation_ok);
    out.push_str(",\"endurance_write_guard_ok\":");
    push_bool(out, rep.endurance_write_guard_ok);
    out.push_str(",\"codec_integrity_ok\":");
    push_bool(out, rep.codec_integrity_ok);
    out.push_str(",\"multi_drive_isolation_ok\":");
    push_bool(out, rep.multi_drive_isolation_ok);
    if let Some(r) = runs {
        out.push_str(",\"runs\":");
        push_u64_dec(out, r);
    }
    out.push('}');
    if trailing_nl {
        out.push('\n');
    }
}

/// Appends `GET /storage/nvme-health/policy` JSON directly into `out` without clearing existing
/// bytes.
pub fn append_nvme_health_status_json_into(
    out: &mut String,
    snap: &NvmeMonitorSnapshot,
    selftest_runs: u64,
    last_report: Option<&NvmeHealthSelftestReport>,
) {
    let policy = snap.policy;
    ensure_spare(out, 640);
    out.push_str("{\"ok\":true,\"codec_magic\":\"CRNNVM01\",\"max_nvme_drives\":");
    push_u64_dec(out, MAX_NVME_DRIVES as u64);
    out.push_str(",\"warn_temp_c\":");
    push_i64_dec(out, i64::from(policy.warn_temp_c));
    out.push_str(",\"critical_temp_c\":");
    push_i64_dec(out, i64::from(policy.critical_temp_c));
    out.push_str(",\"thermal_hysteresis_c\":");
    push_i64_dec(out, i64::from(policy.thermal_hysteresis_c));
    out.push_str(",\"warn_release_temp_c\":");
    push_i64_dec(out, i64::from(policy.warn_release_temp_c()));
    out.push_str(",\"wear_warn_pct\":");
    push_u64_dec(out, u64::from(policy.wear_warn_pct));
    out.push_str(",\"media_error_ro_threshold\":");
    push_u64_dec(out, u64::from(policy.media_error_ro_threshold));
    out.push_str(",\"max_sustained_write_mib_per_min\":");
    push_u64_dec(out, u64::from(policy.max_sustained_write_mib_per_min));
    out.push_str(",\"auto_disable_prewarm_on_degraded\":");
    push_bool(out, policy.auto_disable_prewarm_on_degraded);
    out.push_str(",\"tracked_drives\":");
    push_u64_dec(out, snap.tracked_drives as u64);
    out.push_str(",\"worst_tier\":\"");
    out.push_str(snap.worst_tier.as_str());
    out.push_str("\",\"selftest_runs\":");
    push_u64_dec(out, selftest_runs);
    out.push_str(",\"last_selftest\":");
    match last_report {
        Some(rep) => append_nvme_health_selftest_json_into(out, rep, None, false),
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

// ---------------------------------------------------------------------------
// 6. Media Session Policy (`media_session_policy.rs`)
// ---------------------------------------------------------------------------

/// Appends [`MediaSessionSelftestReport`] JSON (with optional `runs` and optional trailing `'\n'`)
/// without clearing `out`.
pub fn append_media_session_selftest_json_into(
    out: &mut String,
    rep: &MediaSessionSelftestReport,
    runs: Option<u64>,
    trailing_nl: bool,
) {
    ensure_spare(out, 176);
    out.push_str("{\"ok\":");
    push_bool(out, rep.ok);
    out.push_str(",\"mru_key_routing_ok\":");
    push_bool(out, rep.mru_key_routing_ok);
    out.push_str(",\"focus_arbiter_ok\":");
    push_bool(out, rep.focus_arbiter_ok);
    out.push_str(",\"hardware_guards_ok\":");
    push_bool(out, rep.hardware_guards_ok);
    out.push_str(",\"codec_ok\":");
    push_bool(out, rep.codec_ok);
    if let Some(r) = runs {
        out.push_str(",\"runs\":");
        push_u64_dec(out, r);
    }
    out.push('}');
    if trailing_nl {
        out.push('\n');
    }
}

/// Appends `GET /media/sessions/status` JSON directly into `out` without clearing existing bytes.
pub fn append_media_session_status_json_into(
    out: &mut String,
    snap: &MediaBrokerSnapshot,
    vr_attached: bool,
    selftest_runs: u64,
    last_report: Option<&MediaSessionSelftestReport>,
) {
    ensure_spare(out, 512);
    out.push_str("{\"ok\":true,\"screen_locked\":");
    push_bool(out, snap.screen_locked);
    out.push_str(",\"vr_attached\":");
    push_bool(out, vr_attached);
    out.push_str(",\"total_sessions\":");
    push_u64_dec(out, snap.total_sessions as u64);
    out.push_str(",\"active_sessions\":");
    push_u64_dec(out, snap.active_sessions as u64);
    out.push_str(",\"pause_on_output_unplug\":");
    push_bool(out, snap.policy.pause_on_output_unplug);
    out.push_str(",\"pause_on_lock\":");
    push_bool(out, snap.policy.pause_on_lock);
    out.push_str(",\"redact_metadata_on_lock\":");
    push_bool(out, snap.policy.redact_metadata_on_lock);
    out.push_str(",\"auto_resume_after_transient_call\":");
    push_bool(out, snap.policy.auto_resume_after_transient_call);
    out.push_str(",\"exclusive_media_focus\":");
    push_bool(out, snap.policy.exclusive_media_focus);
    out.push_str(",\"transient_duck_pct\":");
    push_u64_dec(out, u64::from(snap.policy.transient_duck_pct));
    out.push_str(",\"selftest_runs\":");
    push_u64_dec(out, selftest_runs);
    out.push_str(",\"last_selftest\":");
    match last_report {
        Some(rep) => append_media_session_selftest_json_into(out, rep, None, false),
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

// ---------------------------------------------------------------------------
// 7. Trash Retention Policy (`trash_retention_policy.rs`)
// ---------------------------------------------------------------------------

/// Appends [`TrashSelftestReport`] JSON (with optional `runs` and optional trailing `'\n'`) without
/// clearing `out`.
pub fn append_trash_selftest_json_into(
    out: &mut String,
    rep: &TrashSelftestReport,
    runs: Option<u64>,
    trailing_nl: bool,
) {
    ensure_spare(out, 160);
    out.push_str("{\"ok\":");
    push_bool(out, rep.ok);
    out.push_str(",\"system_shield_ok\":");
    push_bool(out, rep.system_shield_ok);
    out.push_str(",\"collision_restore_ok\":");
    push_bool(out, rep.collision_restore_ok);
    out.push_str(",\"isolation_and_locks_ok\":");
    push_bool(out, rep.isolation_and_locks_ok);
    out.push_str(",\"retention_and_codec_ok\":");
    push_bool(out, rep.retention_and_codec_ok);
    if let Some(r) = runs {
        out.push_str(",\"runs\":");
        push_u64_dec(out, r);
    }
    out.push('}');
    if trailing_nl {
        out.push('\n');
    }
}

/// Appends `GET /storage/trash/policy` JSON directly into `out` without clearing existing bytes.
pub fn append_trash_status_json_into(
    out: &mut String,
    policy: &TrashPolicyConfig,
    lock_screen_active: bool,
    selftest_runs: u64,
    last_report: Option<&TrashSelftestReport>,
) {
    ensure_spare(out, 512);
    out.push_str("{\"ok\":true,\"codec_magic\":\"CRNTRH01\",\"trash_enabled\":");
    push_bool(out, policy.trash_enabled);
    out.push_str(",\"retention_days\":");
    push_u64_dec(out, u64::from(policy.retention_days));
    out.push_str(",\"max_retention_days\":");
    push_u64_dec(out, u64::from(MAX_RETENTION_DAYS));
    out.push_str(",\"max_trash_mib_per_volume\":");
    push_u64_dec(out, u64::from(policy.max_trash_mib_per_volume));
    out.push_str(",\"max_allowed_trash_mib\":");
    push_u64_dec(out, u64::from(MAX_TRASH_MIB_PER_VOLUME));
    out.push_str(",\"auto_prune_on_quota\":");
    push_bool(out, policy.auto_prune_on_quota);
    out.push_str(",\"require_confirm_empty\":");
    push_bool(out, policy.require_confirm_empty);
    out.push_str(",\"block_empty_while_locked\":");
    push_bool(out, policy.block_empty_while_locked);
    out.push_str(",\"lock_screen_active\":");
    push_bool(out, lock_screen_active);
    out.push_str(",\"selftest_runs\":");
    push_u64_dec(out, selftest_runs);
    out.push_str(",\"last_selftest\":");
    match last_report {
        Some(rep) => append_trash_selftest_json_into(out, rep, None, false),
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}
