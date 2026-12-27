#![forbid(unsafe_code)]
//! Pure-safe, zero-allocation hot-path JSON streamers, formatters, decoders, and policy/device
//! helpers shared across the 14 Stream 248 `cranos-kernel` tail modules (`fields`, `ps2`,
//! `svm::linux_base`, `block`, `kept_cards`, `notification_dnd_policy`, `program_icons`,
//! `brightness`, `card_test`, `net::usb`, `applications`, `print_spool_policy`,
//! `vr_stream_policy`, and `controller_input_policy`).

use alloc::string::String;

use crate::brightness::{Answer, LOWEST, PAUSE_NS};
use crate::controller_input_policy::{
    AppControlProfile, CONTROLLER_POLICY_WIRE_BYTES, ControllerInputSelftestReport,
    HapticsSafetyConfig, StickCalibration,
};
use crate::keyboard::{Ps2Light, ps2_usage};
use crate::linux_base::{self, BootIdentity};
use crate::notification_dnd_policy::{
    DND_POLICY_WIRE_BYTES, NotificationDndEngine, NotificationDndSelftestReport,
};
use crate::openai_sse::{
    push_i32_dec, push_json_escape_loose, push_json_escape_strict, push_u64_dec,
};
use crate::print_spool_policy::{
    MAX_SPOOL_JOBS, PRINT_POLICY_VERSION, PrintSpoolPolicyConfig, PrintSpoolSelftestReport,
};
use crate::text_edit::{EditKey, History, Reply, Rules, TextEdit};
use crate::usb_ncm::UsbNetStats;
use crate::vm_snapshot::{SnapshotCookie, SnapshotImage, SnapshotManifest};
use crate::vr_stream_policy::{
    AdaptiveStreamState, POLICY_WIRE_BYTES, TARGET_120HZ_MTP_US, VrRecommendedProfile,
    VrStreamPolicySelftestReport,
};

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

#[inline]
fn push_bool(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

#[inline]
fn push_json_str_strict(out: &mut String, s: &str) {
    out.push('"');
    push_json_escape_strict(out, s);
    out.push('"');
}

#[inline]
fn push_opt_json_str_strict(out: &mut String, v: Option<&str>) {
    match v {
        Some(s) => push_json_str_strict(out, s),
        None => out.push_str("null"),
    }
}

#[inline]
fn push_hex_u16_fixed4(out: &mut String, v: u16) {
    let bytes = [
        HEX_LOWER[((v >> 12) & 0x0F) as usize],
        HEX_LOWER[((v >> 8) & 0x0F) as usize],
        HEX_LOWER[((v >> 4) & 0x0F) as usize],
        HEX_LOWER[(v & 0x0F) as usize],
    ];
    if let Ok(s) = core::str::from_utf8(&bytes) {
        out.push_str(s);
    }
}

// ============================================================================
// 1. notification_dnd_policy JSON streamers (alphabetical serde_json parity)
// ============================================================================

fn write_dnd_selftest_obj(out: &mut String, report: &NotificationDndSelftestReport) {
    out.push_str("{\"passed\":");
    push_bool(out, report.passed);
    out.push_str(",\"persistence_passed\":");
    push_bool(out, report.persistence_passed);
    out.push_str(",\"privacy_guard_passed\":");
    push_bool(out, report.privacy_guard_passed);
    out.push_str(",\"redaction_passed\":");
    push_bool(out, report.redaction_passed);
    out.push_str(",\"spam_coalesce_passed\":");
    push_bool(out, report.spam_coalesce_passed);
    out.push_str(",\"spoof_guard_passed\":");
    push_bool(out, report.spoof_guard_passed);
    out.push_str(",\"vr_fullscreen_suppression_passed\":");
    push_bool(out, report.vr_fullscreen_suppression_passed);
    out.push('}');
}

/// Streams `/desktop/dnd/policy` JSON (matching `serde_json` key ordering) + newline directly
/// into `out` with zero temporary heap trees or muted-list clones.
pub fn write_dnd_policy_json(
    out: &mut String,
    eng: &NotificationDndEngine,
    selftest_runs: u64,
    last_selftest: Option<&NotificationDndSelftestReport>,
) {
    let ctx = eng.context();
    let mode = eng.effective_mode();
    let priv_snap = eng.privacy().snapshot();
    let inbox = eng.inbox_summary();
    let quota = eng.quota_config();
    let muted_count = eng.muted_sender_hashes().len();

    out.reserve(1024);
    out.push_str("{\"context\":{\"auto_dnd_on_vr_or_fullscreen\":");
    push_bool(out, ctx.auto_dnd_on_vr_or_fullscreen);
    out.push_str(",\"fullscreen_direct_scanout\":");
    push_bool(out, ctx.fullscreen_direct_scanout);
    out.push_str(",\"lock_screen_active\":");
    push_bool(out, ctx.lock_screen_active);
    out.push_str(",\"manual_mode\":");
    push_json_str_strict(out, ctx.manual_mode.as_str());
    out.push_str(",\"quiet_hours\":{\"enabled\":");
    push_bool(out, ctx.quiet_hours.enabled);
    out.push_str(",\"end_minute_of_day\":");
    push_u64_dec(out, u64::from(ctx.quiet_hours.end_minute_of_day));
    out.push_str(",\"start_minute_of_day\":");
    push_u64_dec(out, u64::from(ctx.quiet_hours.start_minute_of_day));
    out.push_str("},\"redact_during_vr_mirror\":");
    push_bool(out, ctx.redact_during_vr_mirror);
    out.push_str(",\"redact_on_lock_screen\":");
    push_bool(out, ctx.redact_on_lock_screen);
    out.push_str(",\"redact_on_presentation\":");
    push_bool(out, ctx.redact_on_presentation);
    out.push_str(",\"screen_sharing_active\":");
    push_bool(out, ctx.screen_sharing_active);
    out.push_str(",\"vr_streaming_active\":");
    push_bool(out, ctx.vr_streaming_active);
    out.push_str("},\"counters\":{\"critical_hardware_delivered\":");
    push_u64_dec(out, eng.critical_hardware_delivered());
    out.push_str(",\"dropped_rate_limited\":");
    push_u64_dec(out, eng.dropped_rate_limited());
    out.push_str(",\"queued_silently\":");
    push_u64_dec(out, eng.queued_silently());
    out.push_str(",\"redacted_banners\":");
    push_u64_dec(out, eng.redacted_banners());
    out.push_str(",\"shown_banners\":");
    push_u64_dec(out, eng.shown_banners());
    out.push_str(",\"spoof_attempts_blocked\":");
    push_u64_dec(out, eng.spoof_attempts_blocked());
    out.push_str(",\"suppressed_muted\":");
    push_u64_dec(out, eng.suppressed_muted());
    out.push_str(",\"total_evaluated\":");
    push_u64_dec(out, eng.total_evaluated());
    out.push_str("},\"effective_mode\":");
    push_json_str_strict(out, mode.as_str());
    out.push_str(",\"inbox\":{\"coalesced_updates\":");
    push_u64_dec(out, inbox.coalesced_updates);
    out.push_str(",\"count\":");
    push_u64_dec(out, inbox.count as u64);
    out.push_str(",\"evicted_oldest\":");
    push_u64_dec(out, inbox.evicted_oldest);
    out.push_str("},\"last_selftest\":");
    match last_selftest {
        Some(r) => write_dnd_selftest_obj(out, r),
        None => out.push_str("null"),
    }
    out.push_str(",\"muted_count\":");
    push_u64_dec(out, muted_count as u64);
    out.push_str(",\"ok\":true,\"policy_wire_bytes\":");
    push_u64_dec(out, DND_POLICY_WIRE_BYTES as u64);
    out.push_str(",\"privacy\":{\"active_lease_count\":");
    push_u64_dec(out, u64::from(priv_snap.active_lease_count));
    out.push_str(",\"camera_active\":");
    push_bool(out, priv_snap.camera_active);
    out.push_str(",\"microphone_active\":");
    push_bool(out, priv_snap.microphone_active);
    out.push_str(",\"remote_vnc_active\":");
    push_bool(out, priv_snap.remote_vnc_active);
    out.push_str(",\"screen_capture_active\":");
    push_bool(out, priv_snap.screen_capture_active);
    out.push_str(",\"unauthorized_clear_attempts\":");
    push_u64_dec(out, priv_snap.unauthorized_clear_attempts);
    out.push_str(",\"vr_mirror_active\":");
    push_bool(out, priv_snap.vr_mirror_active);
    out.push_str("},\"quota\":{\"burst_tokens\":");
    push_u64_dec(out, u64::from(quota.burst_tokens));
    out.push_str(",\"refill_interval_us\":");
    push_u64_dec(out, quota.refill_interval_us);
    out.push_str("},\"selftest_runs\":");
    push_u64_dec(out, selftest_runs);
    out.push_str("}\n");
}

/// Streams `/desktop/dnd/selftest` JSON + newline directly into `out`.
pub fn write_dnd_selftest_json(out: &mut String, report: &NotificationDndSelftestReport) {
    out.reserve(256);
    out.push_str("{\"ok\":");
    push_bool(out, report.passed);
    out.push_str(",\"report\":");
    write_dnd_selftest_obj(out, report);
    out.push_str("}\n");
}

// ============================================================================
// 2. print_spool_policy JSON streamers
// ============================================================================

/// Borrowed snapshot of kernel print-spool runtime state for zero-alloc JSON streaming.
#[derive(Clone, Copy, Debug)]
pub struct PrintSpoolKernelView<'a> {
    /// Total queries answered since boot.
    pub queries: u64,
    /// Active `CRNPRN01` policy settings.
    pub policy: &'a PrintSpoolPolicyConfig,
    /// Current desktop lock-screen state.
    pub lock_screen_active: bool,
    /// Current Airgap network state.
    pub airgap_enabled: bool,
    /// Last recorded self-test report, if run.
    pub last_selftest: Option<&'a PrintSpoolSelftestReport>,
}

fn write_print_selftest_obj(out: &mut String, r: &PrintSpoolSelftestReport) {
    out.push_str("{\"airgap_lan_block_verified\":");
    push_bool(out, r.airgap_lan_block_verified);
    out.push_str(",\"codec_crc_verified\":");
    push_bool(out, r.codec_crc_verified);
    out.push_str(",\"detail\":");
    push_json_str_strict(out, &r.detail);
    out.push_str(",\"passed\":");
    push_bool(out, r.passed);
    out.push_str(",\"physical_confirm_and_isolation_verified\":");
    push_bool(out, r.physical_confirm_and_isolation_verified);
    out.push_str(",\"quota_and_payload_guard_verified\":");
    push_bool(out, r.quota_and_payload_guard_verified);
    out.push_str(",\"title_sanitize_and_lock_redact_verified\":");
    push_bool(out, r.title_sanitize_and_lock_redact_verified);
    out.push('}');
}

/// Streams `/desktop/print/policy` JSON (matching `serde_json` key ordering) + newline directly
/// into `out` with zero temporary heap trees.
pub fn write_print_spool_policy_json(out: &mut String, v: &PrintSpoolKernelView<'_>) {
    let cfg = v.policy;
    out.reserve(960 + v.last_selftest.map_or(0, |r| r.detail.len()));
    out.push_str("{\"codec\":{\"generation\":");
    push_u64_dec(out, cfg.generation);
    out.push_str(",\"magic\":\"CRNPRN01\",\"version\":");
    push_u64_dec(out, u64::from(PRINT_POLICY_VERSION));
    out.push_str("},\"last_selftest\":");
    match v.last_selftest {
        Some(r) => write_print_selftest_obj(out, r),
        None => out.push_str("null"),
    }
    out.push_str(",\"live_environment\":{\"airgap_enabled\":");
    push_bool(out, v.airgap_enabled);
    out.push_str(",\"job_titles_redacted\":");
    push_bool(out, v.lock_screen_active && cfg.redact_titles_on_lock);
    out.push_str(",\"lan_ipp_blocked\":");
    push_bool(out, v.airgap_enabled && cfg.block_lan_on_airgap);
    out.push_str(",\"lock_screen_active\":");
    push_bool(out, v.lock_screen_active);
    out.push_str(",\"physical_dispatch_paused\":");
    push_bool(out, v.lock_screen_active);
    out.push_str("},\"ok\":true,\"policy\":{\"block_lan_on_airgap\":");
    push_bool(out, cfg.block_lan_on_airgap);
    out.push_str(",\"default_target_id\":");
    push_u64_dec(out, u64::from(cfg.default_target_id));
    out.push_str(",\"max_copies\":");
    push_u64_dec(out, u64::from(cfg.max_copies));
    out.push_str(",\"max_jobs_per_submitter\":");
    push_u64_dec(out, cfg.max_jobs_per_submitter as u64);
    out.push_str(",\"max_pages_per_job\":");
    push_u64_dec(out, u64::from(cfg.max_pages_per_job));
    out.push_str(",\"max_payload_kib\":");
    push_u64_dec(out, u64::from(cfg.max_payload_kib));
    out.push_str(",\"redact_titles_on_lock\":");
    push_bool(out, cfg.redact_titles_on_lock);
    out.push_str(",\"require_confirm_for_physical_print\":");
    push_bool(out, cfg.require_confirm_for_physical_print);
    out.push_str(",\"spool_ring_capacity\":");
    push_u64_dec(out, MAX_SPOOL_JOBS as u64);
    out.push_str(
        "},\"portal_guards\":{\"container_physical_confirm_mandatory\":true,\"cross_container_job_isolation\":true,\"executable_magic_blocked\":true,\"offline_pdf_export_available\":true},\"queries\":",
    );
    push_u64_dec(out, v.queries);
    out.push_str("}\n");
}

/// Streams `PrintSpoolSelftestReport::to_json()` + trailing newline directly into `out` with zero
/// intermediate `detail_escaped` or `format!` allocations.
pub fn write_print_spool_selftest_json(out: &mut String, r: &PrintSpoolSelftestReport) {
    out.reserve(256 + r.detail.len());
    out.push_str("{\"ok\":");
    push_bool(out, r.passed);
    out.push_str(",\"passed\":");
    push_bool(out, r.passed);
    out.push_str(",\"airgap_lan_block_verified\":");
    push_bool(out, r.airgap_lan_block_verified);
    out.push_str(",\"physical_confirm_and_isolation_verified\":");
    push_bool(out, r.physical_confirm_and_isolation_verified);
    out.push_str(",\"quota_and_payload_guard_verified\":");
    push_bool(out, r.quota_and_payload_guard_verified);
    out.push_str(",\"title_sanitize_and_lock_redact_verified\":");
    push_bool(out, r.title_sanitize_and_lock_redact_verified);
    out.push_str(",\"codec_crc_verified\":");
    push_bool(out, r.codec_crc_verified);
    out.push_str(",\"detail\":\"");
    let bytes = r.detail.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let rep = match bytes[i] {
            b'\\' => Some("\\\\"),
            b'"' => Some("\\\""),
            b'\n' => Some("\\n"),
            _ => None,
        };
        if let Some(esc) = rep {
            if start < i {
                out.push_str(&r.detail[start..i]);
            }
            out.push_str(esc);
            start = i + 1;
        }
        i += 1;
    }
    if start < bytes.len() {
        out.push_str(&r.detail[start..]);
    }
    out.push_str("\"}\n");
}

// ============================================================================
// 3. vr_stream_policy JSON streamers
// ============================================================================

/// Borrowed snapshot of kernel CranVR stream-policy state for zero-alloc JSON streaming.
#[derive(Clone, Copy, Debug)]
pub struct VrStreamPolicyView<'a> {
    /// Active transport label (`None` when disconnected).
    pub active_transport: Option<&'a str>,
    /// Owner-preferred transport label (`None` for auto).
    pub user_preferred: Option<&'a str>,
    /// Cumulative transport failover count.
    pub failover_count: u64,
    /// Active recommended profile.
    pub profile: &'a VrRecommendedProfile,
    /// Adaptive bitrate / MTP telemetry snapshot.
    pub adaptive: &'a AdaptiveStreamState,
    /// Playspace mode label (`"standing"` / `"seated"`).
    pub calibration_mode: &'a str,
    /// Current calibrated eye height in mm.
    pub eye_height_mm: u16,
    /// Current floor Y offset in mm.
    pub floor_y_mm: i32,
    /// Last valid standing eye height in mm.
    pub last_valid_standing_mm: u16,
    /// Last valid seated eye height in mm.
    pub last_valid_seated_mm: u16,
    /// Cumulative playspace floor-collapse guard trigger count.
    pub guard_triggers: u64,
    /// Most recent calibration guard warning, if any.
    pub last_warning: Option<&'a str>,
    /// Last self-test report, if executed.
    pub last_selftest: Option<&'a VrStreamPolicySelftestReport>,
}

fn write_vr_selftest_obj(out: &mut String, r: &VrStreamPolicySelftestReport) {
    out.push_str("{\"adaptive_120hz_passed\":");
    push_bool(out, r.adaptive_120hz_passed);
    out.push_str(",\"auto_tuner_passed\":");
    push_bool(out, r.auto_tuner_passed);
    out.push_str(",\"calibration_guard_passed\":");
    push_bool(out, r.calibration_guard_passed);
    out.push_str(",\"failover_passed\":");
    push_bool(out, r.failover_passed);
    out.push_str(",\"p99_mtp_us\":");
    push_u64_dec(out, r.p99_mtp_us);
    out.push_str(",\"passed\":");
    push_bool(out, r.passed);
    out.push_str(",\"persistence_passed\":");
    push_bool(out, r.persistence_passed);
    out.push('}');
}

/// Streams `/vr/stream/policy` JSON (matching `serde_json` key ordering) + newline directly into
/// `out` with zero temporary heap allocations.
pub fn write_vr_stream_policy_json(out: &mut String, v: &VrStreamPolicyView<'_>) {
    let ad = v.adaptive;
    let p = v.profile;
    out.reserve(1024 + v.last_warning.map_or(0, str::len));
    out.push_str("{\"adaptive\":{\"asw_transitions\":");
    push_u64_dec(out, ad.asw_transitions);
    out.push_str(",\"backoffs\":");
    push_u64_dec(out, ad.backoffs);
    out.push_str(",\"bitrate_kbps\":");
    push_u64_dec(out, u64::from(ad.bitrate_kbps));
    out.push_str(",\"max_mtp_us\":");
    push_u64_dec(out, ad.max_mtp_us);
    out.push_str(",\"mtp_budget_passed\":");
    push_bool(out, ad.mtp_budget_passed);
    out.push_str(",\"mtp_budget_target_us\":");
    push_u64_dec(out, TARGET_120HZ_MTP_US);
    out.push_str(",\"p50_mtp_us\":");
    push_u64_dec(out, ad.p50_mtp_us);
    out.push_str(",\"p95_mtp_us\":");
    push_u64_dec(out, ad.p95_mtp_us);
    out.push_str(",\"p99_mtp_us\":");
    push_u64_dec(out, ad.p99_mtp_us);
    out.push_str(",\"recoveries\":");
    push_u64_dec(out, ad.recoveries);
    out.push_str(",\"reprojection\":");
    push_json_str_strict(out, ad.reprojection.as_str());
    out.push_str(",\"sample_count\":");
    push_u64_dec(out, ad.sample_count as u64);
    out.push_str("},\"calibration\":{\"eye_height_mm\":");
    push_u64_dec(out, u64::from(v.eye_height_mm));
    out.push_str(",\"floor_y_mm\":");
    push_i32_dec(out, v.floor_y_mm);
    out.push_str(",\"guard_triggers\":");
    push_u64_dec(out, v.guard_triggers);
    out.push_str(",\"last_valid_seated_mm\":");
    push_u64_dec(out, u64::from(v.last_valid_seated_mm));
    out.push_str(",\"last_valid_standing_mm\":");
    push_u64_dec(out, u64::from(v.last_valid_standing_mm));
    out.push_str(",\"last_warning\":");
    push_opt_json_str_strict(out, v.last_warning);
    out.push_str(",\"mode\":");
    push_json_str_strict(out, v.calibration_mode);
    out.push_str("},\"last_selftest\":");
    match v.last_selftest {
        Some(r) => write_vr_selftest_obj(out, r),
        None => out.push_str("null"),
    }
    out.push_str(",\"ok\":true,\"policy_wire_bytes\":");
    push_u64_dec(out, POLICY_WIRE_BYTES as u64);
    out.push_str(",\"recommended_profile\":{\"codec\":");
    push_json_str_strict(out, p.codec.as_str());
    out.push_str(",\"refresh_hz\":");
    push_u64_dec(out, u64::from(p.refresh_hz));
    out.push_str(",\"resolution_scale_pct\":");
    push_u64_dec(out, u64::from(p.resolution_scale_pct));
    out.push_str(",\"safety_margin_pct\":");
    push_u64_dec(out, u64::from(p.safety_margin_pct));
    out.push_str(",\"sliced_encoding\":");
    push_bool(out, p.sliced_encoding);
    out.push_str(",\"target_bitrate_kbps\":");
    push_u64_dec(out, u64::from(p.target_bitrate_kbps));
    out.push_str("},\"transport\":{\"active\":");
    push_opt_json_str_strict(out, v.active_transport);
    out.push_str(",\"failover_count\":");
    push_u64_dec(out, v.failover_count);
    out.push_str(",\"user_preferred\":");
    push_opt_json_str_strict(out, v.user_preferred);
    out.push_str("}}\n");
}

/// Streams `/vr/stream/selftest` JSON + newline directly into `out`.
pub fn write_vr_stream_selftest_json(out: &mut String, report: &VrStreamPolicySelftestReport) {
    out.reserve(256);
    out.push_str("{\"ok\":");
    push_bool(out, report.passed);
    out.push_str(",\"report\":");
    write_vr_selftest_obj(out, report);
    out.push_str("}\n");
}

// ============================================================================
// 4. controller_input_policy JSON streamers
// ============================================================================

/// Borrowed snapshot of kernel controller-input policy state for zero-alloc JSON streaming.
#[derive(Clone, Copy, Debug)]
pub struct ControllerPolicyView<'a> {
    /// Active stick calibration.
    pub stick: &'a StickCalibration,
    /// VR dominant pointer hand label.
    pub hand_preference: &'a str,
    /// VR pointer anti-flap dwell in milliseconds.
    pub handoff_dwell_ms: u16,
    /// Haptics safety bounds.
    pub haptics: &'a HapticsSafetyConfig,
    /// Copied per-app profile slots.
    pub app_profiles: &'a [Option<AppControlProfile>],
    /// Registered controller slots currently connected.
    pub registered_controllers: usize,
    /// Cumulative controller frames processed.
    pub frames_processed: u64,
    /// Cumulative stuck buttons safely flushed.
    pub stuck_buttons_flushed: u64,
    /// Cumulative emergency haptics stops triggered.
    pub emergency_haptics_stops: u64,
    /// Total self-test runs.
    pub selftest_runs: u64,
    /// Last recorded self-test report, if any.
    pub last_selftest: Option<&'a ControllerInputSelftestReport>,
}

fn write_controller_selftest_obj(out: &mut String, r: &ControllerInputSelftestReport) {
    out.push_str("{\"deadzone_curves_passed\":");
    push_bool(out, r.deadzone_curves_passed);
    out.push_str(",\"haptics_safety_passed\":");
    push_bool(out, r.haptics_safety_passed);
    out.push_str(",\"passed\":");
    push_bool(out, r.passed);
    out.push_str(",\"persistence_passed\":");
    push_bool(out, r.persistence_passed);
    out.push_str(",\"remap_no_stuck_passed\":");
    push_bool(out, r.remap_no_stuck_passed);
    out.push_str(",\"vr_pointer_passed\":");
    push_bool(out, r.vr_pointer_passed);
    out.push('}');
}

/// Streams `/input/controllers/policy` JSON (matching `serde_json` key ordering) + newline directly
/// into `out` with zero `app_ids` `Vec` allocation or `serde_json::Value` heap tree.
pub fn write_controller_policy_json(out: &mut String, v: &ControllerPolicyView<'_>) {
    let s = v.stick;
    let h = v.haptics;
    out.reserve(960 + v.app_profiles.len().saturating_mul(12));
    out.push_str("{\"app_profile_ids\":[");
    let mut first = true;
    for prof in v.app_profiles.iter().flatten() {
        if !first {
            out.push(',');
        }
        first = false;
        push_u64_dec(out, u64::from(prof.app_id.0));
    }
    out.push_str("],\"haptics_safety\":{\"duty_window_ms\":");
    push_u64_dec(out, u64::from(h.duty_window_ms));
    out.push_str(",\"enabled\":");
    push_bool(out, h.enabled);
    out.push_str(",\"low_battery_threshold_pct\":");
    push_u64_dec(out, u64::from(h.low_battery_threshold_pct));
    out.push_str(",\"max_active_ms_per_window\":");
    push_u64_dec(out, u64::from(h.max_active_ms_per_window));
    out.push_str(",\"max_intensity_permille\":");
    push_u64_dec(out, u64::from(h.max_intensity_permille));
    out.push_str(",\"max_pulse_ms\":");
    push_u64_dec(out, u64::from(h.max_pulse_ms));
    out.push_str("},\"last_selftest\":");
    match v.last_selftest {
        Some(r) => write_controller_selftest_obj(out, r),
        None => out.push_str("null"),
    }
    out.push_str(",\"ok\":true,\"policy_wire_bytes\":");
    push_u64_dec(out, CONTROLLER_POLICY_WIRE_BYTES as u64);
    out.push_str(",\"selftest_runs\":");
    push_u64_dec(out, v.selftest_runs);
    out.push_str(",\"stick_calibration\":{\"axial_clamp_permille\":");
    push_u64_dec(out, u64::from(s.axial_clamp_permille));
    out.push_str(",\"center_bias_x\":");
    push_i32_dec(out, i32::from(s.center_bias_x));
    out.push_str(",\"center_bias_y\":");
    push_i32_dec(out, i32::from(s.center_bias_y));
    out.push_str(",\"curve\":");
    push_json_str_strict(out, s.curve.as_str());
    out.push_str(",\"inner_deadzone_permille\":");
    push_u64_dec(out, u64::from(s.inner_deadzone_permille));
    out.push_str(",\"outer_saturation_permille\":");
    push_u64_dec(out, u64::from(s.outer_saturation_permille));
    out.push_str("},\"telemetry\":{\"emergency_haptics_stops\":");
    push_u64_dec(out, v.emergency_haptics_stops);
    out.push_str(",\"frames_processed\":");
    push_u64_dec(out, v.frames_processed);
    out.push_str(",\"registered_controllers\":");
    push_u64_dec(out, v.registered_controllers as u64);
    out.push_str(",\"stuck_buttons_flushed\":");
    push_u64_dec(out, v.stuck_buttons_flushed);
    out.push_str("},\"vr_pointer\":{\"hand_preference\":");
    push_json_str_strict(out, v.hand_preference);
    out.push_str(",\"handoff_dwell_ms\":");
    push_u64_dec(out, u64::from(v.handoff_dwell_ms));
    out.push_str("}}\n");
}

/// Streams `/input/controllers/selftest` JSON + newline directly into `out`.
pub fn write_controller_selftest_json(out: &mut String, report: &ControllerInputSelftestReport) {
    out.reserve(256);
    out.push_str("{\"ok\":");
    push_bool(out, report.passed);
    out.push_str(",\"report\":");
    write_controller_selftest_obj(out, report);
    out.push_str("}\n");
}

// ============================================================================
// 5. net::usb CDC-NCM bridge status JSON streamer
// ============================================================================

/// Streams `net::usb::status_json` JSON directly into `out`.
pub fn write_usb_net_status_json(out: &mut String, s: &UsbNetStats) {
    out.reserve(256);
    out.push_str("{\"link_up\":");
    push_bool(out, s.link_up);
    out.push_str(",\"vendor\":\"");
    push_hex_u16_fixed4(out, s.vendor);
    out.push_str("\",\"product\":\"");
    push_hex_u16_fixed4(out, s.product);
    out.push_str("\",\"mac\":\"");
    let mut mac_buf = [0u8; 17];
    for (i, &b) in s.mac.iter().enumerate() {
        let base = i * 3;
        mac_buf[base] = HEX_LOWER[(b >> 4) as usize];
        mac_buf[base + 1] = HEX_LOWER[(b & 0x0F) as usize];
        if i < 5 {
            mac_buf[base + 2] = b':';
        }
    }
    if let Ok(mac_str) = core::str::from_utf8(&mac_buf) {
        out.push_str(mac_str);
    }
    out.push_str("\",\"leased\":");
    push_bool(out, s.leased);
    out.push_str(",\"rx_frames\":");
    push_u64_dec(out, s.rx_frames);
    out.push_str(",\"tx_frames\":");
    push_u64_dec(out, s.tx_frames);
    out.push_str(",\"rx_dropped\":");
    push_u64_dec(out, s.rx_dropped);
    out.push_str(",\"tx_dropped\":");
    push_u64_dec(out, s.tx_dropped);
    out.push_str(",\"tx_queue_drops\":");
    push_u64_dec(out, s.tx_queue_drops);
    out.push_str(",\"tx_peak_queued\":");
    push_u64_dec(out, s.tx_peak_queued as u64);
    out.push_str(",\"rx_errors\":");
    push_u64_dec(out, s.rx_errors);
    out.push('}');
}

// ============================================================================
// 6. applications Entry / list JSON streamers
// ============================================================================

/// Borrowed view of one application catalog/task entry matching `applications::Entry::json`.
#[derive(Clone, Copy, Debug)]
pub struct AppEntryJsonView<'a> {
    /// Boot-local application handle.
    pub handle: u64,
    /// Active run identifier (`0` when stopped).
    pub run: u64,
    /// Active surface identifier (`0` when headless).
    pub surface: u64,
    /// Display name.
    pub name: &'a str,
    /// Application provider kind label.
    pub kind: &'a str,
    /// True when pinned to the dock.
    pub pinned: bool,
    /// Exposed action control names.
    pub controls: &'a [String],
}

/// Streams a single application entry JSON object directly into `out` (zero intermediate
/// `Vec<String>` or per-control `format!` allocations), matching `tools::json_escape` parity.
pub fn write_app_entry_json(out: &mut String, entry: &AppEntryJsonView<'_>) {
    let controls_est = entry.controls.iter().map(|c| c.len() + 4).sum::<usize>();
    out.reserve(96 + entry.name.len() + entry.kind.len() + controls_est);
    out.push_str("{\"handle\":");
    push_u64_dec(out, entry.handle);
    out.push_str(",\"run\":");
    push_u64_dec(out, entry.run);
    out.push_str(",\"surface\":");
    push_u64_dec(out, entry.surface);
    out.push_str(",\"name\":\"");
    push_json_escape_loose(out, entry.name);
    out.push_str("\",\"kind\":\"");
    out.push_str(entry.kind);
    out.push_str("\",\"pinned\":");
    push_bool(out, entry.pinned);
    out.push_str(",\"controls\":[");
    for (i, ctrl) in entry.controls.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        out.push('"');
        push_json_escape_loose(out, ctrl);
        out.push('"');
    }
    out.push_str("]}");
}

/// Streams `[entry0,entry1,...]` JSON array directly into `out` in one contiguous allocation.
pub fn write_app_entries_list_json<'a>(
    out: &mut String,
    entries: impl Iterator<Item = AppEntryJsonView<'a>>,
) {
    let (hint, _) = entries.size_hint();
    out.reserve(2 + hint.saturating_mul(128));
    out.push('[');
    let mut first = true;
    for entry in entries {
        if !first {
            out.push(',');
        }
        first = false;
        write_app_entry_json(out, &entry);
    }
    out.push(']');
}

/// Formats `"missing {key}"` into `out` without `format!` overhead.
#[inline]
pub fn write_missing_key_error_into(key: &str, out: &mut String) {
    const PREFIX: &str = "missing ";
    out.clear();
    out.reserve(PREFIX.len() + key.len());
    out.push_str(PREFIX);
    out.push_str(key);
}

// ============================================================================
// 7. kept_cards notice formatting & wake answer parser
// ============================================================================

/// Streams the kept-card user explanation directly into `out` when `names` is non-empty, returning
/// `true`. Leaves `out` untouched and returns `false` when `names` yields no items.
pub fn write_kept_cards_text_into<'a>(
    mut names: impl Iterator<Item = &'a str>,
    out: &mut String,
) -> bool {
    const PREFIX: &str = "Closed programs keep the graphics card: ";
    const SUFFIX: &str = ". End them in Settings, Containers & Storage.";
    let Some(first) = names.next() else {
        return false;
    };
    let (hint, _) = names.size_hint();
    out.clear();
    out.reserve(PREFIX.len() + first.len() + SUFFIX.len() + 32 + hint.saturating_mul(16));
    out.push_str(PREFIX);
    out.push_str(first);
    for name in names {
        out.push_str(", ");
        out.push_str(name);
    }
    out.push_str(SUFFIX);
    true
}

/// Extracts the `surface_id=<u64>` token returned by `tools::wake_guest`, preserving exact
/// `split("surface_id=").nth(1)?.parse().ok()` semantics.
#[inline]
pub fn parse_wake_surface_id(answer: &str) -> Option<u64> {
    answer.split("surface_id=").nth(1)?.parse().ok()
}

// ============================================================================
// 8. program_icons filename/name formatting & O(log N) key lookup
// ============================================================================

/// Formats `"{program}.icon"` into `out` without `format!`.
#[inline]
pub fn write_icon_filename_into(program: &str, out: &mut String) {
    out.clear();
    out.reserve(program.len() + 5);
    out.push_str(program);
    out.push_str(".icon");
}

/// Appends `"{image}/{program}"` directly onto `out` without clearing.
#[inline]
pub fn append_program_icon_name_into(image: &str, program: &str, out: &mut String) {
    out.reserve(image.len() + 1 + program.len());
    out.push_str(image);
    out.push('/');
    out.push_str(program);
}

/// Formats `"{image}/{program}"` into `out`.
#[inline]
pub fn write_program_icon_name_into(image: &str, program: &str, out: &mut String) {
    out.clear();
    append_program_icon_name_into(image, program, out);
}

/// Checks membership in a sorted `Key` slice via `binary_search` (`O(log K)`).
#[inline]
pub fn sorted_keys_contains(sorted_keys: &[(String, String)], key: &(String, String)) -> bool {
    sorted_keys.binary_search(key).is_ok()
}

// ============================================================================
// 9. block disk routing, name formatting, and LBA bounds checks
// ============================================================================

/// Concrete block storage driver backend backing a global disk index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockBackendKind {
    /// NVMe PCIe namespace (`0..n_nvme`).
    Nvme,
    /// SATA AHCI drive (`n_nvme..n_nvme + n_sata`).
    Sata,
    /// xHCI USB mass-storage device (`n_nvme + n_sata..`).
    Usb,
}

/// Maps a global `disk_idx` across NVMe, SATA, and USB counts to `(backend, local_unit_idx)`.
#[inline]
pub const fn resolve_block_target(
    disk_idx: usize,
    n_nvme: usize,
    n_sata: usize,
    n_usb: usize,
) -> Option<(BlockBackendKind, usize)> {
    if disk_idx < n_nvme {
        return Some((BlockBackendKind::Nvme, disk_idx));
    }
    let rem = disk_idx - n_nvme;
    if rem < n_sata {
        return Some((BlockBackendKind::Sata, rem));
    }
    let ui = rem - n_sata;
    if ui < n_usb {
        Some((BlockBackendKind::Usb, ui))
    } else {
        None
    }
}

/// Appends `nvme{unit}`, `sata{unit}`, or `usb{unit}` directly onto `out` without clearing.
#[inline]
pub fn append_block_disk_name_into(kind: BlockBackendKind, unit_idx: usize, out: &mut String) {
    let prefix = match kind {
        BlockBackendKind::Nvme => "nvme",
        BlockBackendKind::Sata => "sata",
        BlockBackendKind::Usb => "usb",
    };
    out.reserve(prefix.len() + 20);
    out.push_str(prefix);
    push_u64_dec(out, unit_idx as u64);
}

/// Formats `nvme{unit}`, `sata{unit}`, or `usb{unit}` into `out`.
#[inline]
pub fn write_block_disk_name_into(kind: BlockBackendKind, unit_idx: usize, out: &mut String) {
    out.clear();
    append_block_disk_name_into(kind, unit_idx, out);
}

/// Computes the clamped byte `(offset, length)` for `read_raw_sectors` (capped at 4 MiB) or
/// returns `Ok(None)` when `count == 0` and an error when `lba..lba + take_secs` overflows disk size.
#[inline]
pub fn compute_raw_sector_read(
    total_sectors: u64,
    sector_size: usize,
    lba: u64,
    count: usize,
) -> Result<Option<(u64, usize)>, &'static str> {
    if count == 0 {
        return Ok(None);
    }
    let max_secs = (4 * 1024 * 1024) / sector_size.max(512);
    let take_secs = count.min(max_secs);
    let Some(end_lba) = lba.checked_add(take_secs as u64) else {
        return Err("LBA range exceeds disk size");
    };
    if end_lba > total_sectors {
        return Err("LBA range exceeds disk size");
    }
    let Some(byte_off) = lba.checked_mul(sector_size as u64) else {
        return Err("LBA range exceeds disk size");
    };
    let byte_len = take_secs * sector_size;
    Ok(Some((byte_off, byte_len)))
}

// ============================================================================
// 10. card_test formatters and bounded serial tail
// ============================================================================

/// Constant `/EFI/cranos/CRANOSBL.CPO` initrd path eliminating repeated `format!` allocations.
pub const CARD_TEST_START_IMAGE_PATH: &str = "/EFI/cranos/CRANOSBL.CPO";

/// Formats `"{base_cmdline} tsc_early_khz={tsc_hz / 1000}"` into `out` without `format!`.
#[inline]
pub fn write_card_test_cmdline_into(base_cmdline: &str, tsc_hz: u64, out: &mut String) {
    const TAG: &str = " tsc_early_khz=";
    out.clear();
    out.reserve(base_cmdline.len() + TAG.len() + 20);
    out.push_str(base_cmdline);
    out.push_str(TAG);
    push_u64_dec(out, tsc_hz / 1000);
}

/// Returns the final at-most-`max_bytes` slice of `serial`.
#[inline]
pub const fn tail_serial_bytes(serial: &[u8], max_bytes: usize) -> &[u8] {
    let skip = serial.len().saturating_sub(max_bytes);
    serial.split_at(skip).1
}

/// Streams lossy `prev_log`, `"\nThe test took {took_ms} ms.\n"`, and result text (`Ok(s)` or
/// `"no result: {err}"`) directly into `out` with zero intermediate `String` allocations.
pub fn write_card_test_summary_into(
    prev_log: &[u8],
    took_ms: u64,
    result: Result<&str, &str>,
    out: &mut String,
) {
    let res_extra = match result {
        Ok(s) => s.len(),
        Err(why) => 11 + why.len(),
    };
    out.clear();
    out.reserve(prev_log.len() + 48 + res_extra);
    for chunk in prev_log.utf8_chunks() {
        out.push_str(chunk.valid());
        if !chunk.invalid().is_empty() {
            out.push('\u{FFFD}');
        }
    }
    out.push_str("\nThe test took ");
    push_u64_dec(out, took_ms);
    out.push_str(" ms.\n");
    match result {
        Ok(msg) => out.push_str(msg),
        Err(why) => {
            out.push_str("no result: ");
            out.push_str(why);
        }
    }
}

// ============================================================================
// 11. fields key dispatch & terminal overflow transitions
// ============================================================================

/// Applies one translated edit key (or `Tab` -> two spaces when `tab_to_spaces` is `true`),
/// invoking `paste` only on `Reply::Paste` and `on_copy` on `Reply::Copy` / `Reply::Cut`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn press_field_key(
    text: &mut String,
    edit: &mut TextEdit,
    history: &mut History,
    key: Option<EditKey>,
    tab_to_spaces: bool,
    shift: bool,
    ctrl: bool,
    rules: Rules,
    paste: impl FnOnce() -> Option<String>,
    mut on_copy: impl FnMut(&str),
) -> Reply {
    let Some(edit_key) = key else {
        return if tab_to_spaces {
            history.paste(edit, text, "  ", rules)
        } else {
            Reply::Ignored
        };
    };
    match history.key(edit, text, edit_key, shift, ctrl, rules) {
        Reply::Paste => {
            let clip = paste().unwrap_or_default();
            history.paste(edit, text, &clip, rules)
        }
        reply => {
            if let Reply::Copy(part) | Reply::Cut(part) = &reply {
                on_copy(part);
            }
            reply
        }
    }
}

/// Returns `true` when `reply` altered or truncated field text (`Changed`, `Cut`, or `Full`).
#[inline]
pub const fn is_field_reply_changed(reply: &Reply) -> bool {
    matches!(reply, Reply::Changed | Reply::Cut(_) | Reply::Full)
}

/// Computes the next `terminal.input_overflow` flag after handling a keypress.
#[inline]
pub const fn next_terminal_overflow(prev_overflow: bool, text_empty: bool, reply: &Reply) -> bool {
    !text_empty && (prev_overflow || matches!(reply, Reply::Full))
}

// ============================================================================
// 12. ps2 controller scancode / LED state machine & S3 resume control byte
// ============================================================================

const PS2_CTR_KBDDIS: u8 = 0x10;
const PS2_CTR_XLATE: u8 = 0x40;

/// Hardware-agnostic event decoded from one i8042 status + data byte pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ps2DecodeEvent {
    /// Aux byte or unmapped scancode ignored without changing input state.
    Ignored,
    /// Keyboard acknowledged or requested resend of the Caps Lock LED command (`0xED`).
    LightAck,
    /// Keyboard buffer overflow (`0x00` / `0xFF`) invalidates held key state.
    KeysLost,
    /// Updated USB HID modifier bitmask (`E0..=E7` translated from PS/2 Set-1).
    Modifiers(u8),
    /// Standard HID key press (`pressed = true`) or release (`pressed = false`).
    Key {
        /// USB HID keyboard usage ID (`!= 0`).
        usage: u8,
        /// `true` on make, `false` on break.
        pressed: bool,
    },
}

/// Pure-safe i8042 PS/2 keyboard scancode, modifier bitmask, `0xE0` prefix, and LED state machine.
pub struct Ps2ControllerDecoder {
    modifiers: u8,
    extended: bool,
    light: Ps2Light,
}

impl Default for Ps2ControllerDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Ps2ControllerDecoder {
    /// Creates an initialized PS/2 decoder in clean idle state.
    pub const fn new() -> Self {
        Self {
            modifiers: 0,
            extended: false,
            light: Ps2Light::new(),
        }
    }

    /// Resets held modifiers, extended prefix flag, and Caps Lock LED sync (e.g. after S3 resume).
    pub const fn reset(&mut self) {
        self.modifiers = 0;
        self.extended = false;
        self.light = Ps2Light::new();
    }

    /// Returns the currently held HID modifier bitmask.
    pub const fn modifiers(&self) -> u8 {
        self.modifiers
    }

    /// Decodes one byte read from i8042 port `0x60` (`aux_bit = (status & 0x20) != 0`).
    pub fn process_byte(&mut self, aux_bit: bool, byte: u8) -> Ps2DecodeEvent {
        if aux_bit {
            return Ps2DecodeEvent::Ignored;
        }
        if self.light.answer(byte) {
            return Ps2DecodeEvent::LightAck;
        }
        if byte == 0x00 || byte == 0xFF {
            self.extended = false;
            return Ps2DecodeEvent::KeysLost;
        }
        if byte == 0xE0 {
            self.extended = true;
            return Ps2DecodeEvent::Ignored;
        }
        let ext = self.extended;
        self.extended = false;
        let released = (byte & 0x80) != 0;
        let code = byte & 0x7F;
        match ps2_usage(code, ext) {
            Some(usage @ 0xE0..=0xE7) => {
                let bit = 1 << (usage - 0xE0);
                let next = if released {
                    self.modifiers & !bit
                } else {
                    self.modifiers | bit
                };
                if next != self.modifiers {
                    self.modifiers = next;
                    Ps2DecodeEvent::Modifiers(next)
                } else {
                    Ps2DecodeEvent::Ignored
                }
            }
            Some(usage) => Ps2DecodeEvent::Key {
                usage,
                pressed: !released,
            },
            None => Ps2DecodeEvent::Ignored,
        }
    }

    /// Advances the Caps Lock LED state machine and returns the next byte to write to port `0x60`.
    pub fn next_led_byte(&mut self, caps_lock: bool, now_ns: u64) -> Option<u8> {
        self.light.next(caps_lock, now_ns)
    }
}

/// Computes the desired i8042 controller command byte after S3 resume (`Set-2 -> Set-1`
/// translation enabled and keyboard clock enabled), returning `None` when already desired.
#[inline]
pub const fn ps2_resume_ctrl_byte(cmd: u8) -> Option<u8> {
    let desired = (cmd | PS2_CTR_XLATE) & !PS2_CTR_KBDDIS;
    if desired != cmd { Some(desired) } else { None }
}

// ============================================================================
// 13. brightness policy transitions
// ============================================================================

/// Outcome returned by [`apply_brightness_answer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BrightnessTickOutcome {
    /// Mailbox operation finished without exposing a new user-facing percentage.
    NoUiChange,
    /// Updated display percentage is now ready for UI refresh.
    Updated,
    /// GPU mailbox timed out; disable further probing.
    GpuSilent,
}

/// Clamps a requested brightness percentage to `[LOWEST, 100]` so the panel never goes dark.
#[inline]
pub fn clamp_brightness_percent(percent: u8) -> u8 {
    percent.clamp(LOWEST, 100)
}

/// Computes the earliest `now_ns` at which the next brightness mailbox poll may run.
#[inline]
pub const fn next_brightness_poll_ns(now_ns: u64) -> u64 {
    now_ns.saturating_add(PAUSE_NS)
}

/// Updates `rests` when `dark` toggles and queues `LOWEST` (or restores `percent`) once known.
#[inline]
pub fn sync_brightness_dark_mode(
    rests: &mut bool,
    dark: bool,
    percent: Option<u8>,
    target: &mut Option<u8>,
) {
    if core::mem::replace(rests, dark) != dark {
        *target = percent.map(|pct| if dark { LOWEST } else { pct });
    }
}

/// Applies one completed GPU mailbox [`Answer`] onto `percent` and `target`.
#[inline]
pub fn apply_brightness_answer(
    answer: Answer,
    rests: bool,
    percent: &mut Option<u8>,
    target: &mut Option<u8>,
) -> BrightnessTickOutcome {
    match answer {
        Answer::Is(reported) => {
            *percent = Some(reported.unwrap_or(100).max(LOWEST));
            *target = rests.then_some(LOWEST);
            BrightnessTickOutcome::Updated
        }
        Answer::Done => BrightnessTickOutcome::NoUiChange,
        Answer::Silent => BrightnessTickOutcome::GpuSilent,
    }
}

// ============================================================================
// 14. svm::linux_base identity hashing, validation, and cookie population
// ============================================================================

const IDENTITY_CHUNK_BYTES: usize = 4 << 20;

/// Computes the `base:@linux` checkpoint image digest synchronously across kernel ID, initrd, and
/// guest tools (matching [`compute_linux_base_identity_async`] bit-for-bit).
pub fn compute_linux_base_identity(
    kernel_id: &[u8],
    initrd: &[u8],
    guest_tools: &[u8],
) -> SnapshotImage {
    let mut id = BootIdentity::start(kernel_id.len(), initrd.len(), guest_tools.len());
    for bytes in [kernel_id, initrd, guest_tools] {
        for chunk in bytes.chunks(IDENTITY_CHUNK_BYTES) {
            id.add(chunk);
        }
    }
    id.finish()
}

/// Async cooperative version of [`compute_linux_base_identity`] yielding via `checkpoint()` once
/// per 4 MiB chunk.
pub async fn compute_linux_base_identity_async(
    kernel_id: &[u8],
    initrd: &[u8],
    guest_tools: &[u8],
) -> SnapshotImage {
    let mut id = BootIdentity::start(kernel_id.len(), initrd.len(), guest_tools.len());
    for bytes in [kernel_id, initrd, guest_tools] {
        for chunk in bytes.chunks(IDENTITY_CHUNK_BYTES) {
            id.add(chunk);
            crate::checkpoint().await;
        }
    }
    id.finish()
}

/// Verifies a captured `base:@linux` snapshot matches `(key, image, mem_mib, vcpus)` and ready
/// invariants.
#[inline]
pub fn validate_linux_base_checkpoint(
    manifest: &SnapshotManifest,
    cookie_version: u32,
    key: &str,
    image: SnapshotImage,
    mem_mib: usize,
    vcpus: u8,
) -> bool {
    manifest.matches_guest(key, image, None, mem_mib, vcpus)
        && linux_base::ready(manifest, cookie_version)
}

/// Populates CPU affinity flags and hardware `rng64` words on a fresh `base:@linux` snapshot cookie,
/// failing closed on invalid vCPU count or missing entropy.
#[inline]
pub fn populate_linux_base_cookie(
    cookie: &mut SnapshotCookie,
    vcpus: u8,
    allowed: u8,
    mut next_entropy: impl FnMut() -> Option<u64>,
) -> Result<(), &'static str> {
    cookie.flags = linux_base::affinity(vcpus, allowed).ok_or("invalid Linux CPU count")?;
    for word in &mut cookie.rng64 {
        *word = next_entropy().ok_or("no fresh entropy for Linux")?;
    }
    Ok(())
}
