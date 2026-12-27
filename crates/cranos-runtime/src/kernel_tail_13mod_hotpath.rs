#![forbid(unsafe_code)]
//! Pure-safe, non-clearing hot-path formatters, error renderers, JSON streamers, and trace ring
//! helpers shared across the 13 Stream 306 `cranos-kernel` tail modules (`power`, `svm_smp`,
//! `url_scheme_router`, `capture_pipeline`, `gpu_driver_sdk`, `dev_acceptance`, `file_ops`,
//! `adb`, and `svm_uefi::device_events`).

use alloc::string::String;
use alloc::vec::Vec;

use crate::capture_pipeline::CapturePipelineError;
use crate::dev_acceptance::{ACCEPTANCE_TASK_COUNT, AcceptanceSuiteReport};
use crate::gpu_driver_sdk::{GpuSdkError, MAX_FIRMWARE_RPC_PAYLOAD};
use crate::openai_sse::push_u64_dec;
use crate::url_scheme_router::UrlDenyReason;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

#[inline]
fn push_bool(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

#[inline]
fn push_hex_u16_fixed4(out: &mut String, v: u16) {
    let buf = [
        HEX_LOWER[((v >> 12) & 0xF) as usize],
        HEX_LOWER[((v >> 8) & 0xF) as usize],
        HEX_LOWER[((v >> 4) & 0xF) as usize],
        HEX_LOWER[(v & 0xF) as usize],
    ];
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_u64_min(out: &mut String, mut v: u64) {
    if v == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 16];
    let mut i = buf.len();
    while v > 0 {
        i -= 1;
        buf[i] = HEX_LOWER[(v & 0xF) as usize];
        v >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

fn push_json_escape_acceptance(out: &mut String, s: &str) {
    let mut safe_start = 0usize;
    for (idx, ch) in s.char_indices() {
        let rep = match ch {
            '"' => Some("\\\""),
            '\\' => Some("\\\\"),
            '\n' => Some("\\n"),
            '\r' => Some("\\r"),
            '\t' => Some("\\t"),
            c if c.is_control() => Some(" "),
            _ => None,
        };
        if let Some(esc) = rep {
            if safe_start < idx {
                out.push_str(&s[safe_start..idx]);
            }
            out.push_str(esc);
            safe_start = idx + ch.len_utf8();
        }
    }
    if safe_start < s.len() {
        out.push_str(&s[safe_start..]);
    }
}

// ============================================================================
// 1. power.rs (Control-Center Thermal/Speed Header Pill)
// ============================================================================

/// Appends the formatted thermal/clock/fan pill directly onto `out` without `core::fmt` or
/// clearing existing contents.
pub fn append_power_header_pill_into(
    cpu_temp_c: Option<u8>,
    gpu_temp_c: Option<u8>,
    pstate_mhz: u32,
    fan_duty: Option<u8>,
    out: &mut String,
) {
    let mut any = false;
    if let Some(t) = cpu_temp_c {
        push_u64_dec(out, u64::from(t));
        out.push_str(" °C");
        any = true;
    }
    if let Some(t) = gpu_temp_c {
        if any {
            out.push_str(", ");
        }
        out.push_str("graphics ");
        push_u64_dec(out, u64::from(t));
        out.push_str(" °C");
        any = true;
    }
    if pstate_mhz > 0 {
        if any {
            out.push_str(", ");
        }
        push_u64_dec(out, u64::from(pstate_mhz / 1000));
        out.push('.');
        push_u64_dec(out, u64::from((pstate_mhz / 100) % 10));
        out.push_str(" GHz");
        any = true;
    }
    if let Some(duty) = fan_duty {
        if any {
            out.push_str(", ");
        }
        out.push_str("fan ");
        push_u64_dec(out, u64::from(duty) * 100 / 255);
        out.push_str(" %");
    }
}

/// Formats the control-center thermal/clock/fan header pill in at most one allocation (zero
/// allocations when all inputs are absent).
pub fn format_power_header_pill(
    cpu_temp_c: Option<u8>,
    gpu_temp_c: Option<u8>,
    pstate_mhz: u32,
    fan_duty: Option<u8>,
) -> String {
    let mut out = String::new();
    if cpu_temp_c.is_some() || gpu_temp_c.is_some() || pstate_mhz > 0 || fan_duty.is_some() {
        out.reserve(64);
        append_power_header_pill_into(cpu_temp_c, gpu_temp_c, pstate_mhz, fan_duty, &mut out);
    }
    out
}

// ============================================================================
// 2. svm_smp.rs (Pooled Snapshot Name & Key Builders)
// ============================================================================

/// Appends the canonical SMP snapshot name (`"base:<key>"` or `"app:<key>"`) directly onto `out`
/// without clearing existing contents.
pub fn append_smp_snapshot_name_into(
    capture_key: Option<&str>,
    is_base_template: bool,
    out: &mut String,
) {
    let key = capture_key.unwrap_or("smp_app");
    if is_base_template {
        if !key.starts_with("base:") {
            out.push_str("base:");
        }
        out.push_str(key);
    } else {
        out.push_str("app:");
        out.push_str(key);
    }
}

/// Constructs `(snap_name, store_key)` with single exact-capacity allocations and zero
/// `core::fmt`.
pub fn build_smp_snapshot_names(
    capture_key: Option<&str>,
    is_base_template: bool,
) -> (String, String) {
    let key = capture_key.unwrap_or("smp_app");
    let mut snap_name = String::with_capacity(5 + key.len());
    append_smp_snapshot_name_into(Some(key), is_base_template, &mut snap_name);
    let store_key = if is_base_template {
        let mut s = String::with_capacity(snap_name.len());
        s.push_str(&snap_name);
        s
    } else {
        let mut s = String::with_capacity(key.len());
        s.push_str(key);
        s
    };
    (snap_name, store_key)
}

// ============================================================================
// 3. url_scheme_router.rs (Non-Allocating Deny Reason Lookup)
// ============================================================================

/// Returns the static canonical human-readable diagnostic matching `UrlDenyReason::fmt`.
pub const fn url_deny_reason_str(reason: UrlDenyReason) -> &'static str {
    match reason {
        UrlDenyReason::UrlLengthInvalid => "URL empty or exceeds MAX_URL_BYTES",
        UrlDenyReason::UnsafeControlOrBidi => {
            "URL contains control, whitespace, or bidi spoof chars"
        }
        UrlDenyReason::MissingScheme => "URL missing scheme delimiter ':'",
        UrlDenyReason::InvalidSchemeSyntax => "invalid RFC 3986 scheme syntax",
        UrlDenyReason::DangerousSchemeBlocked => "dangerous scheme unconditionally blocked",
        UrlDenyReason::CrossBoundaryFileSchemeForbidden => {
            "file: scheme blocked for isolated containers"
        }
        UrlDenyReason::InvalidAuthority => "malformed URL authority or userinfo",
        UrlDenyReason::BlockedLockScreen => "URL launch blocked while lock screen active",
        UrlDenyReason::BlockedAirgap => "external HTTP/HTTPS URL blocked in Airgap mode",
        UrlDenyReason::UnregisteredScheme => "no registered handler for URL scheme/host",
        UrlDenyReason::PopupRateLimited => "caller exceeded per-window popup launch rate limit",
        UrlDenyReason::InvalidRouteConfig => "invalid URL route configuration",
        UrlDenyReason::TooManyRoutes => "route table capacity exceeded",
        UrlDenyReason::InvalidPolicyConfig => "invalid URL router policy config",
        UrlDenyReason::CorruptLedger => "corrupt CRNURL01 policy document",
    }
}

/// Appends the `Display` representation of `reason` directly onto `out` without clearing.
#[inline]
pub fn append_url_deny_reason_into(reason: UrlDenyReason, out: &mut String) {
    out.push_str(url_deny_reason_str(reason));
}

// ============================================================================
// 4. capture_pipeline.rs (Fmt-Free Non-Clearing Error Formatter)
// ============================================================================

/// Appends the `Display` representation of `err` directly onto `out` without `core::fmt` or
/// clearing existing contents.
pub fn append_capture_pipeline_error_into(err: &CapturePipelineError, out: &mut String) {
    match err {
        CapturePipelineError::InvalidSavePolicy(reason) => {
            out.push_str("invalid save policy: ");
            out.push_str(reason);
        }
        CapturePipelineError::InvalidCaptureGeometry(reason) => {
            out.push_str("invalid capture geometry: ");
            out.push_str(reason);
        }
        CapturePipelineError::VrEyeViewUnavailable => {
            out.push_str("VR eye-view framebuffer unavailable (desktop fallback blocked)");
        }
        CapturePipelineError::UnknownDisplay(id) => {
            out.push_str("unknown desktop display ");
            push_u64_dec(out, u64::from(*id));
        }
        CapturePipelineError::UnknownSurface(id) => {
            out.push_str("unknown capture surface ");
            push_u64_dec(out, *id);
        }
        CapturePipelineError::UnredactedProtectedFrame { required_regions } => {
            out.push_str("unredacted protected frame (");
            push_u64_dec(out, *required_regions as u64);
            out.push_str(" region(s) exposed)");
        }
        CapturePipelineError::InvalidPixelBuffer => {
            out.push_str("pixel buffer length mismatch");
        }
        CapturePipelineError::InvalidPayload(reason) => {
            out.push_str("invalid capture payload: ");
            out.push_str(reason);
        }
        CapturePipelineError::InvalidTimestamp => {
            out.push_str("invalid capture UTC timestamp");
        }
        CapturePipelineError::InsufficientDiskSpace {
            available,
            required,
        } => {
            out.push_str("insufficient disk space: ");
            push_u64_dec(out, *available);
            out.push_str(" available < ");
            push_u64_dec(out, *required);
            out.push_str(" required");
        }
        CapturePipelineError::RecordingAlreadyActive => {
            out.push_str("video recording session already active");
        }
        CapturePipelineError::NoMatchingRecording => {
            out.push_str("no matching active video recording session");
        }
        CapturePipelineError::InvalidAudioTrack { track, max_tracks } => {
            out.push_str("audio track ");
            push_u64_dec(out, u64::from(*track));
            out.push_str(" exceeds configured mix count ");
            push_u64_dec(out, u64::from(*max_tracks));
        }
        CapturePipelineError::NonMonotonicTimestamp => {
            out.push_str("frame timestamp regressed");
        }
        CapturePipelineError::CorruptLedger(reason) => {
            out.push_str("corrupt capture ledger: ");
            out.push_str(reason);
        }
    }
}

// ============================================================================
// 5. gpu_driver_sdk.rs (Fmt-Free Non-Clearing Error Formatter)
// ============================================================================

/// Appends the `Display` representation of `err` directly onto `out` without `core::fmt` or
/// clearing existing contents.
pub fn append_gpu_sdk_error_into(err: &GpuSdkError, out: &mut String) {
    match err {
        GpuSdkError::InvalidManifest(field, msg) => {
            out.push_str("invalid manifest '");
            out.push_str(field);
            out.push_str("': ");
            out.push_str(msg);
        }
        GpuSdkError::ForbiddenBarWindow { bar, offset, len } => {
            out.push_str("forbidden BAR");
            push_u64_dec(out, u64::from(bar.as_u8()));
            out.push_str(" window [0x");
            push_hex_u64_min(out, *offset);
            out.push_str("..0x");
            push_hex_u64_min(out, offset.saturating_add(*len));
            out.push(')');
        }
        GpuSdkError::OverlappingBarWindow { bar } => {
            out.push_str("overlapping allowlist windows on BAR");
            push_u64_dec(out, u64::from(bar.as_u8()));
        }
        GpuSdkError::InvalidCapabilityToken => {
            out.push_str("invalid or stale GPU capability token");
        }
        GpuSdkError::GrantRevoked => {
            out.push_str("GPU capability grant has been revoked");
        }
        GpuSdkError::InvalidLifecycleState { expected, actual } => {
            out.push_str("invalid GPU driver lifecycle state: expected ");
            out.push_str(expected);
            out.push_str(", got ");
            out.push_str(actual.as_str());
        }
        GpuSdkError::BarAccessDenied {
            bar,
            offset,
            width,
            write,
            reason,
        } => {
            out.push_str("BAR");
            push_u64_dec(out, u64::from(bar.as_u8()));
            out.push(' ');
            out.push_str(if *write { "write" } else { "read" });
            out.push_str(" denied at 0x");
            push_hex_u64_min(out, *offset);
            out.push_str(" (");
            push_u64_dec(out, u64::from(*width));
            out.push_str("B): ");
            out.push_str(reason);
        }
        GpuSdkError::VramQuotaExceeded {
            requested,
            available,
        } => {
            out.push_str("VRAM quota exceeded: requested ");
            push_u64_dec(out, *requested);
            out.push_str("B > available ");
            push_u64_dec(out, *available);
            out.push('B');
        }
        GpuSdkError::DmaQuotaExceeded {
            requested,
            available,
        } => {
            out.push_str("IOMMU DMA quota exceeded: requested ");
            push_u64_dec(out, *requested);
            out.push_str("B > available ");
            push_u64_dec(out, *available);
            out.push('B');
        }
        GpuSdkError::InvalidAllocation(msg) => {
            out.push_str("invalid GPU allocation: ");
            out.push_str(msg);
        }
        GpuSdkError::UnmappedGpuVa { va, len } => {
            out.push_str("unmapped GPU VA range [0x");
            push_hex_u64_min(out, *va);
            out.push_str("..+0x");
            push_hex_u64_min(out, *len);
            out.push(')');
        }
        GpuSdkError::DmaOutOfBounds { alloc, offset, len } => {
            out.push_str("DMA out of bounds on alloc ");
            push_u64_dec(out, alloc.0);
            out.push_str(" at offset ");
            push_u64_dec(out, *offset);
            out.push_str(" len ");
            push_u64_dec(out, *len);
        }
        GpuSdkError::InvalidDoorbell(db) => {
            out.push_str("invalid GPU doorbell handle ");
            push_u64_dec(out, db.0);
        }
        GpuSdkError::CommandRingFull => {
            out.push_str("GPU command submission ring is full");
        }
        GpuSdkError::InvalidPushbuffer(msg) => {
            out.push_str("invalid GPU pushbuffer: ");
            out.push_str(msg);
        }
        GpuSdkError::RpcOpcodeDenied(op) => {
            out.push_str("firmware RPC opcode 0x");
            push_hex_u16_fixed4(out, *op);
            out.push_str(" denied");
        }
        GpuSdkError::RpcPayloadTooLarge(n) => {
            out.push_str("firmware RPC payload ");
            push_u64_dec(out, *n as u64);
            out.push_str("B exceeds ");
            push_u64_dec(out, MAX_FIRMWARE_RPC_PAYLOAD as u64);
            out.push('B');
        }
        GpuSdkError::RpcTimeout(seq) => {
            out.push_str("GSP firmware RPC seq ");
            push_u64_dec(out, seq.0);
            out.push_str(" timed out");
        }
        GpuSdkError::MalformedFirmwareReply(seq) => {
            out.push_str("malformed GSP firmware RPC reply for seq ");
            push_u64_dec(out, seq.0);
        }
        GpuSdkError::DeviceFaulted(reason) => {
            out.push_str("GPU device faulted: ");
            out.push_str(reason.as_str());
        }
        GpuSdkError::RevisionRollbackRejected { current, attempted } => {
            out.push_str("manifest rollback revision ");
            push_u64_dec(out, u64::from(*attempted));
            out.push_str(" < active revision ");
            push_u64_dec(out, u64::from(*current));
        }
        GpuSdkError::DriverSlotUnavailable(msg) => {
            out.push_str("GPU driver slot unavailable: ");
            out.push_str(msg);
        }
        GpuSdkError::CodecError(msg) => {
            out.push_str("GPU manifest codec error: ");
            out.push_str(msg);
        }
    }
}

// ============================================================================
// 6. dev_acceptance.rs (Fmt-Free Non-Clearing JSON Streamers)
// ============================================================================

/// Appends compact acceptance suite report JSON (with optional `"runs"` field and trailing `\n`)
/// directly onto `out` without `core::fmt` or clearing existing contents.
pub fn append_acceptance_report_json_into(
    report: &AcceptanceSuiteReport,
    runs: Option<u64>,
    out: &mut String,
) {
    out.reserve(512 + report.tasks.len() * 192);
    out.push_str("{\"ok\":");
    push_bool(out, report.all_passed());
    out.push_str(",\"passed\":");
    push_u64_dec(out, report.passed as u64);
    out.push_str(",\"total\":");
    push_u64_dec(out, report.total as u64);
    out.push_str(",\"receipt_count\":");
    push_u64_dec(out, report.receipt_count as u64);
    out.push_str(",\"chain_verified\":");
    push_bool(out, report.chain_verified);
    out.push_str(",\"ledger_generation\":");
    push_u64_dec(out, report.ledger_generation);
    out.push_str(",\"registry_generation\":");
    push_u64_dec(out, report.registry_generation);
    out.push_str(",\"linux_guest_launches\":");
    push_u64_dec(out, report.linux_guest_launches);
    out.push_str(",\"network_calls\":");
    push_u64_dec(out, report.network_calls);
    out.push_str(",\"leaked_grants\":");
    push_u64_dec(out, report.leaked_grants as u64);
    out.push_str(",\"restored_drivers\":");
    push_u64_dec(out, report.restored_drivers as u64);
    out.push_str(",\"policy_denials_logged\":");
    push_u64_dec(out, report.policy_denials_logged as u64);
    out.push_str(",\"tasks\":[");
    for (idx, t) in report.tasks.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"id\":");
        push_u64_dec(out, u64::from(t.id));
        out.push_str(",\"name\":\"");
        out.push_str(t.name);
        out.push_str("\",\"ok\":");
        push_bool(out, t.ok);
        out.push_str(",\"receipts_emitted\":");
        push_u64_dec(out, t.receipts_emitted as u64);
        out.push_str(",\"policy_denied_count\":");
        push_u64_dec(out, t.policy_denied_count as u64);
        out.push_str(",\"detail\":\"");
        push_json_escape_acceptance(out, &t.detail);
        out.push_str("\"}");
    }
    if let Some(run_count) = runs {
        out.push_str("],\"runs\":");
        push_u64_dec(out, run_count);
        out.push_str("}\n");
    } else {
        out.push_str("]}\n");
    }
}

/// Appends the Track F Stage 5 kernel status JSON (`GET /dev/acceptance/status`) directly onto
/// `out` without `core::fmt` or clearing existing contents.
pub fn append_acceptance_status_json_into(
    report: Option<&AcceptanceSuiteReport>,
    runs: u64,
    out: &mut String,
) {
    match report {
        Some(rep) => append_acceptance_report_json_into(rep, Some(runs), out),
        None => {
            out.reserve(112);
            out.push_str("{\"ok\":true,\"acceptance_task_count\":");
            push_u64_dec(out, ACCEPTANCE_TASK_COUNT as u64);
            out.push_str(",\"offline_only\":true,\"runs\":");
            push_u64_dec(out, runs);
            out.push_str(",\"last\":null}\n");
        }
    }
}

// ============================================================================
// 7. svm_uefi/device_events.rs (Bounded Ring-Shift Trace Appender)
// ============================================================================

/// Appends an owned trace line to a ring capped at `cap` entries without allocating or
/// re-packing indices when saturated.
#[inline]
pub fn push_capped_trace_owned(log: &mut Vec<String>, cap: usize, line: String) {
    if cap == 0 {
        return;
    }
    if log.len() > cap {
        let drop_n = log.len() - cap + 1;
        log.drain(..drop_n);
        log.push(line);
        return;
    }
    if log.len() == cap {
        log.rotate_left(1);
        if let Some(slot) = log.last_mut() {
            *slot = line;
            return;
        }
    }
    log.push(line);
}
