#![forbid(unsafe_code)]
//! Zero-allocation hot-path formatters, parsers, JSON streamers, and duplicate/volume resolvers
//! for CranOS's 60 Hz Compose runtime, shell chrome, Files browser, and S3/catalog policy
//! endpoints.

use alloc::string::String;
use alloc::vec::Vec;

use crate::app_catalog_policy::{
    AppCatalogSelftestSummary, DEFAULT_GROUP_MAX_WINDOWS, MAX_BOOT_AUTOSTART_APPS,
    MAX_CATALOG_APPS, MAX_CONTAINER_GROUPS, RuntimeKind,
};
use crate::openai_sse::{push_json_escape_loose, push_json_escape_strict, push_u64_dec};
use crate::s3_device_policy::{
    DeviceNodeId, S3DagScratch, S3HistoryRing, S3TargetProfile, SuspendDag, WakePolicy,
};
use crate::sticks::{Row as StickRow, is_stick};
use crate::tasks::Sensor;
use crate::ui_frame_hotpath::normalized_path_starts_with_root;

#[inline]
fn ensure_spare(out: &mut String, additional: usize) {
    if out.capacity() - out.len() < additional {
        out.reserve(additional);
    }
}

#[inline]
fn push_bool(out: &mut String, value: bool) {
    out.push_str(if value { "true" } else { "false" });
}

#[inline]
fn push_tenths(out: &mut String, value_x10: u64) {
    push_u64_dec(out, value_x10 / 10);
    out.push('.');
    push_u64_dec(out, value_x10 % 10);
}

#[inline]
fn push_escaped_text_array(out: &mut String, texts: &[String]) {
    out.push('[');
    for (idx, text) in texts.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push('"');
        push_json_escape_loose(out, text);
        out.push('"');
    }
    out.push(']');
}

/// Reusable scratch buffers for zero-allocation S3 policy JSON rendering.
#[derive(Clone, Debug, Default)]
pub struct S3PolicyJsonScratch {
    /// Reusable topological device ordering buffer.
    pub order: Vec<DeviceNodeId>,
    /// Reusable Kahn topological-sort working buffers.
    pub dag: S3DagScratch,
}

impl S3PolicyJsonScratch {
    /// Creates empty reusable S3 policy JSON scratch buffers.
    pub const fn new() -> Self {
        Self {
            order: Vec::new(),
            dag: S3DagScratch::new(),
        }
    }
}

/// Streams the complete `GET /power/sleep/policy` or `POST /power/sleep/policy` JSON response
/// into `out`, reusing `scratch` for DAG topological ordering and using zero-allocation label
/// and JSON encoders from [`crate::s3_device_policy`].
pub fn write_s3_policy_json_into(
    target: S3TargetProfile,
    dag: &SuspendDag,
    wake_policy: WakePolicy,
    history: &S3HistoryRing,
    persist_status: Option<(bool, &str)>,
    scratch: &mut S3PolicyJsonScratch,
    out: &mut String,
) {
    out.clear();
    let budget = target.budget();
    ensure_spare(out, 2048);
    out.push_str("{\"ok\":true,\"target\":\"");
    out.push_str(target.as_str());
    out.push_str("\",\"budgets\":{\"firmware_wake_us\":");
    push_u64_dec(out, budget.firmware_wake_us);
    out.push_str(",\"platform_iommu_us\":");
    push_u64_dec(out, budget.platform_iommu_us);
    out.push_str(",\"i8042_restore_us\":");
    push_u64_dec(out, budget.i8042_restore_us);
    out.push_str(",\"nvme_ready_us\":");
    push_u64_dec(out, budget.nvme_ready_us);
    out.push_str(",\"display_cover_us\":");
    push_u64_dec(out, budget.display_cover_us);
    out.push_str(",\"input_ready_us\":");
    push_u64_dec(out, budget.input_ready_us);
    out.push_str(",\"total_resume_us\":");
    push_u64_dec(out, budget.total_resume_us);
    out.push_str("},\"dag\":{\"node_count\":");
    push_u64_dec(out, dag.nodes().len() as u64);
    out.push_str(",\"edge_count\":");
    push_u64_dec(out, dag.edges().len() as u64);
    out.push_str(",\"suspend_order\":[");

    let has_order = dag
        .suspend_order_into(&mut scratch.order, &mut scratch.dag)
        .is_ok();
    if has_order {
        for (idx, &id) in scratch.order.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push('"');
            id.write_label_into(out);
            out.push('"');
        }
    }

    out.push_str("],\"resume_order\":[");
    if has_order {
        for (idx, &id) in scratch.order.iter().rev().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push('"');
            id.write_label_into(out);
            out.push('"');
        }
    }

    out.push_str("],\"nodes\":[");
    for (idx, n) in dag.nodes().iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"id\":\"");
        n.id.write_label_into(out);
        out.push_str("\",\"class\":\"");
        out.push_str(n.class.as_str());
        out.push_str("\",\"target_sleep_state\":\"");
        out.push_str(n.target_sleep_state.as_str());
        out.push_str("\",\"power_state\":\"");
        out.push_str(n.power_state.as_str());
        out.push_str("\",\"suspend_priority\":");
        push_u64_dec(out, u64::from(n.suspend_priority));
        out.push('}');
    }

    out.push_str("]},\"wake_policy\":");
    wake_policy.write_json_into(out);
    out.push_str(",\"history\":");
    history.write_json_into(out);

    if let Some((ok, note)) = persist_status {
        out.push_str(",\"persisted\":");
        push_bool(out, ok);
        out.push_str(",\"persist_note\":\"");
        push_json_escape_strict(out, note);
        out.push('"');
    }
    out.push_str("}\n");
}

/// Formats `"{prefix}{field}{suffix}"` into `out` without `core::fmt`.
pub fn write_quoted_field_error_into(prefix: &str, field: &str, suffix: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, prefix.len() + field.len() + suffix.len());
    out.push_str(prefix);
    out.push_str(field);
    out.push_str(suffix);
}

/// Streams `GET /apps/catalog/policy` status JSON directly into `out` with zero intermediate
/// `Vec<String>` or nested `format!` allocations.
pub fn write_app_catalog_status_json_into(
    selftest_runs: u64,
    last_summary: Option<&AppCatalogSelftestSummary>,
    out: &mut String,
) {
    out.clear();
    ensure_spare(out, 512);
    out.push_str(
        "{\"ok\":true,\"zero_hardcoded_app_names\":true,\"ledger_format\":\"CRNCAT01\",\"supported_runtimes\":[",
    );
    for (idx, rt) in RuntimeKind::ALL.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(rt.as_str());
        out.push('"');
    }
    out.push_str("],\"bounds\":{\"max_catalog_apps\":");
    push_u64_dec(out, MAX_CATALOG_APPS as u64);
    out.push_str(",\"max_container_groups\":");
    push_u64_dec(out, MAX_CONTAINER_GROUPS as u64);
    out.push_str(",\"max_boot_autostart_apps\":");
    push_u64_dec(out, MAX_BOOT_AUTOSTART_APPS as u64);
    out.push_str(",\"default_group_max_windows\":");
    push_u64_dec(out, DEFAULT_GROUP_MAX_WINDOWS as u64);
    out.push_str("},\"selftest\":{\"runs\":");
    push_u64_dec(out, selftest_runs);
    match last_summary {
        Some(s) => {
            out.push_str(",\"ingested_apps\":");
            push_u64_dec(out, u64::from(s.ingested_apps));
            out.push_str(",\"rejected_unsafe_entries\":");
            push_u64_dec(out, u64::from(s.rejected_unsafe_entries));
            out.push_str(",\"multi_window_attachments\":");
            push_u64_dec(out, u64::from(s.multi_window_attachments));
            out.push_str(",\"preserved_overrides_on_rediscovery\":");
            push_u64_dec(out, u64::from(s.preserved_overrides_on_rediscovery));
            out.push_str(",\"ledger_roundtrips\":");
            push_u64_dec(out, u64::from(s.ledger_roundtrips));
            out.push_str(",\"zero_hardcoded_app_names\":");
            push_bool(out, s.zero_hardcoded_app_names);
        }
        None => {
            out.push_str(",\"last\":null");
        }
    }
    out.push_str("}}\n");
}

/// Streams `POST /apps/catalog/selftest` summary JSON directly into `out`.
pub fn write_app_catalog_selftest_json_into(
    runs: u64,
    summary: &AppCatalogSelftestSummary,
    out: &mut String,
) {
    out.clear();
    ensure_spare(out, 288);
    out.push_str("{\"ok\":true,\"selftest_runs\":");
    push_u64_dec(out, runs);
    out.push_str(",\"ingested_apps\":");
    push_u64_dec(out, u64::from(summary.ingested_apps));
    out.push_str(",\"rejected_unsafe_entries\":");
    push_u64_dec(out, u64::from(summary.rejected_unsafe_entries));
    out.push_str(",\"multi_window_attachments\":");
    push_u64_dec(out, u64::from(summary.multi_window_attachments));
    out.push_str(",\"preserved_overrides_on_rediscovery\":");
    push_u64_dec(out, u64::from(summary.preserved_overrides_on_rediscovery));
    out.push_str(",\"ledger_roundtrips\":");
    push_u64_dec(out, u64::from(summary.ledger_roundtrips));
    out.push_str(",\"zero_hardcoded_app_names\":");
    push_bool(out, summary.zero_hardcoded_app_names);
    out.push_str("}\n");
}

/// Supported tween easing curves parsed by the live Compose runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComposeEasingKind {
    /// Constant velocity interpolation.
    Linear,
    /// CSS default cubic-bezier(0.25, 0.1, 0.25, 1.0).
    Ease,
    /// Slow start cubic-bezier(0.42, 0.0, 1.0, 1.0).
    EaseIn,
    /// Slow finish cubic-bezier(0.0, 0.0, 0.58, 1.0).
    EaseOut,
    /// Slow start and finish cubic-bezier(0.42, 0.0, 0.58, 1.0).
    EaseInOut,
    /// Material standard cubic-bezier(0.4, 0.0, 0.2, 1.0).
    FastOutSlowIn,
}

/// Parses a Compose `tween` easing curve name case-insensitively with zero allocations.
pub fn parse_compose_easing(name: &str) -> ComposeEasingKind {
    let t = name.trim();
    if t.eq_ignore_ascii_case("linear") {
        ComposeEasingKind::Linear
    } else if t.eq_ignore_ascii_case("ease") {
        ComposeEasingKind::Ease
    } else if t.eq_ignore_ascii_case("ease_in") || t.eq_ignore_ascii_case("easein") {
        ComposeEasingKind::EaseIn
    } else if t.eq_ignore_ascii_case("ease_out") || t.eq_ignore_ascii_case("easeout") {
        ComposeEasingKind::EaseOut
    } else if t.eq_ignore_ascii_case("ease_in_out") || t.eq_ignore_ascii_case("easeinout") {
        ComposeEasingKind::EaseInOut
    } else {
        ComposeEasingKind::FastOutSlowIn
    }
}

/// Parses a Compose `sensor_value` key case-insensitively with zero allocations.
pub fn parse_compose_sensor_key(raw: &str) -> Option<Sensor> {
    let t = raw.trim();
    if t.eq_ignore_ascii_case("cpu_c") || t.eq_ignore_ascii_case("cpu") {
        Some(Sensor::Cpu)
    } else if t.eq_ignore_ascii_case("gpu_c") || t.eq_ignore_ascii_case("gpu") {
        Some(Sensor::Gpu)
    } else if t.eq_ignore_ascii_case("cpu_fan_pct") || t.eq_ignore_ascii_case("cpu_fan") {
        Some(Sensor::CpuFan)
    } else if t.eq_ignore_ascii_case("gpu_fan_pct") || t.eq_ignore_ascii_case("gpu_fan") {
        Some(Sensor::GpuFan)
    } else if t.eq_ignore_ascii_case("cpu_w") || t.eq_ignore_ascii_case("power") {
        Some(Sensor::Power)
    } else if t.eq_ignore_ascii_case("cpu_mhz") || t.eq_ignore_ascii_case("clock") {
        Some(Sensor::Clock)
    } else {
        None
    }
}

/// Window resize edge direction parsed by `Modifier.window_resize_area`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComposeResizeDir {
    /// North edge.
    North,
    /// South edge.
    South,
    /// East edge.
    East,
    /// West edge.
    West,
    /// North-east corner.
    NorthEast,
    /// North-west corner.
    NorthWest,
    /// South-west corner.
    SouthWest,
    /// South-east corner (default).
    SouthEast,
}

/// Parses a window resize direction string case-insensitively with zero allocations.
pub fn parse_compose_resize_dir(raw: &str) -> ComposeResizeDir {
    if raw.eq_ignore_ascii_case("n") || raw.eq_ignore_ascii_case("north") {
        ComposeResizeDir::North
    } else if raw.eq_ignore_ascii_case("s") || raw.eq_ignore_ascii_case("south") {
        ComposeResizeDir::South
    } else if raw.eq_ignore_ascii_case("e") || raw.eq_ignore_ascii_case("east") {
        ComposeResizeDir::East
    } else if raw.eq_ignore_ascii_case("w") || raw.eq_ignore_ascii_case("west") {
        ComposeResizeDir::West
    } else if raw.eq_ignore_ascii_case("ne") || raw.eq_ignore_ascii_case("northeast") {
        ComposeResizeDir::NorthEast
    } else if raw.eq_ignore_ascii_case("nw") || raw.eq_ignore_ascii_case("northwest") {
        ComposeResizeDir::NorthWest
    } else if raw.eq_ignore_ascii_case("sw") || raw.eq_ignore_ascii_case("southwest") {
        ComposeResizeDir::SouthWest
    } else {
        ComposeResizeDir::SouthEast
    }
}

/// Formats `"__cell:{key}"` into `out`.
pub fn write_compose_cell_key_into(key: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, 7 + key.len());
    out.push_str("__cell:");
    out.push_str(key);
}

/// Formats `"/ram/apps/{name}.cp.cs"` into `out`.
pub fn write_compose_ram_path_into(name: &str, out: &mut String) {
    const PREFIX: &str = "/ram/apps/";
    const EXT: &str = ".cp.cs";
    out.clear();
    ensure_spare(out, PREFIX.len() + name.len() + EXT.len());
    out.push_str(PREFIX);
    out.push_str(name);
    out.push_str(EXT);
}

/// Streams the `compose_app` `"query"` JSON response directly into `out`.
pub fn write_compose_query_json_into(
    name: &str,
    title: &str,
    revision: u64,
    undo_available: bool,
    state_slots: usize,
    texts: &[String],
    out: &mut String,
) {
    out.clear();
    let texts_est: usize = texts.iter().map(|t| t.len() + 3).sum();
    ensure_spare(out, 128 + name.len() + title.len() + texts_est);
    out.push_str("{\"name\":\"");
    push_json_escape_loose(out, name);
    out.push_str("\",\"title\":\"");
    push_json_escape_loose(out, title);
    out.push_str("\",\"revision\":");
    push_u64_dec(out, revision);
    out.push_str(",\"undo_available\":");
    push_bool(out, undo_available);
    out.push_str(",\"state_slots\":");
    push_u64_dec(out, state_slots as u64);
    out.push_str(",\"texts\":");
    push_escaped_text_array(out, texts);
    out.push('}');
}

/// Streams the `compose_app` `"spawn"` JSON response directly into `out`.
pub fn write_compose_spawn_json_into(
    handle: u64,
    instance: u64,
    surface: u64,
    name: &str,
    title: &str,
    out: &mut String,
) {
    out.clear();
    ensure_spare(out, 128 + name.len() + title.len());
    out.push_str("{\"handle\":");
    push_u64_dec(out, handle);
    out.push_str(",\"instance\":");
    push_u64_dec(out, instance);
    out.push_str(",\"surface\":");
    push_u64_dec(out, surface);
    out.push_str(",\"name\":\"");
    push_json_escape_loose(out, name);
    out.push_str("\",\"title\":\"");
    push_json_escape_loose(out, title);
    out.push_str("\"}");
}

/// Streams the `compose_app` instance `"invoke"` JSON response directly into `out`.
pub fn write_compose_invoke_instance_json_into(
    instance: u64,
    surface: u64,
    nodes: usize,
    texts: &[String],
    out: &mut String,
) {
    out.clear();
    let texts_est: usize = texts.iter().map(|t| t.len() + 3).sum();
    ensure_spare(out, 96 + texts_est);
    out.push_str("{\"instance\":");
    push_u64_dec(out, instance);
    out.push_str(",\"surface\":");
    push_u64_dec(out, surface);
    out.push_str(",\"nodes\":");
    push_u64_dec(out, nodes as u64);
    out.push_str(",\"texts\":");
    push_escaped_text_array(out, texts);
    out.push('}');
}

/// Streams the `compose_app` active-app `"invoke"` JSON response directly into `out`.
pub fn write_compose_invoke_app_json_into(
    name: &str,
    nodes: usize,
    texts: &[String],
    out: &mut String,
) {
    out.clear();
    let texts_est: usize = texts.iter().map(|t| t.len() + 3).sum();
    ensure_spare(out, 64 + name.len() + texts_est);
    out.push_str("{\"name\":\"");
    push_json_escape_loose(out, name);
    out.push_str("\",\"nodes\":");
    push_u64_dec(out, nodes as u64);
    out.push_str(",\"texts\":");
    push_escaped_text_array(out, texts);
    out.push('}');
}

/// Formats the `compose_app` `"check"` success summary directly into `out`.
pub fn write_compose_check_ok_into(
    stmts: usize,
    node_count: usize,
    control_count: usize,
    timers_cancelled: usize,
    out: &mut String,
) {
    out.clear();
    ensure_spare(out, 112);
    out.push_str("ok: previewed ");
    push_u64_dec(out, stmts as u64);
    out.push_str(" top-level statements (");
    push_u64_dec(out, node_count as u64);
    out.push_str(" nodes, ");
    push_u64_dec(out, control_count as u64);
    out.push_str(" controls, timers_cancelled=");
    push_u64_dec(out, timers_cancelled as u64);
    out.push(')');
}

/// Formats the `compose_app` `"run"` success summary directly into `out`.
pub fn write_compose_run_ok_into(clean_name: &str, stmts: usize, path: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, 96 + clean_name.len() + path.len());
    out.push_str("validated '");
    out.push_str(clean_name);
    out.push_str("' (");
    push_u64_dec(out, stmts as u64);
    out.push_str(" statements), saved to ");
    out.push_str(path);
    out.push_str(", requested Cranpose Apps window.");
}

/// Formats the `compose_app` `"undo"` success summary directly into `out`.
pub fn write_compose_undo_ok_into(clean_name: &str, revision: u64, slots: usize, out: &mut String) {
    out.clear();
    ensure_spare(out, 72 + clean_name.len());
    out.push_str("restored '");
    out.push_str(clean_name);
    out.push_str("' to revision ");
    push_u64_dec(out, revision);
    out.push_str(" (state slots=");
    push_u64_dec(out, slots as u64);
    out.push(')');
}

/// Appends one `compose_app` `"actions"` entry line (`"action_id=... key=... title='...'"`).
pub fn push_compose_action_line(out: &mut String, action_id: u64, key: &str, title: &str) {
    ensure_spare(out, 36 + key.len() + title.len());
    out.push_str("action_id=");
    push_u64_dec(out, action_id);
    out.push_str(" key=");
    out.push_str(key);
    out.push_str(" title='");
    out.push_str(title);
    out.push('\'');
}

/// Formats the `compose_app` `"invoke_action"` result line directly into `out`.
pub fn write_compose_invoke_action_result_into(
    action_id: u64,
    task_name: &str,
    instance: u64,
    reused_sampler: bool,
    out: &mut String,
) {
    out.clear();
    ensure_spare(out, 64 + task_name.len());
    out.push_str("action_id=");
    push_u64_dec(out, action_id);
    out.push_str(" task=");
    out.push_str(task_name);
    out.push_str(" instance=");
    push_u64_dec(out, instance);
    out.push_str(" reused_sampler=");
    push_bool(out, reused_sampler);
}

/// Formats `"{prefix}{value}"` into `out` without `core::fmt`.
pub fn write_prefixed_str_into(prefix: &str, value: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, prefix.len() + value.len());
    out.push_str(prefix);
    out.push_str(value);
}

/// Formats `"{value}{suffix}"` into `out` without `core::fmt`.
pub fn write_suffixed_str_into(value: &str, suffix: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, value.len() + suffix.len());
    out.push_str(value);
    out.push_str(suffix);
}

/// Formats the workspace menu window-count hint (`""`, `"1 window"`, or `"{n} windows"`).
pub fn write_window_count_hint_into(windows: usize, out: &mut String) {
    out.clear();
    match windows {
        0 => {}
        1 => out.push_str("1 window"),
        n => {
            ensure_spare(out, 28);
            push_u64_dec(out, n as u64);
            out.push_str(" windows");
        }
    }
}

/// Formats an IPv4 address (`"a.b.c.d"`) directly into `out`.
pub fn write_ipv4_into(octets: [u8; 4], out: &mut String) {
    out.clear();
    ensure_spare(out, 15);
    push_u64_dec(out, u64::from(octets[0]));
    out.push('.');
    push_u64_dec(out, u64::from(octets[1]));
    out.push('.');
    push_u64_dec(out, u64::from(octets[2]));
    out.push('.');
    push_u64_dec(out, u64::from(octets[3]));
}

/// Formats the Control Center model throughput footer (`"12.3 tok/s, 45.6 GB/s, context 512"`)
/// directly into `out`, or leaves `out` empty when `tok_per_sec_x10 == 0`.
pub fn write_perf_facts_into(
    tok_per_sec_x10: u64,
    gb_per_sec_x10: u64,
    kv_pos: usize,
    out: &mut String,
) {
    out.clear();
    if tok_per_sec_x10 == 0 {
        return;
    }
    ensure_spare(out, 64);
    push_tenths(out, tok_per_sec_x10);
    out.push_str(" tok/s, ");
    push_tenths(out, gb_per_sec_x10);
    out.push_str(" GB/s, context ");
    push_u64_dec(out, kv_pos as u64);
}

/// Formats the Container menu header (`"{label}, {Saved|Temporary}[, {n} windows]"`).
pub fn write_container_detail_into(
    label: &str,
    saved: bool,
    active_windows: usize,
    out: &mut String,
) {
    out.clear();
    ensure_spare(out, label.len() + 44);
    out.push_str(label);
    out.push_str(if saved { ", Saved" } else { ", Temporary" });
    if active_windows > 1 {
        out.push_str(", ");
        push_u64_dec(out, active_windows as u64);
        out.push_str(" windows");
    }
}

/// Formats a clipboard history entry metadata line (`"{source}, {mime_summary}, {total_bytes} B"`).
pub fn write_clipboard_about_into(
    source: &str,
    mime_summary: &str,
    total_bytes: usize,
    out: &mut String,
) {
    out.clear();
    ensure_spare(out, source.len() + mime_summary.len() + 26);
    out.push_str(source);
    out.push_str(", ");
    out.push_str(mime_summary);
    out.push_str(", ");
    push_u64_dec(out, total_bytes as u64);
    out.push_str(" B");
}

/// Joins up to `max_shown` session-end detail lines with `'\n'`, appending
/// `"{rem} more programs still run."` when more lines exist.
pub fn write_end_lines_joined_into(lines: &[String], max_shown: usize, out: &mut String) {
    out.clear();
    let shown = lines.len().min(max_shown);
    let est: usize = lines[..shown].iter().map(|s| s.len() + 1).sum();
    ensure_spare(out, est + 48);
    for (idx, line) in lines[..shown].iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(line);
    }
    if lines.len() > max_shown {
        if shown > 0 {
            out.push('\n');
        }
        push_u64_dec(out, (lines.len() - max_shown) as u64);
        out.push_str(" more programs still run.");
    }
}

/// Formats a session-end panel tag (`"{name}"` for the session panel, else `"{name}:{panel}"`).
pub fn write_end_tag_into(panel: u64, session_panel: u64, name: &str, out: &mut String) {
    out.clear();
    if panel == session_panel {
        ensure_spare(out, name.len());
        out.push_str(name);
    } else {
        ensure_spare(out, name.len() + 21);
        out.push_str(name);
        out.push(':');
        push_u64_dec(out, panel);
    }
}

/// Invokes `on_entry(index, is_duplicate)` for every item in `items` without allocating for
/// up to 64 entries and falling back to an O(N log N) sorted pass for larger lists.
pub fn mark_duplicate_names_in<T>(
    items: &[T],
    name_of: impl Fn(&T) -> &str,
    mut on_entry: impl FnMut(usize, bool),
) {
    let n = items.len();
    if n <= 64 {
        let mut dups = [false; 64];
        for i in 0..n {
            let name_i = name_of(&items[i]);
            for j in (i + 1)..n {
                if name_i == name_of(&items[j]) {
                    dups[i] = true;
                    dups[j] = true;
                }
            }
        }
        for (idx, &dup) in dups[..n].iter().enumerate() {
            on_entry(idx, dup);
        }
        return;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| name_of(&items[a]).cmp(name_of(&items[b])));
    let mut dups = alloc::vec![false; n];
    let mut i = 0;
    while i + 1 < n {
        if name_of(&items[order[i]]) == name_of(&items[order[i + 1]]) {
            let target = name_of(&items[order[i]]);
            while i < n && name_of(&items[order[i]]) == target {
                dups[order[i]] = true;
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    for (idx, dup) in dups.into_iter().enumerate() {
        on_entry(idx, dup);
    }
}

/// Appends human-readable decimal-SI file size (`bytes`, `KB`, `MB`, `GB`, `TB`) directly onto
/// `out`, matching `cranos_shell::files::bytes_text` byte-for-byte.
pub fn push_human_bytes_text(out: &mut String, bytes: u64) {
    const UNITS: [&str; 5] = ["bytes", "KB", "MB", "GB", "TB"];
    let (mut value, mut unit) = (bytes, 0usize);
    let mut tenths = 0u64;
    while value >= 1000 && unit + 1 < UNITS.len() {
        let next = ((u128::from(value) * 10 + 500) / 1000) as u64;
        (value, tenths) = (next / 10, next % 10);
        unit += 1;
    }
    push_u64_dec(out, value);
    if !(unit < 2 || value >= 100 || tenths == 0) {
        out.push('.');
        out.push((b'0' + tenths as u8) as char);
    }
    out.push(' ');
    out.push_str(UNITS[unit]);
}

/// Formats `"{dir.trim_end_matches('/')}/{child}"` directly into `out`.
pub fn write_joined_path_into(dir: &str, child: &str, out: &mut String) {
    let base = dir.trim_end_matches('/');
    out.clear();
    ensure_spare(out, base.len() + 1 + child.len());
    out.push_str(base);
    out.push('/');
    out.push_str(child);
}

/// Formats the Files window title bar breadcrumb (`"Volume/sub/dir"`, collapsing Trash prefix
/// segments identically to `files_ui::steps`) with zero intermediate `Vec` allocations.
pub fn write_files_title_into(
    full_path: &str,
    root: &str,
    volume_name: &str,
    in_trash: bool,
    out: &mut String,
) {
    let trimmed_root = root.trim_end_matches('/');
    let tail = full_path.strip_prefix(trimmed_root).unwrap_or("");
    let seg_count = tail.split('/').filter(|s| !s.is_empty()).count();
    let collapse_trash = in_trash && seg_count > 1;
    out.clear();
    ensure_spare(out, volume_name.len() + tail.len() + 8);
    out.push_str(volume_name);
    for (idx, seg) in tail.split('/').filter(|s| !s.is_empty()).enumerate() {
        if collapse_trash {
            if idx == 0 {
                continue;
            }
            out.push('/');
            if idx == 1 {
                out.push_str("Trash");
            } else {
                out.push_str(seg);
            }
        } else {
            out.push('/');
            out.push_str(seg);
        }
    }
}

/// Formats a Files context-menu action label with optional multi-item count
/// (`"{prefix}"` + `"{suffix}"` when `count <= 1`, or `"{prefix} {count} Items{suffix}"`).
pub fn write_item_count_command_into(prefix: &str, count: usize, suffix: &str, out: &mut String) {
    out.clear();
    if count > 1 {
        ensure_spare(out, prefix.len() + 27 + suffix.len());
        out.push_str(prefix);
        out.push(' ');
        push_u64_dec(out, count as u64);
        out.push_str(" Items");
        out.push_str(suffix);
    } else {
        ensure_spare(out, prefix.len() + suffix.len());
        out.push_str(prefix);
        out.push_str(suffix);
    }
}

/// Formats the Files clipboard status banner (`"{n} item(s) {copied|cut}. Open a folder and paste."`).
pub fn write_clipboard_kept_status_into(count: usize, is_copy: bool, out: &mut String) {
    out.clear();
    ensure_spare(out, 64);
    push_u64_dec(out, count as u64);
    out.push_str(if count == 1 { " item " } else { " items " });
    out.push_str(if is_copy { "copied" } else { "cut" });
    out.push_str(". Open a folder and paste.");
}

/// Formats the permanent-delete confirmation notice directly into `out`.
pub fn write_delete_confirm_into(count: usize, out: &mut String) {
    out.clear();
    ensure_spare(out, 80);
    out.push_str("Delete ");
    push_u64_dec(out, count as u64);
    if count == 1 {
        out.push_str(" item for good? You cannot bring it back.");
    } else {
        out.push_str(" items for good? You cannot bring them back.");
    }
}

/// Formats an active Files background-transfer progress detail string into `out` without
/// intermediate `bytes_text` or `format!` allocations.
pub fn write_work_progress_detail_into(
    bytes: u64,
    all: u64,
    done: u64,
    name: &str,
    out: &mut String,
) {
    out.clear();
    ensure_spare(out, 48 + name.len());
    match (all, done) {
        (0, 0) => {}
        (0, d) => {
            push_u64_dec(out, d);
            out.push_str(" done. ");
        }
        (total, _) => {
            push_human_bytes_text(out, bytes);
            out.push_str(" of ");
            push_human_bytes_text(out, total.max(bytes));
            out.push_str(". ");
        }
    }
    out.push_str(name);
}

/// Formats the Files preview metadata detail (`"{category}"` or `"{category}, {bytes_text}"`).
pub fn write_preview_detail_into(category: &str, file_size: Option<u64>, out: &mut String) {
    out.clear();
    ensure_spare(out, category.len() + 24);
    out.push_str(category);
    if let Some(size) = file_size {
        out.push_str(", ");
        push_human_bytes_text(out, size);
    }
}

/// Formats a search hit location (`"{path}, line {line}"`) directly into `out`.
pub fn write_search_hit_place_into(path: &str, line: usize, out: &mut String) {
    out.clear();
    ensure_spare(out, path.len() + 27);
    out.push_str(path);
    out.push_str(", line ");
    push_u64_dec(out, line as u64);
}

/// Formats the search index menu header (`"Index: {docs} files of {root}"`) directly into `out`.
pub fn write_search_index_title_into(docs: usize, root: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, 38 + root.len());
    out.push_str("Index: ");
    push_u64_dec(out, docs as u64);
    out.push_str(" files of ");
    out.push_str(root);
}

/// Formats a numbered volume sidebar name (`"{base}"` when `count <= 1`, else `"{base} {index + 1}"`).
pub fn write_volume_numbered_name_into(base: &str, count: usize, index: usize, out: &mut String) {
    out.clear();
    if count > 1 {
        ensure_spare(out, base.len() + 21);
        out.push_str(base);
        out.push(' ');
        push_u64_dec(out, (index + 1) as u64);
    } else {
        ensure_spare(out, base.len());
        out.push_str(base);
    }
}

/// Static display label for a volume prefix (`"vol"`, `"ntfs"`, `"data"`, `"exfat"`, `"iso"`, `"esp"`, `"usb"`).
pub fn volume_display_name(root: &str) -> &'static str {
    match root.trim_end_matches(|c: char| c.is_ascii_digit()) {
        "vol" => "Linux Disk",
        "ntfs" => "Windows Disk",
        "data" => "CranOS Storage",
        "exfat" => "exFAT Disk",
        "iso" => "ISO Image",
        "esp" => "Boot Volume",
        "usb" => "USB Stick",
        _ => "Disk",
    }
}

/// Formats a sidebar volume root path (`"vol{i}:/"`, `"/ntfs{i}/"`, `"/data{i}/"`, `"/exfat{i}/"`,
/// `"/iso{i}/"`, `"/esp0/"`, `"/{vol}/"`) into `out`.
pub fn write_volume_root_into(kind: &str, index: usize, out: &mut String) {
    out.clear();
    match kind {
        "vol" => {
            ensure_spare(out, 25);
            out.push_str("vol");
            push_u64_dec(out, index as u64);
            out.push_str(":/");
        }
        "ntfs" => {
            ensure_spare(out, 26);
            out.push_str("/ntfs");
            push_u64_dec(out, index as u64);
            out.push('/');
        }
        "data" => {
            ensure_spare(out, 26);
            out.push_str("/data");
            push_u64_dec(out, index as u64);
            out.push('/');
        }
        "exfat" => {
            ensure_spare(out, 27);
            out.push_str("/exfat");
            push_u64_dec(out, index as u64);
            out.push('/');
        }
        "iso" => {
            ensure_spare(out, 25);
            out.push_str("/iso");
            push_u64_dec(out, index as u64);
            out.push('/');
        }
        "esp" => out.push_str("/esp0/"),
        other => {
            ensure_spare(out, other.len() + 2);
            out.push('/');
            out.push_str(other);
            out.push('/');
        }
    }
}

#[inline]
fn parse_canonical_index(rest: &str) -> Option<usize> {
    let bytes = rest.as_bytes();
    if bytes.is_empty()
        || (bytes.len() > 1 && bytes[0] == b'0')
        || !bytes.iter().all(u8::is_ascii_digit)
    {
        return None;
    }
    rest.parse::<usize>().ok()
}

#[inline]
fn write_wrapped_slash_root_into(vol: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, vol.len() + 2);
    out.push('/');
    out.push_str(vol);
    out.push('/');
}

/// Resolves the sidebar `(name, root)` for volume `vol` without allocating a full `Vec<Volume>`.
pub fn resolve_disk_label_and_root_into(
    inside: [usize; 4],
    sticks: &[StickRow],
    vol: &str,
    name_out: &mut String,
    root_out: &mut String,
) {
    let [linux, windows, data, boot] = inside;
    if let Some(rest) = vol.strip_prefix("vol")
        && let Some(idx) = parse_canonical_index(rest)
        && idx < linux
    {
        write_volume_numbered_name_into("Linux Disk", linux, idx, name_out);
        write_volume_root_into("vol", idx, root_out);
        return;
    }
    if let Some(rest) = vol.strip_prefix("ntfs")
        && let Some(idx) = parse_canonical_index(rest)
        && idx < windows
    {
        write_volume_numbered_name_into("Windows Disk", windows, idx, name_out);
        write_volume_root_into("ntfs", idx, root_out);
        return;
    }
    if let Some(rest) = vol.strip_prefix("data")
        && let Some(idx) = parse_canonical_index(rest)
        && idx < data
    {
        write_volume_numbered_name_into("CranOS Storage", data, idx, name_out);
        write_volume_root_into("data", idx, root_out);
        return;
    }
    if boot > 0 && vol == "esp0" {
        write_volume_numbered_name_into("Boot Volume", boot, 0, name_out);
        root_out.clear();
        root_out.push_str("/esp0/");
        return;
    }
    if let Some(row) = sticks.iter().find(|r| r.vol == vol) {
        name_out.clear();
        name_out.push_str(&row.title);
        write_wrapped_slash_root_into(&row.vol, root_out);
        return;
    }
    if vol == "ram" {
        name_out.clear();
        name_out.push_str("Memory");
        root_out.clear();
        root_out.push_str("/ram");
        return;
    }
    name_out.clear();
    name_out.push_str(volume_display_name(vol));
    write_wrapped_slash_root_into(vol, root_out);
}

/// Finds the first matching sidebar volume `(root, name)` for `path` in sidebar order without
/// allocating a `Vec<Volume>`, writing the matched root/name into `root_out`/`name_out`.
pub fn match_sidebar_volume_for_path_into(
    inside: [usize; 4],
    sticks: &[StickRow],
    path: &str,
    root_out: &mut String,
    name_out: &mut String,
) -> bool {
    let [linux, windows, data, boot] = inside;
    for (count, kind, base) in [
        (linux, "vol", "Linux Disk"),
        (windows, "ntfs", "Windows Disk"),
        (data, "data", "CranOS Storage"),
        (boot, "esp", "Boot Volume"),
    ] {
        for idx in 0..count {
            write_volume_root_into(kind, idx, root_out);
            if normalized_path_starts_with_root(path, root_out, is_stick) {
                write_volume_numbered_name_into(base, count, idx, name_out);
                return true;
            }
        }
    }
    for row in sticks {
        write_wrapped_slash_root_into(&row.vol, root_out);
        if normalized_path_starts_with_root(path, root_out, is_stick) {
            name_out.clear();
            name_out.push_str(&row.title);
            return true;
        }
    }
    if normalized_path_starts_with_root(path, "/ram", is_stick) {
        root_out.clear();
        root_out.push_str("/ram");
        name_out.clear();
        name_out.push_str("Memory");
        return true;
    }
    root_out.clear();
    root_out.push('/');
    name_out.clear();
    name_out.push_str("Files");
    false
}
