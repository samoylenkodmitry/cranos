#![forbid(unsafe_code)]
//! Zero-allocation `#![no_std]` hot-path encoders, JSON streamers, and diagnostic formatters for
//! the bare-metal kernel core event loop, outbound network client, GPU HAL, local time, boot
//! budget merger, flight recorder, and shared desktop UI kit.

use alloc::string::String;
use core::fmt::Write as _;

use crate::flight_recorder::{
    FlightEvent, FlightSelftestReport, SafeModePolicy, SanitizedPostMortem,
};
use crate::gpu_hal_arch::{ArchDispatchPlan, GpuArch, GpuClassIds, HalSelfCheckReport};
use crate::openai_sse::push_json_escape_loose;
use crate::time_zone::{ClockStyle, DateTime, Zone};

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

const SHORT_WEEKDAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const SHORT_MONTHS: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

fn push_u64_dec(out: &mut String, mut v: u64) {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

fn push_i64_dec(out: &mut String, v: i64) {
    if v < 0 {
        out.push('-');
    }
    push_u64_dec(out, v.unsigned_abs());
}

fn push_u8_2d(out: &mut String, v: u8) {
    let bytes = [b'0' + (v / 10) % 10, b'0' + (v % 10)];
    if let Ok(s) = core::str::from_utf8(&bytes) {
        out.push_str(s);
    }
}

fn push_u8_2x(out: &mut String, v: u8) {
    let bytes = [HEX_LOWER[(v >> 4) as usize], HEX_LOWER[(v & 0xF) as usize]];
    if let Ok(s) = core::str::from_utf8(&bytes) {
        out.push_str(s);
    }
}

fn push_hex_prefixed(out: &mut String, mut v: u64, min_digits: usize) {
    out.push_str("0x");
    let mut buf = [b'0'; 16];
    let mut i = buf.len();
    let mut count = 0usize;
    loop {
        i -= 1;
        buf[i] = HEX_LOWER[(v & 0xF) as usize];
        v >>= 4;
        count += 1;
        if v == 0 && count >= min_digits {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

fn push_bool(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

fn push_opt_bool(out: &mut String, v: Option<bool>) {
    match v {
        Some(true) => out.push_str("true"),
        Some(false) => out.push_str("false"),
        None => out.push_str("null"),
    }
}

fn push_opt_i64(out: &mut String, v: Option<i64>) {
    match v {
        Some(n) => push_i64_dec(out, n),
        None => out.push_str("null"),
    }
}

fn push_opt_u64(out: &mut String, v: Option<u64>) {
    match v {
        Some(n) => push_u64_dec(out, n),
        None => out.push_str("null"),
    }
}

/// Appends RFC 8259 strict JSON-escaped string content (without surrounding quotes) into `out`
/// with zero heap allocations once `out` has capacity.
pub fn push_json_escape_strict(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc: Option<&str> = match b {
            b'"' => Some("\\\""),
            b'\\' => Some("\\\\"),
            0x08 => Some("\\b"),
            0x0C => Some("\\f"),
            b'\n' => Some("\\n"),
            b'\r' => Some("\\r"),
            b'\t' => Some("\\t"),
            0x00..=0x1F => None,
            _ => continue,
        };
        if start < i {
            out.push_str(&s[start..i]);
        }
        if let Some(seq) = esc {
            out.push_str(seq);
        } else {
            let seq = [
                b'\\',
                b'u',
                b'0',
                b'0',
                HEX_LOWER[(b >> 4) as usize],
                HEX_LOWER[(b & 0xF) as usize],
            ];
            if let Ok(text) = core::str::from_utf8(&seq) {
                out.push_str(text);
            }
        }
        start = i + 1;
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
}

fn push_json_str_strict(out: &mut String, s: &str) {
    out.push('"');
    push_json_escape_strict(out, s);
    out.push('"');
}

fn push_opt_json_str_strict(out: &mut String, s: Option<&str>) {
    match s {
        Some(val) => push_json_str_strict(out, val),
        None => out.push_str("null"),
    }
}

fn push_year_4d(out: &mut String, year: i32) {
    if year < 0 {
        out.push('-');
        let abs = year.unsigned_abs();
        if abs < 10 {
            out.push_str("00");
        } else if abs < 100 {
            out.push('0');
        }
        push_u64_dec(out, u64::from(abs));
    } else {
        let abs = year as u32;
        if abs < 10 {
            out.push_str("000");
        } else if abs < 100 {
            out.push_str("00");
        } else if abs < 1000 {
            out.push('0');
        }
        push_u64_dec(out, u64::from(abs));
    }
}

fn append_offset_text(out: &mut String, seconds: i32) {
    let sign = if seconds < 0 { '-' } else { '+' };
    let minutes = seconds.unsigned_abs() / 60;
    out.push_str("UTC");
    match (minutes / 60, minutes % 60) {
        (0, 0) => {}
        (hours, 0) => {
            out.push(sign);
            push_u64_dec(out, u64::from(hours));
        }
        (hours, mins) => {
            out.push(sign);
            push_u64_dec(out, u64::from(hours));
            out.push(':');
            push_u8_2d(out, mins as u8);
        }
    }
}

fn append_short_date(out: &mut String, dt: &DateTime) {
    let wd = usize::from(dt.weekday).min(SHORT_WEEKDAYS.len() - 1);
    let mo = usize::from(dt.month.clamp(1, 12) - 1);
    out.push_str(SHORT_WEEKDAYS[wd]);
    out.push(' ');
    out.push_str(SHORT_MONTHS[mo]);
    out.push(' ');
    push_u64_dec(out, u64::from(dt.day));
}

fn append_clock_time(out: &mut String, dt: &DateTime, style: ClockStyle) {
    match style {
        ClockStyle::Hours24 => {
            push_u8_2d(out, dt.hour);
            out.push(':');
            push_u8_2d(out, dt.minute);
        }
        ClockStyle::Hours12 => {
            let hour = if dt.hour.is_multiple_of(12) {
                12
            } else {
                dt.hour % 12
            };
            push_u64_dec(out, u64::from(hour));
            out.push(':');
            push_u8_2d(out, dt.minute);
            out.push_str(if dt.hour < 12 { " AM" } else { " PM" });
        }
    }
}

/// Borrowed view of one visible desktop control for zero-allocation `/desktop/controls` JSON
/// streaming.
#[derive(Clone, Copy, Debug)]
pub struct ScreenControlJsonView<'a> {
    /// Owning window title.
    pub window: &'a str,
    /// Stable host window identifier.
    pub window_id: u64,
    /// Control owner class tag.
    pub owner: &'a str,
    /// Visible accessible label.
    pub label: &'a str,
    /// Deterministic test tag.
    pub tag: &'a str,
    /// Left coordinate in desktop units.
    pub x: f32,
    /// Top coordinate in desktop units.
    pub y: f32,
    /// Width in desktop units.
    pub w: f32,
    /// Height in desktop units.
    pub h: f32,
    /// Whether clicking activates this control.
    pub clickable: bool,
    /// Whether this control is enabled.
    pub enabled: bool,
    /// Optional selection state.
    pub selected: Option<bool>,
    /// Optional toggle state.
    pub toggled: Option<bool>,
    /// Whether this control holds input focus.
    pub focused: bool,
    /// Whether this control is uncovered and reachable by pointer input.
    pub reachable: bool,
}

/// Appends one comma-delimited `/desktop/controls` JSON object into `out` with zero heap
/// allocations once `out` has capacity.
pub fn write_screen_control_json_into(
    out: &mut String,
    index: usize,
    ctrl: &ScreenControlJsonView<'_>,
) {
    if index > 0 {
        out.push(',');
    }
    out.push_str("{\"window\":\"");
    push_json_escape_loose(out, ctrl.window);
    out.push_str("\",\"window_id\":");
    push_u64_dec(out, ctrl.window_id);
    out.push_str(",\"owner\":\"");
    out.push_str(ctrl.owner);
    out.push_str("\",\"label\":\"");
    push_json_escape_loose(out, ctrl.label);
    out.push_str("\",\"tag\":\"");
    push_json_escape_loose(out, ctrl.tag);
    out.push_str("\",\"x\":");
    let _ = write!(out, "{:.1}", ctrl.x);
    out.push_str(",\"y\":");
    let _ = write!(out, "{:.1}", ctrl.y);
    out.push_str(",\"w\":");
    let _ = write!(out, "{:.1}", ctrl.w);
    out.push_str(",\"h\":");
    let _ = write!(out, "{:.1}", ctrl.h);
    out.push_str(",\"clickable\":");
    push_bool(out, ctrl.clickable);
    out.push_str(",\"enabled\":");
    push_bool(out, ctrl.enabled);
    out.push_str(",\"selected\":");
    push_opt_bool(out, ctrl.selected);
    out.push_str(",\"toggled\":");
    push_opt_bool(out, ctrl.toggled);
    out.push_str(",\"focused\":");
    push_bool(out, ctrl.focused);
    out.push_str(",\"reachable\":");
    push_bool(out, ctrl.reachable);
    out.push('}');
}

/// Writes the full `GET /desktop/controls` JSON document (`{"controls":[...]}\n`) into `out`
/// with zero heap allocations once `out` has capacity.
pub fn write_controls_json_into(out: &mut String, controls: &[ScreenControlJsonView<'_>]) {
    out.clear();
    out.push_str("{\"controls\":[");
    for (idx, ctrl) in controls.iter().enumerate() {
        write_screen_control_json_into(out, idx, ctrl);
    }
    out.push_str("]}\n");
}

/// Writes live streaming assistant token metrics (`"{tok} tok  |  {t} tok/s  |  {gb} GB/s"`)
/// into `out` with zero heap allocations once `out` has capacity.
pub fn write_llm_stream_meta_into(
    out: &mut String,
    tokens: u64,
    tok_per_sec_x10: u64,
    gb_per_sec_x10: u64,
) {
    out.clear();
    push_u64_dec(out, tokens);
    out.push_str(" tok  |  ");
    push_u64_dec(out, tok_per_sec_x10 / 10);
    out.push('.');
    push_u64_dec(out, tok_per_sec_x10 % 10);
    out.push_str(" tok/s  |  ");
    push_u64_dec(out, gb_per_sec_x10 / 10);
    out.push('.');
    push_u64_dec(out, gb_per_sec_x10 % 10);
    out.push_str(" GB/s");
}

/// Writes completed assistant token metrics including TTFT into `out` with zero heap allocations
/// once `out` has capacity.
pub fn write_llm_finished_meta_into(
    out: &mut String,
    tokens: u64,
    tok_per_sec_x10: u64,
    gb_per_sec_x10: u64,
    ttft_ms: u64,
) {
    write_llm_stream_meta_into(out, tokens, tok_per_sec_x10, gb_per_sec_x10);
    out.push_str("  |  TTFT ");
    push_u64_dec(out, ttft_ms);
    out.push_str("ms");
}

/// Writes hidden tool-thinking status text (`"checking tools... ({tokens} tok)"`) into `out`
/// with zero heap allocations once `out` has capacity.
pub fn write_llm_thinking_meta_into(out: &mut String, tokens: u64) {
    out.clear();
    out.push_str("checking tools... (");
    push_u64_dec(out, tokens);
    out.push_str(" tok)");
}

/// Borrowed summary fields of an active local LLM session for zero-allocation system summary
/// formatting.
#[derive(Clone, Copy, Debug)]
pub struct SessionSummaryView<'a> {
    /// Model display name.
    pub model_name: &'a str,
    /// Architecture label.
    pub model_arch: &'a str,
    /// Resident model footprint in MiB.
    pub model_size_mib: u64,
    /// GGUF parse latency in milliseconds.
    pub parse_ms: u64,
    /// Active backend description.
    pub backend: &'a str,
    /// Whether the model uses routed MoE layers.
    pub is_moe: bool,
    /// Physical layer count.
    pub physical_layers: usize,
    /// Logical layer count.
    pub logical_layers: usize,
    /// Active experts per token.
    pub experts_used: usize,
    /// Total experts per layer.
    pub experts_total: usize,
    /// Prefill worker count.
    pub worker_count: usize,
    /// Decode worker count.
    pub decode_worker_count: usize,
}

/// Writes the compact model name (`"{name} ({size_mib} MiB)"`) into `out` with zero heap
/// allocations once `out` has capacity.
pub fn write_session_model_name_into(out: &mut String, model_name: &str, model_size_mib: u64) {
    out.clear();
    out.push_str(model_name);
    out.push_str(" (");
    push_u64_dec(out, model_size_mib);
    out.push_str(" MiB)");
}

/// Writes the detailed model summary line (including `"  |  {backend}"`) into `out` with zero
/// heap allocations once `out` has capacity.
pub fn write_session_model_detail_into(out: &mut String, view: &SessionSummaryView<'_>) {
    out.clear();
    out.push_str(view.model_name);
    out.push_str(" [");
    out.push_str(view.model_arch);
    out.push_str("]  |  ");
    if view.is_moe {
        push_u64_dec(out, view.physical_layers as u64);
        out.push_str("P/");
        push_u64_dec(out, view.logical_layers as u64);
        out.push_str("L MoE ");
        push_u64_dec(out, view.experts_used as u64);
        out.push('/');
        push_u64_dec(out, view.experts_total as u64);
        out.push_str("  |  ");
        push_u64_dec(out, view.model_size_mib);
        out.push_str(" MiB in 1GiB pages  |  ");
        push_u64_dec(out, view.parse_ms);
        out.push_str(" ms  |  ");
        push_u64_dec(out, view.worker_count as u64);
        out.push_str("c prefill / ");
        push_u64_dec(out, view.decode_worker_count as u64);
        out.push_str("c decode  |  RouteCrack 2.0");
    } else {
        push_u64_dec(out, view.model_size_mib);
        out.push_str(" MiB resident in 1GiB pages  |  parsed in ");
        push_u64_dec(out, view.parse_ms);
        out.push_str(" ms  |  ");
        push_u64_dec(out, view.worker_count as u64);
        out.push_str(" inference P-cores");
    }
    out.push_str("  |  ");
    out.push_str(view.backend);
}

/// Writes the live USB/PS2 input summary string into `out` with zero heap allocations once `out`
/// has capacity.
pub fn write_input_summary_into(out: &mut String, xhci_ctrls: usize, usb_hids: usize) {
    out.clear();
    push_u64_dec(out, xhci_ctrls as u64);
    out.push_str(" xHCI ctrl / ");
    push_u64_dec(out, usb_hids as u64);
    out.push_str(" USB HID + PS/2");
}

/// Writes a loose-escaped tool outcome JSON line into `out` with zero heap allocations once `out`
/// has capacity.
pub fn write_tool_outcome_json_into(
    out: &mut String,
    resolved_name: &str,
    display_line: &str,
    result_text: &str,
) {
    out.clear();
    out.push_str("{\"ok\":true,\"tool\":\"");
    push_json_escape_loose(out, resolved_name);
    out.push_str("\",\"display\":\"");
    push_json_escape_loose(out, display_line);
    out.push_str("\",\"result\":\"");
    push_json_escape_loose(out, result_text);
    out.push_str("\"}\n");
}

/// Writes a CranScript HTTP success JSON line into `out` with zero heap allocations once `out`
/// has capacity.
pub fn write_cranscript_ok_json_into(
    out: &mut String,
    return_val: &str,
    output: &str,
    steps: u64,
    elapsed_us: u64,
    drew_canvas: bool,
) {
    out.clear();
    out.push_str("{\"ok\":true,\"return\":\"");
    push_json_escape_loose(out, return_val);
    out.push_str("\",\"output\":\"");
    push_json_escape_loose(out, output);
    out.push_str("\",\"steps\":");
    push_u64_dec(out, steps);
    out.push_str(",\"elapsed_us\":");
    push_u64_dec(out, elapsed_us);
    out.push_str(",\"drew_canvas\":");
    push_bool(out, drew_canvas);
    out.push_str("}\n");
}

/// Writes `{"ok":true,"message":"..."}\n` using loose JSON escaping into `out` with zero heap
/// allocations once `out` has capacity.
pub fn write_json_ok_message_into(out: &mut String, message: &str) {
    out.clear();
    out.push_str("{\"ok\":true,\"message\":\"");
    push_json_escape_loose(out, message);
    out.push_str("\"}\n");
}

/// Writes `{"ok":false,"error":"..."}\n` using loose JSON escaping into `out` with zero heap
/// allocations once `out` has capacity.
pub fn write_json_err_into(out: &mut String, error: &str) {
    out.clear();
    out.push_str("{\"ok\":false,\"error\":\"");
    push_json_escape_loose(out, error);
    out.push_str("\"}\n");
}

/// Writes `{"error":"...","ok":false}\n` matching `serde_json::json!({ "ok": false, "error": why })`
/// byte-for-byte with strict RFC 8259 escaping and zero heap allocations once `out` has capacity.
pub fn write_json_err_strict_into(out: &mut String, error: &str) {
    out.clear();
    out.push_str("{\"error\":");
    push_json_str_strict(out, error);
    out.push_str(",\"ok\":false}\n");
}

/// Encodes one standard recursive RFC 1035 DNS A-record query packet directly into `out` with
/// zero heap allocations. Rejects empty hostnames, empty labels, labels longer than 63 bytes, or
/// outputs exceeding `out.len()`.
pub fn encode_dns_a_query_into(
    host: &str,
    txid: u16,
    out: &mut [u8],
) -> Result<usize, &'static str> {
    let trimmed = host.trim();
    if trimmed.is_empty() || out.len() < 17 {
        return Err("invalid hostname");
    }
    out[0..2].copy_from_slice(&txid.to_be_bytes());
    out[2..4].copy_from_slice(&0x0100u16.to_be_bytes());
    out[4..6].copy_from_slice(&1u16.to_be_bytes());
    out[6..12].fill(0);

    let mut pos = 12usize;
    let mut name_wire_len = 0usize;
    for label in trimmed.split('.') {
        let len = label.len();
        if len == 0 || len > 63 {
            return Err("invalid hostname");
        }
        // RFC 1035 limits total QNAME wire length (including trailing root 0x00) to 255 bytes.
        let needed_wire = name_wire_len.saturating_add(1).saturating_add(len);
        if needed_wire >= 255 || pos.saturating_add(1 + len + 5) > out.len() {
            return Err("invalid hostname");
        }
        out[pos] = len as u8;
        pos += 1;
        out[pos..pos + len].copy_from_slice(label.as_bytes());
        pos += len;
        name_wire_len = needed_wire;
    }
    out[pos] = 0;
    pos += 1;
    out[pos..pos + 2].copy_from_slice(&1u16.to_be_bytes());
    pos += 2;
    out[pos..pos + 2].copy_from_slice(&1u16.to_be_bytes());
    pos += 2;
    Ok(pos)
}

/// Appends dotted-quad IPv4 text (`a.b.c.d`) into `out` with zero heap allocations once `out` has
/// capacity.
pub fn write_ipv4_dec_into(out: &mut String, ip: [u8; 4]) {
    push_u64_dec(out, u64::from(ip[0]));
    out.push('.');
    push_u64_dec(out, u64::from(ip[1]));
    out.push('.');
    push_u64_dec(out, u64::from(ip[2]));
    out.push('.');
    push_u64_dec(out, u64::from(ip[3]));
}

/// Writes an outbound network client error referencing an IPv4 endpoint (optionally with `:port`)
/// into `out` with zero heap allocations once `out` has capacity.
pub fn write_tcp_endpoint_error_into(
    out: &mut String,
    prefix: &str,
    ip: [u8; 4],
    port: Option<u16>,
) {
    out.clear();
    out.push_str(prefix);
    write_ipv4_dec_into(out, ip);
    if let Some(p) = port {
        out.push(':');
        push_u64_dec(out, u64::from(p));
    }
}

/// Probed NVIDIA PCI device entry for zero-allocation GPU HAL status JSON streaming.
#[derive(Clone, Copy, Debug)]
pub struct GpuHalDeviceRow {
    /// PCI bus number.
    pub bus: u8,
    /// PCI device number.
    pub dev: u8,
    /// PCI function number.
    pub func: u8,
    /// PCI vendor identifier.
    pub vendor_id: u16,
    /// PCI device identifier.
    pub device_id: u16,
    /// Classified GPU architecture.
    pub arch: GpuArch,
    /// GSP-RM class metadata if supported.
    pub classes: Option<GpuClassIds>,
    /// Whether the live kernel compute driver supports this silicon today.
    pub compute_driver_ready: bool,
}

/// Live bare-metal GPU HAL telemetry counters for status JSON streaming.
#[derive(Clone, Copy, Debug)]
pub struct GpuHalStatusSnapshot {
    /// Whether GPU compute/GSP is ready.
    pub ready: bool,
    /// Allocated VRAM in MiB.
    pub vram_used_mib: u64,
    /// Free VRAM in MiB.
    pub vram_free_mib: u64,
    /// Current GPU temperature in Celsius.
    pub temp_c: i32,
    /// Whether the DMA copy engine is idle.
    pub copy_idle: bool,
    /// Number of discovered VirtIO GPU PCI devices.
    pub virtio_gpu_count: usize,
}

fn push_gpu_classes_json(out: &mut String, c: GpuClassIds) {
    out.push_str("{\"gpfifo\":\"");
    push_hex_prefixed(out, u64::from(c.gpfifo), 4);
    out.push_str("\",\"dma\":\"");
    push_hex_prefixed(out, u64::from(c.dma_copy), 4);
    out.push_str("\",\"compute\":\"");
    push_hex_prefixed(out, u64::from(c.compute), 4);
    out.push_str("\",\"gfx3d\":\"");
    push_hex_prefixed(out, u64::from(c.graphics_3d), 4);
    out.push_str("\",\"qmd\":\"v");
    push_u8_2d(out, c.qmd_major);
    out.push('_');
    push_u8_2d(out, c.qmd_minor);
    out.push_str("\",\"sass\":\"");
    push_hex_prefixed(out, u64::from(c.sass_version), 2);
    out.push_str("\"}");
}

/// Writes the full `GET /gpu/hal` status JSON line into `out` with zero intermediate allocations
/// once `out` has capacity.
pub fn write_gpu_hal_status_json_into(
    out: &mut String,
    gsp_rm_version: &str,
    snap: &GpuHalStatusSnapshot,
    devices: &[GpuHalDeviceRow],
    plans: &[ArchDispatchPlan],
    self_check: Result<&HalSelfCheckReport, &str>,
) {
    out.clear();
    out.push_str("{\"gsp_rm\":\"");
    out.push_str(gsp_rm_version);
    out.push_str("\",\"ready\":");
    push_bool(out, snap.ready);
    out.push_str(",\"vram_used_mib\":");
    push_u64_dec(out, snap.vram_used_mib);
    out.push_str(",\"vram_free_mib\":");
    push_u64_dec(out, snap.vram_free_mib);
    out.push_str(",\"temp_c\":");
    push_i64_dec(out, i64::from(snap.temp_c));
    out.push_str(",\"copy_idle\":");
    push_bool(out, snap.copy_idle);
    out.push_str(",\"supported_arches\":[\"sm_75\",\"sm_86\",\"sm_89\"],\"virtio_gpu_count\":");
    push_u64_dec(out, snap.virtio_gpu_count as u64);
    out.push_str(",\"arch_matrix\":[");
    for (i, plan) in plans.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let c = plan.classes;
        out.push_str("{\"arch\":\"");
        out.push_str(plan.arch.name());
        out.push_str("\",\"sm\":");
        push_u64_dec(out, u64::from(plan.arch.sm_number().unwrap_or(0)));
        out.push_str(",\"gpfifo\":\"");
        push_hex_prefixed(out, u64::from(c.gpfifo), 4);
        out.push_str("\",\"dma\":\"");
        push_hex_prefixed(out, u64::from(c.dma_copy), 4);
        out.push_str("\",\"compute\":\"");
        push_hex_prefixed(out, u64::from(c.compute), 4);
        out.push_str("\",\"gfx3d\":\"");
        push_hex_prefixed(out, u64::from(c.graphics_3d), 4);
        out.push_str("\",\"qmd\":\"v");
        push_u8_2d(out, c.qmd_major);
        out.push('_');
        push_u8_2d(out, c.qmd_minor);
        out.push_str("\",\"sass\":\"");
        push_hex_prefixed(out, u64::from(c.sass_version), 2);
        out.push_str("\",\"pcas_sig\":\"");
        push_hex_prefixed(out, u64::from(plan.pcas_signaling_method), 4);
        out.push_str("\",\"max_shmem\":");
        push_u64_dec(out, u64::from(plan.limits.max_shared_mem_bytes));
        out.push_str(",\"live_silicon\":");
        push_bool(out, plan.live_silicon_enabled);
        out.push('}');
    }
    out.push_str("],\"hal_self_check\":");
    match self_check {
        Ok(r) => {
            out.push_str("{\"ok\":true,\"sm86_sass\":\"");
            push_hex_prefixed(out, u64::from(r.sm86_sass_version), 2);
            out.push_str("\",\"sm89_sass\":\"");
            push_hex_prefixed(out, u64::from(r.sm89_sass_version), 2);
            out.push_str("\",\"compute_dwords\":");
            push_u64_dec(out, r.compute_pushbuf_dwords as u64);
            out.push_str(",\"dma_dwords\":");
            push_u64_dec(out, r.dma_pushbuf_dwords as u64);
            out.push('}');
        }
        Err(err) => {
            out.push_str("{\"ok\":false,\"error\":\"");
            out.push_str(err);
            out.push_str("\"}");
        }
    }
    out.push_str(",\"devices\":[");
    for (i, d) in devices.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"pci\":\"");
        push_u8_2x(out, d.bus);
        out.push(':');
        push_u8_2x(out, d.dev);
        out.push('.');
        push_u64_dec(out, u64::from(d.func));
        out.push_str("\",\"vendor\":\"");
        push_hex_prefixed(out, u64::from(d.vendor_id), 4);
        out.push_str("\",\"device\":\"");
        push_hex_prefixed(out, u64::from(d.device_id), 4);
        out.push_str("\",\"arch\":\"");
        out.push_str(d.arch.name());
        out.push_str("\",\"driver_ready\":");
        push_bool(out, d.compute_driver_ready);
        out.push_str(",\"classes\":");
        match d.classes {
            Some(c) => push_gpu_classes_json(out, c),
            None => out.push_str("null"),
        }
        out.push('}');
    }
    out.push_str("]}\n");
}

/// Writes UTC date/time text (`YYYY-MM-DD HH:MM:SS UTC`) into `out` with zero heap allocations
/// once `out` has capacity.
pub fn write_utc_datetime_into(out: &mut String, dt: DateTime) {
    out.clear();
    push_year_4d(out, dt.year);
    out.push('-');
    push_u8_2d(out, dt.month);
    out.push('-');
    push_u8_2d(out, dt.day);
    out.push(' ');
    push_u8_2d(out, dt.hour);
    out.push(':');
    push_u8_2d(out, dt.minute);
    out.push(':');
    push_u8_2d(out, dt.second);
    out.push_str(" UTC");
}

/// Writes the menu-bar clock text (`"--:--"` or `"Wed Dec 23   14:05[ UTC]"`) into `out` with zero
/// heap allocations once `out` has capacity.
pub fn write_menu_clock_text_into(
    out: &mut String,
    unix: Option<i64>,
    zone: Zone,
    style: ClockStyle,
) {
    out.clear();
    let Some(u) = unix else {
        out.push_str("--:--");
        return;
    };
    let dt = DateTime::local(u, zone);
    append_short_date(out, &dt);
    out.push_str("   ");
    append_clock_time(out, &dt, style);
    if zone == Zone::UTC {
        out.push_str(" UTC");
    }
}

/// Writes the city + UTC offset text (`"UTC"` or `"Tokyo, UTC+9"`) into `out` with zero heap
/// allocations once `out` has capacity.
pub fn write_zone_label_into(out: &mut String, zone: Zone, unix_secs: i64) {
    if zone == Zone::UTC {
        out.clear();
        out.push_str("UTC");
        return;
    }
    zone.write_city(out);
    out.push_str(", ");
    append_offset_text(out, zone.offset(unix_secs));
}

/// Borrowed snapshot for zero-allocation `GET /time` JSON serialization.
#[derive(Clone, Copy, Debug)]
pub struct LocalTimeStatusSnapshot<'a> {
    /// Current kernel Unix timestamp in seconds if known.
    pub unix: Option<i64>,
    /// Current hardware RTC Unix timestamp in seconds if valid.
    pub rtc_unix: Option<i64>,
    /// Kernel build Unix timestamp floor.
    pub built: i64,
    /// Whether an SNTP server sample has been accepted.
    pub synced: bool,
    /// Total accepted SNTP sync count.
    pub syncs: u32,
    /// Total rejected SNTP reply datagrams.
    pub rejected: u32,
    /// Stratum of the active SNTP sample.
    pub stratum: Option<u8>,
    /// Round-trip delay in milliseconds of the active SNTP sample.
    pub delay_ms: Option<u64>,
    /// Hostname/IP of the active SNTP server.
    pub server: Option<&'a str>,
    /// Active desktop time zone.
    pub zone: Zone,
    /// Active clock display style (`24h` or `12h`).
    pub clock_style: ClockStyle,
}

/// Writes `GET /time` JSON matching `serde_json::json!` alphabetical key order and strict RFC 8259
/// escaping byte-for-byte with zero heap allocations once `out` has capacity.
pub fn write_local_time_status_json_into(out: &mut String, snap: &LocalTimeStatusSnapshot<'_>) {
    out.clear();
    out.push_str("{\"built\":");
    push_i64_dec(out, snap.built);
    out.push_str(",\"clock\":\"");
    match snap.unix {
        Some(u) => {
            let dt = DateTime::local(u, snap.zone);
            append_short_date(out, &dt);
            out.push_str("   ");
            append_clock_time(out, &dt, snap.clock_style);
            if snap.zone == Zone::UTC {
                out.push_str(" UTC");
            }
        }
        None => out.push_str("--:--"),
    }
    out.push_str("\",\"delay_ms\":");
    push_opt_u64(out, snap.delay_ms);
    out.push_str(",\"ok\":true,\"rejected\":");
    push_u64_dec(out, u64::from(snap.rejected));
    out.push_str(",\"rtc_unix\":");
    push_opt_i64(out, snap.rtc_unix);
    out.push_str(",\"server\":");
    push_opt_json_str_strict(out, snap.server);
    out.push_str(",\"stratum\":");
    push_opt_u64(out, snap.stratum.map(u64::from));
    out.push_str(",\"synced\":");
    push_bool(out, snap.synced);
    out.push_str(",\"syncs\":");
    push_u64_dec(out, u64::from(snap.syncs));
    out.push_str(",\"unix\":");
    push_opt_i64(out, snap.unix);
    out.push_str(",\"zone\":");
    push_json_str_strict(out, snap.zone.name());
    out.push('}');
}

/// Appends `,"candidate_verdict":<verdict>}\n` onto `comp_json` in place without allocating an
/// extra intermediate JSON copy. Leaves `comp_json` untouched if it does not end with `}`.
pub fn merge_boot_compare_verdict_json_into(
    comp_json: &mut String,
    verdict_json: &str,
) -> Result<(), &'static str> {
    let trimmed = comp_json.trim_end();
    let Some(prefix) = trimmed.strip_suffix('}') else {
        return Err("malformed comparison JSON");
    };
    let prefix_len = prefix.len();
    let verdict_trimmed = verdict_json.trim_end();
    comp_json.truncate(prefix_len);
    comp_json.reserve(22 + verdict_trimmed.len());
    comp_json.push_str(",\"candidate_verdict\":");
    comp_json.push_str(verdict_trimmed);
    comp_json.push_str("}\n");
    Ok(())
}

fn push_flight_report_json(out: &mut String, r: FlightSelftestReport) {
    out.push_str("{\"boot_loop_safe_mode_verified\":");
    push_bool(out, r.boot_loop_safe_mode_verified);
    out.push_str(",\"healthy_dwell_reset_verified\":");
    push_bool(out, r.healthy_dwell_reset_verified);
    out.push_str(",\"pii_scrubbing_verified\":");
    push_bool(out, r.pii_scrubbing_verified);
    out.push_str(",\"ring_dropped\":");
    push_u64_dec(out, r.ring_dropped);
    out.push_str(",\"ring_events_recorded\":");
    push_u64_dec(out, r.ring_events_recorded);
    out.push_str(",\"ring_retained\":");
    push_u64_dec(out, r.ring_retained as u64);
    out.push_str(",\"spaced_crashes_no_false_safe_mode\":");
    push_bool(out, r.spaced_crashes_no_false_safe_mode);
    out.push_str(",\"two_bank_recovery_verified\":");
    push_bool(out, r.two_bank_recovery_verified);
    out.push('}');
}

/// Borrowed view of kernel flight recorder state for zero-allocation status JSON streaming.
#[derive(Clone, Copy, Debug)]
pub struct FlightRecorderStatusView<'a> {
    /// Flight recorder schema version.
    pub version: u32,
    /// Fixed ring buffer slot capacity.
    pub ring_capacity: usize,
    /// Two-bank persistent store paths.
    pub banks: [&'a str; 2],
    /// Whether Safe Mode is active for the current boot.
    pub safe_mode_active: bool,
    /// Active boot-loop Safe-Mode policy.
    pub policy: SafeModePolicy,
    /// Sanitized post-mortem summary.
    pub summary: &'a SanitizedPostMortem,
    /// Newest retained flight events in chronological order.
    pub recent_events: &'a [FlightEvent],
    /// Total selftest runs executed since boot.
    pub selftest_runs: u64,
    /// Most recent selftest report, if any.
    pub last_report: Option<FlightSelftestReport>,
}

/// Writes `GET /diagnostics/flight-recorder/status` JSON matching `serde_json::json!`
/// alphabetical key order byte-for-byte with zero heap allocations once `out` has capacity.
pub fn write_flight_recorder_status_json_into(
    out: &mut String,
    view: &FlightRecorderStatusView<'_>,
) {
    out.clear();
    out.push_str("{\"banks\":[");
    push_json_str_strict(out, view.banks[0]);
    out.push(',');
    push_json_str_strict(out, view.banks[1]);
    out.push_str("],\"ok\":true,\"policy\":{\"stability_dwell_us\":");
    push_u64_dec(out, view.policy.stability_dwell_us);
    out.push_str(",\"unclean_streak_threshold\":");
    push_u64_dec(out, u64::from(view.policy.unclean_streak_threshold));
    out.push_str(",\"window_secs\":");
    push_u64_dec(out, view.policy.window_secs);
    out.push_str("},\"recent_events\":[");
    for (i, e) in view.recent_events.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"arg0\":");
        push_u64_dec(out, e.arg0);
        out.push_str(",\"arg1\":");
        push_u64_dec(out, e.arg1);
        out.push_str(",\"code\":");
        push_u64_dec(out, u64::from(e.code));
        out.push_str(",\"cpu_id\":");
        push_u64_dec(out, u64::from(e.cpu_id));
        out.push_str(",\"kind\":");
        push_json_str_strict(out, e.kind.as_str());
        out.push_str(",\"seq\":");
        push_u64_dec(out, e.seq);
        out.push_str(",\"uptime_us\":");
        push_u64_dec(out, e.uptime_us);
        out.push('}');
    }
    out.push_str("],\"ring_capacity\":");
    push_u64_dec(out, view.ring_capacity as u64);
    out.push_str(",\"safe_mode_active\":");
    push_bool(out, view.safe_mode_active);
    out.push_str(",\"selftest\":{\"last\":");
    match view.last_report {
        Some(r) => push_flight_report_json(out, r),
        None => out.push_str("null"),
    }
    out.push_str(",\"runs\":");
    push_u64_dec(out, view.selftest_runs);
    out.push_str("},\"summary\":{\"boot_id\":");
    push_u64_dec(out, view.summary.last_boot_id);
    out.push_str(",\"dropped_events_before_wrap\":");
    push_u64_dec(out, view.summary.dropped_events_before_wrap);
    out.push_str(",\"gpu_fault_event_count\":");
    push_u64_dec(out, u64::from(view.summary.gpu_fault_event_count));
    out.push_str(",\"last_completed_outcome\":");
    push_opt_json_str_strict(out, view.summary.last_completed_outcome.map(|o| o.as_str()));
    out.push_str(",\"last_completed_tag\":");
    push_json_str_strict(out, &view.summary.last_completed_tag);
    out.push_str(",\"panic_event_count\":");
    push_u64_dec(out, u64::from(view.summary.panic_event_count));
    out.push_str(",\"retained_event_count\":");
    push_u64_dec(out, u64::from(view.summary.retained_event_count));
    out.push_str(",\"unclean_streak\":");
    push_u64_dec(out, u64::from(view.summary.unclean_streak));
    out.push_str(",\"watchdog_event_count\":");
    push_u64_dec(out, u64::from(view.summary.watchdog_event_count));
    out.push_str("},\"version\":");
    push_u64_dec(out, u64::from(view.version));
    out.push_str("}\n");
}

/// Writes `POST /diagnostics/flight-recorder/selftest` JSON matching `serde_json::json!`
/// alphabetical key order byte-for-byte with zero heap allocations once `out` has capacity.
pub fn write_flight_recorder_selftest_json_into(
    out: &mut String,
    version: u32,
    selftest_runs: u64,
    report: FlightSelftestReport,
) {
    out.clear();
    out.push_str("{\"ok\":true,\"report\":");
    push_flight_report_json(out, report);
    out.push_str(",\"selftest_runs\":");
    push_u64_dec(out, selftest_runs);
    out.push_str(",\"version\":");
    push_u64_dec(out, u64::from(version));
    out.push_str("}\n");
}

/// Writes a singular/plural counted UI label (`"1 item"`, `"3 items"`) into `out` with zero heap
/// allocations once `out` has capacity.
pub fn write_counted_label_into(out: &mut String, number: usize, one: &str, many: &str) {
    out.clear();
    push_u64_dec(out, number as u64);
    out.push(' ');
    out.push_str(if number == 1 { one } else { many });
}

/// Writes a pop-up menu choice tag (`"choice:{index}"`) into `out` with zero heap allocations
/// once `out` has capacity.
pub fn write_choice_tag_into(out: &mut String, index: usize) {
    out.clear();
    out.push_str("choice:");
    push_u64_dec(out, index as u64);
}

/// Writes a suffixed control tag (`"{tag}{suffix}"`) into `out` with zero heap allocations once
/// `out` has capacity.
pub fn write_suffixed_tag_into(out: &mut String, tag: &str, suffix: &str) {
    out.clear();
    out.push_str(tag);
    out.push_str(suffix);
}
