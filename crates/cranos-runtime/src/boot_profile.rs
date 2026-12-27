#![forbid(unsafe_code)]
//! Boot-time model selection, inference profile, fallback policy, readiness milestones,
//! and queued/cancellable first-prompt state.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;
use cranos_boot_info::slots::LoaderTiming;
use cranos_boot_info::timing::elapsed_us;

/// Requested inference execution backend for a configured or API-loaded model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PreferredBackend {
    /// Attach GPU when compute is ready and the model is supported; otherwise fall back per policy.
    #[default]
    Auto,
    /// Require or prefer GPU compute; failure behavior is governed by [`FallbackPolicy`].
    Gpu,
    /// Run strictly on CPU without uploading weights to GPU VRAM.
    Cpu,
}

impl PreferredBackend {
    /// Parses a case-insensitive backend selector (`auto`, `gpu`, `cpu`).
    pub fn parse(raw: &str) -> Result<Self, &'static str> {
        match raw.trim() {
            s if s.eq_ignore_ascii_case("auto") => Ok(Self::Auto),
            s if s.eq_ignore_ascii_case("gpu") => Ok(Self::Gpu),
            s if s.eq_ignore_ascii_case("cpu") => Ok(Self::Cpu),
            _ => Err("Invalid backend in MODEL.CFG (expected auto, gpu, or cpu)"),
        }
    }

    /// Stable lowercase label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gpu => "gpu",
            Self::Cpu => "cpu",
        }
    }
}

/// Policy when GPU inference is unavailable or fails during session creation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FallbackPolicy {
    /// Fall back to CPU and publish an explicit `fallback_reason`.
    #[default]
    Cpu,
    /// Refuse silent CPU fallback when `backend=gpu` cannot attach GPU compute.
    Fail,
}

impl FallbackPolicy {
    /// Parses a case-insensitive fallback policy (`cpu`, `fail`).
    pub fn parse(raw: &str) -> Result<Self, &'static str> {
        match raw.trim() {
            s if s.eq_ignore_ascii_case("cpu") => Ok(Self::Cpu),
            s if s.eq_ignore_ascii_case("fail") => Ok(Self::Fail),
            _ => Err("Invalid fallback in MODEL.CFG (expected cpu or fail)"),
        }
    }

    /// Stable lowercase label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Fail => "fail",
        }
    }
}

/// Inference profile and UI policy parsed from `MODEL.CFG` or HTTP model-load options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootProfile {
    pub backend: PreferredBackend,
    pub fallback: FallbackPolicy,
    pub thinking: Option<bool>,
    pub tools: Option<bool>,
    pub open_chat: bool,
}

impl Default for BootProfile {
    fn default() -> Self {
        Self::new()
    }
}

impl BootProfile {
    /// Default boot profile (`auto` backend, `cpu` fallback, auto-open Chat on configured boot).
    pub const fn new() -> Self {
        Self {
            backend: PreferredBackend::Auto,
            fallback: FallbackPolicy::Cpu,
            thinking: None,
            tools: None,
            open_chat: true,
        }
    }

    /// Default profile for headless HTTP activation (`open_chat = false`).
    pub const fn headless() -> Self {
        Self {
            open_chat: false,
            ..Self::new()
        }
    }
}

/// Resolved boot-time model activation plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BootModelPlan {
    /// Unconfigured boot: stay in manual recovery/chooser mode without auto-loading a model.
    Manual,
    /// UEFI firmware preloaded a GGUF into RAM (takes precedence over `MODEL.CFG`).
    Preloaded(BootProfile),
    /// Configured `MODEL.CFG` resolved uniquely to `index` in the discovered model catalog.
    Discovered { index: usize, profile: BootProfile },
}

fn parse_bool_flag(raw: &str) -> Result<bool, &'static str> {
    let t = raw.trim();
    if t.eq_ignore_ascii_case("on") || t.eq_ignore_ascii_case("true") || t == "1" {
        Ok(true)
    } else if t.eq_ignore_ascii_case("off") || t.eq_ignore_ascii_case("false") || t == "0" {
        Ok(false)
    } else {
        Err("Invalid boolean option in MODEL.CFG")
    }
}

/// Parses `MODEL.CFG` bytes into borrowed `(model_path, BootProfile)` without allocating.
///
/// Accepts either a single bare model path line (legacy format) or newline-separated `key=value`
/// entries (`model`, `backend`, `fallback`, `thinking`, `tools`, `open_chat`), rejecting empty,
/// oversized, non-UTF-8, duplicate, or unknown entries.
pub fn parse_model_cfg_ref<'a>(
    bytes: &'a [u8],
) -> Result<(Option<&'a str>, BootProfile), &'static str> {
    if bytes.len() > 1024 {
        return Err("Expected one model path in MODEL.CFG");
    }
    let text = core::str::from_utf8(bytes).map_err(|_| "Invalid UTF-8 in MODEL.CFG")?;
    if text
        .chars()
        .any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
    {
        return Err("Expected one model path in MODEL.CFG");
    }

    let mut model: Option<&'a str> = None;
    let mut profile = BootProfile::new();
    let mut saw_backend = false;
    let mut saw_fallback = false;
    let mut saw_thinking = false;
    let mut saw_tools = false;
    let mut saw_open_chat = false;
    let mut saw_any = false;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        saw_any = true;
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim();
            let val = v.trim();
            match key {
                "model" => {
                    if model.is_some() || val.is_empty() {
                        return Err("Expected one model path in MODEL.CFG");
                    }
                    model = Some(val);
                }
                "backend" => {
                    if saw_backend {
                        return Err("Duplicate backend in MODEL.CFG");
                    }
                    profile.backend = PreferredBackend::parse(val)?;
                    saw_backend = true;
                }
                "fallback" => {
                    if saw_fallback {
                        return Err("Duplicate fallback in MODEL.CFG");
                    }
                    profile.fallback = FallbackPolicy::parse(val)?;
                    saw_fallback = true;
                }
                "thinking" => {
                    if saw_thinking {
                        return Err("Duplicate thinking in MODEL.CFG");
                    }
                    profile.thinking = Some(parse_bool_flag(val)?);
                    saw_thinking = true;
                }
                "tools" => {
                    if saw_tools {
                        return Err("Duplicate tools in MODEL.CFG");
                    }
                    profile.tools = Some(parse_bool_flag(val)?);
                    saw_tools = true;
                }
                "open_chat" => {
                    if saw_open_chat {
                        return Err("Duplicate open_chat in MODEL.CFG");
                    }
                    profile.open_chat = parse_bool_flag(val)?;
                    saw_open_chat = true;
                }
                _ => return Err("Unknown key in MODEL.CFG"),
            }
        } else {
            if model.is_some() {
                return Err("Expected one model path in MODEL.CFG");
            }
            model = Some(line);
        }
    }

    if !saw_any {
        return Err("Expected one model path in MODEL.CFG");
    }
    Ok((model, profile))
}

/// Parses `MODEL.CFG` bytes into `(model_path, BootProfile)`.
///
/// Accepts either a single bare model path line (legacy format) or newline-separated `key=value`
/// entries (`model`, `backend`, `fallback`, `thinking`, `tools`, `open_chat`), rejecting empty,
/// oversized, non-UTF-8, duplicate, or unknown entries.
pub fn parse_model_cfg(bytes: &[u8]) -> Result<(Option<String>, BootProfile), &'static str> {
    let (model, profile) = parse_model_cfg_ref(bytes)?;
    Ok((model.map(String::from), profile))
}

/// Resolves boot-time model activation from firmware preload, optional `MODEL.CFG`, and exact
/// discovered model paths. Firmware preload always takes precedence over `MODEL.CFG`.
pub fn resolve_boot_config(
    preloaded: bool,
    config: Option<&[u8]>,
    paths: impl Iterator<Item = impl AsRef<str>>,
) -> Result<BootModelPlan, &'static str> {
    if preloaded {
        let profile = match config {
            Some(bytes) => parse_model_cfg_ref(bytes)?.1,
            None => BootProfile::new(),
        };
        return Ok(BootModelPlan::Preloaded(profile));
    }
    let Some(bytes) = config else {
        return Ok(BootModelPlan::Manual);
    };
    let (model, profile) = parse_model_cfg_ref(bytes)?;
    let Some(path) = model else {
        return Err("Expected one model path in MODEL.CFG");
    };
    let mut matches = paths.enumerate().filter(|(_, p)| p.as_ref() == path);
    let (index, _) = matches.next().ok_or("Configured model unavailable")?;
    if matches.next().is_some() {
        return Err("Ambiguous configured model");
    }
    Ok(BootModelPlan::Discovered { index, profile })
}

/// Enforces `profile.fallback` after GPU attachment has been attempted.
pub fn enforce_fallback_policy(
    profile: BootProfile,
    gpu_attached: bool,
    fallback_reason: Option<&'static str>,
) -> Result<(), &'static str> {
    if profile.backend == PreferredBackend::Gpu
        && profile.fallback == FallbackPolicy::Fail
        && !gpu_attached
    {
        return Err(fallback_reason.unwrap_or("gpu_required_by_profile"));
    }
    Ok(())
}

/// Separate boot-readiness milestones reported via serial logs and `GET /health`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BootMilestones {
    pub desktop_interactive_ms: Option<u64>,
    pub model_ready_ms: Option<u64>,
    pub tools_ready_ms: Option<u64>,
    pub first_token_ms: Option<u64>,
    pub load_cancelled: bool,
    pub recovery_reason: Option<String>,
}

impl BootMilestones {
    /// Creates an empty milestone record.
    pub const fn new() -> Self {
        Self {
            desktop_interactive_ms: None,
            model_ready_ms: None,
            tools_ready_ms: None,
            first_token_ms: None,
            load_cancelled: false,
            recovery_reason: None,
        }
    }

    /// Records the first interactive desktop frame milestone (monotonic; set once).
    pub fn mark_desktop_interactive(&mut self, ms: u64) {
        if self.desktop_interactive_ms.is_none() {
            self.desktop_interactive_ms = Some(ms);
        }
    }

    /// Records model readiness (and tool readiness when supported) and clears recovery state.
    pub fn mark_model_ready(&mut self, ms: u64, tools_ready: bool) {
        self.model_ready_ms = Some(ms);
        self.tools_ready_ms = tools_ready.then_some(ms);
        self.load_cancelled = false;
        self.recovery_reason = None;
    }

    /// Clears active model readiness when the model is unloaded.
    pub fn mark_model_unloaded(&mut self) {
        self.model_ready_ms = None;
        self.tools_ready_ms = None;
    }

    /// Records the first emitted token milestone (set once per boot).
    pub fn mark_first_token(&mut self, ms: u64) {
        if self.first_token_ms.is_none() {
            self.first_token_ms = Some(ms);
        }
    }

    /// Records a boot/load recovery or cancellation reason without entering a retry loop.
    pub fn mark_recovery(&mut self, reason: impl Into<String>, cancelled: bool) {
        self.load_cancelled = cancelled;
        self.recovery_reason = Some(reason.into());
    }

    /// Records a boot/load recovery or cancellation reason reusing any existing string buffer.
    pub fn mark_recovery_str(&mut self, reason: &str, cancelled: bool) {
        self.load_cancelled = cancelled;
        match &mut self.recovery_reason {
            Some(buf) => {
                buf.clear();
                buf.push_str(reason);
            }
            None => {
                self.recovery_reason = Some(String::from(reason));
            }
        }
    }
}

/// Single-slot queued prompt accepted by the recovery UI while a model streams from storage.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LoadPromptQueue {
    queued: Option<String>,
}

impl LoadPromptQueue {
    /// Creates an empty queue.
    pub const fn new() -> Self {
        Self { queued: None }
    }

    /// Queues one trimmed non-empty prompt while a model load is underway.
    /// Rejects a second prompt while one is already queued so the first is never silently overwritten.
    pub fn enqueue(&mut self, prompt: &str) -> Result<(), &'static str> {
        let trimmed = prompt.trim();
        if trimmed.is_empty() {
            return Err("empty prompt");
        }
        if self.queued.is_some() {
            return Err("a prompt is already queued");
        }
        self.queued = Some(String::from(trimmed));
        Ok(())
    }

    /// Cancels any queued prompt (returns `true` if a queued prompt was discarded).
    pub fn cancel(&mut self) -> bool {
        self.queued.take().is_some()
    }

    /// Takes the queued prompt once the model becomes ready.
    pub fn take_ready(&mut self) -> Option<String> {
        self.queued.take()
    }

    /// Returns the currently queued prompt if any.
    pub fn peek(&self) -> Option<&str> {
        self.queued.as_deref()
    }
}

/// Target end-to-end cold-boot budget from UEFI entry to first interactive pixel (ms).
pub const COLD_BOOT_TARGET_MS: u64 = 1500;

/// Raw invariant-TSC milestone snapshot captured during boot and async post-frame readiness.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawBootTrace {
    pub clock_source: String,
    pub tsc_hz: u64,
    pub has_efi_handoff: bool,
    pub base_tsc: u64,
    pub kernel_entry_tsc: u64,
    pub uefi_timing: Option<LoaderTiming>,
    pub phases: Vec<(&'static str, u64)>,
    pub nic_link_tsc: Option<u64>,
    pub ipv4_ready_tsc: Option<u64>,
    pub dhcp_ready_tsc: Option<u64>,
    pub dns_configured_tsc: Option<u64>,
    pub dns_resolved_tsc: Option<u64>,
    pub snapshot_store_ready_tsc: Option<u64>,
    pub snapshot_ready_tsc: Option<u64>,
    pub snapshot_label: Option<String>,
    pub zygote_ready_tsc: Option<u64>,
    pub first_app_pixel_tsc: Option<u64>,
}

/// Single ordered stage sample relative to `base_tsc` (EFI entry when present, else kernel entry).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootPhaseUs {
    pub name: String,
    pub at_us: u64,
    pub delta_us: u64,
}

/// End-to-end cold-boot milestones (`efi_entry -> kernel_entry -> smp -> frame -> net -> snapshot/zygote -> first app pixel`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColdBootMilestones {
    pub efi_entry_us: Option<u64>,
    pub uefi_gop_us: Option<u64>,
    pub uefi_esp_us: Option<u64>,
    pub uefi_kernel_load_us: Option<u64>,
    pub uefi_paging_us: Option<u64>,
    pub uefi_exit_us: Option<u64>,
    pub kernel_entry_us: u64,
    pub smp_ready_us: Option<u64>,
    pub first_desktop_frame_us: Option<u64>,
    pub nic_link_us: Option<u64>,
    pub ipv4_ready_us: Option<u64>,
    pub dhcp_ready_us: Option<u64>,
    pub dns_configured_us: Option<u64>,
    pub dns_resolved_us: Option<u64>,
    pub dns_ready_us: Option<u64>,
    pub snapshot_store_ready_us: Option<u64>,
    pub snapshot_ready_us: Option<u64>,
    pub zygote_ready_us: Option<u64>,
    pub first_app_pixel_us: Option<u64>,
    pub ready_us: Option<u64>,
}

/// Derived durations (in microseconds) across major cold-boot stage transitions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageDurationsUs {
    pub efi_total_us: Option<u64>,
    pub uefi_to_kernel_entry_us: Option<u64>,
    pub kernel_to_smp_us: Option<u64>,
    pub smp_to_first_desktop_frame_us: Option<u64>,
    pub efi_to_first_desktop_frame_us: Option<u64>,
    pub nic_link_to_dhcp_us: Option<u64>,
    pub efi_to_snapshot_ready_us: Option<u64>,
    pub efi_to_zygote_ready_us: Option<u64>,
    pub efi_to_first_app_pixel_us: Option<u64>,
}

/// Structured cold-boot stage breakdown exposed by `/boot/trace`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColdBootTrace {
    pub clock_source: String,
    pub tsc_hz: u64,
    pub has_efi_handoff: bool,
    pub target_first_pixel_ms: u64,
    pub uefi_to_first_frame_ms: Option<u64>,
    pub within_1500ms_target: Option<bool>,
    pub snapshot_label: Option<String>,
    pub milestones: ColdBootMilestones,
    pub stage_durations_us: StageDurationsUs,
    pub phases: Vec<BootPhaseUs>,
}

fn diff_checked(start: Option<u64>, end: Option<u64>) -> Option<u64> {
    match (start, end) {
        (Some(s), Some(e)) => e.checked_sub(s),
        _ => None,
    }
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    if !s.bytes().any(|b| b < 0x20 || b == b'"' || b == b'\\') {
        out.push_str(s);
        out.push('"');
        return;
    }
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_opt_u64(out: &mut String, v: Option<u64>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

fn opt_bool_json(v: Option<bool>) -> &'static str {
    match v {
        Some(true) => "true",
        Some(false) => "false",
        None => "null",
    }
}

fn write_phase_json(out: &mut String, first: &mut bool, name: &str, at_us: u64, delta_us: u64) {
    if !*first {
        out.push(',');
    }
    *first = false;
    out.push_str("{\"name\":");
    push_json_str(out, name);
    let _ = write!(out, ",\"at_us\":{at_us},\"delta_us\":{delta_us}}}");
}

struct TraceMetrics {
    uefi_gop_us: Option<u64>,
    uefi_esp_us: Option<u64>,
    uefi_kernel_load_us: Option<u64>,
    uefi_paging_us: Option<u64>,
    uefi_exit_us: Option<u64>,
    kernel_entry_us: u64,
    uefi_to_first_frame_ms: Option<u64>,
    within_1500ms_target: Option<bool>,
    milestones: ColdBootMilestones,
    stage_durations_us: StageDurationsUs,
}

fn compute_trace_metrics(raw: &RawBootTrace) -> TraceMetrics {
    let base = raw.base_tsc;
    let hz = raw.tsc_hz.max(1);
    let to_us = |tsc: u64| elapsed_us(base, tsc, hz);
    let opt_us = |tsc: Option<u64>| tsc.and_then(|t| elapsed_us(base, t, hz));

    let (uefi_gop_us, uefi_esp_us, uefi_kernel_load_us, uefi_paging_us, uefi_exit_us) =
        if let Some(u) = raw.uefi_timing.filter(|_| raw.has_efi_handoff) {
            (
                to_us(u.gop),
                to_us(u.esp),
                to_us(u.kernel),
                to_us(u.paging),
                to_us(u.exit),
            )
        } else {
            (None, None, None, None, None)
        };

    let kernel_entry_us = to_us(raw.kernel_entry_tsc).unwrap_or(0);
    let mut smp_ready_us = None;
    let mut first_desktop_frame_us = None;
    let mut ready_us = None;

    for &(name, tsc) in &raw.phases {
        let Some(us) = to_us(tsc) else { continue };
        match name {
            "smp" if smp_ready_us.is_none() => smp_ready_us = Some(us),
            "frame" if first_desktop_frame_us.is_none() => first_desktop_frame_us = Some(us),
            "ready" if ready_us.is_none() => ready_us = Some(us),
            _ => {}
        }
    }

    let efi_entry_us = raw.has_efi_handoff.then_some(0);
    let nic_link_us = opt_us(raw.nic_link_tsc);
    let ipv4_ready_us = opt_us(raw.ipv4_ready_tsc);
    let dhcp_ready_us = opt_us(raw.dhcp_ready_tsc);
    let dns_configured_us = opt_us(raw.dns_configured_tsc);
    let dns_resolved_us = opt_us(raw.dns_resolved_tsc);
    let dns_ready_us = dns_resolved_us.or(dns_configured_us);
    let snapshot_store_ready_us = opt_us(raw.snapshot_store_ready_tsc);
    let snapshot_ready_us = opt_us(raw.snapshot_ready_tsc);
    let zygote_ready_us = opt_us(raw.zygote_ready_tsc);
    let first_app_pixel_us = opt_us(raw.first_app_pixel_tsc);

    let milestones = ColdBootMilestones {
        efi_entry_us,
        uefi_gop_us,
        uefi_esp_us,
        uefi_kernel_load_us,
        uefi_paging_us,
        uefi_exit_us,
        kernel_entry_us,
        smp_ready_us,
        first_desktop_frame_us,
        nic_link_us,
        ipv4_ready_us,
        dhcp_ready_us,
        dns_configured_us,
        dns_resolved_us,
        dns_ready_us,
        snapshot_store_ready_us,
        snapshot_ready_us,
        zygote_ready_us,
        first_app_pixel_us,
        ready_us,
    };

    let stage_durations_us = StageDurationsUs {
        efi_total_us: diff_checked(efi_entry_us, uefi_exit_us),
        uefi_to_kernel_entry_us: diff_checked(uefi_exit_us, Some(kernel_entry_us)),
        kernel_to_smp_us: diff_checked(Some(kernel_entry_us), smp_ready_us),
        smp_to_first_desktop_frame_us: diff_checked(smp_ready_us, first_desktop_frame_us),
        efi_to_first_desktop_frame_us: diff_checked(efi_entry_us, first_desktop_frame_us),
        nic_link_to_dhcp_us: diff_checked(nic_link_us, dhcp_ready_us),
        efi_to_snapshot_ready_us: diff_checked(efi_entry_us, snapshot_ready_us),
        efi_to_zygote_ready_us: diff_checked(efi_entry_us, zygote_ready_us),
        efi_to_first_app_pixel_us: diff_checked(efi_entry_us, first_app_pixel_us),
    };

    let uefi_to_first_frame_ms = if raw.has_efi_handoff {
        first_desktop_frame_us.map(|us| us / 1000)
    } else {
        None
    };
    let within_1500ms_target = uefi_to_first_frame_ms.map(|ms| ms < COLD_BOOT_TARGET_MS);

    TraceMetrics {
        uefi_gop_us,
        uefi_esp_us,
        uefi_kernel_load_us,
        uefi_paging_us,
        uefi_exit_us,
        kernel_entry_us,
        uefi_to_first_frame_ms,
        within_1500ms_target,
        milestones,
        stage_durations_us,
    }
}

struct TraceJsonHeader<'a> {
    clock_source: &'a str,
    tsc_hz: u64,
    has_efi_handoff: bool,
    target_first_pixel_ms: u64,
    uefi_to_first_frame_ms: Option<u64>,
    within_1500ms_target: Option<bool>,
    snapshot_label: Option<&'a str>,
    milestones: &'a ColdBootMilestones,
    stage_durations_us: &'a StageDurationsUs,
}

fn write_trace_prefix_json(out: &mut String, header: &TraceJsonHeader<'_>) {
    out.push_str("{\"clock_source\":");
    push_json_str(out, header.clock_source);
    let _ = write!(
        out,
        ",\"tsc_hz\":{},\"has_efi_handoff\":{},\"target_first_pixel_ms\":{},\"uefi_to_first_frame_ms\":",
        header.tsc_hz, header.has_efi_handoff, header.target_first_pixel_ms,
    );
    write_opt_u64(out, header.uefi_to_first_frame_ms);
    let _ = write!(
        out,
        ",\"within_1500ms_target\":{},\"snapshot_label\":",
        opt_bool_json(header.within_1500ms_target),
    );
    match header.snapshot_label {
        Some(label) => push_json_str(out, label),
        None => out.push_str("null"),
    }

    let m = header.milestones;
    let d = header.stage_durations_us;
    out.push_str(",\"milestones\":{\"efi_entry_us\":");
    write_opt_u64(out, m.efi_entry_us);
    out.push_str(",\"uefi_gop_us\":");
    write_opt_u64(out, m.uefi_gop_us);
    out.push_str(",\"uefi_esp_us\":");
    write_opt_u64(out, m.uefi_esp_us);
    out.push_str(",\"uefi_kernel_load_us\":");
    write_opt_u64(out, m.uefi_kernel_load_us);
    out.push_str(",\"uefi_paging_us\":");
    write_opt_u64(out, m.uefi_paging_us);
    out.push_str(",\"uefi_exit_us\":");
    write_opt_u64(out, m.uefi_exit_us);
    let _ = write!(out, ",\"kernel_entry_us\":{}", m.kernel_entry_us);
    out.push_str(",\"smp_ready_us\":");
    write_opt_u64(out, m.smp_ready_us);
    out.push_str(",\"first_desktop_frame_us\":");
    write_opt_u64(out, m.first_desktop_frame_us);
    out.push_str(",\"nic_link_us\":");
    write_opt_u64(out, m.nic_link_us);
    out.push_str(",\"ipv4_ready_us\":");
    write_opt_u64(out, m.ipv4_ready_us);
    out.push_str(",\"dhcp_ready_us\":");
    write_opt_u64(out, m.dhcp_ready_us);
    out.push_str(",\"dns_configured_us\":");
    write_opt_u64(out, m.dns_configured_us);
    out.push_str(",\"dns_resolved_us\":");
    write_opt_u64(out, m.dns_resolved_us);
    out.push_str(",\"dns_ready_us\":");
    write_opt_u64(out, m.dns_ready_us);
    out.push_str(",\"snapshot_store_ready_us\":");
    write_opt_u64(out, m.snapshot_store_ready_us);
    out.push_str(",\"snapshot_ready_us\":");
    write_opt_u64(out, m.snapshot_ready_us);
    out.push_str(",\"zygote_ready_us\":");
    write_opt_u64(out, m.zygote_ready_us);
    out.push_str(",\"first_app_pixel_us\":");
    write_opt_u64(out, m.first_app_pixel_us);
    out.push_str(",\"ready_us\":");
    write_opt_u64(out, m.ready_us);

    out.push_str("},\"stage_durations_us\":{\"efi_total_us\":");
    write_opt_u64(out, d.efi_total_us);
    out.push_str(",\"uefi_to_kernel_entry_us\":");
    write_opt_u64(out, d.uefi_to_kernel_entry_us);
    out.push_str(",\"kernel_to_smp_us\":");
    write_opt_u64(out, d.kernel_to_smp_us);
    out.push_str(",\"smp_to_first_desktop_frame_us\":");
    write_opt_u64(out, d.smp_to_first_desktop_frame_us);
    out.push_str(",\"efi_to_first_desktop_frame_us\":");
    write_opt_u64(out, d.efi_to_first_desktop_frame_us);
    out.push_str(",\"nic_link_to_dhcp_us\":");
    write_opt_u64(out, d.nic_link_to_dhcp_us);
    out.push_str(",\"efi_to_snapshot_ready_us\":");
    write_opt_u64(out, d.efi_to_snapshot_ready_us);
    out.push_str(",\"efi_to_zygote_ready_us\":");
    write_opt_u64(out, d.efi_to_zygote_ready_us);
    out.push_str(",\"efi_to_first_app_pixel_us\":");
    write_opt_u64(out, d.efi_to_first_app_pixel_us);
    out.push_str("},\"phases\":[");
}

impl RawBootTrace {
    /// Streams `/boot/trace` JSON directly from raw timestamps into `out` with zero intermediate allocations.
    pub fn write_json_into(&self, out: &mut String) {
        let metrics = compute_trace_metrics(self);
        out.clear();
        out.reserve(1536 + self.phases.len() * 48);
        write_trace_prefix_json(
            out,
            &TraceJsonHeader {
                clock_source: &self.clock_source,
                tsc_hz: self.tsc_hz,
                has_efi_handoff: self.has_efi_handoff,
                target_first_pixel_ms: COLD_BOOT_TARGET_MS,
                uefi_to_first_frame_ms: metrics.uefi_to_first_frame_ms,
                within_1500ms_target: metrics.within_1500ms_target,
                snapshot_label: self.snapshot_label.as_deref(),
                milestones: &metrics.milestones,
                stage_durations_us: &metrics.stage_durations_us,
            },
        );

        let base = self.base_tsc;
        let hz = self.tsc_hz.max(1);
        let mut prev_us = 0u64;
        let mut first = true;
        let mut emit_phase = |name: &str, at_us: u64| {
            let monotonic_at = at_us.max(prev_us);
            let delta_us = monotonic_at - prev_us;
            prev_us = monotonic_at;
            write_phase_json(out, &mut first, name, monotonic_at, delta_us);
        };

        for (name, val) in [
            ("uefi_gop", metrics.uefi_gop_us),
            ("uefi_esp", metrics.uefi_esp_us),
            ("uefi_kernel", metrics.uefi_kernel_load_us),
            ("uefi_paging", metrics.uefi_paging_us),
            ("uefi_exit", metrics.uefi_exit_us),
        ] {
            if let Some(v) = val {
                emit_phase(name, v);
            }
        }
        emit_phase("entry", metrics.kernel_entry_us);
        for &(name, tsc) in &self.phases {
            let Some(us) = elapsed_us(base, tsc, hz) else {
                continue;
            };
            emit_phase(name, us);
        }
        out.push_str("]}\n");
    }
}

impl ColdBootTrace {
    /// Converts raw TSC marks into calibrated microsecond stages, milestone breakdowns, and deltas.
    pub fn from_raw(raw: &RawBootTrace) -> Self {
        let metrics = compute_trace_metrics(raw);
        let base = raw.base_tsc;
        let hz = raw.tsc_hz.max(1);
        let mut phases = Vec::with_capacity(raw.phases.len() + 6);
        let mut prev_us = 0u64;
        let mut push_phase = |name: &str, at_us: u64| {
            let monotonic_at = at_us.max(prev_us);
            let delta_us = monotonic_at - prev_us;
            prev_us = monotonic_at;
            phases.push(BootPhaseUs {
                name: String::from(name),
                at_us: monotonic_at,
                delta_us,
            });
        };

        for (name, val) in [
            ("uefi_gop", metrics.uefi_gop_us),
            ("uefi_esp", metrics.uefi_esp_us),
            ("uefi_kernel", metrics.uefi_kernel_load_us),
            ("uefi_paging", metrics.uefi_paging_us),
            ("uefi_exit", metrics.uefi_exit_us),
        ] {
            if let Some(v) = val {
                push_phase(name, v);
            }
        }
        push_phase("entry", metrics.kernel_entry_us);
        for &(name, tsc) in &raw.phases {
            let Some(us) = elapsed_us(base, tsc, hz) else {
                continue;
            };
            push_phase(name, us);
        }

        Self {
            clock_source: raw.clock_source.clone(),
            tsc_hz: raw.tsc_hz,
            has_efi_handoff: raw.has_efi_handoff,
            target_first_pixel_ms: COLD_BOOT_TARGET_MS,
            uefi_to_first_frame_ms: metrics.uefi_to_first_frame_ms,
            within_1500ms_target: metrics.within_1500ms_target,
            snapshot_label: raw.snapshot_label.clone(),
            milestones: metrics.milestones,
            stage_durations_us: metrics.stage_durations_us,
            phases,
        }
    }

    /// Streams the cold-boot stage breakdown JSON for `GET /boot/trace` into `out` without extra allocations.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        out.reserve(1536 + self.phases.len() * 48);
        write_trace_prefix_json(
            out,
            &TraceJsonHeader {
                clock_source: &self.clock_source,
                tsc_hz: self.tsc_hz,
                has_efi_handoff: self.has_efi_handoff,
                target_first_pixel_ms: self.target_first_pixel_ms,
                uefi_to_first_frame_ms: self.uefi_to_first_frame_ms,
                within_1500ms_target: self.within_1500ms_target,
                snapshot_label: self.snapshot_label.as_deref(),
                milestones: &self.milestones,
                stage_durations_us: &self.stage_durations_us,
            },
        );
        let mut first = true;
        for phase in &self.phases {
            write_phase_json(out, &mut first, &phase.name, phase.at_us, phase.delta_us);
        }
        out.push_str("]}\n");
    }

    /// Serializes the cold-boot stage breakdown for `GET /boot/trace`.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        self.write_json_into(&mut out);
        out
    }
}

/// High-level boot classification governing zero-block startup skipping.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BootModeKind {
    /// Ordinary interactive manual boot: 0 ms blocking GGUF, ZIM, and eager GSP scans.
    #[default]
    OrdinaryManual,
    /// Configured model boot (`MODEL.CFG` or firmware-preloaded GGUF).
    ConfiguredModel,
    /// Self-test / diagnostic boot running full startup discovery and checks.
    Diagnostic,
    /// Dedicated external-app boot.
    ExternalApp,
}

impl BootModeKind {
    /// Stable lowercase label emitted in `GET /boot/zero_block`.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OrdinaryManual => "ordinary_manual",
            Self::ConfiguredModel => "configured_model",
            Self::Diagnostic => "diagnostic",
            Self::ExternalApp => "external_app",
        }
    }

    /// Encodes to a compact atomic tag.
    #[inline]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::OrdinaryManual => 0,
            Self::ConfiguredModel => 1,
            Self::Diagnostic => 2,
            Self::ExternalApp => 3,
        }
    }

    /// Decodes from [`Self::to_u8`].
    #[inline]
    pub const fn from_u8(val: u8) -> Self {
        match val {
            1 => Self::ConfiguredModel,
            2 => Self::Diagnostic,
            3 => Self::ExternalApp,
            _ => Self::OrdinaryManual,
        }
    }
}

/// Inputs evaluated once at boot to determine which startup scans and GPU init steps run eagerly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeroBlockBootInputs {
    /// `true` when booting with diagnostic/self-test enabled.
    pub diagnostics: bool,
    /// `true` when launching a dedicated external application.
    pub has_external_app: bool,
    /// `true` when firmware preloaded a GGUF payload into physical RAM.
    pub has_preloaded_model: bool,
    /// `true` when `/esp/EFI/cranos/MODEL.CFG` is present.
    pub has_model_cfg: bool,
    /// Optional explicit backend parsed from `MODEL.CFG`.
    pub configured_backend: Option<PreferredBackend>,
    /// `true` when air-gap mode was requested at boot.
    pub airgap_mode: bool,
    /// `true` when a supported physical GPU is present on PCI.
    pub has_supported_gpu: bool,
    /// `true` when running inside a hypervisor.
    pub is_hypervisor: bool,
    /// `true` when GPU compute is already initialized.
    pub gpu_already_ready: bool,
}

/// Deterministic zero-block boot plan derived from [`ZeroBlockBootInputs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeroBlockBootPlan {
    /// Resolved high-level boot mode.
    pub mode: BootModeKind,
    /// `true` when secondary device startup must drain before the first interactive desktop frame.
    pub drain_startup_before_desktop: bool,
    /// `true` when GGUF model discovery runs during boot startup.
    pub scan_models_at_boot: bool,
    /// `true` when Kiwix ZIM archive discovery runs during boot startup.
    pub scan_zims_at_boot: bool,
    /// `true` when RTX GSP / GPU bring-up runs eagerly at boot.
    pub eager_gsp_init: bool,
}

/// Resolves the deterministic zero-block boot plan across ordinary, configured `--boot-model`,
/// external-app, and diagnostic boots.
///
/// Ordinary manual boots strictly guarantee:
/// - `drain_startup_before_desktop == false`
/// - `scan_models_at_boot == false`
/// - `scan_zims_at_boot == false`
/// - `eager_gsp_init == false`
///
/// Configured `--boot-model` (`MODEL.CFG`) boots preserve eager model discovery and respect
/// `backend=cpu` by skipping eager GSP initialization when CPU-only execution was requested.
#[inline]
pub const fn resolve_zero_block_boot_plan(inputs: ZeroBlockBootInputs) -> ZeroBlockBootPlan {
    let mode = if inputs.diagnostics {
        BootModeKind::Diagnostic
    } else if inputs.has_external_app {
        BootModeKind::ExternalApp
    } else if inputs.has_preloaded_model || inputs.has_model_cfg {
        BootModeKind::ConfiguredModel
    } else {
        BootModeKind::OrdinaryManual
    };

    let drain_startup_before_desktop = inputs.diagnostics
        || inputs.has_external_app
        || inputs.has_preloaded_model
        || inputs.has_model_cfg
        || inputs.airgap_mode;
    let scan_models_at_boot = inputs.diagnostics || inputs.has_model_cfg;
    let scan_zims_at_boot = inputs.diagnostics;
    let wants_gpu_boot_model = (inputs.has_model_cfg || inputs.has_preloaded_model)
        && !matches!(inputs.configured_backend, Some(PreferredBackend::Cpu));
    let eager_gsp_init = !inputs.is_hypervisor
        && inputs.has_supported_gpu
        && !inputs.gpu_already_ready
        && wants_gpu_boot_model;

    ZeroBlockBootPlan {
        mode,
        drain_startup_before_desktop,
        scan_models_at_boot,
        scan_zims_at_boot,
        eager_gsp_init,
    }
}

/// Live state of an off-UI-thread lazy discovery subsystem (GGUF models or Kiwix ZIM archives).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LazyDiscoveryPhase {
    /// Not yet scanned (0 ms spent on boot).
    #[default]
    Idle,
    /// Off-UI-thread scan currently running asynchronously.
    Scanning,
    /// Catalog populated and ready.
    Ready,
}

impl LazyDiscoveryPhase {
    /// Resolves the phase cleanly from live `(scanning, scanned)` booleans.
    #[inline]
    pub const fn from_flags(scanning: bool, scanned: bool) -> Self {
        if scanning {
            Self::Scanning
        } else if scanned {
            Self::Ready
        } else {
            Self::Idle
        }
    }

    /// Stable lowercase label.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Scanning => "scanning",
            Self::Ready => "ready",
        }
    }
}

/// Live zero-block boot & off-UI-thread lazy discovery telemetry reported by `GET /boot/zero_block`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeroBlockBootTelemetry {
    /// Resolved boot mode.
    pub mode: BootModeKind,
    /// Whether secondary startup drained synchronously before the first desktop frame.
    pub drain_startup_before_desktop: bool,
    /// Whether GGUF discovery ran during boot startup.
    pub models_scanned_at_boot: bool,
    /// Whether Kiwix ZIM scanning ran during boot startup.
    pub zims_scanned_at_boot: bool,
    /// Whether eager RTX GSP init ran during boot startup.
    pub gsp_eager_init: bool,
    /// Microseconds spent scanning GGUF models on the BSP during boot (`0` on ordinary boot).
    pub boot_gguf_scan_us: u64,
    /// Microseconds spent scanning Kiwix ZIM archives on the BSP during boot (`0` on ordinary boot).
    pub boot_zim_scan_us: u64,
    /// Microseconds spent in eager boot-time GSP initialization (`0` on ordinary boot).
    pub boot_gsp_init_us: u64,
    /// Current live GGUF catalog scanned state.
    pub models_scanned: bool,
    /// Current live Kiwix ZIM catalog scanned state.
    pub zim_scanned: bool,
    /// Current GGUF lazy discovery phase.
    pub models_discovery_phase: LazyDiscoveryPhase,
    /// Current Kiwix ZIM lazy discovery phase.
    pub zim_discovery_phase: LazyDiscoveryPhase,
    /// Total completed off-UI-thread GGUF discovery scans.
    pub models_off_ui_scans: u64,
    /// Total completed off-UI-thread Kiwix ZIM discovery scans.
    pub zim_off_ui_scans: u64,
}

/// Streams [`ZeroBlockBootTelemetry`] as JSON directly into `out` with zero temporary allocations.
pub fn write_zero_block_boot_json_into(out: &mut String, t: &ZeroBlockBootTelemetry) {
    out.clear();
    let _ = write!(
        out,
        r#"{{"boot_mode":"{}","drain_startup_before_desktop":{},"models_scanned_at_boot":{},"zims_scanned_at_boot":{},"gsp_eager_init":{},"boot_gguf_scan_us":{},"boot_zim_scan_us":{},"boot_gsp_init_us":{},"models_scanned":{},"zim_scanned":{},"models_discovery_phase":"{}","zim_discovery_phase":"{}","models_off_ui_scans":{},"zim_off_ui_scans":{}}}"#,
        t.mode.as_str(),
        t.drain_startup_before_desktop,
        t.models_scanned_at_boot,
        t.zims_scanned_at_boot,
        t.gsp_eager_init,
        t.boot_gguf_scan_us,
        t.boot_zim_scan_us,
        t.boot_gsp_init_us,
        t.models_scanned,
        t.zim_scanned,
        t.models_discovery_phase.as_str(),
        t.zim_discovery_phase.as_str(),
        t.models_off_ui_scans,
        t.zim_off_ui_scans,
    );
    out.push('\n');
}
