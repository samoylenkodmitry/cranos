//! Boot-time model selection, inference profile, fallback policy, readiness milestones,
//! and queued/cancellable first-prompt state.

use alloc::string::String;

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

/// Parses `MODEL.CFG` bytes into `(model_path, BootProfile)`.
///
/// Accepts either a single bare model path line (legacy format) or newline-separated `key=value`
/// entries (`model`, `backend`, `fallback`, `thinking`, `tools`, `open_chat`), rejecting empty,
/// oversized, non-UTF-8, duplicate, or unknown entries.
pub fn parse_model_cfg(bytes: &[u8]) -> Result<(Option<String>, BootProfile), &'static str> {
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

    let mut model: Option<String> = None;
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
                    model = Some(String::from(val));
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
            model = Some(String::from(line));
        }
    }

    if !saw_any {
        return Err("Expected one model path in MODEL.CFG");
    }
    Ok((model, profile))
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
            Some(bytes) => parse_model_cfg(bytes)?.1,
            None => BootProfile::new(),
        };
        return Ok(BootModelPlan::Preloaded(profile));
    }
    let Some(bytes) = config else {
        return Ok(BootModelPlan::Manual);
    };
    let (model, profile) = parse_model_cfg(bytes)?;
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
