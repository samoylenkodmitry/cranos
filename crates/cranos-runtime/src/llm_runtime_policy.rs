#![forbid(unsafe_code)]
//! Local LLM multi-model KV-prefix budgeter, shared-GPU thermal/Venus/VR co-existence pacer,
//! and lossless speculative-draft parity gate (`#5` / `#1` / `#2`).
//!
//! Pure safe `no_std + alloc` runtime policy controller coordinating local LLM inference
//! alongside active Venus desktop apps and CranVR streaming without thermal runaway, desktop
//! stalls, stale cross-model KV reuse, or speculative token divergence.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use sha2::{Digest, Sha256};

/// Telemetry and policy schema version.
pub const LLM_POLICY_VERSION: u32 = 1;
/// Maximum compute step slice allowed on an idle desktop (`12 ms`).
pub const IDLE_MAX_STEP_BUDGET_US: u32 = 12_000;
/// Maximum compute step slice allowed whenever Venus graphics clients are active (`8 ms`).
pub const VENUS_MAX_STEP_BUDGET_US: u32 = 8_000;
/// Maximum compute step slice allowed during 120 Hz CranVR streaming (`4 ms`).
pub const VR_MAX_STEP_BUDGET_US: u32 = 4_000;
/// Default GPU temperature at which smooth thermal back-off begins (`85°C`).
pub const THERMAL_BACKOFF_START_C: u8 = 85;
/// Default GPU temperature triggering fail-closed hard pause (`91°C`).
pub const THERMAL_HARD_PAUSE_C: u8 = 91;
/// Default hysteresis resume ceiling: hard pause clears only strictly below this temperature (`84°C`).
pub const THERMAL_RESUME_BELOW_C: u8 = 84;
/// Default CPU temperature triggering thermal back-off (`88°C`).
pub const CPU_BACKOFF_START_C: u8 = 88;
/// Default CPU temperature triggering fail-closed hard pause (`96°C`).
pub const CPU_HARD_PAUSE_C: u8 = 96;
/// Default GPU board power envelope for smooth power-based scaling (`115 W` = `115_000 mW`).
pub const DEFAULT_GPU_POWER_CAP_MW: u32 = 115_000;
/// Cooling pause injected during fail-closed thermal hard pause (`250 ms`).
pub const HARD_PAUSE_COOLING_MS: u32 = 250;
/// Minimum adaptive speculative draft depth (`k = 1`).
pub const MIN_DRAFT_DEPTH: u8 = 1;
/// Maximum adaptive speculative draft depth (`k = 7`).
pub const MAX_DRAFT_DEPTH: u8 = 7;
/// Maximum parallel worker count supported in lossless parity audits.
pub const MAX_PARITY_WORKERS: u16 = 32;
/// Maximum KV-prefix context window supported by [`KvPrefixLedger`].
pub const MAX_KV_CONTEXT_TOKENS: usize = 262_144;

const ZERO_HASH: [u8; 32] = [0u8; 32];
const DESKTOP_VRAM_RESERVE_MIB: u32 = 512;
const PER_VENUS_CLIENT_VRAM_MIB: u32 = 256;
const VR_STREAMING_VRAM_RESERVE_MIB: u32 = 1024;

/// Thermal operating zone maintained with hysteresis by [`LlmCoexistencePacer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ThermalZone {
    /// Normal unthrottled operation within graphics co-existence budgets.
    Normal,
    /// Smooth thermal/power back-off reducing step slices and adding brief cooling pauses.
    Backoff,
    /// Fail-closed thermal pause (`step_budget_us = 0`) preserving model weights and Venus windows.
    HardPause,
}

impl ThermalZone {
    /// Canonical lowercase thermal zone string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Backoff => "backoff",
            Self::HardPause => "hard_pause",
        }
    }
}

/// Configurable thermal and power thresholds for [`LlmCoexistencePacer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThermalPolicyConfig {
    /// GPU temperature (`°C`) at which smooth back-off engages.
    pub backoff_start_c: u8,
    /// GPU temperature (`°C`) at which fail-closed hard pause engages.
    pub hard_pause_c: u8,
    /// GPU temperature (`°C`) strictly below which hard pause releases (hysteresis).
    pub resume_below_c: u8,
    /// CPU temperature (`°C`) at which smooth back-off engages.
    pub cpu_backoff_c: u8,
    /// CPU temperature (`°C`) at which fail-closed hard pause engages.
    pub cpu_hard_pause_c: u8,
    /// GPU board power cap in milliwatts.
    pub gpu_power_cap_mw: u32,
}

impl Default for ThermalPolicyConfig {
    fn default() -> Self {
        Self {
            backoff_start_c: THERMAL_BACKOFF_START_C,
            hard_pause_c: THERMAL_HARD_PAUSE_C,
            resume_below_c: THERMAL_RESUME_BELOW_C,
            cpu_backoff_c: CPU_BACKOFF_START_C,
            cpu_hard_pause_c: CPU_HARD_PAUSE_C,
            gpu_power_cap_mw: DEFAULT_GPU_POWER_CAP_MW,
        }
    }
}

impl ThermalPolicyConfig {
    /// Validates threshold ordering so hysteresis never collapses or inverts.
    pub fn validate(self) -> Result<(), LlmPolicyError> {
        if self.resume_below_c == 0
            || self.resume_below_c >= self.backoff_start_c
            || self.backoff_start_c >= self.hard_pause_c
            || self.cpu_backoff_c >= self.cpu_hard_pause_c
            || self.gpu_power_cap_mw == 0
        {
            return Err(LlmPolicyError::InvalidConfig(
                "invalid thermal threshold ordering",
            ));
        }
        Ok(())
    }
}

/// Live hardware and graphics workload telemetry fed to [`LlmCoexistencePacer::evaluate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoexistenceInput {
    /// Live GPU die temperature in degrees Celsius.
    pub gpu_temp_c: u8,
    /// Live CPU package temperature in degrees Celsius.
    pub cpu_temp_c: u8,
    /// Live GPU board power draw in milliwatts.
    pub gpu_power_mw: u32,
    /// Number of active Venus 3D/desktop graphics clients (e.g. Chrome windows).
    pub active_venus_clients: u16,
    /// Whether CranVR low-latency stereo streaming is active.
    pub vr_streaming_active: bool,
    /// Total installed GPU VRAM in MiB.
    pub vram_total_mib: u32,
    /// Resident base LLM model weights + KV VRAM footprint in MiB.
    pub vram_model_base_mib: u32,
}

/// Deterministic compute-slice and VRAM budget emitted by [`LlmCoexistencePacer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeSliceBudget {
    /// Active thermal zone after applying hysteresis.
    pub thermal_zone: ThermalZone,
    /// Maximum uninterrupted LLM GPU compute step slice in microseconds.
    pub step_budget_us: u32,
    /// Maximum prompt tokens processed in one prefill chunk.
    pub max_prefill_chunk: u16,
    /// Cooling pause inserted between compute steps in milliseconds.
    pub cooling_pause_ms: u32,
    /// Whether speculative drafting is permitted under current thermal/graphics load.
    pub allow_speculative_draft: bool,
    /// Safe VRAM budget in MiB allocated to dynamic MoE expert caching.
    pub expert_cache_target_mib: u32,
    /// Always `true`: thermal pacing never drops resident model weights.
    pub preserve_model_weights: bool,
    /// Always `true`: thermal pacing never terminates or evicts Venus graphics windows.
    pub preserve_venus_windows: bool,
}

/// Stateful shared-GPU thermal and Venus/VR co-existence pacer with hysteresis.
#[derive(Clone, Debug)]
pub struct LlmCoexistencePacer {
    config: ThermalPolicyConfig,
    zone: ThermalZone,
    evaluations: u64,
    hard_pause_entries: u64,
    backoff_entries: u64,
}

impl Default for LlmCoexistencePacer {
    fn default() -> Self {
        Self {
            config: ThermalPolicyConfig::default(),
            zone: ThermalZone::Normal,
            evaluations: 0,
            hard_pause_entries: 0,
            backoff_entries: 0,
        }
    }
}

impl LlmCoexistencePacer {
    /// Constructs a pacer using the validated [`ThermalPolicyConfig`].
    pub fn new(config: ThermalPolicyConfig) -> Result<Self, LlmPolicyError> {
        config.validate()?;
        Ok(Self {
            config,
            zone: ThermalZone::Normal,
            evaluations: 0,
            hard_pause_entries: 0,
            backoff_entries: 0,
        })
    }

    /// Returns the active [`ThermalZone`].
    pub const fn zone(&self) -> ThermalZone {
        self.zone
    }

    /// Returns the active thermal threshold configuration.
    pub const fn config(&self) -> ThermalPolicyConfig {
        self.config
    }

    /// Total number of pacing evaluations performed.
    pub const fn evaluations(&self) -> u64 {
        self.evaluations
    }

    /// Number of transitions into [`ThermalZone::HardPause`].
    pub const fn hard_pause_entries(&self) -> u64 {
        self.hard_pause_entries
    }

    /// Number of transitions into [`ThermalZone::Backoff`].
    pub const fn backoff_entries(&self) -> u64 {
        self.backoff_entries
    }

    /// Deterministically updates thermal hysteresis state and computes the active
    /// [`ComputeSliceBudget`] for `input`.
    pub fn evaluate(&mut self, input: CoexistenceInput) -> ComputeSliceBudget {
        self.evaluations = self.evaluations.saturating_add(1);
        let prev_zone = self.zone;

        let cpu_resume_below = self.config.cpu_backoff_c.saturating_sub(4);
        let gpu_backoff_release = self.config.backoff_start_c.saturating_sub(2);
        let hard_hot = input.gpu_temp_c >= self.config.hard_pause_c
            || input.cpu_temp_c >= self.config.cpu_hard_pause_c;
        let backoff_hot = input.gpu_temp_c >= self.config.backoff_start_c
            || input.cpu_temp_c >= self.config.cpu_backoff_c
            || input.gpu_power_mw > self.config.gpu_power_cap_mw;

        self.zone = match self.zone {
            ThermalZone::Normal => {
                if hard_hot {
                    ThermalZone::HardPause
                } else if backoff_hot {
                    ThermalZone::Backoff
                } else {
                    ThermalZone::Normal
                }
            }
            ThermalZone::Backoff => {
                if hard_hot {
                    ThermalZone::HardPause
                } else if input.gpu_temp_c < gpu_backoff_release
                    && input.cpu_temp_c < cpu_resume_below
                    && input.gpu_power_mw <= self.config.gpu_power_cap_mw
                {
                    ThermalZone::Normal
                } else {
                    ThermalZone::Backoff
                }
            }
            ThermalZone::HardPause => {
                if input.gpu_temp_c < self.config.resume_below_c
                    && input.cpu_temp_c < cpu_resume_below
                {
                    if input.gpu_power_mw > self.config.gpu_power_cap_mw {
                        ThermalZone::Backoff
                    } else {
                        ThermalZone::Normal
                    }
                } else {
                    ThermalZone::HardPause
                }
            }
        };

        if self.zone != prev_zone {
            match self.zone {
                ThermalZone::HardPause => {
                    self.hard_pause_entries = self.hard_pause_entries.saturating_add(1);
                }
                ThermalZone::Backoff => {
                    self.backoff_entries = self.backoff_entries.saturating_add(1);
                }
                ThermalZone::Normal => {}
            }
        }

        // Compute VRAM reserve for desktop + Venus + VR streaming so expert caching never starves graphics.
        let venus_capped = u32::from(input.active_venus_clients.min(4));
        let vr_reserve = if input.vr_streaming_active {
            VR_STREAMING_VRAM_RESERVE_MIB
        } else {
            0
        };
        let graphics_reserve = DESKTOP_VRAM_RESERVE_MIB
            .saturating_add(venus_capped.saturating_mul(PER_VENUS_CLIENT_VRAM_MIB))
            .saturating_add(vr_reserve);
        let expert_cache_target_mib = input
            .vram_total_mib
            .saturating_sub(input.vram_model_base_mib)
            .saturating_sub(graphics_reserve);

        // Graphics-aware base step ceiling and prefill chunk size.
        let (base_step_us, base_chunk) = if input.vr_streaming_active {
            (VR_MAX_STEP_BUDGET_US, 64u16)
        } else if input.active_venus_clients >= 2 {
            (6_000u32, 128u16)
        } else if input.active_venus_clients == 1 {
            (VENUS_MAX_STEP_BUDGET_US, 256u16)
        } else {
            (IDLE_MAX_STEP_BUDGET_US, 512u16)
        };

        match self.zone {
            ThermalZone::Normal => ComputeSliceBudget {
                thermal_zone: ThermalZone::Normal,
                step_budget_us: base_step_us,
                max_prefill_chunk: base_chunk,
                cooling_pause_ms: 0,
                allow_speculative_draft: !input.vr_streaming_active,
                expert_cache_target_mib,
                preserve_model_weights: true,
                preserve_venus_windows: true,
            },
            ThermalZone::Backoff => {
                // Smooth linear ramp between `backoff_start_c` and `hard_pause_c`.
                let span = u32::from(
                    self.config
                        .hard_pause_c
                        .saturating_sub(self.config.backoff_start_c)
                        .max(1),
                );
                let over_gpu =
                    u32::from(input.gpu_temp_c.saturating_sub(self.config.backoff_start_c))
                        .min(span);
                let over_cpu =
                    u32::from(input.cpu_temp_c.saturating_sub(self.config.cpu_backoff_c)).min(span);
                let power_excess = if input.gpu_power_mw > self.config.gpu_power_cap_mw {
                    1u32
                } else {
                    0u32
                };
                let severity = over_gpu.max(over_cpu).max(power_excess).min(span);

                // Scale step slice smoothly down from 80% -> 35% of base while strictly keeping
                // `<= VENUS_MAX_STEP_BUDGET_US` when Venus/VR is active.
                let scale_pct = 80u32.saturating_sub((severity * 45) / span);
                let mut step_budget_us = ((base_step_us * scale_pct) / 100).max(1_500);
                if input.vr_streaming_active {
                    step_budget_us = step_budget_us.min(VR_MAX_STEP_BUDGET_US);
                } else if input.active_venus_clients > 0 {
                    step_budget_us = step_budget_us.min(VENUS_MAX_STEP_BUDGET_US);
                }
                let max_prefill_chunk =
                    (((u32::from(base_chunk) * scale_pct) / 100) as u16).max(32);
                let cooling_pause_ms = 10 + (severity * 60) / span;
                let allow_speculative_draft = !input.vr_streaming_active
                    && input.gpu_temp_c < self.config.backoff_start_c + 3;

                ComputeSliceBudget {
                    thermal_zone: ThermalZone::Backoff,
                    step_budget_us,
                    max_prefill_chunk,
                    cooling_pause_ms,
                    allow_speculative_draft,
                    expert_cache_target_mib,
                    preserve_model_weights: true,
                    preserve_venus_windows: true,
                }
            }
            ThermalZone::HardPause => ComputeSliceBudget {
                thermal_zone: ThermalZone::HardPause,
                step_budget_us: 0,
                max_prefill_chunk: 0,
                cooling_pause_ms: HARD_PAUSE_COOLING_MS,
                allow_speculative_draft: false,
                expert_cache_target_mib,
                preserve_model_weights: true,
                preserve_venus_windows: true,
            },
        }
    }
}

/// Sampling configuration included in [`KvPrefixKey`] to prevent mismatched KV reuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SamplingMode {
    /// Deterministic argmax decoding (`temperature == 0`).
    Greedy,
    /// Nucleus sampling with `top_p` in basis points and temperature in millidegrees.
    Nucleus {
        /// Top-p threshold in basis points (`1..=10_000`).
        top_p_bps: u16,
        /// Sampling temperature in thousandths (`1000` = `1.0`).
        temp_milli: u16,
    },
    /// Top-K sampling with temperature in thousandths.
    TopK {
        /// Candidate pool count `k`.
        k: u16,
        /// Sampling temperature in thousandths.
        temp_milli: u16,
    },
}

/// Strict cache key binding cached KV-prefix tokens to exact model and prompt parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KvPrefixKey {
    /// Non-zero SHA-256 digest of the loaded model artifact (GGUF/weights).
    pub model_sha256: [u8; 32],
    /// SHA-256 digest of the active system prompt template.
    pub system_prompt_sha256: [u8; 32],
    /// Monotonic revision of the active tool schema definitions.
    pub tools_rev: u64,
    /// Whether chain-of-thought / thinking token mode is enabled.
    pub thinking_enabled: bool,
    /// Active token sampling mode.
    pub sampling_mode: SamplingMode,
}

impl KvPrefixKey {
    /// Validates that `model_sha256` is non-zero.
    pub fn validate(&self) -> Result<(), LlmPolicyError> {
        if self.model_sha256 == ZERO_HASH {
            return Err(LlmPolicyError::InvalidConfig(
                "model_sha256 must be non-zero",
            ));
        }
        Ok(())
    }
}

/// Reason why [`KvPrefixLedger`] forced a full KV cache reset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KvInvalidationReason {
    /// Cache matched the active key; prefix reuse succeeded.
    None,
    /// Cache was empty before this prompt.
    EmptyCache,
    /// Loaded model digest changed (for example `Q2_K -> CPU 4B -> Q4_K_M`).
    ModelChanged,
    /// System prompt template digest changed.
    SystemPromptChanged,
    /// Tool schema revision changed.
    ToolsRevisionChanged,
    /// Thinking mode flag toggled.
    ThinkingToggled,
    /// Sampling mode changed.
    SamplingModeChanged,
    /// Sliding context window overflow evicted the prior prefix alignment.
    ContextWindowShifted,
    /// Caller explicitly invalidated the cache (for example on unload or CPU interlude).
    ExplicitReset,
}

impl KvInvalidationReason {
    /// Canonical lowercase invalidation reason string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::EmptyCache => "empty_cache",
            Self::ModelChanged => "model_changed",
            Self::SystemPromptChanged => "system_prompt_changed",
            Self::ToolsRevisionChanged => "tools_revision_changed",
            Self::ThinkingToggled => "thinking_toggled",
            Self::SamplingModeChanged => "sampling_mode_changed",
            Self::ContextWindowShifted => "context_window_shifted",
            Self::ExplicitReset => "explicit_reset",
        }
    }
}

/// Deterministic KV reuse and eviction plan computed by [`KvPrefixLedger::plan_and_commit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvReusePlan {
    /// Exact number of cached prefix tokens reused without recomputation.
    pub reused_tokens: usize,
    /// Remaining prompt tokens requiring fresh prefill evaluation.
    pub prefill_tokens: usize,
    /// Prompt tokens evicted from the head to stay inside `max_context_tokens`.
    pub evicted_tokens: usize,
    /// Whether the KV cache was completely reset before prefilling this prompt.
    pub full_reset: bool,
    /// Specific reason for any full reset (`KvInvalidationReason::None` on reuse).
    pub invalidation_reason: KvInvalidationReason,
    /// Resulting cached token length stored in the ledger.
    pub resulting_cached_len: usize,
}

/// Telemetry counters tracked by [`KvPrefixLedger`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvPrefixStats {
    /// Maximum context window length in tokens.
    pub max_context_tokens: usize,
    /// Currently cached token count.
    pub cached_tokens: usize,
    /// Total prompt planning calls processed.
    pub total_queries: u64,
    /// Cumulative tokens reused via longest-common-prefix hits.
    pub total_reused_tokens: u64,
    /// Cumulative tokens requiring fresh prefill.
    pub total_prefill_tokens: u64,
    /// Cumulative full KV cache resets triggered by parameter/model mismatch or shift.
    pub full_resets: u64,
    /// Cumulative model-change invalidations.
    pub model_switches: u64,
    /// Cumulative tokens evicted to uphold `max_context_tokens`.
    pub total_evicted_tokens: u64,
}

/// Deterministic KV-prefix cache ledger strictly enforcing parameter/model invalidation
/// and bounded context eviction.
#[derive(Clone, Debug)]
pub struct KvPrefixLedger {
    max_context_tokens: usize,
    active_key: Option<KvPrefixKey>,
    cached_tokens: Vec<u32>,
    cached_head: usize,
    total_queries: u64,
    total_reused_tokens: u64,
    total_prefill_tokens: u64,
    full_resets: u64,
    model_switches: u64,
    total_evicted_tokens: u64,
}

impl KvPrefixLedger {
    /// Creates an empty KV-prefix ledger bounded to `max_context_tokens`.
    pub fn new(max_context_tokens: usize) -> Result<Self, LlmPolicyError> {
        Self::with_capacity(max_context_tokens, 0)
    }

    /// Creates an empty KV-prefix ledger bounded to `max_context_tokens` with pre-reserved capacity.
    pub fn with_capacity(
        max_context_tokens: usize,
        initial_capacity: usize,
    ) -> Result<Self, LlmPolicyError> {
        if max_context_tokens == 0 || max_context_tokens > MAX_KV_CONTEXT_TOKENS {
            return Err(LlmPolicyError::InvalidConfig(
                "max_context_tokens must be in 1..=MAX_KV_CONTEXT_TOKENS",
            ));
        }
        let capped_reserve = initial_capacity.min(max_context_tokens.saturating_mul(2));
        Ok(Self {
            max_context_tokens,
            active_key: None,
            cached_tokens: Vec::with_capacity(capped_reserve),
            cached_head: 0,
            total_queries: 0,
            total_reused_tokens: 0,
            total_prefill_tokens: 0,
            full_resets: 0,
            model_switches: 0,
            total_evicted_tokens: 0,
        })
    }

    /// Reserves capacity for at least `target_capacity` buffered tokens to prevent steady-state reallocs.
    pub fn reserve(&mut self, target_capacity: usize) {
        let desired = target_capacity.min(self.max_context_tokens.saturating_mul(2));
        if self.cached_tokens.capacity() < desired {
            self.cached_tokens
                .reserve(desired.saturating_sub(self.cached_tokens.len()));
        }
    }

    fn compact_if_needed(&mut self, incoming_len: usize) {
        if self.cached_head > 0
            && self.cached_tokens.len().saturating_add(incoming_len) > self.cached_tokens.capacity()
        {
            let active = self.cached_tokens.len() - self.cached_head;
            self.cached_tokens.copy_within(self.cached_head.., 0);
            self.cached_tokens.truncate(active);
            self.cached_head = 0;
        }
    }

    /// Returns the currently active cache key, if populated.
    pub const fn active_key(&self) -> Option<&KvPrefixKey> {
        self.active_key.as_ref()
    }

    /// Returns the currently cached token slice.
    pub fn cached_tokens(&self) -> &[u32] {
        &self.cached_tokens[self.cached_head..]
    }

    /// Explicitly invalidates all cached KV state (for example on model unload or CPU interlude).
    pub fn invalidate(&mut self) {
        if self.active_key.is_some() || self.cached_head < self.cached_tokens.len() {
            self.full_resets = self.full_resets.saturating_add(1);
        }
        self.active_key = None;
        self.cached_tokens.clear();
        self.cached_head = 0;
    }

    /// Computes exact longest-common-prefix reuse against the cached KV state, forcing a full
    /// reset on ANY mismatch in `(model_sha256, system_prompt_sha256, tools_rev, thinking_enabled,
    /// sampling_mode)` or sliding-window eviction, and commits the updated prompt tokens.
    pub fn plan_and_commit(
        &mut self,
        key: KvPrefixKey,
        prompt_tokens: &[u32],
    ) -> Result<KvReusePlan, LlmPolicyError> {
        key.validate()?;
        self.total_queries = self.total_queries.saturating_add(1);

        let (effective_prompt, evicted_tokens) = if prompt_tokens.len() > self.max_context_tokens {
            let drop_n = prompt_tokens.len() - self.max_context_tokens;
            (&prompt_tokens[drop_n..], drop_n)
        } else {
            (prompt_tokens, 0usize)
        };
        if evicted_tokens > 0 {
            self.total_evicted_tokens = self
                .total_evicted_tokens
                .saturating_add(evicted_tokens as u64);
        }

        let mismatch_reason = match self.active_key {
            None => Some(KvInvalidationReason::EmptyCache),
            Some(prev) if prev.model_sha256 != key.model_sha256 => {
                Some(KvInvalidationReason::ModelChanged)
            }
            Some(prev) if prev.system_prompt_sha256 != key.system_prompt_sha256 => {
                Some(KvInvalidationReason::SystemPromptChanged)
            }
            Some(prev) if prev.tools_rev != key.tools_rev => {
                Some(KvInvalidationReason::ToolsRevisionChanged)
            }
            Some(prev) if prev.thinking_enabled != key.thinking_enabled => {
                Some(KvInvalidationReason::ThinkingToggled)
            }
            Some(prev) if prev.sampling_mode != key.sampling_mode => {
                Some(KvInvalidationReason::SamplingModeChanged)
            }
            Some(_) if evicted_tokens > 0 => Some(KvInvalidationReason::ContextWindowShifted),
            Some(_) => None,
        };

        let (reused_tokens, full_reset, invalidation_reason) = match mismatch_reason {
            Some(reason) => {
                if reason != KvInvalidationReason::EmptyCache {
                    self.full_resets = self.full_resets.saturating_add(1);
                }
                if reason == KvInvalidationReason::ModelChanged {
                    self.model_switches = self.model_switches.saturating_add(1);
                }
                self.cached_tokens.clear();
                self.cached_head = 0;
                self.cached_tokens.extend_from_slice(effective_prompt);
                (0usize, true, reason)
            }
            None => {
                let lcp = self.cached_tokens[self.cached_head..]
                    .iter()
                    .zip(effective_prompt.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                self.cached_tokens.truncate(self.cached_head + lcp);
                let suffix = &effective_prompt[lcp..];
                self.compact_if_needed(suffix.len());
                self.cached_tokens.extend_from_slice(suffix);
                (lcp, false, KvInvalidationReason::None)
            }
        };

        let prefill_tokens = effective_prompt.len().saturating_sub(reused_tokens);
        self.active_key = Some(key);
        self.total_reused_tokens = self
            .total_reused_tokens
            .saturating_add(reused_tokens as u64);
        self.total_prefill_tokens = self
            .total_prefill_tokens
            .saturating_add(prefill_tokens as u64);

        Ok(KvReusePlan {
            reused_tokens,
            prefill_tokens,
            evicted_tokens,
            full_reset,
            invalidation_reason,
            resulting_cached_len: self.cached_tokens.len() - self.cached_head,
        })
    }

    /// Appends newly generated output tokens to the active cached KV sequence, evicting head
    /// tokens if needed to remain strictly within `max_context_tokens`.
    pub fn append_generated_tokens(&mut self, generated: &[u32]) -> Result<usize, LlmPolicyError> {
        if self.active_key.is_none() {
            return Err(LlmPolicyError::InvalidConfig(
                "cannot append generated tokens to an uninitialized KV cache",
            ));
        }
        let active_len = self.cached_tokens.len() - self.cached_head;
        let new_total = active_len.saturating_add(generated.len());
        if new_total > self.max_context_tokens {
            let overflow = new_total - self.max_context_tokens;
            if overflow >= active_len {
                let tail_start = overflow - active_len;
                self.cached_tokens.clear();
                self.cached_head = 0;
                self.cached_tokens
                    .extend_from_slice(&generated[tail_start..]);
            } else {
                self.cached_head += overflow;
                self.compact_if_needed(generated.len());
                self.cached_tokens.extend_from_slice(generated);
            }
            self.total_evicted_tokens = self.total_evicted_tokens.saturating_add(overflow as u64);
            Ok(overflow)
        } else {
            self.compact_if_needed(generated.len());
            self.cached_tokens.extend_from_slice(generated);
            Ok(0)
        }
    }

    /// Returns a telemetry snapshot of KV-prefix reuse and invalidations.
    pub fn stats(&self) -> KvPrefixStats {
        KvPrefixStats {
            max_context_tokens: self.max_context_tokens,
            cached_tokens: self.cached_tokens.len() - self.cached_head,
            total_queries: self.total_queries,
            total_reused_tokens: self.total_reused_tokens,
            total_prefill_tokens: self.total_prefill_tokens,
            full_resets: self.full_resets,
            model_switches: self.model_switches,
            total_evicted_tokens: self.total_evicted_tokens,
        }
    }
}

/// Structured fail-closed receipt emitted when speculative verification diverges from
/// single-token greedy reference execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftParityFault {
    /// 1-based speculative round index where divergence occurred.
    pub round_index: u64,
    /// Worker concurrency active during the failing verification round.
    pub worker_count: u16,
    /// Prefill/verification chunk split size active during the failing round.
    pub chunk_size: u16,
    /// First token offset within the emitted batch where token IDs diverged.
    pub position: usize,
    /// Exact greedy token ID produced by single-token reference decoding.
    pub expected_token: u32,
    /// Divergent token ID produced by the speculative verification batch.
    pub actual_token: u32,
}

/// Outcome of one audited lossless speculative decoding round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeculativeRoundSummary {
    /// 1-based speculative round index.
    pub round_index: u64,
    /// Number of draft tokens proposed (`1..=7`).
    pub drafted_tokens: u8,
    /// Number of draft tokens accepted by the target model (`0..=drafted_tokens`).
    pub accepted_tokens: u8,
    /// Total verified tokens emitted (`accepted_tokens + 1` bonus/correction token).
    pub emitted_tokens: u8,
    /// Acceptance rate in basis points (`0..=10_000`).
    pub acceptance_bps: u16,
    /// Adapted draft depth recommended for the next step (`1..=7`).
    pub next_depth: u8,
    /// Whether speculative drafting remains enabled.
    pub drafting_enabled: bool,
    /// Remaining low-acceptance cooldown rounds before upward depth ramping resumes.
    pub cooldown_remaining: u8,
}

/// Adaptive speculative draft-depth controller (`k = 1..=7`) with hysteresis and fail-closed
/// lossless greedy parity auditing.
#[derive(Clone, Debug)]
pub struct SpeculativeDraftController {
    enabled: bool,
    current_depth: u8,
    cooldown_rounds: u8,
    consecutive_high_rounds: u8,
    consecutive_low_rounds: u8,
    total_rounds: u64,
    total_drafted: u64,
    total_accepted: u64,
    fault_receipt: Option<DraftParityFault>,
}

impl Default for SpeculativeDraftController {
    fn default() -> Self {
        Self::new(3)
    }
}

impl SpeculativeDraftController {
    /// Creates an enabled speculative draft controller starting at clamped `initial_depth` (`1..=7`).
    pub fn new(initial_depth: u8) -> Self {
        Self {
            enabled: true,
            current_depth: initial_depth.clamp(MIN_DRAFT_DEPTH, MAX_DRAFT_DEPTH),
            cooldown_rounds: 0,
            consecutive_high_rounds: 0,
            consecutive_low_rounds: 0,
            total_rounds: 0,
            total_drafted: 0,
            total_accepted: 0,
            fault_receipt: None,
        }
    }

    /// Returns `true` when speculative drafting is currently enabled.
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Returns the current recommended draft depth (`1..=7`).
    pub const fn current_depth(&self) -> u8 {
        self.current_depth
    }

    /// Returns remaining low-acceptance cooldown rounds.
    pub const fn cooldown_remaining(&self) -> u8 {
        self.cooldown_rounds
    }

    /// Returns the latched [`DraftParityFault`] receipt if divergence ever disabled drafting.
    pub const fn fault_receipt(&self) -> Option<DraftParityFault> {
        self.fault_receipt
    }

    /// Total audited speculative rounds completed without parity divergence.
    pub const fn total_rounds(&self) -> u64 {
        self.total_rounds
    }

    /// Cumulative acceptance rate in basis points (`0..=10_000`).
    pub const fn cumulative_acceptance_bps(&self) -> u16 {
        match self
            .total_accepted
            .saturating_mul(10_000)
            .checked_div(self.total_drafted)
        {
            Some(v) => v as u16,
            None => 0,
        }
    }

    /// Resets the controller cleanly after an explicit model reload, clearing any latched fault.
    pub fn reset_after_model_reload(&mut self, initial_depth: u8) {
        self.enabled = true;
        self.current_depth = initial_depth.clamp(MIN_DRAFT_DEPTH, MAX_DRAFT_DEPTH);
        self.cooldown_rounds = 0;
        self.consecutive_high_rounds = 0;
        self.consecutive_low_rounds = 0;
        self.fault_receipt = None;
    }

    /// Audits exact greedy token-ID equivalence between `speculative_emitted` and
    /// `reference_single_step` across `(worker_count, chunk_size)` and adapts `current_depth`
    /// with hysteresis (`k = 1..=7`). Any token mismatch immediately disables drafting fail-closed
    /// and latches a structured [`DraftParityFault`] receipt.
    pub fn verify_lossless_speculative_round(
        &mut self,
        speculative_emitted: &[u32],
        reference_single_step: &[u32],
        drafted_count: u8,
        accepted_count: u8,
        worker_count: u16,
        chunk_size: u16,
    ) -> Result<SpeculativeRoundSummary, LlmPolicyError> {
        if !self.enabled {
            return Err(match self.fault_receipt {
                Some(fault) => LlmPolicyError::DraftDisabledByParityFault(fault),
                None => LlmPolicyError::InvalidConfig("speculative drafting is disabled"),
            });
        }
        if worker_count == 0 || worker_count > MAX_PARITY_WORKERS {
            return Err(LlmPolicyError::InvalidConfig(
                "worker_count must be in 1..=32",
            ));
        }
        if chunk_size == 0 {
            return Err(LlmPolicyError::InvalidConfig("chunk_size must be >= 1"));
        }
        if !(MIN_DRAFT_DEPTH..=MAX_DRAFT_DEPTH).contains(&drafted_count) {
            return Err(LlmPolicyError::InvalidConfig(
                "drafted_count must be in 1..=7",
            ));
        }
        if accepted_count > drafted_count {
            return Err(LlmPolicyError::InvalidConfig(
                "accepted_count cannot exceed drafted_count",
            ));
        }
        let expected_emitted = usize::from(accepted_count) + 1;
        if speculative_emitted.len() != expected_emitted
            || reference_single_step.len() != expected_emitted
        {
            return Err(LlmPolicyError::InvalidConfig(
                "emitted and reference token slices must both equal accepted_count + 1",
            ));
        }

        let round_index = self.total_rounds.saturating_add(1);
        for (pos, (&actual, &expected)) in speculative_emitted
            .iter()
            .zip(reference_single_step.iter())
            .enumerate()
        {
            if actual != expected {
                let fault = DraftParityFault {
                    round_index,
                    worker_count,
                    chunk_size,
                    position: pos,
                    expected_token: expected,
                    actual_token: actual,
                };
                self.enabled = false;
                self.current_depth = MIN_DRAFT_DEPTH;
                self.cooldown_rounds = 0;
                self.fault_receipt = Some(fault);
                return Err(LlmPolicyError::DraftParityDivergence(fault));
            }
        }

        self.total_rounds = round_index;
        self.total_drafted = self.total_drafted.saturating_add(u64::from(drafted_count));
        self.total_accepted = self
            .total_accepted
            .saturating_add(u64::from(accepted_count));

        let acceptance_bps =
            ((u32::from(accepted_count) * 10_000) / u32::from(drafted_count)) as u16;
        if acceptance_bps < 3_500 {
            self.consecutive_low_rounds = self.consecutive_low_rounds.saturating_add(1);
            self.consecutive_high_rounds = 0;
            self.current_depth = self.current_depth.saturating_sub(2).max(MIN_DRAFT_DEPTH);
            self.cooldown_rounds = 3;
        } else if acceptance_bps >= 7_500 {
            self.consecutive_low_rounds = 0;
            if self.cooldown_rounds > 0 {
                self.cooldown_rounds -= 1;
                if acceptance_bps == 10_000 && self.cooldown_rounds > 0 {
                    // Rapid recovery when 100% of proposed draft tokens match.
                    self.cooldown_rounds -= 1;
                }
            } else {
                self.consecutive_high_rounds = self.consecutive_high_rounds.saturating_add(1);
                let step_up = if acceptance_bps == 10_000 && self.consecutive_high_rounds >= 2 {
                    2
                } else {
                    1
                };
                self.current_depth = self
                    .current_depth
                    .saturating_add(step_up)
                    .min(MAX_DRAFT_DEPTH);
            }
        } else {
            self.consecutive_low_rounds = 0;
            self.consecutive_high_rounds = 0;
            self.cooldown_rounds = self.cooldown_rounds.saturating_sub(1);
        }

        Ok(SpeculativeRoundSummary {
            round_index,
            drafted_tokens: drafted_count,
            accepted_tokens: accepted_count,
            emitted_tokens: expected_emitted as u8,
            acceptance_bps,
            next_depth: self.current_depth,
            drafting_enabled: self.enabled,
            cooldown_remaining: self.cooldown_rounds,
        })
    }
}

/// Fail-closed error returned by the LLM runtime policy subsystems.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LlmPolicyError {
    /// Invalid configuration or request argument.
    InvalidConfig(&'static str),
    /// Lossless speculative parity audit detected token divergence and disabled drafting.
    DraftParityDivergence(DraftParityFault),
    /// Speculative drafting remains disabled due to a previously latched parity fault.
    DraftDisabledByParityFault(DraftParityFault),
    /// Built-in selftest observed an invariant violation.
    SelftestFailed(String),
}

impl LlmPolicyError {
    /// Stable machine-readable diagnostic error code.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::InvalidConfig(_) => "invalid_config",
            Self::DraftParityDivergence(_) => "draft_parity_divergence",
            Self::DraftDisabledByParityFault(_) => "draft_disabled_by_parity_fault",
            Self::SelftestFailed(_) => "selftest_failed",
        }
    }
}

impl fmt::Display for LlmPolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid LLM policy configuration: {msg}"),
            Self::DraftParityDivergence(fault) => write!(
                f,
                "speculative draft parity divergence at round {} pos {} (workers={} chunk={}): expected token {}, got {}",
                fault.round_index,
                fault.position,
                fault.worker_count,
                fault.chunk_size,
                fault.expected_token,
                fault.actual_token
            ),
            Self::DraftDisabledByParityFault(fault) => write!(
                f,
                "speculative drafting disabled after parity fault at round {} pos {}",
                fault.round_index, fault.position
            ),
            Self::SelftestFailed(msg) => write!(f, "LLM policy selftest failed: {msg}"),
        }
    }
}

/// Summary returned by [`run_selftest`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LlmPolicySelftestReport {
    /// Pacer scenarios verified (idle, Venus, VR, thermal ramp + hysteresis).
    pub pacer_checks_passed: u32,
    /// Maximum step slice observed while Venus or VR graphics were active (`<= 8_000 us`).
    pub max_graphics_step_budget_us: u32,
    /// Whether thermal hard pause engaged at `>= 91°C` and held through hysteresis until `< 84°C`.
    pub thermal_hysteresis_verified: bool,
    /// KV-prefix queries verified across model switch, thinking toggle, and tools rev bump.
    pub kv_queries_verified: u64,
    /// Exact KV cache resets triggered across parameter/model invalidations.
    pub kv_invalidations_verified: u64,
    /// Lossless speculative rounds audited across worker counts `1..=32`.
    pub speculative_rounds_verified: u64,
    /// Peak adaptive draft depth reached during high acceptance (`7`).
    pub peak_draft_depth_reached: u8,
    /// Whether injected parity divergence tripped `DraftParityFault` and disabled drafting fail-closed.
    pub parity_fault_fail_closed_verified: bool,
}

#[inline]
fn push_bool(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

impl ComputeSliceBudget {
    /// Streams JSON budget telemetry into caller-owned `out` with zero temporary allocations.
    pub fn write_json_into(&self, out: &mut String) {
        use crate::notices::push_u64_dec;
        out.clear();
        out.reserve(256);
        out.push_str("{\"thermal_zone\":\"");
        out.push_str(self.thermal_zone.as_str());
        out.push_str("\",\"step_budget_us\":");
        push_u64_dec(out, u64::from(self.step_budget_us));
        out.push_str(",\"max_prefill_chunk\":");
        push_u64_dec(out, u64::from(self.max_prefill_chunk));
        out.push_str(",\"cooling_pause_ms\":");
        push_u64_dec(out, u64::from(self.cooling_pause_ms));
        out.push_str(",\"allow_speculative_draft\":");
        push_bool(out, self.allow_speculative_draft);
        out.push_str(",\"expert_cache_target_mib\":");
        push_u64_dec(out, u64::from(self.expert_cache_target_mib));
        out.push_str(",\"preserve_model_weights\":");
        push_bool(out, self.preserve_model_weights);
        out.push_str(",\"preserve_venus_windows\":");
        push_bool(out, self.preserve_venus_windows);
        out.push('}');
    }
}

impl KvReusePlan {
    /// Streams JSON reuse plan telemetry into caller-owned `out` with zero temporary allocations.
    pub fn write_json_into(&self, out: &mut String) {
        use crate::notices::push_u64_dec;
        out.clear();
        out.reserve(192);
        out.push_str("{\"reused_tokens\":");
        push_u64_dec(out, self.reused_tokens as u64);
        out.push_str(",\"prefill_tokens\":");
        push_u64_dec(out, self.prefill_tokens as u64);
        out.push_str(",\"evicted_tokens\":");
        push_u64_dec(out, self.evicted_tokens as u64);
        out.push_str(",\"full_reset\":");
        push_bool(out, self.full_reset);
        out.push_str(",\"invalidation_reason\":\"");
        out.push_str(self.invalidation_reason.as_str());
        out.push_str("\",\"resulting_cached_len\":");
        push_u64_dec(out, self.resulting_cached_len as u64);
        out.push('}');
    }
}

impl LlmPolicySelftestReport {
    /// Streams JSON selftest report telemetry into caller-owned `out` with zero temporary allocations.
    pub fn write_json_into(&self, out: &mut String) {
        use crate::notices::push_u64_dec;
        out.clear();
        out.reserve(320);
        out.push_str("{\"pacer_checks_passed\":");
        push_u64_dec(out, u64::from(self.pacer_checks_passed));
        out.push_str(",\"max_graphics_step_budget_us\":");
        push_u64_dec(out, u64::from(self.max_graphics_step_budget_us));
        out.push_str(",\"thermal_hysteresis_verified\":");
        push_bool(out, self.thermal_hysteresis_verified);
        out.push_str(",\"kv_queries_verified\":");
        push_u64_dec(out, self.kv_queries_verified);
        out.push_str(",\"kv_invalidations_verified\":");
        push_u64_dec(out, self.kv_invalidations_verified);
        out.push_str(",\"speculative_rounds_verified\":");
        push_u64_dec(out, self.speculative_rounds_verified);
        out.push_str(",\"peak_draft_depth_reached\":");
        push_u64_dec(out, u64::from(self.peak_draft_depth_reached));
        out.push_str(",\"parity_fault_fail_closed_verified\":");
        push_bool(out, self.parity_fault_fail_closed_verified);
        out.push('}');
    }
}

/// Executes a deterministic self-test of the thermal/Venus/VR co-existence pacer, KV-prefix
/// reuse & invalidation ledger, and speculative-draft adaptive parity controller.
pub fn run_selftest() -> Result<LlmPolicySelftestReport, LlmPolicyError> {
    let mut pacer = LlmCoexistencePacer::default();
    let mut pacer_checks = 0u32;
    let mut max_gfx_step = 0u32;

    // 1. Idle desktop -> <= 12 ms.
    let idle = pacer.evaluate(CoexistenceInput {
        gpu_temp_c: 75,
        cpu_temp_c: 70,
        gpu_power_mw: 80_000,
        active_venus_clients: 0,
        vr_streaming_active: false,
        vram_total_mib: 8192,
        vram_model_base_mib: 4096,
    });
    if idle.step_budget_us > IDLE_MAX_STEP_BUDGET_US || idle.thermal_zone != ThermalZone::Normal {
        return Err(LlmPolicyError::SelftestFailed(String::from(
            "idle pacer budget out of bounds",
        )));
    }
    pacer_checks += 1;

    // 2. Active Venus desktop (2 Chrome clients) -> <= 8 ms.
    let venus = pacer.evaluate(CoexistenceInput {
        gpu_temp_c: 75,
        cpu_temp_c: 72,
        gpu_power_mw: 95_000,
        active_venus_clients: 2,
        vr_streaming_active: false,
        vram_total_mib: 8192,
        vram_model_base_mib: 4096,
    });
    max_gfx_step = max_gfx_step.max(venus.step_budget_us);
    if venus.step_budget_us > VENUS_MAX_STEP_BUDGET_US {
        return Err(LlmPolicyError::SelftestFailed(String::from(
            "venus step budget exceeded 8 ms",
        )));
    }
    pacer_checks += 1;

    // 3. CranVR 120 Hz streaming -> <= 4 ms (strictly <= 8 ms).
    let vr = pacer.evaluate(CoexistenceInput {
        gpu_temp_c: 76,
        cpu_temp_c: 74,
        gpu_power_mw: 100_000,
        active_venus_clients: 1,
        vr_streaming_active: true,
        vram_total_mib: 8192,
        vram_model_base_mib: 4096,
    });
    max_gfx_step = max_gfx_step.max(vr.step_budget_us);
    if vr.step_budget_us > VR_MAX_STEP_BUDGET_US || vr.allow_speculative_draft {
        return Err(LlmPolicyError::SelftestFailed(String::from(
            "VR streaming slice exceeded bounds",
        )));
    }
    pacer_checks += 1;

    // 4. Thermal ramp 75 -> 88 (Backoff) -> 92 (HardPause) -> 87 (still paused!) -> 82 (resumed Normal).
    let b88 = pacer.evaluate(CoexistenceInput {
        gpu_temp_c: 88,
        cpu_temp_c: 76,
        gpu_power_mw: 105_000,
        active_venus_clients: 1,
        vr_streaming_active: false,
        vram_total_mib: 8192,
        vram_model_base_mib: 4096,
    });
    max_gfx_step = max_gfx_step.max(b88.step_budget_us);
    let p92 = pacer.evaluate(CoexistenceInput {
        gpu_temp_c: 92,
        cpu_temp_c: 78,
        gpu_power_mw: 110_000,
        active_venus_clients: 1,
        vr_streaming_active: false,
        vram_total_mib: 8192,
        vram_model_base_mib: 4096,
    });
    let hold87 = pacer.evaluate(CoexistenceInput {
        gpu_temp_c: 87,
        cpu_temp_c: 74,
        gpu_power_mw: 90_000,
        active_venus_clients: 1,
        vr_streaming_active: false,
        vram_total_mib: 8192,
        vram_model_base_mib: 4096,
    });
    let res82 = pacer.evaluate(CoexistenceInput {
        gpu_temp_c: 82,
        cpu_temp_c: 72,
        gpu_power_mw: 85_000,
        active_venus_clients: 1,
        vr_streaming_active: false,
        vram_total_mib: 8192,
        vram_model_base_mib: 4096,
    });
    max_gfx_step = max_gfx_step.max(res82.step_budget_us);
    let thermal_hysteresis_verified = b88.thermal_zone == ThermalZone::Backoff
        && b88.cooling_pause_ms > 0
        && p92.thermal_zone == ThermalZone::HardPause
        && p92.step_budget_us == 0
        && p92.preserve_model_weights
        && p92.preserve_venus_windows
        && hold87.thermal_zone == ThermalZone::HardPause
        && res82.thermal_zone == ThermalZone::Normal
        && res82.step_budget_us <= VENUS_MAX_STEP_BUDGET_US;
    if !thermal_hysteresis_verified {
        return Err(LlmPolicyError::SelftestFailed(String::from(
            "thermal hysteresis state machine mismatch",
        )));
    }
    pacer_checks += 4;

    // 5. KV-prefix reuse + invalidation across model switch, thinking toggle, tools bump.
    let mut kv = KvPrefixLedger::new(4096)?;
    let key_q2 = KvPrefixKey {
        model_sha256: Sha256::digest(b"qwen-q2_k").into(),
        system_prompt_sha256: Sha256::digest(b"sys-v1").into(),
        tools_rev: 1,
        thinking_enabled: false,
        sampling_mode: SamplingMode::Greedy,
    };
    let key_cpu4b = KvPrefixKey {
        model_sha256: Sha256::digest(b"qwen-cpu-4b").into(),
        ..key_q2
    };
    let key_q4 = KvPrefixKey {
        model_sha256: Sha256::digest(b"qwen-q4_k_m").into(),
        ..key_q2
    };
    let key_think = KvPrefixKey {
        thinking_enabled: true,
        ..key_q4
    };
    let key_tools2 = KvPrefixKey {
        tools_rev: 2,
        ..key_think
    };

    let p1 = kv.plan_and_commit(key_q2, &[10, 20, 30, 40])?;
    let p2 = kv.plan_and_commit(key_q2, &[10, 20, 30, 40, 50, 60])?;
    let p3 = kv.plan_and_commit(key_cpu4b, &[10, 20, 30, 40, 50, 60])?;
    let p4 = kv.plan_and_commit(key_q4, &[10, 20, 30, 40, 50, 60])?;
    let p5 = kv.plan_and_commit(key_think, &[10, 20, 30, 40, 50, 60])?;
    let p6 = kv.plan_and_commit(key_tools2, &[10, 20, 30, 40, 50, 60])?;
    if p1.reused_tokens != 0
        || p2.reused_tokens != 4
        || p2.prefill_tokens != 2
        || p3.reused_tokens != 0
        || p3.invalidation_reason != KvInvalidationReason::ModelChanged
        || p4.reused_tokens != 0
        || p4.invalidation_reason != KvInvalidationReason::ModelChanged
        || p5.reused_tokens != 0
        || p5.invalidation_reason != KvInvalidationReason::ThinkingToggled
        || p6.reused_tokens != 0
        || p6.invalidation_reason != KvInvalidationReason::ToolsRevisionChanged
    {
        return Err(LlmPolicyError::SelftestFailed(String::from(
            "KV prefix reuse/invalidation check failed",
        )));
    }
    let kv_stats = kv.stats();

    // 6. Speculative draft ramp to k=7 + cooldown + parity fault fail-closed latch.
    let mut spec = SpeculativeDraftController::new(2);
    let mut peak_depth = spec.current_depth();
    for (idx, workers) in [1u16, 4, 8, 16, 32].into_iter().enumerate() {
        let d = spec.current_depth();
        let mut tokens = [0u32; MAX_DRAFT_DEPTH as usize + 1];
        let count = usize::from(d) + 1;
        for (t, slot) in tokens[..count].iter_mut().enumerate() {
            *slot = 1000 + (idx as u32) * 16 + t as u32;
        }
        let slice = &tokens[..count];
        let sum = spec.verify_lossless_speculative_round(slice, slice, d, d, workers, 64)?;
        peak_depth = peak_depth.max(sum.next_depth);
    }
    if peak_depth != MAX_DRAFT_DEPTH {
        let mut msg = String::with_capacity(64);
        msg.push_str("expected speculative depth ramp to ");
        crate::notices::push_u64_dec(&mut msg, u64::from(MAX_DRAFT_DEPTH));
        msg.push_str(", reached ");
        crate::notices::push_u64_dec(&mut msg, u64::from(peak_depth));
        return Err(LlmPolicyError::SelftestFailed(msg));
    }
    // Low acceptance drop + cooldown.
    let low = spec.verify_lossless_speculative_round(&[99], &[99], 7, 0, 8, 32)?;
    if low.cooldown_remaining == 0 || low.next_depth >= 7 {
        return Err(LlmPolicyError::SelftestFailed(String::from(
            "expected cooldown and depth reduction on 0% acceptance",
        )));
    }
    // Parity divergence immediately disables drafting fail-closed.
    let div = spec.verify_lossless_speculative_round(&[1, 2, 999], &[1, 2, 3], 2, 2, 16, 32);
    let parity_fault_fail_closed_verified =
        matches!(div, Err(LlmPolicyError::DraftParityDivergence(_)))
            && !spec.is_enabled()
            && spec.fault_receipt().is_some();
    if !parity_fault_fail_closed_verified {
        return Err(LlmPolicyError::SelftestFailed(String::from(
            "parity divergence did not disable drafting fail-closed",
        )));
    }

    Ok(LlmPolicySelftestReport {
        pacer_checks_passed: pacer_checks,
        max_graphics_step_budget_us: max_gfx_step,
        thermal_hysteresis_verified,
        kv_queries_verified: kv_stats.total_queries,
        kv_invalidations_verified: kv_stats.full_resets,
        speculative_rounds_verified: spec.total_rounds(),
        peak_draft_depth_reached: peak_depth,
        parity_fault_fail_closed_verified,
    })
}
