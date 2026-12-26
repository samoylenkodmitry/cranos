#![forbid(unsafe_code)]

//! Deterministic capability-based GPU startup and model-load ownership policy (`#5`, `#415`).
//!
//! Replaces ad-hoc idle GPU-service teardown and any "last GPU owner persisted across reboot"
//! heuristic with a pure policy derived solely from live hardware and system capabilities:
//!
//! - When total host RAM is at least [`MIN_SHARED_GPU_RAM_BYTES`] (16 GiB), a `gpu-service`
//!   image and IOMMU passthrough prerequisites are available, and the user did not explicitly
//!   force native-only mode, CranOS prefers [`GpuStartupMode::SharedGpuService`] at startup and
//!   for model loads so offline LLM inference and Venus GPU-accelerated apps coexist immediately
//!   without tearing down the service or rebooting.
//! - When total host RAM is below 16 GiB, the `gpu-service` image or IOMMU passthrough is
//!   absent (e.g. Linux-free self-hosting, recovery media, or low-RAM hosts), or explicit
//!   native-only mode is requested, CranOS keeps bare-metal [`GpuStartupMode::NativeGsp`] as a
//!   first-class supported path.
//! - Whenever an active or idle `gpu-service` is already running and shared-card compute is
//!   available (and native-only mode was not explicitly forced), model loads attach directly to
//!   the shared card and never call `stop_idle_service`.

use alloc::string::String;

use crate::boot_profile::PreferredBackend;
use crate::model_load::GSP_AUTOSTART_DELAY_NS;
use crate::openai_sse::push_u64_dec;

/// Minimum total usable host RAM required to prefer [`GpuStartupMode::SharedGpuService`]
/// by default (`16 GiB`). Hosts below this threshold stay on bare-metal native GSP by default.
pub const MIN_SHARED_GPU_RAM_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// Maximum non-blocking wait for an already-booting `gpu-service` micro-VM to complete
/// `OP_HELLO` during model loading before falling back gracefully.
pub const SHARED_GPU_SERVICE_READY_TIMEOUT_NS: u64 = 15_000_000_000;

/// Explicit user/system override for GPU startup ownership.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuModePreference {
    /// Select automatically from live hardware and image capabilities (default).
    #[default]
    Auto,
    /// Explicitly force bare-metal native GSP only (Linux-free / native-only mode).
    NativeOnly,
}

impl GpuModePreference {
    /// Stable lowercase configuration value (`"auto"` or `"native"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::NativeOnly => "native",
        }
    }

    /// Parses a persistent configuration value (`"auto"`, `"native"`, `"native_only"`,
    /// or `"linux_free"`).
    #[inline]
    pub fn parse(raw: &str) -> Option<Self> {
        let s = raw.trim();
        match s.len() {
            4 if s.eq_ignore_ascii_case("auto") => Some(Self::Auto),
            6 if s.eq_ignore_ascii_case("native") => Some(Self::NativeOnly),
            10 if s.eq_ignore_ascii_case("linux_free") => Some(Self::NativeOnly),
            11 if s.eq_ignore_ascii_case("native_only") => Some(Self::NativeOnly),
            _ => None,
        }
    }

    /// Encodes to a compact atomic-storable tag.
    #[inline]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Auto => 0,
            Self::NativeOnly => 1,
        }
    }

    /// Decodes from [`Self::to_u8`], defaulting unknown tags safely to [`Self::Auto`].
    #[inline]
    pub const fn from_u8(val: u8) -> Self {
        match val {
            1 => Self::NativeOnly,
            _ => Self::Auto,
        }
    }
}

/// Deterministic GPU ownership mode selected from current host capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuStartupMode {
    /// Shared GPU-service micro-VM owns the physical card for both Venus apps and offline LLM.
    SharedGpuService,
    /// Bare-metal native GSP driver owns the physical card directly.
    NativeGsp,
    /// No supported physical GPU available on this host (or hypervisor environment).
    None,
}

impl GpuStartupMode {
    /// Stable diagnostic label for JSON status and logs.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SharedGpuService => "shared_gpu_service",
            Self::NativeGsp => "native_gsp",
            Self::None => "none",
        }
    }

    /// Encodes to a compact atomic-storable tag.
    #[inline]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::None => 0,
            Self::NativeGsp => 1,
            Self::SharedGpuService => 2,
        }
    }

    /// Decodes from [`Self::to_u8`], defaulting unknown tags to [`Self::None`].
    #[inline]
    pub const fn from_u8(val: u8) -> Self {
        match val {
            1 => Self::NativeGsp,
            2 => Self::SharedGpuService,
            _ => Self::None,
        }
    }
}

/// Live hardware and image capabilities evaluated to select GPU ownership deterministically.
///
/// Intentionally carries no persisted "last GPU owner" history: startup mode depends strictly
/// on current RAM, GPU/IOMMU hardware, `gpu-service` image presence, and explicit override.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuHostCapabilities {
    pub total_ram_bytes: u64,
    pub has_supported_gpu: bool,
    pub is_hypervisor: bool,
    pub gpu_service_image_available: bool,
    pub iommu_available: bool,
    pub lapic_timer_ready: bool,
    pub preference: GpuModePreference,
}

/// Selects the deterministic GPU ownership mode from current host capabilities alone.
#[inline]
pub const fn select_gpu_startup_mode(caps: &GpuHostCapabilities) -> GpuStartupMode {
    if caps.is_hypervisor || !caps.has_supported_gpu {
        return GpuStartupMode::None;
    }
    if matches!(caps.preference, GpuModePreference::NativeOnly) {
        return GpuStartupMode::NativeGsp;
    }
    if caps.total_ram_bytes >= MIN_SHARED_GPU_RAM_BYTES
        && caps.gpu_service_image_available
        && caps.iommu_available
        && caps.lapic_timer_ready
    {
        return GpuStartupMode::SharedGpuService;
    }
    GpuStartupMode::NativeGsp
}

/// Live runtime state evaluated by [`evaluate_gpu_startup`] for non-blocking post-desktop bring-up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuStartupInputs {
    pub capabilities: GpuHostCapabilities,
    pub elapsed_since_interactive_ns: u64,
    pub core_volumes_ready: bool,
    pub startup_done: bool,
    pub gsp_ready_or_initializing: bool,
    pub user_unloaded: bool,
    pub iommu_assigned_or_quarantined: bool,
    pub gpu_service_active: bool,
    pub direct_gpu_active: bool,
    pub vr_active: bool,
    pub model_loading: bool,
    pub boot_autostart_gpu_pending: bool,
    pub native_crash_mark_present: bool,
    pub shared_service_failed: bool,
}

/// Non-blocking startup action returned by [`evaluate_gpu_startup`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuStartupDecision {
    /// Keep polling without blocking Core 0 or touching GPU hardware yet.
    Wait,
    /// Launch the shared GPU-service micro-VM asynchronously off Core 0.
    StartSharedGpuService,
    /// Launch the bare-metal native GSP driver asynchronously (with crash-mark protection).
    StartNativeGsp,
    /// Skip automatic GPU bring-up for the remainder of this boot with a diagnostic reason.
    Skip(&'static str),
}

impl GpuStartupDecision {
    /// Stable lowercase diagnostic label.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wait => "wait",
            Self::StartSharedGpuService => "start_shared_gpu_service",
            Self::StartNativeGsp => "start_native_gsp",
            Self::Skip(_) => "skip",
        }
    }

    /// Writes a compact JSON representation of this startup decision into `out` with zero heap
    /// allocations once `out` has capacity.
    pub fn write_json_into(self, out: &mut String, caps: &GpuHostCapabilities) {
        out.clear();
        out.push_str("{\"decision\":\"");
        out.push_str(self.as_str());
        out.push_str("\",\"skip_reason\":");
        match self {
            Self::Skip(reason) => {
                out.push('"');
                out.push_str(reason);
                out.push('"');
            }
            _ => out.push_str("null"),
        }
        out.push_str(",\"selected_mode\":\"");
        out.push_str(select_gpu_startup_mode(caps).as_str());
        out.push_str("\",\"preference\":\"");
        out.push_str(caps.preference.as_str());
        out.push_str("\",\"total_ram_mib\":");
        push_u64_dec(out, caps.total_ram_bytes >> 20);
        out.push('}');
    }
}

/// Pure policy driving asynchronous post-desktop GPU startup without blocking Core 0 readiness.
///
/// - Never starts GPU hardware before `core_volumes_ready` so `gpu-service` image discovery on
///   primary storage completes before any mode decision is acted on.
/// - When [`select_gpu_startup_mode`] chooses [`GpuStartupMode::SharedGpuService`] and no prior
///   shared startup attempt failed on this boot, immediately starts `gpu-service` asynchronously
///   once core volumes are ready so Venus apps and offline LLM share the card right away.
/// - When [`select_gpu_startup_mode`] chooses [`GpuStartupMode::NativeGsp`] (or shared startup
///   failed and fell back), enforces the existing idle delay, startup completion, and crash-mark
///   safety guards before starting bare-metal native GSP.
#[inline]
pub const fn evaluate_gpu_startup(inputs: &GpuStartupInputs) -> GpuStartupDecision {
    if inputs.capabilities.is_hypervisor || !inputs.capabilities.has_supported_gpu {
        return GpuStartupDecision::Skip("no_supported_gpu");
    }
    if inputs.user_unloaded {
        return GpuStartupDecision::Skip("user_unloaded");
    }
    if inputs.gsp_ready_or_initializing {
        return GpuStartupDecision::Skip("already_active");
    }
    if inputs.gpu_service_active {
        return GpuStartupDecision::Skip("shared_gpu_active");
    }
    if inputs.direct_gpu_active || inputs.vr_active || inputs.iommu_assigned_or_quarantined {
        return GpuStartupDecision::Skip("gpu_in_use");
    }
    if inputs.model_loading {
        return GpuStartupDecision::Skip("model_loading");
    }
    if !inputs.core_volumes_ready {
        return GpuStartupDecision::Wait;
    }

    let mode = select_gpu_startup_mode(&inputs.capabilities);
    if matches!(mode, GpuStartupMode::SharedGpuService) && !inputs.shared_service_failed {
        return GpuStartupDecision::StartSharedGpuService;
    }

    if inputs.native_crash_mark_present {
        return GpuStartupDecision::Skip("previous_crash_mark");
    }
    if !inputs.startup_done
        || inputs.boot_autostart_gpu_pending
        || inputs.elapsed_since_interactive_ns < GSP_AUTOSTART_DELAY_NS
    {
        return GpuStartupDecision::Wait;
    }
    GpuStartupDecision::StartNativeGsp
}

/// Runtime state of the GPU-service micro-VM observed when a model load begins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharedServiceState {
    /// GPU-service micro-VM is not running.
    Idle,
    /// GPU-service micro-VM is currently booting before `OP_HELLO`.
    Starting,
    /// GPU-service completed `OP_HELLO` and accepts shared compute-worker attachments.
    Ready,
    /// GPU-service is currently tearing down.
    Stopping,
    /// GPU-service failed or IOMMU is quarantined.
    Unavailable,
}

impl SharedServiceState {
    /// Stable lowercase diagnostic label.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Starting => "starting",
            Self::Ready => "ready",
            Self::Stopping => "stopping",
            Self::Unavailable => "unavailable",
        }
    }
}

/// Returns `true` when an already active or idle `gpu-service` must be kept running for
/// shared-card LLM compute rather than torn down via `stop_idle_service`.
#[inline]
pub const fn should_preserve_gpu_service_for_llm(
    preference: GpuModePreference,
    shared_service: SharedServiceState,
    shared_card_unsupported: bool,
) -> bool {
    !matches!(preference, GpuModePreference::NativeOnly)
        && !shared_card_unsupported
        && matches!(
            shared_service,
            SharedServiceState::Ready | SharedServiceState::Starting
        )
}

/// Inputs evaluated by [`evaluate_model_load_gpu`] when attaching GPU compute for an LLM load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelLoadGpuInputs {
    pub capabilities: GpuHostCapabilities,
    pub requested_backend: PreferredBackend,
    pub compute_already_ready: bool,
    pub native_gsp_ready: bool,
    pub iommu_gpu_assigned: bool,
    pub direct_gpu_active: bool,
    pub shared_service: SharedServiceState,
    pub shared_card_unsupported: bool,
}

/// Action chosen for GPU preparation during model loading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelLoadGpuAction {
    /// Run strictly on CPU (explicit CPU request, hypervisor, no supported GPU, or direct-GPU app).
    CpuOnly,
    /// Reuse the already attached native GSP or shared-card compute backend.
    UseExistingCompute,
    /// Attach directly to the ready shared `gpu-service` compute worker without tearing it down.
    AttachSharedCard,
    /// Start `gpu-service` asynchronously (overlapping with GGUF streaming) and attach once ready.
    StartSharedServiceAndAttach,
    /// Keep the already-booting `gpu-service` running (overlapping with GGUF streaming) and attach.
    WaitSharedServiceAndAttach,
    /// Initialize bare-metal native GSP directly (`NativeGsp` capability path).
    InitNativeGsp,
    /// Stop an idle non-display GPU service before initializing native GSP; used only when
    /// native-only mode is explicitly forced, shared compute is unsupported, or teardown is
    /// already underway.
    StopIdleServiceThenInitNativeGsp,
}

impl ModelLoadGpuAction {
    /// Stable lowercase diagnostic label.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CpuOnly => "cpu_only",
            Self::UseExistingCompute => "use_existing_compute",
            Self::AttachSharedCard => "attach_shared_card",
            Self::StartSharedServiceAndAttach => "start_shared_service_and_attach",
            Self::WaitSharedServiceAndAttach => "wait_shared_service_and_attach",
            Self::InitNativeGsp => "init_native_gsp",
            Self::StopIdleServiceThenInitNativeGsp => "stop_idle_service_then_init_native_gsp",
        }
    }

    /// Writes a compact JSON representation of this model-load GPU action into `out` with zero
    /// heap allocations once `out` has capacity.
    pub fn write_json_into(self, out: &mut String, inputs: &ModelLoadGpuInputs) {
        out.clear();
        out.push_str("{\"action\":\"");
        out.push_str(self.as_str());
        out.push_str("\",\"shared_service\":\"");
        out.push_str(inputs.shared_service.as_str());
        out.push_str("\",\"startup_mode\":\"");
        out.push_str(select_gpu_startup_mode(&inputs.capabilities).as_str());
        out.push_str("\",\"preserve_service\":");
        out.push_str(
            if should_preserve_gpu_service_for_llm(
                inputs.capabilities.preference,
                inputs.shared_service,
                inputs.shared_card_unsupported,
            ) {
                "true"
            } else {
                "false"
            },
        );
        out.push('}');
    }
}

/// Pure policy deciding how a model load obtains GPU compute without unnecessary teardowns.
#[inline]
pub const fn evaluate_model_load_gpu(inputs: &ModelLoadGpuInputs) -> ModelLoadGpuAction {
    if matches!(inputs.requested_backend, PreferredBackend::Cpu) {
        return ModelLoadGpuAction::CpuOnly;
    }
    if inputs.compute_already_ready {
        return ModelLoadGpuAction::UseExistingCompute;
    }
    if inputs.capabilities.is_hypervisor || !inputs.capabilities.has_supported_gpu {
        return ModelLoadGpuAction::CpuOnly;
    }
    if inputs.direct_gpu_active {
        return ModelLoadGpuAction::CpuOnly;
    }

    let preserve_service = should_preserve_gpu_service_for_llm(
        inputs.capabilities.preference,
        inputs.shared_service,
        inputs.shared_card_unsupported,
    );

    match inputs.shared_service {
        SharedServiceState::Ready => {
            if preserve_service {
                ModelLoadGpuAction::AttachSharedCard
            } else {
                ModelLoadGpuAction::StopIdleServiceThenInitNativeGsp
            }
        }
        SharedServiceState::Starting => {
            if preserve_service {
                ModelLoadGpuAction::WaitSharedServiceAndAttach
            } else {
                ModelLoadGpuAction::StopIdleServiceThenInitNativeGsp
            }
        }
        SharedServiceState::Stopping => ModelLoadGpuAction::StopIdleServiceThenInitNativeGsp,
        SharedServiceState::Unavailable => {
            if inputs.iommu_gpu_assigned {
                ModelLoadGpuAction::StopIdleServiceThenInitNativeGsp
            } else {
                ModelLoadGpuAction::InitNativeGsp
            }
        }
        SharedServiceState::Idle => {
            if inputs.iommu_gpu_assigned {
                return ModelLoadGpuAction::StopIdleServiceThenInitNativeGsp;
            }
            if inputs.native_gsp_ready {
                return ModelLoadGpuAction::UseExistingCompute;
            }
            let mode = select_gpu_startup_mode(&inputs.capabilities);
            if matches!(mode, GpuStartupMode::SharedGpuService) && !inputs.shared_card_unsupported {
                ModelLoadGpuAction::StartSharedServiceAndAttach
            } else {
                ModelLoadGpuAction::InitNativeGsp
            }
        }
    }
}
