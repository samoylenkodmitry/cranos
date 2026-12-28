//! Boot milestones, zero-block telemetry, and LLM model/inference status JSON formatting.

use alloc::string::String;
use core::fmt::Write as _;
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

use cranos_net::http::write_json_escaped;
use cranos_runtime::kernel_net_process_hotpath::write_model_row_json_into;

use super::stack::{NET_STATE, is_airgap};

pub(super) static MODEL_LOADING_ACTIVE: AtomicBool = AtomicBool::new(false);
static QUEUED_PROMPT_PENDING: AtomicBool = AtomicBool::new(false);

static BOOT_MILESTONES: std::sync::Mutex<cranos_runtime::boot_profile::BootMilestones> =
    std::sync::Mutex::new(cranos_runtime::boot_profile::BootMilestones::new());

static ZERO_BLOCK_MODE: AtomicU8 = AtomicU8::new(0);
static ZERO_BLOCK_DRAIN: AtomicBool = AtomicBool::new(false);
static ZERO_BLOCK_MODELS_BOOT: AtomicBool = AtomicBool::new(false);
static ZERO_BLOCK_ZIMS_BOOT: AtomicBool = AtomicBool::new(false);
static ZERO_BLOCK_GSP_EAGER: AtomicBool = AtomicBool::new(false);
static BOOT_GGUF_SCAN_US: AtomicU64 = AtomicU64::new(0);
static BOOT_ZIM_SCAN_US: AtomicU64 = AtomicU64::new(0);
static BOOT_GSP_INIT_US: AtomicU64 = AtomicU64::new(0);

pub fn set_model_loading(active: bool) {
    MODEL_LOADING_ACTIVE.store(active, Ordering::Release);
}

pub fn set_queued_prompt_pending(pending: bool) {
    QUEUED_PROMPT_PENDING.store(pending, Ordering::Release);
}

pub fn record_desktop_interactive(ms: u64) {
    BOOT_MILESTONES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .mark_desktop_interactive(ms);
}

pub fn record_model_ready(ms: u64, tools_ready: bool) {
    BOOT_MILESTONES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .mark_model_ready(ms, tools_ready);
}

pub fn record_model_unloaded() {
    BOOT_MILESTONES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .mark_model_unloaded();
}

pub fn record_first_token(ms: u64) {
    BOOT_MILESTONES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .mark_first_token(ms);
}

pub fn record_boot_recovery(reason: &str, cancelled: bool) {
    BOOT_MILESTONES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .mark_recovery(reason, cancelled);
}

fn write_opt_u64_json(out: &mut String, v: Option<u64>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

pub(super) fn write_milestones_json_into(out: &mut String, queued_api_prompt: bool) {
    let m = BOOT_MILESTONES.lock().unwrap_or_else(|e| e.into_inner());
    out.push_str("{\"desktop_interactive_ms\":");
    write_opt_u64_json(out, m.desktop_interactive_ms);
    out.push_str(",\"model_ready_ms\":");
    write_opt_u64_json(out, m.model_ready_ms);
    out.push_str(",\"tools_ready_ms\":");
    write_opt_u64_json(out, m.tools_ready_ms);
    out.push_str(",\"first_token_ms\":");
    write_opt_u64_json(out, m.first_token_ms);
    let _ = write!(
        out,
        ",\"load_cancelled\":{},\"queued_prompt\":{},\"queued_api_prompt\":{},\"recovery_reason\":",
        m.load_cancelled,
        QUEUED_PROMPT_PENDING.load(Ordering::Acquire),
        queued_api_prompt,
    );
    match m.recovery_reason.as_deref() {
        Some(r) => {
            out.push('"');
            let _ = write_json_escaped(out, r);
            out.push('"');
        }
        None => out.push_str("null"),
    }
    out.push('}');
}

pub(super) fn write_inference_json_into(
    out: &mut String,
    info: Option<crate::llm_session::InferenceInfo>,
) {
    let Some(info) = info else {
        out.push_str("null");
        return;
    };
    let (backend, reason) = info.current();
    // CPU clients expect the original model descriptor, including after a GPU fallback.
    let cooling = match backend {
        "gpu" | "hybrid" if info.gpu_cooling() => ",\"gpu_cooling\":true",
        "gpu" | "hybrid" => ",\"gpu_cooling\":false",
        _ => "",
    };
    let _ = write!(
        out,
        "{{\"backend\":\"{backend}\",\"supports_tools\":{},\"fallback_reason\":",
        info.supports_tools
    );
    match reason {
        Some(r) => {
            let _ = write!(out, "\"{r}\"");
        }
        None => out.push_str("null"),
    }
    out.push_str(cooling);
    out.push('}');
}

pub fn inference_json(info: Option<crate::llm_session::InferenceInfo>) -> String {
    let mut out = String::with_capacity(96);
    write_inference_json_into(&mut out, info);
    out
}

/// Records the resolved zero-block boot plan for `GET /boot/zero_block` telemetry.
pub fn record_zero_block_boot_plan(plan: cranos_runtime::boot_profile::ZeroBlockBootPlan) {
    ZERO_BLOCK_MODE.store(plan.mode.to_u8(), Ordering::Release);
    ZERO_BLOCK_DRAIN.store(plan.drain_startup_before_desktop, Ordering::Release);
    ZERO_BLOCK_MODELS_BOOT.store(plan.scan_models_at_boot, Ordering::Release);
    ZERO_BLOCK_ZIMS_BOOT.store(plan.scan_zims_at_boot, Ordering::Release);
    ZERO_BLOCK_GSP_EAGER.store(plan.eager_gsp_init, Ordering::Release);
}

/// Records BSP microseconds spent scanning GGUF models at boot.
pub fn record_boot_gguf_scan_us(us: u64) {
    BOOT_GGUF_SCAN_US.store(us, Ordering::Release);
}

/// Records BSP microseconds spent scanning Kiwix ZIM archives at boot.
pub fn record_boot_zim_scan_us(us: u64) {
    BOOT_ZIM_SCAN_US.store(us, Ordering::Release);
}

/// Records BSP microseconds spent initializing GPU GSP eagerly at boot.
pub fn record_boot_gsp_init_us(us: u64) {
    BOOT_GSP_INIT_US.store(us, Ordering::Release);
}

pub(super) fn zero_block_boot_json() -> String {
    use cranos_runtime::boot_profile::{
        BootModeKind, LazyDiscoveryPhase, ZeroBlockBootTelemetry, write_zero_block_boot_json_into,
    };
    let models_scanned = crate::model_loader::is_models_scanned();
    let models_scanning = crate::model_loader::is_models_scanning();
    let zim_scanned = crate::zim::is_scanned();
    let zim_scanning = crate::zim::is_scanning();
    let telemetry = ZeroBlockBootTelemetry {
        mode: BootModeKind::from_u8(ZERO_BLOCK_MODE.load(Ordering::Acquire)),
        drain_startup_before_desktop: ZERO_BLOCK_DRAIN.load(Ordering::Acquire),
        models_scanned_at_boot: ZERO_BLOCK_MODELS_BOOT.load(Ordering::Acquire),
        zims_scanned_at_boot: ZERO_BLOCK_ZIMS_BOOT.load(Ordering::Acquire),
        gsp_eager_init: ZERO_BLOCK_GSP_EAGER.load(Ordering::Acquire),
        boot_gguf_scan_us: BOOT_GGUF_SCAN_US.load(Ordering::Acquire),
        boot_zim_scan_us: BOOT_ZIM_SCAN_US.load(Ordering::Acquire),
        boot_gsp_init_us: BOOT_GSP_INIT_US.load(Ordering::Acquire),
        models_scanned,
        zim_scanned,
        models_discovery_phase: LazyDiscoveryPhase::from_flags(models_scanning, models_scanned),
        zim_discovery_phase: LazyDiscoveryPhase::from_flags(zim_scanning, zim_scanned),
        models_off_ui_scans: crate::model_loader::models_off_ui_scan_count(),
        zim_off_ui_scans: crate::zim::off_ui_scan_count(),
    };
    let mut out = String::with_capacity(384);
    write_zero_block_boot_json_into(&mut out, &telemetry);
    out
}

/// Formats the `GET /models` JSON payload from an already-discovered model list (used by
/// off-UI-thread `PendingHttpAction::ListModels` without blocking Core 0).
pub fn format_models_list_json(models: &[crate::ext4::DiscoveredModel]) -> String {
    let (active_name, inference) = {
        let guard = NET_STATE.lock();
        guard.as_ref().map_or((String::new(), None), |st| {
            (st.active_model_name.clone(), st.inference)
        })
    };
    let mut body = String::with_capacity(256 + models.len() * 192);
    body.push_str("{\"active\":\"");
    let _ = write_json_escaped(&mut body, &active_name);
    body.push_str("\",\"inference\":");
    write_inference_json_into(&mut body, inference);
    body.push_str(",\"models\":[");
    for (i, m) in models.iter().enumerate() {
        let dpath = m.display_path();
        write_model_row_json_into(
            &mut body,
            i,
            &m.title,
            &m.filename,
            &dpath,
            &m.arch,
            m.size_bytes / (1024 * 1024),
        );
    }
    let vb = crate::vram_arbiter::current_ui_vram_budget();
    let _ = writeln!(
        body,
        "],\"vram_budget\":{{\"ui_reserve_mib\":{},\"model_budget_mib\":{},\"kv_budget_mib\":{},\"chunk_deadline_us\":{}}}}}",
        vb.ui_reserve_mib(),
        vb.model_budget_mib(),
        vb.kv_budget_mib(),
        crate::vram_arbiter::chunk_deadline_us(),
    );
    body
}

pub fn set_active_model(session: Option<&crate::llm_session::LlmSession>) {
    if is_airgap() {
        return;
    }
    if let Some(st) = NET_STATE.lock().as_mut() {
        st.active_model_name.clear();
        if let Some(s) = session {
            st.active_model_name.push_str(s.model_name());
        }
        st.inference = session.map(|s| s.inference());
    }
}
