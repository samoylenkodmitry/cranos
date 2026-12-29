use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::kernel_core_loop_hotpath::{
    SessionSummaryView, write_session_model_detail_into, write_session_model_name_into,
};

use crate::llm_session::{LlmSession, PerfMetrics, SessionPhase};
use crate::ui::{SystemSummary, UiShared};
use crate::{
    cpu, desktop, gpu_bridge, gsp_autostart, kprintln, mem, model_loader, net, nvgpu, nvgpu_exec,
    power, vram_arbiter,
};

use super::api_stream::{ActiveApiStream, finish_active_api};
use super::gpu::{effective_gpu_status_str, model_has_gpu};

pub(crate) fn set_str_in_place(dst: &mut String, src: &str) {
    if dst != src {
        dst.clear();
        dst.push_str(src);
    }
}

pub(crate) fn apply_session_summary(sys: &mut SystemSummary, session: Option<&LlmSession>) {
    match session {
        Some(s) => {
            let (experts_used, experts_total) = if s.is_moe() { s.experts_info() } else { (0, 0) };
            let view = SessionSummaryView {
                model_name: s.model_name(),
                model_arch: s.model_arch(),
                model_size_mib: s.model_size_mib(),
                parse_ms: s.parse_ms,
                backend: s.backend(),
                is_moe: s.is_moe(),
                physical_layers: s.physical_layers(),
                logical_layers: s.logical_layers(),
                experts_used,
                experts_total,
                worker_count: s.worker_count(),
                decode_worker_count: s.decode_worker_count(),
            };
            write_session_model_detail_into(&mut sys.model_detail, &view);
            write_session_model_name_into(&mut sys.model_name, s.model_name(), s.model_size_mib());
            sys.has_model = true;
            sys.is_looped = s.is_looped();
            sys.has_routecrack = s.has_routecrack();
            sys.has_tools = s.supports_tools();
        }
        None => {
            sys.model_name.clear();
            sys.model_name.push_str("No Model Loaded");
            sys.model_detail.clear();
            sys.model_detail
                .push_str("Open Models and load one of the models on the disks.");
            sys.has_model = false;
            sys.is_looped = false;
            sys.has_routecrack = false;
            sys.has_tools = false;
        }
    }
}

pub(crate) fn activate_session(
    s: &mut UiShared,
    sess: &LlmSession,
    idx: Option<usize>,
    profile: cranos_runtime::boot_profile::BootProfile,
) {
    apply_session_summary(&mut s.sys, Some(sess));
    net::set_active_model(Some(sess));
    vram_arbiter::set_llm_loaded(true);
    s.active_model_idx = idx;
    s.loading_progress = None;
    s.load_error = None;
    if let Some(thinking) = profile.thinking {
        s.thinking = thinking;
    }
    s.tools_enabled = match profile.tools {
        Some(want) => want && sess.supports_tools(),
        None => sess.supports_tools(),
    };
    s.loopcd_label = "OFF";
    s.messages.clear();
    s.perf = PerfMetrics::default();
    s.phase = SessionPhase::Idle;
    s.scroll_to_top();
    s.pin_to_bottom = true;
    s.thermal_pill = power::format_header_pill();
    let (backend, reason) = sess.inference().current();
    let ready_ms = cpu::now_nanos() / 1_000_000;
    net::record_model_ready(ready_ms, s.tools_enabled);
    kprintln!(
        "[MODEL_READY] boot_ms={} model='{}' backend={} tools={} fallback_reason={}",
        ready_ms,
        sess.model_name(),
        backend,
        s.tools_enabled,
        reason.unwrap_or("none")
    );
    if s.tools_enabled {
        kprintln!("[TOOLS_READY] boot_ms={}", ready_ms);
    }
    s.notify();
}

pub(crate) fn show_chat(s: &mut UiShared) {
    s.desktop.close(desktop::AppId::Models);
    s.desktop.open_or_focus(desktop::AppId::Chat);
    s.notify();
}

pub(crate) fn unload_active_model_async(
    source: &str,
    gsp_autostart: &mut gsp_autostart::GspAutoStart,
    active_model_load: &mut model_loader::ActiveModelLoad,
    session: &mut Option<LlmSession>,
    active_api: &mut Option<ActiveApiStream>,
    shared: &Rc<core::cell::RefCell<UiShared>>,
) {
    gsp_autostart.cancel_pending("user_unloaded");
    active_model_load.cancel(shared, "Model load cancelled");
    let t_drop0 = cpu::now_nanos();
    let had_session = if let Some(mut sess) = session.take() {
        sess.stop();
        if let Some(api) = active_api.take() {
            finish_active_api(api, &mut sess);
        }
        drop(sess);
        true
    } else {
        false
    };
    let gpu_drop_us = cpu::now_nanos().saturating_sub(t_drop0) / 1_000;
    let should_release = had_session
        || mem::is_model_arena_release_pending()
        || nvgpu_exec::is_shared_compute_ready()
        || nvgpu_exec::is_shared_compute_lost()
        || !gpu_bridge::is_card_link_closed();
    if should_release {
        let mut timing = mem::begin_release_model_arena();
        timing.gpu_drop_us = gpu_drop_us;
        if had_session {
            vram_arbiter::set_llm_loaded(false);
            net::set_active_model(None);
            net::record_model_unloaded();
        }
        kprintln!(
            "[llm] unload timing ({source}): gpu_drop_us={} win_close_us={} arena_us={} deferred={}",
            timing.gpu_drop_us,
            timing.win_close_us,
            timing.arena_us,
            timing.deferred
        );
        if had_session {
            kprintln!(
                "[llm] {source} unloaded active model (arena_deferred={})",
                timing.deferred
            );
        }
    }
    if nvgpu::is_ready() {
        let _ = nvgpu::unload_gsp();
    }
    let mut s = shared.borrow_mut();
    apply_session_summary(&mut s.sys, None);
    s.active_model_idx = None;
    let gpu_ready = model_has_gpu();
    s.gpu_ready = gpu_ready;
    set_str_in_place(
        &mut s.gpu_status,
        effective_gpu_status_str(gpu_ready, gpu_bridge::desktop_status()),
    );
    s.messages.clear();
    s.draft.clear();
    s.perf = PerfMetrics::default();
    s.phase = SessionPhase::Idle;
    s.desktop.open_or_focus(desktop::AppId::Models);
    s.notify();
}
