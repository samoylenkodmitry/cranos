use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_core_loop_hotpath::{
    SessionSummaryView, write_session_model_detail_into, write_session_model_name_into,
    write_tool_outcome_json_into,
};
use cranos_runtime::kernel_lib_spine_hotpath::join2;

use crate::cranpose_host::CranposeHost;
#[cfg(feature = "desktop-demo")]
use crate::demo_host;
use crate::llm_session::{LlmSession, PerfMetrics, SessionPhase};
use crate::ui::{ChatMessage, SystemSummary, UiAction, UiShared};
use crate::{
    cpu, desktop, fb, gpu_bridge, gpu_status, gsp_autostart, iommu, kprintln, mem, model_loader,
    net, nvgpu, nvgpu_card, nvgpu_exec, nvme, openai, power, tools, vram_arbiter,
};

use crate::desktop_host::*;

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

pub(crate) fn model_has_gpu() -> bool {
    nvgpu::is_ready() || nvgpu_exec::is_shared_compute_ready()
}

pub(crate) fn effective_gpu_status_str(
    model_has_gpu: bool,
    venus_gpu: gpu_status::GpuStatus,
) -> &'static str {
    if model_has_gpu {
        "Runs on the graphics card"
    } else if matches!(venus_gpu, gpu_status::GpuStatus::Starting) {
        "The graphics card starts"
    } else if matches!(venus_gpu, gpu_status::GpuStatus::Venus(0)) {
        "Shared graphics card ready"
    } else if !matches!(
        venus_gpu,
        gpu_status::GpuStatus::Idle | gpu_status::GpuStatus::Failed
    ) {
        "An app uses the graphics card"
    } else if nvgpu::has_supported_gpu() {
        "The graphics card is free"
    } else {
        "Runs on the processor"
    }
}

pub(crate) fn effective_gpu_status(
    model_has_gpu: bool,
    venus_gpu: gpu_status::GpuStatus,
) -> String {
    String::from(effective_gpu_status_str(model_has_gpu, venus_gpu))
}

pub(crate) fn set_str_in_place(dst: &mut String, src: &str) {
    if dst != src {
        dst.clear();
        dst.push_str(src);
    }
}

pub(crate) fn init_gpu_and_update_ui(
    shared: &Rc<std::cell::RefCell<UiShared>>,
    ui: &mut CranposeHost,
    hw_fb: &mut fb::Framebuffer,
    show_cursor: bool,
    record_error: bool,
) -> bool {
    if nvgpu::is_ready() {
        return true;
    }
    if iommu::is_gpu_assigned() {
        let mut s = shared.borrow_mut();
        s.gpu_ready = false;
        set_str_in_place(
            &mut s.gpu_status,
            effective_gpu_status_str(false, gpu_bridge::desktop_status()),
        );
        if record_error {
            let msg = cranos_runtime::user_message::gpu_busy_notice();
            s.desktop.show_toast(msg.clone(), cpu::now_nanos());
            s.load_error = Some(msg);
        }
        s.notify();
        return false;
    }
    {
        let mut s = shared.borrow_mut();
        set_str_in_place(&mut s.gpu_status, "The graphics card starts");
        s.notify();
    }
    render_cranpose_frame(ui, hw_fb, show_cursor);
    let ok = match nvgpu::init_gsp() {
        Ok(msg) => {
            #[cfg(feature = "wgpu-custom")]
            crate::wgpu_custom::reset_gr_fault();
            kprintln!("[nvgpu] {}", msg);
            let mut s = shared.borrow_mut();
            s.gpu_ready = true;
            set_str_in_place(
                &mut s.gpu_status,
                effective_gpu_status_str(true, gpu_bridge::desktop_status()),
            );
            s.load_error = None;
            s.notify();
            true
        }
        Err(e) => {
            kprintln!("[nvgpu] init skipped/failed: {}", e);
            let mut s = shared.borrow_mut();
            s.gpu_ready = false;
            let next_status = if record_error {
                "The graphics card did not start"
            } else {
                effective_gpu_status_str(false, gpu_bridge::desktop_status())
            };
            set_str_in_place(&mut s.gpu_status, next_status);
            if record_error {
                s.desktop.show_toast(
                    join2(
                        "The graphics card did not start. The processor does its work: ",
                        &e,
                    ),
                    cpu::now_nanos(),
                );
                s.load_error = Some(e);
            }
            s.notify();
            false
        }
    };
    render_cranpose_frame(ui, hw_fb, show_cursor);
    ok
}

pub(crate) fn start_boot_gpu_by_policy(
    shared: &Rc<std::cell::RefCell<UiShared>>,
    ui: &mut CranposeHost,
    hw_fb: &mut fb::Framebuffer,
    show_cursor: bool,
) {
    match gsp_autostart::preferred_startup_mode_sync() {
        cranos_runtime::gpu_startup_policy::GpuStartupMode::SharedGpuService => {
            if !gpu_bridge::prewarm_service_if_idle() && !iommu::is_gpu_assigned() {
                init_gpu_and_update_ui(shared, ui, hw_fb, show_cursor, false);
            }
        }
        cranos_runtime::gpu_startup_policy::GpuStartupMode::NativeGsp => {
            init_gpu_and_update_ui(shared, ui, hw_fb, show_cursor, false);
        }
        cranos_runtime::gpu_startup_policy::GpuStartupMode::None => {}
    }
}

pub(crate) fn ensure_gpu_compute_for_llm(
    shared: &Rc<std::cell::RefCell<UiShared>>,
    ui: &mut CranposeHost,
    hw_fb: &mut fb::Framebuffer,
    show_cursor: bool,
) -> bool {
    use cranos_runtime::gpu_startup_policy::{
        ModelLoadGpuAction, ModelLoadGpuInputs, SHARED_GPU_SERVICE_READY_TIMEOUT_NS,
        evaluate_model_load_gpu, select_gpu_startup_mode,
    };

    if model_has_gpu() {
        return true;
    }
    if power::snapshot().is_hypervisor || !nvgpu::has_supported_gpu() {
        return false;
    }
    let image_avail = gsp_autostart::probe_gpu_service_assets_sync();
    let capabilities = gsp_autostart::host_capabilities(image_avail);
    vram_arbiter::set_startup_gpu_mode(select_gpu_startup_mode(&capabilities));
    let inputs = ModelLoadGpuInputs {
        capabilities,
        requested_backend: cranos_runtime::boot_profile::PreferredBackend::Auto,
        compute_already_ready: false,
        native_gsp_ready: nvgpu::is_ready(),
        iommu_gpu_assigned: iommu::is_gpu_assigned(),
        direct_gpu_active: gpu_bridge::is_direct_gpu_active(),
        shared_service: gsp_autostart::current_shared_service_state(),
        shared_card_unsupported: nvgpu_card::is_shared_card_unsupported(),
    };
    let action = evaluate_model_load_gpu(&inputs);
    match action {
        ModelLoadGpuAction::CpuOnly => false,
        ModelLoadGpuAction::UseExistingCompute => true,
        ModelLoadGpuAction::AttachSharedCard
        | ModelLoadGpuAction::StartSharedServiceAndAttach
        | ModelLoadGpuAction::WaitSharedServiceAndAttach => {
            if matches!(action, ModelLoadGpuAction::StartSharedServiceAndAttach) {
                let _ = gpu_bridge::prewarm_service_if_idle();
            }
            let deadline = cpu::now_nanos().saturating_add(SHARED_GPU_SERVICE_READY_TIMEOUT_NS);
            while !gpu_bridge::is_card_service_ready()
                && matches!(
                    gpu_bridge::desktop_status(),
                    gpu_status::GpuStatus::Starting
                )
                && cpu::now_nanos() < deadline
            {
                cpu::poll_rate();
                nvme::background::poll();
                let _ = tools::poll_guest();
                cpu::busy_wait_us(500);
            }
            if gpu_bridge::is_card_service_ready() && !nvgpu_card::is_shared_card_unsupported() {
                let ready = nvgpu_exec::try_attach_shared_compute();
                kprintln!("[llm] shared gpu-service compute attached: ready={ready}");
                let mut s = shared.borrow_mut();
                s.gpu_ready = ready;
                set_str_in_place(
                    &mut s.gpu_status,
                    effective_gpu_status_str(ready, gpu_bridge::desktop_status()),
                );
                if !ready {
                    s.desktop.show_toast(
                        cranos_runtime::user_message::gpu_busy_notice(),
                        cpu::now_nanos(),
                    );
                }
                s.notify();
                return ready;
            }
            if !iommu::is_gpu_assigned() {
                return init_gpu_and_update_ui(shared, ui, hw_fb, show_cursor, true);
            }
            false
        }
        ModelLoadGpuAction::InitNativeGsp => {
            init_gpu_and_update_ui(shared, ui, hw_fb, show_cursor, true)
        }
        ModelLoadGpuAction::StopIdleServiceThenInitNativeGsp => {
            if iommu::is_gpu_assigned() {
                match gpu_bridge::stop_idle_service(false) {
                    Ok(true) => {
                        let deadline = cpu::now_nanos().saturating_add(2_500_000_000);
                        while iommu::is_gpu_assigned() && cpu::now_nanos() < deadline {
                            let _ = tools::poll_guest();
                            cpu::busy_wait_us(500);
                        }
                    }
                    Err(reason) => {
                        let ready = nvgpu_exec::try_attach_shared_compute();
                        kprintln!(
                            "[llm] keeping the graphics service: {reason}. The model shares the card: {ready}"
                        );
                        let mut s = shared.borrow_mut();
                        s.gpu_ready = ready;
                        set_str_in_place(
                            &mut s.gpu_status,
                            effective_gpu_status_str(ready, gpu_bridge::desktop_status()),
                        );
                        if !ready {
                            s.desktop.show_toast(
                                cranos_runtime::user_message::gpu_busy_notice(),
                                cpu::now_nanos(),
                            );
                        }
                        s.notify();
                        return ready;
                    }
                    Ok(false) => {}
                }
            }
            init_gpu_and_update_ui(shared, ui, hw_fb, show_cursor, true)
        }
    }
}

#[cfg(feature = "desktop-demo")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn open_demo_session(
    width: u32,
    height: u32,
    ui_scale: f32,
    tab: Option<&str>,
    gpu: bool,
    hw_fb: &mut fb::Framebuffer,
    cursor_x: f32,
    cursor_y: f32,
    cursor_moved: bool,
) -> Result<demo_host::DemoSession, String> {
    let mut session = demo_host::DemoSession::open(width, height, ui_scale, tab, gpu)?;
    match session {
        demo_host::DemoSession::Cpu(ref mut demo_host) => {
            repaint_full_cranpose(demo_host, hw_fb, cursor_moved);
        }
        #[cfg(feature = "wgpu-custom")]
        demo_host::DemoSession::Gpu(_) => {
            if cursor_moved {
                hw_fb.draw_cursor_direct(cursor_x as u32, cursor_y as u32, true);
            }
        }
    }
    #[cfg(not(feature = "wgpu-custom"))]
    let _ = (cursor_x, cursor_y);
    Ok(session)
}

#[cfg(feature = "desktop-demo")]
pub(crate) fn close_demo_session(
    demo_ui: &mut Option<demo_host::DemoSession>,
    ui: &mut CranposeHost,
    hw_fb: &mut fb::Framebuffer,
    cursor_moved: bool,
) {
    *demo_ui = None;
    demo_host::stop_audio();
    #[cfg(feature = "wgpu-custom")]
    hw_fb.reset_cursor_drawn();
    repaint_full_cranpose(ui, hw_fb, cursor_moved);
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

pub(crate) struct ActiveApiStream {
    pub(crate) conn_idx: usize,
    pub(crate) req_id: String,
    pub(crate) req_seq: u64,
    pub(crate) created: u64,
    pub(crate) model: String,
    pub(crate) stream: bool,
    pub(crate) include_usage: bool,
    pub(crate) return_token_ids: bool,
    pub(crate) external_tools: bool,
    pub(crate) max_stop_hold: usize,
    pub(crate) stop: Vec<String>,
    pub(crate) prompt_tokens: usize,
    pub(crate) cached_tokens: usize,
    pub(crate) raw_text: String,
    pub(crate) emitted_bytes: usize,
    pub(crate) tool_calls: Vec<openai::EmittedToolCall>,
    pub(crate) sent_tc_count: usize,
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

pub(crate) fn finish_active_api(mut api: ActiveApiStream, sess: &mut LlmSession) {
    for tc in sess.drain_emitted_tool_calls() {
        api.tool_calls.push(tc);
    }
    let usage = openai::UsageStats {
        prompt_tokens: api.prompt_tokens,
        cached_tokens: api.cached_tokens,
        completion_tokens: sess.metrics.tokens_generated,
    };
    if api.stream {
        let tail = &api.raw_text[api.emitted_bytes..];
        let (vis_owned, extra_calls) = if api.external_tools {
            let (vis, calls) =
                openai::extract_inline_tool_calls(tail, api.req_seq, api.tool_calls.len());
            (Some(vis), calls)
        } else {
            (None, Vec::new())
        };
        let vis_tail = vis_owned.as_deref().unwrap_or(tail);
        if !vis_tail.is_empty() {
            let ev =
                openai::format_sse_content_chunk(&api.req_id, api.created, &api.model, vis_tail);
            net::push_api_sse_chunk(api.conn_idx, ev.as_bytes());
        }
        api.tool_calls.extend(extra_calls);
        while api.sent_tc_count < api.tool_calls.len() {
            let ev = openai::format_sse_tool_call_chunk(
                &api.req_id,
                api.created,
                &api.model,
                api.sent_tc_count,
                &api.tool_calls[api.sent_tc_count],
            );
            net::push_api_sse_chunk(api.conn_idx, ev.as_bytes());
            api.sent_tc_count += 1;
        }
        let fr = if !api.tool_calls.is_empty() {
            "tool_calls"
        } else if sess.ended_by_length() {
            "length"
        } else {
            "stop"
        };
        let done_ev = openai::format_sse_done(
            &api.req_id,
            api.created,
            &api.model,
            fr,
            api.include_usage.then_some(usage),
        );
        net::push_api_sse_chunk(api.conn_idx, done_ev.as_bytes());
        net::finish_api_sse(api.conn_idx);
    } else {
        let (vis_owned, extra_calls) = if api.external_tools {
            let (vis, calls) =
                openai::extract_inline_tool_calls(&api.raw_text, api.req_seq, api.tool_calls.len());
            (Some(vis), calls)
        } else {
            (None, Vec::new())
        };
        let vis = vis_owned.as_deref().unwrap_or(&api.raw_text);
        api.tool_calls.extend(extra_calls);
        let fr = if !api.tool_calls.is_empty() {
            "tool_calls"
        } else if sess.ended_by_length() {
            "length"
        } else {
            "stop"
        };
        let body = openai::format_completion_json(
            &api.req_id,
            api.created,
            &api.model,
            vis.trim_end(),
            &api.tool_calls,
            fr,
            usage,
            api.return_token_ids.then(|| sess.completion_token_ids()),
        );
        net::finish_api_json(api.conn_idx, &body);
    }
}

pub(crate) fn finish_tool_http(
    scratch: &mut String,
    conn_idx: usize,
    outcome: &tools::ToolOutcome,
) {
    write_tool_outcome_json_into(
        scratch,
        &outcome.resolved_name,
        &outcome.display_line,
        &outcome.result_text,
    );
    net::finish_http_response(conn_idx, "200 OK", "application/json", scratch.as_bytes());
}

pub(crate) fn apply_tool_completions(
    shared: &Rc<std::cell::RefCell<UiShared>>,
    need_full_repaint: &mut bool,
    hold_static_canvas: &mut bool,
    force_render: &mut bool,
) {
    let events = tools::drain_completions();
    if events.is_empty() {
        return;
    }
    let mut s = shared.borrow_mut();
    for ev in events {
        for eff in ev.effects {
            match eff {
                cranos_runtime::tool_completion::ToolUiEffect::PowerChanged => {
                    set_str_in_place(&mut s.power_label, power::profile().label());
                    s.thermal_pill = power::format_header_pill();
                    s.notify();
                }
                cranos_runtime::tool_completion::ToolUiEffect::LoopCdChanged { label } => {
                    s.loopcd_label = label;
                    s.notify();
                }
                cranos_runtime::tool_completion::ToolUiEffect::AccentRgbChanged([r, g, b]) => {
                    cranos_shell::theme::set_accent((r, g, b));
                    s.notify();
                    *force_render = true;
                }
                cranos_runtime::tool_completion::ToolUiEffect::MaxTokensChanged(mt) => {
                    s.max_gen_tokens = mt;
                }
                cranos_runtime::tool_completion::ToolUiEffect::OpenDemo { tab, gpu } => {
                    #[cfg(feature = "desktop-demo")]
                    s.actions.push(UiAction::OpenDemo { tab, gpu });
                    #[cfg(not(feature = "desktop-demo"))]
                    let _ = (tab, gpu);
                }
                cranos_runtime::tool_completion::ToolUiEffect::OpenComposeApp => {
                    s.actions
                        .push(UiAction::WinOpen(desktop::AppId::ComposeApp));
                    s.notify();
                    *force_render = true;
                }
                cranos_runtime::tool_completion::ToolUiEffect::CanvasDirty { interactive } => {
                    *need_full_repaint = true;
                    *hold_static_canvas = !interactive;
                    s.notify();
                    *force_render = true;
                }
            }
        }
    }
}

pub(crate) fn start_prompt(
    shared: &Rc<std::cell::RefCell<UiShared>>,
    session: &mut Option<LlmSession>,
    prompt: String,
    force_tools: bool,
    greedy: bool,
    max_tokens: usize,
) {
    let trimmed = prompt.trim();
    if trimmed.is_empty() {
        return;
    }
    let prompt_trimmed = if trimmed.len() == prompt.len() {
        prompt
    } else {
        String::from(trimmed)
    };

    let (thinking, tools_enabled) = {
        let mut s = shared.borrow_mut();
        if force_tools && s.sys.has_tools {
            s.tools_enabled = true;
        }
        if session.is_none() {
            if s.loading_progress.is_some() {
                match s.queued_prompt.enqueue(&prompt_trimmed) {
                    Ok(()) => {
                        net::set_queued_prompt_pending(true);
                        kprintln!(
                            "[llm] Queued prompt during model load ({} bytes)",
                            prompt_trimmed.len()
                        );
                        s.draft.clear();
                        s.messages.push(ChatMessage {
                            is_user: true,
                            text: prompt_trimmed,
                            meta: String::new(),
                        });
                        s.messages.push(ChatMessage {
                            is_user: false,
                            text: String::from(
                                "Prompt queued while model is loading (press Esc to cancel load).",
                            ),
                            meta: String::from("queued"),
                        });
                        s.request_scroll_to_bottom(true);
                        s.notify();
                    }
                    Err(reason) => {
                        // Preserve the user's unsent draft when one prompt is already queued.
                        kprintln!("[llm] Rejected extra queued prompt: {}", reason);
                    }
                }
                return;
            }
            s.draft.clear();
            s.messages.push(ChatMessage {
                is_user: true,
                text: prompt_trimmed,
                meta: String::new(),
            });
            s.messages.push(ChatMessage {
                is_user: false,
                text: String::from(
                    "No model is currently loaded. Click Models (F7) to pick a GGUF file from SSD.",
                ),
                meta: String::from("offline"),
            });
            s.request_scroll_to_bottom(true);
            s.notify();
            return;
        }
        s.draft.clear();
        kprintln!("[chat] User: {}", prompt_trimmed);
        s.messages.push(ChatMessage {
            is_user: true,
            text: prompt_trimmed,
            meta: String::new(),
        });
        s.messages.push(ChatMessage {
            is_user: false,
            text: String::new(),
            meta: String::from("starting..."),
        });
        s.request_scroll_to_bottom(true);
        s.notify();
        (s.thinking, s.tools_enabled)
    };

    if let Some(sess) = session.as_mut() {
        // Pre-spin Clevo CPU fan & wake P-state before starting Turn 1 prefill.
        power::pre_spin_for_workload();
        {
            let mut turn_refs = [(false, ""); 16];
            let s = shared.borrow();
            let end = s.messages.len().saturating_sub(1);
            let start = end.saturating_sub(16);
            let slice = &s.messages[start..end];
            for (dst, msg) in turn_refs[..slice.len()].iter_mut().zip(slice.iter()) {
                *dst = (msg.is_user, msg.text.as_str());
            }
            sess.start_chat(
                &turn_refs[..slice.len()],
                thinking,
                tools_enabled,
                greedy,
                max_tokens,
            );
        }
        let mut s = shared.borrow_mut();
        s.phase = sess.phase();
        s.thermal_pill = power::format_header_pill();
        s.notify();
    }
}
