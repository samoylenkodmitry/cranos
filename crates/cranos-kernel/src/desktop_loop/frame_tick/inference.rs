use cranos_runtime::kernel_core_loop_hotpath::{
    write_llm_finished_meta_into, write_llm_stream_meta_into, write_llm_thinking_meta_into,
};
use cranos_runtime::kernel_lib_npt_pass2_hotpath::{
    compute_sse_safe_emit_end, find_stop_sequence_incremental,
};

use crate::desktop_llm::{
    apply_session_summary, effective_gpu_status_str, finish_active_api, model_has_gpu,
    set_str_in_place,
};
use crate::llm_session::SessionPhase;
use crate::*;

use super::super::DesktopLoop;

impl DesktopLoop {
    pub(super) fn tick_llm_and_idle_status(&mut self, input_triggered_render: bool) -> bool {
        // 3. Cooperative bare-metal model loading, delayed idle GSP auto-start, and LLM inference
        let mut force_render = input_triggered_render;
        if self.active_model_load.poll(&self.shared, &mut self.session) {
            force_render = true;
        }
        if self.gsp_autostart.poll(
            self.deferred
                .as_ref()
                .is_none_or(startup::Startup::core_ready),
            self.deferred.is_none(),
            self.gpu_user_unloaded,
            self.active_model_load.is_active(),
            self.boot_autostart.has_pending_gpu_app(),
            &self.shared,
        ) {
            force_render = true;
        }
        if let Some(sess) = self.session.as_mut() {
            sess.poll_background();
        }
        nvgpu_qwen4::reconcile_shared_vram_budget();
        if let Some(sess) = self.session.as_mut()
            && sess.is_busy()
        {
            if self.active_api.is_none() && input::take_live_cancel() {
                sess.stop();
                let mut s = self.shared.borrow_mut();
                s.phase = SessionPhase::Idle;
                s.llm_waiting_busy_cores = false;
                s.notify();
                force_render = true;
            } else if let Some(api) = self.active_api.as_ref()
                && !net::is_api_conn_alive(api.conn_idx)
            {
                sess.stop();
                self.active_api = None;
            }
        } else if !self.active_model_load.is_active() {
            input::clear_live_cancel();
        }
        if let Some(sess) = self.session.as_mut()
            && sess.can_step()
        {
            sess.set_active_api_conn(self.active_api.as_ref().map(|a| a.conn_idx));
            if sess.inference().gpu_attached() && nvgpu_exec::is_compute_ready() {
                nvgpu_exec::set_compute_boost(true);
            }
            vram_arbiter::set_llm_compute_busy(true);
            let mut step = sess.step();
            vram_arbiter::set_llm_compute_busy(false);
            if step.finished || !sess.is_busy() {
                nvgpu_exec::set_compute_boost(false);
            }
            if let Some(api) = self.active_api.as_mut() {
                for tc in sess.drain_emitted_tool_calls() {
                    if api.stream {
                        let ev = openai::format_sse_tool_call_chunk(
                            &api.req_id,
                            api.created,
                            &api.model,
                            api.sent_tc_count,
                            &tc,
                        );
                        net::push_api_sse_chunk(api.conn_idx, ev.as_bytes());
                        api.sent_tc_count += 1;
                    }
                    api.tool_calls.push(tc);
                }
                let prev_len = api.raw_text.len();
                if let Some(ref piece) = step.piece {
                    api.raw_text.push_str(piece);
                }
                if let Some(cut) =
                    find_stop_sequence_incremental(&api.raw_text, prev_len, &api.stop)
                {
                    api.raw_text.truncate(cut);
                    sess.stop_for_sequence();
                    step.finished = true;
                }
                if api.stream && !step.finished {
                    let safe_end = compute_sse_safe_emit_end(
                        &api.raw_text,
                        api.emitted_bytes,
                        api.max_stop_hold,
                        api.external_tools,
                    );
                    if safe_end > api.emitted_bytes {
                        let delta = &api.raw_text[api.emitted_bytes..safe_end];
                        let ev = openai::format_sse_content_chunk(
                            &api.req_id,
                            api.created,
                            &api.model,
                            delta,
                        );
                        net::push_api_sse_chunk(api.conn_idx, ev.as_bytes());
                        api.emitted_bytes = safe_end;
                    }
                }
            }
            let now = cpu::now_nanos();
            let mut s = self.shared.borrow_mut();
            s.phase = sess.phase();
            s.llm_waiting_busy_cores = sess.is_waiting_on_busy_cores();
            s.perf = sess.metrics;
            if let Some(text) = step.piece {
                kprint!("{}", text);
                if let Some(last) = s.messages.last_mut()
                    && !last.is_user
                {
                    last.text.push_str(&text);
                    write_llm_stream_meta_into(
                        &mut last.meta,
                        sess.metrics.tokens_generated as u64,
                        sess.metrics.last_tok_per_sec_x10,
                        sess.metrics.last_gb_per_sec_x10,
                    );
                }
                s.request_scroll_to_bottom(false);
            } else if sess.is_hidden_thinking()
                && let Some(last) = s.messages.last_mut()
                && !last.is_user
                && last.text.is_empty()
            {
                write_llm_thinking_meta_into(&mut last.meta, sess.metrics.tokens_generated as u64);
            }
            if step.finished {
                kprintln!("");
                if let Some(last) = s.messages.last_mut()
                    && !last.is_user
                {
                    write_llm_finished_meta_into(
                        &mut last.meta,
                        sess.metrics.tokens_generated as u64,
                        sess.metrics.last_tok_per_sec_x10,
                        sess.metrics.last_gb_per_sec_x10,
                        sess.metrics.last_ttft_ms,
                    );
                }
                if let Some(api) = self.active_api.take() {
                    finish_active_api(api, sess);
                }
                s.request_scroll_to_bottom(false);
                s.thermal_pill = power::format_header_pill();
                s.notify();
                force_render = true;
            } else {
                let chat_win = &s.desktop.windows[desktop::AppId::Chat.index()];
                let chat_visible = chat_win.open
                    && !chat_win.minimized
                    && chat_win.workspace == s.desktop.active_ws;
                let cadence_ns = if self.active_api.is_some() && !chat_visible {
                    250_000_000
                } else {
                    66_000_000
                };
                if now.saturating_sub(self.last_stream_render_ns) >= cadence_ns
                    || input::has_pending()
                {
                    // Throttle streaming UI redraws (~15 Hz interactive, ~4 Hz headless API)
                    // and record timestamp AFTER render so desktop painting never stalls GPU decode.
                    local_time::write_clock_text_into(&mut self.clock_scratch);
                    set_str_in_place(&mut s.desktop.clock_text, &self.clock_scratch);
                    s.desktop.gpu = gpu_bridge::desktop_status();
                    let _ = s.desktop.expire_toast(now);
                    s.thermal_pill = power::format_header_pill();
                    s.notify();
                    force_render = true;
                }
            }
        } else {
            nvgpu_exec::set_compute_boost(false);
            // Caret blink + clock & GPU status sync every 550ms while idle
            let now = cpu::now_nanos();
            if now.saturating_sub(self.last_blink_ns) >= 550_000_000 {
                self.last_blink_ns = now;
                local_time::write_clock_text_into(&mut self.clock_scratch);
                let gr = model_has_gpu();
                let mut s = self.shared.borrow_mut();
                let mut changed = false;
                if s.desktop.clock_text != *self.clock_scratch {
                    s.desktop.clock_text.clear();
                    s.desktop.clock_text.push_str(&self.clock_scratch);
                    changed = true;
                }
                let gpu = gpu_bridge::desktop_status();
                let next_gpu_status = effective_gpu_status_str(gr, gpu);
                if s.desktop.gpu != gpu {
                    s.desktop.gpu = gpu;
                    changed = true;
                }
                if s.gpu_ready != gr || s.gpu_status != next_gpu_status {
                    apply_session_summary(&mut s.sys, self.session.as_ref());
                    s.gpu_ready = gr;
                    set_str_in_place(&mut s.gpu_status, next_gpu_status);
                    changed = true;
                }
                if s.desktop.expire_toast(now) {
                    changed = true;
                }
                if s.desktop.active_input != desktop::InputTarget::None {
                    s.caret_visible = !s.caret_visible;
                    changed = true;
                }
                if changed {
                    s.notify();
                }
            }
        }
        force_render
    }
}
