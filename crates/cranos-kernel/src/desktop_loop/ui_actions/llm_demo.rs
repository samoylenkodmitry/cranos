use alloc::string::String;

use cranos_runtime::kernel_lib_spine_hotpath::join_parts;
#[cfg(feature = "desktop-demo")]
use cranos_runtime::kernel_lib_spine_hotpath::join2;

use crate::desktop_llm::{finish_active_api, start_prompt, unload_active_model_async};
#[cfg(feature = "desktop-demo")]
use crate::desktop_llm::{init_gpu_and_update_ui, open_demo_session};
use crate::desktop_nav::{raise_builtin_window, start_triage_llm_diagnosis};
use crate::llm_session::{LlmSession, SessionPhase};
#[cfg(feature = "desktop-demo")]
use crate::{cpu, nvgpu, nvgpu_exec, vram_arbiter};
use crate::{desktop, input, kprintln, nvgpu_qwen4, triage_look};

use super::super::DesktopLoop;

impl DesktopLoop {
    pub(super) fn send_prompt(&mut self, text: String) {
        if !self.session.as_ref().is_some_and(LlmSession::is_busy) {
            self.shared
                .borrow_mut()
                .desktop
                .open_or_focus(desktop::AppId::Chat);
            let _ = raise_builtin_window(&mut self.ui, desktop::AppId::Chat);
            let max_tok = self.shared.borrow().max_gen_tokens;
            start_prompt(&self.shared, &mut self.session, text, false, false, max_tok);
        }
    }

    pub(super) fn stop_generation(&mut self) {
        input::clear_live_cancel();
        let _ = self
            .active_model_load
            .cancel(&self.shared, "Model load cancelled");
        if let Some(sess) = self.session.as_mut() {
            sess.stop();
            if let Some(api) = self.active_api.take() {
                finish_active_api(api, sess);
            }
            let mut s = self.shared.borrow_mut();
            s.phase = SessionPhase::Idle;
            s.llm_waiting_busy_cores = false;
            s.notify();
        }
    }

    pub(super) fn toggle_thinking(&mut self) {
        let mut s = self.shared.borrow_mut();
        s.thinking = !s.thinking;
        s.notify();
    }

    pub(super) fn toggle_tools(&mut self) {
        let mut s = self.shared.borrow_mut();
        if s.sys.has_tools {
            s.tools_enabled = !s.tools_enabled;
            s.notify();
        }
    }

    pub(super) fn cycle_loop_cd(&mut self) {
        if let Some(sess) = self.session.as_mut()
            && sess.is_looped()
        {
            let mode = sess.cycle_loopcd_mode();
            kprintln!("[llm] LoopCD mode -> {}", mode.label());
            let mut s = self.shared.borrow_mut();
            s.loopcd_label = mode.label();
            s.notify();
        }
    }

    pub(super) fn run_benchmark(&mut self) {
        if !self.session.as_ref().is_some_and(LlmSession::is_busy) {
            start_prompt(
                &self.shared,
                &mut self.session,
                String::from("What is 2 + 2, and why is bare-metal OS programming in Rust fast?"),
                false,
                true,
                48,
            );
        }
    }

    pub(super) fn clear_chat(&mut self) {
        if let Some(sess) = self.session.as_mut() {
            sess.clear_context();
        }
        let mut s = self.shared.borrow_mut();
        s.messages.clear();
        s.phase = SessionPhase::Idle;
        s.perf.kv_pos = 0;
        s.scroll_to_top();
        s.pin_to_bottom = true;
        s.notify();
    }

    pub(super) fn open_model_chooser(&mut self) {
        {
            let mut s = self.shared.borrow_mut();
            s.desktop.open_or_focus(desktop::AppId::Models);
            s.load_error = None;
            s.scroll_app_to_top(desktop::AppId::Models);
            s.notify();
        }
        let _ = raise_builtin_window(&mut self.ui, desktop::AppId::Models);
    }

    pub(super) fn close_model_chooser(&mut self) {
        let mut s = self.shared.borrow_mut();
        if s.sys.has_model {
            s.desktop.close(desktop::AppId::Models);
            s.load_error = None;
            s.notify();
        }
    }

    #[cfg(feature = "desktop-demo")]
    pub(super) fn open_demo(&mut self, tab: Option<String>, gpu: bool) {
        if gpu && !self.gpu_user_unloaded && nvgpu::has_supported_gpu() && !nvgpu::is_ready() {
            init_gpu_and_update_ui(
                &self.shared,
                &mut self.ui,
                &mut self.hw_fb,
                self.cursor_moved,
                false,
            );
        }
        let gpu_free = nvgpu_exec::is_compute_ready()
            && vram_arbiter::mode() == vram_arbiter::VramPoolMode::DesktopOnly;
        let want_gpu = gpu && gpu_free;
        let opened = open_demo_session(
            self.boot_info.fb.width,
            self.boot_info.fb.height,
            self.ui_scale,
            tab.as_deref(),
            want_gpu,
            &mut self.hw_fb,
            self.cursor_x,
            self.cursor_y,
            self.cursor_moved,
        )
        .or_else(|err| {
            kprintln!("[demo] GPU open failed ({}); falling back to CPU", err);
            open_demo_session(
                self.boot_info.fb.width,
                self.boot_info.fb.height,
                self.ui_scale,
                tab.as_deref(),
                false,
                &mut self.hw_fb,
                self.cursor_x,
                self.cursor_y,
                self.cursor_moved,
            )
        });
        match opened {
            Ok(sess) => {
                let msg = if sess.is_gpu() {
                    String::from("Cranpose Demo on RTX GPU (Esc to exit)")
                } else if gpu && nvgpu_exec::is_compute_ready() {
                    String::from("Cranpose Demo on CPU (unload LLM for RTX GPU, Esc exits)")
                } else {
                    String::from("Cranpose Demo on CPU (Esc to exit)")
                };
                kprintln!("[demo] {}", msg);
                self.demo_ui = Some(sess);
                self.shared
                    .borrow_mut()
                    .desktop
                    .show_toast(msg, cpu::now_nanos());
            }
            Err(err) => {
                let mut s = self.shared.borrow_mut();
                s.desktop
                    .show_toast(join2("The demo did not start: ", &err), cpu::now_nanos());
                s.notify();
            }
        }
    }

    pub(super) fn load_model(&mut self, idx: usize) {
        self.gpu_user_unloaded = false;
        if let Some(sess) = self.session.as_mut()
            && sess.is_busy()
        {
            sess.stop();
            if let Some(api) = self.active_api.take() {
                finish_active_api(api, sess);
            }
        }
        let load_ctx = nvgpu_qwen4::effective_max_seq_len(self.max_seq_len);
        self.active_model_load.start_ui(
            idx,
            load_ctx,
            cranos_runtime::boot_profile::BootProfile::new(),
            &self.shared,
            &mut self.session,
        );
    }

    pub(super) fn unload_model(&mut self) {
        unload_active_model_async(
            "UI",
            &mut self.gsp_autostart,
            &mut self.active_model_load,
            &mut self.session,
            &mut self.active_api,
            &self.shared,
        );
        let _ = raise_builtin_window(&mut self.ui, desktop::AppId::Models);
    }

    pub(super) fn diagnose_triage_with_llm(&mut self) {
        if !self.session.as_ref().is_some_and(LlmSession::is_busy) && self.session.is_some() {
            let report = {
                let mut s = self.shared.borrow_mut();
                s.desktop.open_or_focus(desktop::AppId::Chat);
                s.notify();
                if s.triage_report.is_empty() {
                    None
                } else {
                    Some(s.triage_report.clone())
                }
            };
            let _ = raise_builtin_window(&mut self.ui, desktop::AppId::Chat);
            if let Some(report) = report {
                start_triage_llm_diagnosis(&self.shared, &mut self.session, &report);
            } else {
                triage_look::start_for_llm();
            }
        }
    }

    pub(super) fn ask_ai_about(&mut self, title: &str, excerpt: &str) {
        if !self.session.as_ref().is_some_and(LlmSession::is_busy) && self.session.is_some() {
            self.shared
                .borrow_mut()
                .desktop
                .open_or_focus(desktop::AppId::Chat);
            let _ = raise_builtin_window(&mut self.ui, desktop::AppId::Chat);
            let prompt = join_parts(&["Summarize the key points from `", title, "`:\n\n", excerpt]);
            let max_tok = self.shared.borrow().max_gen_tokens;
            start_prompt(
                &self.shared,
                &mut self.session,
                prompt,
                false,
                false,
                max_tok,
            );
        }
    }
}
