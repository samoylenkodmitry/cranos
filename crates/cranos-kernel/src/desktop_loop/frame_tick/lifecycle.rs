use cranos_runtime::session_end::Goal;

use crate::desktop_llm::{
    effective_gpu_status_str, model_has_gpu, set_str_in_place, start_boot_gpu_by_policy,
};
use crate::llm_session::LlmSession;
use crate::*;

use super::super::{DesktopLoop, PassState, mark_ready};
use super::hardware_power::PowerTickState;

impl DesktopLoop {
    pub(super) fn step_deferred_startup(&mut self) -> bool {
        // Always drain real input and present its effects before another
        // device probe. Never sleep between startup passes. Report readiness
        // only after the full catalog is available to clients.
        let Some(startup) = self.deferred.as_mut() else {
            return false;
        };
        if startup.pending() {
            startup.step(self.boot_info, &mut self.trace);
            // Even the last NIC probe must yield before catalog
            // publication, the timing report and the first VR poll.
            return true;
        }
        if self.start_gpu && !self.gpu_user_unloaded && !nvgpu::is_ready() {
            self.start_gpu = false;
            start_boot_gpu_by_policy(
                &self.shared,
                &mut self.ui,
                &mut self.hw_fb,
                self.cursor_moved,
            );
            self.trace.mark("gpu");
            return true;
        }
        if !self.defer_zims {
            tools_look::kiwix_discover_silent(true);
        }
        self.trace.mark("archives");
        {
            let mut s = self.shared.borrow_mut();
            s.ext4_count = startup.ext4;
            s.ntfs_count = startup.ntfs;
            s.usb_hid_count = xhci::hid_device_count();
            s.sys.input_summary = startup.input_summary();
            s.sys.storage_summary = startup.storage_summary();
            s.esp_count = fat32::esp_count();
            s.sys.audio_summary = startup.audio_summary();
            s.sys.net_summary = net::summary_line();
            s.sys.link = net::desktop_link();
            if startup.models_scanned {
                s.discovered_models = core::mem::take(&mut startup.models);
                s.models_scanned = true;
            }
            startup::Startup::load_root(&mut s);
            local_time::find_zone();
            program_icons::look_again();
            keyboard::find_layouts();
            disk_look::start();
            s.notify();
        }
        self.deferred = None;
        net::enable_listeners();
        mark_ready(&mut self.trace, self.session.is_some());
        self.watchdog_activity_ns = cpu::now_nanos();
        false
    }

    pub(super) fn tick_post_startup_and_idle(&mut self, pass: &PassState, power: PowerTickState) {
        // Only a completed input pass after startup may certify this boot.
        for surface in live_window::poll_pending_closes(cpu::now_nanos()) {
            #[cfg(feature = "wgpu-custom")]
            crate::wgpu_custom::revoke_surface_shaders(surface);
            // The program can show a question now. The next pass opens the common window for it.
            if live_window::focus_surface(surface) {
                self.shared.borrow_mut().notify();
            }
        }
        kept_cards::poll();
        if mem::poll_pending_model_arena_release() {
            let mut s = self.shared.borrow_mut();
            let gpu_ready = model_has_gpu();
            s.gpu_ready = gpu_ready;
            set_str_in_place(
                &mut s.gpu_status,
                effective_gpu_status_str(gpu_ready, gpu_bridge::desktop_status()),
            );
            s.notify();
        }
        if warm_handoff::is_ready_to_execute() {
            self.active_model_load
                .cancel(&self.shared, "Warm kernel handoff");
            if self.session.take().is_some() || mem::is_model_arena_release_pending() {
                mem::release_model_arena();
            }
            warm_handoff::execute_pending_if_ready();
        }
        session_end::poll_quits();
        if let Some(goal) = session_end::poll(self.idle.rests_ns(cpu::now_nanos())) {
            let how = if goal == Goal::PowerOff {
                "power off"
            } else {
                "reboot"
            };
            kprintln!("[cranos] Clean teardown and {how}...");
            interactive::checkpoint();
            self.active_model_load
                .cancel(&self.shared, "System shutting down");
            if self.session.take().is_some() || mem::is_model_arena_release_pending() {
                mem::release_model_arena();
            }
            card_test::run_before(goal);
            cpu::finish(goal);
        }
        if let Some(action) = session_end::take_show() {
            let mut s = self.shared.borrow_mut();
            s.actions.push(action);
            s.notify();
        }
        let panels = session_end::panels();
        if panels != self.end_panels {
            self.end_panels = panels;
            self.shared.borrow_mut().notify();
        }
        let panels = ended_programs::panels();
        if panels != self.ended_panels {
            self.ended_panels = panels;
            self.shared.borrow_mut().notify();
        }
        if self.certify_trial && self.deferred.is_none() {
            self.certify_trial = false;
            boot_slots::record_health();
        }
        self.trace
            .report(self.tsc_hz, self.tsc_source, self.pci_buses);

        // Hard thermal safety yield only above emergency limits (CPU >= 97 C or GPU >= 91 C).
        let offbsp_llm_inflight = self
            .session
            .as_ref()
            .is_some_and(LlmSession::has_inflight_cpu_job);
        if power.busy_streaming && !offbsp_llm_inflight {
            let cool_ms = power::thermal_cooldown_ms();
            if cool_ms > 0 {
                let until = cpu::now_nanos() + cool_ms * 1_000_000;
                while cpu::now_nanos() < until {
                    fb::pump_live_mid_inference();
                    smp::idle_wait_tick();
                }
            }
        } else if !pass.guest_busy
            && !power.checks_password
            && !self.active_model_load.wants_immediate_poll()
            && !self
                .session
                .as_ref()
                .is_some_and(LlmSession::wants_bg_upload_poll)
            && !net::has_pending_tx()
            && !warm_handoff::has_pending()
            && !vr_host::is_busy()
            && !svm_uefi::is_on_desktop_core()
            && !pass.saving
            && !xhci::keeps_awake()
            && !spare_work::is_busy()
            && !nvme::background::ready_before_idle()
        {
            if !offbsp_llm_inflight && !power.busy_loading {
                if !svm_smp::guests_run() {
                    crate::mem::prezero_idle_turn();
                }
                memory_check::turn();
                memory_check::tell(&self.shared);
            }
            if net::arm_rx_irq_for_idle() {
                smp::idle_wait_tick();
                net::on_idle_wake();
            }
        }
    }
}
