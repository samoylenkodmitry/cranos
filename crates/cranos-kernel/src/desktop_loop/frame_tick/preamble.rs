use alloc::rc::Rc;
use alloc::string::String;

use crate::desktop_host::{repaint_full_cranpose, sync_cover};
use crate::desktop_llm::finish_tool_http;
use crate::desktop_nav::start_triage_llm_diagnosis;
use crate::ui::UiHandle;
use crate::*;

use super::super::{DesktopLoop, PassState};

impl DesktopLoop {
    pub(in crate::desktop_loop) fn tick_preamble(&mut self) -> PassState {
        pass_time::mark();
        let mut input_triggered_render = false;
        ps2::poll();
        xhci::poll();
        i2c_hid::poll();
        input::poll_serial();
        let polled_ns = cpu::now_nanos();
        // Start DHCP + BootAutostart (including GPU-service pre-warm) as soon as core
        // NVMe/SATA volumes, audio, and wired Ethernet are up, overlapping them with slow
        // xHCI USB enumeration and Wi-Fi firmware load. Keep external API/VR listeners gated
        // until full deferred discovery finishes so remote clients never see a partial catalog.
        if self
            .deferred
            .as_ref()
            .is_none_or(startup::Startup::core_ready)
        {
            net::poll();
            if s3_sleep::take_resume_repaint() {
                self.idle.used(cpu::now_nanos());
                if self.dark {
                    self.dark = false;
                    fb::set_dark(false);
                }
                if sync_cover(
                    &mut self.cover,
                    &mut self.ui,
                    &self.hw_fb,
                    self.ui_scale,
                    &self.ui_fonts,
                    self.dark,
                ) {
                    self.key_tracker.forget_host_keys();
                    self.delete_held = false;
                }
                if let Some(cover) = &mut self.cover {
                    cover.poll(self.dark);
                    repaint_full_cranpose(cover.host(), &mut self.hw_fb, self.cursor_moved);
                } else {
                    repaint_full_cranpose(&mut self.ui, &mut self.hw_fb, self.cursor_moved);
                }
            } else if sync_cover(
                &mut self.cover,
                &mut self.ui,
                &self.hw_fb,
                self.ui_scale,
                &self.ui_fonts,
                self.dark,
            ) {
                self.key_tracker.forget_host_keys();
                self.delete_held = false;
                if let Some(cover) = &mut self.cover {
                    cover.poll(self.dark);
                    repaint_full_cranpose(cover.host(), &mut self.hw_fb, self.cursor_moved);
                }
            }
            if let Some(startup) = self.deferred.as_mut() {
                startup.step_xhci_early(self.boot_info);
            }
            input_triggered_render |= self.boot_autostart.poll(&self.shared, &mut self.ui);
            if self.boot_autostart.is_done() {
                prepare::poll(self.idle.rests_ns(polled_ns));
            }
        }
        if self.deferred.is_none() {
            vr_host::poll();
            crandesk_app::poll();
            svm_uefi::poll();
            gpu_bridge::present_drm_displays_if_active(cpu::now_nanos());
            let disp_epoch = gpu_bridge::display_inventory_epoch();
            if disp_epoch != self.last_display_inventory_epoch {
                self.last_display_inventory_epoch = disp_epoch;
                let outputs = gpu_bridge::display_outputs_snapshot().map(Rc::new);
                let mut s = self.shared.borrow_mut();
                s.display_outputs = outputs;
                s.notify();
            }
            if let Some(res) = gpu_bridge::take_display_mode_result() {
                let mut s = self.shared.borrow_mut();
                match res {
                    Ok(inv) => {
                        if let Some(inv) = inv {
                            s.display_outputs = Some(Rc::new(inv));
                        }
                        s.desktop
                            .show_toast(String::from("Display mode applied"), cpu::now_nanos());
                    }
                    Err(err) => {
                        s.desktop.show_toast(err, cpu::now_nanos());
                    }
                }
                s.notify();
            }
            if let Some(msg) = app_installer::poll_install_completion() {
                program_icons::look_again();
                let mut s = self.shared.borrow_mut();
                s.desktop.show_toast(
                    cranos_runtime::user_message::install_notice(&msg),
                    cpu::now_nanos(),
                );
                s.notify();
            } else if app_installer::poll_progress_ui_tick(cpu::now_nanos()) {
                self.shared.borrow_mut().notify();
            }
            self.net_tasks.poll(&self.shared);
        }

        if self.defer_zims
            && self.deferred.is_none()
            && self
                .shared
                .borrow()
                .desktop
                .is_visible(desktop::AppId::Kiwix)
        {
            self.defer_zims = false;
            tools_look::kiwix_discover(&self.shared, false);
        }
        if self.deferred.is_none()
            && !self.shared.borrow().models_scanned
            && self
                .shared
                .borrow()
                .desktop
                .is_visible(desktop::AppId::Models)
            && !self.active_model_load.is_scanning_models()
        {
            self.active_model_load.start_rescan();
        }

        // Reap completions before every client gets its turn. In particular,
        // a later client must not consume the wakeup for an earlier one just
        // before idle. ready_before_idle checks any new transfers below.
        cpu::poll_rate();
        nvme::background::poll();
        fat32::poll();
        while let Some((path, why)) = fat32::take_failure() {
            let mut s = self.shared.borrow_mut();
            s.desktop.show_toast(
                cranos_runtime::user_message::file_not_saved(&path, why),
                cpu::now_nanos(),
            );
            s.notify();
        }
        guest_volume::poll_closing();
        storage_bridge::poll_restart();
        let storage_ui_changed = storage_bridge::take_ui_changed();
        if let Some(done) = storage_bridge::poll_user_eject() {
            let mut s = self.shared.borrow_mut();
            if done.notify_ui {
                s.desktop
                    .show_toast(storage_bridge::eject_toast(done.result), cpu::now_nanos());
            }
            s.notify();
        } else if storage_ui_changed
            && self
                .shared
                .borrow()
                .desktop
                .is_visible(desktop::AppId::Triage)
        {
            self.shared.borrow_mut().notify();
        }
        toolchain::poll();

        if self.deferred.is_none() && sticks::poll() {
            files_ui::sticks_changed(&UiHandle(Rc::clone(&self.shared)));
        }

        // Poll once per pass. Guest state lives in the job, independently of
        // the HTTP connection, model, chat history or foreground window.
        // Wait for deferred device discovery (SATA, USB xHCI, volumes, audio,
        // network) before running restored driver boot probes or services.
        let drivers_busy = if self.deferred.is_none() {
            driver_host::poll() | dev_loop::poll()
        } else {
            false
        };
        let (triage_busy, triage_for_llm) = triage_look::poll(&self.shared);
        let guest_busy = tools::poll_guest()
            | worker::poll_worker()
            | drivers_busy
            | files_ui::poll(&self.shared)
            | disk_look::poll(&self.shared)
            | triage_busy
            | memory_check::poll()
            | tools_look::poll(&self.shared)
            | app_installer::poll(&self.shared)
            | vr_captures::poll()
            | boot_slots::poll()
            | sticks::is_busy();
        if let Some(report) = triage_for_llm {
            start_triage_llm_diagnosis(&self.shared, &mut self.session, &report);
        }
        if self.deferred.is_none() && !input_triggered_render {
            // Prefetch persisted app snapshots into RAM in the background without locking the
            // physical RTX GPU into Venus mode (leaving it free for automatic LLM GPU compute
            // or on-demand Venus launch).
            let _ = vm_snapshot_store::step_prefetch();
            if !boot_trace::snapshot_store_recorded() && vm_snapshot_store::is_open() {
                boot_trace::record_snapshot_store_ready();
            }
            if program_icons::step() {
                self.shared.borrow_mut().notify();
            }
        }
        if self.deferred.is_none() {
            // Without the volumes the store seems to have no file until the power-off.
            compiled_shaders::step();
        }
        // The copies of closed programs go to the disk in short steps.
        let saving = vm_snapshot_host::step();
        if vm_snapshot_store::create::take_ui_changed()
            && self
                .shared
                .borrow()
                .desktop
                .is_visible(desktop::AppId::Triage)
        {
            self.shared.borrow_mut().notify();
        }
        if self
            .terminal_build
            .as_ref()
            .is_some_and(tools::is_build_complete)
            && let Some((inv, outcome)) = self
                .terminal_build
                .take()
                .and_then(tools::take_completed_build)
        {
            let _ = tools::commit_outcome(inv, &outcome);
            let mut s = self.shared.borrow_mut();
            let (kind, message) = tools::terminal_result(outcome);
            s.terminal.push(kind, message);
            s.scroll_app_to_end(desktop::AppId::Terminal);
            s.notify();
        }
        while let Some((conn_idx, inv, outcome)) = net::take_completed_build() {
            let _ = tools::commit_outcome(inv, &outcome);
            finish_tool_http(&mut self.http_resp_scratch, conn_idx, &outcome);
        }

        PassState {
            input_triggered_render,
            polled_ns,
            saving,
            guest_busy,
            response: None,
            need_full_repaint: false,
            hold_static_canvas: false,
        }
    }
}
