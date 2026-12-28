use cranos_runtime::acpi_events::Event;
use cranos_runtime::kernel_lib_spine_hotpath::format_u64_wrapped;
use cranos_runtime::session_end::Goal;

use crate::desktop_host::{run_sleep_request, sync_cover};
use crate::llm_session::LlmSession;
use crate::ui::UiAction;
use crate::*;

use super::super::{DesktopLoop, PassState};

pub(super) struct PowerTickState {
    pub(super) busy_loading: bool,
    pub(super) busy_streaming: bool,
    pub(super) checks_password: bool,
}

impl DesktopLoop {
    pub(super) fn tick_hardware_power_and_idle(
        &mut self,
        pass: &mut PassState,
        force_render: &mut bool,
    ) -> PowerTickState {
        let button = buttons::poll(cpu::now_nanos());
        if button.is_some() {
            self.idle.used(cpu::now_nanos());
        }
        match button {
            Some(Event::Brighter) => self.brightness_key = Some(true),
            Some(Event::Darker) => self.brightness_key = Some(false),
            Some(event) => {
                let lid_action = if event == Event::Lid {
                    let external_display = vram_arbiter::live_scanout_geometry().2 > 1;
                    battery_power_policy::on_lid_event(external_display)
                } else {
                    cranos_runtime::battery_power_policy::LidAction::Ignore
                };
                match cranos_runtime::acpi_sleep::route_hardware_button_event(
                    event,
                    lock_screen::is_shown(),
                    lid_action,
                ) {
                    cranos_runtime::acpi_sleep::HardwareButtonAction::AskPowerOff => {
                        self.shared
                            .borrow_mut()
                            .actions
                            .push(UiAction::AskEnd(Goal::PowerOff));
                    }
                    cranos_runtime::acpi_sleep::HardwareButtonAction::SleepS3 => {
                        run_sleep_request(&self.shared, &mut self.idle, event == Event::Lid);
                        *force_render = true;
                    }
                    cranos_runtime::acpi_sleep::HardwareButtonAction::LockAndBlank => {
                        let _ = lock_screen::lock();
                        self.idle.darken();
                        *force_render = true;
                    }
                    cranos_runtime::acpi_sleep::HardwareButtonAction::None => {}
                }
            }
            None => {}
        }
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
            pass.need_full_repaint = true;
            *force_render = true;
        }
        let looks_at_brightness =
            self.shared.borrow().desktop.power_menu_open || self.brightness_key.is_some();
        let new_brightness = brightness::poll(cpu::now_nanos(), looks_at_brightness, self.dark);
        // The first press waits until the GPU has told its brightness.
        if let Some(percent) = self.brightness_key.and_then(brightness::step) {
            self.brightness_key = None;
            let mut s = self.shared.borrow_mut();
            s.desktop.show_toast(
                format_u64_wrapped("Brightness ", u64::from(percent), " %"),
                cpu::now_nanos(),
            );
            s.notify();
        }
        if new_brightness {
            self.shared.borrow_mut().notify();
        }
        if let Some(change) = battery::poll(cpu::now_nanos()) {
            let mut s = self.shared.borrow_mut();
            if let Some(warning) = change.warning {
                s.desktop
                    .show_toast_for(warning, cpu::now_nanos(), 12_000_000_000);
            }
            s.notify();
        }
        let busy_loading = self.active_model_load.is_active();
        let busy_session = self.session.as_ref().is_some_and(LlmSession::is_busy);
        let _ = svm_smp::reap_drained_workers_if_any();
        power::note_start(live_window::is_starting() || win_agent_host::is_waited_for());
        let pill_changed = power::tick(busy_session || busy_loading);
        // Poll the sensor while a reply waits, but give the desktop its normal idle loop.
        let busy_streaming = self.session.as_ref().is_some_and(LlmSession::can_step);
        let cooling = busy_session
            && self
                .session
                .as_ref()
                .is_some_and(|s| s.inference().gpu_cooling());
        if self.shared.borrow().llm_gpu_cooling != cooling {
            let mut s = self.shared.borrow_mut();
            s.llm_gpu_cooling = cooling;
            s.notify();
            *force_render = true;
        }
        if pill_changed {
            let pill = power::format_header_pill();
            let mut s = self.shared.borrow_mut();
            if s.thermal_pill != pill {
                s.thermal_pill = pill;
                if !busy_streaming {
                    s.notify();
                }
            }
        }

        let checks_password = lock_screen::work();
        let when = system_config::idle();
        // A person with a film or a headset does not use the keyboard.
        let watches =
            hda::is_playing() || vr_host::is_busy() || live_window::has_fullscreen_v2_window();
        if self.idle.poll(cpu::now_nanos(), when, watches) && when.lock {
            lock_screen::lock();
        }
        if core::mem::replace(&mut self.dark, self.idle.is_dark()) != self.dark {
            kprintln!("[idle] display {}", if self.dark { "off" } else { "on" });
            fb::set_dark(self.dark);
        }
        if sync_cover(
            &mut self.cover,
            &mut self.ui,
            &self.hw_fb,
            self.ui_scale,
            &self.ui_fonts,
            self.dark,
        ) {
            pass.need_full_repaint = true;
            self.key_tracker.forget_host_keys();
            self.delete_held = false;
        }

        PowerTickState {
            busy_loading,
            busy_streaming,
            checks_password,
        }
    }
}
