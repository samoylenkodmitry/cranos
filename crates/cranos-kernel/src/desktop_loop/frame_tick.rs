use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::acpi_events::Event;
use cranos_runtime::kernel_core_loop_hotpath::{
    write_llm_finished_meta_into, write_llm_stream_meta_into, write_llm_thinking_meta_into,
};
use cranos_runtime::kernel_lib_npt_pass2_hotpath::{
    compute_sse_safe_emit_end, find_stop_sequence_incremental,
};
use cranos_runtime::kernel_lib_spine_hotpath::format_u64_wrapped;
use cranos_runtime::session_end::Goal;

#[cfg(feature = "desktop-demo")]
use crate::demo_host;
use crate::desktop_host::*;
use crate::desktop_llm::*;
use crate::desktop_nav::*;
use crate::llm_session::{LlmSession, SessionPhase};
use crate::ui::{UiAction, UiHandle};
use crate::*;

use super::{DesktopLoop, PassState, mark_ready};

impl DesktopLoop {
    pub(super) fn tick_preamble(&mut self) -> PassState {
        let mut dark = self.dark;
        let mut delete_held = self.delete_held;
        let mut last_display_inventory_epoch = self.last_display_inventory_epoch;
        let mut defer_zims = self.defer_zims;
        let cursor_moved = self.cursor_moved;
        let ui_scale = self.ui_scale;
        let ui_fonts = self.ui_fonts;
        let DesktopLoop {
            shared,
            hw_fb,
            ui,
            session,
            key_tracker,
            cover,
            idle,
            deferred,
            http_resp_scratch,
            active_model_load,
            terminal_build,
            boot_autostart,
            net_tasks,
            ..
        } = self;
        let mut hw_fb = hw_fb;
        let mut ui = ui;
        let mut session = session;
        let key_tracker = key_tracker;
        let mut cover = cover;
        let idle = idle;
        let deferred = deferred;
        let mut http_resp_scratch = http_resp_scratch;
        let active_model_load = active_model_load;
        let terminal_build = terminal_build;
        let boot_autostart = boot_autostart;
        let net_tasks = net_tasks;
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
        if deferred.as_ref().is_none_or(startup::Startup::core_ready) {
            net::poll();
            if s3_sleep::take_resume_repaint() {
                idle.used(cpu::now_nanos());
                if dark {
                    dark = false;
                    fb::set_dark(false);
                }
                if sync_cover(&mut cover, &mut ui, &hw_fb, ui_scale, &ui_fonts, dark) {
                    key_tracker.forget_host_keys();
                    delete_held = false;
                }
                if let Some(cover) = &mut cover {
                    cover.poll(dark);
                    repaint_full_cranpose(cover.host(), &mut hw_fb, cursor_moved);
                } else {
                    repaint_full_cranpose(&mut ui, &mut hw_fb, cursor_moved);
                }
            } else if sync_cover(&mut cover, &mut ui, &hw_fb, ui_scale, &ui_fonts, dark) {
                key_tracker.forget_host_keys();
                delete_held = false;
                if let Some(cover) = &mut cover {
                    cover.poll(dark);
                    repaint_full_cranpose(cover.host(), &mut hw_fb, cursor_moved);
                }
            }
            input_triggered_render |= boot_autostart.poll(&shared, &mut ui);
            if boot_autostart.is_done() {
                prepare::poll(idle.rests_ns(polled_ns));
            }
        }
        if deferred.is_none() {
            vr_host::poll();
            crandesk_app::poll();
            svm_uefi::poll();
            gpu_bridge::present_drm_displays_if_active(cpu::now_nanos());
            let disp_epoch = gpu_bridge::display_inventory_epoch();
            if disp_epoch != last_display_inventory_epoch {
                last_display_inventory_epoch = disp_epoch;
                let outputs = gpu_bridge::display_outputs_snapshot().map(Rc::new);
                let mut s = shared.borrow_mut();
                s.display_outputs = outputs;
                s.notify();
            }
            if let Some(res) = gpu_bridge::take_display_mode_result() {
                let mut s = shared.borrow_mut();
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
                let mut s = shared.borrow_mut();
                s.desktop.show_toast(
                    cranos_runtime::user_message::install_notice(&msg),
                    cpu::now_nanos(),
                );
                s.notify();
            } else if app_installer::poll_progress_ui_tick(cpu::now_nanos()) {
                shared.borrow_mut().notify();
            }
            net_tasks.poll(&shared);
        }

        if defer_zims
            && deferred.is_none()
            && shared.borrow().desktop.is_visible(desktop::AppId::Kiwix)
        {
            defer_zims = false;
            tools_look::kiwix_discover(&shared, false);
        }
        if deferred.is_none()
            && !shared.borrow().models_scanned
            && shared.borrow().desktop.is_visible(desktop::AppId::Models)
            && !active_model_load.is_scanning_models()
        {
            active_model_load.start_rescan();
        }

        // Reap completions before every client gets its turn. In particular,
        // a later client must not consume the wakeup for an earlier one just
        // before idle. ready_before_idle checks any new transfers below.
        cpu::poll_rate();
        nvme::background::poll();
        fat32::poll();
        while let Some((path, why)) = fat32::take_failure() {
            let mut s = shared.borrow_mut();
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
            let mut s = shared.borrow_mut();
            if done.notify_ui {
                s.desktop
                    .show_toast(storage_bridge::eject_toast(done.result), cpu::now_nanos());
            }
            s.notify();
        } else if storage_ui_changed && shared.borrow().desktop.is_visible(desktop::AppId::Triage) {
            shared.borrow_mut().notify();
        }
        toolchain::poll();

        if deferred.is_none() && sticks::poll() {
            files_ui::sticks_changed(&UiHandle(Rc::clone(&shared)));
        }

        // Poll once per pass. Guest state lives in the job, independently of
        // the HTTP connection, model, chat history or foreground window.
        // Wait for deferred device discovery (SATA, USB xHCI, volumes, audio,
        // network) before running restored driver boot probes or services.
        let drivers_busy = if deferred.is_none() {
            driver_host::poll() | dev_loop::poll()
        } else {
            false
        };
        let (triage_busy, triage_for_llm) = triage_look::poll(&shared);
        let guest_busy = tools::poll_guest()
            | worker::poll_worker()
            | drivers_busy
            | files_ui::poll(&shared)
            | disk_look::poll(&shared)
            | triage_busy
            | memory_check::poll()
            | tools_look::poll(&shared)
            | app_installer::poll(&shared)
            | vr_captures::poll()
            | boot_slots::poll()
            | sticks::is_busy();
        if let Some(report) = triage_for_llm {
            start_triage_llm_diagnosis(&shared, &mut session, &report);
        }
        if deferred.is_none() && !input_triggered_render {
            // Prefetch persisted app snapshots into RAM in the background without locking the
            // physical RTX GPU into Venus mode (leaving it free for automatic LLM GPU compute
            // or on-demand Venus launch).
            let _ = vm_snapshot_store::step_prefetch();
            if !boot_trace::snapshot_store_recorded() && vm_snapshot_store::is_open() {
                boot_trace::record_snapshot_store_ready();
            }
            if program_icons::step() {
                shared.borrow_mut().notify();
            }
        }
        if deferred.is_none() {
            // Without the volumes the store seems to have no file until the power-off.
            compiled_shaders::step();
        }
        // The copies of closed programs go to the disk in short steps.
        let saving = vm_snapshot_host::step();
        if vm_snapshot_store::create::take_ui_changed()
            && shared.borrow().desktop.is_visible(desktop::AppId::Triage)
        {
            shared.borrow_mut().notify();
        }
        if terminal_build
            .as_ref()
            .is_some_and(tools::is_build_complete)
            && let Some((inv, outcome)) =
                terminal_build.take().and_then(tools::take_completed_build)
        {
            let _ = tools::commit_outcome(inv, &outcome);
            let mut s = shared.borrow_mut();
            let (kind, message) = tools::terminal_result(outcome);
            s.terminal.push(kind, message);
            s.scroll_app_to_end(desktop::AppId::Terminal);
            s.notify();
        }
        while let Some((conn_idx, inv, outcome)) = net::take_completed_build() {
            let _ = tools::commit_outcome(inv, &outcome);
            finish_tool_http(&mut http_resp_scratch, conn_idx, &outcome);
        }

        let pass = PassState {
            input_triggered_render,
            polled_ns,
            saving,
            guest_busy,
            response: None,
            need_full_repaint: false,
            hold_static_canvas: false,
        };
        self.dark = dark;
        self.delete_held = delete_held;
        self.last_display_inventory_epoch = last_display_inventory_epoch;
        self.defer_zims = defer_zims;
        pass
    }
}

impl DesktopLoop {
    pub(super) fn tick_inference_and_render(&mut self, pass: &mut PassState) {
        let boot_info = self.boot_info;
        let tsc_hz = self.tsc_hz;
        let tsc_source = self.tsc_source;
        let pci_buses = self.pci_buses;
        let ui_scale = self.ui_scale;
        let ui_fonts = self.ui_fonts;
        let defer_zims = self.defer_zims;
        let gpu_user_unloaded = self.gpu_user_unloaded;
        let cursor_x = self.cursor_x;
        let cursor_y = self.cursor_y;
        let cursor_moved = self.cursor_moved;
        let mut delete_held = self.delete_held;
        let mut dark = self.dark;
        let mut start_gpu = self.start_gpu;
        let mut certify_trial = self.certify_trial;
        let mut last_blink_ns = self.last_blink_ns;
        let mut last_stream_render_ns = self.last_stream_render_ns;
        let mut watchdog_activity_ns = self.watchdog_activity_ns;
        let mut last_ram_rev = self.last_ram_rev;
        let mut last_wifi_rev = self.last_wifi_rev;
        let mut last_windows_launch_rev = self.last_windows_launch_rev;
        let mut last_temp_disk_rev = self.last_temp_disk_rev;
        let mut check_windows_notices = self.check_windows_notices;
        let mut last_net_rev = self.last_net_rev;
        let mut brightness_key = self.brightness_key;
        let input_triggered_render = pass.input_triggered_render;
        let _polled_ns = pass.polled_ns;
        let saving = pass.saving;
        let guest_busy = pass.guest_busy;
        let response = pass.response;
        let mut need_full_repaint = pass.need_full_repaint;
        let mut hold_static_canvas = pass.hold_static_canvas;
        let DesktopLoop {
            trace,
            shared,
            hw_fb,
            ui,
            #[cfg(feature = "desktop-demo")]
            demo_ui,
            session,
            key_tracker,
            cover,
            idle,
            deferred,
            clock_scratch,
            active_model_load,
            gsp_autostart,
            end_panels,
            ended_panels,
            last_host_diag,
            active_api,
            boot_autostart,
            ..
        } = self;
        let mut trace = trace;
        let mut hw_fb = hw_fb;
        let mut ui = ui;
        let mut session = session;
        let key_tracker = key_tracker;
        let mut cover = cover;
        let mut idle = idle;
        let deferred = deferred;
        let mut clock_scratch = clock_scratch;
        let active_model_load = active_model_load;
        let gsp_autostart = gsp_autostart;
        let end_panels = end_panels;
        let ended_panels = ended_panels;
        let last_host_diag = last_host_diag;
        let active_api = active_api;
        let boot_autostart = boot_autostart;
        (|| {
            // 3. Cooperative bare-metal model loading, delayed idle GSP auto-start, and LLM inference
            let mut force_render = input_triggered_render;
            if active_model_load.poll(&shared, &mut session) {
                force_render = true;
            }
            if gsp_autostart.poll(
                deferred.as_ref().is_none_or(startup::Startup::core_ready),
                deferred.is_none(),
                gpu_user_unloaded,
                active_model_load.is_active(),
                boot_autostart.has_pending_gpu_app(),
                &shared,
            ) {
                force_render = true;
            }
            if let Some(sess) = session.as_mut() {
                sess.poll_background();
            }
            nvgpu_qwen4::reconcile_shared_vram_budget();
            if let Some(sess) = session.as_mut()
                && sess.is_busy()
            {
                if active_api.is_none() && input::take_live_cancel() {
                    sess.stop();
                    let mut s = shared.borrow_mut();
                    s.phase = SessionPhase::Idle;
                    s.llm_waiting_busy_cores = false;
                    s.notify();
                    force_render = true;
                } else if let Some(api) = active_api.as_ref()
                    && !net::is_api_conn_alive(api.conn_idx)
                {
                    sess.stop();
                    *active_api = None;
                }
            } else if !active_model_load.is_active() {
                input::clear_live_cancel();
            }
            if let Some(sess) = session.as_mut()
                && sess.can_step()
            {
                sess.set_active_api_conn(active_api.as_ref().map(|a| a.conn_idx));
                if sess.inference().gpu_attached() && nvgpu_exec::is_compute_ready() {
                    nvgpu_exec::set_compute_boost(true);
                }
                vram_arbiter::set_llm_compute_busy(true);
                let mut step = sess.step();
                vram_arbiter::set_llm_compute_busy(false);
                if step.finished || !sess.is_busy() {
                    nvgpu_exec::set_compute_boost(false);
                }
                if let Some(api) = active_api.as_mut() {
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
                let mut s = shared.borrow_mut();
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
                    write_llm_thinking_meta_into(
                        &mut last.meta,
                        sess.metrics.tokens_generated as u64,
                    );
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
                    if let Some(api) = active_api.take() {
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
                    let cadence_ns = if active_api.is_some() && !chat_visible {
                        250_000_000
                    } else {
                        66_000_000
                    };
                    if now.saturating_sub(last_stream_render_ns) >= cadence_ns
                        || input::has_pending()
                    {
                        // Throttle streaming UI redraws (~15 Hz interactive, ~4 Hz headless API)
                        // and record timestamp AFTER render so desktop painting never stalls GPU decode.
                        local_time::write_clock_text_into(&mut clock_scratch);
                        set_str_in_place(&mut s.desktop.clock_text, &clock_scratch);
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
                if now.saturating_sub(last_blink_ns) >= 550_000_000 {
                    last_blink_ns = now;
                    local_time::write_clock_text_into(&mut clock_scratch);
                    let gr = model_has_gpu();
                    let mut s = shared.borrow_mut();
                    let mut changed = false;
                    if s.desktop.clock_text != *clock_scratch {
                        s.desktop.clock_text.clear();
                        s.desktop.clock_text.push_str(&clock_scratch);
                        changed = true;
                    }
                    let gpu = gpu_bridge::desktop_status();
                    let next_gpu_status = effective_gpu_status_str(gr, gpu);
                    if s.desktop.gpu != gpu {
                        s.desktop.gpu = gpu;
                        changed = true;
                    }
                    if s.gpu_ready != gr || s.gpu_status != next_gpu_status {
                        apply_session_summary(&mut s.sys, session.as_ref());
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

            apply_tool_completions(
                &shared,
                &mut need_full_repaint,
                &mut hold_static_canvas,
                &mut force_render,
            );

            force_render |= old_memory::poll(&shared)
                | links::poll(&shared)
                | documents::poll(&shared)
                | intents::poll_kept_opens(&shared);
            force_render |=
                open_wait::poll(&shared) | notices::poll(&shared) | local_time::poll(&shared);
            force_render |=
                disk_space::poll(&shared) | unsaved_files::poll(&shared) | last_save::poll(&shared);

            // 4. Sync LLM-created `/ram/*.cs` apps + thermal/P-state/fan tick
            let cur_ram_rev = cranscript::ram_files_rev();
            if cur_ram_rev != last_ram_rev {
                last_ram_rev = cur_ram_rev;
                let scripts = cranscript::ram_scripts();
                let mut s = shared.borrow_mut();
                if s.ai_scripts != scripts {
                    s.ai_scripts = scripts;
                    s.notify();
                    force_render = true;
                }
            }
            let windows_launch_rev = win_agent_host::pending_launch_revision();
            if windows_launch_rev != last_windows_launch_rev {
                last_windows_launch_rev = windows_launch_rev;
                check_windows_notices = true;
                shared.borrow_mut().notify();
                force_render = true;
            }
            let temp_disk_rev = svm_uefi::temp_disk_revision();
            if temp_disk_rev != last_temp_disk_rev {
                last_temp_disk_rev = temp_disk_rev;
                shared.borrow_mut().notify();
                force_render = true;
            }
            let cur_wifi_rev = wifi::ui_revision();
            let cur_net_rev = net::interfaces_revision();
            if cur_wifi_rev != last_wifi_rev || cur_net_rev != last_net_rev {
                last_wifi_rev = cur_wifi_rev;
                last_net_rev = cur_net_rev;
                let live = wifi::status_info();
                let mut s = shared.borrow_mut();
                let was_inflight = matches!(
                    s.wifi.notice,
                    cranos_runtime::wifi::notice::WifiUiNotice::Connecting { .. }
                        | cranos_runtime::wifi::notice::WifiUiNotice::Scanning
                );
                let toast = s.wifi.notice.reconcile(live.as_live_status());
                let notice_changed = was_inflight
                    && matches!(
                        s.wifi.notice,
                        cranos_runtime::wifi::notice::WifiUiNotice::None
                    );
                if let Some(msg) = toast {
                    s.desktop.show_toast(msg, cpu::now_nanos());
                }
                let sys_win = &s.desktop.windows[desktop::AppId::Triage.index()];
                let network_visible = sys_win.open
                    && !sys_win.minimized
                    && sys_win.workspace == s.desktop.active_ws
                    && s.system_tab == system_ui::SystemTab::Network;
                if network_visible || notice_changed {
                    s.notify();
                    force_render = true;
                }
            }
            let button = buttons::poll(cpu::now_nanos());
            if button.is_some() {
                idle.used(cpu::now_nanos());
            }
            match button {
                Some(Event::Brighter) => brightness_key = Some(true),
                Some(Event::Darker) => brightness_key = Some(false),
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
                            shared
                                .borrow_mut()
                                .actions
                                .push(UiAction::AskEnd(Goal::PowerOff));
                        }
                        cranos_runtime::acpi_sleep::HardwareButtonAction::SleepS3 => {
                            run_sleep_request(&shared, &mut idle, event == Event::Lid);
                            force_render = true;
                        }
                        cranos_runtime::acpi_sleep::HardwareButtonAction::LockAndBlank => {
                            let _ = lock_screen::lock();
                            idle.darken();
                            force_render = true;
                        }
                        cranos_runtime::acpi_sleep::HardwareButtonAction::None => {}
                    }
                }
                None => {}
            }
            if s3_sleep::take_resume_repaint() {
                idle.used(cpu::now_nanos());
                if dark {
                    dark = false;
                    fb::set_dark(false);
                }
                if sync_cover(&mut cover, &mut ui, &hw_fb, ui_scale, &ui_fonts, dark) {
                    key_tracker.forget_host_keys();
                    delete_held = false;
                }
                need_full_repaint = true;
                force_render = true;
            }
            let looks_at_brightness =
                shared.borrow().desktop.power_menu_open || brightness_key.is_some();
            let new_brightness = brightness::poll(cpu::now_nanos(), looks_at_brightness, dark);
            // The first press waits until the GPU has told its brightness.
            if let Some(percent) = brightness_key.and_then(brightness::step) {
                brightness_key = None;
                let mut s = shared.borrow_mut();
                s.desktop.show_toast(
                    format_u64_wrapped("Brightness ", u64::from(percent), " %"),
                    cpu::now_nanos(),
                );
                s.notify();
            }
            if new_brightness {
                shared.borrow_mut().notify();
            }
            if let Some(change) = battery::poll(cpu::now_nanos()) {
                let mut s = shared.borrow_mut();
                if let Some(warning) = change.warning {
                    s.desktop
                        .show_toast_for(warning, cpu::now_nanos(), 12_000_000_000);
                }
                s.notify();
            }
            let busy_loading = active_model_load.is_active();
            let busy_session = session.as_ref().is_some_and(LlmSession::is_busy);
            let _ = svm_smp::reap_drained_workers_if_any();
            power::note_start(live_window::is_starting() || win_agent_host::is_waited_for());
            let pill_changed = power::tick(busy_session || busy_loading);
            // Poll the sensor while a reply waits, but give the desktop its normal idle loop.
            let busy_streaming = session.as_ref().is_some_and(LlmSession::can_step);
            let cooling = busy_session
                && session
                    .as_ref()
                    .is_some_and(|s| s.inference().gpu_cooling());
            if shared.borrow().llm_gpu_cooling != cooling {
                let mut s = shared.borrow_mut();
                s.llm_gpu_cooling = cooling;
                s.notify();
                force_render = true;
            }
            if pill_changed {
                let pill = power::format_header_pill();
                let mut s = shared.borrow_mut();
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
            if idle.poll(cpu::now_nanos(), when, watches) && when.lock {
                lock_screen::lock();
            }
            if core::mem::replace(&mut dark, idle.is_dark()) != dark {
                kprintln!("[idle] display {}", if dark { "off" } else { "on" });
                fb::set_dark(dark);
            }
            if sync_cover(&mut cover, &mut ui, &hw_fb, ui_scale, &ui_fonts, dark) {
                need_full_repaint = true;
                key_tracker.forget_host_keys();
                delete_held = false;
            }
            #[cfg(feature = "desktop-demo")]
            let active_demo = demo_ui.is_some();
            #[cfg(not(feature = "desktop-demo"))]
            let active_demo = false;
            let allow_fast_blit = !active_demo && !need_full_repaint && !force_render;
            if live_window::sync(
                &mut shared.borrow_mut(),
                &mut hw_fb,
                &mut ui,
                cursor_moved,
                allow_fast_blit,
            ) {
                force_render = true;
            }
            if desktop_bridge::sync_on_bsp(&mut shared.borrow_mut()) {
                force_render = true;
            }
            if live_window::take_move_drag_request()
                && let Some(ws) = live_window::dedicated_guest_window_state()
                && ui.start_move_drag_by_state(ws)
            {
                force_render = true;
            }
            if let Some(v2_hid) = live_window::take_v2_move_drag_request()
                && let Some(ws) = live_window::v2_window_state(v2_hid)
                && ui.start_move_drag_by_state(ws)
            {
                force_render = true;
            }
            if vm_snapshot_store::load_percent_changed() {
                shared.borrow_mut().notify();
                force_render = true;
            }
            if let Some(msg) = svm_uefi::take_temp_disk_fatal_notice()
                .or_else(svm_uefi::take_error_toast)
                .or_else(cranpose_services_host::take_toast)
                .or_else(zygote_bridge::take_notice)
                .or_else(|| {
                    if !check_windows_notices || !shared.borrow().desktop.toast_text.is_empty() {
                        return None;
                    }
                    // Drain one notice per toast interval. An empty queue sleeps until its next change.
                    let notice = win_agent_host::take_launch_failure_notice();
                    check_windows_notices = notice.is_some();
                    notice
                })
            {
                let mut s = shared.borrow_mut();
                s.desktop.show_toast(msg, cpu::now_nanos());
                s.notify();
                force_render = true;
            }
            {
                static LAST_MENU_HOST_REV: core::sync::atomic::AtomicU64 =
                    core::sync::atomic::AtomicU64::new(0);
                let cur_menu_rev = cranpose::menu_host::revision();
                if cur_menu_rev != LAST_MENU_HOST_REV.load(core::sync::atomic::Ordering::Relaxed) {
                    LAST_MENU_HOST_REV.store(cur_menu_rev, core::sync::atomic::Ordering::Relaxed);
                    shared.borrow_mut().notify();
                    force_render = true;
                }
            }
            {
                static LAST_CLIP_REV: core::sync::atomic::AtomicU64 =
                    core::sync::atomic::AtomicU64::new(0);
                let cur_clip_rev = clipboard::revision();
                if cur_clip_rev != LAST_CLIP_REV.load(core::sync::atomic::Ordering::Relaxed) {
                    LAST_CLIP_REV.store(cur_clip_rev, core::sync::atomic::Ordering::Relaxed);
                    shared.borrow_mut().notify();
                    force_render = true;
                }
            }
            let apps_changed = interactive::poll() | native::poll();
            let guests_changed = zygote_bridge::take_change();
            if tasks::poll() || apps_changed || guests_changed || compose_rt::take_needs_recompose()
            {
                shared.borrow_mut().notify();
                force_render = true;
            } else if compose_rt::has_active_animations() {
                static LAST_COMPOSE_ANIM_NS: core::sync::atomic::AtomicU64 =
                    core::sync::atomic::AtomicU64::new(0);
                let now_anim = cpu::now_nanos();
                let prev = LAST_COMPOSE_ANIM_NS.load(core::sync::atomic::Ordering::Relaxed);
                if now_anim.saturating_sub(prev) >= 16_000_000 {
                    LAST_COMPOSE_ANIM_NS.store(now_anim, core::sync::atomic::Ordering::Relaxed);
                    let visible = {
                        let s = shared.borrow();
                        let w = &s.desktop.windows[desktop::AppId::ComposeApp.index()];
                        w.open && !w.minimized && w.workspace == s.desktop.active_ws
                    };
                    if visible {
                        shared.borrow_mut().notify();
                        force_render = true;
                    }
                }
            }

            // 5. Tick Cranpose and blit dirty rects to the PAT WC GOP framebuffer
            hda::poll();
            #[cfg(feature = "desktop-demo")]
            demo_host::poll_audio();
            cranpose_platform::poll_audio_input();
            if let Some(cover) = &mut cover {
                cover.poll(dark);
                if need_full_repaint {
                    repaint_full_cranpose(cover.host(), &mut hw_fb, cursor_moved);
                } else {
                    render_cranpose_frame(cover.host(), &mut hw_fb, cursor_moved);
                }
            } else if active_demo {
                #[cfg(feature = "desktop-demo")]
                if let Some(d_ui) = demo_ui.as_mut() {
                    match d_ui {
                        demo_host::DemoSession::Cpu(demo_host) => {
                            render_cranpose_frame(demo_host, &mut hw_fb, cursor_moved);
                        }
                        #[cfg(feature = "wgpu-custom")]
                        demo_host::DemoSession::Gpu(gpu_demo) => {
                            if gpu_demo.tick() && cursor_moved {
                                hw_fb.draw_cursor_direct(cursor_x as u32, cursor_y as u32, true);
                            }
                        }
                    }
                }
            } else if need_full_repaint {
                if hold_static_canvas {
                    hold_live_canvas_until_input(&mut hw_fb);
                }
                if repaint_full_cranpose(&mut ui, &mut hw_fb, cursor_moved) {
                    trace.presented(response, tsc_hz);
                }
            } else if !busy_streaming || force_render {
                if render_cranpose_frame(&mut ui, &mut hw_fb, cursor_moved) {
                    trace.presented(response, tsc_hz);
                }
                let mut post_raise = false;
                if let Some((_, ws)) = live_window::take_v2_pending_raise() {
                    post_raise |= ui.raise_window_by_state(ws);
                }
                if let Some(ws) = live_window::take_pending_guest_raise() {
                    post_raise |= ui.raise_window_by_state(ws);
                }
                if post_raise {
                    render_cranpose_frame(&mut ui, &mut hw_fb, cursor_moved);
                }
                let need_scroll = {
                    let mut s = shared.borrow_mut();
                    if s.auto_scroll_requested {
                        s.auto_scroll_requested = false;
                        s.pin_to_bottom && s.scroll_to_end()
                    } else {
                        false
                    }
                };
                if need_scroll {
                    render_cranpose_frame(&mut ui, &mut hw_fb, cursor_moved);
                }
                if busy_streaming {
                    last_stream_render_ns = cpu::now_nanos();
                }
                if power::snapshot().is_hypervisor {
                    let diag = ui.debug_summary();
                    if diag != *last_host_diag {
                        kprintln!("[cranpose-host] desktop {}", diag);
                        *last_host_diag = diag;
                    }
                }
            }

            // Always drain real input and present its effects before another
            // device probe. Never sleep between startup passes. Report readiness
            // only after the full catalog is available to clients.
            if let Some(startup) = deferred.as_mut() {
                if startup.pending() {
                    startup.step(boot_info, &mut trace);
                    // Even the last NIC probe must yield before catalog
                    // publication, the timing report and the first VR poll.
                    return;
                }
                if start_gpu && !gpu_user_unloaded && !nvgpu::is_ready() {
                    start_gpu = false;
                    start_boot_gpu_by_policy(&shared, &mut ui, &mut hw_fb, cursor_moved);
                    trace.mark("gpu");
                    return;
                }
                if !defer_zims {
                    tools_look::kiwix_discover_silent(true);
                }
                trace.mark("archives");
                {
                    let mut s = shared.borrow_mut();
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
                *deferred = None;
                net::enable_listeners();
                mark_ready(&mut trace, session.is_some());
                watchdog_activity_ns = cpu::now_nanos();
            }

            // Only a completed input pass after startup may certify this boot.
            for surface in live_window::poll_pending_closes(cpu::now_nanos()) {
                #[cfg(feature = "wgpu-custom")]
                crate::wgpu_custom::revoke_surface_shaders(surface);
                // The program can show a question now. The next pass opens the common window for it.
                if live_window::focus_surface(surface) {
                    shared.borrow_mut().notify();
                }
            }
            kept_cards::poll();
            if mem::poll_pending_model_arena_release() {
                let mut s = shared.borrow_mut();
                let gpu_ready = model_has_gpu();
                s.gpu_ready = gpu_ready;
                set_str_in_place(
                    &mut s.gpu_status,
                    effective_gpu_status_str(gpu_ready, gpu_bridge::desktop_status()),
                );
                s.notify();
            }
            if warm_handoff::is_ready_to_execute() {
                active_model_load.cancel(&shared, "Warm kernel handoff");
                if session.take().is_some() || mem::is_model_arena_release_pending() {
                    mem::release_model_arena();
                }
                warm_handoff::execute_pending_if_ready();
            }
            session_end::poll_quits();
            if let Some(goal) = session_end::poll(idle.rests_ns(cpu::now_nanos())) {
                let how = if goal == Goal::PowerOff {
                    "power off"
                } else {
                    "reboot"
                };
                kprintln!("[cranos] Clean teardown and {how}...");
                interactive::checkpoint();
                active_model_load.cancel(&shared, "System shutting down");
                if session.take().is_some() || mem::is_model_arena_release_pending() {
                    mem::release_model_arena();
                }
                card_test::run_before(goal);
                cpu::finish(goal);
            }
            if let Some(action) = session_end::take_show() {
                let mut s = shared.borrow_mut();
                s.actions.push(action);
                s.notify();
            }
            let panels = session_end::panels();
            if panels != *end_panels {
                *end_panels = panels;
                shared.borrow_mut().notify();
            }
            let panels = ended_programs::panels();
            if panels != *ended_panels {
                *ended_panels = panels;
                shared.borrow_mut().notify();
            }
            if certify_trial && deferred.is_none() {
                certify_trial = false;
                boot_slots::record_health();
            }
            trace.report(tsc_hz, tsc_source, pci_buses);

            // Hard thermal safety yield only above emergency limits (CPU >= 97 C or GPU >= 91 C).
            let offbsp_llm_inflight = session
                .as_ref()
                .is_some_and(LlmSession::has_inflight_cpu_job);
            if busy_streaming && !offbsp_llm_inflight {
                let cool_ms = power::thermal_cooldown_ms();
                if cool_ms > 0 {
                    let until = cpu::now_nanos() + cool_ms * 1_000_000;
                    while cpu::now_nanos() < until {
                        fb::pump_live_mid_inference();
                        smp::idle_wait_tick();
                    }
                }
            } else if !guest_busy
                && !checks_password
                && !active_model_load.wants_immediate_poll()
                && !session
                    .as_ref()
                    .is_some_and(LlmSession::wants_bg_upload_poll)
                && !net::has_pending_tx()
                && !warm_handoff::has_pending()
                && !vr_host::is_busy()
                && !svm_uefi::is_on_desktop_core()
                && !saving
                && !xhci::keeps_awake()
                && !spare_work::is_busy()
                && !nvme::background::ready_before_idle()
            {
                if !offbsp_llm_inflight && !busy_loading {
                    memory_check::turn();
                    memory_check::tell(&shared);
                }
                if net::arm_rx_irq_for_idle() {
                    smp::idle_wait_tick();
                    net::on_idle_wake();
                }
            }
        })();
        self.boot_info = boot_info;
        self.tsc_hz = tsc_hz;
        self.tsc_source = tsc_source;
        self.pci_buses = pci_buses;
        self.ui_scale = ui_scale;
        self.ui_fonts = ui_fonts;
        self.defer_zims = defer_zims;
        self.gpu_user_unloaded = gpu_user_unloaded;
        self.cursor_x = cursor_x;
        self.cursor_y = cursor_y;
        self.cursor_moved = cursor_moved;
        self.delete_held = delete_held;
        self.dark = dark;
        self.start_gpu = start_gpu;
        self.certify_trial = certify_trial;
        self.last_blink_ns = last_blink_ns;
        self.last_stream_render_ns = last_stream_render_ns;
        self.watchdog_activity_ns = watchdog_activity_ns;
        self.last_ram_rev = last_ram_rev;
        self.last_wifi_rev = last_wifi_rev;
        self.last_windows_launch_rev = last_windows_launch_rev;
        self.last_temp_disk_rev = last_temp_disk_rev;
        self.check_windows_notices = check_windows_notices;
        self.last_net_rev = last_net_rev;
        self.brightness_key = brightness_key;
    }
}
