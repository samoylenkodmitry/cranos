use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_lib_npt_pass2_hotpath::{
    FaultInfoView, SandboxErrorView, SandboxFaultView, write_sandbox_error_debug_into,
};
use cranos_runtime::kernel_lib_spine_hotpath::{
    format_apply_display_toast, format_audio_toast, format_clipboard_sent, format_editor_ai_prompt,
    format_ram_target, format_saved_ram_toast, join_parts, join2, join3, sanitize_hk_app_id,
    write_asm_output_into, write_join2_into, write_saved_default_status_into,
    write_script_output_into, write_u64_wrapped_into,
};
use cranos_runtime::session_end::Origin;

use crate::desktop_host::*;
use crate::desktop_llm::*;
use crate::desktop_nav::*;
use crate::llm_session::{LlmSession, SessionPhase};
use crate::ui::UiAction;
use crate::*;

use super::{DesktopLoop, PassState};

impl DesktopLoop {
    pub(super) fn drain_ui_actions(&mut self, pass: &mut PassState) {
        let boot_info = self.boot_info;
        let max_seq_len = self.max_seq_len;
        let load_ctx = self.load_ctx;
        let ui_scale = self.ui_scale;
        let mut defer_zims = self.defer_zims;
        let mut gpu_user_unloaded = self.gpu_user_unloaded;
        let cursor_x = self.cursor_x;
        let cursor_y = self.cursor_y;
        let cursor_moved = self.cursor_moved;
        let dark = self.dark;
        let mut input_triggered_render = pass.input_triggered_render;
        let DesktopLoop {
            shared,
            #[cfg(feature = "desktop-demo")]
            hw_fb,
            ui,
            #[cfg(feature = "desktop-demo")]
            demo_ui,
            session,
            idle,
            active_model_load,
            gsp_autostart,
            active_api,
            terminal_build,
            net_tasks,
            ..
        } = self;
        let mut ui = ui;
        let mut session = session;
        let mut idle = idle;
        let mut active_model_load = active_model_load;
        let mut gsp_autostart = gsp_autostart;
        let mut active_api = active_api;
        let mut terminal_build = terminal_build;
        (|| {
            let mut need_full_repaint = false;
            let mut hold_static_canvas = false;
            apply_tool_completions(
                &shared,
                &mut need_full_repaint,
                &mut hold_static_canvas,
                &mut input_triggered_render,
            );
            let pending_actions: Vec<UiAction> = core::mem::take(&mut shared.borrow_mut().actions);
            for action in pending_actions {
                input_triggered_render = true;
                match action {
                    UiAction::RunRamScript(path) => {
                        if let Some(src) = cranscript::ram_read(&path) {
                            match cranscript::run_script(&src, None) {
                                Ok(r) => {
                                    kprintln!(
                                        "[ram-app] {} -> {} ({}us)",
                                        path,
                                        r.return_val,
                                        r.elapsed_us
                                    );
                                    if r.drew_canvas {
                                        need_full_repaint = true;
                                        hold_static_canvas = !r.interactive_canvas;
                                    }
                                }
                                Err(e) => {
                                    kprintln!("[ram-app] {} error: {}", path, e.message);
                                    if e.drew_canvas {
                                        need_full_repaint = true;
                                        hold_static_canvas = false;
                                    }
                                }
                            }
                        }
                    }
                    UiAction::SendPrompt(text) => {
                        if !session.as_ref().is_some_and(LlmSession::is_busy) {
                            shared
                                .borrow_mut()
                                .desktop
                                .open_or_focus(desktop::AppId::Chat);
                            let _ = raise_builtin_window(&mut ui, desktop::AppId::Chat);
                            let max_tok = shared.borrow().max_gen_tokens;
                            start_prompt(&shared, &mut session, text, false, false, max_tok);
                        }
                    }
                    UiAction::ApproveClipboard(binding, shown) => {
                        let now = cpu::now_nanos();
                        let msg = match clipboard::approve_container(binding, Some(shown)) {
                            Ok((g, label)) => format_clipboard_sent(g, &label),
                            Err(e) => join2("Clipboard: ", e),
                        };
                        let mut sh = shared.borrow_mut();
                        sh.desktop.show_toast(msg, now);
                        sh.notify();
                    }
                    UiAction::ToggleContainerClipboardPolicy(binding) => {
                        let now = cpu::now_nanos();
                        if let Some((pol, label)) = clipboard::toggle_container_policy(binding) {
                            let mut sh = shared.borrow_mut();
                            sh.desktop.show_toast(
                                match pol {
                                    cranos_runtime::clipboard::ClipboardPolicy::Auto => {
                                        join2(&label, " reads the clipboard without a question")
                                    }
                                    cranos_runtime::clipboard::ClipboardPolicy::Manual => {
                                        join2(&label, " gets the clipboard only from you")
                                    }
                                },
                                now,
                            );
                            sh.notify();
                        }
                    }
                    UiAction::SelectClipboardEntry(generation) => {
                        let now = cpu::now_nanos();
                        if clipboard::select_history(generation).is_some() {
                            let mut sh = shared.borrow_mut();
                            sh.desktop.show_toast(
                                String::from("The clipboard holds this text again"),
                                now,
                            );
                            sh.notify();
                        }
                    }
                    UiAction::DeleteClipboardEntry(generation) => {
                        if clipboard::remove_history(generation) {
                            shared.borrow_mut().notify();
                        }
                    }
                    UiAction::ClearClipboard => {
                        let now = cpu::now_nanos();
                        clipboard::clear_history();
                        let mut sh = shared.borrow_mut();
                        sh.desktop
                            .show_toast(String::from("Clipboard cleared"), now);
                        sh.notify();
                    }
                    UiAction::SetAudioConfig(audio_cfg) => {
                        let now = cpu::now_nanos();
                        match audio::apply_config(audio_cfg) {
                            Ok(applied) => {
                                let label = if applied.muted {
                                    String::from("Audio muted")
                                } else {
                                    format_audio_toast(
                                        applied.volume_pct,
                                        applied.output_sink.label(),
                                    )
                                };
                                let mut sh = shared.borrow_mut();
                                sh.desktop.show_toast(label, now);
                                sh.notify();
                            }
                            Err(err) => {
                                let mut sh = shared.borrow_mut();
                                sh.desktop.show_toast(
                                    join2("The sound setting did not change: ", &err),
                                    now,
                                );
                                sh.notify();
                            }
                        }
                    }
                    UiAction::PlayAudioTestChime => {
                        let now = cpu::now_nanos();
                        let ok = audio::play_test_chime();
                        let mut sh = shared.borrow_mut();
                        sh.desktop.show_toast(
                            String::from(if ok {
                                "Played the test sound"
                            } else {
                                "The sound is off or has no output"
                            }),
                            now,
                        );
                        sh.notify();
                    }
                    UiAction::SetPowerProfile(name) => {
                        let prof = match name {
                            "Quiet" => power::PowerProfile::Quiet,
                            "Turbo" => power::PowerProfile::Turbo,
                            _ => power::PowerProfile::Auto,
                        };
                        power::set_profile(prof);
                        let mut s = shared.borrow_mut();
                        set_str_in_place(&mut s.power_label, prof.label());
                        s.thermal_pill = power::format_header_pill();
                        s.notify();
                    }
                    UiAction::StopGeneration => {
                        input::clear_live_cancel();
                        let _ = active_model_load.cancel(&shared, "Model load cancelled");
                        if let Some(sess) = session.as_mut() {
                            sess.stop();
                            if let Some(api) = active_api.take() {
                                finish_active_api(api, sess);
                            }
                            let mut s = shared.borrow_mut();
                            s.phase = SessionPhase::Idle;
                            s.llm_waiting_busy_cores = false;
                            s.notify();
                        }
                    }
                    UiAction::ToggleThinking => {
                        let mut s = shared.borrow_mut();
                        s.thinking = !s.thinking;
                        s.notify();
                    }
                    UiAction::ToggleTools => {
                        let mut s = shared.borrow_mut();
                        if s.sys.has_tools {
                            s.tools_enabled = !s.tools_enabled;
                            s.notify();
                        }
                    }
                    UiAction::CycleLoopCd => {
                        if let Some(sess) = session.as_mut()
                            && sess.is_looped()
                        {
                            let mode = sess.cycle_loopcd_mode();
                            kprintln!("[llm] LoopCD mode -> {}", mode.label());
                            let mut s = shared.borrow_mut();
                            s.loopcd_label = mode.label();
                            s.notify();
                        }
                    }
                    UiAction::CyclePowerProfile => {
                        let prof = power::cycle_profile();
                        power::tick(session.as_ref().is_some_and(LlmSession::is_busy));
                        kprintln!("[power] Profile -> {}", prof.label());
                        let mut s = shared.borrow_mut();
                        set_str_in_place(&mut s.power_label, prof.label());
                        s.thermal_pill = power::format_header_pill();
                        s.notify();
                    }
                    UiAction::ToggleRing0 => {
                        let unlocked = ring0::toggle_write_unlock();
                        let mut s = shared.borrow_mut();
                        s.ring0_unlocked = unlocked;
                        s.notify();
                    }
                    UiAction::RunBenchmark => {
                        if !session.as_ref().is_some_and(LlmSession::is_busy) {
                            start_prompt(
                                &shared,
                                &mut session,
                                String::from(
                                    "What is 2 + 2, and why is bare-metal OS programming in Rust fast?",
                                ),
                                false,
                                true,
                                48,
                            );
                        }
                    }
                    UiAction::ClearChat => {
                        if let Some(sess) = session.as_mut() {
                            sess.clear_context();
                        }
                        let mut s = shared.borrow_mut();
                        s.messages.clear();
                        s.phase = SessionPhase::Idle;
                        s.perf.kv_pos = 0;
                        s.scroll_to_top();
                        s.pin_to_bottom = true;
                        s.notify();
                    }
                    UiAction::OpenModelChooser => {
                        {
                            let mut s = shared.borrow_mut();
                            s.desktop.open_or_focus(desktop::AppId::Models);
                            s.load_error = None;
                            s.scroll_app_to_top(desktop::AppId::Models);
                            s.notify();
                        }
                        let _ = raise_builtin_window(&mut ui, desktop::AppId::Models);
                    }
                    UiAction::CloseModelChooser => {
                        let mut s = shared.borrow_mut();
                        if s.sys.has_model {
                            s.desktop.close(desktop::AppId::Models);
                            s.load_error = None;
                            s.notify();
                        }
                    }
                    UiAction::RescanModels => {
                        active_model_load.start_rescan();
                    }
                    #[cfg(feature = "desktop-demo")]
                    UiAction::OpenDemo { tab, gpu } => {
                        if gpu
                            && !gpu_user_unloaded
                            && nvgpu::has_supported_gpu()
                            && !nvgpu::is_ready()
                        {
                            init_gpu_and_update_ui(&shared, &mut ui, hw_fb, cursor_moved, false);
                        }
                        let gpu_free = nvgpu_exec::is_compute_ready()
                            && vram_arbiter::mode() == vram_arbiter::VramPoolMode::DesktopOnly;
                        let want_gpu = gpu && gpu_free;
                        let opened = open_demo_session(
                            boot_info.fb.width,
                            boot_info.fb.height,
                            ui_scale,
                            tab.as_deref(),
                            want_gpu,
                            hw_fb,
                            cursor_x,
                            cursor_y,
                            cursor_moved,
                        )
                        .or_else(|err| {
                            kprintln!("[demo] GPU open failed ({}); falling back to CPU", err);
                            open_demo_session(
                                boot_info.fb.width,
                                boot_info.fb.height,
                                ui_scale,
                                tab.as_deref(),
                                false,
                                hw_fb,
                                cursor_x,
                                cursor_y,
                                cursor_moved,
                            )
                        });
                        match opened {
                            Ok(sess) => {
                                let msg = if sess.is_gpu() {
                                    String::from("Cranpose Demo on RTX GPU (Esc to exit)")
                                } else if gpu && nvgpu_exec::is_compute_ready() {
                                    String::from(
                                        "Cranpose Demo on CPU (unload LLM for RTX GPU, Esc exits)",
                                    )
                                } else {
                                    String::from("Cranpose Demo on CPU (Esc to exit)")
                                };
                                kprintln!("[demo] {}", msg);
                                *demo_ui = Some(sess);
                                shared
                                    .borrow_mut()
                                    .desktop
                                    .show_toast(msg, cpu::now_nanos());
                            }
                            Err(err) => {
                                let mut s = shared.borrow_mut();
                                s.desktop.show_toast(
                                    join2("The demo did not start: ", &err),
                                    cpu::now_nanos(),
                                );
                                s.notify();
                            }
                        }
                    }
                    UiAction::LoadModel(idx) => {
                        gpu_user_unloaded = false;
                        if let Some(sess) = session.as_mut()
                            && sess.is_busy()
                        {
                            sess.stop();
                            if let Some(api) = active_api.take() {
                                finish_active_api(api, sess);
                            }
                        }
                        let load_ctx = nvgpu_qwen4::effective_max_seq_len(max_seq_len);
                        active_model_load.start_ui(
                            idx,
                            load_ctx,
                            cranos_runtime::boot_profile::BootProfile::new(),
                            &shared,
                            &mut session,
                        );
                    }
                    UiAction::UnloadModel => {
                        unload_active_model_async(
                            "UI",
                            &mut gsp_autostart,
                            &mut active_model_load,
                            &mut session,
                            &mut active_api,
                            &shared,
                        );
                        let _ = raise_builtin_window(&mut ui, desktop::AppId::Models);
                    }
                    UiAction::ToggleTriage => {
                        let opening = !shared.borrow().desktop.is_visible(desktop::AppId::Triage);
                        if opening {
                            let on_triage =
                                shared.borrow().system_tab == system_ui::SystemTab::Triage;
                            disk_look::start();
                            if on_triage {
                                triage_look::start_if_idle();
                            }
                            {
                                let mut s = shared.borrow_mut();
                                s.desktop.open_or_focus(desktop::AppId::Triage);
                                s.scroll_app_to_top(desktop::AppId::Triage);
                                s.notify();
                            }
                            let _ = raise_builtin_window(&mut ui, desktop::AppId::Triage);
                        } else {
                            let mut s = shared.borrow_mut();
                            s.desktop.close(desktop::AppId::Triage);
                            s.notify();
                        }
                    }
                    UiAction::RefreshTriage => {
                        triage_look::start();
                        shared.borrow_mut().notify();
                    }
                    UiAction::CheckMemory => {
                        memory_check::again();
                        shared.borrow_mut().notify();
                    }
                    UiAction::RefreshStorage => disk_look::start(),
                    UiAction::RefreshDisplays => {
                        let _ = gpu_bridge::request_display_refresh();
                        let outputs = gpu_bridge::display_outputs_snapshot().map(Rc::new);
                        let vdisps = Rc::new(vr_host::virtual_displays_summary());
                        let mut s = shared.borrow_mut();
                        s.display_outputs = outputs;
                        s.virtual_displays = vdisps;
                        s.notify();
                    }
                    UiAction::ApplyDisplayMode {
                        name,
                        enabled,
                        width,
                        height,
                        millihz,
                        layout,
                    } => {
                        let pref = cranos_runtime::system_config::DisplayOutputPref {
                            name: name.clone(),
                            enabled,
                            width,
                            height,
                            millihz,
                            layout,
                        };
                        let save_err = system_config::apply_change(
                            system_config::ConfigChange::SetDisplayMode(pref),
                        )
                        .err();
                        let msg = match gpu_bridge::request_display_mode(
                            &name, enabled, width, height, millihz, layout,
                        ) {
                            Ok(()) => format_apply_display_toast(
                                &name,
                                enabled,
                                width,
                                height,
                                millihz,
                                layout.label(),
                                save_err.as_deref(),
                            ),
                            Err(e) => e,
                        };
                        let mut s = shared.borrow_mut();
                        s.desktop.show_toast(msg, cpu::now_nanos());
                        s.notify();
                    }
                    UiAction::OpenAppInstaller => {
                        {
                            let mut s = shared.borrow_mut();
                            s.desktop.launcher = None;
                            s.desktop.open_or_focus(desktop::AppId::Triage);
                            s.system_tab = system_ui::SystemTab::Installer;
                            s.desktop.active_input = desktop::InputTarget::InstallerQuery;
                            s.notify();
                        }
                        let _ = raise_builtin_window(&mut ui, desktop::AppId::Triage);
                    }
                    UiAction::InstallerSearch => {
                        let q = shared.borrow().installer_query.clone();
                        net_tasks.start_installer_search(&shared, &q);
                    }
                    UiAction::InstallerSelect(name, src) => {
                        app_installer::select_package(&name, src);
                        shared.borrow_mut().notify();
                    }
                    UiAction::InstallerToggleOption(opt) => {
                        app_installer::toggle_option(opt);
                        shared.borrow_mut().notify();
                    }
                    UiAction::InstallerSetTargetContainer(target) => {
                        app_installer::set_target_container(target);
                        shared.borrow_mut().notify();
                    }
                    UiAction::InstallerInstall { confirmed } => {
                        let msg = app_installer::install_selected(confirmed);
                        let mut s = shared.borrow_mut();
                        if let Some(msg) = msg {
                            s.desktop.show_toast(
                                cranos_runtime::user_message::install_notice(&msg),
                                cpu::now_nanos(),
                            );
                        }
                        s.notify();
                    }
                    UiAction::InstallerCancel(job_id) => {
                        let msg = match app_installer::cancel_install(job_id) {
                            Ok(m) | Err(m) => m,
                        };
                        let mut s = shared.borrow_mut();
                        s.desktop.show_toast(msg, cpu::now_nanos());
                        s.notify();
                    }
                    UiAction::InstallerRescan => {
                        app_installer::rescan_builder();
                        shared.borrow_mut().notify();
                    }
                    UiAction::RefreshVrMenu => {
                        let menu = Rc::new(vr_host::local_menu_snapshot());
                        let mut s = shared.borrow_mut();
                        s.vr_menu = menu;
                        s.notify();
                    }
                    UiAction::VrMenuRequest(req) => {
                        let note = vr_host::apply_local_menu_request(req);
                        let menu = Rc::new(vr_host::local_menu_snapshot());
                        let vdisps = Rc::new(vr_host::virtual_displays_summary());
                        let mut s = shared.borrow_mut();
                        s.vr_menu = menu;
                        s.virtual_displays = vdisps;
                        if let Some(msg) = note {
                            s.desktop.show_toast(msg, cpu::now_nanos());
                        }
                        s.notify();
                    }
                    UiAction::NetworkDhcpRefresh => {
                        let msg = match net::run_dhcp_refresh() {
                            Ok(ok) => ok,
                            Err(err) => {
                                kprintln!("[net] DHCP refresh failed: {err}");
                                cranos_runtime::user_message::network_refresh_failure(err)
                            }
                        };
                        let mut s = shared.borrow_mut();
                        s.wifi.notice =
                            cranos_runtime::wifi::notice::WifiUiNotice::Message(msg.clone());
                        s.desktop.show_toast(msg, cpu::now_nanos());
                        s.notify();
                    }
                    UiAction::WifiScan => {
                        let notice = match wifi::request_scan() {
                            Ok(()) => cranos_runtime::wifi::notice::WifiUiNotice::Scanning,
                            Err(err) => cranos_runtime::wifi::notice::WifiUiNotice::Message(join2(
                                "Wi-Fi scan failed: ",
                                &err,
                            )),
                        };
                        let mut s = shared.borrow_mut();
                        s.wifi.notice = notice;
                        s.notify();
                    }
                    UiAction::WifiConnect => {
                        let (ssid, mut pass, open, save, auto_connect) = {
                            let mut s = shared.borrow_mut();
                            let pass = s.wifi.take_passphrase();
                            if matches!(
                                s.desktop.active_input,
                                desktop::InputTarget::WifiSsid
                                    | desktop::InputTarget::WifiPassphrase
                            ) {
                                s.desktop.active_input = desktop::InputTarget::None;
                            }
                            (
                                // Preserve exact IEEE 802.11 SSID (spaces may be significant).
                                s.wifi.ssid_input.clone(),
                                pass,
                                s.wifi.open_network,
                                s.wifi.save_profile,
                                s.wifi.auto_connect,
                            )
                        };
                        let res = if open {
                            wifi::connect_open(&ssid, save, auto_connect)
                        } else {
                            wifi::connect_wpa2(&ssid, &pass, save, auto_connect)
                        };
                        unsafe {
                            for b in pass.as_bytes_mut() {
                                core::ptr::write_volatile(b, 0);
                            }
                        }
                        drop(pass);
                        let (notice, toast) = match res {
                            Ok(()) => {
                                let toast = join3("Connecting to '", &ssid, "'...");
                                (
                                    cranos_runtime::wifi::notice::WifiUiNotice::Connecting {
                                        target_ssid: ssid,
                                    },
                                    toast,
                                )
                            }
                            Err(err) => {
                                let msg = join2("Wi-Fi connect failed: ", &err);
                                (
                                    cranos_runtime::wifi::notice::WifiUiNotice::Message(
                                        msg.clone(),
                                    ),
                                    msg,
                                )
                            }
                        };
                        let mut s = shared.borrow_mut();
                        s.wifi.notice = notice;
                        let live = wifi::status_info();
                        let _ = s.wifi.notice.reconcile(live.as_live_status());
                        s.desktop.show_toast(toast, cpu::now_nanos());
                        s.notify();
                    }
                    UiAction::WifiConnectSaved(ssid) => {
                        let (notice, toast) = match wifi::connect_saved(&ssid) {
                            Ok(()) => {
                                let toast = join3("Connecting to saved profile '", &ssid, "'...");
                                (
                                    cranos_runtime::wifi::notice::WifiUiNotice::Connecting {
                                        target_ssid: ssid,
                                    },
                                    toast,
                                )
                            }
                            Err(err) => {
                                let msg = join2("Wi-Fi connect failed: ", &err);
                                (
                                    cranos_runtime::wifi::notice::WifiUiNotice::Message(
                                        msg.clone(),
                                    ),
                                    msg,
                                )
                            }
                        };
                        let mut s = shared.borrow_mut();
                        s.wifi.clear_passphrase();
                        s.wifi.notice = notice;
                        let live = wifi::status_info();
                        let _ = s.wifi.notice.reconcile(live.as_live_status());
                        s.desktop.show_toast(toast, cpu::now_nanos());
                        s.notify();
                    }
                    UiAction::WifiDisconnect => {
                        let msg = match wifi::disconnect() {
                            Ok(()) => String::from("Wi-Fi disconnected"),
                            Err(err) => join2("Wi-Fi disconnect failed: ", &err),
                        };
                        let mut s = shared.borrow_mut();
                        s.wifi.clear_passphrase();
                        s.wifi.notice =
                            cranos_runtime::wifi::notice::WifiUiNotice::Message(msg.clone());
                        s.desktop.show_toast(msg, cpu::now_nanos());
                        s.notify();
                    }
                    UiAction::WifiForget(ssid) => {
                        let msg = match wifi::forget_profile(&ssid) {
                            Ok(true) => join3("Removed saved Wi-Fi profile '", &ssid, "'"),
                            Ok(false) => join3("Saved profile '", &ssid, "' not found"),
                            Err(err) => join2("Forget failed: ", &err),
                        };
                        let mut s = shared.borrow_mut();
                        s.wifi.notice =
                            cranos_runtime::wifi::notice::WifiUiNotice::Message(msg.clone());
                        s.desktop.show_toast(msg, cpu::now_nanos());
                        s.notify();
                    }
                    UiAction::UpdateConfig(change) => {
                        shared.borrow_mut().desktop.dock_pull = None;
                        match system_config::apply_change(change) {
                            Ok(_) => {
                                app_registry::refresh();
                                // The control shows the new value. Only a failure needs a message.
                                shared.borrow_mut().notify();
                            }
                            Err(err) => {
                                let mut s = shared.borrow_mut();
                                s.desktop.show_toast(
                                    join2("The setting was not saved: ", &err),
                                    cpu::now_nanos(),
                                );
                                s.notify();
                            }
                        }
                    }
                    UiAction::StartStorageService => match tools::start_storage_service_vm() {
                        Ok(()) => {
                            let mut s = shared.borrow_mut();
                            s.desktop.show_toast(
                                String::from("The storage service starts"),
                                cpu::now_nanos(),
                            );
                            s.notify();
                        }
                        Err(err) => {
                            let mut s = shared.borrow_mut();
                            s.desktop.show_toast(
                                join2("The storage service did not start: ", &err),
                                cpu::now_nanos(),
                            );
                            s.notify();
                        }
                    },
                    UiAction::StopStorageService => {
                        let mut s = shared.borrow_mut();
                        if let Some(result) = storage_bridge::start_ui_eject() {
                            s.desktop
                                .show_toast(storage_bridge::eject_toast(result), cpu::now_nanos());
                        }
                        s.notify();
                    }
                    UiAction::AllowWritesWithFaultedDisk => {
                        let msg = match storage_bridge::allow_writes_with_faulted_disk() {
                            Ok(true) => String::from(
                                "Healthy disks are reopening for writing; the faulted disk stays read-only.",
                            ),
                            Ok(false) => {
                                String::from("Healthy disks are already open for writing.")
                            }
                            Err(err) => err,
                        };
                        let mut s = shared.borrow_mut();
                        s.desktop.show_toast(msg, cpu::now_nanos());
                        s.notify();
                    }
                    UiAction::OpenContainerEditor(idx_opt) => {
                        disk_look::start();
                        let draft = idx_opt.and_then(|idx| {
                            live_window::catalog()
                                .get(idx)
                                .map(|e| ui::ContainerEditorDraft::from_entry(idx, e))
                        });
                        let mut s = shared.borrow_mut();
                        s.system_tab = system_ui::SystemTab::Storage;
                        s.container_editor = draft;
                        s.desktop.open_or_focus(desktop::AppId::Triage);
                        s.notify();
                        drop(s);
                        let _ = raise_builtin_window(&mut ui, desktop::AppId::Triage);
                    }
                    UiAction::StartAddContainer {
                        image,
                        program,
                        has_venus,
                        has_audio,
                        has_vfs_ro,
                    } => {
                        let mut s = shared.borrow_mut();
                        s.container_editor = Some(ui::ContainerEditorDraft::new_discovered(
                            image, program, has_venus, has_audio, has_vfs_ro,
                        ));
                        s.desktop.active_input = desktop::InputTarget::ContainerLabel;
                        s.notify();
                    }
                    UiAction::SaveContainerDraft => {
                        let prepared = {
                            let s = shared.borrow();
                            s.container_editor.as_ref().map(|draft| {
                                (draft.index, draft.into_entry().map_err(String::from))
                            })
                        };
                        if let Some((index, res)) = prepared {
                            let res = res.and_then(|entry| {
                                system_config::upsert_container_entry(index, entry)
                            });
                            match res {
                                Ok(()) => {
                                    disk_look::start();
                                    let mut s = shared.borrow_mut();
                                    let saved = s.container_editor.take();
                                    if s.desktop.active_input
                                        == desktop::InputTarget::ContainerLabel
                                    {
                                        s.desktop.active_input = desktop::InputTarget::None;
                                    }
                                    let label = saved.as_ref().map_or("", |d| d.label.as_str());
                                    s.desktop.show_toast(
                                        join2("Saved the container ", label),
                                        cpu::now_nanos(),
                                    );
                                    s.notify();
                                }
                                Err(err) => {
                                    let mut s = shared.borrow_mut();
                                    s.desktop.show_toast(
                                        join2("The container was not saved: ", &err),
                                        cpu::now_nanos(),
                                    );
                                    s.notify();
                                }
                            }
                        }
                    }
                    UiAction::RemoveContainer(idx) => {
                        match system_config::remove_container_entry(idx) {
                            Ok(()) => {
                                disk_look::start();
                                let mut s = shared.borrow_mut();
                                s.container_editor = None;
                                if s.desktop.active_input == desktop::InputTarget::ContainerLabel {
                                    s.desktop.active_input = desktop::InputTarget::None;
                                }
                                s.desktop.show_toast(
                                    String::from("Removed the container"),
                                    cpu::now_nanos(),
                                );
                                s.notify();
                            }
                            Err(err) => {
                                let mut s = shared.borrow_mut();
                                s.desktop.show_toast(
                                    join2("The container was not removed: ", &err),
                                    cpu::now_nanos(),
                                );
                                s.notify();
                            }
                        }
                    }
                    UiAction::CancelContainerEditor => {
                        let mut s = shared.borrow_mut();
                        s.container_editor = None;
                        if s.desktop.active_input == desktop::InputTarget::ContainerLabel {
                            s.desktop.active_input = desktop::InputTarget::None;
                        }
                        s.notify();
                    }
                    UiAction::DiagnoseTriageWithLlm => {
                        if !session.as_ref().is_some_and(LlmSession::is_busy) && session.is_some() {
                            let report = {
                                let mut s = shared.borrow_mut();
                                s.desktop.open_or_focus(desktop::AppId::Chat);
                                s.notify();
                                if s.triage_report.is_empty() {
                                    None
                                } else {
                                    Some(s.triage_report.clone())
                                }
                            };
                            let _ = raise_builtin_window(&mut ui, desktop::AppId::Chat);
                            if let Some(report) = report {
                                start_triage_llm_diagnosis(&shared, &mut session, &report);
                            } else {
                                triage_look::start_for_llm();
                            }
                        }
                    }
                    UiAction::OpenApplication(handle) => {
                        let opened = match applications::open(handle) {
                            Ok(()) => {
                                let mut s = shared.borrow_mut();
                                s.desktop.close_popovers();
                                s.notify();
                                true
                            }
                            Err(message) => {
                                let mut s = shared.borrow_mut();
                                s.desktop.close_popovers();
                                s.desktop.show_toast(message, cpu::now_nanos());
                                s.notify();
                                false
                            }
                        };
                        if opened && let Some(state) = applications::window_state(handle) {
                            let _ = ui.raise_window_by_state(state);
                        }
                    }
                    UiAction::FocusV2Window(host_id) => {
                        {
                            let mut s = shared.borrow_mut();
                            s.desktop.close_popovers();
                            s.notify();
                        }
                        if let Some(eff) = live_window::activate_v2_dock_task(host_id) {
                            if eff != host_id
                                && let Some(owner_state) = live_window::v2_window_state(host_id)
                            {
                                let _ = ui.raise_window_by_state(owner_state);
                            }
                            if let Some((_, state)) = live_window::take_v2_pending_raise() {
                                let _ = ui.raise_window_by_state(state);
                            } else if let Some(state) = live_window::v2_window_state(eff) {
                                let _ = ui.raise_window_by_state(state);
                            }
                        }
                    }
                    UiAction::WinOpen(id) => {
                        refresh_app_open_state(&shared, id);
                        open_builtin_window(&mut ui, &shared, id);
                    }
                    UiAction::OpenSetting(tag) => system_ui::open_choice_of(&shared, tag),
                    UiAction::ShowContainers { dock } => {
                        let id = desktop::AppId::Guest;
                        let top = ui
                            .top_normal_window()
                            .is_some_and(|(title, state)| is_builtin_window(id, title, state));
                        if live_window::shows_guest()
                            || !(dock && top && shared.borrow().desktop.is_focused(id))
                        {
                            open_containers(&mut ui, &shared);
                        } else {
                            shared.borrow_mut().actions.push(UiAction::WinMinimize(id));
                        }
                    }
                    UiAction::WinDockClick(id) => {
                        refresh_app_open_state(&shared, id);
                        let top_builtin = ui
                            .top_normal_window()
                            .is_some_and(|(title, state)| is_builtin_window(id, title, state));
                        if shared.borrow().desktop.is_focused(id) && top_builtin {
                            let mut s = shared.borrow_mut();
                            s.desktop.minimize(id);
                            s.desktop.close_popovers();
                            s.notify();
                        } else {
                            open_builtin_window(&mut ui, &shared, id);
                        }
                    }
                    UiAction::StartGuest(entry, temporary) => {
                        if entry
                            .is_some_and(|app| live_window::open_after_close(app, temporary, None))
                        {
                            continue;
                        }
                        if let cranos_runtime::app_model::FocusRunningSession::MatchingMode {
                            saved,
                        } = cranos_runtime::app_model::focus_rule_for_launch(
                            cranos_runtime::app_model::LaunchTrigger::ExplicitGuestStart,
                            temporary,
                        ) && let Some(idx) = entry
                            && focus_running_program(&mut ui, &shared, idx, saved)
                        {
                            continue;
                        }
                        if let Some(text) =
                            tools::start_error(entry, &tools::start_guest(entry, temporary))
                        {
                            let mut s = shared.borrow_mut();
                            s.desktop.show_toast(text, cpu::now_nanos());
                            s.notify();
                        } else {
                            let mut s = shared.borrow_mut();
                            s.desktop.launcher = None;
                            s.desktop.open_or_focus(desktop::AppId::Guest);
                            s.notify();
                        }
                    }
                    UiAction::OpenOrResumeContainer(idx) => {
                        let catalog = live_window::catalog();
                        let temporary = catalog
                            .get(idx)
                            .is_some_and(system_config::default_temporary);
                        if live_window::open_after_close(idx, temporary, None) {
                            continue;
                        }
                        if let cranos_runtime::app_model::FocusRunningSession::MatchingMode {
                            saved,
                        } = cranos_runtime::app_model::focus_rule_for_launch(
                            cranos_runtime::app_model::LaunchTrigger::ContainerIcon,
                            temporary,
                        ) && focus_running_program(&mut ui, &shared, idx, saved)
                        {
                            continue;
                        }
                        let answer = tools::start_guest(Some(idx), temporary);
                        if let Some(text) = tools::start_error(Some(idx), &answer) {
                            let mut s = shared.borrow_mut();
                            s.desktop.show_toast(text, cpu::now_nanos());
                            s.notify();
                        } else {
                            open_builtin_window(&mut ui, &shared, desktop::AppId::Guest);
                        }
                    }
                    UiAction::SelectGuest(from, to) => {
                        if live_window::select(from, to) {
                            shared.borrow_mut().notify();
                        }
                    }
                    action @ (UiAction::CloseGuest(surface) | UiAction::QuitGuest(surface)) => {
                        let quits = matches!(action, UiAction::QuitGuest(_));
                        #[cfg(feature = "wgpu-custom")]
                        crate::wgpu_custom::revoke_surface_shaders(surface);
                        live_window::close_and_show_next(
                            surface,
                            if quits {
                                live_window::quit
                            } else {
                                live_window::close
                            },
                        );
                        shared.borrow_mut().notify();
                    }
                    UiAction::ShowGuest {
                        binding,
                        launch,
                        dock,
                    } => {
                        let hides = live_window::common_guests().iter().any(|guest| {
                            guest.binding == binding
                                && guest.launch == launch
                                && guest.shown
                                && guest.hides
                        });
                        let next = if dock && hides {
                            live_window::use_guest(binding);
                            UiAction::WinDockClick(desktop::AppId::Guest)
                        } else if live_window::show_program(binding, launch.as_slice()) {
                            UiAction::WinOpen(desktop::AppId::Guest)
                        } else {
                            continue;
                        };
                        let mut s = shared.borrow_mut();
                        s.actions.push(next);
                        s.notify();
                    }
                    UiAction::EndKeptCard(program) => kept_cards::close(&program),
                    UiAction::QuitProgram(window) => live_window::quit_programs(&[window]),
                    UiAction::CloseV2Window(window) => live_window::close_v2_window(window),
                    UiAction::RelaunchGuest(surface, app) => session_end::relaunch(surface, app),
                    UiAction::WinClose(id) => {
                        let mut s = shared.borrow_mut();
                        s.desktop.close(id);
                        s.notify();
                    }
                    UiAction::WinMinimize(id) => {
                        let mut s = shared.borrow_mut();
                        s.desktop.minimize(id);
                        s.notify();
                    }
                    UiAction::WinMaximize(id) => {
                        {
                            let mut s = shared.borrow_mut();
                            s.desktop.toggle_maximize(id);
                            s.notify();
                        }
                        let _ = raise_builtin_window(&mut ui, id);
                    }
                    UiAction::MinimizeV2Window(host_id) => {
                        live_window::minimize_v2_windows(Some(host_id));
                        shared.borrow_mut().notify();
                    }
                    UiAction::ZoomV2Window(host_id) => {
                        let mut s = shared.borrow_mut();
                        live_window::toggle_v2_window_maximize(
                            host_id,
                            s.desktop.workspace_w(),
                            s.desktop.workspace_h(),
                        );
                        s.notify();
                    }
                    UiAction::WinMinimizeAll => {
                        live_window::minimize_v2_windows(None);
                        let mut s = shared.borrow_mut();
                        s.desktop.minimize_all();
                        s.notify();
                    }
                    UiAction::SwitchWorkspace(ws) => {
                        let mut s = shared.borrow_mut();
                        s.desktop.switch_workspace(ws);
                        s.notify();
                    }
                    UiAction::ToggleLayout => {
                        let mut s = shared.borrow_mut();
                        s.desktop.toggle_layout();
                        s.notify();
                    }
                    UiAction::KiwixHistoryBack => {
                        let prev = shared.borrow_mut().kiwix.history.pop();
                        if let Some((arch, path, _)) = prev {
                            tools_look::kiwix_open(&shared, arch, path, 0, true);
                        }
                    }
                    UiAction::KiwixRescan => {
                        defer_zims = false;
                        tools_look::kiwix_discover(&shared, true);
                    }
                    UiAction::KiwixSearch => {
                        let (q, arch, mode) = {
                            let s = shared.borrow();
                            (
                                s.kiwix.query.clone(),
                                s.kiwix.selected_archive.clone(),
                                s.kiwix.mode.clone(),
                            )
                        };
                        if !q.trim().is_empty() {
                            tools_look::kiwix_search(&shared, q, arch, mode);
                        }
                    }
                    UiAction::KiwixOpen {
                        archive,
                        path,
                        offset,
                    } => {
                        tools_look::kiwix_open(&shared, archive, path, offset, false);
                    }
                    UiAction::FilesNavigate(path) => files_ui::navigate(&shared, path),
                    UiAction::FilesToggleHidden => {
                        let mut s = shared.borrow_mut();
                        s.files.show_hidden = !s.files.show_hidden;
                        s.scroll_app_to_top(desktop::AppId::Files);
                        s.notify();
                    }
                    UiAction::FilesStep(step) => {
                        files_ui::step(&ui::UiHandle(Rc::clone(&shared)), step)
                    }
                    UiAction::FilesSelect(path) => files_ui::select(&path, &shared),
                    UiAction::FilesOpen(path) => {
                        if let Err(e) = intents::dispatch_open(&path, None, None, &shared) {
                            let mut s = shared.borrow_mut();
                            write_join2_into(&mut s.files.status, "Open error: ", &e);
                            s.desktop
                                .show_toast(join2("The file did not open: ", &e), cpu::now_nanos());
                            s.notify();
                        }
                    }
                    UiAction::StopFileChanges { guest, grant } => {
                        vfs_ro::stop_changes(guest, grant);
                        shared.borrow_mut().notify();
                    }
                    UiAction::OpenLink { question, allow } => {
                        links::open(&shared, &question, allow)
                    }
                    UiAction::OldMemory { question, answer } => {
                        old_memory::answer(&shared, question, answer)
                    }
                    UiAction::FilesOpenWith { path, target } => {
                        if let Err(e) = intents::dispatch_open(&path, None, Some(target), &shared) {
                            let mut s = shared.borrow_mut();
                            write_join2_into(&mut s.files.status, "Open With error: ", &e);
                            s.desktop
                                .show_toast(join2("The file did not open: ", &e), cpu::now_nanos());
                            s.notify();
                        }
                    }
                    UiAction::FilesSetDefault {
                        media,
                        verb,
                        target,
                    } => match system_config::apply_change(system_config::ConfigChange::SetIntent {
                        media,
                        verb,
                        target,
                    }) {
                        Ok(_) => {
                            let mut s = shared.borrow_mut();
                            if !s.files.selected_path.is_empty() {
                                let res =
                                    intents::resolve_for_path(&s.files.selected_path, Some(verb));
                                s.files.intent_resolution = Some(res);
                            }
                            write_saved_default_status_into(
                                &mut s.files.status,
                                media.mime(),
                                verb.as_str(),
                            );
                            s.notify();
                        }
                        Err(e) => {
                            let mut s = shared.borrow_mut();
                            write_join2_into(&mut s.files.status, "Save default failed: ", &e);
                            s.notify();
                        }
                    },
                    UiAction::FilesClearDefault { media, verb } => {
                        match system_config::apply_change(
                            system_config::ConfigChange::ClearIntent { media, verb },
                        ) {
                            Ok(_) => {
                                let mut s = shared.borrow_mut();
                                if !s.files.selected_path.is_empty() {
                                    let res = intents::resolve_for_path(
                                        &s.files.selected_path,
                                        Some(verb),
                                    );
                                    s.files.intent_resolution = Some(res);
                                }
                                write_join2_into(
                                    &mut s.files.status,
                                    "Reset default for ",
                                    media.mime(),
                                );
                                s.notify();
                            }
                            Err(e) => {
                                let mut s = shared.borrow_mut();
                                write_join2_into(&mut s.files.status, "Reset default failed: ", &e);
                                s.notify();
                            }
                        }
                    }
                    UiAction::FilesBuildIndex(path) => {
                        tools_look::start_search_index(&shared, path);
                    }
                    UiAction::FilesQuery => {
                        let (q, m) = {
                            let s = shared.borrow();
                            (s.files.search_query.clone(), s.files.search_mode.clone())
                        };
                        if q.trim().is_empty() {
                            let mut s = shared.borrow_mut();
                            s.files.search = None;
                            s.notify();
                        } else if tools_look::is_search_indexing() {
                            tools_look::queue_search_query();
                            let mut s = shared.borrow_mut();
                            s.files.reading = true;
                            s.notify();
                        } else if search_index::stats().is_none() {
                            let mut s = shared.borrow_mut();
                            s.files.search = Some(files_ui::FilesSearch::NoIndex);
                            s.files.reading = false;
                            s.notify();
                        } else {
                            match search_index::query(&q, &m, 20) {
                                Ok((hits, us)) => {
                                    let mut s = shared.borrow_mut();
                                    write_u64_wrapped_into(
                                        &mut s.files.status,
                                        "Searched in ",
                                        us,
                                        " us",
                                    );
                                    s.files.search = Some(files_ui::FilesSearch::Hits(hits.into()));
                                    s.files.reading = false;
                                    s.notify();
                                }
                                Err(e) => {
                                    let mut s = shared.borrow_mut();
                                    write_join2_into(&mut s.files.status, "Search error: ", &e);
                                    s.notify();
                                }
                            }
                        }
                    }
                    UiAction::EditorNew => {
                        let mut s = shared.borrow_mut();
                        let is_asm = s.editor.is_asm;
                        s.open_in_editor(
                            if is_asm {
                                "untitled.asm"
                            } else {
                                "untitled.cs"
                            },
                            if is_asm {
                                "mov rax, 42\nret"
                            } else {
                                "return 42;"
                            },
                            is_asm,
                        );
                        work_state::editor_open_unsaved();
                        s.editor.ram_files = cranscript::ram_list();
                        s.desktop.open_or_focus(desktop::AppId::Editor);
                        s.notify();
                        drop(s);
                        let _ = raise_builtin_window(&mut ui, desktop::AppId::Editor);
                    }
                    UiAction::EditorOpen(path) => {
                        if let Some(src) = cranscript::ram_read(&path) {
                            let is_asm = path.ends_with(".asm") || path.ends_with(".s");
                            {
                                let mut s = shared.borrow_mut();
                                s.open_in_editor(&path, &src, is_asm);
                                s.editor.dirty = false;
                                // `/ram` files are volatile RAM-only copies lost on restart.
                                work_state::editor_open_ram();
                                s.editor.ram_files = cranscript::ram_list();
                                s.desktop.open_or_focus(desktop::AppId::Editor);
                                s.notify();
                            }
                            let _ = raise_builtin_window(&mut ui, desktop::AppId::Editor);
                        }
                    }
                    UiAction::EditorSave => {
                        let (raw_name, src) = {
                            let s = shared.borrow();
                            (s.editor.filename.clone(), s.editor.source.clone())
                        };
                        let save_token = work_state::editor_begin_save();
                        let target = format_ram_target(raw_name.trim().trim_start_matches("/ram/"));
                        match cranscript::ram_hot_reload(&target, &src) {
                            Ok(n) => {
                                work_state::editor_finish_save(
                                    save_token,
                                    cranos_runtime::work_state::SaveOutcome::Volatile,
                                );
                                let mut s = shared.borrow_mut();
                                s.editor.dirty = false;
                                s.editor.ram_files = cranscript::ram_list();
                                s.editor.output_ok = true;
                                s.editor.last_error.clear();
                                if s.editor.status.capacity() < 24 {
                                    s.editor.status.reserve(24);
                                }
                                s.editor.status.clear();
                                s.editor.status.push_str("Saved, ");
                                cranos_shell::files::bytes_text_into(
                                    n as u64,
                                    &mut s.editor.status,
                                );
                                s.desktop
                                    .show_toast(format_saved_ram_toast(&target), cpu::now_nanos());
                                s.notify();
                            }
                            Err(e) => {
                                work_state::editor_finish_save(
                                    save_token,
                                    cranos_runtime::work_state::SaveOutcome::Failed,
                                );
                                let mut s = shared.borrow_mut();
                                write_join2_into(
                                    &mut s.editor.output,
                                    "The text has an error, so the saved file did not change:\n",
                                    &e,
                                );
                                s.editor.last_error = e;
                                set_str_in_place(&mut s.editor.status, "Not saved");
                                s.editor.output_ok = false;
                                s.notify();
                            }
                        }
                    }
                    UiAction::EditorRun => {
                        let (src, is_asm) = {
                            let s = shared.borrow();
                            (s.editor.source.clone(), s.editor.is_asm)
                        };
                        if is_asm {
                            let joined = sandbox::clean_asm_source(&src);
                            match sandbox::exec_x86_ring3(&joined, 0, 0, 0, 0, 250) {
                                Ok(ok) => {
                                    let mut s = shared.borrow_mut();
                                    write_asm_output_into(
                                        &mut s.editor.output,
                                        ok.rax,
                                        ok.scratch_nonzero_qwords.first().copied(),
                                        ok.code_bytes,
                                        ok.elapsed_ns,
                                    );
                                    s.editor.output_ok = true;
                                    s.editor.last_error.clear();
                                    write_u64_wrapped_into(
                                        &mut s.editor.status,
                                        "Finished in ",
                                        ok.elapsed_ns,
                                        " ns",
                                    );
                                    s.notify();
                                }
                                Err(e) => {
                                    let mut s = shared.borrow_mut();
                                    let ed = &mut s.editor;
                                    let view = match &e {
                                        sandbox::SandboxError::NotReady(msg) => {
                                            SandboxErrorView::NotReady(msg)
                                        }
                                        sandbox::SandboxError::Assemble(msg) => {
                                            SandboxErrorView::Assemble(msg)
                                        }
                                        sandbox::SandboxError::Fault(f) => {
                                            SandboxErrorView::Fault(SandboxFaultView {
                                                fault: FaultInfoView {
                                                    vector: f.fault.vector,
                                                    error_code: f.fault.error_code,
                                                    rip: f.fault.rip,
                                                    cr2: f.fault.cr2,
                                                    rsp: f.fault.rsp,
                                                    rax: f.fault.rax,
                                                    rbx: f.fault.rbx,
                                                    rcx: f.fault.rcx,
                                                    rdx: f.fault.rdx,
                                                    rsi: f.fault.rsi,
                                                    rdi: f.fault.rdi,
                                                },
                                                elapsed_ns: f.elapsed_ns,
                                                code_bytes: f.code_bytes,
                                                code_offset: f.code_offset,
                                                faulting_bytes_hex: &f.faulting_bytes_hex,
                                                pf_reason: &f.pf_reason,
                                                patch_hint: &f.patch_hint,
                                            })
                                        }
                                    };
                                    write_sandbox_error_debug_into(&mut ed.output, view);
                                    ed.last_error.clear();
                                    ed.last_error.push_str(&ed.output);
                                    ed.output_ok = false;
                                    set_str_in_place(&mut ed.status, "Stopped with an error");
                                    s.notify();
                                }
                            }
                        } else {
                            match cranscript::run_script(&src, None) {
                                Ok(r) => {
                                    let mut s = shared.borrow_mut();
                                    write_script_output_into(
                                        &mut s.editor.output,
                                        &r.output,
                                        &r.return_val,
                                        r.elapsed_us,
                                    );
                                    s.editor.output_ok = true;
                                    s.editor.last_error.clear();
                                    write_u64_wrapped_into(
                                        &mut s.editor.status,
                                        "Finished in ",
                                        r.elapsed_us,
                                        " us",
                                    );
                                    s.notify();
                                    if r.drew_canvas {
                                        need_full_repaint = true;
                                        hold_static_canvas = !r.interactive_canvas;
                                    }
                                }
                                Err(e) => {
                                    let mut s = shared.borrow_mut();
                                    set_str_in_place(&mut s.editor.output, &e.message);
                                    s.editor.last_error = e.message;
                                    s.editor.output_ok = false;
                                    set_str_in_place(&mut s.editor.status, "Stopped with an error");
                                    s.notify();
                                }
                            }
                        }
                    }
                    UiAction::EditorAskAi(fix_mode) => {
                        if session.as_ref().is_some_and(|s| !s.is_busy()) {
                            let (fname, src, is_asm, err, max_tok) = {
                                let s = shared.borrow();
                                (
                                    s.editor.filename.clone(),
                                    s.editor.source.clone(),
                                    s.editor.is_asm,
                                    s.editor.last_error.clone(),
                                    s.max_gen_tokens,
                                )
                            };
                            let lang = if is_asm { "asm" } else { "cranscript" };
                            let prompt =
                                format_editor_ai_prompt(fix_mode, &fname, lang, &src, &err);
                            shared
                                .borrow_mut()
                                .desktop
                                .open_or_focus(desktop::AppId::Chat);
                            let _ = raise_builtin_window(&mut ui, desktop::AppId::Chat);
                            start_prompt(&shared, &mut session, prompt, false, false, max_tok);
                        }
                    }
                    UiAction::OpenSnippetInEditor { name, code, is_asm } => {
                        {
                            let mut s = shared.borrow_mut();
                            let is_template =
                                desktop::EDITOR_TEMPLATES
                                    .iter()
                                    .any(|&(tname, tasm, tsrc)| {
                                        tname == name && tasm == is_asm && tsrc == code
                                    });
                            s.open_in_editor(&name, &code, is_asm);
                            if is_template {
                                work_state::editor_open_clean();
                            } else {
                                work_state::editor_open_unsaved();
                            }
                            s.editor.ram_files = cranscript::ram_list();
                            s.desktop.open_or_focus(desktop::AppId::Editor);
                            s.desktop.show_toast(
                                join3("Opened ", &name, " in Code Studio"),
                                cpu::now_nanos(),
                            );
                            s.notify();
                        }
                        let _ = raise_builtin_window(&mut ui, desktop::AppId::Editor);
                    }
                    UiAction::RunCodeSnippet { code, is_asm } => {
                        {
                            let mut s = shared.borrow_mut();
                            s.open_in_editor(
                                if is_asm { "snippet.asm" } else { "snippet.cs" },
                                &code,
                                is_asm,
                            );
                            work_state::editor_open_unsaved();
                            s.editor.ram_files = cranscript::ram_list();
                            s.desktop.open_or_focus(desktop::AppId::Editor);
                            s.actions.push(UiAction::EditorRun);
                            s.notify();
                        }
                        let _ = raise_builtin_window(&mut ui, desktop::AppId::Editor);
                    }
                    UiAction::WebGo => {
                        let (q, eng) = {
                            let s = shared.borrow();
                            (s.web.query.clone(), s.web.engine.clone())
                        };
                        let qt = q.trim();
                        if qt.starts_with("http://") || qt.starts_with("https://") {
                            shared
                                .borrow_mut()
                                .actions
                                .push(UiAction::WebFetch(String::from(qt)));
                        } else if !qt.is_empty() {
                            net_tasks.start_web_search(&shared, String::from(qt), eng);
                        }
                    }
                    UiAction::WebFetch(url) => {
                        net_tasks.start_web_fetch(&shared, url);
                    }
                    UiAction::TerminalOverflow => {
                        {
                            let mut s = shared.borrow_mut();
                            s.terminal.push(
                                3,
                                String::from("error: terminal command exceeds 2048-byte limit"),
                            );
                            s.scroll_app_to_end(desktop::AppId::Terminal);
                            s.notify();
                        }
                        kprintln!("[terminal] error: command exceeds 2048-byte limit");
                    }
                    UiAction::TerminalExec(cmd) => {
                        let trimmed = cmd.trim();
                        if trimmed.eq_ignore_ascii_case("clear") {
                            let mut s = shared.borrow_mut();
                            s.terminal.lines.clear();
                            s.notify();
                        } else if !trimmed.is_empty() {
                            {
                                let mut s = shared.borrow_mut();
                                s.terminal.push(1, join2("> ", trimmed));
                            }
                            if let Some((kind, out)) =
                                tools::terminal_command(trimmed, &mut terminal_build)
                            {
                                let mut s = shared.borrow_mut();
                                if !out.is_empty() {
                                    s.terminal.push(kind, out);
                                }
                                s.scroll_app_to_end(desktop::AppId::Terminal);
                                s.notify();
                            } else if desktop::is_async_terminal_command(trimmed) {
                                tools_look::terminal_exec(String::from(trimmed));
                                let mut s = shared.borrow_mut();
                                s.scroll_app_to_end(desktop::AppId::Terminal);
                                s.notify();
                            } else {
                                let (kind, out, drew, inter) = desktop::exec_terminal(trimmed);
                                if drew {
                                    need_full_repaint = true;
                                    hold_static_canvas = !inter;
                                }
                                let mut s = shared.borrow_mut();
                                if !out.is_empty() {
                                    s.terminal.push(kind, out);
                                }
                                s.scroll_app_to_end(desktop::AppId::Terminal);
                                s.notify();
                            }
                        }
                    }
                    UiAction::AskAiAbout { title, excerpt } => {
                        if !session.as_ref().is_some_and(LlmSession::is_busy) && session.is_some() {
                            shared
                                .borrow_mut()
                                .desktop
                                .open_or_focus(desktop::AppId::Chat);
                            let _ = raise_builtin_window(&mut ui, desktop::AppId::Chat);
                            let prompt = join_parts(&[
                                "Summarize the key points from `",
                                &title,
                                "`:\n\n",
                                &excerpt,
                            ]);
                            let max_tok = shared.borrow().max_gen_tokens;
                            start_prompt(&shared, &mut session, prompt, false, false, max_tok);
                        }
                    }
                    UiAction::LaunchAppRecord(app_id) => {
                        let now = cpu::now_nanos();
                        match app_registry::launch_app(&app_id, None, &shared) {
                            Ok(msg) => {
                                let mut s = shared.borrow_mut();
                                s.desktop.close_popovers();
                                s.desktop.show_toast(msg, now);
                                s.notify();
                            }
                            Err(err) => {
                                let mut s = shared.borrow_mut();
                                s.desktop.show_toast(err, now);
                                s.notify();
                            }
                        }
                    }
                    UiAction::RefreshApps(tell) => {
                        if tell {
                            disk_look::find_programs()
                        } else {
                            disk_look::start()
                        }
                    }
                    UiAction::CancelWindowsLaunch(run) => {
                        let msg = if win_agent_host::cancel_launch(run) {
                            "Launch cancelled"
                        } else {
                            "Launch is no longer pending"
                        };
                        let mut s = shared.borrow_mut();
                        s.desktop.show_toast(String::from(msg), cpu::now_nanos());
                        s.notify();
                    }
                    UiAction::DismissWindowsTempDiskWarning(overlay_id) => {
                        if svm_uefi::dismiss_temp_disk_warning(overlay_id) {
                            shared.borrow_mut().notify();
                        }
                    }
                    UiAction::SetWinRecoveryDesktop(open) => {
                        let now = cpu::now_nanos();
                        let msg = match win_agent_host::set_recovery_desktop(open) {
                            Ok(()) => {
                                if open {
                                    String::from("Opened Windows 11 Recovery Desktop")
                                } else {
                                    String::from("Returned to Windows 11 App Windows")
                                }
                            }
                            Err(err) => err,
                        };
                        let mut s = shared.borrow_mut();
                        s.desktop.close_popovers();
                        s.desktop.show_toast(msg, now);
                        s.notify();
                    }
                    UiAction::WarmBaseContainer(image) => {
                        let msg = match tools::warm_base_container(&image) {
                            Ok(m) => m,
                            Err(e) => join2("Warm pool failed: ", &e),
                        };
                        let mut s = shared.borrow_mut();
                        s.desktop.show_toast(msg, cpu::now_nanos());
                        s.notify();
                    }
                    UiAction::TriggerScreenshot => {
                        app_registry::trigger_screenshot(&shared);
                    }
                    UiAction::HotkeyStartRecord(id) => {
                        let mut s = shared.borrow_mut();
                        s.hotkey_recording_id = Some(id);
                        s.notify();
                    }
                    UiAction::HotkeyCancelRecord => {
                        let mut s = shared.borrow_mut();
                        s.hotkey_recording_id = None;
                        s.notify();
                    }
                    UiAction::HotkeyToggleGuest(id) => {
                        if let Some(mut cur) = system_config::effective_hotkeys()
                            .into_iter()
                            .find(|h| h.id == id)
                        {
                            cur.intercept_in_guest = !cur.intercept_in_guest;
                            let _ = system_config::apply_change(
                                system_config::ConfigChange::SetHotkey(cur),
                            );
                            shared.borrow_mut().notify();
                        }
                    }
                    UiAction::HotkeyAddApp(app_id) => {
                        let id = sanitize_hk_app_id(&app_id);
                        let binding = cranos_runtime::hotkeys::HotkeyBinding {
                            id: id.clone(),
                            chord: cranos_runtime::hotkeys::HotkeyChord {
                                mods: cranos_runtime::hotkeys::HotkeyModifiers {
                                    ctrl: true,
                                    alt: true,
                                    shift: false,
                                    meta: false,
                                },
                                key: String::from("f12"),
                            },
                            action: cranos_runtime::hotkeys::HotkeyAction::LaunchApp(app_id),
                            intercept_in_guest: true,
                        };
                        match system_config::apply_change(system_config::ConfigChange::SetHotkey(
                            binding,
                        )) {
                            Ok(_) => {
                                let mut s = shared.borrow_mut();
                                s.hotkey_recording_id = Some(id);
                                s.notify();
                            }
                            Err(err) => {
                                let mut s = shared.borrow_mut();
                                s.desktop.show_toast(err, cpu::now_nanos());
                                s.notify();
                            }
                        }
                    }
                    UiAction::Sleep => {
                        run_sleep_request(&shared, &mut idle, false);
                        input_triggered_render = true;
                    }
                    UiAction::AskEnd(goal) => {
                        let mut s = shared.borrow_mut();
                        s.desktop.close_popovers();
                        s.desktop.end_dialog = Some(goal);
                        s.notify();
                    }
                    UiAction::EndSession(goal) => {
                        let mut s = shared.borrow_mut();
                        s.desktop.close_popovers();
                        if let Err(why) = session_end::request(goal, Origin::Person) {
                            s.desktop.show_toast(why.into(), cpu::now_nanos());
                        }
                        s.notify();
                    }
                    UiAction::CancelEnd(panel) => session_end::cancel(panel),
                    UiAction::ShowWaiting(panel) => session_end::show(panel),
                    UiAction::EndAnyway(panel) => session_end::anyway(panel),
                    UiAction::CloseEnded(panel) => ended_programs::close(panel),
                    UiAction::QuitClosed(name) => session_end::delete_memory(&name),
                    UiAction::OpenAgain(panel) if ended_programs::shows_programs(panel) => {
                        ended_programs::close(panel);
                        open_containers(&mut ui, &shared);
                    }
                    UiAction::OpenAgain(panel) => {
                        if let Err(why) = ended_programs::open_again(panel) {
                            zygote_bridge::set_notice(why);
                        }
                    }
                    // Without a password the page says how to set one.
                    UiAction::LockScreen => {
                        if !lock_screen::lock() {
                            shell_ui::open_settings(&shared, system_ui::SystemTab::LockScreen)();
                        }
                    }
                    UiAction::Password(task) => lock_screen::open(task),
                }
            }

            pass.need_full_repaint = need_full_repaint;
            pass.hold_static_canvas = hold_static_canvas;
        })();
        self.boot_info = boot_info;
        self.max_seq_len = max_seq_len;
        self.load_ctx = load_ctx;
        self.ui_scale = ui_scale;
        self.defer_zims = defer_zims;
        self.gpu_user_unloaded = gpu_user_unloaded;
        self.cursor_x = cursor_x;
        self.cursor_y = cursor_y;
        self.cursor_moved = cursor_moved;
        self.dark = dark;
        pass.input_triggered_render = input_triggered_render;
    }
}
