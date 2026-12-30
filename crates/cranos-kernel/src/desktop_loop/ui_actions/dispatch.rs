use alloc::vec::Vec;

use crate::desktop_llm::apply_tool_completions;
use crate::ui::{ContainerEditorDraft, UiAction};
use crate::{
    app_installer, disk_look, ended_programs, files_ui, kept_cards, links, live_window,
    lock_screen, memory_check, old_memory, opened_files, session_end, system_ui, tools_look,
    triage_look, vfs_ro,
};

use super::super::{DesktopLoop, PassState};

impl DesktopLoop {
    pub(in crate::desktop_loop) fn drain_ui_actions(&mut self, pass: &mut PassState) {
        pass.need_full_repaint = false;
        pass.hold_static_canvas = false;
        apply_tool_completions(
            &self.shared,
            &mut pass.need_full_repaint,
            &mut pass.hold_static_canvas,
            &mut pass.input_triggered_render,
        );
        let pending_actions: Vec<UiAction> = core::mem::take(&mut self.shared.borrow_mut().actions);
        for action in pending_actions {
            pass.input_triggered_render = true;
            match action {
                // Editor, RAM scripts & terminal
                UiAction::RunRamScript(path) => self.run_ram_script(&path, pass),
                UiAction::EditorNew => self.editor_new(),
                UiAction::EditorOpen(path) => self.editor_open(&path),
                UiAction::EditorSave => self.editor_save(),
                UiAction::EditorRun => self.editor_run(pass),
                UiAction::EditorAskAi(fix_mode) => self.editor_ask_ai(fix_mode),
                UiAction::OpenSnippetInEditor { name, code, is_asm } => {
                    self.open_snippet_in_editor(&name, &code, is_asm);
                }
                UiAction::RunCodeSnippet { code, is_asm } => {
                    self.run_code_snippet(&code, is_asm);
                }
                UiAction::TerminalOverflow => self.terminal_overflow(),
                UiAction::TerminalExec(cmd) => self.terminal_exec(&cmd, pass),

                // LLM, models & demo
                UiAction::SendPrompt(text) => self.send_prompt(text),
                UiAction::StopGeneration => self.stop_generation(),
                UiAction::ToggleThinking => self.toggle_thinking(),
                UiAction::ToggleTools => self.toggle_tools(),
                UiAction::CycleLoopCd => self.cycle_loop_cd(),
                UiAction::RunBenchmark => self.run_benchmark(),
                UiAction::ClearChat => self.clear_chat(),
                UiAction::OpenModelChooser => self.open_model_chooser(),
                UiAction::CloseModelChooser => self.close_model_chooser(),
                UiAction::RescanModels => self.active_model_load.start_rescan(),
                #[cfg(feature = "desktop-demo")]
                UiAction::OpenDemo { tab, gpu } => self.open_demo(tab, gpu),
                UiAction::LoadModel(idx) => self.load_model(idx),
                UiAction::UnloadModel => self.unload_model(),
                UiAction::DiagnoseTriageWithLlm => self.diagnose_triage_with_llm(),
                UiAction::AskAiAbout { title, excerpt } => self.ask_ai_about(&title, &excerpt),

                // Clipboard, audio, power, triage, displays, VR, config & Wi-Fi/DHCP
                UiAction::ApproveClipboard(binding, shown) => {
                    self.approve_clipboard(binding, shown);
                }
                UiAction::ToggleContainerClipboardPolicy(binding) => {
                    self.toggle_container_clipboard_policy(binding);
                }
                UiAction::SelectClipboardEntry(generation) => {
                    self.select_clipboard_entry(generation);
                }
                UiAction::DeleteClipboardEntry(generation) => {
                    self.delete_clipboard_entry(generation);
                }
                UiAction::ClearClipboard => self.clear_clipboard(),
                UiAction::SetAudioConfig(audio_cfg) => self.set_audio_config(audio_cfg),
                UiAction::PlayAudioTestChime => self.play_audio_test_chime(),
                UiAction::SetPowerProfile(name) => self.set_power_profile(name),
                UiAction::CyclePowerProfile => self.cycle_power_profile(),
                UiAction::ToggleRing0 => self.toggle_ring0(),
                UiAction::ToggleTriage => self.toggle_triage(),
                UiAction::RefreshTriage => {
                    triage_look::start();
                    self.shared.borrow_mut().notify();
                }
                UiAction::CheckMemory => {
                    memory_check::again();
                    self.shared.borrow_mut().notify();
                }
                UiAction::RefreshStorage => disk_look::start(),
                UiAction::RefreshDisplays => self.refresh_displays(),
                UiAction::ApplyDisplayMode {
                    name,
                    enabled,
                    width,
                    height,
                    millihz,
                    layout,
                } => self.apply_display_mode(cranos_runtime::system_config::DisplayOutputPref {
                    name,
                    enabled,
                    width,
                    height,
                    millihz,
                    layout,
                }),
                UiAction::RefreshVrMenu => self.refresh_vr_menu(),
                UiAction::VrMenuRequest(req) => self.vr_menu_request(req),
                UiAction::NetworkDhcpRefresh => self.network_dhcp_refresh(),
                UiAction::WifiScan => self.wifi_scan(),
                UiAction::WifiConnect => self.wifi_connect(),
                UiAction::WifiConnectSaved(ssid) => self.wifi_connect_saved(ssid),
                UiAction::WifiDisconnect => self.wifi_disconnect(),
                UiAction::WifiForget(ssid) => self.wifi_forget(&ssid),
                UiAction::UpdateConfig(change) => self.update_config(change),

                // Installer, storage service, container editor, app registry & Windows host
                UiAction::OpenAppInstaller => self.open_app_installer(),
                UiAction::InstallerSearch => self.installer_search(),
                UiAction::InstallerSelect(name, src) => {
                    app_installer::select_package(&name, src);
                    self.shared.borrow_mut().notify();
                }
                UiAction::InstallerToggleOption(opt) => {
                    app_installer::toggle_option(opt);
                    self.shared.borrow_mut().notify();
                }
                UiAction::InstallerSetTargetContainer(target) => {
                    app_installer::set_target_container(target);
                    self.shared.borrow_mut().notify();
                }
                UiAction::InstallerInstall { confirmed } => self.installer_install(confirmed),
                UiAction::InstallerCancel(job_id) => self.installer_cancel(job_id),
                UiAction::InstallerRescan => {
                    app_installer::rescan_builder();
                    self.shared.borrow_mut().notify();
                }
                UiAction::StartStorageService => self.start_storage_service(),
                UiAction::StopStorageService => self.stop_storage_service(),
                UiAction::AllowWritesWithFaultedDisk => self.allow_writes_with_faulted_disk(),
                UiAction::OpenContainerEditor(idx_opt) => self.open_container_editor(idx_opt),
                UiAction::StartAddContainer {
                    image,
                    program,
                    has_venus,
                    has_audio,
                    has_vfs_ro,
                } => self.start_add_container(ContainerEditorDraft::new_discovered(
                    image, program, has_venus, has_audio, has_vfs_ro,
                )),
                UiAction::SaveContainerDraft => self.save_container_draft(),
                UiAction::RemoveContainer(idx) => self.remove_container(idx),
                UiAction::CancelContainerEditor => self.cancel_container_editor(),
                UiAction::LaunchAppRecord(app_id) => self.launch_app_record(&app_id),
                UiAction::RefreshApps(tell) => {
                    if tell {
                        disk_look::find_programs();
                    } else {
                        disk_look::start();
                    }
                }
                UiAction::CancelWindowsLaunch(run) => self.cancel_windows_launch(run),
                UiAction::DismissWindowsTempDiskWarning(overlay_id) => {
                    self.dismiss_windows_temp_disk_warning(overlay_id);
                }
                UiAction::SetWinRecoveryDesktop(open) => self.set_win_recovery_desktop(open),
                UiAction::WarmBaseContainer(image) => self.warm_base_container(&image),
                UiAction::TriggerScreenshot => {
                    crate::app_registry::trigger_screenshot(&self.shared)
                }

                // Built-in windows, v2 guest windows, dock & workspaces
                UiAction::OpenApplication(handle) => self.open_application(handle),
                UiAction::FocusV2Window(host_id) => self.focus_v2_window(host_id),
                UiAction::WinOpen(id) => self.win_open(id),
                UiAction::OpenSetting(tag) => system_ui::open_choice_of(&self.shared, tag),
                UiAction::ShowContainers { dock } => self.show_containers(dock),
                UiAction::WinDockClick(id) => self.win_dock_click(id),
                UiAction::StartGuest(entry, temporary) => self.start_guest(entry, temporary),
                UiAction::OpenOrResumeContainer(idx) => self.open_or_resume_container(idx),
                UiAction::SelectGuest(from, to) => {
                    if live_window::select(from, to) {
                        self.shared.borrow_mut().notify();
                    }
                }
                UiAction::CloseGuest(surface) => self.close_or_quit_guest(surface, false),
                UiAction::QuitGuest(surface) => self.close_or_quit_guest(surface, true),
                UiAction::ShowGuest {
                    binding,
                    launch,
                    dock,
                } => self.show_guest(binding, launch, dock),
                UiAction::EndKeptCard(program) => kept_cards::close(&program),
                UiAction::QuitProgram(window) => live_window::quit_programs(&[window]),
                UiAction::CloseV2Window(window) => live_window::close_v2_window(window),
                UiAction::RelaunchGuest(surface, app) => {
                    crate::session_end::relaunch(surface, app);
                }
                UiAction::WinClose(id) => {
                    let mut s = self.shared.borrow_mut();
                    s.desktop.close(id);
                    s.notify();
                }
                UiAction::WinMinimize(id) => {
                    let mut s = self.shared.borrow_mut();
                    s.desktop.minimize(id);
                    s.notify();
                }
                UiAction::WinMaximize(id) => self.win_maximize(id),
                UiAction::MinimizeV2Window(host_id) => {
                    live_window::minimize_v2_windows(Some(host_id));
                    self.shared.borrow_mut().notify();
                }
                UiAction::ZoomV2Window(host_id) => self.zoom_v2_window(host_id),
                UiAction::WinMinimizeAll => self.win_minimize_all(),
                UiAction::SwitchWorkspace(ws) => {
                    let mut s = self.shared.borrow_mut();
                    s.desktop.switch_workspace(ws);
                    s.notify();
                }
                UiAction::ToggleLayout => {
                    let mut s = self.shared.borrow_mut();
                    s.desktop.toggle_layout();
                    s.notify();
                }

                // Kiwix, files, intents, links & web
                UiAction::KiwixHistoryBack => self.kiwix_history_back(),
                UiAction::KiwixRescan => {
                    self.defer_zims = false;
                    tools_look::kiwix_discover(&self.shared, true);
                }
                UiAction::KiwixSearch => self.kiwix_search(),
                UiAction::KiwixOpen {
                    archive,
                    path,
                    offset,
                } => tools_look::kiwix_open(&self.shared, archive, path, offset, false),
                UiAction::FilesNavigate(path) => files_ui::navigate(&self.shared, path),
                UiAction::FilesToggleHidden => self.files_toggle_hidden(),
                UiAction::FilesStep(step) => {
                    files_ui::step(
                        &crate::ui::UiHandle(alloc::rc::Rc::clone(&self.shared)),
                        step,
                    );
                }
                UiAction::FilesSelect(path) => files_ui::select(&path, &self.shared),
                UiAction::FilesOpen(path) => self.files_open(&path),
                UiAction::StopFileChanges { guest, grant } => {
                    vfs_ro::stop_changes(guest, grant);
                    self.shared.borrow_mut().notify();
                }
                UiAction::ForgetFile { program, number } => {
                    opened_files::forget(&program, number);
                    self.shared.borrow_mut().notify();
                }
                UiAction::OpenLink { question, allow } => {
                    links::open(&self.shared, &question, allow);
                }
                UiAction::OldMemory { question, answer } => {
                    old_memory::answer(&self.shared, question, answer);
                }
                UiAction::FilesOpenWith { path, target } => self.files_open_with(&path, target),
                UiAction::FilesSetDefault {
                    media,
                    verb,
                    target,
                } => self.files_set_default(media, verb, target),
                UiAction::FilesClearDefault { media, verb } => {
                    self.files_clear_default(media, verb);
                }
                UiAction::FilesBuildIndex(path) => {
                    tools_look::start_search_index(&self.shared, path);
                }
                UiAction::FilesQuery => self.files_query(),
                UiAction::WebGo => self.web_go(),
                UiAction::WebFetch(url) => self.net_tasks.start_web_fetch(&self.shared, url),

                // Hotkeys, sleep, session end & lock screen
                UiAction::HotkeyStartRecord(id) => self.hotkey_start_record(id),
                UiAction::HotkeyCancelRecord => self.hotkey_cancel_record(),
                UiAction::HotkeyToggleGuest(id) => self.hotkey_toggle_guest(&id),
                UiAction::HotkeyAddApp(app_id) => self.hotkey_add_app(app_id),
                UiAction::Sleep => self.sleep(pass),
                UiAction::AskEnd(goal) => self.ask_end(goal),
                UiAction::EndSession(goal) => self.end_session(goal),
                UiAction::CancelEnd(panel) => session_end::cancel(panel),
                UiAction::ShowWaiting(panel) => session_end::show(panel),
                UiAction::EndAnyway(panel) => session_end::anyway(panel),
                UiAction::CloseEnded(panel) => ended_programs::close(panel),
                UiAction::QuitClosed(name) => session_end::delete_memory(&name),
                UiAction::OpenAgain(panel) => self.open_again(panel),
                UiAction::LockScreen => self.lock_screen(),
                UiAction::Password(task) => lock_screen::open(task),
            }
        }
    }
}
