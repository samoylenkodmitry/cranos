use alloc::rc::Rc;
use alloc::vec::Vec;

use cranos_runtime::kernel_lib_spine_hotpath::{format_triage_llm_prompt, join3};

use crate::cranpose_host::CranposeHost;
use crate::input::KeyCode;
use crate::llm_session::LlmSession;
use crate::ui::UiAction;
use crate::{
    applications, cpu, desktop, desktop_apps, disk_look, gpu_bridge, kprintln, live_window, net,
    session_end, storage_bridge, store_key, svm, svm_uefi, system_config, system_ui, tools,
    triage_look, ui, vm_snapshot_store, vr_host,
};

use crate::desktop_llm::*;

#[derive(PartialEq)]
pub(crate) enum KeyReader {
    Window,
    Cranpose,
    Nobody,
}

pub(crate) fn takes_repeat(s: &ui::UiShared, key: KeyCode) -> bool {
    match key {
        KeyCode::Enter => s.desktop.active_input == desktop::InputTarget::EditorBody,
        KeyCode::Char(' ') => !cranpose_ui::keyboard_focus_visible(),
        _ => true,
    }
}

pub(crate) fn key_reader(ui: &CranposeHost, s: &ui::UiShared, key: KeyCode) -> KeyReader {
    if cranpose_ui::keyboard_focus_visible() {
        return KeyReader::Cranpose;
    }
    let input = s.desktop.active_input;
    let typing = input != desktop::InputTarget::None;
    let presses = matches!(key, KeyCode::Enter | KeyCode::Char(' '));
    if s.desktop.has_popover() {
        return match (presses, typing) {
            (false, _) => KeyReader::Cranpose,
            (true, true) => KeyReader::Window,
            (true, false) => KeyReader::Nobody,
        };
    }
    // Programs of the person draw in this window. They read their own keys.
    if s.desktop.is_focused(desktop::AppId::ComposeApp) {
        return KeyReader::Cranpose;
    }
    let in_front = |id| {
        ui.active_window_state()
            .is_some_and(|state| desktop_apps::is_builtin_window_state(id, state))
    };
    let reads = match key {
        KeyCode::Tab => input == desktop::InputTarget::EditorBody,
        KeyCode::Up | KeyCode::Down if s.desktop.is_focused(desktop::AppId::Files) => true,
        _ => presses || typing,
    };
    if reads && s.desktop.focused().is_some_and(in_front) {
        KeyReader::Window
    } else {
        KeyReader::Cranpose
    }
}

pub(crate) fn is_builtin_window(
    id: desktop::AppId,
    title: &str,
    state: Option<cranpose::WindowState>,
) -> bool {
    if let Some(st) = state {
        if desktop_apps::is_builtin_window_state(id, st) {
            return true;
        }
        if desktop_apps::builtin_window_state(id).is_some()
            || applications::owns_window_state(st)
            || live_window::v2_host_id_for_state(st).is_some()
        {
            return false;
        }
    }
    title == id.title()
}

pub(crate) fn raise_builtin_window(ui: &mut CranposeHost, id: desktop::AppId) -> bool {
    ui.raise_window_matching(|title, state| is_builtin_window(id, title, state))
}

pub(crate) fn open_builtin_window(
    ui: &mut CranposeHost,
    shared: &Rc<core::cell::RefCell<ui::UiShared>>,
    id: desktop::AppId,
) {
    let opened = {
        let mut s = shared.borrow_mut();
        let opened = s.desktop.open_or_focus(id);
        s.notify();
        opened
    };
    if opened {
        let _ = raise_builtin_window(ui, id);
    }
}

pub(crate) fn open_containers(
    ui: &mut CranposeHost,
    shared: &Rc<core::cell::RefCell<ui::UiShared>>,
) {
    live_window::show_containers();
    {
        let mut s = shared.borrow_mut();
        s.desktop.bring_to_front(desktop::AppId::Guest);
        s.notify();
    }
    let _ = raise_builtin_window(ui, desktop::AppId::Guest);
}

pub(crate) fn focus_running_program(
    ui: &mut CranposeHost,
    shared: &Rc<core::cell::RefCell<ui::UiShared>>,
    idx: usize,
    saved: bool,
) -> bool {
    if let Some(window) = live_window::window_of_program_mode(idx, saved) {
        let mut s = shared.borrow_mut();
        s.desktop.launcher = None;
        s.actions.push(UiAction::FocusV2Window(window));
        s.notify();
        return true;
    }
    if let Some(binding) = live_window::running_binding_for_app_mode(idx, saved)
        && live_window::focus_live_surface(binding)
    {
        open_builtin_window(ui, shared, desktop::AppId::Guest);
        return true;
    }
    false
}

pub(crate) fn start_triage_llm_diagnosis(
    shared: &Rc<core::cell::RefCell<ui::UiShared>>,
    session: &mut Option<LlmSession>,
    report: &str,
) {
    if session.as_ref().is_some_and(LlmSession::is_busy) || session.is_none() {
        return;
    }
    let prompt = format_triage_llm_prompt(report);
    let max_tok = shared.borrow().max_gen_tokens;
    start_prompt(shared, session, prompt, true, false, max_tok);
}

pub(crate) fn refresh_app_open_state(
    shared: &Rc<core::cell::RefCell<ui::UiShared>>,
    id: desktop::AppId,
) {
    if id == desktop::AppId::Triage {
        let tab = shared.borrow().system_tab;
        if tab == system_ui::SystemTab::Triage && shared.borrow().triage_report.is_empty() {
            triage_look::start_if_idle();
        }
        disk_look::start();
        let (outputs, vdisps) = if tab == system_ui::SystemTab::Displays {
            (
                Some(gpu_bridge::display_outputs_snapshot().map(Rc::new)),
                Some(Rc::new(vr_host::virtual_displays_summary())),
            )
        } else {
            (None, None)
        };
        let mut s = shared.borrow_mut();
        if let Some(outputs) = outputs {
            s.display_outputs = outputs;
        }
        if let Some(vdisps) = vdisps {
            s.virtual_displays = vdisps;
        }
    } else if id == desktop::AppId::CranVr {
        let menu = Rc::new(vr_host::local_menu_snapshot());
        shared.borrow_mut().vr_menu = menu;
    }
}

pub(crate) struct BootAutostart {
    pub(crate) pending: Vec<cranos_runtime::system_config::BootApp>,
    pub(crate) scratch: Vec<cranos_runtime::system_config::BootApp>,
    pub(crate) net_deadline_ns: Option<u64>,
    pub(crate) prewarmed_gpu: bool,
    pub(crate) prepare_linux: bool,
}

impl BootAutostart {
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            pending: if enabled {
                system_config::boot_apps()
            } else {
                Vec::new()
            },
            scratch: Vec::new(),
            net_deadline_ns: None,
            prewarmed_gpu: false,
            prepare_linux: enabled,
        }
    }

    pub(crate) fn is_done(&self) -> bool {
        self.prepare_linux && self.pending.is_empty()
    }

    pub(crate) fn has_pending_gpu_app(&self) -> bool {
        !self.pending.is_empty()
    }

    pub(crate) fn poll(
        &mut self,
        shared: &Rc<core::cell::RefCell<ui::UiShared>>,
        ui: &mut CranposeHost,
    ) -> bool {
        // The first launch of any app can use the same guest, even after a power-off.
        // Check again after installation when the catalog was empty at startup.
        if self.prepare_linux {
            storage_bridge::start_early();
            svm::linux_base::poll();
            svm_uefi::windows_base::poll();
        }
        if self.pending.is_empty() {
            return false;
        }
        let now = cpu::now_nanos();
        let deadline = *self
            .net_deadline_ns
            .get_or_insert(now.saturating_add(20_000_000_000));
        let catalog = live_window::catalog();
        if !self.prewarmed_gpu && !net::is_airgap() {
            let needs_venus = self.pending.iter().any(|app| {
                matches!(app, cranos_runtime::system_config::BootApp::Container(key)
                if catalog.iter().any(|e| {
                    cranos_runtime::system_config::container_key(e) == *key
                        && e.render == Some(cranos_runtime::render::Backend::Venus)
                }))
            });
            if needs_venus {
                self.prewarmed_gpu = true;
                gpu_bridge::prewarm_service_if_idle();
            }
        }
        self.scratch.clear();
        core::mem::swap(&mut self.pending, &mut self.scratch);
        let mut triggered_render = false;
        // The saved memory of a program needs the password first. A container without one starts behind the lock.
        let locked = store_key::state() == store_key::State::Locked;
        let waits = |app: &cranos_runtime::system_config::BootApp| match app {
            cranos_runtime::system_config::BootApp::Builtin(_) => false,
            cranos_runtime::system_config::BootApp::App(_) => true,
            cranos_runtime::system_config::BootApp::Container(key) => {
                let mut own = catalog
                    .iter()
                    .filter(|e| cranos_runtime::system_config::container_key(e) == *key);
                own.any(|entry| {
                    entry.keep_memory
                        && vm_snapshot_store::may_have_slot(&session_end::memory_name(entry))
                })
            }
        };
        for app in self.scratch.drain(..) {
            if locked && waits(&app) {
                self.pending.push(app);
                continue;
            }
            match app {
                cranos_runtime::system_config::BootApp::Builtin(b) => {
                    let Some(id) = desktop::AppId::from_builtin_boot_app(b) else {
                        shared.borrow_mut().actions.push(UiAction::OpenAppInstaller);
                        continue;
                    };
                    refresh_app_open_state(shared, id);
                    {
                        let mut s = shared.borrow_mut();
                        s.desktop.open_or_focus(id);
                        s.notify();
                    }
                    let _ = raise_builtin_window(ui, id);
                    kprintln!(
                        "[autostart] Opened built-in app {} at {}ms",
                        b.id(),
                        now / 1_000_000
                    );
                    triggered_render = true;
                }
                cranos_runtime::system_config::BootApp::Container(key) => {
                    let Some(index) = catalog
                        .iter()
                        .position(|e| cranos_runtime::system_config::container_key(e) == key)
                    else {
                        kprintln!(
                            "[autostart] Container '{}' not found in LINUX.CFG; skipping",
                            key
                        );
                        continue;
                    };
                    if live_window::is_app_running(index) {
                        continue;
                    }
                    let entry = &catalog[index];
                    if entry.web || entry.vr_grant.is_some() {
                        if net::is_airgap() {
                            let msg = join3("Autostart '", &entry.label, "' skipped: air-gap mode");
                            kprintln!("[autostart] {msg}");
                            let mut s = shared.borrow_mut();
                            s.desktop.show_toast(msg, now);
                            s.notify();
                            continue;
                        }
                        if !net::guest::can_open(entry.web, entry.vr_grant) {
                            if now < deadline {
                                self.pending
                                    .push(cranos_runtime::system_config::BootApp::Container(key));
                                continue;
                            }
                            let msg = join3(
                                "Autostart '",
                                &entry.label,
                                "' skipped: network unavailable",
                            );
                            kprintln!("[autostart] {msg}");
                            let mut s = shared.borrow_mut();
                            s.desktop.show_toast(msg, now);
                            s.notify();
                            continue;
                        }
                    }
                    let temporary = system_config::default_temporary(entry);
                    let res = tools::start_guest(Some(index), temporary);
                    if res.starts_with("error:") {
                        kprintln!("[autostart] Container '{}' failed: {res}", entry.label);
                        let mut s = shared.borrow_mut();
                        s.desktop.show_toast(
                            cranos_runtime::user_message::app_launch_failure(&entry.label, &res),
                            now,
                        );
                        s.notify();
                    } else {
                        kprintln!(
                            "[autostart] Started container '{}' ({}, {}) at {}ms",
                            entry.label,
                            if temporary { "temporary" } else { "saved" },
                            res,
                            now / 1_000_000
                        );
                        open_builtin_window(ui, shared, desktop::AppId::Guest);
                        triggered_render = true;
                    }
                }
                cranos_runtime::system_config::BootApp::App(app_id) => {
                    match crate::app_registry::launch_app(&app_id, None, shared) {
                        Ok(msg) => {
                            kprintln!("[autostart] {msg} at {}ms", now / 1_000_000);
                            triggered_render = true;
                        }
                        Err(err) => {
                            kprintln!("[autostart] App '{app_id}' failed: {err}");
                        }
                    }
                }
            }
        }
        triggered_render
    }
}
