use alloc::rc::Rc;

use cranos_runtime::kernel_lib_spine_hotpath::format_triage_llm_prompt;

use crate::cranpose_host::CranposeHost;
use crate::desktop_llm::start_prompt;
use crate::llm_session::LlmSession;
use crate::ui::UiAction;
use crate::{
    applications, desktop, desktop_apps, disk_look, gpu_bridge, live_window, system_ui,
    triage_look, ui, vr_host,
};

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
