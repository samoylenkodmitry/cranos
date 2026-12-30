use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::app_model::ResolvedWindowsPlacement;
use cranos_runtime::kernel_ui_registry_launcher_hotpath::trim_string_in_place;
use cranos_runtime::system_config::BuiltinBootApp;
use cranos_runtime::ui_apps_drvhost_hotpath::write_prefixed_str_into;
use cranos_runtime::win_lifecycle::{WindowsReuseDecision, check_running_windows_reuse};

use crate::desktop::AppId;
use crate::live_window;
use crate::ui::UiShared;

use super::super::windows::{detect_win11_vm_available, windows_launch_config};
use super::dispatch::launch_error;

pub(super) fn launch_native(
    label: String,
    command: String,
    shared: &Rc<RefCell<UiShared>>,
) -> Result<String, String> {
    if let Some(msg) = crate::embedded_apps::launch(&command) {
        shared.borrow_mut().notify();
        return Ok(msg);
    }
    let builtin = BuiltinBootApp::parse(&command).ok_or_else(|| {
        crate::kprintln!("[apps] '{}' unknown native command '{}'", label, command);
        cranos_runtime::user_message::app_launch_failure(&label, "unknown native app")
    })?;
    let mut s = shared.borrow_mut();
    match AppId::from_builtin_boot_app(builtin) {
        Some(id) => {
            s.desktop.open_or_focus(id);
        }
        None => s.actions.push(crate::ui::UiAction::OpenAppInstaller),
    }
    s.notify();
    let mut msg = String::with_capacity(7 + label.len());
    write_prefixed_str_into(&mut msg, "Opened ", &label);
    Ok(msg)
}

pub(super) fn launch_windows_vm(
    label: String,
    command: String,
    placement: Result<(ResolvedWindowsPlacement, String), String>,
    shared: &Rc<RefCell<UiShared>>,
) -> Result<String, String> {
    let (resolved, host_label) = placement?;
    let container = windows_launch_config(&label, resolved, host_label)?;
    // The Windows of a preparation takes no program. Its copy does.
    let active = (!crate::svm_uefi::is_preparing())
        .then(crate::svm_uefi::active_backing_mode)
        .flatten();
    let requested = container
        .backing_override
        .as_ref()
        .ok_or("the program has no Windows")?;
    let mut exe_path = command;
    trim_string_in_place(&mut exe_path);
    let running = check_running_windows_reuse(active.as_ref(), requested)?;
    if running == WindowsReuseDecision::ColdStart {
        if !detect_win11_vm_available() {
            return Err(launch_error(
                &label,
                "blocked",
                "OVMF.fd not found in /cranos/OVMF.fd",
            ));
        }
        live_window::place_for_guest().map_err(|why| launch_error(&label, "blocked", why))?;
    }
    crate::svm_uefi::windows_base::open(container)?;
    let mut msg = String::with_capacity(8 + label.len());
    write_prefixed_str_into(&mut msg, "Opening ", &label);
    crate::win_agent_host::enqueue_app_launch(
        label,
        exe_path,
        Vec::new(),
        String::new(),
        running == WindowsReuseDecision::ColdStart,
    )
    .map_err(|e| launch_error(&msg[8..], "enqueue failed", &e))?;
    shared.borrow_mut().notify();
    Ok(msg)
}
