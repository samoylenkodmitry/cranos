use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::app_model::{
    AppBackend, AppRecord, ContainerProfile, ContainerTarget, ResolvedWindowsPlacement,
    resolve_windows_placement,
};
use cranos_runtime::ui_apps_drvhost_hotpath::write_prefixed_str_into;

use crate::ui::UiShared;

use super::super::catalog::{CACHE, look_first};
use super::super::windows::resolve_windows_label;
use super::linux::{launch_linux_container, launch_linux_wine};
use super::native_win::{launch_native, launch_windows_vm};

pub(in crate::app_registry) fn launch_error(label: &str, stage: &str, raw: &str) -> String {
    crate::kprintln!("[apps] '{label}' {stage}: {raw}");
    cranos_runtime::user_message::app_launch_failure(label, raw)
}

fn select_profiles_for_launch(
    target: &ContainerTarget,
    profiles: &[ContainerProfile],
) -> Vec<ContainerProfile> {
    match target {
        ContainerTarget::Assigned(pid) => profiles
            .iter()
            .find(|p| p.id == *pid)
            .cloned()
            .map_or_else(Vec::new, |p| alloc::vec![p]),
        ContainerTarget::AnyShared | ContainerTarget::Dedicated => profiles.to_vec(),
    }
}

/// Launches any registered/discovered app (Native, LinuxContainer, LinuxWine, or Windows11Vm).
pub fn launch_app(
    app_id: &str,
    open_file: Option<(String, Vec<u8>)>,
    shared: &Rc<RefCell<UiShared>>,
) -> Result<String, String> {
    look_first();
    enum LaunchPlan {
        Native {
            label: String,
            command: String,
        },
        Win11 {
            label: String,
            command: String,
            placement: Result<(ResolvedWindowsPlacement, String), String>,
        },
        Linux {
            app: AppRecord,
            profiles: Vec<ContainerProfile>,
        },
    }
    let plan = {
        let c = CACHE.lock();
        let Some(found) = c.apps.iter().find(|a| a.id == app_id) else {
            drop(c);
            crate::kprintln!("[apps] unknown application id '{app_id}'");
            return Err(cranos_runtime::user_message::app_launch_failure(
                "The program",
                "unknown application",
            ));
        };
        match found.backend {
            AppBackend::Native => LaunchPlan::Native {
                label: found.label.clone(),
                command: found.command.clone(),
            },
            AppBackend::Windows11Vm => {
                let placement = resolve_windows_placement(found, &c.profiles).map(|p| {
                    let lbl = resolve_windows_label(&found.label, &p, &c.profiles);
                    (p, lbl)
                });
                LaunchPlan::Win11 {
                    label: found.label.clone(),
                    command: found.command.clone(),
                    placement,
                }
            }
            AppBackend::LinuxWine | AppBackend::LinuxContainer => LaunchPlan::Linux {
                app: found.clone(),
                profiles: select_profiles_for_launch(&found.container_target, &c.profiles),
            },
        }
    };
    match plan {
        LaunchPlan::Native { label, command } => launch_native(label, command, shared),
        LaunchPlan::Win11 {
            label,
            command,
            placement,
        } => launch_windows_vm(label, command, placement, shared),
        LaunchPlan::Linux { app, profiles } if app.backend == AppBackend::LinuxWine => {
            launch_linux_wine(app, profiles, open_file)
        }
        LaunchPlan::Linux { app, profiles } => {
            launch_linux_container(app, profiles, open_file, shared)
        }
    }
}

/// Triggers an embedded interactive screenshot app if registered, otherwise captures
/// the desktop framebuffer directly to persistent storage and copies PNG to clipboard.
pub fn trigger_screenshot(shared: &Rc<RefCell<UiShared>>) {
    if crate::embedded_apps::trigger_screenshot() {
        shared.borrow_mut().notify();
        return;
    }
    if let Err(err) = crate::cranpose_services_host::capture_desktop_png_now() {
        let mut s = shared.borrow_mut();
        let mut toast = String::with_capacity(19 + err.len());
        write_prefixed_str_into(&mut toast, "Screenshot failed: ", &err);
        s.desktop.show_toast(toast, crate::cpu::now_nanos());
        s.notify();
    }
}
