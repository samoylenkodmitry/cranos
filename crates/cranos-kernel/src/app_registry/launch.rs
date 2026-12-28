use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::app_model::{
    AppBackend, AppRecord, ContainerProfile, ContainerTarget, ResolvedLinuxPlacement,
    resolve_linux_placement, resolve_windows_placement, resolve_wine_placement,
};
use cranos_runtime::kernel_ui_registry_launcher_hotpath::trim_string_in_place;
use cranos_runtime::system_config::BuiltinBootApp;
use cranos_runtime::ui_apps_drvhost_hotpath::{
    write_launching_in_profile_into, write_minimal_steam_launch_env_into, write_prefixed_str_into,
    write_wrapped_str_into,
};
use cranos_runtime::win_lifecycle::{WindowsReuseDecision, check_running_windows_reuse};

use crate::desktop::AppId;
use crate::ui::UiShared;
use crate::{live_window, system_config, tools, vr_games};

use super::catalog::{CACHE, discover_container_pairs, look_first, windows_images};
use super::windows::{detect_win11_vm_available, resolve_windows_label, windows_launch_config};

pub(super) fn launch_error(label: &str, stage: &str, raw: &str) -> String {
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

fn focus_running_binding(
    binding: cranos_runtime::surface::Binding,
    catalog_index: Option<usize>,
    shared: &Rc<RefCell<UiShared>>,
) {
    if let Some(window) = live_window::window_of_binding(binding, catalog_index) {
        let mut s = shared.borrow_mut();
        s.actions.push(crate::ui::UiAction::FocusV2Window(window));
        s.notify();
    } else {
        let catalog = live_window::catalog();
        let launches = catalog_index
            .and_then(|index| catalog.get(index))
            .map(|entry| crate::zygote_bridge::launches_of(binding, entry.program()));
        let _ = live_window::show_program(binding, &launches.unwrap_or_default());
        let mut s = shared.borrow_mut();
        s.desktop.open_or_focus(AppId::Guest);
        s.notify();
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
            placement:
                Result<(cranos_runtime::app_model::ResolvedWindowsPlacement, String), String>,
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
        LaunchPlan::Native { label, command } => {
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
        LaunchPlan::Win11 {
            label,
            command,
            placement,
        } => {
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
                live_window::place_for_guest()
                    .map_err(|why| launch_error(&label, "blocked", why))?;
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
        LaunchPlan::Linux { app, profiles } if app.backend == AppBackend::LinuxWine => {
            // If this is a discovered Steam VR game, prefer direct OpenXR launch.
            if let Some(ref sid) = app.steam_app_id
                && vr_games::list().iter().any(|g| g.app_id == *sid)
            {
                return vr_games::launch_vr_game(sid, false);
            }
            let catalog = live_window::catalog();
            let images = windows_images(&app.container_target);
            let placement = resolve_wine_placement(&app, &profiles, &images)?;
            let payload = if app.steam_app_id.is_some() {
                open_file.or_else(|| {
                    app.steam_app_id.as_ref().map(|sid| {
                        let mut body = String::with_capacity(44 + sid.len() + app.label.len());
                        write_minimal_steam_launch_env_into(&mut body, sid, &app.label);
                        (String::from("open/cranvr_launch.env"), body.into_bytes())
                    })
                })
            } else {
                open_file
            };
            match placement {
                ResolvedLinuxPlacement::CatalogEntry {
                    catalog_index,
                    profile_id,
                    ..
                } => {
                    let temp = system_config::default_temporary(&catalog[catalog_index]);
                    let res = tools::start_guest_with_file_for_profile(
                        Some(catalog_index),
                        temp,
                        payload,
                        Some(profile_id),
                    );
                    if res.starts_with("error:") {
                        return Err(launch_error(&app.label, "launch failed", &res));
                    }
                    let mut msg = String::with_capacity(28 + app.label.len());
                    write_wrapped_str_into(&mut msg, "Launching ", &app.label, " via Linux + Wine");
                    Ok(msg)
                }
                ResolvedLinuxPlacement::Synthesized {
                    entry,
                    profile_id,
                    profile_label,
                    temporary,
                } => {
                    let res = tools::start_custom_guest_entry_for_profile(
                        entry,
                        temporary,
                        payload,
                        Some(profile_id),
                    );
                    if res.starts_with("error:") {
                        return Err(launch_error(&app.label, "launch failed", &res));
                    }
                    let mut msg = String::with_capacity(30 + app.label.len() + profile_label.len());
                    write_launching_in_profile_into(&mut msg, &app.label, &profile_label, true);
                    Ok(msg)
                }
            }
        }
        LaunchPlan::Linux { app, profiles } => {
            let catalog = live_window::catalog();
            let discovered = discover_container_pairs(&app.container_target);
            let placement = resolve_linux_placement(&app, &profiles, &catalog, &discovered)?;
            match placement {
                ResolvedLinuxPlacement::CatalogEntry {
                    catalog_index,
                    profile_id,
                    ..
                } => {
                    let temp = system_config::default_temporary(&catalog[catalog_index]);
                    if open_file.is_none()
                        && live_window::open_after_close(catalog_index, temp, Some(&profile_id))
                    {
                        let mut msg = String::with_capacity(10 + app.label.len());
                        write_prefixed_str_into(&mut msg, "Launching ", &app.label);
                        return Ok(msg);
                    }
                    if let cranos_runtime::app_model::FocusRunningSession::MatchingMode { saved } =
                        cranos_runtime::app_model::focus_rule_for_launch(
                            cranos_runtime::app_model::LaunchTrigger::AppOpen {
                                has_open_file: open_file.is_some(),
                            },
                            temp,
                        )
                    {
                        let binding = live_window::running_binding_for_app_and_profile(
                            catalog_index,
                            &profile_id,
                            saved,
                        )
                        .or_else(|| {
                            saved
                                .then(|| {
                                    crate::zygote_bridge::find_home_host(&catalog[catalog_index])
                                })
                                .flatten()
                                .filter(|&(_, running)| running)
                                .map(|(host, _)| host)
                        });
                        if let Some(binding) = binding {
                            focus_running_binding(binding, Some(catalog_index), shared);
                            let mut msg = String::with_capacity(8 + app.label.len());
                            write_prefixed_str_into(&mut msg, "Focused ", &app.label);
                            return Ok(msg);
                        }
                    }
                    let res = tools::start_guest_with_file_for_profile(
                        Some(catalog_index),
                        temp,
                        open_file,
                        Some(profile_id),
                    );
                    if res.starts_with("error:") {
                        return Err(launch_error(&app.label, "launch failed", &res));
                    }
                    {
                        let mut s = shared.borrow_mut();
                        s.desktop.open_or_focus(AppId::Guest);
                        s.notify();
                    }
                    let mut msg = String::with_capacity(10 + app.label.len());
                    write_prefixed_str_into(&mut msg, "Launching ", &app.label);
                    Ok(msg)
                }
                ResolvedLinuxPlacement::Synthesized {
                    entry,
                    profile_id,
                    profile_label,
                    temporary,
                } => {
                    if let cranos_runtime::app_model::FocusRunningSession::MatchingMode { saved } =
                        cranos_runtime::app_model::focus_rule_for_launch(
                            cranos_runtime::app_model::LaunchTrigger::AppOpen {
                                has_open_file: open_file.is_some(),
                            },
                            temporary,
                        )
                        && let Some(binding) = live_window::running_binding_for_profile(
                            &profile_id,
                            entry.program(),
                            saved,
                        )
                    {
                        focus_running_binding(binding, None, shared);
                        let mut msg = String::with_capacity(8 + app.label.len());
                        write_prefixed_str_into(&mut msg, "Focused ", &app.label);
                        return Ok(msg);
                    }
                    let res = tools::start_custom_guest_entry_for_profile(
                        entry,
                        temporary,
                        open_file,
                        Some(profile_id),
                    );
                    if res.starts_with("error:") {
                        return Err(launch_error(&app.label, "launch failed", &res));
                    }
                    {
                        let mut s = shared.borrow_mut();
                        s.desktop.open_or_focus(AppId::Guest);
                        s.notify();
                    }
                    let mut msg = String::with_capacity(14 + app.label.len() + profile_label.len());
                    write_launching_in_profile_into(&mut msg, &app.label, &profile_label, false);
                    Ok(msg)
                }
            }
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
