use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::app_model::{
    AppRecord, ContainerProfile, ResolvedLinuxPlacement, resolve_linux_placement,
    resolve_wine_placement,
};
use cranos_runtime::ui_apps_drvhost_hotpath::{
    write_launching_in_profile_into, write_minimal_steam_launch_env_into, write_prefixed_str_into,
    write_wrapped_str_into,
};

use crate::desktop::AppId;
use crate::ui::UiShared;
use crate::{live_window, system_config, tools, vr_games};

use super::super::catalog::{discover_container_pairs, windows_images};
use super::dispatch::launch_error;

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

pub(super) fn launch_linux_wine(
    app: AppRecord,
    profiles: Vec<ContainerProfile>,
    open_file: Option<(String, Vec<u8>)>,
) -> Result<String, String> {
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

pub(super) fn launch_linux_container(
    app: AppRecord,
    profiles: Vec<ContainerProfile>,
    open_file: Option<(String, Vec<u8>)>,
    shared: &Rc<RefCell<UiShared>>,
) -> Result<String, String> {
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
                        .then(|| crate::zygote_bridge::find_home_host(&catalog[catalog_index]))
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
                && let Some(binding) =
                    live_window::running_binding_for_profile(&profile_id, entry.program(), saved)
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
