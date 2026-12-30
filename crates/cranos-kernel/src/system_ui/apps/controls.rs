use alloc::rc::Rc;
use alloc::vec::Vec;

use cranos_runtime::app_model::{
    AppBackend, AppRecord, ContainerProfile, ContainerTarget, is_windows_vm_profile,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join2;
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::format_prefixed_str_stack;

use crate::system_config::ConfigChange;
use crate::ui::UiAction;
use crate::ui_kit::{PopUp, Shared, choice, edit};

pub(super) fn target_menu(
    shared: &Shared,
    apps: &Rc<Vec<AppRecord>>,
    app_idx: usize,
    profiles: &Rc<Vec<ContainerProfile>>,
    windows: bool,
) {
    let Some(app) = apps.get(app_idx) else {
        return;
    };
    let mut choices = Vec::with_capacity(2 + profiles.len());
    let apps_any = Rc::clone(apps);
    choices.push(choice(
        "Any shared container",
        app.container_target == ContainerTarget::AnyShared,
        edit(shared, move |s| {
            if let Some(a) = apps_any.get(app_idx) {
                let next = AppRecord {
                    container_target: ContainerTarget::AnyShared,
                    ..a.clone()
                };
                s.actions
                    .push(UiAction::UpdateConfig(ConfigChange::UpsertApp(next)));
            }
        }),
    ));
    let apps_ded = Rc::clone(apps);
    choices.push(choice(
        "Own container",
        app.container_target == ContainerTarget::Dedicated,
        edit(shared, move |s| {
            if let Some(a) = apps_ded.get(app_idx) {
                let next = AppRecord {
                    container_target: ContainerTarget::Dedicated,
                    ..a.clone()
                };
                s.actions
                    .push(UiAction::UpdateConfig(ConfigChange::UpsertApp(next)));
            }
        }),
    ));
    for (p_idx, profile) in profiles.iter().enumerate() {
        if is_windows_vm_profile(profile) != windows {
            continue;
        }
        // The menu has the name "Container", so the name of the profile needs no such ending.
        let label = profile
            .label
            .strip_suffix(" Container")
            .unwrap_or(&profile.label);
        let on =
            matches!(&app.container_target, ContainerTarget::Assigned(id) if *id == profile.id);
        let (apps_p, profs_p) = (Rc::clone(apps), Rc::clone(profiles));
        choices.push(choice(
            label,
            on,
            edit(shared, move |s| {
                if let (Some(a), Some(p)) = (apps_p.get(app_idx), profs_p.get(p_idx)) {
                    let next = AppRecord {
                        container_target: ContainerTarget::Assigned(p.id.clone()),
                        ..a.clone()
                    };
                    s.actions
                        .push(UiAction::UpdateConfig(ConfigChange::UpsertApp(next)));
                }
            }),
        ));
    }
    let mut tag_buf = [0u8; 96];
    if let Some(tag) = format_prefixed_str_stack("app:target:", &app.id, &mut tag_buf) {
        PopUp(shared, tag, "Container", choices);
    } else {
        PopUp(shared, &join2("app:target:", &app.id), "Container", choices);
    }
}

pub(super) fn other_backend(app: &AppRecord, profiles: &[ContainerProfile]) -> AppRecord {
    let mut next = app.clone();
    let to_windows = app.backend != AppBackend::Windows11Vm;
    next.backend = if to_windows {
        AppBackend::Windows11Vm
    } else {
        AppBackend::LinuxWine
    };
    if let ContainerTarget::Assigned(id) = &app.container_target
        && !profiles
            .iter()
            .any(|p| p.id == *id && is_windows_vm_profile(p) == to_windows)
    {
        next.container_target = profiles
            .iter()
            .find(|p| to_windows && p.shared && is_windows_vm_profile(p))
            .map_or(ContainerTarget::AnyShared, |p| {
                ContainerTarget::Assigned(p.id.clone())
            });
    }
    next
}
