use alloc::rc::Rc;
use alloc::vec::Vec;

use cranos_runtime::app_model::{AppBackend, AppRecord, ContainerProfile};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{format_paren_count, join2, join3};
use cranos_runtime::system_config::BootApp;
use cranos_shell::controls::{ButtonKind, Group, PushButton, SectionTitle, Switch};

use crate::system_config::ConfigChange;
use crate::ui::UiAction;
use crate::ui_kit::{Shared, edit};

use super::super::shell::{Rows, SystemViewProps, hint};
use super::controls::{other_backend, target_menu};
use super::windows_vm::windows_vm_rows;

pub(super) fn linux_apps_section(
    props: &Rc<SystemViewProps>,
    shared: &Shared,
    profiles: &Rc<Vec<ContainerProfile>>,
    linux: &Rc<Vec<AppRecord>>,
) {
    SectionTitle(format_paren_count("Linux Apps", linux.len(), ""));
    let (sh, profs, props_cfg, linux_list) = (
        Rc::clone(shared),
        Rc::clone(profiles),
        Rc::clone(props),
        Rc::clone(linux),
    );
    Group(move || {
        let rows = Rows::default();
        if linux_list.is_empty() {
            rows.note("No Linux app is installed. App Installer adds apps from Arch and the AUR.");
        }
        for (app_idx, app) in linux_list.iter().enumerate() {
            let on = props_cfg
                .cfg
                .boot_apps
                .iter()
                .any(|b| matches!(b, BootApp::App(id) if *id == app.id));
            let (sh, list_row, profs) = (Rc::clone(&sh), Rc::clone(&linux_list), Rc::clone(&profs));
            rows.row(app.label.clone(), app.command.clone(), move || {
                let Some(app) = list_row.get(app_idx) else {
                    return;
                };
                target_menu(&sh, &list_row, app_idx, &profs, false);
                hint("At startup");
                let list_boot = Rc::clone(&list_row);
                let toggle_boot = edit(&sh, move |s| {
                    if let Some(a) = list_boot.get(app_idx) {
                        let change = ConfigChange::SetBootOnStart {
                            app: BootApp::App(a.id.clone()),
                            enabled: !on,
                        };
                        s.actions.push(UiAction::UpdateConfig(change));
                    }
                });
                Switch(
                    join2("app:boot:", &app.id),
                    "Open at startup".into(),
                    on,
                    toggle_boot,
                );
                let list_open = Rc::clone(&list_row);
                let open_app = edit(&sh, move |s| {
                    if let Some(a) = list_open.get(app_idx) {
                        s.actions.push(UiAction::LaunchAppRecord(a.id.clone()));
                    }
                });
                PushButton(
                    join2("app:open:", &app.id),
                    "Open".into(),
                    ButtonKind::Normal,
                    true,
                    open_app,
                );
            });
        }
    });
}

pub(super) fn windows_apps_section(
    shared: &Shared,
    profiles: Rc<Vec<ContainerProfile>>,
    windows: &Rc<Vec<AppRecord>>,
    windows_ready: bool,
) {
    SectionTitle(format_paren_count(
        "Windows Apps and Games",
        windows.len(),
        "",
    ));
    let (sh, win_list) = (Rc::clone(shared), Rc::clone(windows));
    Group(move || {
        let rows = Rows::default();
        windows_vm_rows(&rows, &sh, windows_ready);
        if win_list.is_empty() {
            rows.note("No Windows app was found on the NTFS volumes.");
        }
        for (app_idx, app) in win_list.iter().take(32).enumerate() {
            let detail = join3(
                app.backend.label(),
                ", ",
                app.steam_app_id.as_deref().unwrap_or(&app.command),
            );
            let (sh, list_row, profs) =
                (Rc::clone(&sh), Rc::clone(&win_list), Rc::clone(&profiles));
            rows.row(app.label.clone(), detail, move || {
                let Some(app) = list_row.get(app_idx) else {
                    return;
                };
                let on_vm = app.backend == AppBackend::Windows11Vm;
                if on_vm {
                    target_menu(&sh, &list_row, app_idx, &profs, true);
                }
                let wine = app.steam_app_id.is_some()
                    || app.uses_host_path()
                    || app
                        .library_root
                        .as_deref()
                        .is_some_and(|r| r.trim().starts_with('/'));
                if wine == on_vm {
                    let label = if on_vm {
                        "Use Linux + Wine"
                    } else {
                        "Use Windows 11"
                    };
                    let (list_be, profs_be) = (Rc::clone(&list_row), Rc::clone(&profs));
                    let switch_be = edit(&sh, move |s| {
                        if let Some(a) = list_be.get(app_idx) {
                            let next = other_backend(a, &profs_be);
                            s.actions
                                .push(UiAction::UpdateConfig(ConfigChange::UpsertApp(next)));
                        }
                    });
                    PushButton(
                        join2("app:backend:", &app.id),
                        label.into(),
                        ButtonKind::Normal,
                        true,
                        switch_be,
                    );
                }
                let list_open = Rc::clone(&list_row);
                let open_app = edit(&sh, move |s| {
                    if let Some(a) = list_open.get(app_idx) {
                        s.actions.push(UiAction::LaunchAppRecord(a.id.clone()));
                    }
                });
                PushButton(
                    join2("app:open:", &app.id),
                    "Open".into(),
                    ButtonKind::Normal,
                    true,
                    open_app,
                );
            });
        }
    });
}
