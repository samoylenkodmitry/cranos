use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::app_model::{
    AppBackend, AppRecord, AppSource, ContainerProfile, ContainerTarget, is_windows_vm_profile,
};
use cranos_runtime::intent::MediaType;
use cranos_runtime::kernel_system_ui_vr_host_hotpath::{
    append_open_file_detail_into, format_file_stop_tag_stack,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{format_paren_count, join2, join3};
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::format_prefixed_str_stack;
use cranos_runtime::system_config::BootApp;
use cranos_shell::controls::{Badge, ButtonKind, Group, PushButton, SectionTitle, Switch};
use cranos_shell::theme::palette;

use crate::svm_uefi::windows_base::State;
use crate::system_config::ConfigChange;
use crate::ui::UiAction;
use crate::ui_kit::{PopUp, Shared, act, choice, edit};

use super::shell::{Rows, SystemTab, SystemViewProps, button, hint, title};

fn target_menu(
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

fn other_backend(app: &AppRecord, profiles: &[ContainerProfile]) -> AppRecord {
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

pub(super) fn apps_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    let (profiles, apps, windows_ready) = crate::app_registry::snapshot();
    let sh = Rc::clone(shared);
    title(SystemTab::Apps, move || {
        button(
            &sh,
            "apps:rescan",
            "Rescan",
            ButtonKind::Normal,
            UiAction::RefreshApps(true),
        )
    });

    let (linux, mut windows): (Vec<_>, Vec<_>) = apps
        .into_iter()
        .filter(|a| matches!(a.source, AppSource::Linux | AppSource::Windows))
        .partition(|a| a.source == AppSource::Linux);
    windows.sort_by_key(|a| u8::from(a.backend != AppBackend::Windows11Vm));
    let linux = Rc::new(linux);
    let windows = Rc::new(windows);
    let profiles = Rc::new(profiles);

    SectionTitle("Default Programs".into());
    let sh = Rc::clone(shared);
    Group(move || {
        let rows = Rows::default();
        for (name, tag, media) in [
            ("Web addresses", "default:web", MediaType::WebLink),
            ("Mail addresses", "default:mail", MediaType::MailLink),
        ] {
            let found = crate::links::resolve(media);
            let detail = if found.candidates.is_empty() {
                "No program for them is installed."
            } else {
                ""
            };
            let sh = Rc::clone(&sh);
            rows.row(name, detail, move || {
                if !found.candidates.is_empty() {
                    let mut choices = Vec::with_capacity(found.candidates.len());
                    for c in &found.candidates {
                        let change = ConfigChange::SetIntent {
                            media,
                            verb: found.verb,
                            target: c.target.clone(),
                        };
                        choices.push(choice(
                            c.label.clone(),
                            c.target == found.default,
                            act(&sh, UiAction::UpdateConfig(change)),
                        ));
                    }
                    PopUp(&sh, tag, name, choices);
                }
            });
        }
    });

    let files = crate::vfs_ro::open_files();
    if !files.is_empty() {
        SectionTitle("Open Files".into());
        let sh = Rc::clone(shared);
        Group(move || {
            let rows = Rows::default();
            for file in &files {
                let program = crate::live_window::trusted_label(file.guest, 0);
                let right = if file.change {
                    "can change this file"
                } else {
                    "can only read this file"
                };
                let sh = Rc::clone(&sh);
                let mut detail =
                    String::with_capacity(program.len() + right.len() + file.path.len() + 3);
                append_open_file_detail_into(&mut detail, &program, right, &file.path);
                let (guest, grant, change) = (file.guest, file.grant, file.change);
                rows.row(file.name.clone(), detail, move || {
                    if change {
                        let stop = UiAction::StopFileChanges { guest, grant };
                        let mut tag_buf = [0u8; 64];
                        let tag = format_file_stop_tag_stack(guest.instance, grant, &mut tag_buf);
                        button(&sh, tag, "Make Read-Only", ButtonKind::Normal, stop);
                    }
                });
            }
        });
    }

    SectionTitle(format_paren_count("Linux Apps", linux.len(), ""));
    let (sh, profs, props_cfg, linux_list) = (
        Rc::clone(shared),
        Rc::clone(&profiles),
        Rc::clone(props),
        Rc::clone(&linux),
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

    SectionTitle(format_paren_count(
        "Windows Apps and Games",
        windows.len(),
        "",
    ));
    let (sh, win_list) = (Rc::clone(shared), Rc::clone(&windows));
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

fn windows_vm_rows(rows: &Rows, shared: &Shared, ready: bool) {
    let state = crate::svm_uefi::windows_base::state();
    let running = crate::svm_uefi::is_agent_mode_enabled() && !crate::svm_uefi::is_preparing();
    let detail = match &state {
        _ if running => "Running".into(),
        _ if !ready => "The OVMF firmware or the managed win11.img is missing.".into(),
        State::Ready => "Programs open from the stored Windows.".into(),
        State::Prepares => "CranOS prepares Windows.".into(),
        State::Failed(why) => cranos_runtime::user_message::app_launch_failure("Windows", why),
        State::Nothing => String::new(),
    };
    let sh = Rc::clone(shared);
    rows.row("Windows 11", detail, move || {
        if !running {
            Badge(
                if ready { "Ready" } else { "Not installed" }.into(),
                if ready {
                    palette().green
                } else {
                    palette().orange
                },
            );
            return;
        }
        let open = crate::win_agent_host::recovery_desktop_active();
        let label = if open {
            "Return to App Windows"
        } else {
            "Open Recovery Desktop"
        };
        button(
            &sh,
            "windows:recovery",
            label,
            ButtonKind::Normal,
            UiAction::SetWinRecoveryDesktop(!open),
        );
    });
    if ready {
        windows_processors_row(rows, shared);
        rows.note(cranos_runtime::windows_container::PROCESSORS);
        rows.note(cranos_runtime::windows_container::CHANGES);
        rows.note(if crate::lock_screen::has_password() {
            "The prepared Windows lies on the disk and is encrypted. The password of CranOS opens it. Your files are not encrypted."
        } else if crate::store_key::can_save(crate::store_key::Kind::Systems) {
            "The prepared Windows lies on the disk and is encrypted. This computer holds the key, so a person with this \
             computer can open it. Your files and the saved memory of other programs are not encrypted."
        } else {
            "CranOS has no key from this computer, so the prepared Windows does not go to the disk. CranOS prepares it again after \
             the next start of the computer."
        });
    }
    if let Some((container, usage)) = crate::svm_uefi::active_temp_disk_usage()
        && usage.cap_pages > 0
    {
        let kind = if container.shared {
            "Shared temporary disk"
        } else {
            "Own temporary disk"
        };
        let low = usage.is_low_space();
        rows.row(
            join3(kind, " of ", &container.container_name),
            usage.format_apps_usage(),
            move || {
                if low {
                    Badge("Almost full".into(), palette().orange);
                }
            },
        );
    }
}

fn windows_processors_row(rows: &Rows, shared: &Shared) {
    use crate::svm_uefi::processors::{Setting, setting};
    let Setting {
        wanted,
        next,
        stored,
        too_few,
    } = setting();
    let detail = match too_few {
        Some(_) if wanted == 2 => {
            "This computer has too few cores for two processors, so Windows has one."
        }
        Some(_) => {
            "This computer has too few cores for more than one processor, so Windows has one."
        }
        None if stored.is_some_and(|count| count != next) => {
            "CranOS prepares Windows again while no Windows program is open. Until then programs open with the earlier number."
        }
        None => "",
    };
    let sh = Rc::clone(shared);
    rows.row("Processors of Windows", detail, move || {
        let set = |count| {
            act(
                &sh,
                UiAction::UpdateConfig(ConfigChange::SetWindowsProcessors(count)),
            )
        };
        let choices = [("One", 1), ("Two", 2), ("Three", 3), ("Four", 4)]
            .map(|(name, count)| choice(name, wanted == usize::from(count), set(count)));
        PopUp(
            &sh,
            "windows:processors",
            "Processors of Windows",
            choices.into(),
        );
    });
}
