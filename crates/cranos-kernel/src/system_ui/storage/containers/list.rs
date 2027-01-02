use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::app_model::is_own_tool;
use cranos_runtime::home_volume::plan_home_volumes;
use cranos_runtime::kernel_system_ui_vr_host_hotpath::append_container_summary_detail_into;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join_u64;
use cranos_runtime::system_config::{BootApp, LaunchPersistence, container_key};
use cranos_shell::controls::{ButtonKind, Group, SectionTitle, Switch};

use crate::system_config::ConfigChange;
use crate::ui::UiAction;
use crate::ui_kit::{PopUp, Shared, choice, edit};

use super::super::super::shell::{Rows, SystemViewProps, button, hint};
use super::super::labels::home_name;
use super::stale::stale_container_rows;

pub(in crate::system_ui::storage) fn container_rows(props: &Rc<SystemViewProps>, shared: &Shared) {
    SectionTitle("Containers".into());
    let (p_rows, sh) = (Rc::clone(props), Rc::clone(shared));
    Group(move || {
        let (cfg, st) = (&p_rows.cfg, &p_rows.storage);
        let rows = Rows::default();
        let home_plan = plan_home_volumes(&crate::system_config::home_volume_candidates(), 0);
        let catalog = crate::live_window::catalog();
        let mut empty = true;
        for (index, entry) in catalog
            .iter()
            .enumerate()
            .filter(|(_, e)| !is_own_tool(e.program()))
        {
            empty = false;
            let key: Rc<str> = Rc::from(container_key(entry));
            let home = home_name(entry, st, &home_plan);
            let mut detail = String::with_capacity(48 + home.len());
            append_container_summary_detail_into(
                &mut detail,
                entry.memory_mib as u32,
                entry.vcpus as u32,
                &home,
            );
            let saved_home = entry.has_persistent_home();
            let temporary = cfg.default_temporary(entry);
            let changed = cfg.container_persistence(&key).is_some();
            let on = cfg
                .boot_apps
                .iter()
                .any(|b| matches!(b, BootApp::Container(k) if k.as_str() == &*key));
            let muted = cfg.is_muted(&key);
            let sh = Rc::clone(&sh);
            rows.row(entry.label.clone(), detail, move || {
                if saved_home {
                    let mut choices = Vec::with_capacity(3);
                    let k_saved = Rc::clone(&key);
                    choices.push(choice(
                        "Saved session",
                        !temporary,
                        edit(&sh, move |s| {
                            s.actions.push(UiAction::UpdateConfig(
                                ConfigChange::ContainerPersistence {
                                    key: String::from(&*k_saved),
                                    persistence: LaunchPersistence::Saved,
                                },
                            ));
                        }),
                    ));
                    let k_temp = Rc::clone(&key);
                    choices.push(choice(
                        "Temporary session",
                        temporary,
                        edit(&sh, move |s| {
                            s.actions.push(UiAction::UpdateConfig(
                                ConfigChange::ContainerPersistence {
                                    key: String::from(&*k_temp),
                                    persistence: LaunchPersistence::Temporary,
                                },
                            ));
                        }),
                    ));
                    if changed {
                        let k_clr = Rc::clone(&key);
                        choices.push(choice(
                            "Use the default",
                            false,
                            edit(&sh, move |s| {
                                s.actions.push(UiAction::UpdateConfig(
                                    ConfigChange::ClearContainerPersistence {
                                        key: String::from(&*k_clr),
                                    },
                                ));
                            }),
                        ));
                    }
                    PopUp(
                        &sh,
                        &join_u64("container:session:", index as u64),
                        "Session",
                        choices,
                    );
                }
                hint("At startup");
                let k_boot = Rc::clone(&key);
                let toggle_boot = edit(&sh, move |s| {
                    s.actions
                        .push(UiAction::UpdateConfig(ConfigChange::SetBootOnStart {
                            app: BootApp::Container(String::from(&*k_boot)),
                            enabled: !on,
                        }));
                });
                Switch(
                    join_u64("container:boot:", index as u64),
                    "Open at startup".into(),
                    on,
                    toggle_boot,
                );
                hint("Messages");
                let k_mute = Rc::clone(&key);
                let toggle_mute = edit(&sh, move |s| {
                    s.actions
                        .push(UiAction::UpdateConfig(ConfigChange::SetMuted {
                            key: String::from(&*k_mute),
                            muted: !muted,
                        }));
                });
                Switch(
                    join_u64("container:notices:", index as u64),
                    "Show messages".into(),
                    !muted,
                    toggle_mute,
                );
                button(
                    &sh,
                    join_u64("container:edit:", index as u64),
                    "Edit",
                    ButtonKind::Normal,
                    UiAction::OpenContainerEditor(Some(index)),
                );
            });
        }
        if empty {
            rows.note("No container is configured. Add a program of an image below, or use App Installer.");
        }
        stale_container_rows(&rows, &sh, cfg, &catalog);
    });
}
