use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::app_model::is_own_tool;
use cranos_runtime::home_volume::plan_home_volumes;
use cranos_runtime::kernel_system_ui_vr_host_hotpath::append_container_summary_detail_into;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{join_u64, join2};
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::{
    append_container_stale_detail_into, append_image_add_tag_into, append_image_detail_into,
};
use cranos_runtime::system_config::{BootApp, LaunchPersistence, container_key, container_key_eq};
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::controls::{Badge, ButtonKind, Group, PushButton, SectionTitle, Switch};
use cranos_shell::theme::palette;

use crate::system_config::ConfigChange;
use crate::ui::UiAction;
use crate::ui_kit::{PopUp, Shared, choice, edit};

use super::super::shell::{Rows, SystemViewProps, button, hint};
use super::labels::home_name;

pub(super) fn kept_card_rows(shared: &Shared) {
    let programs = crate::kept_cards::list();
    if programs.is_empty() {
        return;
    }
    let programs = Rc::new(programs);
    SectionTitle("Graphics Card".into());
    let sh = Rc::clone(shared);
    Group(move || {
        let rows = Rows::default();
        for (index, (name, _)) in programs.iter().enumerate() {
            let (sh, list_row) = (Rc::clone(&sh), Rc::clone(&programs));
            rows.row(
                name.clone(),
                "Closed. It keeps its pictures on the graphics card, so it opens at once.",
                move || {
                    let mut tag = String::with_capacity(16);
                    write_prefixed_u64_into(&mut tag, "card:end:", index as u64);
                    let list_btn = Rc::clone(&list_row);
                    let end = edit(&sh, move |s| {
                        if let Some((_, program)) = list_btn.get(index) {
                            s.actions.push(UiAction::EndKeptCard(program.clone()));
                        }
                    });
                    PushButton(tag, "End".into(), ButtonKind::Normal, true, end);
                },
            );
        }
    });
}

pub(super) fn container_rows(props: &Rc<SystemViewProps>, shared: &Shared) {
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
        // Settings of containers that the catalog no longer has.
        let known = |key: &str| catalog.iter().any(|e| container_key_eq(e, key));
        for pref in cfg.containers.iter().filter(|p| !known(&p.key)) {
            let key: Rc<str> = Rc::from(pref.key.as_str());
            let mut detail = String::with_capacity(48);
            append_container_stale_detail_into(&mut detail, pref.persistence.as_str());
            stale_row(&rows, &sh, &pref.key, detail, move || {
                ConfigChange::ClearContainerPersistence {
                    key: String::from(&*key),
                }
            });
        }
        for key_str in cfg.muted.iter().filter(|key| !known(key)) {
            let key: Rc<str> = Rc::from(key_str.as_str());
            stale_row(
                &rows,
                &sh,
                key_str,
                "Messages turned off without a container",
                move || ConfigChange::SetMuted {
                    key: String::from(&*key),
                    muted: false,
                },
            );
        }
        for app in &cfg.boot_apps {
            if let BootApp::Container(key_str) = app
                && !known(key_str)
            {
                let key: Rc<str> = Rc::from(key_str.as_str());
                stale_row(
                    &rows,
                    &sh,
                    key_str,
                    "Startup entry without a container",
                    move || ConfigChange::SetBootOnStart {
                        app: BootApp::Container(String::from(&*key)),
                        enabled: false,
                    },
                );
            }
        }
    });
}

fn stale_row(
    rows: &Rows,
    shared: &Shared,
    key: &str,
    detail: impl Into<String>,
    make_clear: impl Fn() -> ConfigChange + 'static,
) {
    let sh = Rc::clone(shared);
    let make_clear = Rc::new(make_clear);
    rows.row(key, detail, move || {
        let mk = Rc::clone(&make_clear);
        let clear = edit(&sh, move |s| {
            s.actions.push(UiAction::UpdateConfig(mk()));
        });
        PushButton(
            String::new(),
            "Clear".into(),
            ButtonKind::Normal,
            true,
            clear,
        );
    });
}

pub(super) fn image_rows(props: &Rc<SystemViewProps>, shared: &Shared) {
    SectionTitle("Container Images".into());
    let (p_imgs, sh) = (Rc::clone(props), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        if p_imgs.storage.discovered_images.is_empty() {
            let sh = Rc::clone(&sh);
            rows.row(
                "No image was found",
                "App Installer makes one for each new program.",
                move || {
                    button(
                        &sh,
                        "storage:installer",
                        "Open App Installer",
                        ButtonKind::Normal,
                        UiAction::OpenAppInstaller,
                    );
                },
            );
        }
        for (img_idx, image) in p_imgs.storage.discovered_images.iter().enumerate() {
            let warm = crate::vm_snapshot_host::has_base_snapshot(&image.image);
            let mut detail = String::with_capacity(48);
            append_image_detail_into(
                &mut detail,
                image.size_mib,
                image.has_venus_core,
                image.has_audio,
                image.has_home,
                image.has_vfs_ro,
            );
            let (sh, p_row) = (Rc::clone(&sh), Rc::clone(&p_imgs));
            rows.row(image.image.clone(), detail, move || {
                let Some(image) = p_row.storage.discovered_images.get(img_idx) else {
                    return;
                };
                if warm {
                    Badge("Fast start ready".into(), palette().green);
                }
                let label = if warm {
                    "Prepare Again"
                } else {
                    "Prepare Fast Start"
                };
                let p_warm = Rc::clone(&p_row);
                let warm_act = edit(&sh, move |s| {
                    if let Some(img) = p_warm.storage.discovered_images.get(img_idx) {
                        s.actions
                            .push(UiAction::WarmBaseContainer(img.image.clone()));
                    }
                });
                PushButton(
                    join2("image:warm:", &image.image),
                    label.into(),
                    ButtonKind::Normal,
                    true,
                    warm_act,
                );
                for (prog_idx, program) in image.programs.iter().enumerate() {
                    if is_own_tool(program) {
                        continue;
                    }
                    let p_add = Rc::clone(&p_row);
                    let add_act = edit(&sh, move |s| {
                        if let Some(img) = p_add.storage.discovered_images.get(img_idx)
                            && let Some(prog) = img.programs.get(prog_idx)
                        {
                            s.actions.push(UiAction::StartAddContainer {
                                image: img.image.clone(),
                                program: prog.clone(),
                                has_venus: img.has_venus_core,
                                has_audio: img.has_audio,
                                has_vfs_ro: img.has_vfs_ro,
                            });
                        }
                    });
                    let mut tag = String::with_capacity(11 + image.image.len() + program.len());
                    append_image_add_tag_into(&mut tag, &image.image, program);
                    PushButton(
                        tag,
                        join2("Add ", program),
                        ButtonKind::Normal,
                        true,
                        add_act,
                    );
                }
            });
        }
    });
}
