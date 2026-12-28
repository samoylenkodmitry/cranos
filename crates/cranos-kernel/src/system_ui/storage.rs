use alloc::borrow::Cow;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::app_model::is_own_tool;
use cranos_runtime::block_volume::Id;
use cranos_runtime::clipboard::ClipboardPolicy;
use cranos_runtime::home_volume::{
    HomeNoticeSeverity, HomeVolumePlan, plan_home_volumes, plan_ui_home_volumes,
    volume_of_home_dir_str,
};
use cranos_runtime::kernel_system_ui_vr_host_hotpath::{
    append_container_summary_detail_into, append_disk_partition_into, append_home_dir_path_into,
    append_nvme_facts_into, append_nvme_namespace_into, append_partition_detail_into,
    append_saved_as_label_into, append_saved_home_label_into, append_u64_suffix_into,
    append_volume_choice_label_into,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{format_paren_count, join_u64, join2, join3};
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::{
    append_container_stale_detail_into, append_free_of_total_gb_into, append_image_add_tag_into,
    append_image_detail_into, append_joined_strs_into, append_numbered_volume_name_into,
};
use cranos_runtime::linux_app::{Entry, OpenVrRuntime};
use cranos_runtime::render::Backend;
use cranos_runtime::storage_service::FsKind;
use cranos_runtime::system_config::{
    BootApp, LaunchPersistence, STORE_PATH, container_key, container_key_eq,
};
use cranos_runtime::ui_frame_hotpath::{write_gigabytes_into, write_prefixed_u64_into};
use cranos_runtime::vfs_bridge::{ContainerMount, MAX_CONTAINER_MOUNTS, MountMode};
use cranos_shell::controls::{
    Badge, ButtonKind, Details, Group, IconButton, PageTitle, PushButton, SectionTitle, Switch,
    TextField,
};
use cranos_shell::icons::Symbol;
use cranos_shell::theme::palette;
use cranpose::prelude::*;

use crate::desktop::InputTarget;
use crate::files_ui::volume_name;
use crate::storage_bridge::LivePartitionStatus;
use crate::system_config::{ConfigChange, StorageSnapshot};
use crate::ui::{ContainerEditorDraft, UiAction};
use crate::ui_kit::{PopUp, Shared, choice, edit, type_into};

use super::hardware::snapshot_store_row;
use super::shell::{Rows, SystemTab, SystemViewProps, button, draft, hint, title};

fn gigabytes(mib: u64) -> String {
    let mut out = String::with_capacity(16);
    write_gigabytes_into(&mut out, mib);
    out
}

pub(super) fn storage_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    let sh = Rc::clone(shared);
    title(SystemTab::Storage, move || {
        button(
            &sh,
            "storage:rescan",
            "Rescan",
            ButtonKind::Normal,
            UiAction::RefreshStorage,
        )
    });

    kept_card_rows(shared);
    container_rows(props, shared);
    image_rows(props, shared);

    let service = Rc::new(crate::storage_bridge::snapshot_status());
    SectionTitle("Saved by CranOS".into());
    let (p_saved, svc_saved) = (Rc::clone(props), Rc::clone(&service));
    Group(move || {
        let rows = Rows::default();
        match &p_saved.storage.captures_root {
            Some(root) => {
                let volume = place_name_with(root, &svc_saved.partitions);
                rows.value("Screenshots", join2("Pictures on ", &volume));
                rows.value("Recordings", join2("Videos on ", &volume));
            }
            None => rows.row(
                "Screenshots stay in memory until the restart",
                "Attach a FAT32 disk with the name CRANOS_DATA, or keep 128 MB free on the boot volume.",
                || Badge("Not saved".into(), palette().orange),
            ),
        }
        snapshot_store_row(&rows);
    });

    SectionTitle("Volumes".into());
    let (p_vol, sh, svc_vol) = (Rc::clone(props), Rc::clone(shared), Rc::clone(&service));
    Group(move || {
        let st = &p_vol.storage;
        let rows = Rows::default();
        let running = svc_vol.state != "stopped";
        let sh_svc = Rc::clone(&sh);
        let state = match svc_vol.state {
            "ready" => "Programs and Files can use them.",
            "starting" => "They open now.",
            "unmounting" => "They close now.",
            _ => "They are closed.",
        };
        rows.row("Linux and Windows disks", state, move || {
            if running {
                button(
                    &sh_svc,
                    "storage:stop",
                    "Eject All",
                    ButtonKind::Normal,
                    UiAction::StopStorageService,
                );
            } else {
                button(
                    &sh_svc,
                    "storage:start",
                    "Open",
                    ButtonKind::Primary,
                    UiAction::StartStorageService,
                );
            }
        });
        let (closed_val, closed_msg) = crate::storage_bridge::closed_state();
        if let Some(why) = closed_msg {
            if closed_val.can_allow_writes_on_other_disks() {
                let sh_allow = Rc::clone(&sh);
                rows.row("Disks are read-only", why, move || {
                    button(
                        &sh_allow,
                        "storage:allow-writes",
                        "Use Other Disks",
                        ButtonKind::Normal,
                        UiAction::AllowWritesWithFaultedDisk,
                    );
                });
            } else {
                rows.warning_note(why);
            }
        }
        if let (Some(free), Some(total)) = (st.esp_free_mib, st.esp_total_mib) {
            let mut text_buf = String::with_capacity(32);
            append_free_of_total_gb_into(&mut text_buf, free, total);
            rows.value("Boot Volume", text_buf);
        }
        for w in &st.writable_volumes {
            let name = if w.label.is_empty() {
                volume_name("data")
            } else {
                w.label.as_str()
            };
            let mut free = String::with_capacity(32);
            append_free_of_total_gb_into(&mut free, w.free_bytes >> 20, w.total_bytes >> 20);
            let mut place = String::with_capacity(24);
            append_disk_partition_into(&mut place, true, w.disk_idx, w.part_num);
            rows.row(name, place, move || hint(&free));
        }
        // The row above has the boot volume in use.
        let home_plan = plan_home_volumes(&crate::system_config::home_volume_candidates(), 0);
        let shown = |p: &&LivePartitionStatus| !(p.vol == "esp0" && st.esp_free_mib.is_some());
        for p in svc_vol.partitions.iter().filter(shown) {
            let (color, state) = match (p.rw, p.owner) {
                (true, "storage_service") => (palette().green, "Read and write"),
                (true, _) => (palette().orange, "Read and write"),
                (false, _) => (palette().gray, "Read only"),
            };
            let mut detail = String::with_capacity(48 + p.fs.len());
            append_partition_detail_into(&mut detail, p.mib, p.disk, p.part, p.esp, &p.fs);
            let name = numbered_name(&p.vol, &svc_vol.partitions);
            rows.row(name, detail, move || Badge(state.into(), color));
            if (p.fs == "ntfs3" || p.fs == "ntfs")
                && !p.rw
                && let Some(why) = home_plan
                    .ranked
                    .iter()
                    .find(|v| v.vol.eq_ignore_ascii_case(&p.vol))
                    .and_then(|v| v.read_only_reason.as_deref())
            {
                rows.warning_note(why);
            }
        }
    });

    SectionTitle("Disks".into());
    let p_disks = Rc::clone(props);
    Group(move || {
        let rows = Rows::default();
        if p_disks.storage.disks.is_empty() {
            rows.note("No NVMe disk was found.");
        }
        for d in &p_disks.storage.disks {
            rows.value(d.model.trim(), gigabytes(d.size_mib));
        }
    });

    SectionTitle("Homes of Containers".into());
    let p_homes = Rc::clone(props);
    Group(move || {
        let rows = Rows::default();
        if p_homes.storage.volumes.is_empty() {
            rows.note("No home volume was found. The page of a container can also save the files in a folder.");
        }
        for v in &p_homes.storage.volumes {
            let mut owners = String::with_capacity(
                v.bound_apps
                    .iter()
                    .map(|s| s.len() + 2)
                    .sum::<usize>()
                    .max(12),
            );
            append_joined_strs_into(
                &mut owners,
                v.bound_apps.iter().map(String::as_str),
                ", ",
                "not in use",
            );
            let duplicate = v.duplicate;
            let size = gigabytes(v.size_mib);
            rows.row(v.short_name.clone(), owners, move || {
                if duplicate {
                    Badge("Copy of another home".into(), palette().red);
                }
                hint(&size);
            });
        }
    });
    storage_details(Rc::clone(props));
}

fn storage_details(props: Rc<SystemViewProps>) {
    Details("storage:details".into(), move || {
        let p_det = Rc::clone(&props);
        Group(move || {
            let st = &p_det.storage;
            let rows = Rows::default();
            if let Some(root) = &st.captures_root {
                rows.value("Screenshots", join2(root, "/Pictures/Screenshots"));
                rows.value("Recordings", join2(root, "/Videos/Recordings"));
            }
            rows.value("Settings file", STORE_PATH);
            rows.value("Container list", "/esp/EFI/cranos/LINUX.CFG");
            for d in &st.disks {
                let (bus, slot, function) = d.pci_loc;
                let mut place = String::with_capacity(24);
                append_nvme_namespace_into(&mut place, d.disk_idx, d.nsid);
                let mut facts = String::with_capacity(d.model.trim().len() + 44);
                append_nvme_facts_into(
                    &mut facts,
                    d.model.trim(),
                    d.sector_size,
                    bus,
                    slot,
                    function,
                );
                rows.row(place, facts, || {});
            }
            for v in &st.volumes {
                rows.row(v.location.clone(), join2("home volume ", &v.id_hex), || {});
            }
            for entry in crate::live_window::catalog().iter() {
                if let Some(dir) = &entry.home_dir {
                    rows.row(dir.clone(), join2("home of ", &entry.label), || {});
                }
            }
        });
    });
}

fn numbered_name(vol: &str, partitions: &[LivePartitionStatus]) -> String {
    let kind = volume_name(vol);
    let same_kind = partitions
        .iter()
        .filter(|other| volume_name(&other.vol) == kind)
        .count();
    let mut out = String::with_capacity(kind.len() + 8);
    append_numbered_volume_name_into(&mut out, kind, vol, same_kind);
    out
}

fn place_name_with(path: &str, partitions: &[LivePartitionStatus]) -> String {
    let path = path.trim_matches('/');
    let (vol, folder) = path.split_once('/').unwrap_or((path, ""));
    let vol = numbered_name(vol.trim_end_matches(':'), partitions);
    match folder.rsplit('/').next() {
        // The folder of CranOS is no place that a person knows.
        Some(name) if !name.is_empty() && !folder.eq_ignore_ascii_case("cranos") => {
            join3(name, " on ", &vol)
        }
        _ => vol,
    }
}

fn home_name<'a>(
    entry: &Entry,
    store: &'a StorageSnapshot,
    home_plan: &HomeVolumePlan,
) -> Cow<'a, str> {
    if let Some(dir) = &entry.home_dir {
        let vol = volume_of_home_dir_str(dir);
        let read_only = vol.is_some_and(|v| home_plan.is_read_only_vol(v));
        let fs = vol.and_then(|v| home_plan.fs_of_vol(v));
        let on_ntfs = home_plan.is_ntfs_home_dir(dir);
        return Cow::Borrowed(match (fs, on_ntfs, read_only) {
            (_, true, true) => "saved home on NTFS (read-only)",
            (_, true, false) => "saved home on NTFS",
            (Some(FsKind::Ext4), false, true) => "saved home on ext4 (read-only)",
            (Some(FsKind::Ext4), false, false) => "saved home on ext4",
            (_, false, true) => "saved home (read-only)",
            (_, false, false) => "saved home",
        });
    }
    let Some(id) = entry.home else {
        return Cow::Borrowed("temporary home");
    };
    let hex_buf = id.to_hex_buf();
    let hex = core::str::from_utf8(&hex_buf).unwrap_or("");
    let found = store.volumes.iter().find(|v| v.id_hex == hex);
    found.map_or(Cow::Borrowed("home volume is missing"), |v| {
        Cow::Owned(join2("home on ", &v.short_name))
    })
}

fn kept_card_rows(shared: &Shared) {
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

fn container_rows(props: &Rc<SystemViewProps>, shared: &Shared) {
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

fn image_rows(props: &Rc<SystemViewProps>, shared: &Shared) {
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

pub(super) fn container_page(
    d: &Rc<ContainerEditorDraft>,
    props: &Rc<SystemViewProps>,
    shared: &Shared,
) {
    let name = if d.index.is_some() {
        "Edit Container"
    } else {
        "Add Container"
    };
    let (sh, index) = (Rc::clone(shared), d.index);
    PageTitle(name.into(), move || {
        if let Some(index) = index {
            button(
                &sh,
                "container:remove",
                "Remove Container",
                ButtonKind::Destructive,
                UiAction::RemoveContainer(index),
            );
        }
        button(
            &sh,
            "container:cancel",
            "Cancel",
            ButtonKind::Normal,
            UiAction::CancelContainerEditor,
        );
        button(
            &sh,
            "container:save",
            "Save",
            ButtonKind::Primary,
            UiAction::SaveContainerDraft,
        );
    });
    let (dr, sh) = (Rc::clone(d), Rc::clone(shared));
    let typing = props.cursor_in(InputTarget::ContainerLabel);
    Group(move || {
        let rows = Rows::default();
        let (dr_lbl, sh2) = (Rc::clone(&dr), Rc::clone(&sh));
        rows.row("Name", "", move || {
            let focus = type_into(&sh2, InputTarget::ContainerLabel);
            TextField(
                "container:label".into(),
                None,
                dr_lbl.label.clone(),
                "Name in the launcher".into(),
                typing,
                Modifier::empty().width(280.0),
                focus,
            );
        });
        rows.value("Program", join3(&dr.program, " in ", &dr.image));
        let (sh2, now, direct_gpu) = (
            Rc::clone(&sh),
            dr.memory_mib,
            dr.render == Some(Backend::DirectGpu),
        );
        let layout = crate::tools::template_size();
        let common_mem = (!direct_gpu && !crate::svm::GUEST_TOOLS.is_empty() && layout.1 >= 2)
            .then_some(layout.0);
        let mut mem_detail = String::with_capacity(64);
        cranos_runtime::linux_base::write_memory_setting_detail_into(
            now,
            common_mem,
            &mut mem_detail,
        );
        rows.row("Memory", mem_detail, move || {
            let choices = [0usize, 512, 1344, 2048, 4096, 6144, 8192].map(|mib| {
                let label = if mib == 0 {
                    String::from("Automatic")
                } else {
                    let mut s = String::with_capacity(12);
                    append_u64_suffix_into(&mut s, mib as u64, " MB");
                    s
                };
                choice(label, now == mib, draft(&sh2, move |d| d.memory_mib = mib))
            });
            PopUp(&sh2, "container:memory", "Memory", choices.into());
        });
        let (sh2, now) = (Rc::clone(&sh), dr.vcpus);
        rows.row("Processor cores", "", move || {
            let choices = [0usize, 1, 2, 4, 6, 8].map(|n| {
                let label = if n == 0 {
                    String::from("Automatic")
                } else {
                    join_u64("", n as u64)
                };
                choice(label, now == n, draft(&sh2, move |d| d.vcpus = n))
            });
            PopUp(&sh2, "container:cores", "Processor cores", choices.into());
        });
        let (sh2, now) = (Rc::clone(&sh), dr.render);
        rows.row("Graphics", "", move || {
            let choices = [
                ("Processor", None),
                ("Venus GPU", Some(Backend::Venus)),
                ("Direct GPU", Some(Backend::DirectGpu)),
            ];
            let choices = choices.map(|(label, backend)| {
                let pick = draft(&sh2, move |d| {
                    d.render = backend;
                    if backend != Some(Backend::Venus) {
                        d.nvenc = false;
                        d.vrbus = false;
                        if d.vr_grant.is_none() {
                            d.openvr = None;
                        }
                    }
                });
                choice(label, now == backend, pick)
            });
            PopUp(&sh2, "container:graphics", "Graphics", choices.into());
        });
    });

    SectionTitle("Access".into());
    let (dr, sh) = (Rc::clone(d), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        let toggle = |change: fn(&mut ContainerEditorDraft)| draft(&sh, change);
        rows.switch_static(
            "container:web",
            "Network",
            "",
            dr.web,
            toggle(|d| {
                d.web = !d.web;
                if !d.web {
                    d.extra = None;
                }
            }),
        );
        rows.switch_static(
            "container:audio",
            "Sound",
            "",
            dr.audio,
            toggle(|d| d.audio = !d.audio),
        );
        rows.switch_static(
            "container:files",
            "Read the files of CranOS",
            "The container cannot change them.",
            dr.vfs_ro,
            toggle(|d| d.vfs_ro = !d.vfs_ro),
        );
        rows.switch_static(
            "container:grants",
            "Open files from the Files app",
            "",
            dr.allow_grants,
            toggle(|d| d.allow_grants = !d.allow_grants),
        );
        let auto = dr.clipboard_policy == ClipboardPolicy::Auto;
        rows.switch_static(
            "container:clipboard",
            "Read the clipboard without a question",
            "",
            auto,
            toggle(|d| {
                let auto = d.clipboard_policy == ClipboardPolicy::Auto;
                d.clipboard_policy = if auto {
                    ClipboardPolicy::Manual
                } else {
                    ClipboardPolicy::Auto
                };
            }),
        );
        rows.switch_static(
            "container:shared",
            "Share the session with other apps",
            "",
            dr.share_group.is_some(),
            toggle(|d| {
                d.share_group = if d.share_group.is_some() {
                    None
                } else {
                    Some("desktop".into())
                };
            }),
        );
        let why = if dr.share_group.is_some() || !dr.mounts.is_empty() {
            "CranOS cannot keep the programs of a shared session or with a folder yet."
        } else {
            "Off: CranOS never saves the memory of the program. Each start is new and takes longer."
        };
        rows.switch_static(
            "container:keep-memory",
            "Keep programs after a close",
            why,
            dr.keep_memory,
            toggle(|d| {
                d.keep_memory = !d.keep_memory;
            }),
        );
        if dr.render == Some(Backend::Venus) {
            rows.switch_static(
                "container:nvenc",
                "Video encoder",
                "NVENC of the graphics card",
                dr.nvenc,
                toggle(|d| {
                    d.nvenc = !d.nvenc;
                    if !d.nvenc {
                        d.vrbus = false;
                        d.openvr = None;
                    }
                }),
            );
            rows.switch_static(
                "container:vr",
                "Virtual reality headset",
                "",
                dr.vrbus,
                toggle(|d| {
                    d.vrbus = !d.vrbus;
                    if d.vrbus {
                        d.nvenc = true;
                        d.audio = true;
                        d.vr_grant = None;
                    } else if d.vr_grant.is_none() {
                        d.openvr = None;
                    }
                }),
            );
        }
        if dr.vrbus || dr.vr_grant.is_some() {
            let (sh2, now) = (Rc::clone(&sh), dr.openvr);
            rows.row("OpenVR runtime", "", move || {
                let choices = [
                    ("None", None),
                    ("OpenComposite", Some(OpenVrRuntime::OpenComposite)),
                    ("SteamVR", Some(OpenVrRuntime::SteamVr)),
                ];
                let choices = choices.map(|(label, rt)| {
                    choice(label, now == rt, draft(&sh2, move |d| d.openvr = rt))
                });
                PopUp(&sh2, "container:openvr", "OpenVR runtime", choices.into());
            });
        }
    });

    let partitions = Rc::new(crate::storage_bridge::snapshot_status().partitions);
    SectionTitle(format_paren_count(
        "Folders",
        d.mounts.len(),
        &join_u64(" of ", MAX_CONTAINER_MOUNTS as u64),
    ));
    let (dr, sh, p_shares, parts_mnt) = (
        Rc::clone(d),
        Rc::clone(shared),
        Rc::clone(props),
        Rc::clone(&partitions),
    );
    Group(move || {
        let rows = Rows::default();
        for (index, mount) in dr.mounts.iter().enumerate() {
            let (sh2, now) = (Rc::clone(&sh), mount.mode);
            rows.row(
                place_name_with(&mount.host_path, &parts_mnt),
                join3(
                    "The program sees it as Host/",
                    &mount.alias,
                    " in its home.",
                ),
                move || {
                    let modes = [
                        ("Read only", MountMode::ReadOnly),
                        ("Copy on write", MountMode::CopyOnWrite),
                        ("Read and write", MountMode::ReadWrite),
                    ];
                    let choices = modes.map(|(label, mode)| {
                        let pick = draft(&sh2, move |d| {
                            if let Some(mount) = d.mounts.get_mut(index) {
                                mount.mode = mode;
                            }
                        });
                        choice(label, now == mode, pick)
                    });
                    PopUp(
                        &sh2,
                        &join_u64("mount:mode:", index as u64),
                        "Access",
                        choices.into(),
                    );
                    let remove = draft(&sh2, move |d| {
                        if index < d.mounts.len() {
                            d.mounts.remove(index);
                        }
                    });
                    IconButton(
                        join_u64("mount:remove:", index as u64),
                        "Remove the folder".into(),
                        Symbol::Trash,
                        false,
                        true,
                        remove,
                    );
                },
            );
        }
        if dr.mounts.is_empty() {
            rows.note("The container sees only its own home. Add a folder to share it.");
        }
        let taken = |share: &ContainerMount| {
            dr.mounts
                .iter()
                .any(|m| m.alias == share.alias || m.host_path == share.host_path)
        };
        let mut free_indices = Vec::with_capacity(p_shares.storage.shares.len());
        for (i, share) in p_shares.storage.shares.iter().enumerate() {
            if !taken(share) {
                free_indices.push(i);
            }
        }
        if dr.mounts.len() < MAX_CONTAINER_MOUNTS && !free_indices.is_empty() {
            let (sh2, p_add, parts_add) =
                (Rc::clone(&sh), Rc::clone(&p_shares), Rc::clone(&parts_mnt));
            rows.row("Add a folder", "", move || {
                let mut choices = Vec::with_capacity(free_indices.len());
                for &s_idx in &free_indices {
                    let Some(share) = p_add.storage.shares.get(s_idx) else {
                        continue;
                    };
                    let label = place_name_with(&share.host_path, &parts_add);
                    let p_click = Rc::clone(&p_add);
                    let add = draft(&sh2, move |d| {
                        if let Some(sh_item) = p_click.storage.shares.get(s_idx)
                            && d.mounts.len() < MAX_CONTAINER_MOUNTS
                            && !d.mounts.iter().any(|m| m.alias == sh_item.alias)
                        {
                            d.mounts.push(sh_item.clone());
                        }
                    });
                    choices.push(choice(label, false, add));
                }
                PopUp(&sh2, "mount:add", "Add a folder", choices);
            });
        }
    });

    SectionTitle("Home".into());
    let (dr, sh, p_vols, parts_home) = (
        Rc::clone(d),
        Rc::clone(shared),
        Rc::clone(props),
        Rc::clone(&partitions),
    );
    Group(move || {
        let rows = Rows::default();
        let home_plan = Rc::new(plan_ui_home_volumes(
            &crate::system_config::home_volume_candidates(),
        ));
        let (plan_for_row, dr_row, sh_row, p_vols_row, parts_row) = (
            Rc::clone(&home_plan),
            Rc::clone(&dr),
            Rc::clone(&sh),
            Rc::clone(&p_vols),
            Rc::clone(&parts_home),
        );
        rows.row(
            "Files of the user",
            "A saved home keeps logins and documents after the container closes. ext4 is offered first because its journal repairs itself after a power cut.",
            move || {
                let set = |home: Option<Id>, dir: Option<String>| {
                    draft(&sh_row, move |d| {
                        d.home = home;
                        d.home_dir = dir.clone();
                    })
                };
                let mut choices = Vec::with_capacity(8 + p_vols_row.storage.volumes.len());
                for v in plan_for_row.ranked.iter().filter(|v| v.writable).take(6) {
                    let mut dir = String::with_capacity(15 + v.vol.len() + dr_row.program.len());
                    append_home_dir_path_into(&mut dir, &v.vol, &dr_row.program);
                    let on = dr_row.home_dir.as_deref() == Some(dir.as_str());
                    let numbered = numbered_name(&v.vol, &parts_row);
                    let fs_tag = plan_for_row.picker_fs_tag(v);
                    let mut label = String::with_capacity(12 + numbered.len() + fs_tag.len());
                    append_saved_home_label_into(&mut label, &numbered, fs_tag);
                    choices.push(choice(label, on, set(None, Some(dir))));
                }
                if let Some(dir) = &dr_row.home_dir
                    && !choices.iter().any(|c| c.on)
                {
                    let ro = volume_of_home_dir_str(dir)
                        .is_some_and(|vol| plan_for_row.is_read_only_vol(vol));
                    let place = place_name_with(dir, &parts_row);
                    let mut label = String::with_capacity(24 + place.len());
                    append_saved_as_label_into(&mut label, &place, ro);
                    choices.push(choice(label, true, set(None, Some(dir.clone()))));
                }
                for v in p_vols_row.storage.volumes.iter().filter(|v| !v.duplicate) {
                    if let Some(id) = Id::parse(&v.id_hex) {
                        let on = dr_row.home == Some(id) && dr_row.home_dir.is_none();
                        let mut label =
                            String::with_capacity(v.short_name.len() + 20 + v.kind.len());
                        append_volume_choice_label_into(
                            &mut label,
                            &v.short_name,
                            v.size_mib,
                            v.kind,
                        );
                        choices.push(choice(label, on, set(Some(id), None)));
                    }
                }
                choices.push(choice(
                    "Temporary",
                    dr_row.home.is_none() && dr_row.home_dir.is_none(),
                    set(None, None),
                ));
                PopUp(&sh_row, "container:home", "Home", choices);
            },
        );
        if let Some(notice) = home_plan.settings_notice(dr.home_dir.as_deref()) {
            match notice.severity {
                HomeNoticeSeverity::Warning => rows.warning_note(notice.text),
                HomeNoticeSeverity::Info => rows.note(notice.text),
            }
        }
    });
}
