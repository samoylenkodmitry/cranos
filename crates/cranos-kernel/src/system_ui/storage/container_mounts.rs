use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::block_volume::Id;
use cranos_runtime::home_volume::{
    HomeNoticeSeverity, plan_ui_home_volumes, volume_of_home_dir_str,
};
use cranos_runtime::kernel_system_ui_vr_host_hotpath::{
    append_home_dir_path_into, append_saved_as_label_into, append_saved_home_label_into,
    append_volume_choice_label_into,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{format_paren_count, join_u64, join3};
use cranos_runtime::vfs_bridge::{ContainerMount, MAX_CONTAINER_MOUNTS, MountMode};
use cranos_shell::controls::{Group, IconButton, SectionTitle};
use cranos_shell::icons::Symbol;

use crate::ui::ContainerEditorDraft;
use crate::ui_kit::{PopUp, Shared, choice};

use super::super::shell::{Rows, SystemViewProps, draft};
use super::labels::{numbered_name, place_name_with};

pub(super) fn container_mounts_and_home_sections(
    d: &Rc<ContainerEditorDraft>,
    props: &Rc<SystemViewProps>,
    shared: &Shared,
) {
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
