use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::home_volume::plan_home_volumes;
use cranos_runtime::kernel_system_ui_vr_host_hotpath::{
    append_disk_partition_into, append_nvme_facts_into, append_nvme_namespace_into,
    append_partition_detail_into,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join2;
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::{
    append_free_of_total_gb_into, append_joined_strs_into,
};
use cranos_runtime::system_config::STORE_PATH;
use cranos_shell::controls::{Badge, ButtonKind, Details, Group, SectionTitle};
use cranos_shell::theme::palette;

use crate::files_ui::volume_name;
use crate::storage_bridge::LivePartitionStatus;
use crate::ui::UiAction;
use crate::ui_kit::Shared;

use super::super::hardware::snapshot_store_row;
use super::super::shell::{Rows, SystemTab, SystemViewProps, button, hint, title};
use super::containers::{container_rows, image_rows, kept_card_rows};
use super::labels::{gigabytes, numbered_name, place_name_with};

pub(in crate::system_ui) fn storage_page(props: &Rc<SystemViewProps>, shared: &Shared) {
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
