use alloc::borrow::Cow;
use alloc::string::String;

use cranos_runtime::home_volume::{HomeVolumePlan, volume_of_home_dir_str};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{join2, join3};
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::append_numbered_volume_name_into;
use cranos_runtime::linux_app::Entry;
use cranos_runtime::storage_service::FsKind;
use cranos_runtime::ui_frame_hotpath::write_gigabytes_into;

use crate::files_ui::volume_name;
use crate::storage_bridge::LivePartitionStatus;
use crate::system_config::StorageSnapshot;

pub(super) fn gigabytes(mib: u64) -> String {
    let mut out = String::with_capacity(16);
    write_gigabytes_into(&mut out, mib);
    out
}

pub(super) fn numbered_name(vol: &str, partitions: &[LivePartitionStatus]) -> String {
    let kind = volume_name(vol);
    let same_kind = partitions
        .iter()
        .filter(|other| volume_name(&other.vol) == kind)
        .count();
    let mut out = String::with_capacity(kind.len() + 8);
    append_numbered_volume_name_into(&mut out, kind, vol, same_kind);
    out
}

pub(super) fn place_name_with(path: &str, partitions: &[LivePartitionStatus]) -> String {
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

pub(super) fn home_name<'a>(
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
