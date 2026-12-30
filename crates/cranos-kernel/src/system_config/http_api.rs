use alloc::string::String;
use alloc::vec::Vec;
use core::future::{Future, poll_fn};
use core::pin::pin;
use core::task::Poll;

use cranos_runtime::app_config_bridge_hotpath::{
    ConfigDiskRow, ConfigImageRow, ConfigStatusView, ConfigVolumeRow, write_system_config_json,
};
use cranos_runtime::kernel_zim_config_hotpath::{
    ConfigPatchScratch, ContainerActionKind, ContainerUpsertPatch, JsonNullable,
    parse_config_patch, parse_container_action_into,
};
use cranos_runtime::linux_app::Entry;
use cranos_runtime::system_config::STORE_PATH;

use crate::read_later::look_later;
use crate::{ext4, fat32, live_window};

use super::changes::update_and_save_in_place;
use super::containers::{remove_container_entry, upsert_container_entry};
use super::state::snapshot;
use super::storage::storage_snapshot;

/// The answer to `GET /config` and to each change of the settings.
pub async fn status_reply() -> Result<String, String> {
    let mut out = status_json().await;
    out.push('\n');
    Ok(out)
}

async fn status_json() -> String {
    // Overlap FAT32 free-space scan with one batched ext4/home/image look so GET /config
    // completes in a single parallel NVMe pass while the desktop keeps running.
    let mut sizes_fut = pin!(fat32::sizes_later());
    let mut scan_fut = pin!(look_later(|| {
        (
            ext4::discover_container_images(),
            storage_snapshot(Vec::new(), fat32::Sizes::default()),
        )
    }));
    let mut sizes = None;
    let mut scanned = None;
    poll_fn(|cx| {
        if sizes.is_none()
            && let Poll::Ready(v) = sizes_fut.as_mut().poll(cx)
        {
            sizes = Some(v);
        }
        if scanned.is_none()
            && let Poll::Ready(v) = scan_fut.as_mut().poll(cx)
        {
            scanned = Some(v);
        }
        if sizes.is_some() && scanned.is_some() {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    })
    .await;
    let sizes = sizes.unwrap_or_default();
    let (images, mut storage) = scanned.unwrap_or_default();
    storage.esp_free_mib = sizes.esp_free.map(|b| b >> 20);
    storage.captures_root = crate::vr_captures::storage_root(&sizes);
    storage.writable_volumes = sizes.data;
    storage.discovered_images = images;
    let cfg = snapshot();
    let catalog = live_window::catalog();
    let dock_apps = cfg.dock.programs();
    let active_layouts = crate::keyboard::layouts();
    let found_zone = crate::local_time::found_zone();

    let est_cap = 1536
        + catalog.len() * 384
        + storage.discovered_images.len() * 192
        + storage.disks.len() * 128
        + storage.volumes.len() * 192;
    let mut out = String::with_capacity(est_cap);
    let mut scratch = String::with_capacity(96);
    write_system_config_json(
        &mut out,
        &mut scratch,
        ConfigStatusView {
            store_path: STORE_PATH,
            cfg: &cfg,
            dock_apps: &dock_apps,
            catalog: &catalog,
            found_zone,
            active_layouts: &active_layouts,
            captures_root: storage.captures_root.as_deref(),
            esp_free_mib: storage.esp_free_mib,
            esp_total_mib: storage.esp_total_mib,
            writable_volumes: &storage.writable_volumes,
            discovered_images: storage.discovered_images.iter().map(|img| ConfigImageRow {
                image: &img.image,
                path: &img.path,
                size_mib: img.size_mib,
                programs: &img.programs,
                has_home: img.has_home,
                has_audio: img.has_audio,
                has_vfs_ro: img.has_vfs_ro,
                has_venus_core: img.has_venus_core,
                has_vr_audio: img.has_vr_audio,
            }),
            disks: storage.disks.iter().map(|d| ConfigDiskRow {
                disk_idx: d.disk_idx,
                model: &d.model,
                nsid: d.nsid,
                sector_size: d.sector_size,
                size_mib: d.size_mib,
                pci_loc: d.pci_loc,
            }),
            volumes: storage.volumes.iter().map(|v| ConfigVolumeRow {
                id_hex: &v.id_hex,
                kind: v.kind,
                disk_idx: v.disk_idx,
                gpt_part: v.gpt_part,
                file_path: v.file_path.as_deref(),
                location: &v.location,
                short_name: &v.short_name,
                size_mib: v.size_mib,
                duplicate: v.duplicate,
                bound_apps: &v.bound_apps,
            }),
        },
    );
    out
}

/// Applies a validated JSON update to `/esp/CRANCFG.DAT` and syncs live VR runtime state.
pub fn apply_json_patch(body: &str) -> Result<(), String> {
    let mut scratch = ConfigPatchScratch::new();
    let patch = parse_config_patch(body, &mut scratch).map_err(|e| e.into_message())?;
    update_and_save_in_place(|cfg| patch.apply(&scratch, cfg))?;
    Ok(())
}

/// Applies `POST /config/containers` (`{"action":"upsert"|"remove", ...}`) directly to
/// `/esp/EFI/cranos/LINUX.CFG` with live reload.
pub fn apply_container_json(body: &str) -> Result<(), String> {
    let mut patch = ContainerUpsertPatch::default();
    match parse_container_action_into(body, &mut patch)? {
        ContainerActionKind::Remove { index } => {
            remove_container_entry(index)?;
            Ok(())
        }
        ContainerActionKind::Upsert => {
            let index = patch.index;
            let catalog = live_window::catalog();
            let existing = index.and_then(|i| catalog.get(i));
            let image = patch
                .image
                .or_else(|| existing.map(|e| String::from(e.image())))
                .ok_or_else(|| String::from("missing 'image'"))?;
            let program = patch
                .program
                .or_else(|| existing.map(|e| String::from(e.program())))
                .ok_or_else(|| String::from("missing 'program'"))?;
            let label = patch
                .label
                .or_else(|| existing.map(|e| e.label.clone()))
                .ok_or_else(|| String::from("missing 'label'"))?;
            let web = patch.web.unwrap_or_else(|| existing.is_some_and(|e| e.web));
            let audio = patch
                .audio
                .unwrap_or_else(|| existing.is_some_and(|e| e.audio));
            let vfs_ro = patch
                .vfs_ro
                .unwrap_or_else(|| existing.is_some_and(|e| e.vfs_ro));
            let allow_grants = patch
                .allow_grants
                .unwrap_or_else(|| existing.is_none_or(|e| e.allow_grants));
            let share_group = match patch.share_group {
                JsonNullable::Absent => existing.and_then(|e| e.share_group.clone()),
                JsonNullable::Null => None,
                JsonNullable::Value(val) => val,
            };
            let mounts = match patch.mounts {
                None => existing.map_or_else(Vec::new, |e| e.mounts.clone()),
                Some(parsed) => parsed,
            };
            let render = match patch.render {
                JsonNullable::Absent => existing.and_then(|e| e.render),
                JsonNullable::Null => None,
                JsonNullable::Value(val) => val,
            };
            let nvenc = patch
                .nvenc
                .unwrap_or_else(|| existing.is_some_and(|e| e.nvenc));
            let vrbus = patch
                .vrbus
                .unwrap_or_else(|| existing.is_some_and(|e| e.vrbus));
            let openvr = match patch.openvr {
                JsonNullable::Absent => existing.and_then(|e| e.openvr),
                JsonNullable::Null => None,
                JsonNullable::Value(val) => val,
            };
            let home = match patch.home_id {
                JsonNullable::Absent => existing.and_then(|e| e.home),
                JsonNullable::Null => None,
                JsonNullable::Value(val) => val,
            };
            let home_dir = match patch.home_dir {
                JsonNullable::Absent => existing.and_then(|e| e.home_dir.clone()),
                JsonNullable::Null => None,
                JsonNullable::Value(val) => val,
            };
            let effective_home = if home_dir.is_some() { None } else { home };
            let memory_mib = patch
                .memory_mib
                .unwrap_or_else(|| existing.map_or(0, |e| e.memory_mib));
            let vcpus = patch
                .vcpus
                .unwrap_or_else(|| existing.map_or(0, |e| e.vcpus));
            let keep_memory = patch
                .keep_memory
                .unwrap_or_else(|| existing.is_none_or(|e| e.keep_memory));
            let extra = existing.and_then(|e| e.extra);
            let vr_grant = existing.and_then(|e| e.vr_grant);
            let clipboard_policy = existing.map(|e| e.clipboard_policy).unwrap_or_default();
            drop(catalog);

            let entry = Entry::new(
                image,
                program,
                label,
                web,
                audio,
                vfs_ro,
                effective_home,
                render,
                nvenc,
                vrbus,
                openvr,
                extra,
                vr_grant,
                memory_mib,
                vcpus,
            )
            .and_then(|e| e.with_policy(allow_grants, mounts, share_group))
            .map(|e| {
                e.with_clipboard_policy(clipboard_policy)
                    .with_keep_memory(keep_memory)
            })
            .and_then(|e| e.with_home_dir(home_dir))
            .map_err(String::from)?;
            upsert_container_entry(index, entry)?;
            Ok(())
        }
    }
}
