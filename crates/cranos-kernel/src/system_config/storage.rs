use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::capture_storage::WritableVolumeInfo;
use cranos_runtime::home_volume::HomeVolumeCandidate;
use cranos_runtime::kernel_cfg_winbase_hotpath::{
    format_home_share_alias, format_indexed_mount_name, format_indexed_mount_path,
    format_vol_home_mount_path, write_vol_home_dir_into,
};
use cranos_runtime::storage_service::{FsKind, PartitionOwner};
use cranos_runtime::vfs_bridge::{ContainerMount, MountMode};
use cranos_runtime::windows_disk::WindowsDisk;

use crate::ext4::DiscoveredContainerImage;
use crate::guest_volume::discover_all_homes;
use crate::{ext4, fat32, live_window, nvme};

#[derive(Clone, Debug)]
pub struct DiskEntry {
    pub disk_idx: usize,
    pub model: String,
    pub nsid: u32,
    pub sector_size: usize,
    pub size_mib: u64,
    pub pci_loc: (u8, u8, u8),
}

#[derive(Clone, Debug)]
pub struct VolumeEntry {
    pub id_hex: String,
    pub kind: &'static str,
    pub disk_idx: usize,
    pub gpt_part: Option<usize>,
    pub file_path: Option<String>,
    pub location: String,
    pub short_name: String,
    pub size_mib: u64,
    pub duplicate: bool,
    pub bound_apps: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct StorageSnapshot {
    pub disks: Vec<DiskEntry>,
    pub volumes: Vec<VolumeEntry>,
    pub discovered_images: Vec<DiscoveredContainerImage>,
    pub writable_volumes: Vec<WritableVolumeInfo>,
    pub esp_free_mib: Option<u64>,
    pub esp_total_mib: Option<u64>,
    pub captures_root: Option<String>,
    /// Folders that a container can get.
    pub shares: Vec<ContainerMount>,
}

// The home folders and the volumes of this computer. A container reads them and writes nothing.
fn share_folders() -> Vec<ContainerMount> {
    let ext4_vols = ext4::volume_count();
    let ntfs_vols = crate::ntfs::volume_count();
    let mut mounts = Vec::with_capacity(ext4_vols + ntfs_vols + 5);
    let mut push_valid = |alias: String, host_path: String| {
        let mount = ContainerMount {
            alias,
            host_path,
            mode: MountMode::ReadOnly,
        };
        // The catalog has no form for some names, for example a name with a space.
        if mount.validate().is_ok() {
            mounts.push(mount);
        }
    };
    let mut homes = 0usize;
    let mut dir_path = String::with_capacity(16);
    for volume in 0..ext4_vols {
        write_vol_home_dir_into(&mut dir_path, volume);
        if let Ok(entries) = ext4::list_dir(&dir_path) {
            for entry in entries {
                if entry.is_dir
                    && !entry.name.starts_with('.')
                    && entry.name != "lost+found"
                    && homes < 4
                {
                    homes += 1;
                    push_valid(
                        format_home_share_alias(homes),
                        format_vol_home_mount_path(volume, &entry.name),
                    );
                }
            }
        }
        push_valid(
            format_indexed_mount_name("vol", volume),
            format_indexed_mount_path("vol", volume),
        );
    }
    for i in 0..ntfs_vols {
        push_valid(
            format_indexed_mount_name("ntfs", i),
            format_indexed_mount_path("ntfs", i),
        );
    }
    push_valid(String::from("esp"), String::from("/esp"));
    mounts
}

/// Scans live NVMe namespaces, verified GPT/raw/file-backed `CRANVOL1` home volumes,
/// and installed `vol0:/cranos/*.img` container images cross-referenced against `LINUX.CFG`.
pub fn storage_snapshot(
    discovered_images: Vec<DiscoveredContainerImage>,
    sizes: fat32::Sizes,
) -> StorageSnapshot {
    storage_snapshot_inner(discovered_images, sizes, true)
}

pub(super) fn storage_snapshot_for_http() -> StorageSnapshot {
    storage_snapshot_inner(Vec::new(), fat32::Sizes::default(), false)
}

fn storage_snapshot_inner(
    discovered_images: Vec<DiscoveredContainerImage>,
    sizes: fat32::Sizes,
    include_shares: bool,
) -> StorageSnapshot {
    let count = nvme::disk_count();
    let mut disks = Vec::with_capacity(count);
    for idx in 0..count {
        if let Some(info) = nvme::disk_info(idx) {
            let size_bytes = info.total_sectors.saturating_mul(info.sector_size as u64);
            disks.push(DiskEntry {
                disk_idx: info.disk_idx,
                model: info.model,
                nsid: info.nsid,
                sector_size: info.sector_size,
                size_mib: size_bytes >> 20,
                pci_loc: info.pci_loc,
            });
        }
    }

    let discovered = discover_all_homes();
    let catalog = live_window::catalog();
    let mut volumes = Vec::with_capacity(discovered.len());
    for vol in discovered {
        let match_count = catalog.iter().filter(|e| e.home == Some(vol.id)).count();
        let bound_apps = if match_count == 0 {
            Vec::new()
        } else {
            let mut apps = Vec::with_capacity(match_count);
            for e in catalog.iter() {
                if e.home == Some(vol.id) {
                    apps.push(e.label.clone());
                }
            }
            apps
        };
        volumes.push(VolumeEntry {
            id_hex: vol.id.to_hex(),
            kind: vol.source.kind(),
            disk_idx: vol.source.disk_idx(),
            gpt_part: vol.source.gpt_part(),
            file_path: vol.source.file_path().map(String::from),
            location: vol.source.display_location(),
            short_name: vol.source.short_name(),
            size_mib: vol.size_mib,
            duplicate: vol.duplicate,
            bound_apps,
        });
    }

    StorageSnapshot {
        disks,
        volumes,
        discovered_images,
        esp_free_mib: sizes.esp_free.map(|b| b >> 20),
        esp_total_mib: fat32::esp_total_bytes().map(|b| b >> 20),
        captures_root: crate::vr_captures::storage_root(&sizes),
        writable_volumes: sizes.data,
        shares: if include_shares {
            share_folders()
        } else {
            Vec::new()
        },
    }
}

// Snapshots internal physical partitions from the storage lease table for ext4-first home
// volume selection and NTFS constraint clarity.
pub(crate) fn home_volume_candidates() -> Vec<HomeVolumeCandidate> {
    let service_running = crate::storage_bridge::is_service_ready();
    let leases = crate::storage_bridge::LEASES.lock();
    let linux_closed = leases.closed.why();
    let snap = leases.snapshot();
    let mut out = Vec::with_capacity(snap.len());
    for (desc, owner) in snap {
        if cranos_runtime::sticks::is_stick(&desc.vol_name) {
            continue;
        }
        let (mounted_by_service, service_rw, legacy_cranvol) = match owner {
            PartitionOwner::StorageService { rw, mounted, .. } => (mounted, rw, false),
            PartitionOwner::LegacyCranvol => (false, false, true),
            PartitionOwner::HostReadOnly | PartitionOwner::Unmounting { .. } => {
                (false, false, false)
            }
        };
        let windows_state = leases.windows.iter().find_map(|(name, state)| {
            if (*state == WindowsDisk::Asleep
                && matches!(desc.fs_kind, FsKind::Ntfs | FsKind::Exfat | FsKind::Vfat))
                || name == &desc.vol_name
            {
                Some(*state)
            } else {
                None
            }
        });
        out.push(HomeVolumeCandidate {
            vol: desc.vol_name,
            fs: desc.fs_kind,
            mib: desc.byte_len >> 20,
            is_esp: desc.is_esp,
            writable_backing: desc.writable_backing,
            service_running,
            mounted_by_service,
            service_rw,
            legacy_cranvol,
            linux_closed: linux_closed.map(String::from),
            windows_state,
        });
    }
    out
}
