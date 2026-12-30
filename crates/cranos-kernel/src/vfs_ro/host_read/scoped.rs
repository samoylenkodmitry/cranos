use alloc::{string::String, vec::Vec};

use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    vfs_ambient_root_capacity, vfs_scoped_root_extra_len, vfs_u64_dec_len,
};
use cranos_runtime::stbridge_vfs_iommu_hotpath::write_u64_string_into;
use cranos_runtime::storage_vfs_hotpath::format_vol_name_stack;
use cranos_runtime::vfs_bridge::{STATUS_ENOENT, ScopedAccess, ScopedVfsTarget, VfsDirEntry};

use crate::storage_bridge::active_service_vol;

use super::super::leases::SessionSnapshot;
use super::dispatch::check_direct_read;
use super::targets::{list_host_target, stat_host_target};

pub(super) fn ambient_root_entries() -> Vec<VfsDirEntry> {
    let ext4_count = crate::ext4::volume_count();
    let ntfs_count = crate::ntfs::volume_count();
    let exfat_count = crate::exfat::volume_count();
    let iso_count = crate::iso9660::volume_count();
    let sticks = crate::sticks::open_volumes();
    let has_esp = crate::fat32::esp_count() > 0;
    let has_data = crate::fat32::data_count() > 0;
    let mut out = Vec::with_capacity(vfs_ambient_root_capacity(
        ext4_count,
        ntfs_count,
        exfat_count,
        iso_count,
        sticks.len(),
        has_esp,
        has_data,
    ));
    let mut name_buf = [0u8; 24];
    for (prefix, count) in [
        ("vol", ext4_count),
        ("ntfs", ntfs_count),
        ("exfat", exfat_count),
        ("iso", iso_count),
    ] {
        for idx in 0..count {
            let mounted = match prefix {
                "vol" => crate::ext4::has_volume(idx),
                "ntfs" => crate::ntfs::has_volume(idx),
                "exfat" => crate::exfat::has_volume(idx),
                _ => true,
            };
            if mounted && let Some(name) = format_vol_name_stack(prefix, idx, &mut name_buf) {
                out.push(VfsDirEntry {
                    name: String::from(name),
                    is_dir: true,
                    size: 0,
                });
            }
        }
    }
    // Include any additional multi-FS volumes (`btrfs*`, `xfs*`, `vfat*`, `f2fs*`) mounted by `storage-service`.
    for prefix in ["btrfs", "xfs", "vfat", "f2fs"] {
        for idx in 0..8usize {
            if let Some(name) = format_vol_name_stack(prefix, idx, &mut name_buf)
                && active_service_vol(name).is_some()
                && !out.iter().any(|e| e.name == name)
            {
                out.push(VfsDirEntry {
                    name: String::from(name),
                    is_dir: true,
                    size: 0,
                });
            }
        }
    }
    out.extend(sticks.into_iter().map(|name| VfsDirEntry {
        name,
        is_dir: true,
        size: 0,
    }));
    if has_esp {
        out.push(VfsDirEntry {
            name: String::from("esp0"),
            is_dir: true,
            size: 0,
        });
    }
    if has_data {
        out.push(VfsDirEntry {
            name: String::from("data"),
            is_dir: true,
            size: 0,
        });
    }
    out.push(VfsDirEntry {
        name: String::from("ram"),
        is_dir: true,
        size: 0,
    });
    out
}

pub(super) fn list_scoped(
    snap: &SessionSnapshot,
    acc: &ScopedAccess,
) -> Result<Vec<VfsDirEntry>, i16> {
    match acc.target {
        ScopedVfsTarget::ScopedRoot => {
            let has_home = snap.dir_home.is_some();
            let has_grants = snap.allow_grants || !snap.grants.is_empty();
            let has_mounts = !snap.mounts.is_empty();
            let extra = vfs_scoped_root_extra_len(has_home, has_grants, has_mounts);
            let mut out = if snap.full_ro {
                let mut entries = ambient_root_entries();
                entries.reserve(extra);
                entries
            } else {
                Vec::with_capacity(extra)
            };
            if has_home {
                out.push(VfsDirEntry {
                    name: String::from("home"),
                    is_dir: true,
                    size: 0,
                });
            }
            if has_grants {
                out.push(VfsDirEntry {
                    name: String::from("grants"),
                    is_dir: true,
                    size: 0,
                });
            }
            if has_mounts {
                out.push(VfsDirEntry {
                    name: String::from("mounts"),
                    is_dir: true,
                    size: 0,
                });
            }
            Ok(out)
        }
        ScopedVfsTarget::GrantsRoot => {
            let mut out = Vec::with_capacity(snap.grants.len());
            for g in &snap.grants {
                let mut name = String::with_capacity(vfs_u64_dec_len(g.id));
                write_u64_string_into(g.id, &mut name);
                out.push(VfsDirEntry {
                    name,
                    is_dir: true,
                    size: 0,
                });
            }
            Ok(out)
        }
        ScopedVfsTarget::GrantIdDir { id } => {
            let g = snap
                .grants
                .iter()
                .find(|g| g.id == id)
                .ok_or(STATUS_ENOENT)?;
            let (is_dir, size) = stat_host_target(&g.target).unwrap_or((g.is_dir, 0));
            Ok(alloc::vec![VfsDirEntry {
                name: g.display_name.clone(),
                is_dir,
                size,
            }])
        }
        ScopedVfsTarget::MountsRoot => {
            let mut out = Vec::with_capacity(snap.mounts.len());
            for m in &snap.mounts {
                out.push(VfsDirEntry {
                    name: m.alias.clone(),
                    is_dir: true,
                    size: 0,
                });
            }
            Ok(out)
        }
        ScopedVfsTarget::Host(ref target) => {
            check_direct_read(acc)?;
            list_host_target(target)
        }
    }
}
