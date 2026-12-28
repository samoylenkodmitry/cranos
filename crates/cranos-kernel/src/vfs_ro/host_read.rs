use alloc::{string::String, vec::Vec};

use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    vfs_ancestor_folder, vfs_checked_read_end, vfs_slice_bounds,
};
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    vfs_ambient_root_capacity, vfs_ram_entry_name, vfs_scoped_root_extra_len, vfs_u64_dec_len,
};
use cranos_runtime::stbridge_vfs_iommu_hotpath::write_u64_string_into;
use cranos_runtime::storage_vfs_hotpath::format_vol_name_stack;
use cranos_runtime::vfs_bridge::{
    FLAG_IS_DIR, HostVfsTarget, STATUS_EACCES, STATUS_EINVAL, STATUS_EIO, STATUS_EISDIR,
    STATUS_ENOENT, STATUS_ENOTDIR, STATUS_OK, ScopedAccess, ScopedVfsTarget, Vfs2Request,
    VfsDirEntry, VfsStatFs, pack_readdir_page,
};

use crate::storage_bridge::active_service_vol;

use super::forward::VfsReply;
use super::leases::SessionSnapshot;

fn check_direct_read(acc: &ScopedAccess) -> Result<(), i16> {
    let ScopedVfsTarget::Host(HostVfsTarget::Ext4 { path, .. }) = &acc.target else {
        return Ok(());
    };
    let folder = vfs_ancestor_folder(path, acc.below);
    if acc.below > 0 && crate::ext4::leaves(path, folder) {
        Err(STATUS_EACCES)
    } else {
        Ok(())
    }
}

pub(super) fn read_on_host(
    snap: Option<&SessionSnapshot>,
    acc: &ScopedAccess,
    req: Vfs2Request,
    max_pay: usize,
) -> VfsReply {
    let op = req.opcode();
    let done = |arg0: u64, arg1: u32, aux0: u32, payload: Vec<u8>| VfsReply {
        op,
        status: STATUS_OK,
        arg0,
        arg1,
        aux0,
        aux1: 0,
        payload,
    };
    let reply = match req {
        Vfs2Request::Stat { .. } => stat_on_host(acc).map(|(is_dir, size)| {
            let (flags, mode) = if is_dir {
                (FLAG_IS_DIR, 0o040555)
            } else {
                (0, 0o100444)
            };
            done(size, flags, mode, Vec::new())
        }),
        Vfs2Request::ReadDir { cursor, .. } => match &acc.target {
            ScopedVfsTarget::Host(target) => check_direct_read(acc)
                .and_then(|()| list_host_target(target))
                .map(|entries| {
                    let (packed, next) = pack_readdir_page(&entries, cursor, max_pay);
                    done(0, next, 0, packed)
                }),
            _ => snap
                .ok_or(STATUS_EACCES)
                .and_then(|s| list_scoped(s, acc))
                .map(|entries| {
                    let (packed, next) = pack_readdir_page(&entries, cursor, max_pay);
                    done(0, next, 0, packed)
                }),
        },
        Vfs2Request::Read {
            offset, max_len, ..
        } => match &acc.target {
            ScopedVfsTarget::Host(target) => check_direct_read(acc)
                .and_then(|()| read_host_target(target, offset, (max_len as usize).min(max_pay)))
                .map(|bytes| done(bytes.len() as u64, 0, 0, bytes)),
            _ => Err(STATUS_EISDIR),
        },
        Vfs2Request::StatFs { .. } => {
            let synth = VfsStatFs {
                blocks: 1 << 20,
                bfree: 0,
                bavail: 0,
                files: 1 << 16,
                ffree: 0,
                bsize: 4096,
            };
            Ok(done(0, 0, 0, synth.to_le_bytes().to_vec()))
        }
        _ => Err(STATUS_EINVAL),
    };
    reply.unwrap_or_else(|status| VfsReply::error(op, status))
}

fn ambient_root_entries() -> Vec<VfsDirEntry> {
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

fn list_scoped(snap: &SessionSnapshot, acc: &ScopedAccess) -> Result<Vec<VfsDirEntry>, i16> {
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

fn stat_on_host(acc: &ScopedAccess) -> Result<(bool, u64), i16> {
    match &acc.target {
        ScopedVfsTarget::Host(target) => {
            check_direct_read(acc)?;
            stat_host_target(target)
        }
        _ => Ok((true, 0)),
    }
}

fn convert_dir_entries<T>(list: Vec<T>, mut f: impl FnMut(T) -> VfsDirEntry) -> Vec<VfsDirEntry> {
    let mut out = Vec::with_capacity(list.len());
    for entry in list {
        out.push(f(entry));
    }
    out
}

fn list_host_target(target: &HostVfsTarget) -> Result<Vec<VfsDirEntry>, i16> {
    match target {
        HostVfsTarget::VirtualRoot => Ok(ambient_root_entries()),
        HostVfsTarget::Ext4 { path, .. } => {
            let list = crate::ext4::list_dir(path).map_err(|_| STATUS_ENOENT)?;
            Ok(convert_dir_entries(list, |e| VfsDirEntry {
                name: e.name,
                is_dir: e.is_dir,
                size: e.size,
            }))
        }
        HostVfsTarget::Ntfs { path, .. } => {
            let list = crate::ntfs::list_dir(path).map_err(|_| STATUS_ENOENT)?;
            Ok(convert_dir_entries(list, |e| VfsDirEntry {
                name: e.name,
                is_dir: e.is_dir,
                size: e.size,
            }))
        }
        HostVfsTarget::Exfat { path, .. } => {
            let list = crate::exfat::list_dir(path).map_err(|_| STATUS_ENOENT)?;
            Ok(convert_dir_entries(list, |e| VfsDirEntry {
                name: e.name,
                is_dir: e.is_dir,
                size: e.size,
            }))
        }
        HostVfsTarget::Iso { path, .. } => {
            let list = crate::iso9660::list_dir(path).map_err(|_| STATUS_ENOENT)?;
            Ok(convert_dir_entries(list, |e| VfsDirEntry {
                name: e.name,
                is_dir: e.is_dir,
                size: e.size,
            }))
        }
        HostVfsTarget::Btrfs { .. }
        | HostVfsTarget::Xfs { .. }
        | HostVfsTarget::Vfat { .. }
        | HostVfsTarget::F2fs { .. } => Err(STATUS_ENOENT),
        // The stick is gone. A program can still have files or folders of it open.
        HostVfsTarget::Usb { .. } => Err(STATUS_EIO),
        HostVfsTarget::Esp { rel, .. } | HostVfsTarget::Data { rel, .. } => {
            let list = crate::fat32::list_dir(rel).map_err(|_| STATUS_ENOENT)?;
            let mut out = Vec::with_capacity(list.len());
            for (name, is_dir, size) in list {
                if !crate::wifi::is_restricted_secret_path(&name) {
                    out.push(VfsDirEntry {
                        name,
                        is_dir,
                        size: size as u64,
                    });
                }
            }
            Ok(out)
        }
        HostVfsTarget::Ram { is_root: true, .. } => {
            let raw = crate::cranscript::ram_list();
            let mut out = Vec::with_capacity(raw.len());
            for (name, sz) in raw {
                out.push(VfsDirEntry {
                    name: String::from(vfs_ram_entry_name(&name)),
                    is_dir: false,
                    size: sz as u64,
                });
            }
            out.sort_by(|a, b| a.name.cmp(&b.name));
            Ok(out)
        }
        HostVfsTarget::Ram { is_root: false, .. } => Err(STATUS_ENOTDIR),
    }
}

fn stat_host_target(target: &HostVfsTarget) -> Result<(bool, u64), i16> {
    match target {
        HostVfsTarget::VirtualRoot => Ok((true, 0)),
        HostVfsTarget::Ext4 { path, is_root } => {
            if *is_root {
                return crate::ext4::list_dir(path)
                    .map(|_| (true, 0))
                    .map_err(|_| STATUS_ENOENT);
            }
            if let Ok((_, total)) = crate::ext4::read_file_range(path, 0, 0) {
                return Ok((false, total));
            }
            crate::ext4::list_dir(path)
                .map(|_| (true, 0))
                .map_err(|_| STATUS_ENOENT)
        }
        HostVfsTarget::Ntfs { path, .. } => crate::ntfs::stat_path(path).map_err(|_| STATUS_ENOENT),
        HostVfsTarget::Exfat { path, .. } => {
            crate::exfat::stat_path(path).map_err(|_| STATUS_ENOENT)
        }
        HostVfsTarget::Iso { path, .. } => {
            crate::iso9660::stat_path(path).map_err(|_| STATUS_ENOENT)
        }
        HostVfsTarget::Btrfs { .. }
        | HostVfsTarget::Xfs { .. }
        | HostVfsTarget::Vfat { .. }
        | HostVfsTarget::F2fs { .. } => Err(STATUS_ENOENT),
        // The stick is gone. A program can still have files or folders of it open.
        HostVfsTarget::Usb { .. } => Err(STATUS_EIO),
        HostVfsTarget::Esp { rel, .. } | HostVfsTarget::Data { rel, .. } => {
            if crate::wifi::is_restricted_secret_path(rel) {
                return Err(STATUS_EACCES);
            }
            crate::fat32::stat_path(rel)
                .map(|(is_dir, size)| (is_dir, size as u64))
                .map_err(|_| STATUS_ENOENT)
        }
        HostVfsTarget::Ram { path, is_root } => {
            if *is_root {
                return Ok((true, 0));
            }
            let txt = crate::cranscript::ram_read(path).ok_or(STATUS_ENOENT)?;
            Ok((false, txt.len() as u64))
        }
    }
}

fn read_host_target(target: &HostVfsTarget, offset: u64, cap: usize) -> Result<Vec<u8>, i16> {
    match target {
        HostVfsTarget::VirtualRoot => Err(STATUS_EISDIR),
        HostVfsTarget::Ext4 { is_root: true, .. }
        | HostVfsTarget::Ntfs { is_root: true, .. }
        | HostVfsTarget::Btrfs { is_root: true, .. }
        | HostVfsTarget::Xfs { is_root: true, .. }
        | HostVfsTarget::Vfat { is_root: true, .. }
        | HostVfsTarget::F2fs { is_root: true, .. }
        | HostVfsTarget::Exfat { is_root: true, .. }
        | HostVfsTarget::Iso { is_root: true, .. }
        | HostVfsTarget::Usb { is_root: true, .. }
        | HostVfsTarget::Esp { is_root: true, .. }
        | HostVfsTarget::Data { is_root: true, .. }
        | HostVfsTarget::Ram { is_root: true, .. } => Err(STATUS_EISDIR),
        HostVfsTarget::Ext4 { path, .. } => {
            let (bytes, _) =
                crate::ext4::read_file_range(path, offset, cap).map_err(|_| STATUS_ENOENT)?;
            Ok(bytes)
        }
        HostVfsTarget::Ntfs { path, .. } => {
            let (bytes, _) =
                crate::ntfs::read_file_range(path, offset, cap).map_err(|_| STATUS_ENOENT)?;
            Ok(bytes)
        }
        HostVfsTarget::Exfat { path, .. } => {
            let (bytes, _) =
                crate::exfat::read_file_range(path, offset, cap).map_err(|_| STATUS_ENOENT)?;
            Ok(bytes)
        }
        HostVfsTarget::Iso { path, .. } => {
            let (bytes, _) =
                crate::iso9660::read_file_range(path, offset, cap).map_err(|_| STATUS_ENOENT)?;
            Ok(bytes)
        }
        HostVfsTarget::Btrfs { .. }
        | HostVfsTarget::Xfs { .. }
        | HostVfsTarget::Vfat { .. }
        | HostVfsTarget::F2fs { .. } => Err(STATUS_ENOENT),
        // A program has the file open and the stick is gone.
        HostVfsTarget::Usb { .. } => Err(STATUS_EIO),
        HostVfsTarget::Esp { rel, .. } | HostVfsTarget::Data { rel, .. } => {
            if crate::wifi::is_restricted_secret_path(rel) {
                return Err(STATUS_EACCES);
            }
            let want_end = vfs_checked_read_end(offset, cap, 64 * 1024 * 1024).ok_or(STATUS_EIO)?;
            let mut raw =
                crate::fat32::read_file(rel, want_end.max(1)).map_err(|_| STATUS_ENOENT)?;
            let (start, end) = vfs_slice_bounds(raw.len(), offset, cap);
            if start == 0 {
                raw.truncate(end);
                Ok(raw)
            } else {
                raw.drain(..start);
                raw.truncate(end - start);
                Ok(raw)
            }
        }
        HostVfsTarget::Ram { path, .. } => {
            let txt = crate::cranscript::ram_read(path).ok_or(STATUS_ENOENT)?;
            let raw = txt.as_bytes();
            let (start, end) = vfs_slice_bounds(raw.len(), offset, cap);
            Ok(raw[start..end].to_vec())
        }
    }
}
