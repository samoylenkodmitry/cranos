use alloc::{string::String, vec::Vec};

use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{vfs_checked_read_end, vfs_slice_bounds};
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::vfs_ram_entry_name;
use cranos_runtime::vfs_bridge::{
    HostVfsTarget, STATUS_EACCES, STATUS_EIO, STATUS_EISDIR, STATUS_ENOENT, STATUS_ENOTDIR,
    VfsDirEntry,
};

use super::scoped::ambient_root_entries;

fn convert_dir_entries<T>(list: Vec<T>, mut f: impl FnMut(T) -> VfsDirEntry) -> Vec<VfsDirEntry> {
    let mut out = Vec::with_capacity(list.len());
    for entry in list {
        out.push(f(entry));
    }
    out
}

pub(super) fn list_host_target(target: &HostVfsTarget) -> Result<Vec<VfsDirEntry>, i16> {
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

pub(super) fn stat_host_target(target: &HostVfsTarget) -> Result<(bool, u64), i16> {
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

pub(super) fn read_host_target(
    target: &HostVfsTarget,
    offset: u64,
    cap: usize,
) -> Result<Vec<u8>, i16> {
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
