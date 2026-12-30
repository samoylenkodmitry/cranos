use alloc::vec::Vec;

use cranos_runtime::unified_vfs::{UnifiedDirEntry, UnifiedVfsBackend};

pub(super) struct KernelUnifiedBackend;

impl UnifiedVfsBackend for KernelUnifiedBackend {
    fn list_dir(&mut self, host_path: &str) -> Result<Vec<UnifiedDirEntry>, &'static str> {
        let entries =
            crate::desktop::list_any_dir(host_path).map_err(|_| "directory list failed")?;
        let mut out = Vec::with_capacity(entries.len());
        for e in entries {
            out.push(UnifiedDirEntry {
                name: e.name,
                is_dir: e.is_dir,
                size: e.size,
            });
        }
        Ok(out)
    }

    fn stat_path(&mut self, host_path: &str) -> Result<(bool, u64), &'static str> {
        let trimmed = host_path.trim();
        let norm = trimmed.trim_end_matches('/');
        if norm.split('/').filter(|s| !s.is_empty()).count() <= 1 {
            crate::desktop::list_any_dir(trimmed).map_err(|_| "volume root unavailable")?;
            return Ok((true, 0));
        }
        if let Ok((_, total)) = crate::desktop::read_any_bytes(trimmed, 0) {
            return Ok((false, total));
        }
        if crate::desktop::list_any_dir(trimmed).is_ok() {
            return Ok((true, 0));
        }
        Err("path not found")
    }

    fn read_range(
        &mut self,
        host_path: &str,
        offset: u64,
        max_bytes: usize,
    ) -> Result<(Vec<u8>, u64), &'static str> {
        let p = host_path.trim();
        let cap = max_bytes.min(4 * 1024 * 1024);
        if let Some(live) = crate::storage_bridge::try_read_bytes_live(p, offset, cap) {
            return live.map_err(|_| "read failed");
        }
        if p.starts_with("/ntfs") {
            return crate::ntfs::read_file_range(p, offset, cap);
        }
        if p.starts_with("/exfat") {
            return crate::exfat::read_file_range(p, offset, cap);
        }
        if p.starts_with("/iso") {
            return crate::iso9660::read_file_range(p, offset, cap);
        }
        if p.starts_with("/vol") {
            let ext4_path = crate::desktop::normalize_ext4_vol_path(p);
            return crate::ext4::read_file_range(&ext4_path, offset, cap);
        }
        let end = (offset as usize).saturating_add(cap).min(4 * 1024 * 1024);
        let (mut raw, total) =
            crate::desktop::read_any_bytes(p, end.max(1)).map_err(|_| "read failed")?;
        let start = (offset as usize).min(raw.len());
        let slice_end = start.saturating_add(cap).min(raw.len());
        if start == 0 {
            raw.truncate(slice_end);
            Ok((raw, total))
        } else {
            Ok((raw[start..slice_end].to_vec(), total))
        }
    }
}
