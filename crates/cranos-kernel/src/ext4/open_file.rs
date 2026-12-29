use alloc::string::String;
use alloc::vec::Vec;
use cranos_fs::ext4::Ext4OpenFile;

use super::fs_ops::resolve_vol_and_inode;
use super::volumes::volume;

/// A disk with places of a file on it, see [`OpenFile::places`].
pub type Places = cranos_fs::ext4::Ext4Places;

/// Cached random-access reader for large ext4 files (such as >100 GiB `.zim` archives).
#[derive(Clone)]
pub struct OpenFile(Ext4OpenFile);

impl OpenFile {
    pub fn open(path: &str) -> Result<Self, &'static str> {
        let (vol, _, ino) = resolve_vol_and_inode(path)?;
        Ok(Self(Ext4OpenFile::open_inode(&vol, ino)?))
    }

    pub fn size(&self) -> u64 {
        self.0.size()
    }

    /// The disk takes requests while the caller goes on.
    pub fn has_queue(&self) -> bool {
        volume(self.0.vol_idx).is_ok_and(|vol| vol.disk_idx < crate::nvme::disk_count())
    }

    /// The path in the form of the storage service, like `/vol0/cranos/first.img`. `path` opened this file.
    pub fn path_with_volume(&self, path: &str) -> String {
        let path = path.trim();
        let path = match path.split_once(':') {
            Some((vol, path)) if vol.starts_with("vol") => path,
            _ => path,
        };
        let mut out = String::with_capacity(path.len() + 8);
        out.push_str("/vol");
        cranos_runtime::kernel_svm_smp_uefi_hotpath::push_u64_dec(&mut out, self.0.vol_idx as u64);
        if !path.starts_with('/') {
            out.push('/');
        }
        out.push_str(path);
        out
    }

    /// Names this content of the file: the volume, the number of the file, its size and the times of
    /// its last change, as they were at `open`. Each system that writes to the file changes a time.
    pub fn stamp(&self) -> Result<String, &'static str> {
        let vol = volume(self.0.vol_idx)?;
        self.0.stamp_on(&vol)
    }

    /// The disk of the file repairs itself. The same read can work soon.
    pub fn is_recovering(&self) -> bool {
        volume(self.0.vol_idx).is_ok_and(|vol| crate::nvme::is_recovering(vol.disk_idx))
    }

    pub fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<usize, &'static str> {
        let vol = volume(self.0.vol_idx)?;
        self.0.read_at_on(&vol, offset, dst)
    }

    /// Returns the disk of the file and the places of a range on it. They end at the end of the file.
    pub fn places(&mut self, offset: u64, len: usize) -> Result<Places, &'static str> {
        let vol = volume(self.0.vol_idx)?;
        self.0.places_on(&vol, offset, len)
    }

    /// Resolves and strictly verifies non-sparse, initialized physical NVMe extents covering
    /// `[0, required_bytes)` for a file-backed `CRANVOL1` writable guest home image.
    pub fn verified_nvme_extents(
        &mut self,
        required_bytes: u64,
    ) -> Result<
        (
            usize,
            usize,
            Vec<cranos_runtime::block_volume::PhysicalExtent>,
        ),
        &'static str,
    > {
        let vol = volume(self.0.vol_idx)?;
        if vol.disk_idx >= crate::nvme::disk_count() {
            return Err("home image is not on an NVMe namespace");
        }
        let info = crate::nvme::disk_info(vol.disk_idx).ok_or("missing NVMe namespace")?;
        let extents = self.0.verified_physical_extents_on(&vol, required_bytes)?;
        Ok((vol.disk_idx, info.sector_size, extents))
    }
}
