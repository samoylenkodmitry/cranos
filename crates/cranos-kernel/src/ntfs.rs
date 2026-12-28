//! Bare-metal read-only NTFS filesystem driver over NVMe for Windows rescue & recovery.
//!
//! Auto-mounts GPT `Windows/NTFS` partitions directly over NVMe DMA via `cranos-fs`.

use alloc::string::String;
use alloc::vec::Vec;

use cranos_fs::block::BlockReader;
pub use cranos_fs::ntfs::{NtfsDirEntry, Places};
use cranos_runtime::file_ops::rules::Hiberfile;
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::write_ntfs_root_entry_name_into;
use cranos_runtime::storage_fs_hotpath::{parse_ntfs_volume_path, write_ntfs_summary_line_into};
use cranos_runtime::windows_disk::WindowsDisk;

use crate::kprintln;
use crate::nvme;

/// A disk with an NTFS volume.
pub trait Disk {
    fn read(&self, at: u64, to: &mut [u8]) -> Result<(), &'static str>;
}

impl Disk for usize {
    fn read(&self, at: u64, to: &mut [u8]) -> Result<(), &'static str> {
        nvme::read_bytes(*self, at, to)
    }
}

#[derive(Clone, Copy)]
struct DiskReader<D>(D);

impl<D: Disk> BlockReader for DiskReader<D> {
    fn read_bytes(&self, byte_offset: u64, dst: &mut [u8]) -> Result<(), &'static str> {
        self.0.read(byte_offset, dst)
    }
}

type NtfsVolume = cranos_fs::ntfs::NtfsVolume<DiskReader<usize>>;

static mut NTFS_VOLUMES: Vec<NtfsVolume> = Vec::new();

#[inline]
fn volumes() -> &'static [NtfsVolume] {
    let ptr = &raw const NTFS_VOLUMES;
    unsafe { &*ptr }
}

/// Finds a file on the volume that starts at `part_byte_start`. `None` means that no such file is there.
/// A file that Windows packs or encrypts has no places.
pub fn places<D: Disk>(
    disk: D,
    part_byte_start: u64,
    path: &str,
) -> Result<Option<Places>, &'static str> {
    cranos_fs::ntfs::places(DiskReader(disk), part_byte_start, path)
}

/// Discovers and mounts all read-only NTFS partitions across NVMe GPT disks.
pub fn init() -> usize {
    let mut mounted = Vec::new();
    for p in nvme::gpt_partitions(0) {
        if p.kind == "Windows/NTFS" || p.kind == "Win Recovery" {
            let start_byte = p.start_lba.saturating_mul(p.sector_size as u64);
            if let Some(v) = NtfsVolume::mount(DiskReader(p.disk_idx), p.part_num, start_byte) {
                kprintln!(
                    "[ntfs] Mounted ntfs{} (nvme{}p{}, clus={}B, mft_rec={}B, runs={}, label='{}')",
                    mounted.len(),
                    v.disk.0,
                    v.part_num,
                    v.cluster_size,
                    v.mft_record_size,
                    v.mft_runs.len(),
                    v.label
                );
                mounted.push(v);
            }
        }
    }
    let count = mounted.len();
    unsafe {
        NTFS_VOLUMES = mounted;
    }
    count
}

/// Number of the volume on this partition.
pub fn volume_at(disk_idx: usize, part_num: usize) -> Option<usize> {
    volumes()
        .iter()
        .position(|v| v.disk.0 == disk_idx && v.part_num == part_num)
}

/// Reads the start of the hibernation file on this partition.
pub fn hiberfile(disk_idx: usize, part_num: usize) -> Hiberfile {
    let vols = volumes();
    volume_at(disk_idx, part_num)
        .and_then(|index| vols.get(index))
        .map_or(Hiberfile::Unknown, NtfsVolume::hiberfile)
}

/// What Windows left on the volume at this place of an NVMe disk. The list of the volumes knows only
/// partitions with a type of Windows, so this function opens the volume itself.
pub fn windows_disk<D: Disk>(disk_idx: D, part_num: usize, byte_start: u64) -> WindowsDisk {
    cranos_fs::ntfs::windows_disk(DiskReader(disk_idx), part_num, byte_start)
}

/// The two pages that Windows writes again at each start and at each end of its work with a volume. They
/// have a number that only grows.
pub fn restart_pages<D: Disk>(disk: D, part_byte_start: u64) -> Option<Vec<u8>> {
    cranos_fs::ntfs::restart_pages(DiskReader(disk), part_byte_start)
}

pub fn volume_count() -> usize {
    volumes().len()
}

pub fn summary_line() -> String {
    let vols = volumes();
    if vols.is_empty() {
        return String::from("no NTFS volumes");
    }
    let mut refs = [(0usize, 0usize, ""); 16];
    let mut n = 0usize;
    for v in vols.iter().take(refs.len()) {
        refs[n] = (v.disk.0, v.part_num, v.label.as_str());
        n += 1;
    }
    let mut s = String::with_capacity(24 + vols.len() * 28);
    if vols.len() <= refs.len() {
        write_ntfs_summary_line_into(&refs[..n], &mut s);
    } else {
        let mut all = Vec::with_capacity(vols.len());
        for v in vols {
            all.push((v.disk.0, v.part_num, v.label.as_str()));
        }
        write_ntfs_summary_line_into(&all, &mut s);
    }
    s
}

/// Resolves `path` to `(is_dir, size_bytes)` with zero directory-listing or `String` allocations.
pub fn stat_path(path: &str) -> Result<(bool, u64), &'static str> {
    let vols = volumes();
    if vols.is_empty() {
        return Err("no NTFS volumes mounted");
    }
    let (vol_opt, rel) = parse_ntfs_volume_path(path)?;
    let Some(idx) = vol_opt else {
        return Ok((true, 0));
    };
    let vol = vols.get(idx).ok_or("NTFS volume index out of range")?;
    vol.stat(rel)
}

pub fn list_dir(path: &str) -> Result<Vec<NtfsDirEntry>, &'static str> {
    let vols = volumes();
    if vols.is_empty() {
        return Err("no NTFS volumes mounted");
    }
    let (vol_opt, rel) = parse_ntfs_volume_path(path)?;
    let Some(idx) = vol_opt else {
        let mut out = Vec::with_capacity(vols.len());
        for (i, v) in vols.iter().enumerate() {
            let mut name = String::with_capacity(24 + v.label.len());
            write_ntfs_root_entry_name_into(i, &v.label, &mut name);
            out.push(NtfsDirEntry {
                name,
                is_dir: true,
                size: 0,
            });
        }
        return Ok(out);
    };
    let vol = vols.get(idx).ok_or("NTFS volume index out of range")?;
    vol.list_dir(rel)
}

pub fn read_file_range(
    path: &str,
    offset: u64,
    max_len: usize,
) -> Result<(Vec<u8>, u64), &'static str> {
    let vols = volumes();
    if vols.is_empty() {
        return Err("no NTFS volumes mounted");
    }
    let (vol_opt, rel) = parse_ntfs_volume_path(path)?;
    let idx = vol_opt.ok_or("specify /ntfs0/... file path")?;
    let vol = vols.get(idx).ok_or("NTFS volume index out of range")?;
    vol.read_file_range(rel, offset, max_len)
}

/// Reads up to `max_bytes` of a regular NTFS file directly into one destination buffer without
/// repeated MFT lookups or 4 MiB temporary chunk copies. Returns `(bytes, total_file_size)`.
pub fn read_file_all(path: &str, max_bytes: usize) -> Result<(Vec<u8>, u64), &'static str> {
    let vols = volumes();
    if vols.is_empty() {
        return Err("no NTFS volumes mounted");
    }
    let (vol_opt, rel) = parse_ntfs_volume_path(path)?;
    let idx = vol_opt.ok_or("specify /ntfs0/... file path")?;
    let vol = vols.get(idx).ok_or("NTFS volume index out of range")?;
    vol.read_file_all(rel, max_bytes)
}

pub fn read_text_file(
    path: &str,
    start_line: usize,
    max_lines: usize,
    max_bytes: usize,
) -> Result<String, &'static str> {
    let (raw, total) = read_file_range(path, 0, 128 * 1024)?;
    Ok(cranos_fs::ntfs::format_text_preview(
        path, total, &raw, start_line, max_lines, max_bytes,
    ))
}
