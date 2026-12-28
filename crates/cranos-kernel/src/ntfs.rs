//! Bare-metal read-only NTFS filesystem driver over unified `block` disks for Windows rescue & recovery.
//!
//! Uses canonical volume numbers assigned by `storage_bridge` / `StorageLeaseTable` so direct
//! kernel reads and `storage-service` always agree on `ntfs<N>` names.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_fs::block::BlockReader;
pub use cranos_fs::ntfs::{NtfsDirEntry, Places};
use cranos_runtime::file_ops::rules::Hiberfile;
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::write_ntfs_root_entry_name_into;
use cranos_runtime::storage_fs_hotpath::{
    parse_ntfs_volume_path, write_ntfs_summary_line_numbered_into,
};
use cranos_runtime::storage_service::NtfsPart;
use cranos_runtime::windows_disk::WindowsDisk;

use crate::block;
use crate::kprintln;
use crate::sync::SpinMutex;

/// A disk with an NTFS volume.
pub trait Disk {
    fn read(&self, at: u64, to: &mut [u8]) -> Result<(), &'static str>;
}

impl Disk for usize {
    fn read(&self, at: u64, to: &mut [u8]) -> Result<(), &'static str> {
        block::read_bytes(*self, at, to)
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

struct MountedNtfs {
    vol_idx: usize,
    disk_name: String,
    vol: NtfsVolume,
}

static NTFS_VOLUMES: SpinMutex<Vec<Arc<MountedNtfs>>> = SpinMutex::new(Vec::new());

fn open_part(found: NtfsPart) -> Option<Arc<MountedNtfs>> {
    let NtfsPart { number, disk, part } = found;
    let disk_name = block::disk_info(disk)?.name;
    let vol = NtfsVolume::mount(DiskReader(disk), part.part_num, part.byte_start)?;
    kprintln!(
        "[ntfs] Mounted ntfs{} ({}p{}, clus={}B, mft_rec={}B, runs={}, label='{}')",
        number,
        disk_name,
        vol.part_num,
        vol.cluster_size,
        vol.mft_record_size,
        vol.mft_runs.len(),
        vol.label
    );
    Some(Arc::new(MountedNtfs {
        vol_idx: number,
        disk_name,
        vol,
    }))
}

fn find_volume(vol_idx: usize) -> Option<Arc<MountedNtfs>> {
    NTFS_VOLUMES
        .lock()
        .iter()
        .find(|v| v.vol_idx == vol_idx)
        .cloned()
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

/// Mounts the NTFS volumes discovered by `storage_bridge` using their exact canonical numbers.
pub fn init(found: Vec<NtfsPart>) -> usize {
    let mut mounted = Vec::with_capacity(found.len());
    for part in found {
        if let Some(v) = open_part(part) {
            mounted.push(v);
        }
    }
    mounted.sort_by_key(|v| v.vol_idx);
    let count = mounted.len();
    *NTFS_VOLUMES.lock() = mounted;
    count
}

/// Appends newly discovered NTFS volumes (for example from a late-answering disk) without
/// renumbering any already-mounted volume.
pub fn add_volumes(found: Vec<NtfsPart>) -> usize {
    if found.is_empty() {
        return 0;
    }
    let mut opened = Vec::with_capacity(found.len());
    for part in found {
        let already = {
            let guard = NTFS_VOLUMES.lock();
            guard.iter().any(|v| {
                v.vol_idx == part.number
                    || (v.vol.disk.0 == part.disk && v.vol.part_num == part.part.part_num)
            })
        };
        if !already && let Some(v) = open_part(part) {
            opened.push(v);
        }
    }
    if opened.is_empty() {
        return 0;
    }
    let mut guard = NTFS_VOLUMES.lock();
    let mut added = 0usize;
    for v in opened {
        if !guard.iter().any(|existing| {
            existing.vol_idx == v.vol_idx
                || (existing.vol.disk.0 == v.vol.disk.0 && existing.vol.part_num == v.vol.part_num)
        }) {
            guard.push(v);
            added += 1;
        }
    }
    guard.sort_by_key(|v| v.vol_idx);
    added
}

/// Returns `true` when `ntfs<vol_idx>` is currently mounted by the kernel direct reader.
pub fn has_volume(vol_idx: usize) -> bool {
    NTFS_VOLUMES.lock().iter().any(|v| v.vol_idx == vol_idx)
}

/// Reads the start of the hibernation file on this partition.
pub fn hiberfile(disk_idx: usize, part_num: usize) -> Hiberfile {
    let vol = NTFS_VOLUMES
        .lock()
        .iter()
        .find(|v| v.vol.disk.0 == disk_idx && v.vol.part_num == part_num)
        .cloned();
    vol.map_or(Hiberfile::Unknown, |v| v.vol.hiberfile())
}

/// What Windows left on the volume at this place of a disk. The list of the volumes knows only
/// partitions with a type of Windows, so this function opens the volume itself.
pub fn windows_disk<D: Disk>(disk_idx: D, part_num: usize, byte_start: u64) -> WindowsDisk {
    cranos_fs::ntfs::windows_disk(DiskReader(disk_idx), part_num, byte_start)
}

/// The two pages that Windows writes again at each start and at each end of its work with a volume. They
/// have a number that only grows.
pub fn restart_pages<D: Disk>(disk: D, part_byte_start: u64) -> Option<Vec<u8>> {
    cranos_fs::ntfs::restart_pages(DiskReader(disk), part_byte_start)
}

/// Upper bound (`max(vol_idx) + 1`) of mounted NTFS volume indices. Sparse gaps may exist while an
/// earlier disk is silent.
pub fn volume_count() -> usize {
    NTFS_VOLUMES
        .lock()
        .iter()
        .map(|v| v.vol_idx + 1)
        .max()
        .unwrap_or(0)
}

pub fn summary_line() -> String {
    let vols: Vec<Arc<MountedNtfs>> = NTFS_VOLUMES.lock().clone();
    if vols.is_empty() {
        return String::from("no NTFS volumes");
    }
    let mut refs = [(0usize, "", 0usize, ""); 16];
    let mut n = 0usize;
    for v in vols.iter().take(refs.len()) {
        refs[n] = (
            v.vol_idx,
            v.disk_name.as_str(),
            v.vol.part_num,
            v.vol.label.as_str(),
        );
        n += 1;
    }
    let mut s = String::with_capacity(24 + vols.len() * 32);
    if vols.len() <= refs.len() {
        write_ntfs_summary_line_numbered_into(&refs[..n], &mut s);
    } else {
        let mut all = Vec::with_capacity(vols.len());
        for v in &vols {
            all.push((
                v.vol_idx,
                v.disk_name.as_str(),
                v.vol.part_num,
                v.vol.label.as_str(),
            ));
        }
        write_ntfs_summary_line_numbered_into(&all, &mut s);
    }
    s
}

/// Resolves `path` to `(is_dir, size_bytes)` with zero directory-listing or `String` allocations.
pub fn stat_path(path: &str) -> Result<(bool, u64), &'static str> {
    if NTFS_VOLUMES.lock().is_empty() {
        return Err("no NTFS volumes mounted");
    }
    let (vol_opt, rel) = parse_ntfs_volume_path(path)?;
    let Some(idx) = vol_opt else {
        return Ok((true, 0));
    };
    let vol = find_volume(idx).ok_or("NTFS volume index out of range")?;
    vol.vol.stat(rel)
}

pub fn list_dir(path: &str) -> Result<Vec<NtfsDirEntry>, &'static str> {
    let (vol_opt, rel) = parse_ntfs_volume_path(path)?;
    let Some(idx) = vol_opt else {
        let vols: Vec<Arc<MountedNtfs>> = NTFS_VOLUMES.lock().clone();
        if vols.is_empty() {
            return Err("no NTFS volumes mounted");
        }
        let mut out = Vec::with_capacity(vols.len());
        for v in &vols {
            let mut name = String::with_capacity(24 + v.vol.label.len());
            write_ntfs_root_entry_name_into(v.vol_idx, &v.vol.label, &mut name);
            out.push(NtfsDirEntry {
                name,
                is_dir: true,
                size: 0,
            });
        }
        return Ok(out);
    };
    let vol = find_volume(idx).ok_or("NTFS volume index out of range")?;
    vol.vol.list_dir(rel)
}

pub fn read_file_range(
    path: &str,
    offset: u64,
    max_len: usize,
) -> Result<(Vec<u8>, u64), &'static str> {
    let (vol_opt, rel) = parse_ntfs_volume_path(path)?;
    let idx = vol_opt.ok_or("specify /ntfs0/... file path")?;
    let vol = find_volume(idx).ok_or("NTFS volume index out of range")?;
    vol.vol.read_file_range(rel, offset, max_len)
}

/// Reads up to `max_bytes` of a regular NTFS file directly into one destination buffer without
/// repeated MFT lookups or 4 MiB temporary chunk copies. Returns `(bytes, total_file_size)`.
pub fn read_file_all(path: &str, max_bytes: usize) -> Result<(Vec<u8>, u64), &'static str> {
    let (vol_opt, rel) = parse_ntfs_volume_path(path)?;
    let idx = vol_opt.ok_or("specify /ntfs0/... file path")?;
    let vol = find_volume(idx).ok_or("NTFS volume index out of range")?;
    vol.vol.read_file_all(rel, max_bytes)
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
