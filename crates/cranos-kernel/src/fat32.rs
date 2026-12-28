//! Bare-metal FAT32 EFI System Partition (ESP) driver with safe backup-first rescue writes.
//!
//! Auto-mounts GPT `EFI System` partitions directly over NVMe via `cranos-fs` so CranOS can
//! inspect boot entries, kernel command lines, and loader configs—and safely repair broken
//! boot files with an automatic `.BAK` backup copy before every write.

use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::pin;
use core::sync::atomic::{AtomicU64, Ordering};
use core::task::{Context, Poll, Waker};

use cranos_fs::block::{AsyncBlockIo, BlockReader};
pub(crate) use cranos_fs::fat32::{EXISTS, NOT_FOUND};
use cranos_fs::fat32::{
    FAT32_EOC, FAT32_MASK, Fat32Volume, FatDirEntry, MAX_SAFE_WRITE_BYTES, le32, split_name,
    try_mount_fat32,
};
use cranos_runtime::capture_storage::WritableVolumeInfo;
use cranos_runtime::fs_hotpath::MOST_GPT_PARTITIONS;
use cranos_runtime::kernel_core_npt_fat32_hotpath::{
    write_fat32_data_mount_into, write_fat32_write_receipt_into,
};
use cranos_runtime::kernel_pass3_vfs_npt_fs_hotpath::format_fat32_full_path_stack;
use cranos_runtime::storage_fs_hotpath::{
    is_preferred_fat32_data_label, write_fat32_full_path_into, write_fat32_summary_line_into,
};

use crate::kprintln;
use crate::nvme::{self, OpenDisk};

#[path = "fat32/queue.rs"] // The host tests include these files by their paths.
mod queue;
#[path = "fat32/snapshot.rs"]
mod snapshot;
pub(crate) use queue::{
    finish, is_saving, number, poll, remove_later, replace_only_later, replace_verified_later,
    result, save, save_new, settled, take_failure, wait_result, write_after_fault,
};
pub(crate) use snapshot::{Snapshot, read_complete_later};

type Result<T> = core::result::Result<T, &'static str>;

static REVISION: AtomicU64 = AtomicU64::new(0);
static WRITES: AtomicU64 = AtomicU64::new(0);
const FINISH_NS: u64 = 30_000_000_000;

pub(crate) fn writes() -> u64 {
    WRITES.load(Ordering::Acquire)
}

pub(crate) fn holds(disk: usize, range: core::ops::Range<u64>) -> bool {
    let volumes = [esp_volumes(), data_volumes()];
    volumes.into_iter().flatten().any(|volume| {
        volume.disk_idx == disk
            && volume.fat_byte_start < range.end
            && range.start < volume.data_byte_start + volume.total_bytes()
    })
}

pub(crate) fn revision() -> u64 {
    REVISION.load(Ordering::Acquire)
}

struct NvmeDisk(usize);

impl BlockReader for NvmeDisk {
    fn read_bytes(&self, byte_offset: u64, dst: &mut [u8]) -> Result<()> {
        nvme::read_bytes(self.0, byte_offset, dst)
    }
}

struct Io {
    disk: OpenDisk,
    index: usize,
    now: bool,
}

impl Io {
    fn new(volume: &Fat32Volume, now: bool) -> Result<Self> {
        Ok(Self {
            disk: OpenDisk::new(volume.disk_idx)?,
            index: volume.disk_idx,
            now,
        })
    }
}

impl AsyncBlockIo for Io {
    async fn read(&mut self, at: u64, data: &mut [u8]) -> Result<()> {
        if self.now {
            nvme::read_bytes(self.index, at, data)
        } else {
            self.disk.read_later(at, data).await
        }
    }

    async fn write(&mut self, at: u64, data: &[u8]) -> Result<()> {
        WRITES.fetch_add(1, Ordering::AcqRel);
        let done = if self.now {
            self.disk.write(at, data)
        } else {
            self.disk.write_later(at, data).await
        };
        WRITES.fetch_add(1, Ordering::AcqRel);
        done
    }

    async fn flush(&mut self) -> Result<()> {
        if self.now {
            self.disk.flush()
        } else {
            self.disk.flush_later().await
        }
    }

    fn needs_flush(&self) -> bool {
        self.disk.needs_flush()
    }
}

fn now<T>(work: impl Future<Output = Result<T>>) -> Result<T> {
    match pin!(work).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(result) => result,
        Poll::Pending => Err("the boot disk is busy"),
    }
}

static mut ESP_VOLUMES: Vec<Fat32Volume> = Vec::new();
static mut DATA_VOLUMES: Vec<Fat32Volume> = Vec::new();

#[inline]
fn esp_volumes() -> &'static [Fat32Volume] {
    let ptr = &raw const ESP_VOLUMES;
    unsafe { &*ptr }
}

#[inline]
fn data_volumes() -> &'static [Fat32Volume] {
    let ptr = &raw const DATA_VOLUMES;
    unsafe { &*ptr }
}

/// Discovers and mounts all FAT32 EFI System Partitions and writable FAT32 data partitions across NVMe disks.
/// Mounts the volumes of the NVMe disks from `first` on.
pub fn init(first: usize) {
    let esp_ptr = &raw mut ESP_VOLUMES;
    let data_ptr = &raw mut DATA_VOLUMES;
    let (mounted, data_mounted) = unsafe { (&mut *esp_ptr, &mut *data_ptr) };
    mounted.retain(|v| v.disk_idx < first);
    data_mounted.retain(|v| v.disk_idx < first);
    // Each user of a volume keeps its place in memory. A volume of a late disk must not move the lists.
    let late = nvme::late_controllers() * nvme::MOST_NAMESPACES * MOST_GPT_PARTITIONS;
    mounted.reserve(late);
    data_mounted.reserve(late);
    for p in nvme::gpt_partitions(first) {
        let start_byte = p.start_lba.saturating_mul(p.sector_size as u64);
        let disk = NvmeDisk(p.disk_idx);
        if p.kind == "EFI System" {
            if let Some(v) = try_mount_fat32(&disk, p.disk_idx, p.part_num, start_byte, p.guid) {
                kprintln!(
                    "[fat32] Mounted esp{} (nvme{}p{}, clus={}B, label='{}')",
                    mounted.len(),
                    v.disk_idx,
                    v.part_num,
                    v.cluster_bytes,
                    v.label
                );
                mounted.push(v);
            }
        } else if let Some(v) = try_mount_fat32(&disk, p.disk_idx, p.part_num, start_byte, p.guid) {
            kprintln!(
                "[fat32] Mounted data{} (nvme{}p{}, clus={}B, label='{}')",
                data_mounted.len(),
                v.disk_idx,
                v.part_num,
                v.cluster_bytes,
                v.label
            );
            data_mounted.push(v);
        }
    }
}

pub fn esp_count() -> usize {
    esp_volumes().len()
}

pub fn data_count() -> usize {
    data_volumes().len()
}

pub fn data_mounts() -> Vec<String> {
    let vols = data_volumes();
    let mut out = Vec::with_capacity(vols.len());
    for index in 0..vols.len() {
        let mut mount = String::with_capacity(12);
        write_fat32_data_mount_into(index, &mut mount);
        out.push(mount);
    }
    out
}

pub(crate) fn preferred_data_mount() -> Option<String> {
    let vols = data_volumes();
    let preferred = preferred_data_vol(vols)?;
    let index = vols.iter().position(|v| core::ptr::eq(v, preferred))?;
    let mut mount = String::with_capacity(12);
    write_fat32_data_mount_into(index, &mut mount);
    Some(mount)
}

pub(crate) fn volume_free_bytes(mount: &str) -> Result<u64> {
    let (vol, _) = resolve_esp_borrowed(mount)?;
    now(async { vol.free_bytes(&mut Io::new(vol, true)?).await })
}

/// The volumes that CranOS can write, with their free space.
#[derive(Clone, Debug, Default)]
pub struct Sizes {
    pub data: Vec<WritableVolumeInfo>,
    pub esp_free: Option<u64>,
}

async fn volume_free_later(volume: &Fat32Volume) -> Result<u64> {
    volume.free_bytes(&mut Io::new(volume, false)?).await
}

/// Counts the free space. The desktop goes on.
pub async fn sizes_later() -> Sizes {
    let vols = data_volumes();
    let mut data = Vec::with_capacity(vols.len());
    for (i, v) in vols.iter().enumerate() {
        let mut mount = String::with_capacity(12);
        write_fat32_data_mount_into(i, &mut mount);
        data.push(WritableVolumeInfo {
            mount,
            label: v.label.clone(),
            disk_idx: v.disk_idx,
            part_num: v.part_num,
            free_bytes: volume_free_later(v).await.unwrap_or(0),
            total_bytes: v.total_bytes(),
            is_esp: false,
        });
    }
    let esp_free = match esp_volumes().first() {
        Some(esp) => volume_free_later(esp).await.ok(),
        None => None,
    };
    Sizes { data, esp_free }
}

pub fn esp_total_bytes() -> Option<u64> {
    esp_volumes().first().map(Fat32Volume::total_bytes)
}

pub fn summary_line() -> String {
    let vols = esp_volumes();
    let data = data_volumes();
    if vols.is_empty() && data.is_empty() {
        return String::from("no FAT32 volume mounted");
    }
    let mut esp_coords = [(0usize, 0usize); 16];
    let mut esp_n = 0usize;
    for v in vols.iter().take(esp_coords.len()) {
        esp_coords[esp_n] = (v.disk_idx, v.part_num);
        esp_n += 1;
    }
    let mut data_coords = [(0usize, 0usize); 16];
    let mut data_n = 0usize;
    for v in data.iter().take(data_coords.len()) {
        data_coords[data_n] = (v.disk_idx, v.part_num);
        data_n += 1;
    }
    let mut s = String::with_capacity(32 + (esp_n + data_n) * 20);
    if vols.len() <= esp_coords.len() && data.len() <= data_coords.len() {
        write_fat32_summary_line_into(&esp_coords[..esp_n], &data_coords[..data_n], &mut s);
    } else {
        let mut esps_v = Vec::with_capacity(vols.len());
        for v in vols {
            esps_v.push((v.disk_idx, v.part_num));
        }
        let mut data_v = Vec::with_capacity(data.len());
        for v in data {
            data_v.push((v.disk_idx, v.part_num));
        }
        write_fat32_summary_line_into(&esps_v, &data_v, &mut s);
    }
    s
}

pub(crate) fn mounted_esp(guid: [u8; 16]) -> Option<usize> {
    let vols = esp_volumes();
    let mut matches = vols.iter().enumerate().filter(|(_, v)| v.guid == guid);
    let (index, _) = matches.next()?;
    (guid != [0; 16] && matches.next().is_none()).then_some(index)
}

fn preferred_data_vol(data: &'static [Fat32Volume]) -> Option<&'static Fat32Volume> {
    data.iter()
        .find(|v| is_preferred_fat32_data_label(&v.label))
        .or_else(|| data.first())
}

fn resolve_esp_borrowed(raw: &str) -> Result<(&'static Fat32Volume, &str)> {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("/data") {
        let data = data_volumes();
        if data.is_empty() {
            return Err("no FAT32 data volume mounted");
        }
        if rest.is_empty() || rest.starts_with('/') {
            let vol = preferred_data_vol(data).ok_or("no FAT32 data volume mounted")?;
            let clean = if rest.is_empty() { "/" } else { rest };
            return Ok((vol, clean));
        }
        let (index, rel) = rest.split_once('/').unwrap_or((rest, "/"));
        if !index.is_empty() && index.bytes().all(|c| c.is_ascii_digit()) {
            let i = index
                .parse::<usize>()
                .map_err(|_| "invalid data volume index")?;
            let vol = data.get(i).ok_or("data volume index not mounted")?;
            return Ok((vol, if rel.is_empty() { "/" } else { rel }));
        }
    }
    let vols = esp_volumes();
    if vols.is_empty() {
        return Err("no FAT32 EFI System Partition mounted");
    }
    if let Some(rest) = trimmed.strip_prefix("/esp") {
        let (index, rel) = rest.split_once('/').unwrap_or((rest, "/"));
        if !index.is_empty() && index.bytes().all(|c| c.is_ascii_digit()) {
            let i = index.parse::<usize>().map_err(|_| "invalid ESP index")?;
            let vol = vols.get(i).ok_or("ESP index not mounted")?;
            return Ok((vol, if rel.is_empty() { "/" } else { rel }));
        }
    }
    let rel = trimmed
        .strip_prefix("/esp/")
        .or_else(|| (trimmed == "/esp").then_some("/"))
        .or_else(|| trimmed.strip_prefix("esp0:"))
        .or_else(|| trimmed.strip_prefix("esp:"))
        .unwrap_or(trimmed);
    let clean = if rel.is_empty() { "/" } else { rel };
    Ok((&vols[0], clean))
}

fn resolve_esp(raw: &str) -> Result<(&'static Fat32Volume, String)> {
    let (vol, rel) = resolve_esp_borrowed(raw)?;
    Ok((vol, String::from(rel)))
}

fn volume_kind_index(volume: &Fat32Volume) -> (&'static str, usize) {
    match data_volumes().iter().position(|v| core::ptr::eq(v, volume)) {
        Some(index) => ("data", index),
        None => (
            "esp",
            esp_volumes()
                .iter()
                .position(|v| core::ptr::eq(v, volume))
                .unwrap_or(0),
        ),
    }
}

fn full_path(volume: &Fat32Volume, rel: &str) -> String {
    let (kind, index) = volume_kind_index(volume);
    let mut path = String::with_capacity(12 + rel.len());
    write_fat32_full_path_into(kind, index, rel, &mut path);
    path
}

fn with_full_path<R>(volume: &Fat32Volume, rel: &str, f: impl FnOnce(&str) -> R) -> R {
    let (kind, index) = volume_kind_index(volume);
    let mut stack = [0u8; 256];
    if let Some(path) = format_fat32_full_path_stack(kind, index, rel, &mut stack) {
        f(path)
    } else {
        let owned = full_path(volume, rel);
        f(&owned)
    }
}

/// Resolves `path` on an ESP or FAT32 data volume to `(is_dir, size_bytes)` without listing the
/// parent directory or allocating per-entry `String`s.
pub fn stat_path(path: &str) -> Result<(bool, u32)> {
    let (vol, rel) = resolve_esp_borrowed(path)?;
    match with_full_path(vol, rel, queue::newest_state) {
        Some(queue::Queued::Data(data)) => return Ok((false, data.len() as u32)),
        Some(queue::Queued::Removed) => return Err(NOT_FOUND),
        None => {}
    }
    now(async {
        let mut io = Io::new(vol, true)?;
        match vol.resolve_path(&mut io, rel).await? {
            None => Ok((true, 0)),
            Some(entry) => Ok((entry.is_dir, if entry.is_dir { 0 } else { entry.size })),
        }
    })
}

pub fn list_dir(path: &str) -> Result<Vec<(String, bool, u32)>> {
    let (vol, rel) = resolve_esp_borrowed(path)?;
    let mut items = now(async {
        let mut io = Io::new(vol, true)?;
        let folder = vol.folder(&mut io, rel, NOT_FOUND).await?;
        vol.list_dir_tuples(&mut io, folder).await
    })?;
    with_full_path(vol, rel, |full| queue::show_changes(full, &mut items));
    items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    Ok(items)
}

pub fn read_file(path: &str, max_bytes: usize) -> Result<Vec<u8>> {
    let (vol, rel) = resolve_esp_borrowed(path)?;
    match with_full_path(vol, rel, queue::newest_state) {
        Some(queue::Queued::Data(data)) => return Ok(data[..data.len().min(max_bytes)].to_vec()),
        Some(queue::Queued::Removed) => return Err(NOT_FOUND),
        None => {}
    }
    now(async {
        let mut io = Io::new(vol, true)?;
        let entry = vol
            .resolve_path(&mut io, rel)
            .await?
            .ok_or("cannot read root directory as file")?;
        vol.read_entry_bytes(&mut io, &entry, max_bytes.min(96 * 1024 * 1024))
            .await
    })
}

fn change<T>(work: impl Future<Output = Result<T>>) -> Result<T> {
    if !finish(FINISH_NS) {
        return Err("the boot disk still saves earlier changes");
    }
    // A failed change can also touch a folder. A reader must never combine two revisions.
    REVISION.fetch_add(1, Ordering::AcqRel);
    now(work)
}

/// Makes the missing folders of a path. See also [`save_new`].
pub fn ensure_dir(path: &str) -> Result<()> {
    let (vol, rel) = resolve_esp_borrowed(path)?;
    change(async {
        let mut io = Io::new(vol, true)?;
        let mut cur = vol.root_cluster;
        for part in rel.trim().split('/').filter(|s| !s.is_empty()) {
            if part == "." || part == ".." {
                return Err("invalid directory component");
            }
            cur = vol.ensure_subdir(&mut io, cur, part).await?;
        }
        Ok(())
    })
}

pub(crate) fn read_complete(path: &str, limit: usize) -> Result<Vec<u8>> {
    let (vol, rel) = resolve_esp_borrowed(path)?;
    match with_full_path(vol, rel, queue::newest_state) {
        Some(queue::Queued::Data(data)) => {
            return if data.len() > limit {
                Err("ESP file exceeds size limit")
            } else {
                Ok(data.to_vec())
            };
        }
        Some(queue::Queued::Removed) => return Err(NOT_FOUND),
        None => {}
    }
    now(async { vol.read_whole(&mut Io::new(vol, true)?, rel, limit).await })
}

/// Writes a small file and waits for the disk. The desktop stands still for this time, so a change by a
/// person uses [`save`]. An existing file first gets a copy with the end `.BAK`.
pub fn write_file_safe(path: &str, data: &[u8]) -> Result<String> {
    replace_verified(path, data, MAX_SAFE_WRITE_BYTES)
}

pub(crate) fn replace_only(path: &str, data: &[u8]) -> Result<()> {
    if data.len() > MAX_SAFE_WRITE_BYTES {
        return Err("ESP write exceeds size limit");
    }
    let (vol, rel) = resolve_esp_borrowed(path)?;
    change(async { vol.replace_only(&mut Io::new(vol, true)?, rel, data).await })
}

pub(crate) fn replace_verified(path: &str, data: &[u8], limit: usize) -> Result<String> {
    if data.len() > limit || data.len() > u32::MAX as usize {
        return Err("ESP write exceeds size limit");
    }
    let (vol, rel) = resolve_esp_borrowed(path)?;
    let note = change(async { vol.replace(&mut Io::new(vol, true)?, rel, data).await })?;
    let mut receipt = String::with_capacity(56 + rel.len() + note.len());
    write_fat32_write_receipt_into(data.len(), rel, &note, &mut receipt);
    Ok(receipt)
}

pub(crate) fn remove_file_sync(path: &str) -> Result<()> {
    let (vol, rel) = resolve_esp_borrowed(path)?;
    change(async { vol.remove_file(&mut Io::new(vol, true)?, rel).await })
}

pub(crate) fn write_blob_file(path: &str, data: &[u8], limit: usize) -> Result<()> {
    if data.len() > limit || data.len() > u32::MAX as usize {
        return Err("ESP write exceeds size limit");
    }
    let (vol, rel) = resolve_esp_borrowed(path)?;
    change(async {
        let mut io = Io::new(vol, true)?;
        let (folder, name) = split_name(rel)?;
        let mut cluster = vol.root_cluster;
        for part in folder.split('/').filter(|part| !part.is_empty()) {
            if part == "." || part == ".." {
                return Err("invalid directory component");
            }
            cluster = vol.ensure_subdir(&mut io, cluster, part).await?;
        }
        vol.update_or_create_in_dir(&mut io, cluster, name, data)
            .await?;
        vol.verify(&mut io, rel, data).await
    })
}
