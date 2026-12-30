use alloc::string::String;
use alloc::vec::Vec;
use std::sync::Mutex;

use cranos_fs::fat32::{Fat32Volume, try_mount_fat32};
use cranos_runtime::capture_storage::WritableVolumeInfo;
use cranos_runtime::fs_hotpath::MOST_GPT_PARTITIONS;
use cranos_runtime::kernel_core_npt_fat32_hotpath::write_fat32_data_mount_into;
use cranos_runtime::storage_fs_hotpath::write_fat32_summary_line_into;

use crate::kprintln;
use crate::nvme;

use super::io::{Io, NvmeDisk, Result, now, writes};
use super::paths::{preferred_data_vol, resolve_esp_borrowed};

static mut ESP_VOLUMES: Vec<Fat32Volume> = Vec::new();
static mut DATA_VOLUMES: Vec<Fat32Volume> = Vec::new();
static SIZES_CACHE: Mutex<Option<((u64, usize, usize), Sizes)>> = Mutex::new(None);

#[inline]
pub(super) fn esp_volumes() -> &'static [Fat32Volume] {
    let ptr = &raw const ESP_VOLUMES;
    unsafe { &*ptr }
}

#[inline]
pub(super) fn data_volumes() -> &'static [Fat32Volume] {
    let ptr = &raw const DATA_VOLUMES;
    unsafe { &*ptr }
}

pub(crate) fn holds(disk: usize, range: core::ops::Range<u64>) -> bool {
    let volumes = [esp_volumes(), data_volumes()];
    volumes.into_iter().flatten().any(|volume| {
        volume.disk_idx == disk
            && volume.fat_byte_start < range.end
            && range.start < volume.data_byte_start + volume.total_bytes()
    })
}

/// Discovers and mounts all FAT32 EFI System Partitions and writable FAT32 data partitions across NVMe disks.
/// Mounts the volumes of the NVMe disks from `first` on.
pub fn init(first: usize) {
    SIZES_CACHE.lock().unwrap_or_else(|e| e.into_inner()).take();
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
    let key = (writes(), esp_count(), data_count());
    if key.0.is_multiple_of(2)
        && let Some((cached_key, cached)) = SIZES_CACHE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        && *cached_key == key
    {
        return cached.clone();
    }
    let vols = data_volumes();
    let mut data = Vec::with_capacity(vols.len());
    let mut complete = true;
    for (i, v) in vols.iter().enumerate() {
        let mut mount = String::with_capacity(12);
        write_fat32_data_mount_into(i, &mut mount);
        let free_bytes = match volume_free_later(v).await {
            Ok(bytes) => bytes,
            Err(_) => {
                complete = false;
                0
            }
        };
        data.push(WritableVolumeInfo {
            mount,
            label: v.label.clone(),
            disk_idx: v.disk_idx,
            part_num: v.part_num,
            free_bytes,
            total_bytes: v.total_bytes(),
            is_esp: false,
        });
    }
    let esp_free = match esp_volumes().first() {
        Some(esp) => match volume_free_later(esp).await {
            Ok(bytes) => Some(bytes),
            Err(_) => {
                complete = false;
                None
            }
        },
        None => None,
    };
    let sizes = Sizes { data, esp_free };
    let after = (writes(), esp_count(), data_count());
    if complete && key == after && key.0.is_multiple_of(2) {
        *SIZES_CACHE.lock().unwrap_or_else(|e| e.into_inner()) = Some((key, sizes.clone()));
    }
    sizes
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
