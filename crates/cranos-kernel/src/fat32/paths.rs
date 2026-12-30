use alloc::string::String;

use cranos_fs::fat32::Fat32Volume;
use cranos_runtime::kernel_pass3_vfs_npt_fs_hotpath::format_fat32_full_path_stack;
use cranos_runtime::storage_fs_hotpath::{
    is_preferred_fat32_data_label, write_fat32_full_path_into,
};

use super::io::Result;
use super::mounts::{data_volumes, esp_volumes};

pub(super) fn preferred_data_vol(data: &'static [Fat32Volume]) -> Option<&'static Fat32Volume> {
    data.iter()
        .find(|v| is_preferred_fat32_data_label(&v.label))
        .or_else(|| data.first())
}

pub(super) fn resolve_esp_borrowed(raw: &str) -> Result<(&'static Fat32Volume, &str)> {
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

pub(super) fn resolve_esp(raw: &str) -> Result<(&'static Fat32Volume, String)> {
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

pub(super) fn full_path(volume: &Fat32Volume, rel: &str) -> String {
    let (kind, index) = volume_kind_index(volume);
    let mut path = String::with_capacity(12 + rel.len());
    write_fat32_full_path_into(kind, index, rel, &mut path);
    path
}

pub(super) fn with_full_path<R>(volume: &Fat32Volume, rel: &str, f: impl FnOnce(&str) -> R) -> R {
    let (kind, index) = volume_kind_index(volume);
    let mut stack = [0u8; 256];
    if let Some(path) = format_fat32_full_path_stack(kind, index, rel, &mut stack) {
        f(path)
    } else {
        let owned = full_path(volume, rel);
        f(&owned)
    }
}
