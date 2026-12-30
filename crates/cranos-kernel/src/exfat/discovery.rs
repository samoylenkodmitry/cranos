use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::{
    write_fs_joined_path_into, write_vol_joined_path_into,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{
    ends_with_ascii_case, is_cranos_iso_filename,
};

use crate::ext4::{self, DiscoveredModel, ModelSource};

use super::io::ExfatFile;
use super::volumes::snapshot_volumes;

pub fn discover_models() -> Vec<DiscoveredModel> {
    let vols = snapshot_volumes();
    if vols.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut hdr = Vec::new();
    for vol in &vols {
        for base in ["/cranos", "/models", "/llm", "/gguf", "/"] {
            let Ok(entries) = vol.list_dir(base) else {
                continue;
            };
            for e in entries {
                if e.is_dir
                    || e.size < 1024 * 1024
                    || e.name.len() <= 5
                    || !ends_with_ascii_case(&e.name, b".gguf")
                {
                    continue;
                }
                let mut rel = String::with_capacity(base.len() + 1 + e.name.len());
                write_fs_joined_path_into(base, &e.name, &mut rel);
                let (title, arch) = vol
                    .open_file(&rel)
                    .map(ExfatFile)
                    .and_then(|f| {
                        let want = (32 * 1024).min(f.size as usize);
                        hdr.resize(want, 0);
                        let n = f.read_at(0, &mut hdr[..want])?;
                        Ok(ext4::peek_gguf_metadata_bytes(&hdr[..n]))
                    })
                    .unwrap_or_default();
                out.push(DiscoveredModel {
                    source: ModelSource::Exfat,
                    vol_idx: vol.vol_idx,
                    inode: e.first_cluster,
                    path: rel,
                    filename: e.name,
                    size_bytes: e.size,
                    arch,
                    title,
                });
            }
        }
    }
    out
}

pub fn discover_zims() -> Vec<(String, String)> {
    let vols = snapshot_volumes();
    if vols.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for vol in &vols {
        for base in ["/kiwix", "/zim", "/cranos/kiwix", "/cranos/zim", "/"] {
            let Ok(entries) = vol.list_dir(base) else {
                continue;
            };
            for e in entries {
                if e.is_dir || e.name.len() <= 4 || !ends_with_ascii_case(&e.name, b".zim") {
                    continue;
                }
                let mut full = String::with_capacity(10 + base.len() + e.name.len());
                write_vol_joined_path_into("exfat", vol.vol_idx, base, &e.name, &mut full);
                out.push((full, e.name));
            }
        }
    }
    out
}

/// Returns top-level `cranos*.iso` images on mounted exFAT volumes for automatic ISO discovery.
pub fn find_cranos_isos() -> Vec<(String, ExfatFile)> {
    let vols = snapshot_volumes();
    if vols.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut rel_buf = String::with_capacity(64);
    for vol in &vols {
        let Ok(entries) = vol.list_dir("/") else {
            continue;
        };
        for e in entries {
            if !e.is_dir && e.size >= 65536 && is_cranos_iso_filename(&e.name) {
                write_fs_joined_path_into("/", &e.name, &mut rel_buf);
                if let Ok(f) = vol.open_file(&rel_buf).map(ExfatFile) {
                    let mut full = String::with_capacity(10 + e.name.len());
                    write_vol_joined_path_into("exfat", vol.vol_idx, "/", &e.name, &mut full);
                    out.push((full, f));
                }
            }
        }
    }
    out
}
