use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::{
    write_fs_joined_path_into, write_vol_joined_path_into,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::ends_with_ascii_case;

use crate::ext4::{self, DiscoveredModel, ModelSource};

use super::io::{IsoFile, list_dir_in_vol};
use super::mount::volumes;

pub fn discover_models() -> Vec<DiscoveredModel> {
    let vols = volumes();
    if vols.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut hdr = Vec::new();
    for vol_idx in 0..vols.len() {
        for base in ["/models", "/cranos", "/"] {
            let Ok(entries) = list_dir_in_vol(vols, vol_idx, base) else {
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
                let (title, arch) = vols[vol_idx]
                    .open_file(vol_idx, &rel)
                    .ok()
                    .and_then(|handle| {
                        let f = IsoFile(handle);
                        let want = (32 * 1024).min(f.size() as usize);
                        hdr.resize(want, 0);
                        let n = f.read_at(0, &mut hdr[..want]).ok()?;
                        Some(ext4::peek_gguf_metadata_bytes(&hdr[..n]))
                    })
                    .unwrap_or_default();
                out.push(DiscoveredModel {
                    source: ModelSource::Iso,
                    vol_idx,
                    inode: 0,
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
    let vols = volumes();
    if vols.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for vol_idx in 0..vols.len() {
        for base in ["/kiwix", "/zim", "/cranos/kiwix", "/cranos/zim", "/"] {
            let Ok(entries) = list_dir_in_vol(vols, vol_idx, base) else {
                continue;
            };
            for e in entries {
                if e.is_dir || e.name.len() <= 4 || !ends_with_ascii_case(&e.name, b".zim") {
                    continue;
                }
                let mut full = String::with_capacity(8 + base.len() + e.name.len());
                write_vol_joined_path_into("iso", vol_idx, base, &e.name, &mut full);
                out.push((full, e.name));
            }
        }
    }
    out
}
