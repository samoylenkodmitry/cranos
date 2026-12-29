use alloc::string::String;
use alloc::vec::Vec;
use cranos_fs::ext4::{DiscoveredModel, ModelSource};
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::{
    write_ext4_home_subpath_into, write_ext4_joined_path_into,
};
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::ext4_is_gguf_filename;

use crate::kprintln;

use super::volumes::{Ext4Volume, mounted_volume_count, volume, volumes_snapshot};

static mut DFLASH_DRAFTERS: Vec<DiscoveredModel> = Vec::new();

#[inline]
fn drafters() -> &'static [DiscoveredModel] {
    let ptr = &raw const DFLASH_DRAFTERS;
    unsafe { &*ptr }
}

fn scan_dir_for_gguf(
    vol: &Ext4Volume,
    dir_path: &str,
    hdr_scratch: &mut Vec<u8>,
    out: &mut Vec<DiscoveredModel>,
) {
    let Ok(dir_ino) = vol.resolve_path(dir_path) else {
        return;
    };
    let _ = vol.visit_dir_inode(dir_ino, |entry_ino, name, ftype| {
        if ftype == 2 || !ext4_is_gguf_filename(name) {
            return true;
        }
        let Ok(inode) = vol.read_inode(entry_ino) else {
            return true;
        };
        if !inode.is_regular() || inode.size < 1024 * 1024 {
            return true;
        }
        if let Some(existing) = out
            .iter_mut()
            .find(|m| m.vol_idx == vol.vol_idx && m.inode == entry_ino)
        {
            if existing.filename == "model.gguf" && name != "model.gguf" {
                existing.filename.clear();
                existing.filename.push_str(name);
                write_ext4_joined_path_into(dir_path, name, &mut existing.path);
            }
            return true;
        }
        let mut full_path = String::with_capacity(dir_path.len() + 1 + name.len());
        write_ext4_joined_path_into(dir_path, name, &mut full_path);
        let (title, arch) = vol.peek_gguf_metadata_with_scratch(&inode, hdr_scratch);
        out.push(DiscoveredModel {
            source: ModelSource::Ext4,
            vol_idx: vol.vol_idx,
            inode: entry_ino,
            path: full_path,
            filename: String::from(name),
            size_bytes: inode.size,
            arch,
            title,
        });
        true
    });
}

fn discover_models_raw() -> (Vec<DiscoveredModel>, Vec<DiscoveredModel>) {
    let mut found = Vec::new();
    let mut hdr_scratch = Vec::new();
    let mut home_path = String::with_capacity(64);
    let vols = volumes_snapshot();
    for vol in &vols {
        for base in ["/cranos", "/models", "/"] {
            scan_dir_for_gguf(vol, base, &mut hdr_scratch, &mut found);
        }
        if let Ok(home_ino) = vol.resolve_path("/home") {
            let _ = vol.visit_dir_inode(home_ino, |_, user, ftype| {
                if ftype != 2 {
                    return true;
                }
                for sub in ["", "/models", "/Downloads", "/cranos", "/cranos-stage"] {
                    write_ext4_home_subpath_into(user, sub, &mut home_path);
                    scan_dir_for_gguf(vol, &home_path, &mut hdr_scratch, &mut found);
                }
                true
            });
        }
    }
    found.extend(crate::exfat::discover_models());
    found.extend(crate::iso9660::discover_models());
    let mut chat_models = Vec::with_capacity(found.len());
    let mut found_drafters = Vec::new();
    for m in found {
        if m.arch.eq_ignore_ascii_case("dflash") || m.arch.eq_ignore_ascii_case("dflash2") {
            found_drafters.push(m);
        } else {
            chat_models.push(m);
        }
    }
    chat_models.sort_by(|a, b| {
        let a_cranos = a.path.starts_with("/cranos/");
        let b_cranos = b.path.starts_with("/cranos/");
        b_cranos
            .cmp(&a_cranos)
            .then_with(|| b.size_bytes.cmp(&a.size_bytes))
    });
    (chat_models, found_drafters)
}

fn commit_discovered_models(
    chat_models: Vec<DiscoveredModel>,
    drafters_in: Vec<DiscoveredModel>,
) -> Vec<DiscoveredModel> {
    let vol_count = mounted_volume_count();
    let d_ptr = &raw mut DFLASH_DRAFTERS;
    unsafe {
        *d_ptr = drafters_in;
    }
    let d_ref = drafters();
    kprintln!(
        "[ext4] Discovered {} .gguf model(s) + {} drafter(s) across {} volume(s)",
        chat_models.len(),
        d_ref.len(),
        vol_count
    );
    for m in &chat_models {
        kprintln!(
            "[ext4]   vol{}:{} ({} MiB, arch='{}', title='{}')",
            m.vol_idx,
            m.path,
            m.size_bytes / (1024 * 1024),
            m.arch,
            m.title
        );
    }
    for d in d_ref {
        kprintln!(
            "[ext4]   [drafter] vol{}:{} ({} MiB, arch='{}')",
            d.vol_idx,
            d.path,
            d.size_bytes / (1024 * 1024),
            d.arch
        );
    }
    chat_models
}

/// Discovers `.gguf` models across all mounted ext4 NVMe volumes (scanning `/cranos`,
/// `/models`, `/`, and `/home/*/{models,Downloads,cranos}`).
pub fn discover_models() -> Vec<DiscoveredModel> {
    let (chat_models, found_drafters) = discover_models_raw();
    commit_discovered_models(chat_models, found_drafters)
}

/// Discovers `.gguf` models cooperatively without blocking the desktop loop on NVMe reads.
pub async fn discover_models_later() -> Vec<DiscoveredModel> {
    let (chat_models, found_drafters) = crate::read_later::read_later(discover_models_raw).await;
    commit_discovered_models(chat_models, found_drafters)
}

/// Physical block-device extent map for streaming a `.gguf` model asynchronously into RAM.
pub struct ModelExtentMap {
    pub disk_idx: usize,
    pub total_bytes: u64,
    pub extents: Vec<cranos_runtime::model_load::DiskExtent>,
}

/// Resolves a discovered `.gguf` model's on-disk extents (`Ext4` or `Exfat`).
/// Returns `Ok(None)` for file-backed ISOs that stream via chunked `iso9660` reads.
/// Safe to invoke inside `read_later::read_later`.
pub fn collect_model_extents(
    model: &DiscoveredModel,
) -> Result<Option<ModelExtentMap>, &'static str> {
    match model.source {
        ModelSource::Ext4 => {
            let vol = volume(model.vol_idx)?;
            let inode = vol.read_inode(model.inode)?;
            if inode.size != model.size_bytes {
                return Err("model file size changed");
            }
            let extents = vol.collect_inode_extents(&inode)?;
            Ok(Some(ModelExtentMap {
                disk_idx: vol.disk_idx,
                total_bytes: model.size_bytes,
                extents,
            }))
        }
        ModelSource::Exfat => {
            let full = model.display_path();
            let f = crate::exfat::open_file(&full)?;
            if f.size != model.size_bytes {
                return Err("exFAT model file size changed");
            }
            let (disk_idx, extents) = f.collect_extents()?;
            Ok(Some(ModelExtentMap {
                disk_idx,
                total_bytes: model.size_bytes,
                extents,
            }))
        }
        ModelSource::Iso => Ok(None),
    }
}

pub fn discovered_drafters() -> Vec<DiscoveredModel> {
    drafters().to_vec()
}
