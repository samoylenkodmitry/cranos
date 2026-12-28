//! Read-only GPT + ext4 (64-bit extents) filesystem driver over bare-metal NVMe.
//!
//! Powers SSD `.gguf` discovery, DMA extent collection, LLM file tools, and nested
//! Linux container image inspection via `cranos-fs`.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

pub use cranos_fs::ext4::{
    DiscoveredContainerImage, DiscoveredModel, FsDirEntry, ModelSource, peek_gguf_metadata_bytes,
};
use cranos_fs::ext4::{
    Ext4OpenFile, NestedExt4Reader, SUPERBLOCK, inspect_container_image, label,
    nested_has_root_file, parse_super, read_nested_app_file, read_nested_folder,
    read_nested_root_file,
};
use cranos_runtime::disk_look::DiskPartition;
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::{
    write_ext4_home_subpath_into, write_ext4_joined_path_into, write_ext4_read_err_into,
};
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::{
    ext4_is_gguf_filename, ext4_is_valid_container_ident,
};
use cranos_runtime::linux_app::image_disk;
use cranos_runtime::read_later::Kept;
use cranos_runtime::storage_service::Ext4Part;

use crate::block::{self, KernelBlock};
use crate::kprintln;
use crate::sync::SpinMutex;

pub type Ext4Volume = cranos_fs::ext4::Ext4Volume<KernelBlock>;

static EXT4_VOLUMES: SpinMutex<Vec<Arc<Ext4Volume>>> = SpinMutex::new(Vec::new());
static mut DFLASH_DRAFTERS: Vec<DiscoveredModel> = Vec::new();

#[inline]
fn volumes_snapshot() -> Vec<Arc<Ext4Volume>> {
    EXT4_VOLUMES.lock().clone()
}

#[inline]
fn drafters() -> &'static [DiscoveredModel] {
    let ptr = &raw const DFLASH_DRAFTERS;
    unsafe { &*ptr }
}

fn open_volume(found: Ext4Part) -> Option<Arc<Ext4Volume>> {
    let Ext4Part {
        number,
        disk,
        part,
        superblock,
    } = found;
    let (sb, vol_label) = (parse_super(&superblock)?, label(&superblock));
    let name = block::disk_info(disk)?.name;
    let gib = part.byte_len / (1024 * 1024 * 1024);
    kprintln!(
        "[ext4] Mounted vol{number} ({name}p{}, {gib} GiB, bs={}, label='{vol_label}')",
        part.part_num,
        sb.block_size
    );
    Some(Arc::new(Ext4Volume {
        reader: KernelBlock(disk),
        vol_idx: number,
        disk_idx: disk,
        part_byte_start: part.byte_start,
        part_bytes: part.byte_len,
        sb,
    }))
}

/// Takes the ext4 volumes of the first look at the disks. They have the numbers of their names in the table of the
/// storage service, so this reader makes no scan of its own.
pub fn init(found: Vec<Ext4Part>) -> usize {
    let mut vols = Vec::with_capacity(found.len());
    for part in found {
        if let Some(vol) = open_volume(part) {
            vols.push(vol);
        }
    }
    vols.sort_by_key(|v| v.vol_idx);
    let count = vols.len();
    *EXT4_VOLUMES.lock() = vols;
    count
}

/// Appends newly discovered ext4 volumes (for example from a late-answering disk) without
/// renumbering any already-mounted volume.
pub fn add_volumes(found: Vec<Ext4Part>) -> usize {
    if found.is_empty() {
        return 0;
    }
    let mut opened = Vec::with_capacity(found.len());
    for part in found {
        let already = {
            let guard = EXT4_VOLUMES.lock();
            guard.iter().any(|v| {
                v.vol_idx == part.number
                    || (v.disk_idx == part.disk && v.part_byte_start == part.part.byte_start)
            })
        };
        if !already && let Some(vol) = open_volume(part) {
            opened.push(vol);
        }
    }
    if opened.is_empty() {
        return 0;
    }
    let mut guard = EXT4_VOLUMES.lock();
    let mut added = 0usize;
    for vol in opened {
        if !guard.iter().any(|existing| {
            existing.vol_idx == vol.vol_idx
                || (existing.disk_idx == vol.disk_idx
                    && existing.part_byte_start == vol.part_byte_start)
        }) {
            guard.push(vol);
            added += 1;
        }
    }
    guard.sort_by_key(|v| v.vol_idx);
    added
}

/// Appends the ext4 volumes of disks that came later, for example USB storage. The first one gets this number.
pub fn scan_additional_disks(start_disk: usize, mut number: usize) {
    let mut added = Vec::new();
    for disk in start_disk..block::disk_count() {
        let Some(info) = block::disk_info(disk) else {
            continue;
        };
        let mut parts = block::disk_partitions(disk);
        if parts.is_empty() {
            parts.push((
                0,
                0,
                info.total_sectors.saturating_mul(info.sector_size as u64),
            ));
        }
        for (part_num, byte_start, byte_len) in parts {
            let mut superblock = [0; 1024];
            if block::read_bytes(disk, byte_start + 1024, &mut superblock).is_err() {
                continue;
            }
            let part = DiskPartition {
                part_num,
                byte_start,
                byte_len,
                is_esp: false,
            };
            if let Some(volume) = open_volume(Ext4Part {
                number,
                disk,
                part,
                superblock,
            }) {
                added.push(volume);
                number += 1;
            }
        }
    }
    if !added.is_empty() {
        let mut guard = EXT4_VOLUMES.lock();
        guard.extend(added);
        guard.sort_by_key(|v| v.vol_idx);
    }
}

/// Returns `true` when `vol<number>` is currently mounted by the kernel direct reader.
pub fn has_volume(number: usize) -> bool {
    EXT4_VOLUMES.lock().iter().any(|vol| vol.vol_idx == number)
}

/// Each volume has a smaller number. A number can be without a volume that the kernel can read.
pub fn volume_count() -> usize {
    EXT4_VOLUMES
        .lock()
        .iter()
        .map(|vol| vol.vol_idx + 1)
        .max()
        .unwrap_or(0)
}

fn volume(number: usize) -> Result<Arc<Ext4Volume>, &'static str> {
    EXT4_VOLUMES
        .lock()
        .iter()
        .find(|vol| vol.vol_idx == number)
        .cloned()
        .ok_or("invalid ext4 volume")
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
    let vol_count = EXT4_VOLUMES.lock().len();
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

fn resolve_vol_and_path(raw_path: &str) -> Result<(Arc<Ext4Volume>, &str), &'static str> {
    let vols = volumes_snapshot();
    if vols.is_empty() {
        return Err("no ext4 NVMe volumes mounted");
    }
    let trimmed = raw_path.trim();
    if let Some(rest) = trimmed.strip_prefix("vol")
        && let Some((num_s, p)) = rest.split_once(':')
        && let Ok(idx) = num_s.parse::<usize>()
        && let Ok(v) = volume(idx)
    {
        return Ok((v, if p.is_empty() { "/" } else { p }));
    }
    let norm = if trimmed.is_empty() { "/" } else { trimmed };
    for v in vols {
        if v.resolve_path(norm).is_ok() {
            return Ok((v, norm));
        }
    }
    Err("path not found on any mounted ext4 volume")
}

fn resolve_vol_and_inode(raw_path: &str) -> Result<(Arc<Ext4Volume>, &str, u32), &'static str> {
    let vols = volumes_snapshot();
    if vols.is_empty() {
        return Err("no ext4 NVMe volumes mounted");
    }
    let trimmed = raw_path.trim();
    if let Some(rest) = trimmed.strip_prefix("vol")
        && let Some((num_s, p)) = rest.split_once(':')
        && let Ok(idx) = num_s.parse::<usize>()
        && let Ok(v) = volume(idx)
    {
        let rel = if p.is_empty() { "/" } else { p };
        let ino = v.resolve_path(rel)?;
        return Ok((v, rel, ino));
    }
    let norm = if trimmed.is_empty() { "/" } else { trimmed };
    for v in vols {
        if let Ok(ino) = v.resolve_path(norm) {
            return Ok((v, norm, ino));
        }
    }
    Err("path not found on any mounted ext4 volume")
}

/// Returns true when the links in `path` lead out of `folder`. Both name a volume, like `vol0:/data`.
pub fn leaves(path: &str, folder: &str) -> bool {
    let Ok((vol_p, rel_p)) = resolve_vol_and_path(path) else {
        return false;
    };
    let mut path_canon = String::with_capacity(rel_p.len().max(1));
    if vol_p
        .resolve_canonical_into(rel_p, 0, &mut path_canon)
        .is_err()
    {
        return false;
    }
    let Ok((vol_f, rel_f)) = resolve_vol_and_path(folder) else {
        return true;
    };
    let mut folder_canon = String::with_capacity(rel_f.len().max(1));
    if vol_f
        .resolve_canonical_into(rel_f, 0, &mut folder_canon)
        .is_err()
    {
        return true;
    }
    if folder_canon == "/" {
        return false;
    }
    let within = path_canon == folder_canon
        || (path_canon.starts_with(folder_canon.as_str())
            && path_canon.as_bytes().get(folder_canon.len()) == Some(&b'/'));
    !within
}

/// Target of a link as the disk stores it. The path names a volume, like `vol0:/etc/localtime`.
pub fn link_target(path: &str) -> Option<String> {
    let (vol, rel) = resolve_vol_and_path(path).ok()?;
    let (folder, name) = rel.rsplit_once('/')?;
    let inode = vol
        .read_inode(
            vol.find_child_inode(vol.resolve_path(folder).ok()?, name)
                .ok()?,
        )
        .ok()?;
    if inode.is_symlink() {
        vol.read_symlink_target(&inode).ok()
    } else {
        None
    }
}

pub fn list_dir(path: &str) -> Result<Vec<FsDirEntry>, &'static str> {
    let (vol, _, ino) = resolve_vol_and_inode(path)?;
    vol.list_dir_sorted(ino)
}

pub fn read_text_file(
    path: &str,
    start_line: usize,
    max_lines: usize,
    max_bytes: usize,
) -> Result<String, &'static str> {
    let (vol, _, ino) = resolve_vol_and_inode(path)?;
    vol.read_text_inode(ino, start_line, max_lines, max_bytes)
}

/// Reads an arbitrary byte range `(offset..offset+max_len)` from a regular ext4 file for HTTP rescue pull.
/// Returns `(bytes, total_file_size)`.
pub fn read_file_range(
    path: &str,
    offset: u64,
    max_len: usize,
) -> Result<(Vec<u8>, u64), &'static str> {
    let (vol, _, ino) = resolve_vol_and_inode(path)?;
    vol.read_file_range_inode(ino, offset, max_len)
}

/// Reads an entire regular ext4 file up to `max_bytes` directly into one destination buffer.
pub fn read_file_all(path: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
    let (vol, _, ino) = resolve_vol_and_inode(path).map_err(|e| {
        let mut msg = String::with_capacity(path.len() + e.len() + 16);
        write_ext4_read_err_into(path, e, &mut msg);
        msg
    })?;
    vol.read_file_all_inode(path, ino, max_bytes)
}

pub fn search_files(
    dir: &str,
    query: &str,
    max_results: usize,
) -> Result<Vec<String>, &'static str> {
    let (vol, rel, start_ino) = resolve_vol_and_inode(dir)?;
    vol.search_files_from(rel, start_ino, query, max_results)
}

/// Recursive case-insensitive full-text grep across UTF-8 config/log files on ext4 SSDs
/// (designed for offline rescue inspection of `/etc`, `/var/log`, `/boot`, or user projects).
pub fn grep_dir(dir: &str, pattern: &str, max_hits: usize) -> Result<String, &'static str> {
    let (vol, rel, start_ino) = resolve_vol_and_inode(dir)?;
    vol.grep_dir_from(dir, rel, start_ino, pattern, max_hits)
}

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

/// Returns the disk, the first byte of the partition and the path of a file without links, like
/// `/cranos/snapshots.img`.
pub fn locate(path: &str) -> Result<(usize, u64, String), &'static str> {
    let (vol, rel) = resolve_vol_and_path(path)?;
    let mut joined = String::with_capacity(rel.len().max(1));
    vol.resolve_canonical_into(rel, 0, &mut joined)?;
    Ok((vol.disk_idx, vol.part_byte_start, joined))
}

/// Returns true when no change of the file system waits in its journal.
pub fn is_settled(disk_idx: usize, part_byte_start: u64) -> Result<bool, &'static str> {
    cranos_fs::ext4::is_settled(&KernelBlock(disk_idx), part_byte_start)
}

/// Returns ext4 volume indices backed by writable bare-metal NVMe disks.
pub fn nvme_vol_indices() -> Vec<usize> {
    let n_nvme = crate::nvme::disk_count();
    let vols = EXT4_VOLUMES.lock();
    let mut out = Vec::with_capacity(vols.len());
    for v in vols.iter() {
        if v.disk_idx < n_nvme {
            out.push(v.vol_idx);
        }
    }
    out
}

struct GuestDiskReader(crate::svm_mmio::GuestDiskFile);

impl NestedExt4Reader for GuestDiskReader {
    fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<usize, &'static str> {
        self.0.read_at(offset, dst)
    }
}

/// Reads the same data from the image of a catalog entry, also when the App Installer made it.
pub fn inspect_installed_image(image: &str) -> Result<Option<DiscoveredContainerImage>, String> {
    let path = image_disk(image);
    let file = crate::svm_mmio::GuestDiskFile::look(&path)?;
    let size = file.size();
    Ok(inspect_container_image(
        GuestDiskReader(file),
        String::from(image),
        path,
        size,
    ))
}

/// Returns `true` when the nested ext4 container image at `disk_path` ships `/vfs_ro`
/// (capable of mounting `/grants` and `/host/<alias>` via `HC_VFS_RO`).
pub fn container_image_has_vfs_ro(disk_path: &str) -> bool {
    container_image_has_root_file(disk_path, "vfs_ro")
}

/// Reads the text file `file_name` in the root directory of a container image. Returns `None` for an
/// image without this file. The text has at most 256 KiB.
pub fn read_container_root_file(
    disk_path: &str,
    file_name: &str,
) -> Result<Option<String>, String> {
    let file = crate::svm_mmio::GuestDiskFile::look(disk_path)?;
    read_nested_root_file(GuestDiskReader(file), file_name)
}

/// The names in the folder `folder` of a container image.
pub fn container_folder(disk_path: &str, folder: &str) -> Option<Vec<String>> {
    let file = crate::svm_mmio::GuestDiskFile::look(disk_path).ok()?;
    read_nested_folder(GuestDiskReader(file), folder)
}

/// Returns true when the root directory of a container image has an entry called `file_name`.
pub fn container_image_has_root_file(disk_path: &str, file_name: &str) -> bool {
    let Ok(file) = crate::svm_mmio::GuestDiskFile::look(disk_path) else {
        return false;
    };
    nested_has_root_file(GuestDiskReader(file), file_name)
}

type ImageMark = (String, Box<[u8; SUPERBLOCK]>);

static LOOKED: SpinMutex<Kept<ImageMark, Option<DiscoveredContainerImage>>> =
    SpinMutex::new(Kept::new());

/// The next look reads each image again.
pub fn forget_images() {
    LOOKED.lock().clear();
}

fn look_into_image(image: &str, path: String, size: u64) -> Option<DiscoveredContainerImage> {
    let file = OpenFile::open(&path).ok()?;
    let stamp = file.stamp().ok()?;
    let mut file = crate::svm_mmio::GuestDiskFile::ext4(file);
    let mut superblock = Box::new([0; SUPERBLOCK]);
    if file.read_at(SUPERBLOCK as u64, &mut superblock[..]).ok()? != SUPERBLOCK {
        return None;
    }
    let mark = (stamp, superblock);
    if let Some(found) = LOOKED.lock().get(&path, &mark) {
        return found.clone();
    }
    let failures = crate::read_later::failures();
    let found = inspect_container_image(
        GuestDiskReader(file),
        String::from(image),
        path.clone(),
        size,
    );
    // A part of the data can be missing, and the look comes again.
    if failures.is_some() && failures == crate::read_later::failures() {
        LOOKED.lock().put(&path, mark, found.clone());
    }
    found
}

/// Scans `vol0:/cranos/*.img` for installed CranOS Linux container ext4 images and inspects
/// their `/apps/*.sh` entrypoints and `/etc/cran-*` capability markers read-only.
pub fn discover_container_images() -> Vec<DiscoveredContainerImage> {
    let Ok(entries) = list_dir("vol0:/cranos") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries {
        if entry.is_dir {
            continue;
        }
        let Some(stem) = entry.name.strip_suffix(".img") else {
            continue;
        };
        if !ext4_is_valid_container_ident(stem) {
            continue;
        }
        let path = image_disk(stem);
        if let Some(info) = look_into_image(stem, path, entry.size) {
            out.push(info);
        }
    }
    out.sort_by(|a, b| a.image.cmp(&b.image));
    out
}

/// Reads the file `name` in the folder `apps` of a container image. Returns `None` for an image
/// without this file. The file has at most 256 KiB.
pub fn read_container_app_file(disk_path: &str, name: &str) -> Result<Option<Vec<u8>>, String> {
    let file = crate::svm_mmio::GuestDiskFile::look(disk_path)?;
    read_nested_app_file(GuestDiskReader(file), name)
}
