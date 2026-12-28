//! Pure-Rust bare-metal ISO 9660 Level-3 (multi-extent `> 4 GiB`) reader with Rock Ridge
//! `NM`/`CE` and Joliet UTF-16BE filenames, backed by Ventoy's `VentoyOsParam` disk-region
//! table, raw ISO 9660 block media, or `cranos*.iso` residing on mounted exFAT drives.

use alloc::string::String;
use alloc::vec::Vec;
use cranos_boot_info::BootInfo;
use cranos_fs::block::BlockReader;
pub use cranos_fs::iso9660::IsoEntry;
use cranos_fs::iso9660::{IsoFileHandle, VentoyRegionsReader};
use cranos_runtime::kernel_pass3_vfs_npt_fs_hotpath::{
    decode_trimmed_lossy, parse_prefixed_vol_path,
};
use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::{
    parse_ventoy_img_loc_regions_into, parse_ventoy_os_param, write_fs_joined_path_into,
    write_iso_ventoy_exfat_src_into, write_iso_ventoy_regions_src_into,
    write_iso_ventoy_unmatched_into, write_vol_joined_path_into,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{ends_with_ascii_case, format_vol_prefixed};

use crate::block::{self, KernelBlock};
use crate::exfat::{self, ExfatFile};
use crate::ext4::{self, DiscoveredModel, ModelSource};
use crate::kprintln;

const VENTOY_GUID_BYTES: [u8; 16] = [
    0x20, 0x20, 0x77, 0x77, 0x77, 0x2e, 0x76, 0x65, 0x6e, 0x74, 0x6f, 0x79, 0x2e, 0x6e, 0x65, 0x74,
];

#[derive(Clone)]
enum IsoBacking {
    VentoyRegions(VentoyRegionsReader<KernelBlock>),
    RawBlock { disk_idx: usize, img_size: u64 },
    Exfat(ExfatFile),
}

impl BlockReader for IsoBacking {
    fn read_bytes(&self, offset: u64, dst: &mut [u8]) -> Result<(), &'static str> {
        if dst.is_empty() {
            return Ok(());
        }
        match self {
            Self::RawBlock { disk_idx, img_size } => {
                if offset.saturating_add(dst.len() as u64) > *img_size {
                    return Err("ISO raw read past end of image");
                }
                block::read_bytes(*disk_idx, offset, dst)
            }
            Self::Exfat(f) => {
                let got = f.read_at(offset, dst)?;
                if got < dst.len() {
                    return Err("ISO exFAT backing read truncated");
                }
                Ok(())
            }
            Self::VentoyRegions(v) => v.read_bytes(offset, dst),
        }
    }
}

#[derive(Clone)]
pub struct IsoFile(IsoFileHandle);

type IsoVolume = cranos_fs::iso9660::IsoVolume<IsoBacking>;

static mut ISO_VOLUMES: Vec<IsoVolume> = Vec::new();
static mut VENTOY_INFO: String = String::new();

#[inline]
fn volumes() -> &'static [IsoVolume] {
    let ptr = &raw const ISO_VOLUMES;
    unsafe { &*ptr }
}

#[inline]
fn ventoy_info() -> &'static str {
    let ptr = &raw const VENTOY_INFO;
    unsafe { (&*ptr).as_str() }
}

fn find_ventoy_disk(disk_guid: &[u8; 16], disk_sig: &[u8; 4], disk_size: u64) -> Option<usize> {
    let mut sec0 = [0u8; 512];
    let mut sec1 = [0u8; 512];
    for idx in 0..block::disk_count() {
        let Some(info) = block::disk_info(idx) else {
            continue;
        };
        let total = info.total_sectors.saturating_mul(info.sector_size as u64);
        if disk_size != 0 && total != disk_size {
            continue;
        }
        if block::read_bytes(idx, info.sector_size.max(512) as u64, &mut sec1).is_ok()
            && &sec1[0..8] == b"EFI PART"
            && &sec1[56..72] == disk_guid
        {
            return Some(idx);
        }
        if block::read_bytes(idx, 0, &mut sec0).is_ok()
            && sec0[510] == 0x55
            && sec0[511] == 0xAA
            && (&sec0[440..444] == disk_sig || sec0[440..444] == disk_guid[0..4])
        {
            return Some(idx);
        }
    }
    None
}

fn try_mount_ventoy(boot_info: &BootInfo) -> (Option<IsoVolume>, Option<String>) {
    if boot_info.ventoy_os_param_addr == 0 || boot_info.ventoy_os_param_len < 512 {
        return (None, None);
    }
    let raw =
        unsafe { core::slice::from_raw_parts(boot_info.ventoy_os_param_addr as *const u8, 512) };
    let Some(param) = parse_ventoy_os_param(raw, &VENTOY_GUID_BYTES) else {
        return (None, None);
    };
    let img_path = decode_trimmed_lossy(&raw[45..45 + param.img_path_len]);

    let Some(disk_idx) = find_ventoy_disk(&param.disk_guid, &param.disk_sig, param.disk_size)
    else {
        let mut note = String::with_capacity(44 + img_path.len());
        write_iso_ventoy_unmatched_into(&img_path, &mut note);
        unsafe { VENTOY_INFO = note };
        return (None, None);
    };
    if boot_info.ventoy_img_loc_addr != 0 && boot_info.ventoy_img_loc_len >= 28 {
        let loc_len = boot_info.ventoy_img_loc_len as usize;
        let loc = unsafe {
            core::slice::from_raw_parts(boot_info.ventoy_img_loc_addr as *const u8, loc_len)
        };
        let mut regions = Vec::new();
        if parse_ventoy_img_loc_regions_into(loc, &VENTOY_GUID_BYTES, &mut regions) {
            let mut src = String::with_capacity(40 + img_path.len());
            write_iso_ventoy_regions_src_into(disk_idx, &img_path, regions.len(), &mut src);
            if let Some(vol) = IsoVolume::mount(
                src.clone(),
                IsoBacking::VentoyRegions(VentoyRegionsReader {
                    reader: KernelBlock(disk_idx),
                    img_size: param.img_size,
                    regions,
                }),
            ) {
                unsafe { VENTOY_INFO = src };
                return (Some(vol), Some(img_path));
            }
        }
    }
    if !img_path.is_empty()
        && let Some(f) = exfat::open_on_disk_part(disk_idx, param.part_id, &img_path)
    {
        let mut src = String::with_capacity(28 + img_path.len());
        write_iso_ventoy_exfat_src_into(disk_idx, param.part_id, &img_path, &mut src);
        if let Some(vol) = IsoVolume::mount(src.clone(), IsoBacking::Exfat(f)) {
            unsafe { VENTOY_INFO = src };
            return (Some(vol), Some(img_path));
        }
    }
    (None, None)
}

/// Mounts the booted Ventoy ISO (when present), any raw ISO 9660 block device, and top-level
/// `cranos*.iso` images found on mounted exFAT volumes under `/iso0`, `/iso1`, ...
pub fn init(boot_info: &BootInfo) -> usize {
    let mut vols = Vec::new();
    let (ventoy_vol, ventoy_path) = try_mount_ventoy(boot_info);
    if let Some(v) = ventoy_vol {
        kprintln!("[iso9660] Mounted /iso0 ('{}', {})", v.vol_id, v.source);
        vols.push(v);
    }
    for disk_idx in 0..block::disk_count() {
        let Some(info) = block::disk_info(disk_idx) else {
            continue;
        };
        let img_size = info.total_sectors.saturating_mul(info.sector_size as u64);
        if img_size < 65_536 {
            continue;
        }
        if let Some(v) = IsoVolume::mount(
            info.name.clone(),
            IsoBacking::RawBlock { disk_idx, img_size },
        ) {
            kprintln!(
                "[iso9660] Mounted /iso{} ('{}', raw {})",
                vols.len(),
                v.vol_id,
                info.name
            );
            vols.push(v);
        }
    }
    for (full_path, file) in exfat::find_cranos_isos() {
        if let Some(ref vp) = ventoy_path
            && ends_with_ascii_case(&full_path, vp.as_bytes())
        {
            continue;
        }
        if let Some(v) = IsoVolume::mount(full_path, IsoBacking::Exfat(file)) {
            kprintln!(
                "[iso9660] Mounted /iso{} ('{}', {})",
                vols.len(),
                v.vol_id,
                v.source
            );
            vols.push(v);
        }
    }
    let n = vols.len();
    unsafe {
        ISO_VOLUMES = vols;
    }
    n
}

pub fn volume_count() -> usize {
    volumes().len()
}

pub fn ventoy_status() -> String {
    let s = ventoy_info();
    if s.is_empty() {
        String::from("none")
    } else {
        String::from(s)
    }
}

fn parse_vol_path(raw: &str) -> Result<(usize, &str), &'static str> {
    parse_prefixed_vol_path(
        raw,
        "iso",
        "expected /isoN/... path",
        "missing ISO volume index",
        "invalid ISO index",
    )
}

/// Resolves `raw_path` to `(is_dir, size_bytes)` with zero directory-listing allocations.
pub fn stat_path(raw_path: &str) -> Result<(bool, u64), &'static str> {
    let vols = volumes();
    let trimmed = raw_path.trim().trim_end_matches('/');
    if trimmed == "/iso" || trimmed == "iso" {
        return Ok((true, 0));
    }
    let (idx, rel) = parse_vol_path(raw_path)?;
    let vol = vols.get(idx).ok_or("ISO volume not mounted")?;
    vol.stat(rel)
}

fn list_dir_in_vol(
    vols: &[IsoVolume],
    idx: usize,
    rel: &str,
) -> Result<Vec<IsoEntry>, &'static str> {
    let vol = vols.get(idx).ok_or("ISO volume not mounted")?;
    vol.list_dir(rel)
}

pub fn list_dir(raw_path: &str) -> Result<Vec<IsoEntry>, &'static str> {
    let vols = volumes();
    let trimmed = raw_path.trim().trim_end_matches('/');
    if trimmed == "/iso" || trimmed == "iso" {
        let mut out = Vec::with_capacity(vols.len());
        for i in 0..vols.len() {
            out.push(IsoEntry {
                name: format_vol_prefixed("iso", i),
                is_dir: true,
                size: 0,
            });
        }
        return Ok(out);
    }
    let (idx, rel) = parse_vol_path(raw_path)?;
    list_dir_in_vol(vols, idx, rel)
}

pub fn open_file(raw_path: &str) -> Result<IsoFile, &'static str> {
    let (idx, rel) = parse_vol_path(raw_path)?;
    let vols = volumes();
    let vol = vols.get(idx).ok_or("ISO volume not mounted")?;
    Ok(IsoFile(vol.open_file(idx, rel)?))
}

impl IsoFile {
    pub fn size(&self) -> u64 {
        self.0.size()
    }

    pub fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<usize, &'static str> {
        let vols = volumes();
        let vol = vols.get(self.0.vol_idx).ok_or("ISO volume not mounted")?;
        self.0.read_at_on(vol, offset, dst)
    }
}

pub fn read_file_range(
    raw_path: &str,
    offset: u64,
    max_len: usize,
) -> Result<(Vec<u8>, u64), &'static str> {
    let (idx, rel) = parse_vol_path(raw_path)?;
    let vols = volumes();
    let vol = vols.get(idx).ok_or("ISO volume not mounted")?;
    vol.read_file_range(rel, offset, max_len)
}

pub fn read_text_file(
    raw_path: &str,
    start_line: usize,
    max_lines: usize,
    max_bytes: usize,
) -> Result<String, &'static str> {
    let (raw, total) = read_file_range(raw_path, 0, (max_bytes * 4).clamp(4096, 131_072))?;
    Ok(exfat::format_text_slice(
        &raw, total, start_line, max_lines, max_bytes,
    ))
}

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
