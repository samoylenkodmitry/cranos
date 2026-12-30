use alloc::string::String;
use alloc::vec::Vec;
use cranos_boot_info::BootInfo;
use cranos_fs::iso9660::VentoyRegionsReader;
use cranos_runtime::kernel_pass3_vfs_npt_fs_hotpath::decode_trimmed_lossy;
use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::{
    parse_ventoy_img_loc_regions_into, parse_ventoy_os_param, write_iso_ventoy_exfat_src_into,
    write_iso_ventoy_regions_src_into, write_iso_ventoy_unmatched_into,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::ends_with_ascii_case;

use crate::block::{self, KernelBlock};
use crate::exfat;
use crate::kprintln;

use super::backing::{IsoBacking, IsoVolume};

const VENTOY_GUID_BYTES: [u8; 16] = [
    0x20, 0x20, 0x77, 0x77, 0x77, 0x2e, 0x76, 0x65, 0x6e, 0x74, 0x6f, 0x79, 0x2e, 0x6e, 0x65, 0x74,
];

static mut ISO_VOLUMES: Vec<IsoVolume> = Vec::new();
static mut VENTOY_INFO: String = String::new();

#[inline]
pub(super) fn volumes() -> &'static [IsoVolume] {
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
