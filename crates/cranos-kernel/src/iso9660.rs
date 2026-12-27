//! Pure-Rust bare-metal ISO 9660 Level-3 (multi-extent `> 4 GiB`) reader with Rock Ridge
//! `NM`/`CE` and Joliet UTF-16BE filenames, backed by Ventoy's `VentoyOsParam` disk-region
//! table, raw ISO 9660 block media, or `cranos*.iso` residing on mounted exFAT drives.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use cranos_boot_info::BootInfo;
use cranos_runtime::fs_hotpath::{
    IsoRecordStep, decode_iso9660_joliet_name, find_ventoy_region,
    iso9660_ascii_name_eq_ignore_ascii_case, iso9660_joliet_name_eq_ignore_ascii_case,
    iso9660_parse_rr_su_chunk, iso9660_rr_name_eq_ignore_ascii_case, parse_iso9660_dir_record,
};
use cranos_runtime::kernel_pass3_vfs_npt_fs_hotpath::{
    decode_trimmed_lossy, parse_prefixed_vol_path,
};
use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::{
    parse_iso9660_joliet_svd, parse_iso9660_pvd, parse_ventoy_img_loc_regions_into,
    parse_ventoy_os_param, write_fs_joined_path_into, write_iso_ventoy_exfat_src_into,
    write_iso_ventoy_regions_src_into, write_iso_ventoy_unmatched_into, write_vol_joined_path_into,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{
    decode_iso9660_ascii_id, decode_rr_name_bytes, ends_with_ascii_case, format_vol_prefixed,
};

use crate::block;
use crate::exfat::{self, ExfatFile};
use crate::ext4::{self, DiscoveredModel, ModelSource};
use crate::kprintln;

const VENTOY_GUID_BYTES: [u8; 16] = [
    0x20, 0x20, 0x77, 0x77, 0x77, 0x2e, 0x76, 0x65, 0x6e, 0x74, 0x6f, 0x79, 0x2e, 0x6e, 0x65, 0x74,
];
const MAX_DIR_BYTES: usize = 4 * 1024 * 1024;

#[derive(Clone)]
enum IsoBacking {
    VentoyRegions {
        disk_idx: usize,
        img_size: u64,
        regions: Vec<(u64, u64, u64)>, // (img_start_byte, disk_start_byte, len_bytes)
    },
    RawBlock {
        disk_idx: usize,
        img_size: u64,
    },
    Exfat(ExfatFile),
}

impl IsoBacking {
    fn read_exact_at(&self, mut offset: u64, dst: &mut [u8]) -> Result<(), &'static str> {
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
            Self::VentoyRegions {
                disk_idx,
                img_size,
                regions,
            } => {
                if offset.saturating_add(dst.len() as u64) > *img_size {
                    return Err("Ventoy ISO read past end of image");
                }
                let mut pos = 0usize;
                while pos < dst.len() {
                    let (img_s, disk_s, rlen) =
                        find_ventoy_region(regions, offset).ok_or("Ventoy ISO offset unmapped")?;
                    let delta = offset - img_s;
                    let take = (rlen - delta).min((dst.len() - pos) as u64) as usize;
                    block::read_bytes(*disk_idx, disk_s + delta, &mut dst[pos..pos + take])?;
                    offset += take as u64;
                    pos += take;
                }
                Ok(())
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct IsoEntry {
    pub name: String,
    pub is_dir: bool,
    pub size: u64,
}

#[derive(Clone)]
pub struct IsoFile {
    vol_idx: usize,
    size: u64,
    first_extent: (u64, u64),
    extra_extents: Vec<(u64, u64)>,
}

struct IsoVolume {
    source: String,
    vol_id: String,
    block_size: u64,
    root_offset: u64,
    root_len: u64,
    use_joliet: bool,
    backing: IsoBacking,
}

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
    unsafe { (*ptr).as_str() }
}

struct IsoRawEntry {
    is_dir: bool,
    size: u64,
    first_extent: (u64, u64),
    extra_extents: Vec<(u64, u64)>,
}

fn decode_utf16be(raw: &[u8]) -> String {
    decode_iso9660_joliet_name(raw)
}

impl IsoVolume {
    #[inline]
    fn parse_rock_ridge_name_into(&self, initial: &[u8], name_buf: &mut [u8; 256]) -> usize {
        let mut name_len = 0usize;
        if let Some((ce_off, next_len)) =
            iso9660_parse_rr_su_chunk(initial, self.block_size, name_buf, &mut name_len)
        {
            self.parse_rock_ridge_ce_slow(ce_off, next_len, name_buf, &mut name_len);
        }
        name_len
    }

    #[cold]
    #[inline(never)]
    fn parse_rock_ridge_ce_slow(
        &self,
        mut ce_off: u64,
        mut next_len: usize,
        name_buf: &mut [u8; 256],
        name_len: &mut usize,
    ) {
        let mut stack_ce = [0u8; 2048];
        let mut heap_ce = Vec::new();
        for _ in 0..7 {
            let slice: &[u8] = if next_len <= stack_ce.len() {
                if self
                    .backing
                    .read_exact_at(ce_off, &mut stack_ce[..next_len])
                    .is_err()
                {
                    break;
                }
                &stack_ce[..next_len]
            } else {
                heap_ce.resize(next_len, 0);
                if self.backing.read_exact_at(ce_off, &mut heap_ce).is_err() {
                    break;
                }
                &heap_ce[..next_len]
            };
            let Some((next_off, next_ce_len)) =
                iso9660_parse_rr_su_chunk(slice, self.block_size, name_buf, name_len)
            else {
                break;
            };
            ce_off = next_off;
            next_len = next_ce_len;
        }
    }

    fn find_entry_in_dir(
        &self,
        dir_offset: u64,
        dir_len: u64,
        target: &str,
    ) -> Result<Option<IsoRawEntry>, &'static str> {
        let total = (dir_len as usize).min(MAX_DIR_BYTES);
        let bs = (self.block_size as usize).min(2048);
        if bs == 0 {
            return Ok(None);
        }
        let mut sec = [0u8; 2048];
        let mut rr_buf = [0u8; 256];
        let mut first_ext: Option<(u64, u64)> = None;
        let mut extra_extents: Vec<(u64, u64)> = Vec::new();
        let mut pending_size = 0u64;
        let mut sec_off = 0usize;

        while sec_off < total {
            let chunk_len = (total - sec_off).min(bs);
            self.backing
                .read_exact_at(dir_offset + sec_off as u64, &mut sec[..chunk_len])?;
            let mut pos = 0usize;
            while pos < chunk_len {
                match parse_iso9660_dir_record(&sec[..chunk_len], pos, bs) {
                    IsoRecordStep::End => break,
                    IsoRecordStep::Skip(next) => pos = next,
                    IsoRecordStep::Record(rec, next) => {
                        pos = next;
                        if first_ext.is_none() {
                            first_ext = Some((rec.ext_off, rec.ext_len));
                        } else {
                            extra_extents.push((rec.ext_off, rec.ext_len));
                        }
                        pending_size = pending_size.saturating_add(rec.ext_len);
                        if rec.more_extents {
                            continue;
                        }
                        let matched = if self.use_joliet {
                            iso9660_joliet_name_eq_ignore_ascii_case(rec.id, target)
                        } else {
                            let rr_len =
                                self.parse_rock_ridge_name_into(rec.system_use, &mut rr_buf);
                            if rr_len > 0 {
                                iso9660_rr_name_eq_ignore_ascii_case(&rr_buf[..rr_len], target)
                            } else {
                                iso9660_ascii_name_eq_ignore_ascii_case(rec.id, target)
                            }
                        };
                        let ext0 = first_ext.take();
                        let size = pending_size;
                        pending_size = 0;
                        if matched {
                            let first_extent = ext0.unwrap_or((0, 0));
                            return Ok(Some(IsoRawEntry {
                                is_dir: rec.is_dir,
                                size,
                                first_extent,
                                extra_extents,
                            }));
                        }
                        extra_extents.clear();
                    }
                }
            }
            sec_off += chunk_len;
        }
        Ok(None)
    }

    fn read_dir(&self, dir_offset: u64, dir_len: u64) -> Result<Vec<IsoEntry>, &'static str> {
        let total = (dir_len as usize).min(MAX_DIR_BYTES);
        let bs = (self.block_size as usize).min(2048);
        if bs == 0 {
            return Ok(Vec::new());
        }
        let mut sec = [0u8; 2048];
        let mut rr_buf = [0u8; 256];
        let mut out = Vec::with_capacity(16);
        let mut pending_size = 0u64;
        let mut sec_off = 0usize;
        while sec_off < total {
            let chunk_len = (total - sec_off).min(bs);
            self.backing
                .read_exact_at(dir_offset + sec_off as u64, &mut sec[..chunk_len])?;
            let mut pos = 0usize;
            while pos < chunk_len {
                match parse_iso9660_dir_record(&sec[..chunk_len], pos, bs) {
                    IsoRecordStep::End => break,
                    IsoRecordStep::Skip(next) => pos = next,
                    IsoRecordStep::Record(rec, next) => {
                        pos = next;
                        pending_size = pending_size.saturating_add(rec.ext_len);
                        if rec.more_extents {
                            continue;
                        }
                        let name = if !self.use_joliet {
                            let rr_len =
                                self.parse_rock_ridge_name_into(rec.system_use, &mut rr_buf);
                            if rr_len > 0 {
                                decode_rr_name_bytes(&rr_buf[..rr_len])
                            } else {
                                decode_iso9660_ascii_id(rec.id)
                            }
                        } else {
                            decode_utf16be(rec.id)
                        };
                        let size = pending_size;
                        pending_size = 0;
                        if !name.is_empty() {
                            out.push(IsoEntry {
                                name,
                                is_dir: rec.is_dir,
                                size,
                            });
                        }
                    }
                }
            }
            sec_off += chunk_len;
        }
        out.sort_by(|a, b| b.is_dir.cmp(&a.is_dir).then_with(|| a.name.cmp(&b.name)));
        Ok(out)
    }

    fn resolve(&self, rel: &str) -> Result<Option<IsoRawEntry>, &'static str> {
        let mut parts = rel
            .split('/')
            .filter(|s| !s.is_empty() && *s != ".")
            .peekable();
        if parts.peek().is_none() {
            return Ok(None);
        }
        let mut cur_off = self.root_offset;
        let mut cur_len = self.root_len;
        while let Some(seg) = parts.next() {
            let found = self
                .find_entry_in_dir(cur_off, cur_len, seg)?
                .ok_or("ISO path not found")?;
            if parts.peek().is_none() {
                return Ok(Some(found));
            }
            if !found.is_dir {
                return Err("ISO path component is not a directory");
            }
            let (off, len) = found.first_extent;
            cur_off = off;
            cur_len = len;
        }
        Ok(None)
    }
}

fn mount_backing(source: String, backing: IsoBacking) -> Option<IsoVolume> {
    let mut pvd = [0u8; 2048];
    backing.read_exact_at(32_768, &mut pvd).ok()?;
    let hdr = parse_iso9660_pvd(&pvd)?;
    let vol_id = decode_trimmed_lossy(&pvd[40..72]);
    let mut vol = IsoVolume {
        source,
        vol_id,
        block_size: hdr.block_size,
        root_offset: hdr.root_offset,
        root_len: hdr.root_len,
        use_joliet: false,
        backing,
    };
    // Keep Primary Volume Descriptor when Rock Ridge (`NM`) entries exist; use Joliet otherwise.
    let mut has_rr = false;
    if hdr.root_len >= 68 {
        let mut rbuf = [0u8; 2048];
        if vol
            .backing
            .read_exact_at(hdr.root_offset, &mut rbuf)
            .is_ok()
        {
            has_rr = rbuf
                .windows(2)
                .any(|w| w == b"RR" || w == b"SP" || w == b"NM");
        }
    }
    if !has_rr {
        let mut vd = [0u8; 2048];
        for idx in 1..16u64 {
            if vol
                .backing
                .read_exact_at(32_768 + idx * 2048, &mut vd)
                .is_err()
            {
                break;
            }
            if vd[0] == 255 || &vd[1..6] != b"CD001" {
                break;
            }
            if let Some(joliet) = parse_iso9660_joliet_svd(&vd, hdr.block_size) {
                vol.root_offset = joliet.root_offset;
                vol.root_len = joliet.root_len;
                vol.use_joliet = true;
                break;
            }
        }
    }
    Some(vol)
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
            if let Some(vol) = mount_backing(
                src.clone(),
                IsoBacking::VentoyRegions {
                    disk_idx,
                    img_size: param.img_size,
                    regions,
                },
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
        if let Some(vol) = mount_backing(src.clone(), IsoBacking::Exfat(f)) {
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
        if let Some(v) = mount_backing(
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
        if let Some(v) = mount_backing(full_path, IsoBacking::Exfat(file)) {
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
    match vol.resolve(rel)? {
        None => Ok((true, 0)),
        Some(e) => Ok((e.is_dir, if e.is_dir { 0 } else { e.size })),
    }
}

fn list_dir_in_vol(
    vols: &[IsoVolume],
    idx: usize,
    rel: &str,
) -> Result<Vec<IsoEntry>, &'static str> {
    let vol = vols.get(idx).ok_or("ISO volume not mounted")?;
    match vol.resolve(rel)? {
        None => vol.read_dir(vol.root_offset, vol.root_len),
        Some(e) if e.is_dir => {
            let (off, len) = e.first_extent;
            vol.read_dir(off, len)
        }
        Some(_) => Err("ISO path is not a directory"),
    }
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
    let entry = vol.resolve(rel)?.ok_or("ISO path is a directory")?;
    if entry.is_dir {
        return Err("ISO path is a directory");
    }
    Ok(IsoFile {
        vol_idx: idx,
        size: entry.size,
        first_extent: entry.first_extent,
        extra_extents: entry.extra_extents,
    })
}

impl IsoFile {
    pub fn size(&self) -> u64 {
        self.size
    }

    pub fn read_at(&self, mut offset: u64, dst: &mut [u8]) -> Result<usize, &'static str> {
        if offset >= self.size || dst.is_empty() {
            return Ok(0);
        }
        let vols = volumes();
        let vol = vols.get(self.vol_idx).ok_or("ISO volume not mounted")?;
        let want = (dst.len() as u64).min(self.size - offset) as usize;
        let mut pos = 0usize;
        let mut cursor = 0u64;
        for &(ext_off, ext_len) in core::iter::once(&self.first_extent).chain(&self.extra_extents) {
            if pos >= want {
                break;
            }
            let ext_end = cursor.saturating_add(ext_len);
            if offset < ext_end {
                let delta = offset - cursor;
                let take = (ext_len - delta).min((want - pos) as u64) as usize;
                vol.backing
                    .read_exact_at(ext_off + delta, &mut dst[pos..pos + take])?;
                pos += take;
                offset += take as u64;
            }
            cursor = ext_end;
        }
        Ok(pos)
    }
}

pub fn read_file_range(
    raw_path: &str,
    offset: u64,
    max_len: usize,
) -> Result<(Vec<u8>, u64), &'static str> {
    let f = open_file(raw_path)?;
    if offset >= f.size || max_len == 0 {
        return Ok((Vec::new(), f.size));
    }
    let want = (max_len as u64).min(f.size - offset) as usize;
    let mut buf = vec![0u8; want];
    let got = f.read_at(offset, &mut buf)?;
    buf.truncate(got);
    Ok((buf, f.size))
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
                    .resolve(&rel)
                    .ok()
                    .flatten()
                    .filter(|raw| !raw.is_dir)
                    .and_then(|raw| {
                        let f = IsoFile {
                            vol_idx,
                            size: raw.size,
                            first_extent: raw.first_extent,
                            extra_extents: raw.extra_extents,
                        };
                        let want = (32 * 1024).min(f.size as usize);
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
