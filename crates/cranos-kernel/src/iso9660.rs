//! Pure-Rust bare-metal ISO 9660 Level-3 (multi-extent `> 4 GiB`) reader with Rock Ridge
//! `NM`/`CE` and Joliet UTF-16BE filenames, backed by Ventoy's `VentoyOsParam` disk-region
//! table, raw ISO 9660 block media, or `cranos*.iso` residing on mounted exFAT drives.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use cranos_boot_info::BootInfo;
use cranos_runtime::fs_hotpath::{
    IsoRecordStep, decode_iso9660_joliet_name, find_ventoy_region,
    iso9660_ascii_name_eq_ignore_ascii_case, iso9660_joliet_name_eq_ignore_ascii_case,
    iso9660_parse_rr_su_chunk, iso9660_rr_name_eq_ignore_ascii_case, parse_iso9660_dir_record,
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
                    let (img_s, disk_s, rlen) = find_ventoy_region(regions, offset)
                        .ok_or("Ventoy ISO offset unmapped")?;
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
    extents: Vec<(u64, u64)>,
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
fn le16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn le32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn le64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

struct IsoRawEntry {
    is_dir: bool,
    size: u64,
    extents: Vec<(u64, u64)>,
}

fn decode_utf16be(raw: &[u8]) -> String {
    decode_iso9660_joliet_name(raw)
}

impl IsoVolume {
    fn parse_rock_ridge_name_into(&self, initial: &[u8], name_buf: &mut [u8; 256]) -> usize {
        let mut stack_ce = [0u8; 2048];
        let mut heap_ce = Vec::new();
        let mut ce_source: u8 = 0; // 0 = initial, 1 = stack_ce, 2 = heap_ce
        let mut ce_len = 0usize;
        let mut name_len = 0usize;
        for _ in 0..8 {
            let slice = match ce_source {
                0 => initial,
                1 => &stack_ce[..ce_len],
                _ => &heap_ce[..ce_len],
            };
            let Some((ce_off, next_len)) =
                iso9660_parse_rr_su_chunk(slice, self.block_size, name_buf, &mut name_len)
            else {
                break;
            };
            if next_len <= stack_ce.len() {
                if self
                    .backing
                    .read_exact_at(ce_off, &mut stack_ce[..next_len])
                    .is_err()
                {
                    break;
                }
                ce_source = 1;
            } else {
                heap_ce.resize(next_len, 0);
                if self.backing.read_exact_at(ce_off, &mut heap_ce).is_err() {
                    break;
                }
                ce_source = 2;
            }
            ce_len = next_len;
        }
        name_len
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
                            let mut extents = Vec::with_capacity(1 + extra_extents.len());
                            if let Some(e0) = ext0 {
                                extents.push(e0);
                            }
                            extents.extend_from_slice(&extra_extents);
                            return Ok(Some(IsoRawEntry {
                                is_dir: rec.is_dir,
                                size,
                                extents,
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
        let mut out = Vec::new();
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
        let mut parts = rel.split('/').filter(|s| !s.is_empty() && *s != ".").peekable();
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
            let &(off, len) = found.extents.first().ok_or("ISO empty directory")?;
            cur_off = off;
            cur_len = len;
        }
        Ok(None)
    }
}

fn mount_backing(source: String, backing: IsoBacking) -> Option<IsoVolume> {
    let mut pvd = [0u8; 2048];
    backing.read_exact_at(32_768, &mut pvd).ok()?;
    if pvd[0] != 1 || &pvd[1..6] != b"CD001" || pvd[6] != 1 {
        return None;
    }
    let block_size = le16(&pvd, 128) as u64;
    if block_size != 2048 {
        return None;
    }
    let vol_id = String::from(String::from_utf8_lossy(&pvd[40..72]).trim());
    let pvd_root_off = (le32(&pvd, 156 + 2) as u64) * block_size;
    let pvd_root_len = le32(&pvd, 156 + 10) as u64;
    let mut vol = IsoVolume {
        source,
        vol_id,
        block_size,
        root_offset: pvd_root_off,
        root_len: pvd_root_len,
        use_joliet: false,
        backing,
    };
    // Keep Primary Volume Descriptor when Rock Ridge (`NM`) entries exist; use Joliet otherwise.
    let mut has_rr = false;
    if pvd_root_len >= 68 {
        let mut rbuf = [0u8; 2048];
        if vol.backing.read_exact_at(pvd_root_off, &mut rbuf).is_ok() {
            has_rr = rbuf.windows(2).any(|w| w == b"RR" || w == b"SP" || w == b"NM");
        }
    }
    if !has_rr {
        let mut vd = [0u8; 2048];
        for idx in 1..16u64 {
            if vol.backing.read_exact_at(32_768 + idx * 2048, &mut vd).is_err() {
                break;
            }
            if vd[0] == 255 || &vd[1..6] != b"CD001" {
                break;
            }
            if vd[0] == 2 && matches!(&vd[88..91], b"%/@" | b"%/C" | b"%/E") {
                vol.root_offset = (le32(&vd, 156 + 2) as u64) * block_size;
                vol.root_len = le32(&vd, 156 + 10) as u64;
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
            && (&sec0[440..444] == disk_sig || &sec0[440..444] == &disk_guid[0..4])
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
    let raw = unsafe { core::slice::from_raw_parts(boot_info.ventoy_os_param_addr as *const u8, 512) };
    if raw[0..16] != VENTOY_GUID_BYTES || raw.iter().fold(0u8, |a, &b| a.wrapping_add(b)) != 0 {
        return (None, None);
    }
    let mut disk_guid = [0u8; 16];
    disk_guid.copy_from_slice(&raw[17..33]);
    let disk_size = le64(raw, 33);
    let part_id = le16(raw, 41) as usize;
    let path_end = raw[45..429].iter().position(|&b| b == 0).unwrap_or(384);
    let img_path = String::from(String::from_utf8_lossy(&raw[45..45 + path_end]).trim());
    let img_size = le64(raw, 429);
    let mut disk_sig = [0u8; 4];
    disk_sig.copy_from_slice(&raw[481..485]);

    let Some(disk_idx) = find_ventoy_disk(&disk_guid, &disk_sig, disk_size) else {
        let note = format!("detected path='{}' (backing disk not matched)", img_path);
        unsafe { VENTOY_INFO = note };
        return (None, None);
    };
    if boot_info.ventoy_img_loc_addr != 0 && boot_info.ventoy_img_loc_len >= 28 {
        let loc_len = boot_info.ventoy_img_loc_len as usize;
        let loc = unsafe { core::slice::from_raw_parts(boot_info.ventoy_img_loc_addr as *const u8, loc_len) };
        if loc[0..16] == VENTOY_GUID_BYTES {
            let img_ss = le32(loc, 16) as u64;
            let disk_ss = le32(loc, 20) as u64;
            let max_r = (loc_len - 28) / 16;
            let count = (le32(loc, 24) as usize).min(max_r);
            if img_ss > 0 && disk_ss > 0 && count > 0 {
                let mut regions = Vec::with_capacity(count);
                for i in 0..count {
                    let off = 28 + i * 16;
                    let cnt = le32(loc, off) as u64;
                    let img_s = le32(loc, off + 4) as u64;
                    let disk_s = le64(loc, off + 8);
                    regions.push((img_s * img_ss, disk_s * disk_ss, cnt * img_ss));
                }
                regions.sort_unstable_by_key(|&(s, _, _)| s);
                let src = format!("ventoy:disk{}:{} ({} extent(s))", disk_idx, img_path, regions.len());
                if let Some(vol) = mount_backing(src.clone(), IsoBacking::VentoyRegions { disk_idx, img_size, regions }) {
                    unsafe { VENTOY_INFO = src };
                    return (Some(vol), Some(img_path));
                }
            }
        }
    }
    if !img_path.is_empty()
        && let Some(f) = exfat::open_on_disk_part(disk_idx, part_id, &img_path)
    {
        let src = format!("ventoy-exfat:disk{}p{}:{}", disk_idx, part_id, img_path);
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
        if let Some(v) = mount_backing(info.name.clone(), IsoBacking::RawBlock { disk_idx, img_size }) {
            kprintln!("[iso9660] Mounted /iso{} ('{}', raw {})", vols.len(), v.vol_id, info.name);
            vols.push(v);
        }
    }
    for (full_path, file) in exfat::find_cranos_isos() {
        if let Some(ref vp) = ventoy_path
            && ends_with_ascii_case(&full_path, vp.as_bytes())
        {
            continue;
        }
        if let Some(v) = mount_backing(full_path.clone(), IsoBacking::Exfat(file)) {
            kprintln!("[iso9660] Mounted /iso{} ('{}', {})", vols.len(), v.vol_id, full_path);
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
    unsafe { (*(&raw const ISO_VOLUMES)).len() }
}

pub fn ventoy_status() -> String {
    let s = unsafe { &*(&raw const VENTOY_INFO) };
    if s.is_empty() {
        String::from("none")
    } else {
        s.clone()
    }
}

fn parse_vol_path(raw: &str) -> Result<(usize, &str), &'static str> {
    let s = raw.trim().trim_start_matches('/');
    let rest = s.strip_prefix("iso").ok_or("expected /isoN/... path")?;
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digits == 0 {
        return Err("missing ISO volume index");
    }
    let idx = rest[..digits].parse::<usize>().map_err(|_| "invalid ISO index")?;
    let tail = rest[digits..].strip_prefix(':').unwrap_or(&rest[digits..]);
    Ok((idx, if tail.is_empty() { "/" } else { tail }))
}

fn list_dir_in_vol(vols: &[IsoVolume], idx: usize, rel: &str) -> Result<Vec<IsoEntry>, &'static str> {
    let vol = vols.get(idx).ok_or("ISO volume not mounted")?;
    match vol.resolve(rel)? {
        None => vol.read_dir(vol.root_offset, vol.root_len),
        Some(e) if e.is_dir => {
            let &(off, len) = e.extents.first().ok_or("ISO empty directory")?;
            vol.read_dir(off, len)
        }
        Some(_) => Err("ISO path is not a directory"),
    }
}

pub fn list_dir(raw_path: &str) -> Result<Vec<IsoEntry>, &'static str> {
    let vols = unsafe { &*(&raw const ISO_VOLUMES) };
    let trimmed = raw_path.trim().trim_end_matches('/');
    if trimmed == "/iso" || trimmed == "iso" {
        return Ok(vols
            .iter()
            .enumerate()
            .map(|(i, _)| IsoEntry {
                name: format_vol_prefixed("iso", i),
                is_dir: true,
                size: 0,
            })
            .collect());
    }
    let (idx, rel) = parse_vol_path(raw_path)?;
    list_dir_in_vol(vols, idx, rel)
}

pub fn open_file(raw_path: &str) -> Result<IsoFile, &'static str> {
    let (idx, rel) = parse_vol_path(raw_path)?;
    let vols = unsafe { &*(&raw const ISO_VOLUMES) };
    let vol = vols.get(idx).ok_or("ISO volume not mounted")?;
    let entry = vol.resolve(rel)?.ok_or("ISO path is a directory")?;
    if entry.is_dir {
        return Err("ISO path is a directory");
    }
    Ok(IsoFile {
        vol_idx: idx,
        size: entry.size,
        extents: entry.extents,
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
        let vols = unsafe { &*(&raw const ISO_VOLUMES) };
        let vol = vols.get(self.vol_idx).ok_or("ISO volume not mounted")?;
        let want = (dst.len() as u64).min(self.size - offset) as usize;
        let mut pos = 0usize;
        let mut cursor = 0u64;
        for &(ext_off, ext_len) in &self.extents {
            if pos >= want {
                break;
            }
            let ext_end = cursor.saturating_add(ext_len);
            if offset < ext_end {
                let delta = offset - cursor;
                let take = (ext_len - delta).min((want - pos) as u64) as usize;
                vol.backing.read_exact_at(ext_off + delta, &mut dst[pos..pos + take])?;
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
    Ok(exfat::format_text_slice(&raw, total, start_line, max_lines, max_bytes))
}

pub fn discover_models() -> Vec<DiscoveredModel> {
    let vols = unsafe { &*(&raw const ISO_VOLUMES) };
    let mut out = Vec::new();
    for vol_idx in 0..vols.len() {
        for base in ["/models", "/cranos", "/"] {
            let Ok(entries) = list_dir_in_vol(vols, vol_idx, base) else {
                continue;
            };
            for e in entries {
                if e.is_dir || e.size < 1024 * 1024 || e.name.len() <= 5 || !ends_with_ascii_case(&e.name, b".gguf") {
                    continue;
                }
                let rel = if base == "/" {
                    format!("/{}", e.name)
                } else {
                    format!("{base}/{}", e.name)
                };
                let (title, arch) = vols[vol_idx]
                    .resolve(&rel)
                    .ok()
                    .flatten()
                    .filter(|raw| !raw.is_dir)
                    .and_then(|raw| {
                        let f = IsoFile {
                            vol_idx,
                            size: raw.size,
                            extents: raw.extents,
                        };
                        let want = (32 * 1024).min(f.size as usize);
                        let mut hdr = vec![0u8; want];
                        let n = f.read_at(0, &mut hdr).ok()?;
                        hdr.truncate(n);
                        Some(ext4::peek_gguf_metadata_bytes(&hdr))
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
    let vols = unsafe { &*(&raw const ISO_VOLUMES) };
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
                let full = if base == "/" {
                    format!("/iso{vol_idx}/{}", e.name)
                } else {
                    format!("/iso{vol_idx}{base}/{}", e.name)
                };
                out.push((full, e.name));
            }
        }
    }
    out
}
