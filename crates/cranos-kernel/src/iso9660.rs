//! Pure-Rust bare-metal ISO 9660 Level-3 (multi-extent `> 4 GiB`) reader with Rock Ridge
//! `NM`/`CE` and Joliet UTF-16BE filenames, backed by Ventoy's `VentoyOsParam` disk-region
//! table, raw ISO 9660 block media, or `cranos*.iso` residing on mounted exFAT drives.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use cranos_boot_info::BootInfo;

use crate::block;
use crate::exfat::{self, ExfatFile};
use crate::ext4::{self, DiscoveredModel, ModelSource};
use crate::kprintln;

const VENTOY_GUID_BYTES: [u8; 16] = [
    0x20, 0x20, 0x77, 0x77, 0x77, 0x2e, 0x76, 0x65, 0x6e, 0x74, 0x6f, 0x79, 0x2e, 0x6e, 0x65, 0x74,
];
const MAX_DIR_BYTES: usize = 4 * 1024 * 1024;
const STREAM_CHUNK_BYTES: usize = 4 * 1024 * 1024;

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
                    let (img_s, disk_s, rlen) = regions
                        .iter()
                        .copied()
                        .find(|&(s, _, l)| offset >= s && offset < s.saturating_add(l))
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

    fn read_to_phys(&self, mut offset: u64, dst_phys: u64, len: usize) -> Result<(), &'static str> {
        if len == 0 {
            return Ok(());
        }
        match self {
            Self::RawBlock { disk_idx, img_size } => {
                if offset.saturating_add(len as u64) > *img_size {
                    return Err("ISO raw phys read past end");
                }
                block::read_bytes_phys(*disk_idx, offset, dst_phys, len)
            }
            Self::VentoyRegions {
                disk_idx,
                img_size,
                regions,
            } => {
                if offset.saturating_add(len as u64) > *img_size {
                    return Err("Ventoy ISO phys read past end");
                }
                let mut pos = 0usize;
                while pos < len {
                    let (img_s, disk_s, rlen) = regions
                        .iter()
                        .copied()
                        .find(|&(s, _, l)| offset >= s && offset < s.saturating_add(l))
                        .ok_or("Ventoy ISO offset unmapped")?;
                    let delta = offset - img_s;
                    let take = (rlen - delta).min((len - pos) as u64) as usize;
                    block::read_bytes_phys(
                        *disk_idx,
                        disk_s + delta,
                        dst_phys + pos as u64,
                        take,
                    )?;
                    offset += take as u64;
                    pos += take;
                }
                Ok(())
            }
            Self::Exfat(f) => {
                let dst = unsafe { core::slice::from_raw_parts_mut(dst_phys as *mut u8, len) };
                let got = f.read_at(offset, dst)?;
                if got < len {
                    return Err("ISO exFAT phys read truncated");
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
    pub extents: Vec<(u64, u64)>,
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

fn decode_utf16be(raw: &[u8]) -> String {
    let mut units = Vec::with_capacity(raw.len() / 2);
    for pair in raw.chunks_exact(2) {
        units.push(u16::from_be_bytes([pair[0], pair[1]]));
    }
    let s = String::from_utf16_lossy(&units);
    String::from(s.split(';').next().unwrap_or(&s).trim_end_matches('.'))
}

impl IsoVolume {
    fn parse_rock_ridge_name(&self, initial: &[u8]) -> Option<String> {
        let mut owned = Vec::new();
        let mut use_owned = false;
        let mut name_bytes = Vec::new();
        for _ in 0..8 {
            let slice = if use_owned { owned.as_slice() } else { initial };
            let mut pos = 0usize;
            let mut next_ce: Option<(u64, usize)> = None;
            while pos + 4 <= slice.len() {
                let sig = [slice[pos], slice[pos + 1]];
                let slen = slice[pos + 2] as usize;
                if slen < 4 || pos + slen > slice.len() {
                    break;
                }
                if &sig == b"NM" && slen >= 5 && (slice[pos + 4] & 0x06) == 0 {
                    name_bytes.extend_from_slice(&slice[pos + 5..pos + slen]);
                } else if &sig == b"CE" && slen >= 28 {
                    let blk = le32(slice, pos + 4) as u64;
                    let off = le32(slice, pos + 12) as u64;
                    let clen = (le32(slice, pos + 20) as usize).min(4096);
                    next_ce = Some((blk * self.block_size + off, clen));
                } else if &sig == b"ST" {
                    break;
                }
                pos += slen;
            }
            let Some((ce_off, ce_len)) = next_ce else {
                break;
            };
            owned.resize(ce_len, 0);
            if self.backing.read_exact_at(ce_off, &mut owned).is_err() {
                break;
            }
            use_owned = true;
        }
        if name_bytes.is_empty() {
            None
        } else {
            Some(String::from_utf8_lossy(&name_bytes).into_owned())
        }
    }

    fn read_dir(&self, dir_offset: u64, dir_len: u64) -> Result<Vec<IsoEntry>, &'static str> {
        let total = (dir_len as usize).min(MAX_DIR_BYTES);
        let mut buf = vec![0u8; total];
        self.backing.read_exact_at(dir_offset, &mut buf)?;
        let bs = self.block_size as usize;
        let mut out = Vec::new();
        let mut pending_extents: Vec<(u64, u64)> = Vec::new();
        let mut pending_size = 0u64;
        let mut pos = 0usize;
        while pos < buf.len() {
            let rlen = buf[pos] as usize;
            if rlen == 0 {
                pos = ((pos / bs) + 1) * bs;
                continue;
            }
            if rlen < 34 || pos + rlen > buf.len() {
                break;
            }
            let rec = &buf[pos..pos + rlen];
            pos += rlen;
            let id_len = rec[32] as usize;
            if 33 + id_len > rlen {
                continue;
            }
            let id = &rec[33..33 + id_len];
            if id_len == 1 && (id[0] == 0 || id[0] == 1) {
                continue;
            }
            let ext_off = (le32(rec, 2) as u64).saturating_mul(self.block_size);
            let ext_len = le32(rec, 10) as u64;
            let flags = rec[25];
            let is_dir = (flags & 0x02) != 0;
            let more_extents = (flags & 0x80) != 0;
            pending_extents.push((ext_off, ext_len));
            pending_size = pending_size.saturating_add(ext_len);
            if more_extents {
                continue;
            }
            let su_start = 33 + id_len + usize::from(id_len.is_multiple_of(2));
            let name = if !self.use_joliet {
                self.parse_rock_ridge_name(&rec[su_start.min(rlen)..rlen])
                    .unwrap_or_else(|| {
                        let raw = String::from_utf8_lossy(id);
                        let base = raw.split(';').next().unwrap_or(&raw);
                        String::from(base.trim_end_matches('.'))
                    })
            } else {
                decode_utf16be(id)
            };
            let extents = core::mem::take(&mut pending_extents);
            let size = pending_size;
            pending_size = 0;
            if !name.is_empty() {
                out.push(IsoEntry {
                    name,
                    is_dir,
                    size,
                    extents,
                });
            }
        }
        out.sort_by(|a, b| b.is_dir.cmp(&a.is_dir).then_with(|| a.name.cmp(&b.name)));
        Ok(out)
    }

    fn resolve(&self, rel: &str) -> Result<Option<IsoEntry>, &'static str> {
        let parts: Vec<&str> = rel.split('/').filter(|s| !s.is_empty() && *s != ".").collect();
        if parts.is_empty() {
            return Ok(None);
        }
        let mut cur_off = self.root_offset;
        let mut cur_len = self.root_len;
        for (idx, seg) in parts.iter().enumerate() {
            let entries = self.read_dir(cur_off, cur_len)?;
            let found = entries
                .into_iter()
                .find(|e| e.name.eq_ignore_ascii_case(seg))
                .ok_or("ISO path not found")?;
            if idx + 1 == parts.len() {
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
            && full_path.to_ascii_lowercase().ends_with(&vp.to_ascii_lowercase())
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

pub fn list_dir(raw_path: &str) -> Result<Vec<IsoEntry>, &'static str> {
    let vols = unsafe { &*(&raw const ISO_VOLUMES) };
    let trimmed = raw_path.trim().trim_end_matches('/');
    if trimmed == "/iso" || trimmed == "iso" {
        return Ok(vols
            .iter()
            .enumerate()
            .map(|(i, v)| IsoEntry {
                name: format!("iso{i}"),
                is_dir: true,
                size: 0,
                extents: vec![(v.root_offset, v.root_len)],
            })
            .collect());
    }
    let (idx, rel) = parse_vol_path(raw_path)?;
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

    pub fn stream_to_phys(
        &self,
        dst_phys: u64,
        on_progress: &mut dyn FnMut(u64, u64) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let vols = unsafe { &*(&raw const ISO_VOLUMES) };
        let vol = vols.get(self.vol_idx).ok_or("ISO volume not mounted")?;
        let mut done = 0u64;
        let mut next_cb = STREAM_CHUNK_BYTES as u64;
        for &(mut ext_off, mut ext_len) in &self.extents {
            while ext_len > 0 {
                let take = ext_len.min(STREAM_CHUNK_BYTES as u64) as usize;
                vol.backing.read_to_phys(ext_off, dst_phys + done, take)?;
                ext_off += take as u64;
                ext_len -= take as u64;
                done += take as u64;
                if done >= next_cb || done == self.size {
                    on_progress(done, self.size)?;
                    next_cb = done + STREAM_CHUNK_BYTES as u64;
                }
            }
        }
        Ok(())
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
            let dir = format!("/iso{vol_idx}{base}");
            let Ok(entries) = list_dir(&dir) else {
                continue;
            };
            for e in entries {
                let nb = e.name.as_bytes();
                if e.is_dir
                    || e.size < 1024 * 1024
                    || nb.len() <= 5
                    || !nb[nb.len() - 5..].eq_ignore_ascii_case(b".gguf")
                {
                    continue;
                }
                let rel = if base == "/" {
                    format!("/{}", e.name)
                } else {
                    format!("{base}/{}", e.name)
                };
                let full = format!("/iso{vol_idx}{rel}");
                let (title, arch) = read_file_range(&full, 0, 32 * 1024)
                    .map(|(hdr, _)| ext4::peek_gguf_metadata_bytes(&hdr))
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
            let dir = format!("/iso{vol_idx}{base}");
            let Ok(entries) = list_dir(&dir) else {
                continue;
            };
            for e in entries {
                let nb = e.name.as_bytes();
                if e.is_dir || nb.len() <= 4 || !nb[nb.len() - 4..].eq_ignore_ascii_case(b".zim") {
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
