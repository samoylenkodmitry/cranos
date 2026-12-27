//! Pure-Rust bare-metal exFAT (Rev 1.00) reader over the unified `block` disk index.
//!
//! Mounts exFAT partitions across NVMe, SATA AHCI, and xHCI USB drives (including standard
//! Ventoy data partitions) so `.gguf` models, Kiwix `.zim` archives, `cranos.iso`, hardware
//! ID tables, and user files can be read directly without modifying host media.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;
use cranos_runtime::fs_hotpath::{
    ExfatDirScanner, ExfatDirSearch, ExfatRawEntry, push_coalesced_disk_extent,
};
use cranos_runtime::kernel_pass3_vfs_npt_fs_hotpath::{
    ExfatLabelScan, exfat_scan_volume_label_chunk, format_text_slice_into, parse_prefixed_vol_path,
};
use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::{
    ExfatSummaryEntry, parse_exfat_vbr, write_exfat_summary_line_into, write_fs_joined_path_into,
    write_vol_joined_path_into,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{
    ExfatDirListScanner, ends_with_ascii_case, format_vol_prefixed, is_cranos_iso_filename,
};

use crate::block;
use crate::ext4::{self, DiscoveredModel, ModelSource};
use crate::kprintln;

const MAX_DIR_BYTES: usize = 4 * 1024 * 1024;
const CHECKPOINT_STRIDE: u64 = 1024;

#[derive(Clone, Debug)]
pub struct ExfatEntry {
    pub name: String,
    pub is_dir: bool,
    pub size: u64,
    pub first_cluster: u32,
}

#[derive(Clone, Debug)]
pub struct ExfatFile {
    pub vol_idx: usize,
    pub size: u64,
    pub valid_size: u64,
    pub first_cluster: u32,
    pub no_fat_chain: bool,
    checkpoints: RefCell<Vec<u32>>,
}

struct ExfatVolume {
    vol_idx: usize,
    disk_idx: usize,
    disk_name: String,
    part_num: usize,
    fat_byte_start: u64,
    heap_byte_start: u64,
    cluster_size: u64,
    cluster_count: u32,
    root_cluster: u32,
    label: String,
}

static mut EXFAT_VOLUMES: Vec<ExfatVolume> = Vec::new();

#[inline]
fn volumes() -> &'static [ExfatVolume] {
    let ptr = &raw const EXFAT_VOLUMES;
    unsafe { &*ptr }
}

#[inline]
fn le32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

struct FatCache {
    page_idx: u64,
    buf: [u8; 4096],
}

impl FatCache {
    fn new() -> Self {
        Self {
            page_idx: u64::MAX,
            buf: [0; 4096],
        }
    }

    fn next_cluster(&mut self, vol: &ExfatVolume, cluster: u32) -> Option<u32> {
        let byte_off = (cluster as u64) * 4;
        let page = byte_off >> 12;
        if self.page_idx != page {
            block::read_bytes(
                vol.disk_idx,
                vol.fat_byte_start + (page << 12),
                &mut self.buf,
            )
            .ok()?;
            self.page_idx = page;
        }
        let next = le32(&self.buf, (byte_off & 0xFFF) as usize);
        if next >= 2 && next < vol.cluster_count.saturating_add(2) {
            Some(next)
        } else {
            None
        }
    }
}

impl ExfatVolume {
    fn cluster_offset(&self, cluster: u32) -> Result<u64, &'static str> {
        if cluster < 2 || cluster >= self.cluster_count.saturating_add(2) {
            return Err("exFAT cluster out of range");
        }
        Ok(self.heap_byte_start + (cluster as u64 - 2).saturating_mul(self.cluster_size))
    }

    fn for_each_extent(
        &self,
        first_cluster: u32,
        no_fat_chain: bool,
        checkpoints: Option<&RefCell<Vec<u32>>>,
        mut offset: u64,
        mut remaining: u64,
        mut emit: impl FnMut(u64, u64) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        if remaining == 0 {
            return Ok(());
        }
        if first_cluster < 2 {
            return Err("exFAT empty cluster chain");
        }
        if no_fat_chain {
            let start = self.cluster_offset(first_cluster)?.saturating_add(offset);
            return emit(start, remaining);
        }
        let cs = self.cluster_size;
        let mut cache = FatCache::new();
        let target_cluster = offset / cs;
        offset %= cs;
        let (mut cur_idx, mut cur) = if let Some(cp_cell) = checkpoints {
            let cp = cp_cell.borrow();
            let want_slot = (target_cluster / CHECKPOINT_STRIDE) as usize;
            if want_slot > 0 && !cp.is_empty() {
                let slot = want_slot.min(cp.len()) - 1;
                (((slot as u64) + 1) * CHECKPOINT_STRIDE, cp[slot])
            } else {
                (0, first_cluster)
            }
        } else {
            (0, first_cluster)
        };
        while cur_idx < target_cluster {
            cur = cache
                .next_cluster(self, cur)
                .ok_or("exFAT chain ended early")?;
            cur_idx += 1;
            if let Some(cp_cell) = checkpoints
                && cur_idx.is_multiple_of(CHECKPOINT_STRIDE)
            {
                let slot = (cur_idx / CHECKPOINT_STRIDE) as usize - 1;
                let mut cp = cp_cell.borrow_mut();
                if slot == cp.len() {
                    cp.push(cur);
                }
            }
        }
        while remaining > 0 {
            let run_start = cur;
            let mut run_bytes = cs - offset;
            while run_bytes < remaining {
                match cache.next_cluster(self, cur) {
                    Some(next) if next == cur + 1 => {
                        cur = next;
                        run_bytes = run_bytes.saturating_add(cs);
                    }
                    Some(next) => {
                        let take = run_bytes.min(remaining);
                        emit(self.cluster_offset(run_start)? + offset, take)?;
                        remaining -= take;
                        offset = 0;
                        cur = next;
                        run_bytes = 0;
                        break;
                    }
                    None => break,
                }
            }
            if run_bytes > 0 {
                let take = run_bytes.min(remaining);
                emit(self.cluster_offset(run_start)? + offset, take)?;
                remaining -= take;
                offset = 0;
                if remaining > 0 {
                    cur = cache
                        .next_cluster(self, cur)
                        .ok_or("exFAT chain truncated")?;
                }
            }
        }
        Ok(())
    }

    fn find_volume_label(&self) -> Option<String> {
        let cs = (self.cluster_size as usize).min(64 * 1024);
        let off = self.cluster_offset(self.root_cluster).ok()?;
        let mut stack_buf = [0u8; 4096];
        let mut pos = 0usize;
        while pos < cs {
            let take = (cs - pos).min(stack_buf.len());
            block::read_bytes(self.disk_idx, off + pos as u64, &mut stack_buf[..take]).ok()?;
            match exfat_scan_volume_label_chunk(&stack_buf[..take]) {
                ExfatLabelScan::Found(label) => return Some(label),
                ExfatLabelScan::EndOfDir => return None,
                ExfatLabelScan::Continue => {}
            }
            pos += take;
        }
        None
    }

    fn find_entry_in_dir(
        &self,
        first_cluster: u32,
        no_fat_chain: bool,
        max_len: usize,
        target: &str,
    ) -> Result<Option<ExfatRawEntry>, &'static str> {
        let cs = self.cluster_size as usize;
        let cap = max_len.clamp(cs, MAX_DIR_BYTES);
        let mut scanner = ExfatDirScanner::new();
        let mut stack_buf = [0u8; 4096];
        if no_fat_chain {
            let base = self.cluster_offset(first_cluster)?;
            let mut pos = 0usize;
            while pos < cap {
                let take = (cap - pos).min(stack_buf.len());
                block::read_bytes(self.disk_idx, base + pos as u64, &mut stack_buf[..take])?;
                match scanner.scan_cluster(&stack_buf[..take], target) {
                    ExfatDirSearch::Found(e) => return Ok(Some(e)),
                    ExfatDirSearch::EndOfDir => return Ok(None),
                    ExfatDirSearch::Continue => {}
                }
                pos += take;
            }
            return Ok(None);
        }

        let mut cache = FatCache::new();
        let mut cur = first_cluster;
        let mut read_total = 0usize;
        while read_total < cap {
            let off = self.cluster_offset(cur)?;
            let cluster_lim = (cap - read_total).min(cs);
            let mut pos = 0usize;
            while pos < cluster_lim {
                let take = (cluster_lim - pos).min(stack_buf.len());
                block::read_bytes(self.disk_idx, off + pos as u64, &mut stack_buf[..take])?;
                match scanner.scan_cluster(&stack_buf[..take], target) {
                    ExfatDirSearch::Found(e) => return Ok(Some(e)),
                    ExfatDirSearch::EndOfDir => return Ok(None),
                    ExfatDirSearch::Continue => {}
                }
                pos += take;
            }
            read_total += cluster_lim;
            let Some(next) = cache.next_cluster(self, cur) else {
                break;
            };
            cur = next;
        }
        Ok(None)
    }

    fn read_dir_clusters(
        &self,
        first_cluster: u32,
        no_fat_chain: bool,
        max_len: usize,
    ) -> Result<(Vec<ExfatEntry>, String), &'static str> {
        let cs = self.cluster_size as usize;
        let cap = max_len.clamp(cs, MAX_DIR_BYTES);
        let mut scanner = ExfatDirListScanner::new();
        let mut entries = Vec::with_capacity(16);
        let mut push_entry = |name: String, is_dir: bool, size: u64, first_cluster: u32| {
            entries.push(ExfatEntry {
                name,
                is_dir,
                size,
                first_cluster,
            });
        };
        let mut stack_buf = [0u8; 4096];

        if no_fat_chain {
            let base = self.cluster_offset(first_cluster)?;
            let mut pos = 0usize;
            while pos < cap {
                let take = (cap - pos).min(stack_buf.len());
                block::read_bytes(self.disk_idx, base + pos as u64, &mut stack_buf[..take])?;
                if scanner.scan_cluster(&stack_buf[..take], &mut push_entry) {
                    break;
                }
                pos += take;
            }
        } else {
            let mut cache = FatCache::new();
            let mut cur = first_cluster;
            let mut read_total = 0usize;
            'clusters: while read_total < cap {
                let off = self.cluster_offset(cur)?;
                let cluster_lim = (cap - read_total).min(cs);
                let mut pos = 0usize;
                while pos < cluster_lim {
                    let take = (cluster_lim - pos).min(stack_buf.len());
                    block::read_bytes(self.disk_idx, off + pos as u64, &mut stack_buf[..take])?;
                    if scanner.scan_cluster(&stack_buf[..take], &mut push_entry) {
                        break 'clusters;
                    }
                    pos += take;
                }
                read_total += cluster_lim;
                let Some(next) = cache.next_cluster(self, cur) else {
                    break;
                };
                cur = next;
            }
        }
        let label = scanner.take_label();
        entries.sort_by(|a, b| b.is_dir.cmp(&a.is_dir).then_with(|| a.name.cmp(&b.name)));
        Ok((entries, label))
    }

    fn resolve(&self, rel: &str) -> Result<Option<ExfatRawEntry>, &'static str> {
        let mut parts = rel
            .split('/')
            .filter(|s| !s.is_empty() && *s != ".")
            .peekable();
        if parts.peek().is_none() {
            return Ok(None);
        }
        let mut cur_cluster = self.root_cluster;
        let mut cur_no_chain = false;
        let mut cur_len = self.cluster_size as usize;
        while let Some(seg) = parts.next() {
            let found = self
                .find_entry_in_dir(cur_cluster, cur_no_chain, cur_len, seg)?
                .ok_or("exFAT path not found")?;
            if parts.peek().is_none() {
                return Ok(Some(found));
            }
            if !found.is_dir {
                return Err("exFAT path component is not a directory");
            }
            cur_cluster = found.first_cluster;
            cur_no_chain = found.no_fat_chain;
            cur_len = (found.size as usize).min(MAX_DIR_BYTES);
        }
        Ok(None)
    }
}

fn probe_volume(
    vol_idx: usize,
    disk_idx: usize,
    disk_name: &str,
    part_num: usize,
    part_byte_start: u64,
    part_bytes: u64,
) -> Option<ExfatVolume> {
    let mut vbr = [0u8; 512];
    block::read_bytes(disk_idx, part_byte_start, &mut vbr).ok()?;
    let info = parse_exfat_vbr(&vbr, part_byte_start)?;
    let mut vol = ExfatVolume {
        vol_idx,
        disk_idx,
        disk_name: String::from(disk_name),
        part_num,
        fat_byte_start: info.fat_byte_start,
        heap_byte_start: info.heap_byte_start,
        cluster_size: info.cluster_size,
        cluster_count: info.cluster_count,
        root_cluster: info.root_cluster,
        label: String::new(),
    };
    if let Some(label) = vol.find_volume_label() {
        vol.label = label;
    }
    kprintln!(
        "[exfat] Mounted /exfat{} ({}p{}, {} GiB, cs={} KiB, label='{}')",
        vol_idx,
        disk_name,
        part_num,
        part_bytes / (1024 * 1024 * 1024),
        info.cluster_size / 1024,
        vol.label
    );
    Some(vol)
}

/// Scans all NVMe, SATA AHCI, and xHCI USB disks for exFAT partitions and mounts them read-only.
pub fn init() -> usize {
    let mut vols = Vec::new();
    for disk_idx in 0..block::disk_count() {
        let Some(info) = block::disk_info(disk_idx) else {
            continue;
        };
        let parts = block::disk_partitions(disk_idx);
        if parts.is_empty() {
            let total = info.total_sectors.saturating_mul(info.sector_size as u64);
            if let Some(v) = probe_volume(vols.len(), disk_idx, &info.name, 0, 0, total) {
                vols.push(v);
            }
        } else {
            for (pnum, start, len) in parts {
                if let Some(v) = probe_volume(vols.len(), disk_idx, &info.name, pnum, start, len) {
                    vols.push(v);
                }
            }
        }
    }
    let n = vols.len();
    unsafe {
        EXFAT_VOLUMES = vols;
    }
    n
}

pub fn volume_count() -> usize {
    volumes().len()
}

pub fn summary_line() -> String {
    let vols = volumes();
    let mut out = String::with_capacity(24 + vols.len() * 32);
    write_exfat_summary_line_into(
        vols.iter().map(|v| ExfatSummaryEntry {
            vol_idx: v.vol_idx,
            label: &v.label,
            disk_name: &v.disk_name,
            part_num: v.part_num,
        }),
        &mut out,
    );
    out
}

fn parse_vol_path(raw: &str) -> Result<(usize, &str), &'static str> {
    parse_prefixed_vol_path(
        raw,
        "exfat",
        "expected /exfatN/... path",
        "missing exFAT volume index",
        "invalid exFAT index",
    )
}

/// Resolves `raw_path` to `(is_dir, size_bytes)` with zero heap or directory-listing allocations.
pub fn stat_path(raw_path: &str) -> Result<(bool, u64), &'static str> {
    let vols = volumes();
    let trimmed = raw_path.trim().trim_end_matches('/');
    if trimmed == "/exfat" || trimmed == "exfat" {
        return Ok((true, 0));
    }
    let (idx, rel) = parse_vol_path(raw_path)?;
    let vol = vols.get(idx).ok_or("exFAT volume not mounted")?;
    match vol.resolve(rel)? {
        None => Ok((true, 0)),
        Some(e) => Ok((e.is_dir, if e.is_dir { 0 } else { e.size })),
    }
}

fn list_dir_in_vol(
    vols: &[ExfatVolume],
    idx: usize,
    rel: &str,
) -> Result<Vec<ExfatEntry>, &'static str> {
    let vol = vols.get(idx).ok_or("exFAT volume not mounted")?;
    let (entries, _) = match vol.resolve(rel)? {
        None => vol.read_dir_clusters(vol.root_cluster, false, vol.cluster_size as usize)?,
        Some(e) if e.is_dir => vol.read_dir_clusters(
            e.first_cluster,
            e.no_fat_chain,
            (e.size as usize).min(MAX_DIR_BYTES),
        )?,
        Some(_) => return Err("exFAT path is not a directory"),
    };
    Ok(entries)
}

pub fn list_dir(raw_path: &str) -> Result<Vec<ExfatEntry>, &'static str> {
    let vols = volumes();
    let trimmed = raw_path.trim().trim_end_matches('/');
    if trimmed == "/exfat" || trimmed == "exfat" {
        let mut out = Vec::with_capacity(vols.len());
        for v in vols {
            out.push(ExfatEntry {
                name: format_vol_prefixed("exfat", v.vol_idx),
                is_dir: true,
                size: 0,
                first_cluster: v.root_cluster,
            });
        }
        return Ok(out);
    }
    let (idx, rel) = parse_vol_path(raw_path)?;
    list_dir_in_vol(vols, idx, rel)
}

pub fn open_file(raw_path: &str) -> Result<ExfatFile, &'static str> {
    let (idx, rel) = parse_vol_path(raw_path)?;
    open_on_volume(idx, rel)
}

pub fn open_on_disk_part(disk_idx: usize, part_num: usize, rel_path: &str) -> Option<ExfatFile> {
    let vols = volumes();
    let vol = vols
        .iter()
        .find(|v| v.disk_idx == disk_idx && (part_num == 0 || v.part_num == part_num))?;
    open_on_volume(vol.vol_idx, rel_path).ok()
}

fn open_on_volume(vol_idx: usize, rel: &str) -> Result<ExfatFile, &'static str> {
    let vols = volumes();
    let vol = vols.get(vol_idx).ok_or("exFAT volume not mounted")?;
    let entry = vol.resolve(rel)?.ok_or("exFAT path is a directory")?;
    if entry.is_dir {
        return Err("exFAT path is a directory");
    }
    Ok(ExfatFile {
        vol_idx,
        size: entry.size,
        valid_size: entry.valid_size,
        first_cluster: entry.first_cluster,
        no_fat_chain: entry.no_fat_chain,
        checkpoints: RefCell::new(Vec::new()),
    })
}

impl ExfatFile {
    pub fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<usize, &'static str> {
        if offset >= self.size || dst.is_empty() {
            return Ok(0);
        }
        let want = (dst.len() as u64).min(self.size - offset) as usize;
        let valid_end = self.valid_size.saturating_sub(offset).min(want as u64) as usize;
        if valid_end > 0 {
            let vols = volumes();
            let vol = vols.get(self.vol_idx).ok_or("exFAT volume not mounted")?;
            let mut pos = 0usize;
            vol.for_each_extent(
                self.first_cluster,
                self.no_fat_chain,
                Some(&self.checkpoints),
                offset,
                valid_end as u64,
                |disk_off, len| {
                    let n = len as usize;
                    block::read_bytes(vol.disk_idx, disk_off, &mut dst[pos..pos + n])?;
                    pos += n;
                    Ok(())
                },
            )?;
        }
        if valid_end < want {
            dst[valid_end..want].fill(0);
        }
        Ok(want)
    }

    pub fn collect_extents(
        &self,
    ) -> Result<(usize, Vec<cranos_runtime::model_load::DiskExtent>), &'static str> {
        let vols = volumes();
        let vol = vols.get(self.vol_idx).ok_or("exFAT volume not mounted")?;
        let mut extents = Vec::with_capacity(8);
        let mut file_off = 0u64;
        if self.valid_size > 0 {
            vol.for_each_extent(
                self.first_cluster,
                self.no_fat_chain,
                None,
                0,
                self.valid_size,
                |disk_off, len| {
                    push_coalesced_disk_extent(
                        &mut extents,
                        cranos_runtime::model_load::DiskExtent {
                            file_off,
                            disk_off,
                            len,
                            zero: false,
                        },
                    );
                    file_off += len;
                    Ok(())
                },
            )?;
        }
        if self.valid_size < self.size {
            extents.push(cranos_runtime::model_load::DiskExtent {
                file_off: self.valid_size,
                disk_off: 0,
                len: self.size - self.valid_size,
                zero: true,
            });
        }
        Ok((vol.disk_idx, extents))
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
    Ok(format_text_slice(
        &raw, total, start_line, max_lines, max_bytes,
    ))
}

pub(crate) fn format_text_slice(
    raw: &[u8],
    total: u64,
    start_line: usize,
    max_lines: usize,
    max_bytes: usize,
) -> String {
    let mut out = String::with_capacity(raw.len().min(max_bytes));
    format_text_slice_into(raw, total, start_line, max_lines, max_bytes, &mut out);
    out
}

pub fn discover_models() -> Vec<DiscoveredModel> {
    let vols = volumes();
    if vols.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut hdr = Vec::new();
    for vol in vols {
        for base in ["/cranos", "/models", "/llm", "/gguf", "/"] {
            let Ok(entries) = list_dir_in_vol(vols, vol.vol_idx, base) else {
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
                let (title, arch) = open_on_volume(vol.vol_idx, &rel)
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
    let vols = volumes();
    if vols.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for vol in vols {
        for base in ["/kiwix", "/zim", "/cranos/kiwix", "/cranos/zim", "/"] {
            let Ok(entries) = list_dir_in_vol(vols, vol.vol_idx, base) else {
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
    let vols = volumes();
    if vols.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut rel_buf = String::with_capacity(64);
    for vol in vols {
        let Ok(entries) = list_dir_in_vol(vols, vol.vol_idx, "/") else {
            continue;
        };
        for e in entries {
            if !e.is_dir && e.size >= 65536 && is_cranos_iso_filename(&e.name) {
                write_fs_joined_path_into("/", &e.name, &mut rel_buf);
                if let Ok(f) = open_on_volume(vol.vol_idx, &rel_buf) {
                    let mut full = String::with_capacity(10 + e.name.len());
                    write_vol_joined_path_into("exfat", vol.vol_idx, "/", &e.name, &mut full);
                    out.push((full, f));
                }
            }
        }
    }
    out
}
