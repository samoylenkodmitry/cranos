//! Pure-safe read-only exFAT (Rev 1.00) filesystem driver over [`BlockReader`].

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::fs_hotpath::{
    ExfatDirScanner, ExfatDirSearch, ExfatRawEntry, push_coalesced_disk_extent,
};
use cranos_runtime::kernel_pass3_vfs_npt_fs_hotpath::{
    ExfatLabelScan, exfat_scan_volume_label_chunk, format_text_slice_into,
};
use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::parse_exfat_vbr;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::ExfatDirListScanner;
use cranos_runtime::model_load::DiskExtent;

use crate::block::BlockReader;

/// Maximum directory bytes scanned when enumerating or searching an exFAT folder.
pub const MAX_DIR_BYTES: usize = 4 * 1024 * 1024;
const CHECKPOINT_STRIDE: u64 = 1024;

/// One decoded directory entry from an exFAT volume.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExfatEntry {
    /// Decoded UTF-8 filename.
    pub name: String,
    /// `true` when this entry is a subdirectory.
    pub is_dir: bool,
    /// File byte size (`0` for directories).
    pub size: u64,
    /// First data cluster (`>= 2` when non-empty).
    pub first_cluster: u32,
}

/// Open exFAT file handle with lazy cluster-chain seek checkpoints.
#[derive(Clone, Debug)]
pub struct ExfatFileHandle {
    /// Mounted volume index chosen by the caller.
    pub vol_idx: usize,
    /// Logical byte length of the file.
    pub size: u64,
    /// Valid initialized data byte length (`<= size`).
    pub valid_size: u64,
    /// First cluster of the file's data allocation.
    pub first_cluster: u32,
    /// `true` when the file is contiguous and bypasses FAT chain traversal.
    pub no_fat_chain: bool,
    checkpoints: RefCell<Vec<u32>>,
}

impl ExfatFileHandle {
    /// Constructs a new open file handle from resolved exFAT metadata.
    pub fn new(
        vol_idx: usize,
        size: u64,
        valid_size: u64,
        first_cluster: u32,
        no_fat_chain: bool,
    ) -> Self {
        Self {
            vol_idx,
            size,
            valid_size,
            first_cluster,
            no_fat_chain,
            checkpoints: RefCell::new(Vec::new()),
        }
    }

    /// Reads up to `dst.len()` bytes starting at `offset` from `vol`.
    pub fn read_at_on<R: BlockReader>(
        &self,
        vol: &ExfatVolume<R>,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<usize, &'static str> {
        if offset >= self.size || dst.is_empty() {
            return Ok(0);
        }
        let want = (dst.len() as u64).min(self.size - offset) as usize;
        let valid_end = self.valid_size.saturating_sub(offset).min(want as u64) as usize;
        if valid_end > 0 {
            let mut pos = 0usize;
            vol.for_each_extent(
                self.first_cluster,
                self.no_fat_chain,
                Some(&self.checkpoints),
                offset,
                valid_end as u64,
                |disk_off, len| {
                    let n = len as usize;
                    vol.reader.read_bytes(disk_off, &mut dst[pos..pos + n])?;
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

    /// Collects coalesced physical disk extents covering the entire file on `vol`.
    pub fn collect_extents_on<R: BlockReader>(
        &self,
        vol: &ExfatVolume<R>,
    ) -> Result<Vec<DiskExtent>, &'static str> {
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
                        DiskExtent {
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
            extents.push(DiskExtent {
                file_off: self.valid_size,
                disk_off: 0,
                len: self.size - self.valid_size,
                zero: true,
            });
        }
        Ok(extents)
    }
}

/// Mounted read-only exFAT volume over a [`BlockReader`] backend.
#[derive(Clone)]
pub struct ExfatVolume<R> {
    /// Backing block reader.
    pub reader: R,
    /// Caller-assigned mounted volume index.
    pub vol_idx: usize,
    /// Backing disk index (metadata for caller registries).
    pub disk_idx: usize,
    /// Backing disk name (e.g. `usb0`).
    pub disk_name: String,
    /// 1-based partition number (`0` for superfloppy).
    pub part_num: usize,
    /// Byte offset where the FAT begins on `reader`.
    pub fat_byte_start: u64,
    /// Byte offset where cluster 2 begins on `reader`.
    pub heap_byte_start: u64,
    /// Bytes per exFAT cluster.
    pub cluster_size: u64,
    /// Number of addressable data clusters.
    pub cluster_count: u32,
    /// First cluster of the root directory.
    pub root_cluster: u32,
    /// Decoded volume label, when present.
    pub label: String,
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

    fn next_cluster<R: BlockReader>(&mut self, vol: &ExfatVolume<R>, cluster: u32) -> Option<u32> {
        let byte_off = (cluster as u64) * 4;
        let page = byte_off >> 12;
        if self.page_idx != page {
            vol.reader
                .read_bytes(vol.fat_byte_start + (page << 12), &mut self.buf)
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

impl<R: BlockReader> ExfatVolume<R> {
    /// Probes and mounts an exFAT volume starting at `part_byte_start` on `reader`.
    pub fn probe(
        reader: R,
        vol_idx: usize,
        disk_idx: usize,
        disk_name: &str,
        part_num: usize,
        part_byte_start: u64,
    ) -> Option<Self> {
        let mut vbr = [0u8; 512];
        reader.read_bytes(part_byte_start, &mut vbr).ok()?;
        let info = parse_exfat_vbr(&vbr, part_byte_start)?;
        let mut vol = Self {
            reader,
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
        Some(vol)
    }

    /// Computes the byte offset on `reader` for data `cluster`.
    pub fn cluster_offset(&self, cluster: u32) -> Result<u64, &'static str> {
        if cluster < 2 || cluster >= self.cluster_count.saturating_add(2) {
            return Err("exFAT cluster out of range");
        }
        Ok(self.heap_byte_start + (cluster as u64 - 2).saturating_mul(self.cluster_size))
    }

    /// Visits contiguous physical byte extents covering `[offset, offset + remaining)`.
    pub fn for_each_extent(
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
            self.reader
                .read_bytes(off + pos as u64, &mut stack_buf[..take])
                .ok()?;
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
                self.reader
                    .read_bytes(base + pos as u64, &mut stack_buf[..take])?;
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
                self.reader
                    .read_bytes(off + pos as u64, &mut stack_buf[..take])?;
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

    /// Reads and sorts all directory entries starting at `first_cluster`.
    pub fn read_dir_clusters(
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
                self.reader
                    .read_bytes(base + pos as u64, &mut stack_buf[..take])?;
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
                    self.reader
                        .read_bytes(off + pos as u64, &mut stack_buf[..take])?;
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

    /// Resolves a volume-relative path to its raw exFAT directory entry (`None` for root).
    pub fn resolve(&self, rel: &str) -> Result<Option<ExfatRawEntry>, &'static str> {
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

    /// Resolves `rel` to `(is_dir, size_bytes)`.
    pub fn stat(&self, rel: &str) -> Result<(bool, u64), &'static str> {
        match self.resolve(rel)? {
            None => Ok((true, 0)),
            Some(e) => Ok((e.is_dir, if e.is_dir { 0 } else { e.size })),
        }
    }

    /// Lists all entries inside volume-relative directory `rel`.
    pub fn list_dir(&self, rel: &str) -> Result<Vec<ExfatEntry>, &'static str> {
        let (entries, _) = match self.resolve(rel)? {
            None => self.read_dir_clusters(self.root_cluster, false, self.cluster_size as usize)?,
            Some(e) if e.is_dir => self.read_dir_clusters(
                e.first_cluster,
                e.no_fat_chain,
                (e.size as usize).min(MAX_DIR_BYTES),
            )?,
            Some(_) => return Err("exFAT path is not a directory"),
        };
        Ok(entries)
    }

    /// Opens a regular file at volume-relative path `rel`.
    pub fn open_file(&self, rel: &str) -> Result<ExfatFileHandle, &'static str> {
        let entry = self.resolve(rel)?.ok_or("exFAT path is a directory")?;
        if entry.is_dir {
            return Err("exFAT path is a directory");
        }
        Ok(ExfatFileHandle::new(
            self.vol_idx,
            entry.size,
            entry.valid_size,
            entry.first_cluster,
            entry.no_fat_chain,
        ))
    }

    /// Reads a byte range from volume-relative file `rel`.
    pub fn read_file_range(
        &self,
        rel: &str,
        offset: u64,
        max_len: usize,
    ) -> Result<(Vec<u8>, u64), &'static str> {
        let f = self.open_file(rel)?;
        if offset >= f.size || max_len == 0 {
            return Ok((Vec::new(), f.size));
        }
        let want = (max_len as u64).min(f.size - offset) as usize;
        let mut buf = vec![0u8; want];
        let got = f.read_at_on(self, offset, &mut buf)?;
        buf.truncate(got);
        Ok((buf, f.size))
    }
}

/// Formats a bounded text slice window for exFAT and ISO 9660 text reads.
pub fn format_text_slice(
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
