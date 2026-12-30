//! Pure-safe `#![no_std]` FAT32 reader & crash-safe copy-on-write writer over [`AsyncBlockIo`].
//!
//! Supports VFAT Long File Names (LFN), backup-first `.BAK` safe writes, atomic directory entry
//! commits, readback verification, and recovery of hidden entries after power loss.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;

use cranos_runtime::capture_storage::{is_strict_83, make_unique_short_name};
use cranos_runtime::fs_hotpath::{
    Fat32ClusterRunIter, Fat32DirSearch, Fat32LfnAccum, Fat32RawEntry, fat32_find_entry_in_cluster,
    fat32_format_short_name, fat32_short_name_eq_ignore_ascii_case,
};
use cranos_runtime::kernel_core_npt_fat32_hotpath::{
    fat32_build_lfn_entries_into, fat32_collect_free_in_page, fat32_count_free_in_page,
    fat32_delete_entries, fat32_is_valid_dir_entry, fat32_lfn_checksum, fat32_used_entries,
    write_fat32_backup_note_into,
};
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    Fat32ClusterChainBuf, fat32_scan_buf_len,
};
use cranos_runtime::kernel_pass3_vfs_npt_fs_hotpath::Fat32ShortNameBuf;
use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::{
    fat32_cluster_disk_byte, parse_fat32_bpb,
};

use crate::block::{AsyncBlockIo, BlockReader};

type Result<T> = core::result::Result<T, &'static str>;

/// Minimum FAT32 end-of-cluster-chain marker value.
pub const FAT32_EOC: u32 = 0x0FFF_FFF8;
const FAT32_EOF_WRITE: u32 = 0x0FFF_FFFF;
/// Low 28-bit cluster number mask in a 32-bit FAT entry.
pub const FAT32_MASK: u32 = 0x0FFF_FFFF;
const DAMAGED: &str = "the folder on the EFI partition has unknown bytes after its end";
/// Error returned when a path does not exist on the FAT32 volume.
pub const NOT_FOUND: &str = "path not found on ESP FAT32";
/// Error returned when creating a file that already exists.
pub const EXISTS: &str = "a file with this name exists";
const MAX_FOLDER_CLUSTERS: usize = 64;
const DELETED: u8 = 0xE5;
const LONG_NAME: u8 = 0x0F;
/// Maximum byte length allowed for safe `.BAK`-backed small writes.
pub const MAX_SAFE_WRITE_BYTES: usize = 512 * 1024;
const SCAN: usize = 512 * 1024;
const VERIFY: usize = 256 * 1024;

/// Decoded FAT32 BPB geometry and partition metadata.
#[derive(Clone)]
pub struct Fat32Volume {
    /// GPT partition unique GUID (or all zeroes when unpartitioned).
    pub guid: [u8; 16],
    /// Caller-assigned disk index.
    pub disk_idx: usize,
    /// 1-based partition number (`0` when unpartitioned).
    pub part_num: usize,
    /// Bytes per FAT32 cluster.
    pub cluster_bytes: usize,
    /// Byte offset where FAT copy 0 begins on disk.
    pub fat_byte_start: u64,
    /// Byte length of one FAT copy.
    pub fat_bytes: u64,
    /// Number of redundant FAT copies (`1` or `2`).
    pub num_fats: u8,
    /// Byte offset where cluster 2 begins on disk.
    pub data_byte_start: u64,
    /// First cluster of the root directory.
    pub root_cluster: u32,
    /// Total addressable data clusters.
    pub total_clusters: u32,
    /// Trimmed 11-byte BPB volume label.
    pub label: String,
}

/// Decoded FAT32 directory entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FatDirEntry {
    /// Decoded VFAT LFN or 8.3 short filename.
    pub name: String,
    /// `true` when this entry is a subdirectory.
    pub is_dir: bool,
    /// First cluster of the file or subdirectory (`0` when empty).
    pub first_cluster: u32,
    /// Logical byte size (`0` for directories).
    pub size: u32,
    /// Disk byte offset of the 32-byte short directory entry.
    pub entry_disk_byte: u64,
}

struct ClusterBuf {
    stack: [u8; 4096],
    heap: Vec<u8>,
    len: usize,
}

impl ClusterBuf {
    fn new(len: usize) -> Self {
        if len <= 4096 {
            Self {
                stack: [0u8; 4096],
                heap: Vec::new(),
                len,
            }
        } else {
            Self {
                stack: [0u8; 4096],
                heap: vec![0u8; len],
                len,
            }
        }
    }

    fn as_slice(&self) -> &[u8] {
        if self.heap.is_empty() {
            &self.stack[..self.len]
        } else {
            &self.heap
        }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.heap.is_empty() {
            &mut self.stack[..self.len]
        } else {
            &mut self.heap
        }
    }
}

struct Place {
    entries: [[u8; 32]; 21],
    entry_count: usize,
    cluster: u32,
    bytes: ClusterBuf,
    start: Option<usize>,
    changed: bool,
}

#[inline]
fn le16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

/// Decodes a little-endian `u32` at byte offset `off` inside `b`.
#[inline]
pub fn le32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// Splits a volume-relative path into `(parent_dir, file_name)`, rejecting empty, `.`, and `..`.
pub fn split_name(rel: &str) -> Result<(&str, &str)> {
    let trimmed = rel.trim().trim_matches('/');
    let (folder, name) = trimmed.rsplit_once('/').unwrap_or(("", trimmed));
    if matches!(name, "" | "." | "..") {
        return Err("invalid file name for a FAT32 volume");
    }
    Ok((folder, name))
}

/// Returns the deterministic `.BAK` backup filename for `file_name`.
pub fn make_backup_name(file_name: &str) -> String {
    cranos_runtime::wifi::storage::backup_file_name(file_name)
}

/// Probes and parses a FAT32 BPB starting at `part_byte_start` on `reader`.
pub fn try_mount_fat32(
    reader: &impl BlockReader,
    disk_idx: usize,
    part_num: usize,
    part_byte_start: u64,
    guid: [u8; 16],
) -> Option<Fat32Volume> {
    let mut bpb = [0u8; 512];
    reader.read_bytes(part_byte_start, &mut bpb).ok()?;
    let info = parse_fat32_bpb(&bpb, part_byte_start)?;
    let label = core::str::from_utf8(&bpb[71..82]).unwrap_or("").trim();
    Some(Fat32Volume {
        guid,
        disk_idx,
        part_num,
        cluster_bytes: info.cluster_bytes,
        fat_byte_start: info.fat_byte_start,
        fat_bytes: info.fat_bytes,
        num_fats: info.num_fats,
        data_byte_start: info.data_byte_start,
        root_cluster: info.root_cluster,
        total_clusters: info.total_clusters,
        label: String::from(label),
    })
}

async fn commit<I: AsyncBlockIo>(
    io: &mut I,
    places: impl IntoIterator<Item = u64>,
    bytes: &[u8],
) -> Result<()> {
    if io.needs_flush() {
        io.flush().await?;
    }
    for place in places {
        io.write(place, bytes).await?;
    }
    io.flush().await
}

fn used_entries(cluster: &[u8]) -> usize {
    fat32_used_entries(cluster)
}

fn delete_entries(entries: &mut [u8]) {
    fat32_delete_entries(entries);
}

fn is_entry(entry: &[u8]) -> bool {
    entry
        .try_into()
        .is_ok_and(|slot: &[u8; 32]| fat32_is_valid_dir_entry(slot))
}

fn format_short_name(raw: &[u8]) -> String {
    fat32_format_short_name(raw)
}

fn lfn_checksum(short11: &[u8; 11]) -> u8 {
    fat32_lfn_checksum(short11)
}

impl Fat32Volume {
    /// Returns the total addressable data capacity of this volume in bytes.
    pub fn total_bytes(&self) -> u64 {
        (self.total_clusters as u64).saturating_mul(self.cluster_bytes as u64)
    }

    /// Maps a 2-based FAT32 cluster number to its byte offset on disk.
    pub fn cluster_disk_byte(&self, cluster: u32) -> Result<u64> {
        fat32_cluster_disk_byte(
            self.data_byte_start,
            self.cluster_bytes,
            self.total_clusters,
            cluster,
        )
        .ok_or("FAT32 cluster out of range")
    }

    async fn link<I: AsyncBlockIo>(&self, io: &mut I, last: u32, next: u32) -> Result<()> {
        if last < 2 || last >= self.total_clusters + 2 {
            return Err("FAT32 cluster out of range");
        }
        let at = self.fat_byte_start + last as u64 * 4;
        let mut cur = [0u8; 4];
        io.read(at, &mut cur).await?;
        let merged = (u32::from_le_bytes(cur) & !FAT32_MASK) | (next & FAT32_MASK);
        let copies = (0..self.num_fats).map(|f| at + f as u64 * self.fat_bytes);
        commit(io, copies, &merged.to_le_bytes()).await
    }

    /// Counts free cluster bytes across the entire FAT table.
    pub async fn free_bytes<I: AsyncBlockIo>(&self, io: &mut I) -> Result<u64> {
        let mut free = 0u64;
        let buf_len = fat32_scan_buf_len(self.total_clusters, SCAN);
        let mut page = ClusterBuf::new(buf_len);
        let page_slice = page.as_mut_slice();
        let max = self.total_clusters + 2;
        for base in (0..max).step_by(SCAN / 4) {
            let off = self.fat_byte_start + base as u64 * 4;
            let entries = (max as usize - base as usize).min(SCAN / 4);
            io.read(off, &mut page_slice[..entries * 4]).await?;
            free += fat32_count_free_in_page(base, page_slice, entries);
        }
        Ok(free.saturating_mul(self.cluster_bytes as u64))
    }

    async fn existing_short_names_in_chain<I: AsyncBlockIo>(
        &self,
        io: &mut I,
        chain: &[u32],
    ) -> Result<Fat32ShortNameBuf<64>> {
        let mut out = Fat32ShortNameBuf::<64>::new();
        let mut cbuf = ClusterBuf::new(self.cluster_bytes);
        for &cl in chain {
            let base = self.cluster_disk_byte(cl)?;
            io.read(base, cbuf.as_mut_slice()).await?;
            let (slots, _) = cbuf.as_slice().as_chunks::<32>();
            for d in slots {
                if d[0] == 0x00 {
                    return Ok(out);
                }
                if d[0] != DELETED && d[11] != LONG_NAME && (d[11] & 0x08) == 0 {
                    let mut raw = [0u8; 11];
                    raw.copy_from_slice(&d[0..11]);
                    out.push(raw);
                }
            }
        }
        Ok(out)
    }

    async fn existing_short_names<I: AsyncBlockIo>(
        &self,
        io: &mut I,
        dir_cluster: u32,
    ) -> Result<Fat32ShortNameBuf<64>> {
        let chain = self
            .cluster_chain(io, dir_cluster, MAX_FOLDER_CLUSTERS)
            .await?;
        self.existing_short_names_in_chain(io, &chain).await
    }

    async fn free_clusters<I: AsyncBlockIo>(&self, io: &mut I, count: usize) -> Result<Vec<u32>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut chain = Vec::with_capacity(count);
        let buf_len = fat32_scan_buf_len(self.total_clusters, SCAN);
        let mut page = ClusterBuf::new(buf_len);
        let page_slice = page.as_mut_slice();
        let max = self.total_clusters + 2;
        for base in (0..max).step_by(SCAN / 4) {
            let off = self.fat_byte_start + base as u64 * 4;
            let entries = (max as usize - base as usize).min(SCAN / 4);
            io.read(off, &mut page_slice[..entries * 4]).await?;
            if fat32_collect_free_in_page(base, page_slice, entries, count, &mut chain) {
                return Ok(chain);
            }
        }
        Err("ESP FAT32 volume out of free clusters")
    }

    async fn set_chain<I: AsyncBlockIo>(
        &self,
        io: &mut I,
        chain: &[u32],
        allocate: bool,
    ) -> Result<()> {
        let mut page = [0u8; 4096];
        let mut i = 0;
        while i < chain.len() {
            let base = chain[i] / 1024 * 1024;
            let off = self.fat_byte_start + base as u64 * 4;
            let len = (self.total_clusters + 2 - base).min(1024) as usize * 4;
            io.read(off, &mut page[..len]).await?;
            while i < chain.len() && chain[i] / 1024 == base / 1024 {
                let pos = (chain[i] - base) as usize * 4;
                let old = le32(&page, pos);
                let value = if allocate {
                    if old & FAT32_MASK != 0 {
                        return Err("ESP allocation changed");
                    }
                    chain.get(i + 1).copied().unwrap_or(FAT32_EOF_WRITE)
                } else {
                    0
                };
                page[pos..pos + 4].copy_from_slice(&((old & !FAT32_MASK) | value).to_le_bytes());
                i += 1;
            }
            for f in 0..self.num_fats {
                io.write(off + f as u64 * self.fat_bytes, &page[..len])
                    .await?;
            }
        }
        Ok(())
    }

    async fn free_chain<I: AsyncBlockIo>(
        &self,
        io: &mut I,
        start_cluster: u32,
        size: u32,
    ) -> Result<()> {
        let n = (size as usize).div_ceil(self.cluster_bytes);
        let chain = self.cluster_chain(io, start_cluster, n).await?;
        self.set_chain(io, &chain, false).await
    }

    async fn next_cluster<I: AsyncBlockIo>(&self, io: &mut I, cluster: u32) -> Result<u32> {
        if cluster < 2 || cluster >= self.total_clusters + 2 {
            return Err("FAT32 cluster out of range");
        }
        let mut raw = [0u8; 4];
        io.read(self.fat_byte_start + u64::from(cluster) * 4, &mut raw)
            .await?;
        Ok(u32::from_le_bytes(raw) & FAT32_MASK)
    }

    async fn cluster_chain<I: AsyncBlockIo>(
        &self,
        io: &mut I,
        start: u32,
        max_clusters: usize,
    ) -> Result<Fat32ClusterChainBuf<64>> {
        let mut chain = Fat32ClusterChainBuf::<64>::new();
        let mut cur = start;
        let mut page = [0u8; 4096];
        let mut cached = None;
        while (2..FAT32_EOC).contains(&cur) && chain.len() < max_clusters {
            if cur >= self.total_clusters + 2 {
                return Err("FAT32 cluster out of range");
            }
            let base = cur / 1024 * 1024;
            if cached != Some(base) {
                let off = self.fat_byte_start + base as u64 * 4;
                let len = (self.total_clusters + 2 - base).min(1024) as usize * 4;
                io.read(off, &mut page[..len]).await?;
                cached = Some(base);
            }
            chain.push(cur);
            cur = le32(&page, (cur - base) as usize * 4) & FAT32_MASK;
        }
        Ok(chain)
    }

    async fn find_entry_in_dir<I: AsyncBlockIo>(
        &self,
        io: &mut I,
        dir_cluster: u32,
        target: &str,
    ) -> Result<Option<Fat32RawEntry>> {
        let mut cur = dir_cluster;
        let mut fat_sec = [0u8; 512];
        let mut cached_fat = None;
        let mut cbuf = ClusterBuf::new(self.cluster_bytes);
        let mut lfn = Fat32LfnAccum::new();

        for _ in 0..MAX_FOLDER_CLUSTERS {
            if !(2..FAT32_EOC).contains(&cur) {
                break;
            }
            if cur >= self.total_clusters + 2 {
                return Err("FAT32 cluster out of range");
            }
            let base = self.cluster_disk_byte(cur)?;
            io.read(base, cbuf.as_mut_slice()).await?;
            match fat32_find_entry_in_cluster(base, cbuf.as_slice(), &mut lfn, target) {
                Fat32DirSearch::Found(entry) => return Ok(Some(entry)),
                Fat32DirSearch::EndOfDir => return Ok(None),
                Fat32DirSearch::Continue => {}
            }
            let fat_base = cur / 128 * 128;
            if cached_fat != Some(fat_base) {
                let off = self.fat_byte_start + u64::from(fat_base) * 4;
                let len = (self.total_clusters + 2 - fat_base).min(128) as usize * 4;
                io.read(off, &mut fat_sec[..len]).await?;
                cached_fat = Some(fat_base);
            }
            cur = le32(&fat_sec, (cur - fat_base) as usize * 4) & FAT32_MASK;
        }
        Ok(None)
    }

    async fn visit_dir_cluster<I: AsyncBlockIo>(
        &self,
        io: &mut I,
        dir_cluster: u32,
        mut emit: impl FnMut(FatDirEntry),
    ) -> Result<()> {
        let chain = self
            .cluster_chain(io, dir_cluster, MAX_FOLDER_CLUSTERS)
            .await?;
        let mut lfn = Fat32LfnAccum::new();
        let mut cbuf = ClusterBuf::new(self.cluster_bytes);

        for &cl in &chain {
            let base = self.cluster_disk_byte(cl)?;
            io.read(base, cbuf.as_mut_slice()).await?;
            if Self::decode_directory_fast_with(base, cbuf.as_slice(), &mut lfn, &mut emit) {
                break;
            }
        }
        Ok(())
    }

    async fn list_dir_cluster<I: AsyncBlockIo>(
        &self,
        io: &mut I,
        dir_cluster: u32,
    ) -> Result<Vec<FatDirEntry>> {
        let mut entries = Vec::with_capacity(16);
        self.visit_dir_cluster(io, dir_cluster, |e| entries.push(e))
            .await?;
        Ok(entries)
    }

    /// Lists `(name, is_dir, size)` tuples for directory cluster `dir_cluster`.
    pub async fn list_dir_tuples<I: AsyncBlockIo>(
        &self,
        io: &mut I,
        dir_cluster: u32,
    ) -> Result<Vec<(String, bool, u32)>> {
        let mut items = Vec::with_capacity(16);
        self.visit_dir_cluster(io, dir_cluster, |e| items.push((e.name, e.is_dir, e.size)))
            .await?;
        Ok(items)
    }

    fn decode_directory_fast(
        base: u64,
        cbuf: &[u8],
        entries: &mut Vec<FatDirEntry>,
        lfn: &mut Fat32LfnAccum,
    ) -> bool {
        Self::decode_directory_fast_with(base, cbuf, lfn, |e| entries.push(e))
    }

    fn decode_directory_fast_with(
        base: u64,
        cbuf: &[u8],
        lfn: &mut Fat32LfnAccum,
        mut emit: impl FnMut(FatDirEntry),
    ) -> bool {
        let (slots, _) = cbuf.as_chunks::<32>();
        for (idx, d) in slots.iter().enumerate() {
            if d[0] == 0x00 {
                return true;
            }
            if d[0] == DELETED {
                lfn.clear();
                continue;
            }
            let attr = d[11];
            if attr == LONG_NAME {
                lfn.push_entry(d);
                continue;
            }
            if (attr & 0x08) != 0 {
                lfn.clear();
                continue;
            }
            let name = if !lfn.is_empty() {
                let s = lfn.decode_string();
                lfn.clear();
                s
            } else {
                fat32_format_short_name(&d[0..11])
            };
            if name != "." && name != ".." {
                let hi = le16(d, 20) as u32;
                let lo = le16(d, 26) as u32;
                let first_cluster = (hi << 16) | lo;
                let size = le32(d, 28);
                emit(FatDirEntry {
                    name,
                    is_dir: (attr & 0x10) != 0,
                    first_cluster,
                    size,
                    entry_disk_byte: base + (idx * 32) as u64,
                });
            }
        }
        false
    }

    /// Decodes one directory cluster into `entries` using caller-owned LFN accumulation state.
    pub fn decode_directory(
        base: u64,
        cbuf: &[u8],
        entries: &mut Vec<FatDirEntry>,
        lfn_parts: &mut Vec<(u8, String)>,
    ) -> bool {
        let (slots, _) = cbuf.as_chunks::<32>();
        for (idx, d) in slots.iter().enumerate() {
            if d[0] == 0x00 {
                return true;
            }
            if d[0] == DELETED {
                lfn_parts.clear();
                continue;
            }
            let attr = d[11];
            if attr == LONG_NAME {
                if d[0] & 0x40 != 0 {
                    lfn_parts.clear();
                }
                let seq = d[0] & 0x3F;
                let mut seg = String::with_capacity(13);
                const OFFS: [usize; 13] = [1, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30];
                for &o in &OFFS {
                    let ch = le16(d, o);
                    if ch == 0x0000 || ch == 0xFFFF {
                        break;
                    }
                    if let Some(c) = char::from_u32(ch as u32) {
                        seg.push(c);
                    }
                }
                lfn_parts.push((seq, seg));
                continue;
            }
            if (attr & 0x08) != 0 {
                lfn_parts.clear();
                continue;
            }
            let name = if lfn_parts.len() == 1 {
                lfn_parts.pop().map_or_else(String::new, |(_, s)| s)
            } else if !lfn_parts.is_empty() {
                lfn_parts.sort_by_key(|p| p.0);
                let total_len: usize = lfn_parts.iter().map(|(_, s)| s.len()).sum();
                let mut full = String::with_capacity(total_len);
                for (_, s) in lfn_parts.drain(..) {
                    full.push_str(&s);
                }
                full
            } else {
                format_short_name(&d[0..11])
            };
            if name != "." && name != ".." {
                let hi = le16(d, 20) as u32;
                let lo = le16(d, 26) as u32;
                let first_cluster = (hi << 16) | lo;
                let size = le32(d, 28);
                entries.push(FatDirEntry {
                    name,
                    is_dir: (attr & 0x10) != 0,
                    first_cluster,
                    size,
                    entry_disk_byte: base + (idx * 32) as u64,
                });
            }
        }
        false
    }

    /// Resolves volume-relative `raw_path` to its raw FAT32 directory entry (`None` for root).
    pub async fn resolve_path<I: AsyncBlockIo>(
        &self,
        io: &mut I,
        raw_path: &str,
    ) -> Result<Option<Fat32RawEntry>> {
        let trimmed = raw_path.trim().trim_matches('/');
        if trimmed.is_empty() {
            return Ok(None);
        }
        let mut cur_cluster = self.root_cluster;
        let mut rest = trimmed;
        while !rest.is_empty() {
            let (part, next) = match rest.split_once('/') {
                Some((p, n)) => (p, n.trim_start_matches('/')),
                None => (rest, ""),
            };
            rest = next;
            if part.is_empty() {
                continue;
            }
            let found = self
                .find_entry_in_dir(io, cur_cluster, part)
                .await?
                .ok_or(NOT_FOUND)?;
            if rest.is_empty() {
                return Ok(Some(found));
            }
            if !found.is_dir {
                return Err("parent component is not a directory");
            }
            cur_cluster = if found.first_cluster >= 2 {
                found.first_cluster
            } else {
                self.root_cluster
            };
        }
        Ok(None)
    }

    /// Reads up to `max_bytes` from a resolved file `entry`.
    pub async fn read_entry_bytes<I: AsyncBlockIo>(
        &self,
        io: &mut I,
        entry: &Fat32RawEntry,
        max_bytes: usize,
    ) -> Result<Vec<u8>> {
        if entry.is_dir {
            return Err("cannot read directory as file");
        }
        let want = (entry.size as usize).min(max_bytes);
        if want == 0 || entry.first_cluster < 2 {
            return Ok(Vec::new());
        }
        let chain = self
            .cluster_chain(io, entry.first_cluster, want.div_ceil(self.cluster_bytes))
            .await?;
        let mut out = vec![0; want.min(chain.len() * self.cluster_bytes)];
        let mut start = 0;
        for run in Fat32ClusterRunIter::new(&chain) {
            let end = (start + run.count * self.cluster_bytes).min(out.len());
            io.read(
                self.cluster_disk_byte(run.start_cluster)?,
                &mut out[start..end],
            )
            .await?;
            start = end;
        }
        Ok(out)
    }

    async fn write_chain_data<I: AsyncBlockIo>(&self, io: &mut I, data: &[u8]) -> Result<u32> {
        if data.is_empty() {
            return Ok(0);
        }
        let chain = self
            .free_clusters(io, data.len().div_ceil(self.cluster_bytes))
            .await?;
        let mut start = 0;
        for run in Fat32ClusterRunIter::new(&chain) {
            let end = (start + run.count * self.cluster_bytes).min(data.len());
            let base = self.cluster_disk_byte(run.start_cluster)?;
            let full = (end - start) / self.cluster_bytes * self.cluster_bytes;
            if full > 0 {
                io.write(base, &data[start..start + full]).await?;
                start += full;
            }
            if start < end {
                let mut tail = ClusterBuf::new(self.cluster_bytes);
                tail.as_mut_slice()[..end - start].copy_from_slice(&data[start..end]);
                io.write(base + full as u64, tail.as_slice()).await?;
                start = end;
            }
        }
        self.set_chain(io, &chain, true).await?;
        Ok(chain[0])
    }

    async fn find_place<I: AsyncBlockIo>(
        &self,
        io: &mut I,
        folder: u32,
        name: &str,
    ) -> Result<Place> {
        if name.encode_utf16().count() > 255 {
            return Err("the file name has more than 255 characters");
        }
        let chain = self.cluster_chain(io, folder, MAX_FOLDER_CLUSTERS).await?;
        let existing_shorts = self.existing_short_names_in_chain(io, &chain).await?;
        let short11 = make_unique_short_name(name, existing_shorts.as_slice());
        let need_lfn = !is_strict_83(name)
            || existing_shorts.contains(&short11)
            || !fat32_short_name_eq_ignore_ascii_case(&short11, name);
        let mut entries = [[0u8; 32]; 21];
        let mut entry_count = if need_lfn {
            let mut lfn_buf = [[0u8; 32]; 20];
            let n = fat32_build_lfn_entries_into(name, &short11, &mut lfn_buf);
            entries[..n].copy_from_slice(&lfn_buf[..n]);
            n
        } else {
            0
        };
        entries[entry_count][0..11].copy_from_slice(&short11);
        entry_count += 1;

        let mut bytes = ClusterBuf::new(self.cluster_bytes);
        let slots = self.cluster_bytes / 32;
        let mut changed = false;
        for (i, &cluster) in chain.iter().enumerate() {
            let raw = bytes.as_mut_slice();
            io.read(self.cluster_disk_byte(cluster)?, raw).await?;
            let used = used_entries(raw);
            raw[used * 32..].fill(0);
            let mut free = 0;
            for slot in 0..slots {
                free = if matches!(raw[slot * 32], 0x00 | DELETED) {
                    free + 1
                } else {
                    0
                };
                if free == entry_count {
                    if used < slots && slot + 1 == slots && i + 1 < chain.len() {
                        return Err(DAMAGED);
                    }
                    return Ok(Place {
                        entries,
                        entry_count,
                        cluster,
                        bytes,
                        start: Some(slot + 1 - free),
                        changed: true,
                    });
                }
            }
            changed = used < slots;
            if changed && i + 1 < chain.len() {
                return Err(DAMAGED);
            }
            delete_entries(&mut raw[used * 32..]);
        }
        if chain.len() + entry_count.div_ceil(slots) > MAX_FOLDER_CLUSTERS {
            return Err("the folder on the EFI partition is full");
        }
        let cluster = *chain.last().ok_or("FAT32 directory without a cluster")?;
        Ok(Place {
            entries,
            entry_count,
            cluster,
            bytes,
            start: None,
            changed,
        })
    }

    async fn add_entry<I: AsyncBlockIo>(
        &self,
        io: &mut I,
        place: Place,
        attr: u8,
        first_cluster: u32,
        size: u32,
    ) -> Result<()> {
        let Place {
            mut entries,
            entry_count,
            cluster,
            mut bytes,
            start,
            changed,
        } = place;
        if entry_count == 0 || entry_count > entries.len() {
            return Err("FAT32 name without an entry");
        }
        let short_ent = &mut entries[entry_count - 1];
        short_ent[11] = attr;
        short_ent[20..22].copy_from_slice(&((first_cluster >> 16) as u16).to_le_bytes());
        short_ent[26..28].copy_from_slice(&((first_cluster & 0xFFFF) as u16).to_le_bytes());
        short_ent[28..32].copy_from_slice(&size.to_le_bytes());
        let entry_bytes_len = entry_count * 32;
        if let Some(start) = start {
            let dst = &mut bytes.as_mut_slice()[start * 32..start * 32 + entry_bytes_len];
            for (slot_dst, slot_src) in dst
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(&entries[..entry_count])
            {
                *slot_dst = *slot_src;
            }
        } else {
            let padded = entry_bytes_len.next_multiple_of(self.cluster_bytes);
            let mut flat = ClusterBuf::new(padded);
            for (slot_dst, slot_src) in flat.as_mut_slice()[..entry_bytes_len]
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(&entries[..entry_count])
            {
                *slot_dst = *slot_src;
            }
            let new = self.free_clusters(io, padded / self.cluster_bytes).await?;
            let mut off = 0usize;
            for run in Fat32ClusterRunIter::new(&new) {
                let run_bytes = run.count * self.cluster_bytes;
                let base = self.cluster_disk_byte(run.start_cluster)?;
                self.cluster_disk_byte(run.start_cluster + run.count as u32 - 1)?;
                io.write(base, &flat.as_slice()[off..off + run_bytes])
                    .await?;
                off += run_bytes;
            }
            self.set_chain(io, &new, true).await?;
            self.link(io, cluster, new[0]).await?;
        }
        if changed {
            commit(io, [self.cluster_disk_byte(cluster)?], bytes.as_slice()).await?;
        }
        Ok(())
    }

    async fn find_entry_in_open_folder<I: AsyncBlockIo>(
        &self,
        io: &mut I,
        folder: u32,
        name: &str,
    ) -> Result<Option<Fat32RawEntry>> {
        self.show_hidden_files(io, folder).await?;
        self.find_entry_in_dir(io, folder, name).await
    }

    async fn show_hidden_files<I: AsyncBlockIo>(&self, io: &mut I, folder: u32) -> Result<()> {
        if self.next_cluster(io, folder).await? >= FAT32_EOC {
            return Ok(());
        }
        let chain = self.cluster_chain(io, folder, MAX_FOLDER_CLUSTERS).await?;
        let mut cbuf = ClusterBuf::new(self.cluster_bytes);
        for (i, &cluster) in chain.iter().enumerate() {
            io.read(self.cluster_disk_byte(cluster)?, cbuf.as_mut_slice())
                .await?;
            let end = used_entries(cbuf.as_slice()) * 32;
            if end == cbuf.as_slice().len() {
                continue;
            }
            let chain = &chain[i..];
            if chain.len() == 1 {
                return Ok(());
            }
            let mut old = vec![0u8; chain.len() * self.cluster_bytes];
            old[..self.cluster_bytes].copy_from_slice(cbuf.as_slice());
            let mut off = self.cluster_bytes;
            for run in Fat32ClusterRunIter::new(&chain[1..]) {
                let bytes = run.count * self.cluster_bytes;
                let base = self.cluster_disk_byte(run.start_cluster)?;
                self.cluster_disk_byte(run.start_cluster + run.count as u32 - 1)?;
                io.read(base, &mut old[off..off + bytes]).await?;
                off += bytes;
            }
            let mut new = old.clone();
            let Some(copies) = self
                .repair_hidden_entries(io, folder, &mut new, end)
                .await?
            else {
                return Ok(());
            };
            let parts = new
                .chunks(self.cluster_bytes)
                .zip(old.chunks(self.cluster_bytes));
            for (cluster, (new, old)) in chain.iter().zip(parts).skip(1) {
                if new != old {
                    io.write(self.cluster_disk_byte(*cluster)?, new).await?;
                }
            }
            commit(
                io,
                [self.cluster_disk_byte(cluster)?],
                &new[..self.cluster_bytes],
            )
            .await?;
            for (first_cluster, size) in copies {
                self.free_chain(io, first_cluster, size).await?;
            }
            return Ok(());
        }
        Ok(())
    }

    async fn repair_hidden_entries<I: AsyncBlockIo>(
        &self,
        io: &mut I,
        folder: u32,
        data: &mut [u8],
        end: usize,
    ) -> Result<Option<Vec<(u32, u32)>>> {
        let last = data
            .chunks(32)
            .rposition(|entry| !matches!(entry[0], 0x00 | DELETED));
        let Some(last) = last.filter(|last| last * 32 >= self.cluster_bytes) else {
            return Ok(None);
        };
        let data = &mut data[end..(last + 1) * 32];
        for entry in data.chunks_mut(32).filter(|entry| entry[0] == 0) {
            entry[0] = DELETED;
        }
        let mut files = Vec::new();
        Self::decode_directory_fast(0, data, &mut files, &mut Fat32LfnAccum::new());
        if files.is_empty() || !data.chunks(32).all(is_entry) {
            return Ok(None);
        }
        let visible = self.list_dir_cluster(io, folder).await?;
        let mut shorts = self.existing_short_names(io, folder).await?;
        let mut clusters = Vec::with_capacity(visible.len());
        for file in &visible {
            if file.first_cluster != 0 {
                clusters.push(file.first_cluster);
            }
        }
        let mut copies = Vec::new();
        for (i, file) in files.iter().enumerate() {
            let same = |other: &FatDirEntry| other.name.eq_ignore_ascii_case(&file.name);
            if visible.iter().any(same)
                || !self.has_whole_chain(io, file).await
                || clusters.contains(&file.first_cluster)
            {
                return Ok(None);
            }
            if file.first_cluster != 0 {
                clusters.push(file.first_cluster);
            }
            let at = file.entry_disk_byte as usize;
            let parts = data[..at]
                .rchunks(32)
                .take_while(|entry| entry[0] != DELETED && entry[11] == LONG_NAME);
            let start = at - parts.count() * 32;
            if files[i + 1..].iter().any(same) {
                if !file.is_dir {
                    copies.push((file.first_cluster, file.size));
                } else if self.has_files(io, file.first_cluster, 8).await? {
                    return Ok(None);
                }
                delete_entries(&mut data[start..at + 32]);
                continue;
            }
            let mut short11 = [0u8; 11];
            short11.copy_from_slice(&data[at..at + 11]);
            if shorts.contains(&short11) {
                if start == at {
                    return Ok(None);
                }
                short11 = make_unique_short_name(&file.name, shorts.as_slice());
                data[at..at + 11].copy_from_slice(&short11);
                for part in data[start..at].chunks_mut(32) {
                    part[13] = lfn_checksum(&short11);
                }
            }
            shorts.push(short11);
        }
        Ok(Some(copies))
    }

    fn has_files<'a, I: AsyncBlockIo>(
        &'a self,
        io: &'a mut I,
        folder: u32,
        levels: usize,
    ) -> Pin<Box<dyn Future<Output = Result<bool>> + Send + 'a>> {
        Box::pin(async move {
            for entry in self.list_dir_cluster(io, folder).await? {
                if !entry.is_dir
                    || levels == 0
                    || self.has_files(io, entry.first_cluster, levels - 1).await?
                {
                    return Ok(true);
                }
            }
            Ok(false)
        })
    }

    async fn has_whole_chain<I: AsyncBlockIo>(&self, io: &mut I, file: &FatDirEntry) -> bool {
        let len = (file.size as usize).div_ceil(self.cluster_bytes);
        let limit = if file.is_dir {
            MAX_FOLDER_CLUSTERS
        } else {
            len + 1
        };
        let Ok(chain) = self.cluster_chain(io, file.first_cluster, limit).await else {
            return false;
        };
        let mut next = [0u8; 4];
        let ends = match chain.last() {
            Some(last) => {
                let at = self.fat_byte_start + *last as u64 * 4;
                io.read(at, &mut next).await.is_ok()
                    && u32::from_le_bytes(next) & FAT32_MASK >= FAT32_EOC
            }
            None => file.first_cluster == 0,
        };
        ends && if file.is_dir {
            file.size == 0 && !chain.is_empty()
        } else {
            chain.len() == len
        }
    }

    /// Ensures `dir_name` exists as a subdirectory of `parent_cluster`, creating it if missing.
    pub async fn ensure_subdir<I: AsyncBlockIo>(
        &self,
        io: &mut I,
        parent_cluster: u32,
        dir_name: &str,
    ) -> Result<u32> {
        let mut existing = self.find_entry_in_dir(io, parent_cluster, dir_name).await?;
        if existing.is_none() {
            existing = self
                .find_entry_in_open_folder(io, parent_cluster, dir_name)
                .await?;
        }
        if let Some(existing) = existing {
            if !existing.is_dir {
                return Err("path component is not a directory");
            }
            return Ok(if existing.first_cluster >= 2 {
                existing.first_cluster
            } else {
                self.root_cluster
            });
        }
        let place = self.find_place(io, parent_cluster, dir_name).await?;
        let new_cl = self.free_clusters(io, 1).await?[0];
        let mut cbuf = ClusterBuf::new(self.cluster_bytes);
        let bytes = cbuf.as_mut_slice();
        bytes[0..11].copy_from_slice(b".          ");
        bytes[11] = 0x10;
        bytes[20..22].copy_from_slice(&((new_cl >> 16) as u16).to_le_bytes());
        bytes[26..28].copy_from_slice(&((new_cl & 0xFFFF) as u16).to_le_bytes());
        let dotdot_cl = if parent_cluster == self.root_cluster {
            0
        } else {
            parent_cluster
        };
        bytes[32..43].copy_from_slice(b"..         ");
        bytes[43] = 0x10;
        bytes[52..54].copy_from_slice(&((dotdot_cl >> 16) as u16).to_le_bytes());
        bytes[58..60].copy_from_slice(&((dotdot_cl & 0xFFFF) as u16).to_le_bytes());
        io.write(self.cluster_disk_byte(new_cl)?, cbuf.as_slice())
            .await?;
        self.set_chain(io, &[new_cl], true).await?;
        self.add_entry(io, place, 0x10, new_cl, 0).await?;
        Ok(new_cl)
    }

    /// Creates or atomically overwrites `file_name` inside `dir_cluster` using CoW allocation.
    pub async fn update_or_create_in_dir<I: AsyncBlockIo>(
        &self,
        io: &mut I,
        dir_cluster: u32,
        file_name: &str,
        data: &[u8],
    ) -> Result<()> {
        if let Some(existing) = self
            .find_entry_in_open_folder(io, dir_cluster, file_name)
            .await?
        {
            if existing.is_dir {
                return Err("target path is a directory");
            }
            let new_first = self.write_chain_data(io, data).await?;
            let mut raw = [0u8; 32];
            io.read(existing.entry_disk_byte, &mut raw).await?;
            raw[20..22].copy_from_slice(&((new_first >> 16) as u16).to_le_bytes());
            raw[26..28].copy_from_slice(&((new_first & 0xFFFF) as u16).to_le_bytes());
            raw[28..32].copy_from_slice(&(data.len() as u32).to_le_bytes());
            commit(io, [existing.entry_disk_byte], &raw).await?;
            if existing.first_cluster >= 2 && existing.first_cluster != new_first {
                let _ = self
                    .free_chain(io, existing.first_cluster, existing.size)
                    .await;
            }
            return Ok(());
        }

        let place = self.find_place(io, dir_cluster, file_name).await?;
        let new_first = self.write_chain_data(io, data).await?;
        self.add_entry(io, place, 0x20, new_first, data.len() as u32)
            .await
    }

    /// Deletes the file at volume-relative path `rel` (along with any preceding LFN slots).
    pub async fn remove_file<I: AsyncBlockIo>(&self, io: &mut I, rel: &str) -> Result<()> {
        let (dir_parts, file_name) = split_name(rel)?;
        let mut dir_cluster = self.root_cluster;
        for part in dir_parts.split('/').filter(|s| !s.is_empty()) {
            let Some(sub) = self.find_entry_in_dir(io, dir_cluster, part).await? else {
                return Ok(());
            };
            if !sub.is_dir {
                return Err("parent component is not a directory");
            }
            dir_cluster = if sub.first_cluster >= 2 {
                sub.first_cluster
            } else {
                self.root_cluster
            };
        }
        let Some(existing) = self
            .find_entry_in_open_folder(io, dir_cluster, file_name)
            .await?
        else {
            return Ok(());
        };
        if existing.is_dir {
            return Err("cannot remove directory");
        }
        let chain = self
            .cluster_chain(io, dir_cluster, MAX_FOLDER_CLUSTERS)
            .await?;
        for cl in chain {
            let base = self.cluster_disk_byte(cl)?;
            let end = base + self.cluster_bytes as u64;
            if existing.entry_disk_byte >= base && existing.entry_disk_byte < end {
                let mut cbuf = ClusterBuf::new(self.cluster_bytes);
                io.read(base, cbuf.as_mut_slice()).await?;
                let bytes = cbuf.as_mut_slice();
                let at = (existing.entry_disk_byte - base) as usize;
                let lfn_count = bytes[..at]
                    .rchunks(32)
                    .take_while(|ent| ent[0] != DELETED && ent[11] == LONG_NAME)
                    .count();
                let start = at - lfn_count * 32;
                delete_entries(&mut bytes[start..at + 32]);
                commit(io, [base], bytes).await?;
                if existing.first_cluster >= 2 {
                    self.free_chain(io, existing.first_cluster, existing.size)
                        .await?;
                }
                return Ok(());
            }
        }
        Err("directory entry cluster not found")
    }

    /// Resolves volume-relative folder `rel` to its starting cluster, returning `missing` if absent.
    pub async fn folder<I: AsyncBlockIo>(
        &self,
        io: &mut I,
        rel: &str,
        missing: &'static str,
    ) -> Result<u32> {
        match self.resolve_path(io, rel).await {
            Ok(Some(entry)) if !entry.is_dir => Err("path is not a directory"),
            Ok(Some(entry)) if entry.first_cluster >= 2 => Ok(entry.first_cluster),
            Ok(_) => Ok(self.root_cluster),
            Err(NOT_FOUND) => Err(missing),
            Err(error) => Err(error),
        }
    }

    /// Reads the entire file at `rel`, failing if it exceeds `limit` or reads short.
    pub async fn read_whole<I: AsyncBlockIo>(
        &self,
        io: &mut I,
        rel: &str,
        limit: usize,
    ) -> Result<Vec<u8>> {
        let entry = self.resolve_path(io, rel).await?.ok_or(NOT_FOUND)?;
        if entry.size as usize > limit {
            return Err("ESP file exceeds size limit");
        }
        let bytes = self.read_entry_bytes(io, &entry, limit).await?;
        if bytes.len() != entry.size as usize {
            return Err("truncated ESP file");
        }
        Ok(bytes)
    }

    /// Reads back `rel` from disk and verifies every byte equals `data`.
    pub async fn verify<I: AsyncBlockIo>(&self, io: &mut I, rel: &str, data: &[u8]) -> Result<()> {
        const WRONG: Result<()> = Err("FAT32 write readback verification mismatch");
        let entry = self.resolve_path(io, rel).await?.ok_or(NOT_FOUND)?;
        if entry.is_dir || entry.size as usize != data.len() {
            return WRONG;
        }
        let chain = self
            .cluster_chain(
                io,
                entry.first_cluster,
                data.len().div_ceil(self.cluster_bytes),
            )
            .await?;
        let mut rest = data;
        let buf_len = VERIFY.max(self.cluster_bytes).min(data.len());
        let mut stack_part = [0u8; 4096];
        let mut heap_part = if buf_len > stack_part.len() {
            vec![0u8; buf_len]
        } else {
            Vec::new()
        };
        let part_buf: &mut [u8] = if buf_len <= stack_part.len() {
            &mut stack_part[..buf_len]
        } else {
            &mut heap_part
        };
        let max_run = (VERIFY / self.cluster_bytes).max(1);
        for run in Fat32ClusterRunIter::with_max_run(&chain, max_run) {
            let (expected, next) = rest.split_at((run.count * self.cluster_bytes).min(rest.len()));
            let part = &mut part_buf[..expected.len()];
            io.read(self.cluster_disk_byte(run.start_cluster)?, part)
                .await?;
            if part != expected {
                return WRONG;
            }
            rest = next;
        }
        if rest.is_empty() { Ok(()) } else { WRONG }
    }

    /// Creates a brand-new file at `rel` (creating missing parent folders) while honoring `free` reserve.
    pub async fn write_new<I: AsyncBlockIo>(
        &self,
        io: &mut I,
        rel: &str,
        data: &[u8],
        free: u64,
    ) -> Result<()> {
        let (folder, name) = split_name(rel)?;
        let needed = (data.len() as u64)
            .saturating_add(self.cluster_bytes as u64 * 4)
            .saturating_add(free);
        if self.free_bytes(io).await? < needed {
            return Err("insufficient free space above safety reserve");
        }
        let mut cluster = self.root_cluster;
        for part in folder.split('/').filter(|part| !part.is_empty()) {
            cluster = self.ensure_subdir(io, cluster, part).await?;
        }
        if self
            .find_entry_in_open_folder(io, cluster, name)
            .await?
            .is_some()
        {
            return Err(EXISTS);
        }
        self.update_or_create_in_dir(io, cluster, name, data)
            .await?;
        self.verify(io, rel, data).await
    }

    /// Replaces `rel` after writing a `.BAK` backup copy of any existing file, then verifies readback.
    pub async fn replace<I: AsyncBlockIo>(
        &self,
        io: &mut I,
        rel: &str,
        data: &[u8],
    ) -> Result<String> {
        let (folder, name) = split_name(rel)?;
        let folder = self
            .folder(io, folder, "parent directory not found on ESP")
            .await?;
        let mut note = String::new();
        if let Some(old) = self.find_entry_in_open_folder(io, folder, name).await? {
            if old.is_dir {
                return Err("cannot overwrite a directory");
            }
            let copy = make_backup_name(name);
            if old.size <= MAX_SAFE_WRITE_BYTES as u32 && !copy.eq_ignore_ascii_case(name) {
                let bytes = self
                    .read_entry_bytes(io, &old, MAX_SAFE_WRITE_BYTES)
                    .await?;
                self.update_or_create_in_dir(io, folder, &copy, &bytes)
                    .await?;
                note.reserve(32 + copy.len());
                write_fat32_backup_note_into(&copy, bytes.len(), &mut note);
            }
        }
        self.replace_only(io, rel, data).await?;
        Ok(note)
    }

    /// Replaces `rel` without creating a `.BAK` backup copy, then verifies readback.
    pub async fn replace_only<I: AsyncBlockIo>(
        &self,
        io: &mut I,
        rel: &str,
        data: &[u8],
    ) -> Result<()> {
        let (folder, name) = split_name(rel)?;
        let folder = self
            .folder(io, folder, "parent directory not found on ESP")
            .await?;
        self.update_or_create_in_dir(io, folder, name, data).await?;
        self.verify(io, rel, data).await
    }
}
