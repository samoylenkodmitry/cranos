//! Bare-metal FAT32 EFI System Partition (ESP) driver with safe backup-first rescue writes.
//!
//! Auto-mounts GPT `EFI System` partitions directly over NVMe so CranOS can inspect boot
//! entries, kernel command lines, and loader configs—and safely repair broken boot files
//! with an automatic `.BAK` backup copy before every write.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::kprintln;
use crate::nvme::{self, OpenDisk};
use core::future::Future;
use core::pin::{Pin, pin};
use core::sync::atomic::{AtomicU64, Ordering};
use core::task::{Context, Poll, Waker};
use cranos_runtime::capture_storage::{WritableVolumeInfo, is_strict_83, make_unique_short_name};
use cranos_runtime::fs_hotpath::{
    MOST_GPT_PARTITIONS,
    Fat32ClusterRunIter, Fat32DirSearch, Fat32LfnAccum, Fat32RawEntry,
    fat32_find_entry_in_cluster, fat32_format_short_name, fat32_short_name_eq_ignore_ascii_case,
};
use cranos_runtime::storage_fs_hotpath::{
    is_preferred_fat32_data_label, write_fat32_full_path_into, write_fat32_summary_line_into,
};

#[path = "fat32/queue.rs"] // The host tests include these files by their paths.
mod queue;
#[path = "fat32/snapshot.rs"]
mod snapshot;
pub(crate) use queue::{
    finish, is_saving, number, poll, remove_later, replace_only_later, replace_verified_later, result, save, save_new,
    settled, take_failure, wait_result, write_after_fault,
};
pub(crate) use snapshot::{Snapshot, read_complete_later};

type Result<T> = core::result::Result<T, &'static str>;

static REVISION: AtomicU64 = AtomicU64::new(0);
/// Counts the start and the end of each write.
static WRITES: AtomicU64 = AtomicU64::new(0);

/// A reader that takes more than one step compares this number before and after. A change can move the
/// data under it.
pub(crate) fn writes() -> u64 {
    WRITES.load(Ordering::Acquire)
}

/// True for a range with data of a volume with a FAT.
pub(crate) fn holds(disk: usize, range: core::ops::Range<u64>) -> bool {
    let volumes = [unsafe { &*(&raw const ESP_VOLUMES) }, unsafe { &*(&raw const DATA_VOLUMES) }];
    volumes.into_iter().flatten().any(|volume| {
        volume.disk_idx == disk
            && volume.fat_byte_start < range.end
            && range.start < volume.data_byte_start + volume.total_bytes()
    })
}

pub(crate) fn revision() -> u64 {
    REVISION.load(Ordering::Acquire)
}

const FAT32_EOC: u32 = 0x0FFF_FFF8;
const FAT32_EOF_WRITE: u32 = 0x0FFF_FFFF;
const FAT32_MASK: u32 = 0x0FFF_FFFF;
const DAMAGED: &str = "the folder on the EFI partition has unknown bytes after its end";
pub(crate) const NOT_FOUND: &str = "path not found on ESP FAT32";
pub(crate) const EXISTS: &str = "a file with this name exists";
/// The driver uses at most this number of clusters of one folder.
const MAX_FOLDER_CLUSTERS: usize = 64;
/// The first byte of a deleted entry.
const DELETED: u8 = 0xE5;
/// The type of an entry with a part of a long name.
const LONG_NAME: u8 = 0x0F;
const MAX_SAFE_WRITE_BYTES: usize = 512 * 1024;
/// A change with a wait gives the changes of [`save`] this time.
const FINISH_NS: u64 = 30_000_000_000;
/// The search for free clusters reads this part of the table at once.
const SCAN: usize = 64 * 1024;
/// The check of a new file compares this part at once.
const VERIFY: usize = 256 * 1024;

#[derive(Clone)]
struct Fat32Volume {
    guid: [u8; 16],
    disk_idx: usize,
    part_num: usize,
    cluster_bytes: usize,
    fat_byte_start: u64,
    fat_bytes: u64,
    num_fats: u8,
    data_byte_start: u64,
    root_cluster: u32,
    total_clusters: u32,
    label: String,
}

#[derive(Clone)]
struct FatDirEntry {
    name: String,
    is_dir: bool,
    first_cluster: u32,
    size: u32,
    entry_disk_byte: u64,
}

enum ClusterBuf {
    Stack([u8; 4096], usize),
    Heap(Vec<u8>),
}

impl ClusterBuf {
    fn new(len: usize) -> Self {
        if len <= 4096 {
            Self::Stack([0u8; 4096], len)
        } else {
            Self::Heap(vec![0u8; len])
        }
    }

    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Stack(buf, len) => &buf[..*len],
            Self::Heap(buf) => buf,
        }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Stack(buf, len) => &mut buf[..*len],
            Self::Heap(buf) => buf,
        }
    }
}

/// The disk of a volume during one operation.
struct Io {
    disk: OpenDisk,
    index: usize,
    /// The caller waits for each request. Otherwise the desktop core does other work until the answer.
    now: bool,
}

impl Io {
    fn new(volume: &Fat32Volume, now: bool) -> Result<Self> {
        Ok(Self { disk: OpenDisk::new(volume.disk_idx)?, index: volume.disk_idx, now })
    }

    async fn read(&mut self, at: u64, data: &mut [u8]) -> Result<()> {
        if self.now { nvme::read_bytes(self.index, at, data) } else { self.disk.read_later(at, data).await }
    }

    async fn write(&mut self, at: u64, data: &[u8]) -> Result<()> {
        WRITES.fetch_add(1, Ordering::AcqRel);
        let done = if self.now { self.disk.write(at, data) } else { self.disk.write_later(at, data).await };
        WRITES.fetch_add(1, Ordering::AcqRel);
        done
    }

    async fn flush(&mut self) -> Result<()> {
        if self.now { self.disk.flush() } else { self.disk.flush_later().await }
    }
}

/// Runs an operation with [`Io::now`]. It never pauses.
fn now<T>(work: impl Future<Output = Result<T>>) -> Result<T> {
    match pin!(work).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(result) => result,
        Poll::Pending => Err("the boot disk is busy"),
    }
}

/// A free place in a folder for one name.
struct Place {
    /// The parts of the long name, then the entry with the short name.
    entries: Vec<[u8; 32]>,
    cluster: u32,
    /// The entries of `cluster` after the change.
    bytes: Vec<u8>,
    /// The first free entry. `None`: the folder gets new clusters after `cluster`.
    start: Option<usize>,
    /// `bytes` is different from the cluster on the disk.
    changed: bool,
}

static mut ESP_VOLUMES: Vec<Fat32Volume> = Vec::new();
static mut DATA_VOLUMES: Vec<Fat32Volume> = Vec::new();

#[inline]
fn le16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn le32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn try_mount_fat32(disk_idx: usize, part_num: usize, part_byte_start: u64, guid: [u8; 16]) -> Option<Fat32Volume> {
    let mut bpb = [0u8; 512];
    nvme::read_bytes(disk_idx, part_byte_start, &mut bpb).ok()?;
    if bpb[510] != 0x55 || bpb[511] != 0xAA {
        return None;
    }
    let bytes_per_sec = le16(&bpb, 11) as u32;
    let secs_per_clus = bpb[13] as u32;
    let rsvd_secs = le16(&bpb, 14) as u32;
    let num_fats = bpb[16];
    let root_entries = le16(&bpb, 17);
    let fat16_secs = le16(&bpb, 22);
    let tot16 = le16(&bpb, 19) as u32;
    let tot32 = le32(&bpb, 32);
    let fat32_secs = le32(&bpb, 36);
    let root_cluster = le32(&bpb, 44);

    if bytes_per_sec != 512
        || secs_per_clus == 0
        || !secs_per_clus.is_power_of_two()
        || num_fats == 0
        || root_entries != 0
        || fat16_secs != 0
        || fat32_secs == 0
        || root_cluster < 2
    {
        return None;
    }
    let total_secs = if tot16 != 0 { tot16 } else { tot32 };
    let data_start_sec = rsvd_secs.saturating_add((num_fats as u32).saturating_mul(fat32_secs));
    if total_secs <= data_start_sec {
        return None;
    }
    let total_clusters = (total_secs - data_start_sec) / secs_per_clus;
    if total_clusters < 65525 || (total_clusters as u64 + 2) * 4 > fat32_secs as u64 * 512 {
        return None; // Not FAT32 per Microsoft spec
    }
    let label = core::str::from_utf8(&bpb[71..82]).unwrap_or("").trim();
    Some(Fat32Volume {
        guid,
        disk_idx,
        part_num,
        cluster_bytes: (bytes_per_sec * secs_per_clus) as usize,
        fat_byte_start: part_byte_start + (rsvd_secs as u64) * (bytes_per_sec as u64),
        fat_bytes: (fat32_secs as u64) * (bytes_per_sec as u64),
        num_fats,
        data_byte_start: part_byte_start + (data_start_sec as u64) * (bytes_per_sec as u64),
        root_cluster,
        total_clusters,
        label: String::from(label),
    })
}

impl Fat32Volume {
    fn cluster_disk_byte(&self, cluster: u32) -> Result<u64> {
        if cluster < 2 || cluster >= self.total_clusters + 2 {
            return Err("FAT32 cluster out of range");
        }
        Ok(self.data_byte_start + ((cluster - 2) as u64) * (self.cluster_bytes as u64))
    }

    /// Continues the chain that ends in `last` with `next`. The clusters of `next` are ready.
    async fn link(&self, io: &mut Io, last: u32, next: u32) -> Result<()> {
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

    async fn free_bytes(&self, io: &mut Io) -> Result<u64> {
        let mut free = 0u64;
        let mut page = vec![0; SCAN];
        let max = self.total_clusters + 2;
        for base in (0..max).step_by(SCAN / 4) {
            let off = self.fat_byte_start + base as u64 * 4;
            let entries = (max as usize - base as usize).min(SCAN / 4);
            io.read(off, &mut page[..entries * 4]).await?;
            for i in 0..entries {
                let cluster = base + i as u32;
                if cluster >= 2 && le32(&page, i * 4) & FAT32_MASK == 0 {
                    free += 1;
                }
            }
        }
        Ok(free.saturating_mul(self.cluster_bytes as u64))
    }

    async fn free(&self) -> Result<u64> {
        self.free_bytes(&mut Io::new(self, false)?).await
    }

    fn total_bytes(&self) -> u64 {
        (self.total_clusters as u64).saturating_mul(self.cluster_bytes as u64)
    }

    async fn existing_short_names(&self, io: &mut Io, dir_cluster: u32) -> Result<Vec<[u8; 11]>> {
        let chain = self.cluster_chain(io, dir_cluster, MAX_FOLDER_CLUSTERS).await?;
        let mut out = Vec::new();
        let mut cbuf = ClusterBuf::new(self.cluster_bytes);
        for &cl in &chain {
            let base = self.cluster_disk_byte(cl)?;
            io.read(base, cbuf.as_mut_slice()).await?;
            let mut off = 0usize;
            let bytes = cbuf.as_slice();
            while off + 32 <= bytes.len() {
                let d = &bytes[off..off + 32];
                if d[0] == 0x00 {
                    return Ok(out);
                }
                if d[0] != DELETED && d[11] != LONG_NAME && (d[11] & 0x08) == 0 {
                    let mut raw = [0u8; 11];
                    raw.copy_from_slice(&d[0..11]);
                    out.push(raw);
                }
                off += 32;
            }
        }
        Ok(out)
    }

    // The single ESP writer gathers all free clusters before touching the
    // FAT. An out-of-space failure leaves the old chain and free list intact.
    async fn free_clusters(&self, io: &mut Io, count: usize) -> Result<Vec<u32>> {
        let mut chain = Vec::with_capacity(count);
        let mut page = vec![0; SCAN];
        let max = self.total_clusters + 2;
        for base in (0..max).step_by(SCAN / 4) {
            let off = self.fat_byte_start + base as u64 * 4;
            let entries = (max as usize - base as usize).min(SCAN / 4);
            io.read(off, &mut page[..entries * 4]).await?;
            for i in 0..entries {
                let cluster = base + i as u32;
                if cluster >= 2 && le32(&page, i * 4) & FAT32_MASK == 0 {
                    chain.push(cluster);
                    if chain.len() == count {
                        return Ok(chain);
                    }
                }
            }
        }
        Err("ESP FAT32 volume out of free clusters")
    }

    // Write each changed FAT page once per copy. The caller makes the change durable.
    async fn set_chain(&self, io: &mut Io, chain: &[u32], allocate: bool) -> Result<()> {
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
                io.write(off + f as u64 * self.fat_bytes, &page[..len]).await?;
            }
        }
        Ok(())
    }

    async fn free_chain(&self, io: &mut Io, start_cluster: u32, size: u32) -> Result<()> {
        let n = (size as usize).div_ceil(self.cluster_bytes);
        let chain = self.cluster_chain(io, start_cluster, n).await?;
        self.set_chain(io, &chain, false).await
    }

    async fn next_cluster(&self, io: &mut Io, cluster: u32) -> Result<u32> {
        if cluster < 2 || cluster >= self.total_clusters + 2 {
            return Err("FAT32 cluster out of range");
        }
        let mut raw = [0u8; 4];
        io.read(self.fat_byte_start + u64::from(cluster) * 4, &mut raw)
            .await?;
        Ok(u32::from_le_bytes(raw) & FAT32_MASK)
    }

    async fn cluster_chain(&self, io: &mut Io, start: u32, max_clusters: usize) -> Result<Vec<u32>> {
        let mut chain = Vec::new();
        let mut cur = start;
        let mut page = [0u8; 4096];
        let mut cached = None;
        while cur >= 2 && cur < FAT32_EOC && chain.len() < max_clusters {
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

    async fn find_entry_in_dir(
        &self,
        io: &mut Io,
        dir_cluster: u32,
        target: &str,
    ) -> Result<Option<Fat32RawEntry>> {
        let mut cur = dir_cluster;
        let mut fat_sec = [0u8; 512];
        let mut cached_fat = None;
        let mut cbuf = ClusterBuf::new(self.cluster_bytes);
        let mut lfn = Fat32LfnAccum::new();

        for _ in 0..MAX_FOLDER_CLUSTERS {
            if cur < 2 || cur >= FAT32_EOC {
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

    async fn list_dir_cluster(&self, io: &mut Io, dir_cluster: u32) -> Result<Vec<FatDirEntry>> {
        let chain = self.cluster_chain(io, dir_cluster, MAX_FOLDER_CLUSTERS).await?;
        let mut entries = Vec::new();
        let mut lfn = Fat32LfnAccum::new();
        let mut cbuf = ClusterBuf::new(self.cluster_bytes);

        for &cl in &chain {
            let base = self.cluster_disk_byte(cl)?;
            io.read(base, cbuf.as_mut_slice()).await?;
            if Self::decode_directory_fast(base, cbuf.as_slice(), &mut entries, &mut lfn) {
                break;
            }
        }
        Ok(entries)
    }

    fn decode_directory_fast(
        base: u64,
        cbuf: &[u8],
        entries: &mut Vec<FatDirEntry>,
        lfn: &mut Fat32LfnAccum,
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

    fn decode_directory(
        base: u64,
        cbuf: &[u8],
        entries: &mut Vec<FatDirEntry>,
        lfn_parts: &mut Vec<(u8, String)>,
    ) -> bool {
        let mut off = 0usize;
        while off + 32 <= cbuf.len() {
            let d = &cbuf[off..off + 32];
            if d[0] == 0x00 {
                return true;
            }
            if d[0] == DELETED {
                lfn_parts.clear();
                off += 32;
                continue;
            }
            let attr = d[11];
            if attr == LONG_NAME {
                // VFAT Long File Name entry
                if d[0] & 0x40 != 0 {
                    // A name starts here. A power loss can leave parts of another name before it.
                    lfn_parts.clear();
                }
                let seq = d[0] & 0x3F;
                let mut seg = String::new();
                let offs = [1usize, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30];
                for &o in &offs {
                    let ch = le16(d, o);
                    if ch == 0x0000 || ch == 0xFFFF {
                        break;
                    }
                    if let Some(c) = char::from_u32(ch as u32) {
                        seg.push(c);
                    }
                }
                lfn_parts.push((seq, seg));
                off += 32;
                continue;
            }
            if (attr & 0x08) != 0 {
                // Volume label
                lfn_parts.clear();
                off += 32;
                continue;
            }
            let name = if !lfn_parts.is_empty() {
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
                    entry_disk_byte: base + off as u64,
                });
            }
            off += 32;
        }
        false
    }

    async fn resolve_path(&self, io: &mut Io, raw_path: &str) -> Result<Option<Fat32RawEntry>> {
        let trimmed = raw_path.trim().trim_matches('/');
        if trimmed.is_empty() {
            return Ok(None); // Root directory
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

    async fn read_entry_bytes(&self, io: &mut Io, entry: &Fat32RawEntry, max_bytes: usize) -> Result<Vec<u8>> {
        if entry.is_dir {
            return Err("cannot read directory as file");
        }
        let want = (entry.size as usize).min(max_bytes);
        if want == 0 || entry.first_cluster < 2 {
            return Ok(Vec::new());
        }
        let chain = self.cluster_chain(io, entry.first_cluster, want.div_ceil(self.cluster_bytes)).await?;
        let mut out = vec![0; want.min(chain.len() * self.cluster_bytes)];
        let mut start = 0;
        for run in Fat32ClusterRunIter::new(&chain) {
            let end = (start + run.count * self.cluster_bytes).min(out.len());
            io.read(self.cluster_disk_byte(run.start_cluster)?, &mut out[start..end]).await?;
            start = end;
        }
        Ok(out)
    }

    async fn write_chain_data(&self, io: &mut Io, data: &[u8]) -> Result<u32> {
        if data.is_empty() {
            return Ok(0);
        }
        let chain = self.free_clusters(io, data.len().div_ceil(self.cluster_bytes)).await?;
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

    /// Looks for enough free entries in one cluster. It changes nothing.
    async fn find_place(&self, io: &mut Io, folder: u32, name: &str) -> Result<Place> {
        if name.encode_utf16().count() > 255 {
            return Err("the file name has more than 255 characters");
        }
        let existing_shorts = self.existing_short_names(io, folder).await?;
        let short11 = make_unique_short_name(name, &existing_shorts);
        let need_lfn = !is_strict_83(name)
            || existing_shorts.contains(&short11)
            || !fat32_short_name_eq_ignore_ascii_case(&short11, name);
        let mut entries = if need_lfn {
            build_lfn_entries(name, &short11)
        } else {
            Vec::new()
        };
        let mut short_ent = [0u8; 32];
        short_ent[0..11].copy_from_slice(&short11);
        entries.push(short_ent);

        let chain = self.cluster_chain(io, folder, MAX_FOLDER_CLUSTERS).await?;
        let mut bytes = vec![0u8; self.cluster_bytes];
        let slots = bytes.len() / 32;
        let mut changed = false;
        for (i, &cluster) in chain.iter().enumerate() {
            io.read(self.cluster_disk_byte(cluster)?, &mut bytes).await?;
            // The first zero byte ends the folder. All entries after it are free.
            let used = used_entries(&bytes);
            bytes[used * 32..].fill(0);
            let mut free = 0;
            for slot in 0..slots {
                free = if matches!(bytes[slot * 32], 0x00 | DELETED) { free + 1 } else { 0 };
                if free == entries.len() {
                    // Without the end mark, readers go on to unknown bytes in the next cluster.
                    if used < slots && slot + 1 == slots && i + 1 < chain.len() {
                        return Err(DAMAGED);
                    }
                    return Ok(Place { entries, cluster, bytes, start: Some(slot + 1 - free), changed: true });
                }
            }
            changed = used < slots;
            if changed && i + 1 < chain.len() {
                return Err(DAMAGED);
            }
            // Readers must not stop here after the folder grows.
            delete_entries(&mut bytes[used * 32..]);
        }
        if chain.len() + entries.len().div_ceil(slots) > MAX_FOLDER_CLUSTERS {
            return Err("the folder on the EFI partition is full");
        }
        let cluster = *chain.last().ok_or("FAT32 directory without a cluster")?;
        Ok(Place { entries, cluster, bytes, start: None, changed })
    }

    async fn add_entry(
        &self,
        io: &mut Io,
        place: Place,
        attr: u8,
        first_cluster: u32,
        size: u32,
    ) -> Result<()> {
        let Place { mut entries, cluster, mut bytes, start, changed } = place;
        let short_ent = entries.last_mut().ok_or("FAT32 name without an entry")?;
        short_ent[11] = attr;
        short_ent[20..22].copy_from_slice(&((first_cluster >> 16) as u16).to_le_bytes());
        short_ent[26..28].copy_from_slice(&((first_cluster & 0xFFFF) as u16).to_le_bytes());
        short_ent[28..32].copy_from_slice(&size.to_le_bytes());
        let mut entries = entries.concat();
        if let Some(start) = start {
            bytes[start * 32..][..entries.len()].copy_from_slice(&entries);
        } else {
            // The new clusters are complete before the folder gets them.
            entries.resize(entries.len().next_multiple_of(self.cluster_bytes), 0);
            let new = self.free_clusters(io, entries.len() / self.cluster_bytes).await?;
            let mut off = 0usize;
            for run in Fat32ClusterRunIter::new(&new) {
                let bytes = run.count * self.cluster_bytes;
                let base = self.cluster_disk_byte(run.start_cluster)?;
                self.cluster_disk_byte(run.start_cluster + run.count as u32 - 1)?;
                io.write(base, &entries[off..off + bytes]).await?;
                off += bytes;
            }
            self.set_chain(io, &new, true).await?;
            self.link(io, cluster, new[0]).await?;
        }
        if changed {
            // This write makes the name visible.
            commit(io, [self.cluster_disk_byte(cluster)?], &bytes).await?;
        }
        Ok(())
    }

    /// Looks up one entry in a folder before a change, repairing hidden entries first if needed.
    async fn find_entry_in_open_folder(
        &self,
        io: &mut Io,
        folder: u32,
        name: &str,
    ) -> Result<Option<Fat32RawEntry>> {
        self.show_hidden_files(io, folder).await?;
        self.find_entry_in_dir(io, folder, name).await
    }

    /// Older versions of CranOS left the end mark in place when a folder grew. Readers stop at this
    /// mark, so the files in the next clusters are hidden. A folder with other bytes after its end
    /// mark stays as it is.
    async fn show_hidden_files(&self, io: &mut Io, folder: u32) -> Result<()> {
        if self.next_cluster(io, folder).await? >= FAT32_EOC {
            return Ok(());
        }
        let chain = self.cluster_chain(io, folder, MAX_FOLDER_CLUSTERS).await?;
        let mut old = vec![0u8; self.cluster_bytes];
        for (i, &cluster) in chain.iter().enumerate() {
            io.read(self.cluster_disk_byte(cluster)?, &mut old).await?;
            let end = used_entries(&old) * 32;
            if end == old.len() {
                continue;
            }
            let chain = &chain[i..];
            if chain.len() == 1 {
                return Ok(());
            }
            old.resize(chain.len() * self.cluster_bytes, 0);
            let mut off = self.cluster_bytes;
            for run in Fat32ClusterRunIter::new(&chain[1..]) {
                let bytes = run.count * self.cluster_bytes;
                let base = self.cluster_disk_byte(run.start_cluster)?;
                self.cluster_disk_byte(run.start_cluster + run.count as u32 - 1)?;
                io.read(base, &mut old[off..off + bytes]).await?;
                off += bytes;
            }
            let mut new = old.clone();
            let Some(copies) = self.repair_hidden_entries(io, folder, &mut new, end).await? else {
                return Ok(());
            };
            let parts = new.chunks(self.cluster_bytes).zip(old.chunks(self.cluster_bytes));
            for (cluster, (new, old)) in chain.iter().zip(parts).skip(1) {
                if new != old {
                    io.write(self.cluster_disk_byte(*cluster)?, new).await?;
                }
            }
            // The cluster with the end mark is the last one. The files are visible after its write.
            commit(io, [self.cluster_disk_byte(cluster)?], &new[..self.cluster_bytes]).await?;
            for file in copies {
                self.free_chain(io, file.first_cluster, file.size).await?;
            }
            return Ok(());
        }
        Ok(())
    }

    /// Prepares the entries of a folder after its end mark. Returns `None` when some bytes are no
    /// entries of good files.
    ///
    /// Each save of a hidden file failed, and the next save added the same name again. The last copy
    /// stays. The result has the other copies. Hidden files can also have the same short name.
    async fn repair_hidden_entries(
        &self,
        io: &mut Io,
        folder: u32,
        data: &mut [u8],
        end: usize,
    ) -> Result<Option<Vec<FatDirEntry>>> {
        let last = data.chunks(32).rposition(|entry| !matches!(entry[0], 0x00 | DELETED));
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
        // An empty file has no cluster.
        let mut clusters: Vec<_> = visible.iter().map(|file| file.first_cluster).filter(|at| *at != 0).collect();
        let mut copies = Vec::new();
        for (i, file) in files.iter().enumerate() {
            let same = |other: &FatDirEntry| other.name.eq_ignore_ascii_case(&file.name);
            // Nothing shows which one is newer when a visible file has the same name.
            if visible.iter().any(same) || !self.has_whole_chain(io, file).await || clusters.contains(&file.first_cluster) {
                return Ok(None);
            }
            if file.first_cluster != 0 {
                clusters.push(file.first_cluster);
            }
            let at = file.entry_disk_byte as usize;
            let parts = data[..at].rchunks(32).take_while(|entry| entry[0] != DELETED && entry[11] == LONG_NAME);
            let start = at - parts.count() * 32;
            if files[i + 1..].iter().any(same) {
                if !file.is_dir {
                    copies.push(file.clone());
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
                short11 = make_unique_short_name(&file.name, &shorts);
                data[at..at + 11].copy_from_slice(&short11);
                for part in data[start..at].chunks_mut(32) {
                    part[13] = lfn_checksum(&short11);
                }
            }
            shorts.push(short11);
        }
        Ok(Some(copies))
    }

    /// Looks for files in a folder and in the folders below it.
    fn has_files<'a>(
        &'a self,
        io: &'a mut Io,
        folder: u32,
        levels: usize,
    ) -> Pin<Box<dyn Future<Output = Result<bool>> + Send + 'a>> {
        Box::pin(async move {
            for entry in self.list_dir_cluster(io, folder).await? {
                if !entry.is_dir || levels == 0 || self.has_files(io, entry.first_cluster, levels - 1).await? {
                    return Ok(true);
                }
            }
            Ok(false)
        })
    }

    /// The clusters of the file are in use, and their number fits to its size.
    async fn has_whole_chain(&self, io: &mut Io, file: &FatDirEntry) -> bool {
        let len = (file.size as usize).div_ceil(self.cluster_bytes);
        let limit = if file.is_dir { MAX_FOLDER_CLUSTERS } else { len + 1 };
        let Ok(chain) = self.cluster_chain(io, file.first_cluster, limit).await else { return false };
        let mut next = [0u8; 4];
        let ends = match chain.last() {
            Some(last) => {
                let at = self.fat_byte_start + *last as u64 * 4;
                io.read(at, &mut next).await.is_ok()
                    && u32::from_le_bytes(next) & FAT32_MASK >= FAT32_EOC
            }
            None => file.first_cluster == 0,
        };
        ends && if file.is_dir { file.size == 0 && !chain.is_empty() } else { chain.len() == len }
    }

    async fn ensure_subdir(
        &self,
        io: &mut Io,
        parent_cluster: u32,
        dir_name: &str,
    ) -> Result<u32> {
        // A save goes through this folder. Change it only when the name is not there.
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
        // "." entry pointing to self
        bytes[0..11].copy_from_slice(b".          ");
        bytes[11] = 0x10;
        bytes[20..22].copy_from_slice(&((new_cl >> 16) as u16).to_le_bytes());
        bytes[26..28].copy_from_slice(&((new_cl & 0xFFFF) as u16).to_le_bytes());
        // ".." entry pointing to parent (0 when parent is the FAT32 root directory per spec)
        let dotdot_cl = if parent_cluster == self.root_cluster {
            0
        } else {
            parent_cluster
        };
        bytes[32..43].copy_from_slice(b"..         ");
        bytes[43] = 0x10;
        bytes[52..54].copy_from_slice(&((dotdot_cl >> 16) as u16).to_le_bytes());
        bytes[58..60].copy_from_slice(&((dotdot_cl & 0xFFFF) as u16).to_le_bytes());
        io.write(self.cluster_disk_byte(new_cl)?, cbuf.as_slice()).await?;
        self.set_chain(io, &[new_cl], true).await?;
        self.add_entry(io, place, 0x10, new_cl, 0).await?;
        Ok(new_cl)
    }

    /// The new contents are durable at the end. After a power loss the name has the old contents or
    /// the new ones as a whole.
    async fn update_or_create_in_dir(
        &self,
        io: &mut Io,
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
            // Write new data into newly allocated clusters first (crash-safe copy-on-write!)
            let new_first = self.write_chain_data(io, data).await?;
            let mut raw = [0u8; 32];
            io.read(existing.entry_disk_byte, &mut raw).await?;
            raw[20..22].copy_from_slice(&((new_first >> 16) as u16).to_le_bytes());
            raw[26..28].copy_from_slice(&((new_first & 0xFFFF) as u16).to_le_bytes());
            raw[28..32].copy_from_slice(&(data.len() as u32).to_le_bytes());
            commit(io, [existing.entry_disk_byte], &raw).await?;
            // No name uses the old clusters now. A power loss before the next flush of the drive
            // can leave them allocated.
            if existing.first_cluster >= 2 && existing.first_cluster != new_first {
                let _ = self.free_chain(io, existing.first_cluster, existing.size).await;
            }
            return Ok(());
        }

        let place = self.find_place(io, dir_cluster, file_name).await?;
        let new_first = self.write_chain_data(io, data).await?;
        self.add_entry(io, place, 0x20, new_first, data.len() as u32).await
    }

    /// Durably removes a single file if present (marks its short + LFN directory entries deleted
    /// first, then frees its FAT32 cluster chain). Succeeds silently when the file is already gone.
    async fn remove_file(&self, io: &mut Io, rel: &str) -> Result<()> {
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
        // Locate the directory cluster holding `existing.entry_disk_byte` so any immediately
        // preceding LFN entries in the same cluster are marked deleted atomically with the short entry.
        let chain = self.cluster_chain(io, dir_cluster, MAX_FOLDER_CLUSTERS).await?;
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
                    self.free_chain(io, existing.first_cluster, existing.size).await?;
                }
                return Ok(());
            }
        }
        Err("directory entry cluster not found")
    }
}

/// Writes the bytes that make earlier writes visible, such as a directory entry. The earlier
/// writes are durable before it. It is durable at the end.
async fn commit(
    io: &mut Io,
    places: impl IntoIterator<Item = u64>,
    bytes: &[u8],
) -> Result<()> {
    if io.disk.needs_flush() {
        io.flush().await?;
    }
    for place in places {
        io.write(place, bytes).await?;
    }
    io.flush().await
}

/// The number of entries before the end mark of a folder.
fn used_entries(cluster: &[u8]) -> usize {
    cluster.chunks(32).position(|entry| entry[0] == 0).unwrap_or(cluster.len() / 32)
}

fn delete_entries(entries: &mut [u8]) {
    for entry in entries.chunks_mut(32) {
        entry[0] = DELETED;
    }
}

/// These 32 bytes can be an entry of a file, of a folder or of a long name, or a deleted entry.
fn is_entry(entry: &[u8]) -> bool {
    if entry[0] == DELETED {
        return true;
    }
    if entry[11] == LONG_NAME {
        return (1..=20).contains(&(entry[0] & 0x3F)) && entry[12] == 0 && entry[26..28] == [0, 0];
    }
    // The volume label and unknown bits have no place here.
    entry[11] & 0xC8 == 0
        && entry[0] != b' '
        && entry[..11].iter().all(|byte| *byte >= b' ' && !b"\"*+,./:;<=>?[\\]|".contains(byte))
}

fn format_short_name(raw: &[u8]) -> String {
    fat32_format_short_name(raw)
}

fn lfn_checksum(short11: &[u8; 11]) -> u8 {
    let mut sum = 0u8;
    for &b in short11 {
        sum = sum.rotate_right(1).wrapping_add(b);
    }
    sum
}

fn build_lfn_entries(name: &str, short11: &[u8; 11]) -> Vec<[u8; 32]> {
    let mut chars = [0xFFFFu16; 260];
    let mut len = 0usize;
    for u in name.encode_utf16() {
        if len < 255 {
            chars[len] = u;
            len += 1;
        }
    }
    let csum = lfn_checksum(short11);
    let n_chunks = len.div_ceil(13);
    if len % 13 != 0 {
        chars[len] = 0x0000;
    }
    let offs = [1usize, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30];
    let mut out = Vec::with_capacity(n_chunks);
    for rev in (0..n_chunks).rev() {
        let mut e = [0u8; 32];
        let ord = (rev + 1) as u8 | if rev + 1 == n_chunks { 0x40 } else { 0 };
        e[0] = ord;
        e[11] = 0x0F;
        e[13] = csum;
        let chunk = &chars[rev * 13..(rev + 1) * 13];
        for (i, &o) in offs.iter().enumerate() {
            e[o..o + 2].copy_from_slice(&chunk[i].to_le_bytes());
        }
        out.push(e);
    }
    out
}

fn make_backup_name(file_name: &str) -> String {
    cranos_runtime::wifi::storage::backup_file_name(file_name)
}

/// Discovers and mounts all FAT32 EFI System Partitions and writable FAT32 data partitions across NVMe disks.
/// Mounts the volumes of the NVMe disks from `first` on.
pub fn init(first: usize) {
    let (mounted, data_mounted) = unsafe { (&mut *(&raw mut ESP_VOLUMES), &mut *(&raw mut DATA_VOLUMES)) };
    mounted.retain(|v| v.disk_idx < first);
    data_mounted.retain(|v| v.disk_idx < first);
    // Each user of a volume keeps its place in memory. A volume of a late disk must not move the lists.
    let late = nvme::late_controllers() * nvme::MOST_NAMESPACES * MOST_GPT_PARTITIONS;
    mounted.reserve(late);
    data_mounted.reserve(late);
    for p in nvme::gpt_partitions(first) {
        let start_byte = p.start_lba.saturating_mul(p.sector_size as u64);
        if p.kind == "EFI System" {
            if let Some(v) = try_mount_fat32(p.disk_idx, p.part_num, start_byte, p.guid) {
                kprintln!(
                    "[fat32] Mounted esp{} (nvme{}p{}, clus={}B, label='{}')",
                    mounted.len(),
                    v.disk_idx,
                    v.part_num,
                    v.cluster_bytes,
                    v.label
                );
                mounted.push(v);
            }
        } else if let Some(v) = try_mount_fat32(p.disk_idx, p.part_num, start_byte, p.guid) {
            kprintln!(
                "[fat32] Mounted data{} (nvme{}p{}, clus={}B, label='{}')",
                data_mounted.len(),
                v.disk_idx,
                v.part_num,
                v.cluster_bytes,
                v.label
            );
            data_mounted.push(v);
        }
    }
}

pub fn esp_count() -> usize {
    unsafe { (*(&raw const ESP_VOLUMES)).len() }
}

pub fn data_count() -> usize {
    unsafe { (*(&raw const DATA_VOLUMES)).len() }
}

pub fn data_mounts() -> Vec<String> {
    let vols = unsafe { &*(&raw const DATA_VOLUMES) };
    (0..vols.len()).map(|index| format!("/data{index}")).collect()
}

/// The volumes that CranOS can write, with their free space.
#[derive(Clone, Debug, Default)]
pub struct Sizes {
    pub data: Vec<WritableVolumeInfo>,
    pub esp_free: Option<u64>,
}

/// Counts the free space. The desktop goes on.
pub async fn sizes_later() -> Sizes {
    let mut data = Vec::new();
    for (i, v) in unsafe { &*(&raw const DATA_VOLUMES) }.iter().enumerate() {
        data.push(WritableVolumeInfo {
            mount: format!("/data{i}"),
            label: v.label.clone(),
            disk_idx: v.disk_idx,
            part_num: v.part_num,
            free_bytes: v.free().await.unwrap_or(0),
            total_bytes: v.total_bytes(),
            is_esp: false,
        });
    }
    let esp_free = match unsafe { &*(&raw const ESP_VOLUMES) }.first() {
        Some(esp) => esp.free().await.ok(),
        None => None,
    };
    Sizes { data, esp_free }
}

pub fn esp_total_bytes() -> Option<u64> {
    let vols = unsafe { &*(&raw const ESP_VOLUMES) };
    vols.first().map(Fat32Volume::total_bytes)
}

pub fn summary_line() -> String {
    let vols = unsafe { &*(&raw const ESP_VOLUMES) };
    let data = unsafe { &*(&raw const DATA_VOLUMES) };
    if vols.is_empty() && data.is_empty() {
        return String::from("no FAT32 volume mounted");
    }
    let mut esp_coords = [(0usize, 0usize); 16];
    let mut esp_n = 0usize;
    for v in vols.iter().take(esp_coords.len()) {
        esp_coords[esp_n] = (v.disk_idx, v.part_num);
        esp_n += 1;
    }
    let mut data_coords = [(0usize, 0usize); 16];
    let mut data_n = 0usize;
    for v in data.iter().take(data_coords.len()) {
        data_coords[data_n] = (v.disk_idx, v.part_num);
        data_n += 1;
    }
    let mut s = String::with_capacity(32 + (esp_n + data_n) * 20);
    if vols.len() <= esp_coords.len() && data.len() <= data_coords.len() {
        write_fat32_summary_line_into(&esp_coords[..esp_n], &data_coords[..data_n], &mut s);
    } else {
        let esps_v: Vec<_> = vols.iter().map(|v| (v.disk_idx, v.part_num)).collect();
        let data_v: Vec<_> = data.iter().map(|v| (v.disk_idx, v.part_num)).collect();
        write_fat32_summary_line_into(&esps_v, &data_v, &mut s);
    }
    s
}

/// A cloned GPT can have two ESPs with the same ID. Never guess which is live.
pub(crate) fn mounted_esp(guid: [u8; 16]) -> Option<usize> {
    let vols = unsafe { &*(&raw const ESP_VOLUMES) };
    let mut matches = vols.iter().enumerate().filter(|(_, v)| v.guid == guid);
    let (index, _) = matches.next()?;
    (guid != [0; 16] && matches.next().is_none()).then_some(index)
}

fn preferred_data_vol(data: &'static [Fat32Volume]) -> Option<&'static Fat32Volume> {
    data.iter()
        .find(|v| is_preferred_fat32_data_label(&v.label))
        .or_else(|| data.first())
}

fn resolve_esp_borrowed(raw: &str) -> Result<(&'static Fat32Volume, &str)> {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("/data") {
        let data = unsafe { &*(&raw const DATA_VOLUMES) };
        if data.is_empty() {
            return Err("no FAT32 data volume mounted");
        }
        if rest.is_empty() || rest.starts_with('/') {
            let vol = preferred_data_vol(data).ok_or("no FAT32 data volume mounted")?;
            let clean = if rest.is_empty() { "/" } else { rest };
            return Ok((vol, clean));
        }
        let (index, rel) = rest.split_once('/').unwrap_or((rest, "/"));
        if !index.is_empty() && index.bytes().all(|c| c.is_ascii_digit()) {
            let i = index.parse::<usize>().map_err(|_| "invalid data volume index")?;
            let vol = data.get(i).ok_or("data volume index not mounted")?;
            return Ok((vol, if rel.is_empty() { "/" } else { rel }));
        }
    }
    let vols = unsafe { &*(&raw const ESP_VOLUMES) };
    if vols.is_empty() {
        return Err("no FAT32 EFI System Partition mounted");
    }
    if let Some(rest) = trimmed.strip_prefix("/esp") {
        let (index, rel) = rest.split_once('/').unwrap_or((rest, "/"));
        if !index.is_empty() && index.bytes().all(|c| c.is_ascii_digit()) {
            let i = index.parse::<usize>().map_err(|_| "invalid ESP index")?;
            let vol = vols.get(i).ok_or("ESP index not mounted")?;
            return Ok((vol, if rel.is_empty() { "/" } else { rel }));
        }
    }
    let rel = trimmed
        .strip_prefix("/esp/")
        .or_else(|| (trimmed == "/esp").then_some("/"))
        .or_else(|| trimmed.strip_prefix("esp0:"))
        .or_else(|| trimmed.strip_prefix("esp:"))
        .unwrap_or(trimmed);
    let clean = if rel.is_empty() { "/" } else { rel };
    Ok((&vols[0], clean))
}

fn resolve_esp(raw: &str) -> Result<(&'static Fat32Volume, String)> {
    let (vol, rel) = resolve_esp_borrowed(raw)?;
    Ok((vol, String::from(rel)))
}

/// One name for each path of a file, for example `/esp0/EFI/cranos/LINUX.CFG`.
fn full_path(volume: &Fat32Volume, rel: &str) -> String {
    let place = |list: *const Vec<Fat32Volume>| unsafe { &*list }.iter().position(|v| core::ptr::eq(v, volume));
    let (kind, index) = match place(&raw const DATA_VOLUMES) {
        Some(index) => ("data", index),
        None => ("esp", place(&raw const ESP_VOLUMES).unwrap_or(0)),
    };
    let mut path = String::with_capacity(12 + rel.len());
    write_fat32_full_path_into(kind, index, rel, &mut path);
    path
}

/// The folder and the name of a file.
fn split_name(rel: &str) -> Result<(&str, &str)> {
    let trimmed = rel.trim().trim_matches('/');
    let (folder, name) = trimmed.rsplit_once('/').unwrap_or(("", trimmed));
    if matches!(name, "" | "." | "..") {
        return Err("invalid file name for a FAT32 volume");
    }
    Ok((folder, name))
}

impl Fat32Volume {
    /// The first cluster of a folder.
    async fn folder(&self, io: &mut Io, rel: &str, missing: &'static str) -> Result<u32> {
        match self.resolve_path(io, rel).await {
            Ok(Some(entry)) if !entry.is_dir => Err("path is not a directory"),
            Ok(Some(entry)) if entry.first_cluster >= 2 => Ok(entry.first_cluster),
            Ok(_) => Ok(self.root_cluster),
            Err(NOT_FOUND) => Err(missing),
            Err(error) => Err(error),
        }
    }

    /// Reads one bounded file from the disk. A larger or a damaged file is an error.
    async fn read_whole(&self, io: &mut Io, rel: &str, limit: usize) -> Result<Vec<u8>> {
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

    /// The disk returns the same bytes for a new file. The desktop goes on after each part.
    async fn verify(&self, io: &mut Io, rel: &str, data: &[u8]) -> Result<()> {
        const WRONG: Result<()> = Err("FAT32 write readback verification mismatch");
        let entry = self.resolve_path(io, rel).await?.ok_or(NOT_FOUND)?;
        if entry.is_dir || entry.size as usize != data.len() {
            return WRONG;
        }
        let chain = self.cluster_chain(io, entry.first_cluster, data.len().div_ceil(self.cluster_bytes)).await?;
        let mut rest = data;
        let mut part = vec![0; VERIFY.max(self.cluster_bytes).min(data.len())];
        let max_run = (VERIFY / self.cluster_bytes).max(1);
        for run in Fat32ClusterRunIter::with_max_run(&chain, max_run) {
            let (expected, next) = rest.split_at((run.count * self.cluster_bytes).min(rest.len()));
            let part = &mut part[..expected.len()];
            io.read(self.cluster_disk_byte(run.start_cluster)?, part).await?;
            if part != expected {
                return WRONG;
            }
            rest = next;
        }
        if rest.is_empty() { Ok(()) } else { WRONG }
    }

    /// Writes a file that can be large. The volume keeps `free` bytes free. An older file with this name
    /// stays.
    async fn write_new(&self, io: &mut Io, rel: &str, data: &[u8], free: u64) -> Result<()> {
        let (folder, name) = split_name(rel)?;
        let needed = (data.len() as u64).saturating_add(self.cluster_bytes as u64 * 4).saturating_add(free);
        if self.free_bytes(io).await? < needed {
            return Err("insufficient free space above safety reserve");
        }
        let mut cluster = self.root_cluster;
        for part in folder.split('/').filter(|part| !part.is_empty()) {
            cluster = self.ensure_subdir(io, cluster, part).await?;
        }
        if self.find_entry_in_open_folder(io, cluster, name).await?.is_some() {
            return Err(EXISTS);
        }
        self.update_or_create_in_dir(io, cluster, name, data).await?;
        self.verify(io, rel, data).await
    }

    /// Writes a file. The old contents of a small file go into a file with the end `.BAK` before it.
    /// Returns the text about this copy.
    async fn replace(&self, io: &mut Io, rel: &str, data: &[u8]) -> Result<String> {
        let (folder, name) = split_name(rel)?;
        let folder = self.folder(io, folder, "parent directory not found on ESP").await?;
        let mut note = String::new();
        if let Some(old) = self.find_entry_in_open_folder(io, folder, name).await? {
            if old.is_dir {
                return Err("cannot overwrite a directory");
            }
            let copy = make_backup_name(name);
            if old.size <= MAX_SAFE_WRITE_BYTES as u32 && !copy.eq_ignore_ascii_case(name) {
                let bytes = self.read_entry_bytes(io, &old, MAX_SAFE_WRITE_BYTES).await?;
                self.update_or_create_in_dir(io, folder, &copy, &bytes).await?;
                note = format!(" (backup saved to {copy} [{} B])", bytes.len());
            }
        }
        self.replace_only(io, rel, data).await?;
        Ok(note)
    }

    /// Writes a file and no copy of its old contents.
    async fn replace_only(&self, io: &mut Io, rel: &str, data: &[u8]) -> Result<()> {
        let (folder, name) = split_name(rel)?;
        let folder = self.folder(io, folder, "parent directory not found on ESP").await?;
        self.update_or_create_in_dir(io, folder, name, data).await?;
        self.verify(io, rel, data).await
    }
}

pub fn list_dir(path: &str) -> Result<Vec<(String, bool, u32)>> {
    let (vol, rel) = resolve_esp_borrowed(path)?;
    let entries = now(async {
        let mut io = Io::new(vol, true)?;
        let folder = vol.folder(&mut io, rel, NOT_FOUND).await?;
        vol.list_dir_cluster(&mut io, folder).await
    })?;
    let mut items: Vec<(String, bool, u32)> = entries.into_iter().map(|e| (e.name, e.is_dir, e.size)).collect();
    queue::show_changes(&full_path(vol, rel), &mut items);
    items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    Ok(items)
}

pub fn read_file(path: &str, max_bytes: usize) -> Result<Vec<u8>> {
    let (vol, rel) = resolve_esp_borrowed(path)?;
    match queue::newest_state(&full_path(vol, rel)) {
        Some(queue::Queued::Data(data)) => return Ok(data[..data.len().min(max_bytes)].to_vec()),
        Some(queue::Queued::Removed) => return Err(NOT_FOUND),
        None => {}
    }
    now(async {
        let mut io = Io::new(vol, true)?;
        let entry = vol.resolve_path(&mut io, rel).await?.ok_or("cannot read root directory as file")?;
        vol.read_entry_bytes(&mut io, &entry, max_bytes.min(96 * 1024 * 1024)).await
    })
}

/// Runs one change. The caller waits for the disk. The changes of [`save`] go first.
fn change<T>(work: impl Future<Output = Result<T>>) -> Result<T> {
    if !finish(FINISH_NS) {
        return Err("the boot disk still saves earlier changes");
    }
    // A failed change can also touch a folder. A reader must never combine two revisions.
    REVISION.fetch_add(1, Ordering::AcqRel);
    now(work)
}

/// Makes the missing folders of a path. See also [`save_new`].
pub fn ensure_dir(path: &str) -> Result<()> {
    let (vol, rel) = resolve_esp_borrowed(path)?;
    change(async {
        let mut io = Io::new(vol, true)?;
        let mut cur = vol.root_cluster;
        for part in rel.trim().split('/').filter(|s| !s.is_empty()) {
            if part == "." || part == ".." {
                return Err("invalid directory component");
            }
            cur = vol.ensure_subdir(&mut io, cur, part).await?;
        }
        Ok(())
    })
}

/// Read exactly one bounded file. Never accept a prefix of a larger or damaged file.
pub(crate) fn read_complete(path: &str, limit: usize) -> Result<Vec<u8>> {
    let (vol, rel) = resolve_esp_borrowed(path)?;
    match queue::newest_state(&full_path(vol, rel)) {
        Some(queue::Queued::Data(data)) => {
            return if data.len() > limit { Err("ESP file exceeds size limit") } else { Ok(data.to_vec()) };
        }
        Some(queue::Queued::Removed) => return Err(NOT_FOUND),
        None => {}
    }
    now(async { vol.read_whole(&mut Io::new(vol, true)?, rel, limit).await })
}

/// Writes a small file and waits for the disk. The desktop stands still for this time, so a change by a
/// person uses [`save`]. An existing file first gets a copy with the end `.BAK`.
pub fn write_file_safe(path: &str, data: &[u8]) -> Result<String> {
    replace_verified(path, data, MAX_SAFE_WRITE_BYTES)
}

/// Writes a small file and waits for the disk. The caller has a second file for the time of a power loss, so the
/// old contents go nowhere. See also [`replace_only_later`].
pub(crate) fn replace_only(path: &str, data: &[u8]) -> Result<()> {
    if data.len() > MAX_SAFE_WRITE_BYTES {
        return Err("ESP write exceeds size limit");
    }
    let (vol, rel) = resolve_esp_borrowed(path)?;
    change(async { vol.replace_only(&mut Io::new(vol, true)?, rel, data).await })
}

/// Internal copy-on-write path for a caller that keeps its own previous generation.
/// The public rescue API retains the smaller file limit and automatic backups.
pub(crate) fn replace_verified(path: &str, data: &[u8], limit: usize) -> Result<String> {
    if data.len() > limit || data.len() > u32::MAX as usize {
        return Err("ESP write exceeds size limit");
    }
    let (vol, rel) = resolve_esp_borrowed(path)?;
    let note = change(async { vol.replace(&mut Io::new(vol, true)?, rel, data).await })?;
    Ok(format!("wrote {} bytes to ESP '{rel}' with readback verified{note}", data.len()))
}

/// Durably removes a single file on a mounted FAT32 volume if present.
/// Succeeds silently when the file is already absent.
pub(crate) fn remove_file_sync(path: &str) -> Result<()> {
    let (vol, rel) = resolve_esp_borrowed(path)?;
    change(async { vol.remove_file(&mut Io::new(vol, true)?, rel).await })
}

/// Durably replaces or creates a file (creating missing parent folders) without creating a `.BAK`
/// sibling, using crash-safe copy-on-write cluster allocation and readback verification.
pub(crate) fn write_blob_file(path: &str, data: &[u8], limit: usize) -> Result<()> {
    if data.len() > limit || data.len() > u32::MAX as usize {
        return Err("ESP write exceeds size limit");
    }
    let (vol, rel) = resolve_esp_borrowed(path)?;
    change(async {
        let mut io = Io::new(vol, true)?;
        let (folder, name) = split_name(rel)?;
        let mut cluster = vol.root_cluster;
        for part in folder.split('/').filter(|part| !part.is_empty()) {
            if part == "." || part == ".." {
                return Err("invalid directory component");
            }
            cluster = vol.ensure_subdir(&mut io, cluster, part).await?;
        }
        vol.update_or_create_in_dir(&mut io, cluster, name, data).await?;
        vol.verify(&mut io, rel, data).await
    })
}
