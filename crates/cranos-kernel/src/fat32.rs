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
use core::sync::atomic::{AtomicU64, Ordering};
use cranos_runtime::capture_storage::{WritableVolumeInfo, is_strict_83, make_unique_short_name};

#[path = "fat32/snapshot.rs"]
mod snapshot;
pub(crate) use snapshot::Snapshot;

static REVISION: AtomicU64 = AtomicU64::new(0);

pub(crate) fn revision() -> u64 {
    REVISION.load(Ordering::Acquire)
}

const FAT32_EOC: u32 = 0x0FFF_FFF8;
const FAT32_EOF_WRITE: u32 = 0x0FFF_FFFF;
const FAT32_MASK: u32 = 0x0FFF_FFFF;
pub(crate) const NOT_FOUND: &str = "path not found on ESP FAT32";
const MAX_SAFE_WRITE_BYTES: usize = 512 * 1024;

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
    fn cluster_disk_byte(&self, cluster: u32) -> Result<u64, &'static str> {
        if cluster < 2 || cluster >= self.total_clusters + 2 {
            return Err("FAT32 cluster out of range");
        }
        Ok(self.data_byte_start + ((cluster - 2) as u64) * (self.cluster_bytes as u64))
    }

    /// Continues the chain that ends in `last` with `next`. The clusters of `next` are ready.
    fn link(&self, disk: &mut OpenDisk, last: u32, next: u32) -> Result<(), &'static str> {
        if last < 2 || last >= self.total_clusters + 2 {
            return Err("FAT32 cluster out of range");
        }
        let at = self.fat_byte_start + last as u64 * 4;
        let mut cur = [0u8; 4];
        nvme::read_bytes(self.disk_idx, at, &mut cur)?;
        let merged = (u32::from_le_bytes(cur) & !FAT32_MASK) | (next & FAT32_MASK);
        let copies = (0..self.num_fats).map(|f| at + f as u64 * self.fat_bytes);
        commit(disk, copies, &merged.to_le_bytes())
    }

    fn free_bytes(&self) -> Result<u64, &'static str> {
        let mut free = 0u64;
        let mut page = [0u8; 4096];
        let max = self.total_clusters + 2;
        for base in (0..max).step_by(1024) {
            let off = self.fat_byte_start + base as u64 * 4;
            let entries = (max - base).min(1024) as usize;
            nvme::read_bytes(self.disk_idx, off, &mut page[..entries * 4])?;
            for i in 0..entries {
                let cluster = base + i as u32;
                if cluster >= 2 && le32(&page, i * 4) & FAT32_MASK == 0 {
                    free += 1;
                }
            }
        }
        Ok(free.saturating_mul(self.cluster_bytes as u64))
    }

    fn total_bytes(&self) -> u64 {
        (self.total_clusters as u64).saturating_mul(self.cluster_bytes as u64)
    }

    fn existing_short_names(&self, dir_cluster: u32) -> Result<Vec<[u8; 11]>, &'static str> {
        let chain = self.cluster_chain(dir_cluster, 64)?;
        let mut out = Vec::new();
        let mut cbuf = vec![0u8; self.cluster_bytes];
        for &cl in &chain {
            let base = self.cluster_disk_byte(cl)?;
            nvme::read_bytes(self.disk_idx, base, &mut cbuf)?;
            let mut off = 0usize;
            while off + 32 <= cbuf.len() {
                let d = &cbuf[off..off + 32];
                if d[0] == 0x00 {
                    return Ok(out);
                }
                if d[0] != 0xE5 && d[11] != 0x0F && (d[11] & 0x08) == 0 {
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
    fn free_clusters(&self, count: usize) -> Result<Vec<u32>, &'static str> {
        let mut chain = Vec::with_capacity(count);
        let mut page = [0u8; 4096];
        let max = self.total_clusters + 2;
        for base in (0..max).step_by(1024) {
            let off = self.fat_byte_start + base as u64 * 4;
            let entries = (max - base).min(1024) as usize;
            nvme::read_bytes(self.disk_idx, off, &mut page[..entries * 4])?;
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
    fn set_chain(&self, disk: &mut OpenDisk, chain: &[u32], allocate: bool) -> Result<(), &'static str> {
        let mut page = [0u8; 4096];
        let mut i = 0;
        while i < chain.len() {
            let base = chain[i] / 1024 * 1024;
            let off = self.fat_byte_start + base as u64 * 4;
            let len = (self.total_clusters + 2 - base).min(1024) as usize * 4;
            nvme::read_bytes(self.disk_idx, off, &mut page[..len])?;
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
                disk.write(off + f as u64 * self.fat_bytes, &page[..len])?;
            }
        }
        Ok(())
    }

    fn free_chain(&self, disk: &mut OpenDisk, start_cluster: u32, size: u32) -> Result<(), &'static str> {
        let n = (size as usize).div_ceil(self.cluster_bytes);
        let chain = self.cluster_chain(start_cluster, n)?;
        self.set_chain(disk, &chain, false)
    }

    fn cluster_chain(&self, start: u32, max_clusters: usize) -> Result<Vec<u32>, &'static str> {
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
                nvme::read_bytes(self.disk_idx, off, &mut page[..len])?;
                cached = Some(base);
            }
            chain.push(cur);
            cur = le32(&page, (cur - base) as usize * 4) & FAT32_MASK;
        }
        Ok(chain)
    }

    fn list_dir_cluster(&self, dir_cluster: u32) -> Result<Vec<FatDirEntry>, &'static str> {
        let chain = self.cluster_chain(dir_cluster, 64)?;
        let mut entries = Vec::new();
        let mut lfn_parts: Vec<(u8, String)> = Vec::new();
        let mut cbuf = vec![0u8; self.cluster_bytes];

        for &cl in &chain {
            let base = self.cluster_disk_byte(cl)?;
            nvme::read_bytes(self.disk_idx, base, &mut cbuf)?;
            if Self::decode_directory(base, &cbuf, &mut entries, &mut lfn_parts) {
                break;
            }
        }
        Ok(entries)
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
            if d[0] == 0xE5 {
                lfn_parts.clear();
                off += 32;
                continue;
            }
            let attr = d[11];
            if attr == 0x0F {
                // VFAT Long File Name entry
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
                let mut full = String::new();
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

    fn resolve_path(&self, raw_path: &str) -> Result<Option<FatDirEntry>, &'static str> {
        let trimmed = raw_path.trim().trim_matches('/');
        if trimmed.is_empty() {
            return Ok(None); // Root directory
        }
        let mut cur_cluster = self.root_cluster;
        let parts: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
        for (i, part) in parts.iter().enumerate() {
            let list = self.list_dir_cluster(cur_cluster)?;
            let found = list
                .into_iter()
                .find(|e| e.name.eq_ignore_ascii_case(part))
                .ok_or(NOT_FOUND)?;
            if i + 1 == parts.len() {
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

    fn read_entry_bytes(&self, entry: &FatDirEntry, max_bytes: usize) -> Result<Vec<u8>, &'static str> {
        if entry.is_dir {
            return Err("cannot read directory as file");
        }
        let want = (entry.size as usize).min(max_bytes);
        if want == 0 || entry.first_cluster < 2 {
            return Ok(Vec::new());
        }
        let chain = self.cluster_chain(entry.first_cluster, want.div_ceil(self.cluster_bytes))?;
        let mut out = vec![0; want.min(chain.len() * self.cluster_bytes)];
        let mut start = 0;
        for run in chain.chunk_by(|a, b| *a + 1 == *b) {
            let end = (start + run.len() * self.cluster_bytes).min(out.len());
            nvme::read_bytes(self.disk_idx, self.cluster_disk_byte(run[0])?, &mut out[start..end])?;
            start = end;
        }
        Ok(out)
    }

    fn write_chain_data(&self, disk: &mut OpenDisk, data: &[u8]) -> Result<u32, &'static str> {
        if data.is_empty() {
            return Ok(0);
        }
        let chain = self.free_clusters(data.len().div_ceil(self.cluster_bytes))?;
        let mut start = 0;
        for run in chain.chunk_by(|a, b| *a + 1 == *b) {
            let end = (start + run.len() * self.cluster_bytes).min(data.len());
            let base = self.cluster_disk_byte(run[0])?;
            let full = (end - start) / self.cluster_bytes * self.cluster_bytes;
            if full > 0 {
                disk.write(base, &data[start..start + full])?;
                start += full;
            }
            if start < end {
                let mut tail = vec![0u8; self.cluster_bytes];
                tail[..end - start].copy_from_slice(&data[start..end]);
                disk.write(base + full as u64, &tail)?;
                start = end;
            }
        }
        self.set_chain(disk, &chain, true)?;
        Ok(chain[0])
    }

    fn append_dir_entry(
        &self,
        disk: &mut OpenDisk,
        dir_cluster: u32,
        name: &str,
        attr: u8,
        first_cluster: u32,
        size: u32,
    ) -> Result<(), &'static str> {
        let existing_shorts = self.existing_short_names(dir_cluster)?;
        let short11 = make_unique_short_name(name, &existing_shorts);
        let need_lfn = !is_strict_83(name)
            || existing_shorts.contains(&short11)
            || !format_short_name(&short11).eq_ignore_ascii_case(name);
        let lfn_entries = if need_lfn {
            build_lfn_entries(name, &short11)
        } else {
            Vec::new()
        };
        let total_slots = lfn_entries.len() + 1;

        let mut short_ent = [0u8; 32];
        short_ent[0..11].copy_from_slice(&short11);
        short_ent[11] = attr;
        short_ent[20..22].copy_from_slice(&((first_cluster >> 16) as u16).to_le_bytes());
        short_ent[26..28].copy_from_slice(&((first_cluster & 0xFFFF) as u16).to_le_bytes());
        short_ent[28..32].copy_from_slice(&size.to_le_bytes());

        // Find `total_slots` consecutive free slots in the directory cluster chain
        let chain = self.cluster_chain(dir_cluster, 64)?;
        let mut cbuf = vec![0u8; self.cluster_bytes];
        for &cl in &chain {
            let base = self.cluster_disk_byte(cl)?;
            nvme::read_bytes(self.disk_idx, base, &mut cbuf)?;
            let nslots = cbuf.len() / 32;
            let mut run = 0usize;
            let mut run_start = 0usize;
            for s in 0..nslots {
                let b0 = cbuf[s * 32];
                if b0 == 0x00 || b0 == 0xE5 {
                    if run == 0 {
                        run_start = s;
                    }
                    run += 1;
                    if run >= total_slots {
                        let write_off = run_start * 32;
                        for (i, lfn) in lfn_entries.iter().enumerate() {
                            cbuf[write_off + i * 32..write_off + (i + 1) * 32].copy_from_slice(lfn);
                        }
                        let s_off = write_off + lfn_entries.len() * 32;
                        cbuf[s_off..s_off + 32].copy_from_slice(&short_ent);
                        return commit(disk, [base], &cbuf);
                    }
                } else {
                    run = 0;
                }
            }
        }

        // Extend directory by one fresh zeroed cluster
        let last = *chain.last().ok_or("FAT32 directory without a cluster")?;
        let ext_cl = self.free_clusters(1)?[0];
        cbuf.fill(0);
        for (i, lfn) in lfn_entries.iter().enumerate() {
            cbuf[i * 32..(i + 1) * 32].copy_from_slice(lfn);
        }
        let s_off = lfn_entries.len() * 32;
        cbuf[s_off..s_off + 32].copy_from_slice(&short_ent);
        disk.write(self.cluster_disk_byte(ext_cl)?, &cbuf)?;
        self.set_chain(disk, &[ext_cl], true)?;
        self.link(disk, last, ext_cl)
    }

    fn ensure_subdir(
        &self,
        disk: &mut OpenDisk,
        parent_cluster: u32,
        dir_name: &str,
    ) -> Result<u32, &'static str> {
        let entries = self.list_dir_cluster(parent_cluster)?;
        if let Some(existing) = entries
            .into_iter()
            .find(|e| e.name.eq_ignore_ascii_case(dir_name))
        {
            if !existing.is_dir {
                return Err("path component is not a directory");
            }
            return Ok(if existing.first_cluster >= 2 {
                existing.first_cluster
            } else {
                self.root_cluster
            });
        }
        let new_cl = self.free_clusters(1)?[0];
        let mut cbuf = vec![0u8; self.cluster_bytes];
        // "." entry pointing to self
        cbuf[0..11].copy_from_slice(b".          ");
        cbuf[11] = 0x10;
        cbuf[20..22].copy_from_slice(&((new_cl >> 16) as u16).to_le_bytes());
        cbuf[26..28].copy_from_slice(&((new_cl & 0xFFFF) as u16).to_le_bytes());
        // ".." entry pointing to parent (0 when parent is the FAT32 root directory per spec)
        let dotdot_cl = if parent_cluster == self.root_cluster {
            0
        } else {
            parent_cluster
        };
        cbuf[32..43].copy_from_slice(b"..         ");
        cbuf[43] = 0x10;
        cbuf[52..54].copy_from_slice(&((dotdot_cl >> 16) as u16).to_le_bytes());
        cbuf[58..60].copy_from_slice(&((dotdot_cl & 0xFFFF) as u16).to_le_bytes());
        disk.write(self.cluster_disk_byte(new_cl)?, &cbuf)?;
        self.set_chain(disk, &[new_cl], true)?;
        self.append_dir_entry(disk, parent_cluster, dir_name, 0x10, new_cl, 0)?;
        Ok(new_cl)
    }

    /// The new contents are durable at the end. After a power loss the name has the old contents or
    /// the new ones as a whole.
    fn update_or_create_in_dir(
        &self,
        disk: &mut OpenDisk,
        dir_cluster: u32,
        file_name: &str,
        data: &[u8],
    ) -> Result<(), &'static str> {
        let entries = self.list_dir_cluster(dir_cluster)?;
        if let Some(existing) = entries.into_iter().find(|e| e.name.eq_ignore_ascii_case(file_name)) {
            if existing.is_dir {
                return Err("target path is a directory");
            }
            // Write new data into newly allocated clusters first (crash-safe copy-on-write!)
            let new_first = self.write_chain_data(disk, data)?;
            let mut raw = [0u8; 32];
            nvme::read_bytes(self.disk_idx, existing.entry_disk_byte, &mut raw)?;
            raw[20..22].copy_from_slice(&((new_first >> 16) as u16).to_le_bytes());
            raw[26..28].copy_from_slice(&((new_first & 0xFFFF) as u16).to_le_bytes());
            raw[28..32].copy_from_slice(&(data.len() as u32).to_le_bytes());
            commit(disk, [existing.entry_disk_byte], &raw)?;
            // No name uses the old clusters now. A power loss before the next flush of the drive
            // can leave them allocated.
            if existing.first_cluster >= 2 && existing.first_cluster != new_first {
                let _ = self.free_chain(disk, existing.first_cluster, existing.size);
            }
            return Ok(());
        }

        let new_first = self.write_chain_data(disk, data)?;
        self.append_dir_entry(disk, dir_cluster, file_name, 0x20, new_first, data.len() as u32)
    }
}

/// Writes the bytes that make earlier writes visible, such as a directory entry. The earlier
/// writes are durable before it. It is durable at the end.
fn commit(
    disk: &mut OpenDisk,
    places: impl IntoIterator<Item = u64>,
    bytes: &[u8],
) -> Result<(), &'static str> {
    if disk.needs_flush() {
        disk.flush()?;
    }
    for place in places {
        disk.write(place, bytes)?;
    }
    disk.flush()
}

fn format_short_name(raw: &[u8]) -> String {
    let base = core::str::from_utf8(&raw[0..8]).unwrap_or("").trim_end();
    let ext = core::str::from_utf8(&raw[8..11]).unwrap_or("").trim_end();
    if ext.is_empty() {
        String::from(base)
    } else {
        format!("{}.{}", base, ext)
    }
}

fn lfn_checksum(short11: &[u8; 11]) -> u8 {
    let mut sum = 0u8;
    for &b in short11 {
        sum = sum.rotate_right(1).wrapping_add(b);
    }
    sum
}

fn build_lfn_entries(name: &str, short11: &[u8; 11]) -> Vec<[u8; 32]> {
    let mut chars: Vec<u16> = name.encode_utf16().collect();
    let csum = lfn_checksum(short11);
    let n_chunks = (chars.len() + 12) / 13;
    if chars.len() % 13 != 0 {
        chars.push(0x0000);
        while chars.len() % 13 != 0 {
            chars.push(0xFFFF);
        }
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
pub fn init() -> usize {
    let mut mounted = Vec::new();
    let mut data_mounted = Vec::new();
    for p in nvme::gpt_partitions() {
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
    let count = mounted.len();
    unsafe {
        ESP_VOLUMES = mounted;
        DATA_VOLUMES = data_mounted;
    }
    count
}

pub fn data_count() -> usize {
    unsafe { (*(&raw const DATA_VOLUMES)).len() }
}

pub fn data_volume_infos() -> Vec<WritableVolumeInfo> {
    let vols = unsafe { &*(&raw const DATA_VOLUMES) };
    vols.iter()
        .enumerate()
        .map(|(i, v)| WritableVolumeInfo {
            mount: format!("/data{i}"),
            label: v.label.clone(),
            disk_idx: v.disk_idx,
            part_num: v.part_num,
            free_bytes: v.free_bytes().unwrap_or(0),
            total_bytes: v.total_bytes(),
            is_esp: false,
        })
        .collect()
}

pub fn esp_free_bytes() -> Option<u64> {
    let vols = unsafe { &*(&raw const ESP_VOLUMES) };
    vols.first().and_then(|v| v.free_bytes().ok())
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
    let mut s = format!("{} FAT32 ESP(s)", vols.len());
    for (i, v) in vols.iter().enumerate() {
        s.push_str(&format!(" esp{}(nvme{}p{})", i, v.disk_idx, v.part_num));
    }
    if !data.is_empty() {
        s.push_str(&format!(" | {} data:", data.len()));
        for (i, v) in data.iter().enumerate() {
            s.push_str(&format!(" data{}(nvme{}p{})", i, v.disk_idx, v.part_num));
        }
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
        .find(|v| {
            let up = v.label.trim().to_ascii_uppercase();
            matches!(up.as_str(), "CRANOS" | "CRANOS_DATA" | "CRANOSDATA")
        })
        .or_else(|| data.first())
}

fn resolve_esp(raw: &str) -> Result<(&'static Fat32Volume, String), &'static str> {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("/data") {
        let data = unsafe { &*(&raw const DATA_VOLUMES) };
        if data.is_empty() {
            return Err("no FAT32 data volume mounted");
        }
        if rest.is_empty() || rest.starts_with('/') {
            let vol = preferred_data_vol(data).ok_or("no FAT32 data volume mounted")?;
            let clean = if rest.is_empty() { "/" } else { rest };
            return Ok((vol, String::from(clean)));
        }
        let (index, rel) = rest.split_once('/').unwrap_or((rest, "/"));
        if !index.is_empty() && index.bytes().all(|c| c.is_ascii_digit()) {
            let i = index.parse::<usize>().map_err(|_| "invalid data volume index")?;
            let vol = data.get(i).ok_or("data volume index not mounted")?;
            return Ok((vol, String::from(if rel.is_empty() { "/" } else { rel })));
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
            return Ok((vol, String::from(if rel.is_empty() { "/" } else { rel })));
        }
    }
    let rel = trimmed
        .strip_prefix("/esp/")
        .or_else(|| (trimmed == "/esp").then_some("/"))
        .or_else(|| trimmed.strip_prefix("esp0:"))
        .or_else(|| trimmed.strip_prefix("esp:"))
        .unwrap_or(trimmed);
    let clean = if rel.is_empty() { "/" } else { rel };
    Ok((&vols[0], String::from(clean)))
}

pub fn list_dir(path: &str) -> Result<Vec<(String, bool, u32)>, &'static str> {
    let (vol, rel) = resolve_esp(path)?;
    let cluster = match vol.resolve_path(&rel)? {
        None => vol.root_cluster,
        Some(e) => {
            if !e.is_dir {
                return Err("path is not a directory");
            }
            if e.first_cluster >= 2 { e.first_cluster } else { vol.root_cluster }
        }
    };
    let mut items: Vec<(String, bool, u32)> = vol
        .list_dir_cluster(cluster)?
        .into_iter()
        .map(|e| (e.name, e.is_dir, e.size))
        .collect();
    items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    Ok(items)
}

pub fn read_file(path: &str, max_bytes: usize) -> Result<Vec<u8>, &'static str> {
    let (vol, rel) = resolve_esp(path)?;
    let entry = vol.resolve_path(&rel)?.ok_or("cannot read root directory as file")?;
    vol.read_entry_bytes(&entry, max_bytes.min(96 * 1024 * 1024))
}

/// Creates missing directory components along `path` on the target FAT32 volume.
pub fn ensure_dir(path: &str) -> Result<(), &'static str> {
    REVISION.fetch_add(1, Ordering::AcqRel);
    let (vol, rel) = resolve_esp(path)?;
    let trimmed = rel.trim().trim_matches('/');
    if trimmed.is_empty() {
        return Ok(());
    }
    let mut disk = OpenDisk::new(vol.disk_idx)?;
    let mut cur = vol.root_cluster;
    for part in trimmed.split('/').filter(|s| !s.is_empty()) {
        if part == "." || part == ".." {
            return Err("invalid directory component");
        }
        cur = vol.ensure_subdir(&mut disk, cur, part)?;
    }
    Ok(())
}

/// Writes a bounded binary artifact (such as a screenshot or MP4 recording) atomically via
/// copy-on-write cluster allocation without creating `.BAK` duplicates, enforcing a strict
/// post-write free-space reserve and byte-for-byte readback verification.
pub fn write_file_verified(
    path: &str,
    data: &[u8],
    limit: usize,
    min_free_reserve: u64,
) -> Result<String, &'static str> {
    REVISION.fetch_add(1, Ordering::AcqRel);
    if data.len() > limit || data.len() > u32::MAX as usize {
        return Err("FAT32 write exceeds size limit");
    }
    let (vol, rel) = resolve_esp(path)?;
    let trimmed = rel.trim().trim_matches('/');
    if trimmed.is_empty() {
        return Err("invalid empty FAT32 file path");
    }
    let (parent_path, file_name) = match trimmed.rsplit_once('/') {
        Some((p, f)) => (p, f),
        None => ("", trimmed),
    };
    if file_name.is_empty() || file_name == "." || file_name == ".." {
        return Err("invalid FAT32 filename");
    }
    let needed = (data.len() as u64)
        .saturating_add(vol.cluster_bytes as u64 * 4)
        .saturating_add(min_free_reserve);
    if vol.free_bytes()? < needed {
        return Err("insufficient free space above safety reserve");
    }
    let mut disk = OpenDisk::new(vol.disk_idx)?;
    let mut parent_cluster = vol.root_cluster;
    for part in parent_path.split('/').filter(|s| !s.is_empty()) {
        parent_cluster = vol.ensure_subdir(&mut disk, parent_cluster, part)?;
    }
    vol.update_or_create_in_dir(&mut disk, parent_cluster, file_name, data)?;
    let verify = read_complete(path, data.len())?;
    if verify.as_slice() != data {
        return Err("FAT32 write readback verification mismatch");
    }
    Ok(format!("wrote {} bytes to {} with readback verified", data.len(), path))
}

/// Read exactly one bounded file. Never accept a prefix of a larger or damaged file.
pub(crate) fn read_complete(path: &str, limit: usize) -> Result<Vec<u8>, &'static str> {
    let (vol, rel) = resolve_esp(path)?;
    let entry = vol.resolve_path(&rel)?.ok_or(NOT_FOUND)?;
    if entry.size as usize > limit {
        return Err("ESP file exceeds size limit");
    }
    let bytes = vol.read_entry_bytes(&entry, limit)?;
    if bytes.len() != entry.size as usize {
        return Err("truncated ESP file");
    }
    Ok(bytes)
}

/// Safely writes a rescue config file on the mounted FAT32 EFI System Partition.
/// Automatically writes a `<STEM>.BAK` backup copy before overwriting an existing file,
/// uses copy-on-write cluster allocation, and verifies readback byte-for-byte.
pub fn write_file_safe(path: &str, data: &[u8]) -> Result<String, &'static str> {
    replace_verified(path, data, MAX_SAFE_WRITE_BYTES)
}

/// Internal copy-on-write path for a caller that keeps its own previous generation.
/// The public rescue API retains the smaller file limit and automatic backups.
pub(crate) fn replace_verified(path: &str, data: &[u8], limit: usize) -> Result<String, &'static str> {
    // This API owns every FAT mutation. Even a failed write can have
    // touched a directory. A launch must never combine two revisions.
    REVISION.fetch_add(1, Ordering::AcqRel);
    if data.len() > limit || data.len() > u32::MAX as usize {
        return Err("ESP write exceeds size limit");
    }
    let (vol, rel) = resolve_esp(path)?;
    let trimmed = rel.trim().trim_matches('/');
    if trimmed.is_empty() {
        return Err("invalid empty ESP file path");
    }
    let (parent_path, file_name) = match trimmed.rsplit_once('/') {
        Some((p, f)) => (p, f),
        None => ("", trimmed),
    };
    if file_name.is_empty() || file_name == "." || file_name == ".." {
        return Err("invalid ESP filename");
    }
    let parent_cluster = if parent_path.is_empty() {
        vol.root_cluster
    } else {
        let pe = vol
            .resolve_path(parent_path)?
            .ok_or("parent directory not found on ESP")?;
        if !pe.is_dir {
            return Err("parent path is not a directory");
        }
        if pe.first_cluster >= 2 { pe.first_cluster } else { vol.root_cluster }
    };

    let mut disk = OpenDisk::new(vol.disk_idx)?;
    // Automatic `.BAK` backup whenever overwriting an existing file
    let mut backup_note = String::new();
    let existing = vol
        .list_dir_cluster(parent_cluster)?
        .into_iter()
        .find(|e| e.name.eq_ignore_ascii_case(file_name));
    if let Some(ex) = existing {
        if ex.is_dir {
            return Err("cannot overwrite a directory");
        }
        if ex.size <= MAX_SAFE_WRITE_BYTES as u32 {
            let old_bytes = vol.read_entry_bytes(&ex, MAX_SAFE_WRITE_BYTES)?;
            let bak_name = make_backup_name(file_name);
            if !bak_name.eq_ignore_ascii_case(file_name) {
                vol.update_or_create_in_dir(&mut disk, parent_cluster, &bak_name, &old_bytes)?;
                backup_note = format!(" (backup saved to {} [{} B])", bak_name, old_bytes.len());
            }
        }
    }

    vol.update_or_create_in_dir(&mut disk, parent_cluster, file_name, data)?;

    // Readback verification to guarantee exact NVMe persistence
    let verify = read_complete(path, data.len())?;
    if verify.as_slice() != data {
        return Err("ESP write readback verification mismatch");
    }
    Ok(format!(
        "wrote {} bytes to ESP '{}' with readback verified{}",
        data.len(),
        rel,
        backup_note
    ))
}
