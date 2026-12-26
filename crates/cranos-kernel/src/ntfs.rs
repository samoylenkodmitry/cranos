//! Bare-metal read-only NTFS filesystem driver over NVMe for Windows rescue & recovery.
//!
//! Auto-mounts GPT `Windows/NTFS` partitions directly over NVMe DMA:
//! - Parses NTFS VBR/BPB, fragmented `$MFT` data runs, and USA multi-sector fixups
//! - Reads `$INDEX_ROOT` and `$INDEX_ALLOCATION` directory B-trees (deduplicating DOS 8.3 aliases)
//! - Streams both resident and non-resident (including sparse) `$DATA` files for range pulls & text inspection.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::kprintln;
use crate::nvme;
use cranos_runtime::file_ops::rules::{self, Hiberfile};
use cranos_runtime::fs_hotpath::{
    NtfsAttrIter, NtfsDataRun as DataRun, NtfsDataRunIter, apply_ntfs_usa_fixup,
    decode_ntfs_data_runs_into, decode_utf16le_fast, ntfs_index_find_child,
    ntfs_non_resident_run_slice, ntfs_resident_payload, utf16le_eq_ascii,
};
use cranos_runtime::windows_disk::{self, WindowsDisk};

const ATTR_ATTRIBUTE_LIST: u32 = 0x20;
const ATTR_VOLUME_NAME: u32 = 0x60;
const ATTR_VOLUME_INFORMATION: u32 = 0x70;
const ATTR_DATA: u32 = 0x80;
const ATTR_INDEX_ROOT: u32 = 0x90;
const ATTR_INDEX_ALLOCATION: u32 = 0xA0;
const ROOT_MFT_REC: u64 = 5;
const LOG_MFT_REC: u64 = 2;
const VOLUME_MFT_REC: u64 = 3;

/// A disk with an NTFS volume.
pub trait Disk {
    fn read(&self, at: u64, to: &mut [u8]) -> Result<(), &'static str>;
}

/// The number of an NVMe disk.
impl Disk for usize {
    fn read(&self, at: u64, to: &mut [u8]) -> Result<(), &'static str> {
        nvme::read_bytes(*self, at, to)
    }
}

#[derive(Clone)]
struct NtfsVolume<D = usize> {
    disk_idx: D,
    part_num: usize,
    part_byte_start: u64,
    cluster_size: usize,
    mft_record_size: usize,
    index_block_size: usize,
    mft_runs: Vec<DataRun>,
    label: String,
}

#[derive(Clone, Debug)]
pub struct NtfsDirEntry {
    pub name: String,
    pub is_dir: bool,
    pub size: u64,
}

static mut NTFS_VOLUMES: Vec<NtfsVolume> = Vec::new();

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

#[inline]
fn is_index_attr_name(name_utf16le: &[u8]) -> bool {
    name_utf16le.is_empty() || utf16le_eq_ascii(name_utf16le, "$I30")
}

impl<D: Disk> NtfsVolume<D> {
    fn read_runs_iter(
        &self,
        runs: impl Iterator<Item = DataRun>,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<(), &'static str> {
        let mut rem_skip = offset;
        let mut written = 0usize;
        let csz = self.cluster_size as u64;
        for run in runs {
            if written >= dst.len() {
                break;
            }
            let run_bytes = run.clusters.saturating_mul(csz);
            if rem_skip >= run_bytes {
                rem_skip -= run_bytes;
                continue;
            }
            let in_run_off = rem_skip;
            rem_skip = 0;
            let avail = (run_bytes - in_run_off).min((dst.len() - written) as u64) as usize;
            if let Some(lcn) = run.lcn {
                let disk_off = self.part_byte_start + lcn.saturating_mul(csz) + in_run_off;
                self.disk_idx
                    .read(disk_off, &mut dst[written..written + avail])?;
            } else {
                dst[written..written + avail].fill(0);
            }
            written += avail;
        }
        if written < dst.len() {
            dst[written..].fill(0);
        }
        Ok(())
    }

    fn read_runs_range(&self, runs: &[DataRun], offset: u64, dst: &mut [u8]) -> Result<(), &'static str> {
        self.read_runs_iter(runs.iter().copied(), offset, dst)
    }

    fn read_mft_record_into(&self, rec_num: u64, buf: &mut [u8]) -> Result<(), &'static str> {
        let byte_off = rec_num.saturating_mul(self.mft_record_size as u64);
        self.read_runs_range(&self.mft_runs, byte_off, buf)?;
        apply_ntfs_usa_fixup(buf, b"FILE")
    }

    fn read_mft_record(&self, rec_num: u64) -> Result<Vec<u8>, &'static str> {
        let mut buf = vec![0u8; self.mft_record_size];
        self.read_mft_record_into(rec_num, &mut buf)?;
        Ok(buf)
    }

    fn parse_attr_list_bytes(list_bytes: &[u8], base_num: u64, target_type: u32, extra: &mut Vec<u64>) {
        let mut o = 0usize;
        while o + 26 <= list_bytes.len() {
            let ety = le32(list_bytes, o);
            let elen = le16(list_bytes, o + 4) as usize;
            if elen < 26 || o + elen > list_bytes.len() {
                break;
            }
            if ety == target_type {
                let mref = le64(list_bytes, o + 16) & 0x0000_FFFF_FFFF_FFFF;
                if mref != base_num && !extra.contains(&mref) && extra.len() < 32 {
                    extra.push(mref);
                }
            }
            o += elen;
        }
    }

    /// Collects child MFT references from an optional `$ATTRIBUTE_LIST` (`0x20`) matching `target_type`.
    fn attr_list_extra_records(&self, base_rec: &[u8], base_num: u64, target_type: u32) -> Vec<u64> {
        let mut extra = Vec::new();
        for a in NtfsAttrIter::new(base_rec) {
            if a.attr_type != ATTR_ATTRIBUTE_LIST {
                continue;
            }
            if let Some(res) = ntfs_resident_payload(&a) {
                Self::parse_attr_list_bytes(res, base_num, target_type, &mut extra);
            } else if let Some((run_bytes, sz)) = ntfs_non_resident_run_slice(&a) {
                let take = (sz as usize).min(65536);
                let mut b = vec![0u8; take];
                if self
                    .read_runs_iter(NtfsDataRunIter::new(run_bytes), 0, &mut b)
                    .is_ok()
                {
                    Self::parse_attr_list_bytes(&b, base_num, target_type, &mut extra);
                }
            }
        }
        extra
    }

    fn parse_index_node_entries(
        node: &[u8],
        out: &mut Vec<(u64, u8, NtfsDirEntry)>,
        hide_meta: bool,
    ) {
        if node.len() < 16 {
            return;
        }
        let entries_off = le32(node, 0) as usize;
        let total_sz = (le32(node, 4) as usize).min(node.len());
        let mut pos = entries_off;
        while pos + 16 <= total_sz {
            let e = &node[pos..total_sz];
            let mft_ref = le64(e, 0) & 0x0000_FFFF_FFFF_FFFF;
            let entry_len = le16(e, 8) as usize;
            let key_len = le16(e, 10) as usize;
            let flags = le32(e, 12);
            if entry_len < 16 || pos + entry_len > total_sz {
                break;
            }
            if (flags & 0x02) != 0 {
                break; // INDEX_ENTRY_END
            }
            if key_len >= 66 && 16 + key_len <= entry_len {
                let k = &e[16..16 + key_len];
                let real_size = le64(k, 48);
                let file_flags = le32(k, 56);
                let fn_len = k[64] as usize;
                let ns = k[65]; // 0=POSIX, 1=Win32, 2=DOS, 3=Win32+DOS
                if fn_len > 0 && 66 + fn_len * 2 <= k.len() {
                    let raw_name = &k[66..66 + fn_len * 2];
                    let starts_dollar = raw_name[0] == b'$' && raw_name[1] == 0;
                    let is_dot = fn_len == 1 && raw_name[0] == b'.' && raw_name[1] == 0;
                    let skip_meta = hide_meta && (mft_ref < 16 || starts_dollar);
                    if !is_dot && !skip_meta {
                        if let Some(slot) = out.iter_mut().find(|x| x.0 == mft_ref) {
                            if slot.1 == 2 && ns != 2 {
                                let name = decode_utf16le_fast(raw_name);
                                if !name.is_empty() {
                                    let is_dir = (file_flags & 0x1000_0000) != 0;
                                    *slot = (
                                        mft_ref,
                                        ns,
                                        NtfsDirEntry {
                                            name,
                                            is_dir,
                                            size: real_size,
                                        },
                                    );
                                }
                            }
                        } else {
                            let name = decode_utf16le_fast(raw_name);
                            if !name.is_empty() {
                                let is_dir = (file_flags & 0x1000_0000) != 0;
                                out.push((
                                    mft_ref,
                                    ns,
                                    NtfsDirEntry {
                                        name,
                                        is_dir,
                                        size: real_size,
                                    },
                                ));
                            }
                        }
                    }
                }
            }
            pos += entry_len;
        }
    }

    /// Zero-String child lookup inside one NTFS directory, stopping on the first matching block.
    fn find_child_mft(&self, mft_num: u64, target: &str) -> Result<Option<(u64, bool)>, &'static str> {
        let mut stack_rec = [0u8; 1024];
        let mut heap_rec = Vec::new();
        let base_rec: &[u8] = if self.mft_record_size <= stack_rec.len() {
            let slice = &mut stack_rec[..self.mft_record_size];
            self.read_mft_record_into(mft_num, slice)?;
            slice
        } else {
            heap_rec.resize(self.mft_record_size, 0);
            self.read_mft_record_into(mft_num, &mut heap_rec)?;
            &heap_rec
        };
        if (le16(base_rec, 22) & 0x02) == 0 {
            return Err("NTFS path is not a directory");
        }
        let hide_meta = mft_num == ROOT_MFT_REC;
        let mut alloc_runs: Vec<DataRun> = Vec::new();
        let mut alloc_size = 0u64;

        for a in NtfsAttrIter::new(base_rec) {
            if a.attr_type == ATTR_INDEX_ROOT && is_index_attr_name(a.name_utf16le) {
                if let Some(p) = ntfs_resident_payload(&a)
                    && p.len() > 16
                    && let Some(hit) = ntfs_index_find_child(&p[16..], target, hide_meta)
                {
                    return Ok(Some(hit));
                }
            } else if a.attr_type == ATTR_INDEX_ALLOCATION && is_index_attr_name(a.name_utf16le)
                && let Some((run_bytes, sz)) = ntfs_non_resident_run_slice(&a)
            {
                decode_ntfs_data_runs_into(run_bytes, &mut alloc_runs);
                alloc_size = alloc_size.max(sz);
            }
        }

        let extra_ids = self.attr_list_extra_records(base_rec, mft_num, ATTR_INDEX_ALLOCATION);
        if !extra_ids.is_empty() {
            let mut extra_buf = vec![0u8; self.mft_record_size];
            for extra_id in extra_ids {
                if self.read_mft_record_into(extra_id, &mut extra_buf).is_err() {
                    continue;
                }
                for a in NtfsAttrIter::new(&extra_buf) {
                    if a.attr_type == ATTR_INDEX_ROOT && is_index_attr_name(a.name_utf16le) {
                        if let Some(p) = ntfs_resident_payload(&a)
                            && p.len() > 16
                            && let Some(hit) = ntfs_index_find_child(&p[16..], target, hide_meta)
                        {
                            return Ok(Some(hit));
                        }
                    } else if a.attr_type == ATTR_INDEX_ALLOCATION
                        && is_index_attr_name(a.name_utf16le)
                        && let Some((run_bytes, sz)) = ntfs_non_resident_run_slice(&a)
                    {
                        decode_ntfs_data_runs_into(run_bytes, &mut alloc_runs);
                        alloc_size = alloc_size.max(sz);
                    }
                }
            }
        }

        if !alloc_runs.is_empty() {
            let total_run_bytes: u64 = alloc_runs
                .iter()
                .map(|r| r.clusters.saturating_mul(self.cluster_size as u64))
                .sum();
            let eff_bytes = if alloc_size > 0 {
                alloc_size.min(total_run_bytes)
            } else {
                total_run_bytes
            };
            let max_blocks = ((eff_bytes as usize) / self.index_block_size).min(512);
            let mut blk = vec![0u8; self.index_block_size];
            for bi in 0..max_blocks {
                let off = (bi as u64) * (self.index_block_size as u64);
                if self.read_runs_range(&alloc_runs, off, &mut blk).is_err() {
                    break;
                }
                if &blk[0..4] != b"INDX" {
                    continue;
                }
                if apply_ntfs_usa_fixup(&mut blk, b"INDX").is_ok()
                    && blk.len() > 24
                    && let Some(hit) = ntfs_index_find_child(&blk[24..], target, hide_meta)
                {
                    return Ok(Some(hit));
                }
            }
        }
        Ok(None)
    }

    fn list_dir_mft(&self, mft_num: u64) -> Result<Vec<NtfsDirEntry>, &'static str> {
        let base_rec = self.read_mft_record(mft_num)?;
        if (le16(&base_rec, 22) & 0x02) == 0 {
            return Err("NTFS path is not a directory");
        }
        let hide_meta = mft_num == ROOT_MFT_REC;
        let mut raw_entries: Vec<(u64, u8, NtfsDirEntry)> = Vec::new();
        let mut alloc_runs: Vec<DataRun> = Vec::new();
        let mut alloc_size = 0u64;

        let mut recs = vec![base_rec];
        for extra_id in self.attr_list_extra_records(&recs[0], mft_num, ATTR_INDEX_ALLOCATION) {
            if let Ok(r) = self.read_mft_record(extra_id) {
                recs.push(r);
            }
        }
        for rec in &recs {
            for a in NtfsAttrIter::new(rec) {
                if a.attr_type == ATTR_INDEX_ROOT && is_index_attr_name(a.name_utf16le) {
                    if let Some(p) = ntfs_resident_payload(&a)
                        && p.len() > 16
                    {
                        Self::parse_index_node_entries(&p[16..], &mut raw_entries, hide_meta);
                    }
                } else if a.attr_type == ATTR_INDEX_ALLOCATION && is_index_attr_name(a.name_utf16le)
                    && let Some((run_bytes, sz)) = ntfs_non_resident_run_slice(&a)
                {
                    decode_ntfs_data_runs_into(run_bytes, &mut alloc_runs);
                    alloc_size = alloc_size.max(sz);
                }
            }
        }

        if !alloc_runs.is_empty() {
            let total_run_bytes: u64 = alloc_runs
                .iter()
                .map(|r| r.clusters.saturating_mul(self.cluster_size as u64))
                .sum();
            let eff_bytes = if alloc_size > 0 {
                alloc_size.min(total_run_bytes)
            } else {
                total_run_bytes
            };
            let max_blocks = ((eff_bytes as usize) / self.index_block_size).min(512);
            let mut blk = vec![0u8; self.index_block_size];
            for bi in 0..max_blocks {
                let off = (bi as u64) * (self.index_block_size as u64);
                if self.read_runs_range(&alloc_runs, off, &mut blk).is_err() {
                    break;
                }
                if &blk[0..4] != b"INDX" {
                    continue;
                }
                if apply_ntfs_usa_fixup(&mut blk, b"INDX").is_ok() && blk.len() > 24 {
                    Self::parse_index_node_entries(&blk[24..], &mut raw_entries, hide_meta);
                }
                if raw_entries.len() >= 4096 {
                    break;
                }
            }
        }

        let mut items: Vec<NtfsDirEntry> = raw_entries.into_iter().map(|(_, _, e)| e).collect();
        items.sort_by(|a, b| b.is_dir.cmp(&a.is_dir).then_with(|| a.name.cmp(&b.name)));
        Ok(items)
    }

    fn resolve_path(&self, rel: &str) -> Result<(u64, bool), &'static str> {
        let trimmed = rel.trim().trim_matches('/');
        if trimmed.is_empty() {
            return Ok((ROOT_MFT_REC, true));
        }
        let mut cur = ROOT_MFT_REC;
        let mut parts = trimmed.split('/').filter(|s| !s.is_empty()).peekable();
        while let Some(part) = parts.next() {
            let (mft_ref, is_dir) = self
                .find_child_mft(cur, part)?
                .ok_or("path not found on NTFS volume")?;
            if parts.peek().is_none() {
                return Ok((mft_ref, is_dir));
            }
            if !is_dir {
                return Err("parent component is not a directory");
            }
            cur = mft_ref;
        }
        Ok((cur, true))
    }

    fn hiberfile(&self) -> Hiberfile {
        let Ok(found) = self.find_child_mft(ROOT_MFT_REC, rules::HIBERFILE) else {
            return Hiberfile::Unknown;
        };
        let Some((mft_ref, _)) = found else {
            return Hiberfile::Missing;
        };
        match self.read_file_range_mft(mft_ref, 0, rules::HIBERFILE_BYTES) {
            Ok((start, size)) => Hiberfile::Found(size, start),
            Err(_) => Hiberfile::Unknown,
        }
    }

    fn read_file_range_mft_capped(
        &self,
        mft_num: u64,
        offset: u64,
        max_len: usize,
    ) -> Result<(Vec<u8>, u64), &'static str> {
        let base_rec = self.read_mft_record(mft_num)?;
        if (le16(&base_rec, 22) & 0x02) != 0 {
            return Err("cannot read NTFS directory as file");
        }
        let mut recs = vec![base_rec];
        for extra_id in self.attr_list_extra_records(&recs[0], mft_num, ATTR_DATA) {
            if let Ok(r) = self.read_mft_record(extra_id) {
                recs.push(r);
            }
        }

        let mut all_runs: Vec<DataRun> = Vec::new();
        let mut total_size: Option<u64> = None;

        for rec in &recs {
            for a in NtfsAttrIter::new(rec) {
                if a.attr_type != ATTR_DATA || !a.name_utf16le.is_empty() {
                    continue;
                }
                if let Some(res) = ntfs_resident_payload(&a) {
                    let tot = res.len() as u64;
                    let st = (offset as usize).min(res.len());
                    let en = st.saturating_add(max_len).min(res.len());
                    return Ok((res[st..en].to_vec(), tot));
                }
                if let Some((run_bytes, real_sz)) = ntfs_non_resident_run_slice(&a) {
                    if total_size.is_none() || real_sz > total_size.unwrap_or(0) {
                        total_size = Some(real_sz);
                    }
                    decode_ntfs_data_runs_into(run_bytes, &mut all_runs);
                }
            }
        }

        let Some(file_size) = total_size else {
            return Err("NTFS file has no unnamed $DATA stream");
        };
        if offset >= file_size || max_len == 0 {
            return Ok((Vec::new(), file_size));
        }
        let avail = (file_size - offset).min(max_len as u64) as usize;
        let mut out = vec![0u8; avail];
        self.read_runs_range(&all_runs, offset, &mut out)?;
        Ok((out, file_size))
    }

    fn read_file_range_mft(
        &self,
        mft_num: u64,
        offset: u64,
        max_len: usize,
    ) -> Result<(Vec<u8>, u64), &'static str> {
        self.read_file_range_mft_capped(mft_num, offset, max_len.min(4 * 1024 * 1024))
    }
}

/// The places of a file on its disk, for a small change inside the file.
pub struct Places {
    /// The start on the disk and the length of each part, in the order of the file.
    pub parts: Vec<(u64, u64)>,
    pub size: u64,
}

/// Finds a file on the volume that starts at `part_byte_start`. `None` means that no such file is there.
/// A file that Windows packs or encrypts has no places.
pub fn places<D: Disk>(disk: D, part_byte_start: u64, path: &str) -> Result<Option<Places>, &'static str> {
    const SPECIAL: &str = "Windows keeps this file in a special form";
    let Some(volume) = try_mount_ntfs(disk, 0, part_byte_start) else { return Ok(None) };
    let Ok((record, false)) = volume.resolve_path(path) else { return Ok(None) };
    let mut records = vec![volume.read_mft_record(record)?];
    for other in volume.attr_list_extra_records(&records[0], record, ATTR_DATA) {
        records.push(volume.read_mft_record(other)?);
    }
    let mut places = Places { parts: Vec::new(), size: 0 };
    for attr in records.iter().flat_map(|record| NtfsAttrIter::new(record)) {
        if attr.attr_type != ATTR_DATA || !attr.name_utf16le.is_empty() {
            continue;
        }
        // The flags name packed, encrypted and sparse files.
        let (run_bytes, size) = ntfs_non_resident_run_slice(&attr)
            .filter(|_| le16(attr.raw, 12) == 0)
            .ok_or(SPECIAL)?;
        places.size = places.size.max(size);
        let cluster = volume.cluster_size as u64;
        for run in NtfsDataRunIter::new(run_bytes) {
            places
                .parts
                .push((part_byte_start + run.lcn.ok_or(SPECIAL)? * cluster, run.clusters * cluster));
        }
    }
    Ok(Some(places))
}

fn try_mount_ntfs<D: Disk>(disk_idx: D, part_num: usize, part_byte_start: u64) -> Option<NtfsVolume<D>> {
    let mut vbr = [0u8; 512];
    disk_idx.read(part_byte_start, &mut vbr).ok()?;
    if &vbr[3..11] != b"NTFS    " {
        return None;
    }
    let bytes_per_sec = le16(&vbr, 11) as usize;
    let secs_per_clus = vbr[13] as usize;
    if !(512..=4096).contains(&bytes_per_sec)
        || !bytes_per_sec.is_power_of_two()
        || secs_per_clus == 0
        || !secs_per_clus.is_power_of_two()
    {
        return None;
    }
    let cluster_size = bytes_per_sec * secs_per_clus;
    let mft_lcn = le64(&vbr, 48);
    if mft_lcn == 0 {
        return None;
    }
    let raw_mft_sz = vbr[64] as i8;
    let mft_record_size = if raw_mft_sz > 0 {
        (raw_mft_sz as usize) * cluster_size
    } else if raw_mft_sz < 0 && raw_mft_sz >= -16 {
        1usize << ((-raw_mft_sz) as u32)
    } else {
        1024
    };
    let raw_idx_sz = vbr[68] as i8;
    let index_block_size = if raw_idx_sz > 0 {
        (raw_idx_sz as usize) * cluster_size
    } else if raw_idx_sz < 0 && raw_idx_sz >= -16 {
        1usize << ((-raw_idx_sz) as u32)
    } else {
        4096
    };
    if !(512..=16384).contains(&mft_record_size) || !(512..=65536).contains(&index_block_size) {
        return None;
    }

    // Bootstrap by reading MFT record 0 directly from `mft_lcn` to parse the full `$MFT` runlist
    let mut mft0 = vec![0u8; mft_record_size];
    let mft0_off = part_byte_start + mft_lcn.saturating_mul(cluster_size as u64);
    disk_idx.read(mft0_off, &mut mft0).ok()?;
    apply_ntfs_usa_fixup(&mut mft0, b"FILE").ok()?;

    let mut mft_runs = Vec::new();
    for a in NtfsAttrIter::new(&mft0) {
        if a.attr_type == ATTR_DATA
            && a.name_utf16le.is_empty()
            && let Some((run_bytes, _)) = ntfs_non_resident_run_slice(&a)
        {
            decode_ntfs_data_runs_into(run_bytes, &mut mft_runs);
            break;
        }
    }
    if mft_runs.is_empty() {
        // Fallback linear extent covering at least first 64 MFT records
        mft_runs.push(DataRun {
            lcn: Some(mft_lcn),
            clusters: 64,
        });
    }

    let mut vol = NtfsVolume {
        disk_idx,
        part_num,
        part_byte_start,
        cluster_size,
        mft_record_size,
        index_block_size,
        mft_runs,
        label: String::new(),
    };

    // Optional volume label from `$Volume` (MFT record 3, `$VOLUME_NAME` 0x60)
    if let Ok(vrec) = vol.read_mft_record(VOLUME_MFT_REC) {
        for a in NtfsAttrIter::new(&vrec) {
            if a.attr_type == ATTR_VOLUME_NAME
                && let Some(p) = ntfs_resident_payload(&a)
            {
                vol.label = decode_utf16le_fast(p);
                break;
            }
        }
    }
    Some(vol)
}

/// Discovers and mounts all read-only NTFS partitions across NVMe GPT disks.
pub fn init() -> usize {
    let mut mounted = Vec::new();
    for p in nvme::gpt_partitions() {
        if p.kind == "Windows/NTFS" || p.kind == "Win Recovery" {
            let start_byte = p.start_lba.saturating_mul(p.sector_size as u64);
            if let Some(v) = try_mount_ntfs(p.disk_idx, p.part_num, start_byte) {
                kprintln!(
                    "[ntfs] Mounted ntfs{} (nvme{}p{}, clus={}B, mft_rec={}B, runs={}, label='{}')",
                    mounted.len(),
                    v.disk_idx,
                    v.part_num,
                    v.cluster_size,
                    v.mft_record_size,
                    v.mft_runs.len(),
                    v.label
                );
                mounted.push(v);
            }
        }
    }
    let count = mounted.len();
    unsafe {
        NTFS_VOLUMES = mounted;
    }
    count
}

/// Number of the volume on this partition.
pub fn volume_at(disk_idx: usize, part_num: usize) -> Option<usize> {
    let vols = unsafe { &*(&raw const NTFS_VOLUMES) };
    vols.iter().position(|v| v.disk_idx == disk_idx && v.part_num == part_num)
}

/// Reads the start of the hibernation file on this partition.
pub fn hiberfile(disk_idx: usize, part_num: usize) -> Hiberfile {
    let vols = unsafe { &*(&raw const NTFS_VOLUMES) };
    volume_at(disk_idx, part_num).and_then(|index| vols.get(index)).map_or(Hiberfile::Unknown, NtfsVolume::hiberfile)
}

/// What Windows left on the volume at this place of an NVMe disk. The list of the volumes knows only
/// partitions with a type of Windows, so this function opens the volume itself.
pub fn windows_disk<D: Disk>(disk_idx: D, part_num: usize, byte_start: u64) -> WindowsDisk {
    let Some(vol) = try_mount_ntfs(disk_idx, part_num, byte_start) else { return WindowsDisk::Unknown };
    let flags = vol.read_mft_record(VOLUME_MFT_REC).ok().and_then(|record| {
        let info = NtfsAttrIter::new(&record).find(|attr| attr.attr_type == ATTR_VOLUME_INFORMATION)?;
        ntfs_resident_payload(&info).filter(|info| info.len() >= 12).map(|info| le16(info, 10))
    });
    let log = vol.read_file_range_mft(LOG_MFT_REC, 0, windows_disk::LOG_BYTES).ok().map(|(bytes, _)| bytes);
    WindowsDisk::new(flags, log.as_deref(), &vol.hiberfile())
}

/// The two pages that Windows writes again at each start and at each end of its work with a volume. They
/// have a number that only grows.
pub fn restart_pages<D: Disk>(disk: D, part_byte_start: u64) -> Option<Vec<u8>> {
    let volume = try_mount_ntfs(disk, 0, part_byte_start)?;
    volume.read_file_range_mft(LOG_MFT_REC, 0, windows_disk::LOG_BYTES).ok().map(|(bytes, _)| bytes)
}

pub fn volume_count() -> usize {
    unsafe { (*(&raw const NTFS_VOLUMES)).len() }
}

pub fn summary_line() -> String {
    let vols = unsafe { &*(&raw const NTFS_VOLUMES) };
    if vols.is_empty() {
        return String::from("no NTFS volumes");
    }
    let mut s = format!("{} NTFS vol(s):", vols.len());
    for (i, v) in vols.iter().enumerate() {
        if v.label.is_empty() {
            s.push_str(&format!(" ntfs{}(nvme{}p{})", i, v.disk_idx, v.part_num));
        } else {
            s.push_str(&format!(" ntfs{}('{}',nvme{}p{})", i, v.label, v.disk_idx, v.part_num));
        }
    }
    s
}

fn parse_ntfs_path(raw: &str) -> Result<(Option<usize>, &str), &'static str> {
    let mut t = raw.trim();
    if t == "/ntfs" || t == "/ntfs/" || t == "ntfs" || t == "ntfs:" {
        return Ok((None, "/"));
    }
    if let Some(sub) = t.strip_prefix("/ntfs/") {
        if sub.starts_with("ntfs") {
            t = sub;
        }
    }
    let after = t
        .strip_prefix("/ntfs")
        .or_else(|| t.strip_prefix("ntfs"))
        .ok_or("NTFS paths must start with /ntfs0/... or ntfs0:/...")?;
    let mut digits = 0usize;
    for b in after.bytes() {
        if b.is_ascii_digit() {
            digits += 1;
        } else {
            break;
        }
    }
    if digits == 0 {
        return Ok((Some(0), after.trim_start_matches(':')));
    }
    let vol_idx = after[..digits].parse::<usize>().map_err(|_| "invalid NTFS volume index")?;
    let rest = after[digits..].trim_start_matches(':');
    let rel = if rest.is_empty() { "/" } else { rest };
    Ok((Some(vol_idx), rel))
}

pub fn list_dir(path: &str) -> Result<Vec<NtfsDirEntry>, &'static str> {
    let vols = unsafe { &*(&raw const NTFS_VOLUMES) };
    if vols.is_empty() {
        return Err("no NTFS volumes mounted");
    }
    let (vol_opt, rel) = parse_ntfs_path(path)?;
    let Some(idx) = vol_opt else {
        // List virtual `/ntfs` root showing mounted NTFS partitions
        return Ok(vols
            .iter()
            .enumerate()
            .map(|(i, v)| NtfsDirEntry {
                name: if v.label.is_empty() {
                    format!("ntfs{}", i)
                } else {
                    format!("ntfs{} ({})", i, v.label)
                },
                is_dir: true,
                size: 0,
            })
            .collect());
    };
    let vol = vols.get(idx).ok_or("NTFS volume index out of range")?;
    let (mft_ref, is_dir) = vol.resolve_path(rel)?;
    if !is_dir {
        return Err("NTFS path is not a directory");
    }
    vol.list_dir_mft(mft_ref)
}

pub fn read_file_range(path: &str, offset: u64, max_len: usize) -> Result<(Vec<u8>, u64), &'static str> {
    let vols = unsafe { &*(&raw const NTFS_VOLUMES) };
    if vols.is_empty() {
        return Err("no NTFS volumes mounted");
    }
    let (vol_opt, rel) = parse_ntfs_path(path)?;
    let idx = vol_opt.ok_or("specify /ntfs0/... file path")?;
    let vol = vols.get(idx).ok_or("NTFS volume index out of range")?;
    let (mft_ref, is_dir) = vol.resolve_path(rel)?;
    if is_dir {
        return Err("cannot read NTFS directory as file");
    }
    vol.read_file_range_mft(mft_ref, offset, max_len)
}

/// Reads up to `max_bytes` of a regular NTFS file directly into one destination buffer without
/// repeated MFT lookups or 4 MiB temporary chunk copies. Returns `(bytes, total_file_size)`.
pub fn read_file_all(path: &str, max_bytes: usize) -> Result<(Vec<u8>, u64), &'static str> {
    let vols = unsafe { &*(&raw const NTFS_VOLUMES) };
    if vols.is_empty() {
        return Err("no NTFS volumes mounted");
    }
    let (vol_opt, rel) = parse_ntfs_path(path)?;
    let idx = vol_opt.ok_or("specify /ntfs0/... file path")?;
    let vol = vols.get(idx).ok_or("NTFS volume index out of range")?;
    let (mft_ref, is_dir) = vol.resolve_path(rel)?;
    if is_dir {
        return Err("cannot read NTFS directory as file");
    }
    vol.read_file_range_mft_capped(mft_ref, 0, max_bytes)
}

pub fn read_text_file(
    path: &str,
    start_line: usize,
    max_lines: usize,
    max_bytes: usize,
) -> Result<String, &'static str> {
    let (raw, total) = read_file_range(path, 0, 128 * 1024)?;
    let text = String::from_utf8_lossy(&raw);
    let skip = start_line.saturating_sub(1);
    let mut out = format!("NTFS file {} ({} B):\n", path, total);
    for (idx, line) in text.lines().skip(skip).take(max_lines.clamp(1, 200)).enumerate() {
        let next = format!("{}: {}\n", skip + idx + 1, line);
        if out.len() + next.len() > max_bytes.max(512) {
            out.push_str("... [truncated]\n");
            break;
        }
        out.push_str(&next);
    }
    Ok(out)
}
