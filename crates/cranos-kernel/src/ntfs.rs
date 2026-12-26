//! Bare-metal read-only NTFS filesystem driver over NVMe for Windows rescue & recovery.
//!
//! Auto-mounts GPT `Windows/NTFS` partitions directly over NVMe DMA:
//! - Parses NTFS VBR/BPB, fragmented `$MFT` data runs, and USA multi-sector fixups
//! - Reads `$INDEX_ROOT` and `$INDEX_ALLOCATION` directory B-trees (deduplicating DOS 8.3 aliases)
//! - Streams both resident and non-resident (including sparse) `$DATA` files for range pulls & text inspection.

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
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::{
    NtfsExtraRecordIds, ntfs_parse_attr_list_into, write_ntfs_root_entry_name_into,
};
use cranos_runtime::storage_fs_hotpath::{
    NtfsIndexEntryIter, TextPreviewWindow, parse_ntfs_volume_path, write_ntfs_summary_line_into,
    write_ntfs_text_preview_into,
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

    /// Collects child MFT references from an optional `$ATTRIBUTE_LIST` (`0x20`) matching `target_type`.
    fn attr_list_extra_records(&self, base_rec: &[u8], base_num: u64, target_type: u32) -> NtfsExtraRecordIds {
        let mut extra = NtfsExtraRecordIds::new();
        for a in NtfsAttrIter::new(base_rec) {
            if a.attr_type != ATTR_ATTRIBUTE_LIST {
                continue;
            }
            if let Some(res) = ntfs_resident_payload(&a) {
                ntfs_parse_attr_list_into(res, base_num, target_type, &mut extra);
            } else if let Some((run_bytes, sz)) = ntfs_non_resident_run_slice(&a) {
                let take = (sz as usize).min(65536);
                let mut stack_buf = [0u8; 4096];
                if take <= stack_buf.len() {
                    if self
                        .read_runs_iter(NtfsDataRunIter::new(run_bytes), 0, &mut stack_buf[..take])
                        .is_ok()
                    {
                        ntfs_parse_attr_list_into(&stack_buf[..take], base_num, target_type, &mut extra);
                    }
                } else {
                    let mut b = vec![0u8; take];
                    if self
                        .read_runs_iter(NtfsDataRunIter::new(run_bytes), 0, &mut b)
                        .is_ok()
                    {
                        ntfs_parse_attr_list_into(&b, base_num, target_type, &mut extra);
                    }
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
        for item in NtfsIndexEntryIter::new(node, hide_meta) {
            if let Some(slot) = out.iter_mut().find(|x| x.0 == item.mft_ref) {
                if slot.1 == 2 && item.namespace != 2 {
                    let name = decode_utf16le_fast(item.raw_name_utf16le);
                    if !name.is_empty() {
                        *slot = (
                            item.mft_ref,
                            item.namespace,
                            NtfsDirEntry {
                                name,
                                is_dir: item.is_dir,
                                size: item.real_size,
                            },
                        );
                    }
                }
            } else {
                let name = decode_utf16le_fast(item.raw_name_utf16le);
                if !name.is_empty() {
                    out.push((
                        item.mft_ref,
                        item.namespace,
                        NtfsDirEntry {
                            name,
                            is_dir: item.is_dir,
                            size: item.real_size,
                        },
                    ));
                }
            }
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
            let mut extra_stack = [0u8; 1024];
            let mut extra_heap = if self.mft_record_size > extra_stack.len() {
                vec![0u8; self.mft_record_size]
            } else {
                Vec::new()
            };
            let extra_buf = if self.mft_record_size <= extra_stack.len() {
                &mut extra_stack[..self.mft_record_size]
            } else {
                &mut extra_heap[..self.mft_record_size]
            };
            for &extra_id in extra_ids.as_slice() {
                if self.read_mft_record_into(extra_id, extra_buf).is_err() {
                    continue;
                }
                for a in NtfsAttrIter::new(extra_buf) {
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
            let mut stack_blk = [0u8; 4096];
            let mut heap_blk = if self.index_block_size > stack_blk.len() {
                vec![0u8; self.index_block_size]
            } else {
                Vec::new()
            };
            let blk = if self.index_block_size <= stack_blk.len() {
                &mut stack_blk[..self.index_block_size]
            } else {
                &mut heap_blk[..self.index_block_size]
            };
            for bi in 0..max_blocks {
                let off = (bi as u64) * (self.index_block_size as u64);
                if self.read_runs_range(&alloc_runs, off, blk).is_err() {
                    break;
                }
                if &blk[0..4] != b"INDX" {
                    continue;
                }
                if apply_ntfs_usa_fixup(blk, b"INDX").is_ok()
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
        let mut raw_entries: Vec<(u64, u8, NtfsDirEntry)> = Vec::new();
        let mut alloc_runs: Vec<DataRun> = Vec::new();
        let mut alloc_size = 0u64;

        let mut visit_rec = |rec: &[u8]| {
            for a in NtfsAttrIter::new(rec) {
                if a.attr_type == ATTR_INDEX_ROOT && is_index_attr_name(a.name_utf16le) {
                    if let Some(p) = ntfs_resident_payload(&a)
                        && p.len() > 16
                    {
                        Self::parse_index_node_entries(&p[16..], &mut raw_entries, hide_meta);
                    }
                } else if a.attr_type == ATTR_INDEX_ALLOCATION
                    && is_index_attr_name(a.name_utf16le)
                    && let Some((run_bytes, sz)) = ntfs_non_resident_run_slice(&a)
                {
                    decode_ntfs_data_runs_into(run_bytes, &mut alloc_runs);
                    alloc_size = alloc_size.max(sz);
                }
            }
        };
        visit_rec(base_rec);
        let extra_ids = self.attr_list_extra_records(base_rec, mft_num, ATTR_INDEX_ALLOCATION);
        if !extra_ids.is_empty() {
            let mut extra_stack = [0u8; 1024];
            let mut extra_heap = if self.mft_record_size > extra_stack.len() {
                vec![0u8; self.mft_record_size]
            } else {
                Vec::new()
            };
            let extra_buf = if self.mft_record_size <= extra_stack.len() {
                &mut extra_stack[..self.mft_record_size]
            } else {
                &mut extra_heap[..self.mft_record_size]
            };
            for &extra_id in extra_ids.as_slice() {
                if self.read_mft_record_into(extra_id, extra_buf).is_ok() {
                    visit_rec(extra_buf);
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
            let mut stack_blk = [0u8; 4096];
            let mut heap_blk = if self.index_block_size > stack_blk.len() {
                vec![0u8; self.index_block_size]
            } else {
                Vec::new()
            };
            let blk = if self.index_block_size <= stack_blk.len() {
                &mut stack_blk[..self.index_block_size]
            } else {
                &mut heap_blk[..self.index_block_size]
            };
            for bi in 0..max_blocks {
                let off = (bi as u64) * (self.index_block_size as u64);
                if self.read_runs_range(&alloc_runs, off, blk).is_err() {
                    break;
                }
                if &blk[0..4] != b"INDX" {
                    continue;
                }
                if apply_ntfs_usa_fixup(blk, b"INDX").is_ok() && blk.len() > 24 {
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
        if (le16(base_rec, 22) & 0x02) != 0 {
            return Err("cannot read NTFS directory as file");
        }

        let mut all_runs: Vec<DataRun> = Vec::new();
        let mut total_size: Option<u64> = None;

        for a in NtfsAttrIter::new(base_rec) {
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

        let extra_ids = self.attr_list_extra_records(base_rec, mft_num, ATTR_DATA);
        if !extra_ids.is_empty() {
            let mut extra_stack = [0u8; 1024];
            let mut extra_heap = if self.mft_record_size > extra_stack.len() {
                vec![0u8; self.mft_record_size]
            } else {
                Vec::new()
            };
            let extra_buf = if self.mft_record_size <= extra_stack.len() {
                &mut extra_stack[..self.mft_record_size]
            } else {
                &mut extra_heap[..self.mft_record_size]
            };
            for &extra_id in extra_ids.as_slice() {
                if self.read_mft_record_into(extra_id, extra_buf).is_err() {
                    continue;
                }
                for a in NtfsAttrIter::new(extra_buf) {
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
    let mut stack_rec = [0u8; 1024];
    let mut heap_rec = Vec::new();
    let base_rec: &[u8] = if volume.mft_record_size <= stack_rec.len() {
        let slice = &mut stack_rec[..volume.mft_record_size];
        volume.read_mft_record_into(record, slice)?;
        slice
    } else {
        heap_rec.resize(volume.mft_record_size, 0);
        volume.read_mft_record_into(record, &mut heap_rec)?;
        &heap_rec
    };
    let mut places = Places { parts: Vec::new(), size: 0 };
    let cluster = volume.cluster_size as u64;
    let mut collect_rec = |rec: &[u8]| -> Result<(), &'static str> {
        for attr in NtfsAttrIter::new(rec) {
            if attr.attr_type != ATTR_DATA || !attr.name_utf16le.is_empty() {
                continue;
            }
            // The flags name packed, encrypted and sparse files.
            let (run_bytes, size) = ntfs_non_resident_run_slice(&attr)
                .filter(|_| le16(attr.raw, 12) == 0)
                .ok_or(SPECIAL)?;
            places.size = places.size.max(size);
            for run in NtfsDataRunIter::new(run_bytes) {
                places
                    .parts
                    .push((part_byte_start + run.lcn.ok_or(SPECIAL)? * cluster, run.clusters * cluster));
            }
        }
        Ok(())
    };
    collect_rec(base_rec)?;
    let extra_ids = volume.attr_list_extra_records(base_rec, record, ATTR_DATA);
    if !extra_ids.is_empty() {
        let mut extra_stack = [0u8; 1024];
        let mut extra_heap = if volume.mft_record_size > extra_stack.len() {
            vec![0u8; volume.mft_record_size]
        } else {
            Vec::new()
        };
        let extra_buf = if volume.mft_record_size <= extra_stack.len() {
            &mut extra_stack[..volume.mft_record_size]
        } else {
            &mut extra_heap[..volume.mft_record_size]
        };
        for &other in extra_ids.as_slice() {
            volume.read_mft_record_into(other, extra_buf)?;
            collect_rec(extra_buf)?;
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
    let mut stack_mft0 = [0u8; 1024];
    let mut heap_mft0 = if mft_record_size > stack_mft0.len() {
        vec![0u8; mft_record_size]
    } else {
        Vec::new()
    };
    let mft0 = if mft_record_size <= stack_mft0.len() {
        &mut stack_mft0[..mft_record_size]
    } else {
        &mut heap_mft0[..mft_record_size]
    };
    let mft0_off = part_byte_start + mft_lcn.saturating_mul(cluster_size as u64);
    disk_idx.read(mft0_off, mft0).ok()?;
    apply_ntfs_usa_fixup(mft0, b"FILE").ok()?;

    let mut mft_runs = Vec::new();
    for a in NtfsAttrIter::new(mft0) {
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
    if vol.read_mft_record_into(VOLUME_MFT_REC, mft0).is_ok() {
        for a in NtfsAttrIter::new(mft0) {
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
    for p in nvme::gpt_partitions(0) {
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
    let mut stack_rec = [0u8; 1024];
    let mut heap_rec = Vec::new();
    let rec_buf = if vol.mft_record_size <= stack_rec.len() {
        &mut stack_rec[..vol.mft_record_size]
    } else {
        heap_rec.resize(vol.mft_record_size, 0);
        &mut heap_rec
    };
    let flags = vol.read_mft_record_into(VOLUME_MFT_REC, rec_buf).ok().and_then(|()| {
        let info = NtfsAttrIter::new(rec_buf).find(|attr| attr.attr_type == ATTR_VOLUME_INFORMATION)?;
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
    let mut refs = [(0usize, 0usize, ""); 16];
    let mut n = 0usize;
    for v in vols.iter().take(refs.len()) {
        refs[n] = (v.disk_idx, v.part_num, v.label.as_str());
        n += 1;
    }
    let mut s = String::with_capacity(24 + vols.len() * 28);
    if vols.len() <= refs.len() {
        write_ntfs_summary_line_into(&refs[..n], &mut s);
    } else {
        let all: Vec<_> = vols
            .iter()
            .map(|v| (v.disk_idx, v.part_num, v.label.as_str()))
            .collect();
        write_ntfs_summary_line_into(&all, &mut s);
    }
    s
}

fn parse_ntfs_path(raw: &str) -> Result<(Option<usize>, &str), &'static str> {
    parse_ntfs_volume_path(raw)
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
            .map(|(i, v)| {
                let mut name = String::new();
                write_ntfs_root_entry_name_into(i, &v.label, &mut name);
                NtfsDirEntry {
                    name,
                    is_dir: true,
                    size: 0,
                }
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
    let mut lossy_scratch = String::new();
    let mut out = String::with_capacity(max_bytes.clamp(512, 4096));
    write_ntfs_text_preview_into(
        path,
        total,
        &raw,
        TextPreviewWindow {
            start_line,
            max_lines,
            max_bytes,
        },
        &mut lossy_scratch,
        &mut out,
    );
    Ok(out)
}
