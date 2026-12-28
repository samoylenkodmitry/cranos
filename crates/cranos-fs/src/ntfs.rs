//! Pure-safe read-only NTFS filesystem driver over [`BlockReader`].
//!
//! Parses NTFS VBR/BPB, fragmented `$MFT` data runs, USA multi-sector fixups,
//! `$ATTRIBUTE_LIST`, `$INDEX_ROOT` / `$INDEX_ALLOCATION` directory B-trees
//! (deduplicating DOS 8.3 aliases), resident and non-resident `$DATA` streams,
//! Windows hibernation files, and `$LogFile` restart pages.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::file_ops::rules::{self, Hiberfile};
use cranos_runtime::fs_hotpath::{
    NtfsAttrIter, NtfsDataRun as DataRun, NtfsDataRunIter, apply_ntfs_usa_fixup,
    decode_ntfs_data_runs_into, decode_utf16le_fast, ntfs_index_find_child,
    ntfs_non_resident_run_slice, ntfs_resident_payload, utf16le_eq_ascii,
};
use cranos_runtime::kernel_fs_xhci_wgpu_dflash_pass2_hotpath::{
    StackOrHeapBuf, ntfs_checked_mft_record_offset, ntfs_checked_run_disk_offset,
    ntfs_resident_slice_bounds,
};
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::{
    NtfsExtraRecordIds, ntfs_parse_attr_list_into,
};
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::{
    NtfsDataRunList, decode_ntfs_data_runs_inline, ntfs_index_block_count, ntfs_parse_vbr_geometry,
};
use cranos_runtime::kernel_pass3_vfs_npt_fs_hotpath::NtfsDedupIndex;
use cranos_runtime::storage_fs_hotpath::{
    NtfsIndexEntryIter, TextPreviewWindow, write_ntfs_text_preview_into,
};
use cranos_runtime::windows_disk::{self, WindowsDisk};

use crate::block::BlockReader;

const ATTR_ATTRIBUTE_LIST: u32 = 0x20;
const ATTR_VOLUME_NAME: u32 = 0x60;
const ATTR_VOLUME_INFORMATION: u32 = 0x70;
const ATTR_DATA: u32 = 0x80;
const ATTR_INDEX_ROOT: u32 = 0x90;
const ATTR_INDEX_ALLOCATION: u32 = 0xA0;
const ROOT_MFT_REC: u64 = 5;
const LOG_MFT_REC: u64 = 2;
const VOLUME_MFT_REC: u64 = 3;

/// One directory entry decoded from an NTFS `$INDEX_ROOT` or `$INDEX_ALLOCATION` node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NtfsDirEntry {
    /// Decoded UTF-8 entry name (preferring Win32/POSIX over DOS 8.3 alias).
    pub name: String,
    /// `true` when this entry refers to a directory.
    pub is_dir: bool,
    /// Logical byte size reported in the `$FILE_NAME` attribute.
    pub size: u64,
}

/// Physical byte extents of an uncompressed, unencrypted, non-sparse NTFS file on disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Places {
    /// `(disk_byte_offset, byte_len)` spans in logical file order.
    pub parts: Vec<(u64, u64)>,
    /// Logical byte size of the `$DATA` stream.
    pub size: u64,
}

/// Mounted read-only NTFS volume over a [`BlockReader`] backend.
#[derive(Clone)]
pub struct NtfsVolume<D> {
    /// Backing block reader.
    pub disk: D,
    /// 1-based GPT/MBR partition number (or `0` when unpartitioned).
    pub part_num: usize,
    /// Byte offset where the NTFS partition starts on `disk`.
    pub part_byte_start: u64,
    /// Bytes per NTFS cluster.
    pub cluster_size: usize,
    /// Bytes per `$MFT` FILE record.
    pub mft_record_size: usize,
    /// Bytes per `$INDEX_ALLOCATION` INDX block.
    pub index_block_size: usize,
    /// Data runs describing `$MFT` (record 0).
    pub mft_runs: Vec<DataRun>,
    /// Optional decoded `$VOLUME_NAME` label.
    pub label: String,
}

#[inline]
fn le16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn is_index_attr_name(name_utf16le: &[u8]) -> bool {
    name_utf16le.is_empty() || utf16le_eq_ascii(name_utf16le, "$I30")
}

impl<D: BlockReader> NtfsVolume<D> {
    /// Mounts a read-only NTFS volume starting at `part_byte_start` on `disk`.
    pub fn mount(disk: D, part_num: usize, part_byte_start: u64) -> Option<Self> {
        let mut vbr = [0u8; 512];
        disk.read_bytes(part_byte_start, &mut vbr).ok()?;
        let geom = ntfs_parse_vbr_geometry(&vbr)?;
        let cluster_size = geom.cluster_size;
        let mft_lcn = geom.mft_lcn;
        let mft_record_size = geom.mft_record_size;
        let index_block_size = geom.index_block_size;

        // Bootstrap by reading MFT record 0 directly from `mft_lcn` to parse the full `$MFT` runlist.
        let mut mft0_buf = StackOrHeapBuf::<1024>::new(mft_record_size);
        let mft0 = mft0_buf.as_mut_slice();
        let mft0_off =
            ntfs_checked_run_disk_offset(part_byte_start, mft_lcn, cluster_size as u64, 0)?;
        disk.read_bytes(mft0_off, mft0).ok()?;
        apply_ntfs_usa_fixup(mft0, b"FILE").ok()?;

        let mut mft_runs = Vec::with_capacity(4);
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
            mft_runs.push(DataRun {
                lcn: Some(mft_lcn),
                clusters: 64,
            });
        }

        let mut vol = Self {
            disk,
            part_num,
            part_byte_start,
            cluster_size,
            mft_record_size,
            index_block_size,
            mft_runs,
            label: String::new(),
        };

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
                let disk_off =
                    ntfs_checked_run_disk_offset(self.part_byte_start, lcn, csz, in_run_off)
                        .ok_or("NTFS data run offset overflow")?;
                self.disk
                    .read_bytes(disk_off, &mut dst[written..written + avail])?;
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

    fn read_runs_range(
        &self,
        runs: &[DataRun],
        offset: u64,
        dst: &mut [u8],
    ) -> Result<(), &'static str> {
        self.read_runs_iter(runs.iter().copied(), offset, dst)
    }

    /// Reads and USA-fixes one `$MFT` FILE record into `buf`.
    pub fn read_mft_record_into(&self, rec_num: u64, buf: &mut [u8]) -> Result<(), &'static str> {
        let byte_off = ntfs_checked_mft_record_offset(rec_num, self.mft_record_size)
            .ok_or("NTFS MFT record offset overflow")?;
        self.read_runs_range(&self.mft_runs, byte_off, buf)?;
        apply_ntfs_usa_fixup(buf, b"FILE")
    }

    fn attr_list_extra_records(
        &self,
        base_rec: &[u8],
        base_num: u64,
        target_type: u32,
    ) -> NtfsExtraRecordIds {
        let mut extra = NtfsExtraRecordIds::new();
        for a in NtfsAttrIter::new(base_rec) {
            if a.attr_type != ATTR_ATTRIBUTE_LIST {
                continue;
            }
            if let Some(res) = ntfs_resident_payload(&a) {
                ntfs_parse_attr_list_into(res, base_num, target_type, &mut extra);
            } else if let Some((run_bytes, sz)) = ntfs_non_resident_run_slice(&a) {
                let take = (sz as usize).min(65536);
                let mut buf = StackOrHeapBuf::<4096>::new(take);
                if self
                    .read_runs_iter(NtfsDataRunIter::new(run_bytes), 0, buf.as_mut_slice())
                    .is_ok()
                {
                    ntfs_parse_attr_list_into(buf.as_slice(), base_num, target_type, &mut extra);
                }
            }
        }
        extra
    }

    fn parse_index_node_entries(
        node: &[u8],
        dedup: &mut NtfsDedupIndex,
        out: &mut Vec<NtfsDirEntry>,
        hide_meta: bool,
    ) {
        for item in NtfsIndexEntryIter::new(node, hide_meta) {
            if let Some((slot_idx, prev_ns)) = dedup.find(item.mft_ref) {
                if prev_ns == 2 && item.namespace != 2 {
                    let name = decode_utf16le_fast(item.raw_name_utf16le);
                    if !name.is_empty() {
                        dedup.update_namespace(item.mft_ref, item.namespace);
                        out[slot_idx] = NtfsDirEntry {
                            name,
                            is_dir: item.is_dir,
                            size: item.real_size,
                        };
                    }
                }
            } else {
                let name = decode_utf16le_fast(item.raw_name_utf16le);
                if !name.is_empty() {
                    let slot_idx = out.len();
                    dedup.insert(item.mft_ref, item.namespace, slot_idx);
                    out.push(NtfsDirEntry {
                        name,
                        is_dir: item.is_dir,
                        size: item.real_size,
                    });
                }
            }
        }
    }

    fn find_child_mft(
        &self,
        mft_num: u64,
        target: &str,
    ) -> Result<Option<(u64, bool)>, &'static str> {
        let mut base_buf = StackOrHeapBuf::<1024>::new(self.mft_record_size);
        self.read_mft_record_into(mft_num, base_buf.as_mut_slice())?;
        let base_rec = base_buf.as_slice();
        if (le16(base_rec, 22) & 0x02) == 0 {
            return Err("NTFS path is not a directory");
        }
        let hide_meta = mft_num == ROOT_MFT_REC;
        let mut alloc_runs = NtfsDataRunList::new();
        let mut alloc_size = 0u64;

        for a in NtfsAttrIter::new(base_rec) {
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
                decode_ntfs_data_runs_inline(run_bytes, &mut alloc_runs);
                alloc_size = alloc_size.max(sz);
            }
        }

        let extra_ids = self.attr_list_extra_records(base_rec, mft_num, ATTR_INDEX_ALLOCATION);
        if !extra_ids.is_empty() {
            let mut extra_buf = StackOrHeapBuf::<1024>::new(self.mft_record_size);
            for &extra_id in extra_ids.as_slice() {
                if self
                    .read_mft_record_into(extra_id, extra_buf.as_mut_slice())
                    .is_err()
                {
                    continue;
                }
                for a in NtfsAttrIter::new(extra_buf.as_slice()) {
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
                        decode_ntfs_data_runs_inline(run_bytes, &mut alloc_runs);
                        alloc_size = alloc_size.max(sz);
                    }
                }
            }
        }

        if !alloc_runs.is_empty() {
            let runs = alloc_runs.as_slice();
            let max_blocks = ntfs_index_block_count(
                runs,
                self.cluster_size,
                alloc_size,
                self.index_block_size,
                512,
            );
            let mut blk_buf = StackOrHeapBuf::<4096>::new(self.index_block_size);
            let blk = blk_buf.as_mut_slice();
            for bi in 0..max_blocks {
                let off = (bi as u64) * (self.index_block_size as u64);
                if self.read_runs_range(runs, off, blk).is_err() {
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

    /// Lists all entries inside directory MFT record `mft_num`, sorted directories-first.
    pub fn list_dir_mft(&self, mft_num: u64) -> Result<Vec<NtfsDirEntry>, &'static str> {
        let mut base_buf = StackOrHeapBuf::<1024>::new(self.mft_record_size);
        self.read_mft_record_into(mft_num, base_buf.as_mut_slice())?;
        let base_rec = base_buf.as_slice();
        if (le16(base_rec, 22) & 0x02) == 0 {
            return Err("NTFS path is not a directory");
        }
        let hide_meta = mft_num == ROOT_MFT_REC;
        let mut dedup = NtfsDedupIndex::new();
        let mut items: Vec<NtfsDirEntry> = Vec::with_capacity(16);
        let mut alloc_runs = NtfsDataRunList::new();
        let mut alloc_size = 0u64;

        let mut visit_rec = |rec: &[u8]| {
            for a in NtfsAttrIter::new(rec) {
                if a.attr_type == ATTR_INDEX_ROOT && is_index_attr_name(a.name_utf16le) {
                    if let Some(p) = ntfs_resident_payload(&a)
                        && p.len() > 16
                    {
                        Self::parse_index_node_entries(&p[16..], &mut dedup, &mut items, hide_meta);
                    }
                } else if a.attr_type == ATTR_INDEX_ALLOCATION
                    && is_index_attr_name(a.name_utf16le)
                    && let Some((run_bytes, sz)) = ntfs_non_resident_run_slice(&a)
                {
                    decode_ntfs_data_runs_inline(run_bytes, &mut alloc_runs);
                    alloc_size = alloc_size.max(sz);
                }
            }
        };
        visit_rec(base_rec);
        let extra_ids = self.attr_list_extra_records(base_rec, mft_num, ATTR_INDEX_ALLOCATION);
        if !extra_ids.is_empty() {
            let mut extra_buf = StackOrHeapBuf::<1024>::new(self.mft_record_size);
            for &extra_id in extra_ids.as_slice() {
                if self
                    .read_mft_record_into(extra_id, extra_buf.as_mut_slice())
                    .is_ok()
                {
                    visit_rec(extra_buf.as_slice());
                }
            }
        }

        if !alloc_runs.is_empty() {
            let runs = alloc_runs.as_slice();
            let max_blocks = ntfs_index_block_count(
                runs,
                self.cluster_size,
                alloc_size,
                self.index_block_size,
                512,
            );
            let mut blk_buf = StackOrHeapBuf::<4096>::new(self.index_block_size);
            let blk = blk_buf.as_mut_slice();
            for bi in 0..max_blocks {
                let off = (bi as u64) * (self.index_block_size as u64);
                if self.read_runs_range(runs, off, blk).is_err() {
                    break;
                }
                if &blk[0..4] != b"INDX" {
                    continue;
                }
                if apply_ntfs_usa_fixup(blk, b"INDX").is_ok() && blk.len() > 24 {
                    Self::parse_index_node_entries(&blk[24..], &mut dedup, &mut items, hide_meta);
                }
                if items.len() >= 4096 {
                    break;
                }
            }
        }

        items.sort_by(|a, b| b.is_dir.cmp(&a.is_dir).then_with(|| a.name.cmp(&b.name)));
        Ok(items)
    }

    /// Resolves a volume-relative path (e.g. `Windows/System32`) to `(mft_record, is_dir)`.
    pub fn resolve_path(&self, rel: &str) -> Result<(u64, bool), &'static str> {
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

    /// Inspects `hiberfil.sys` at the volume root to detect Windows Fast Startup / hibernation.
    pub fn hiberfile(&self) -> Hiberfile {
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

    fn walk_unnamed_data<R>(
        &self,
        mft_num: u64,
        collect_runs: bool,
        on_data: impl FnOnce(Result<&[u8], (&[DataRun], u64)>) -> Result<R, &'static str>,
    ) -> Result<R, &'static str> {
        let mut base_buf = StackOrHeapBuf::<1024>::new(self.mft_record_size);
        self.read_mft_record_into(mft_num, base_buf.as_mut_slice())?;
        let base_rec = base_buf.as_slice();
        if (le16(base_rec, 22) & 0x02) != 0 {
            return Err("cannot read NTFS directory as file");
        }

        let mut all_runs = NtfsDataRunList::new();
        let mut total_size: Option<u64> = None;

        for a in NtfsAttrIter::new(base_rec) {
            if a.attr_type != ATTR_DATA || !a.name_utf16le.is_empty() {
                continue;
            }
            if let Some(res) = ntfs_resident_payload(&a) {
                return on_data(Ok(res));
            }
            if let Some((run_bytes, real_sz)) = ntfs_non_resident_run_slice(&a) {
                if total_size.is_none() || real_sz > total_size.unwrap_or(0) {
                    total_size = Some(real_sz);
                }
                if collect_runs {
                    decode_ntfs_data_runs_inline(run_bytes, &mut all_runs);
                }
            }
        }

        let extra_ids = self.attr_list_extra_records(base_rec, mft_num, ATTR_DATA);
        if !extra_ids.is_empty() {
            let mut extra_buf = StackOrHeapBuf::<1024>::new(self.mft_record_size);
            for &extra_id in extra_ids.as_slice() {
                if self
                    .read_mft_record_into(extra_id, extra_buf.as_mut_slice())
                    .is_err()
                {
                    continue;
                }
                for a in NtfsAttrIter::new(extra_buf.as_slice()) {
                    if a.attr_type != ATTR_DATA || !a.name_utf16le.is_empty() {
                        continue;
                    }
                    if let Some(res) = ntfs_resident_payload(&a) {
                        return on_data(Ok(res));
                    }
                    if let Some((run_bytes, real_sz)) = ntfs_non_resident_run_slice(&a) {
                        if total_size.is_none() || real_sz > total_size.unwrap_or(0) {
                            total_size = Some(real_sz);
                        }
                        if collect_runs {
                            decode_ntfs_data_runs_inline(run_bytes, &mut all_runs);
                        }
                    }
                }
            }
        }

        let Some(file_size) = total_size else {
            return Err("NTFS file has no unnamed $DATA stream");
        };
        on_data(Err((all_runs.as_slice(), file_size)))
    }

    /// Returns the unnamed `$DATA` stream byte size for file MFT record `mft_num`.
    pub fn file_size_mft(&self, mft_num: u64) -> Result<u64, &'static str> {
        self.walk_unnamed_data(mft_num, false, |src| match src {
            Ok(res) => Ok(res.len() as u64),
            Err((_, sz)) => Ok(sz),
        })
    }

    /// Reads up to `dst.len()` bytes of MFT record `mft_num` at `offset` into `dst`.
    pub fn read_file_range_mft_into(
        &self,
        mft_num: u64,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<(usize, u64), &'static str> {
        self.walk_unnamed_data(mft_num, true, |src| match src {
            Ok(res) => {
                let (st, en) = ntfs_resident_slice_bounds(res.len(), offset, dst.len());
                let n = en - st;
                dst[..n].copy_from_slice(&res[st..en]);
                Ok((n, res.len() as u64))
            }
            Err((runs, file_size)) => {
                if offset >= file_size || dst.is_empty() {
                    return Ok((0, file_size));
                }
                let avail = (file_size - offset).min(dst.len() as u64) as usize;
                self.read_runs_range(runs, offset, &mut dst[..avail])?;
                Ok((avail, file_size))
            }
        })
    }

    /// Reads up to `max_len` bytes of MFT record `mft_num` starting at `offset`.
    pub fn read_file_range_mft_capped(
        &self,
        mft_num: u64,
        offset: u64,
        max_len: usize,
    ) -> Result<(Vec<u8>, u64), &'static str> {
        self.walk_unnamed_data(mft_num, true, |src| match src {
            Ok(res) => {
                let (st, en) = ntfs_resident_slice_bounds(res.len(), offset, max_len);
                Ok((res[st..en].to_vec(), res.len() as u64))
            }
            Err((runs, file_size)) => {
                if offset >= file_size || max_len == 0 {
                    return Ok((Vec::new(), file_size));
                }
                let avail = (file_size - offset).min(max_len as u64) as usize;
                let mut out = vec![0u8; avail];
                self.read_runs_range(runs, offset, &mut out)?;
                Ok((out, file_size))
            }
        })
    }

    /// Reads up to `max_len.min(4 MiB)` bytes of MFT record `mft_num` starting at `offset`.
    pub fn read_file_range_mft(
        &self,
        mft_num: u64,
        offset: u64,
        max_len: usize,
    ) -> Result<(Vec<u8>, u64), &'static str> {
        self.read_file_range_mft_capped(mft_num, offset, max_len.min(4 * 1024 * 1024))
    }

    /// Resolves `rel` to `(is_dir, size_bytes)`.
    pub fn stat(&self, rel: &str) -> Result<(bool, u64), &'static str> {
        let (mft_ref, is_dir) = self.resolve_path(rel)?;
        if is_dir {
            Ok((true, 0))
        } else {
            Ok((false, self.file_size_mft(mft_ref)?))
        }
    }

    /// Lists the directory at volume-relative path `rel`.
    pub fn list_dir(&self, rel: &str) -> Result<Vec<NtfsDirEntry>, &'static str> {
        let (mft_ref, is_dir) = self.resolve_path(rel)?;
        if !is_dir {
            return Err("NTFS path is not a directory");
        }
        self.list_dir_mft(mft_ref)
    }

    /// Reads a byte range from volume-relative file path `rel` (capped at 4 MiB).
    pub fn read_file_range(
        &self,
        rel: &str,
        offset: u64,
        max_len: usize,
    ) -> Result<(Vec<u8>, u64), &'static str> {
        let (mft_ref, is_dir) = self.resolve_path(rel)?;
        if is_dir {
            return Err("cannot read NTFS directory as file");
        }
        self.read_file_range_mft(mft_ref, offset, max_len)
    }

    /// Reads up to `max_bytes` from volume-relative file path `rel`.
    pub fn read_file_all(
        &self,
        rel: &str,
        max_bytes: usize,
    ) -> Result<(Vec<u8>, u64), &'static str> {
        let (mft_ref, is_dir) = self.resolve_path(rel)?;
        if is_dir {
            return Err("cannot read NTFS directory as file");
        }
        self.read_file_range_mft_capped(mft_ref, 0, max_bytes)
    }
}

/// Finds the on-disk byte extents of a non-sparse, uncompressed, unencrypted file on an NTFS volume.
pub fn places<D: BlockReader>(
    disk: D,
    part_byte_start: u64,
    path: &str,
) -> Result<Option<Places>, &'static str> {
    const SPECIAL: &str = "Windows keeps this file in a special form";
    let Some(volume) = NtfsVolume::mount(disk, 0, part_byte_start) else {
        return Ok(None);
    };
    let Ok((record, false)) = volume.resolve_path(path) else {
        return Ok(None);
    };
    let mut base_buf = StackOrHeapBuf::<1024>::new(volume.mft_record_size);
    volume.read_mft_record_into(record, base_buf.as_mut_slice())?;
    let base_rec = base_buf.as_slice();
    let mut places = Places {
        parts: Vec::with_capacity(4),
        size: 0,
    };
    let cluster = volume.cluster_size as u64;
    let mut collect_rec = |rec: &[u8]| -> Result<(), &'static str> {
        for attr in NtfsAttrIter::new(rec) {
            if attr.attr_type != ATTR_DATA || !attr.name_utf16le.is_empty() {
                continue;
            }
            let (run_bytes, size) = ntfs_non_resident_run_slice(&attr)
                .filter(|_| le16(attr.raw, 12) == 0)
                .ok_or(SPECIAL)?;
            places.size = places.size.max(size);
            for run in NtfsDataRunIter::new(run_bytes) {
                let lcn = run.lcn.ok_or(SPECIAL)?;
                let disk_off = ntfs_checked_run_disk_offset(part_byte_start, lcn, cluster, 0)
                    .ok_or("NTFS data run offset overflow")?;
                let byte_len = run
                    .clusters
                    .checked_mul(cluster)
                    .ok_or("NTFS data run length overflow")?;
                places.parts.push((disk_off, byte_len));
            }
        }
        Ok(())
    };
    collect_rec(base_rec)?;
    let extra_ids = volume.attr_list_extra_records(base_rec, record, ATTR_DATA);
    if !extra_ids.is_empty() {
        let mut extra_buf = StackOrHeapBuf::<1024>::new(volume.mft_record_size);
        for &other in extra_ids.as_slice() {
            volume.read_mft_record_into(other, extra_buf.as_mut_slice())?;
            collect_rec(extra_buf.as_slice())?;
        }
    }
    Ok(Some(places))
}

/// Inspects `$Volume` dirty flags, `$LogFile` restart pages, and `hiberfil.sys` to classify a Windows disk.
pub fn windows_disk<D: BlockReader>(disk: D, part_num: usize, byte_start: u64) -> WindowsDisk {
    let Some(vol) = NtfsVolume::mount(disk, part_num, byte_start) else {
        return WindowsDisk::Unknown;
    };
    let mut rec_buf = StackOrHeapBuf::<1024>::new(vol.mft_record_size);
    let flags = vol
        .read_mft_record_into(VOLUME_MFT_REC, rec_buf.as_mut_slice())
        .ok()
        .and_then(|()| {
            let info = NtfsAttrIter::new(rec_buf.as_slice())
                .find(|attr| attr.attr_type == ATTR_VOLUME_INFORMATION)?;
            ntfs_resident_payload(&info)
                .filter(|info| info.len() >= 12)
                .map(|info| le16(info, 10))
        });
    let mut log_buf = StackOrHeapBuf::<8192>::new(windows_disk::LOG_BYTES);
    let log_len = vol
        .read_file_range_mft_into(LOG_MFT_REC, 0, log_buf.as_mut_slice())
        .ok()
        .map(|(n, _)| n);
    let log = log_len.map(|n| &log_buf.as_slice()[..n]);
    WindowsDisk::new(flags, log, &vol.hiberfile())
}

/// Reads the `$LogFile` restart pages written by Windows on each mount/unmount cycle.
pub fn restart_pages<D: BlockReader>(disk: D, part_byte_start: u64) -> Option<Vec<u8>> {
    let volume = NtfsVolume::mount(disk, 0, part_byte_start)?;
    volume
        .read_file_range_mft(LOG_MFT_REC, 0, windows_disk::LOG_BYTES)
        .ok()
        .map(|(bytes, _)| bytes)
}

/// Formats a numbered text preview window for an NTFS file slice.
pub fn format_text_preview(
    path: &str,
    total: u64,
    raw: &[u8],
    start_line: usize,
    max_lines: usize,
    max_bytes: usize,
) -> String {
    let mut lossy_scratch = String::new();
    let mut out = String::with_capacity(max_bytes.clamp(512, 4096));
    write_ntfs_text_preview_into(
        path,
        total,
        raw,
        TextPreviewWindow {
            start_line,
            max_lines,
            max_bytes,
        },
        &mut lossy_scratch,
        &mut out,
    );
    out
}
