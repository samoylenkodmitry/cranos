//! Pure-safe read-only ISO 9660 Level-3 (multi-extent `> 4 GiB`) filesystem driver with
//! Rock Ridge (`NM`/`CE`) and Joliet UTF-16BE filename decoding over [`BlockReader`].

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::fs_hotpath::{
    IsoRecordStep, decode_iso9660_joliet_name, find_ventoy_region,
    iso9660_ascii_name_eq_ignore_ascii_case, iso9660_joliet_name_eq_ignore_ascii_case,
    iso9660_parse_rr_su_chunk, iso9660_rr_name_eq_ignore_ascii_case, parse_iso9660_dir_record,
};
use cranos_runtime::kernel_pass3_vfs_npt_fs_hotpath::decode_trimmed_lossy;
use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::{
    parse_iso9660_joliet_svd, parse_iso9660_pvd,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{
    decode_iso9660_ascii_id, decode_rr_name_bytes,
};

use crate::block::BlockReader;

const MAX_DIR_BYTES: usize = 4 * 1024 * 1024;

/// Decoded ISO 9660 directory entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IsoEntry {
    /// Decoded Rock Ridge, Joliet, or ISO-9660 ASCII filename.
    pub name: String,
    /// `true` when this entry is a subdirectory.
    pub is_dir: bool,
    /// Total logical byte length summed across Level-3 multi-extent records.
    pub size: u64,
}

/// Resolved raw directory entry holding its extent spans.
#[derive(Clone, Debug)]
pub struct IsoRawEntry {
    /// `true` when this entry is a subdirectory.
    pub is_dir: bool,
    /// Logical byte length of the entry.
    pub size: u64,
    /// First `(byte_offset, byte_len)` extent inside the ISO image.
    pub first_extent: (u64, u64),
    /// Additional Level-3 multi-extent spans for files exceeding 4 GiB.
    pub extra_extents: Vec<(u64, u64)>,
}

/// Open ISO 9660 file handle referencing a mounted volume and its extent list.
#[derive(Clone)]
pub struct IsoFileHandle {
    /// Caller-assigned mounted ISO volume index.
    pub vol_idx: usize,
    /// Total logical byte length.
    pub size: u64,
    /// First `(byte_offset, byte_len)` extent inside the ISO image.
    pub first_extent: (u64, u64),
    /// Additional Level-3 extents.
    pub extra_extents: Vec<(u64, u64)>,
}

impl IsoFileHandle {
    /// Returns the logical byte length of the file.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Reads up to `dst.len()` bytes starting at `offset` from `vol`.
    pub fn read_at_on<R: BlockReader>(
        &self,
        vol: &IsoVolume<R>,
        mut offset: u64,
        dst: &mut [u8],
    ) -> Result<usize, &'static str> {
        if offset >= self.size || dst.is_empty() {
            return Ok(0);
        }
        let want = (dst.len() as u64).min(self.size - offset) as usize;
        let mut pos = 0usize;
        let mut cursor = 0u64;
        for &(ext_off, ext_len) in core::iter::once(&self.first_extent).chain(&self.extra_extents) {
            if pos >= want {
                break;
            }
            let ext_end = cursor.saturating_add(ext_len);
            if offset < ext_end {
                let delta = offset - cursor;
                let take = (ext_len - delta).min((want - pos) as u64) as usize;
                vol.backing
                    .read_bytes(ext_off + delta, &mut dst[pos..pos + take])?;
                pos += take;
                offset += take as u64;
            }
            cursor = ext_end;
        }
        Ok(pos)
    }
}

/// Fragmented Ventoy disk-region adapter implementing [`BlockReader`] over an underlying disk.
#[derive(Clone)]
pub struct VentoyRegionsReader<R> {
    /// Underlying disk reader.
    pub reader: R,
    /// Total logical ISO image byte length.
    pub img_size: u64,
    /// `(img_start_byte, disk_start_byte, len_bytes)` region map.
    pub regions: Vec<(u64, u64, u64)>,
}

impl<R: BlockReader> BlockReader for VentoyRegionsReader<R> {
    fn read_bytes(&self, mut offset: u64, dst: &mut [u8]) -> Result<(), &'static str> {
        if dst.is_empty() {
            return Ok(());
        }
        if offset.saturating_add(dst.len() as u64) > self.img_size {
            return Err("Ventoy ISO read past end of image");
        }
        let mut pos = 0usize;
        while pos < dst.len() {
            let (img_s, disk_s, rlen) =
                find_ventoy_region(&self.regions, offset).ok_or("Ventoy ISO offset unmapped")?;
            let delta = offset - img_s;
            let take = (rlen - delta).min((dst.len() - pos) as u64) as usize;
            self.reader
                .read_bytes(disk_s + delta, &mut dst[pos..pos + take])?;
            offset += take as u64;
            pos += take;
        }
        Ok(())
    }
}

/// Mounted read-only ISO 9660 volume backed by a [`BlockReader`].
#[derive(Clone)]
pub struct IsoVolume<R> {
    /// Human-readable mount source label.
    pub source: String,
    /// Trimmed Primary Volume Descriptor volume identifier.
    pub vol_id: String,
    /// Logical block size in bytes (typically `2048`).
    pub block_size: u64,
    /// Root directory byte offset within the image.
    pub root_offset: u64,
    /// Root directory byte length.
    pub root_len: u64,
    /// `true` when Joliet SVD UTF-16BE directory entries are active.
    pub use_joliet: bool,
    /// Backing image reader.
    pub backing: R,
}

impl<R: BlockReader> IsoVolume<R> {
    /// Mounts an ISO 9660 volume from `backing`, preferring Rock Ridge over Joliet when present.
    pub fn mount(source: String, backing: R) -> Option<Self> {
        let mut pvd = [0u8; 2048];
        backing.read_bytes(32_768, &mut pvd).ok()?;
        let hdr = parse_iso9660_pvd(&pvd)?;
        let vol_id = decode_trimmed_lossy(&pvd[40..72]);
        let mut vol = Self {
            source,
            vol_id,
            block_size: hdr.block_size,
            root_offset: hdr.root_offset,
            root_len: hdr.root_len,
            use_joliet: false,
            backing,
        };
        let mut has_rr = false;
        if hdr.root_len >= 68 {
            let mut rbuf = [0u8; 2048];
            if vol.backing.read_bytes(hdr.root_offset, &mut rbuf).is_ok() {
                has_rr = rbuf
                    .windows(2)
                    .any(|w| w == b"RR" || w == b"SP" || w == b"NM");
            }
        }
        if !has_rr {
            let mut vd = [0u8; 2048];
            for idx in 1..16u64 {
                if vol
                    .backing
                    .read_bytes(32_768 + idx * 2048, &mut vd)
                    .is_err()
                {
                    break;
                }
                if vd[0] == 255 || &vd[1..6] != b"CD001" {
                    break;
                }
                if let Some(joliet) = parse_iso9660_joliet_svd(&vd, hdr.block_size) {
                    vol.root_offset = joliet.root_offset;
                    vol.root_len = joliet.root_len;
                    vol.use_joliet = true;
                    break;
                }
            }
        }
        Some(vol)
    }

    #[inline]
    fn parse_rock_ridge_name_into(&self, initial: &[u8], name_buf: &mut [u8; 256]) -> usize {
        let mut name_len = 0usize;
        if let Some((ce_off, next_len)) =
            iso9660_parse_rr_su_chunk(initial, self.block_size, name_buf, &mut name_len)
        {
            self.parse_rock_ridge_ce_slow(ce_off, next_len, name_buf, &mut name_len);
        }
        name_len
    }

    #[cold]
    #[inline(never)]
    fn parse_rock_ridge_ce_slow(
        &self,
        mut ce_off: u64,
        mut next_len: usize,
        name_buf: &mut [u8; 256],
        name_len: &mut usize,
    ) {
        let mut stack_ce = [0u8; 2048];
        let mut heap_ce = Vec::new();
        for _ in 0..7 {
            let slice: &[u8] = if next_len <= stack_ce.len() {
                if self
                    .backing
                    .read_bytes(ce_off, &mut stack_ce[..next_len])
                    .is_err()
                {
                    break;
                }
                &stack_ce[..next_len]
            } else {
                heap_ce.resize(next_len, 0);
                if self.backing.read_bytes(ce_off, &mut heap_ce).is_err() {
                    break;
                }
                &heap_ce[..next_len]
            };
            let Some((next_off, next_ce_len)) =
                iso9660_parse_rr_su_chunk(slice, self.block_size, name_buf, name_len)
            else {
                break;
            };
            ce_off = next_off;
            next_len = next_ce_len;
        }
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
                .read_bytes(dir_offset + sec_off as u64, &mut sec[..chunk_len])?;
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
                            let first_extent = ext0.unwrap_or((0, 0));
                            return Ok(Some(IsoRawEntry {
                                is_dir: rec.is_dir,
                                size,
                                first_extent,
                                extra_extents,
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

    /// Reads and sorts all directory entries stored in `[dir_offset, dir_offset + dir_len)`.
    pub fn read_dir(&self, dir_offset: u64, dir_len: u64) -> Result<Vec<IsoEntry>, &'static str> {
        let total = (dir_len as usize).min(MAX_DIR_BYTES);
        let bs = (self.block_size as usize).min(2048);
        if bs == 0 {
            return Ok(Vec::new());
        }
        let mut sec = [0u8; 2048];
        let mut rr_buf = [0u8; 256];
        let mut out = Vec::with_capacity(16);
        let mut pending_size = 0u64;
        let mut sec_off = 0usize;
        while sec_off < total {
            let chunk_len = (total - sec_off).min(bs);
            self.backing
                .read_bytes(dir_offset + sec_off as u64, &mut sec[..chunk_len])?;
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
                            decode_iso9660_joliet_name(rec.id)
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

    /// Resolves a volume-relative path to its raw entry (`None` for the root directory).
    pub fn resolve(&self, rel: &str) -> Result<Option<IsoRawEntry>, &'static str> {
        let mut parts = rel
            .split('/')
            .filter(|s| !s.is_empty() && *s != ".")
            .peekable();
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
            let (off, len) = found.first_extent;
            cur_off = off;
            cur_len = len;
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

    /// Lists all entries in volume-relative directory `rel`.
    pub fn list_dir(&self, rel: &str) -> Result<Vec<IsoEntry>, &'static str> {
        match self.resolve(rel)? {
            None => self.read_dir(self.root_offset, self.root_len),
            Some(e) if e.is_dir => {
                let (off, len) = e.first_extent;
                self.read_dir(off, len)
            }
            Some(_) => Err("ISO path is not a directory"),
        }
    }

    /// Opens a regular file at volume-relative path `rel`.
    pub fn open_file(&self, vol_idx: usize, rel: &str) -> Result<IsoFileHandle, &'static str> {
        let entry = self.resolve(rel)?.ok_or("ISO path is a directory")?;
        if entry.is_dir {
            return Err("ISO path is a directory");
        }
        Ok(IsoFileHandle {
            vol_idx,
            size: entry.size,
            first_extent: entry.first_extent,
            extra_extents: entry.extra_extents,
        })
    }

    /// Reads a byte range from volume-relative file `rel`.
    pub fn read_file_range(
        &self,
        rel: &str,
        offset: u64,
        max_len: usize,
    ) -> Result<(Vec<u8>, u64), &'static str> {
        let f = self.open_file(0, rel)?;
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
