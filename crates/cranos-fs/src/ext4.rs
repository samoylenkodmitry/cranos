//! Pure-safe `#![no_std]` read-only ext4 (64-bit extents) filesystem driver and nested
//! container image inspector over [`BlockReader`].

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::block_volume::PhysicalExtent;
use cranos_runtime::fs_hotpath::{
    ext4_range_start_index, ext4_upper_bound, find_ext4_dir_entry_in_block,
    parse_ext4_extent_header, parse_ext4_extent_idx, parse_ext4_extent_leaf,
    push_coalesced_disk_extent,
};
use cranos_runtime::kernel_fs_xhci_wgpu_dflash_pass2_hotpath::{
    StackOrHeapBuf, ext4_inode_table_offsets, ext4_nested_leaf_extent,
    ext4_parse_bgdt_inode_table_blk, ext4_should_skip_binary_sample,
};
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::{
    ModelSourcePrefix, for_each_ext4_dir_entry, write_ext4_openfile_stamp_into,
    write_ext4_read_err_into, write_ext4_rebuilt_symlink_into, write_ext4_size_limit_err_into,
    write_model_display_path_into,
};
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::{
    ext4_is_skipped_search_dir, ext4_is_valid_container_ident, ext4_parse_label_str,
    ext4_truncate_utf8_at_max, ext4_write_joined_path_into, write_ext4_grep_hit_line_into,
    write_ext4_grep_hits_summary_into, write_ext4_grep_zero_summary_into,
};
use cranos_runtime::kernel_pass3_net_snap_nvexec_ext4_hotpath::{
    ext4_inode_needs_ext_cache, find_ext4_suffixed_inode,
};
use cranos_runtime::model_load::DiskExtent;
use cranos_runtime::program_types::{
    MAX_ENTRIES, MAX_ENTRY_BYTES, MAX_TYPES_BYTES, Opens, ProgramTypes, described_by_entries,
};
use cranos_runtime::storage_fs_hotpath::{
    Ext4DirEntryIter, PathComponents, TextPreviewWindow, ascii_contains_ignore_case,
    find_ext4_dir_entry_multi_block, peek_gguf_metadata_borrowed, scan_ext4_etc_markers,
    scan_ext4_root_markers, write_numbered_text_lines_into,
};

use crate::block::BlockReader;

const EXT4_SUPER_MAGIC: u16 = 0xEF53;
const EXT4_FEATURE_INCOMPAT_64BIT: u32 = 0x0080;
/// Inode flag bit indicating the inode uses an ext4 extent tree rather than direct blocks.
pub const EXT4_EXTENTS_FL: u32 = 0x0008_0000;
/// Inode number of the ext4 root directory (`/`).
pub const ROOT_INO: u32 = 2;
const MAX_EXT4_EXTENT_DEPTH: usize = 6;
/// Byte size and byte offset of the ext4 primary superblock.
pub const SUPERBLOCK: usize = 1024;

/// Parsed ext4 superblock geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ext4Super {
    /// Filesystem block size in bytes (`1024`, `2048`, `4096`, ...).
    pub block_size: u64,
    /// Number of inodes per block group.
    pub inodes_per_group: u32,
    /// On-disk byte size of each inode record.
    pub inode_size: u16,
    /// On-disk byte size of each block group descriptor (`32` or `>= 64`).
    pub desc_size: u16,
    /// Whether `EXT4_FEATURE_INCOMPAT_64BIT` is enabled.
    pub is_64bit: bool,
}

/// Mounted read-only ext4 volume metadata and backing [`BlockReader`].
#[derive(Clone)]
pub struct Ext4Volume<R> {
    /// Backing block reader covering the whole disk.
    pub reader: R,
    /// Caller-assigned volume index (`volN`).
    pub vol_idx: usize,
    /// Caller-assigned disk index.
    pub disk_idx: usize,
    /// Byte offset where this partition begins on `reader`.
    pub part_byte_start: u64,
    /// Total partition size in bytes.
    pub part_bytes: u64,
    /// Parsed superblock geometry.
    pub sb: Ext4Super,
}

/// Decoded directory entry from an ext4 directory inode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FsDirEntry {
    /// Entry filename.
    pub name: String,
    /// Referenced inode number.
    pub inode: u32,
    /// `true` when this entry is a directory.
    pub is_dir: bool,
    /// Regular file byte size (`0` for directories or when size lookup was skipped).
    pub size: u64,
}

/// Storage backend classification for discovered `.gguf` LLM models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelSource {
    /// Model resides on a mounted ext4 volume (`volN:/...`).
    Ext4,
    /// Model resides on a mounted exFAT volume (`/exfatN/...`).
    Exfat,
    /// Model resides inside a mounted ISO 9660 image (`/isoN/...`).
    Iso,
}

/// Discovered `.gguf` model metadata across mounted volumes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveredModel {
    /// Backing filesystem type.
    pub source: ModelSource,
    /// Volume index within that filesystem family.
    pub vol_idx: usize,
    /// Inode number (`Ext4`) or starting cluster (`Exfat`).
    pub inode: u32,
    /// Volume-relative path.
    pub path: String,
    /// Base filename.
    pub filename: String,
    /// Total file size in bytes.
    pub size_bytes: u64,
    /// GGUF `general.architecture` metadata string.
    pub arch: String,
    /// GGUF `general.name` metadata string.
    pub title: String,
}

impl DiscoveredModel {
    /// Returns the canonical volume-qualified path (`volN:/...`, `/exfatN/...`, or `/isoN/...`).
    pub fn display_path(&self) -> String {
        let kind = match self.source {
            ModelSource::Ext4 => ModelSourcePrefix::Ext4,
            ModelSource::Exfat => ModelSourcePrefix::Exfat,
            ModelSource::Iso => ModelSourcePrefix::Iso,
        };
        let mut out = String::new();
        write_model_display_path_into(kind, self.vol_idx, &self.path, &mut out);
        out
    }
}

/// Metadata discovered from an installed read-only ext4 container image under `vol0:/cranos/*.img`.
#[derive(Clone, Debug)]
pub struct DiscoveredContainerImage {
    /// Image stem name (e.g. `debian`).
    pub image: String,
    /// Backing disk path (e.g. `vol0:/cranos/debian.img`).
    pub path: String,
    /// Image size in MiB.
    pub size_mib: u64,
    /// Sorted list of `/apps/*.sh` program stems.
    pub programs: Vec<String>,
    /// Whether `/etc/cran-home` marker is present.
    pub has_home: bool,
    /// Whether `/etc/cran-audio` marker is present.
    pub has_audio: bool,
    /// Whether `/etc/cran-vfs-ro` marker is present.
    pub has_vfs_ro: bool,
    /// Whether `/etc/cran-venus-core` marker is present.
    pub has_venus_core: bool,
    /// Whether `/etc/cran-vr-audio` marker is present.
    pub has_vr_audio: bool,
    /// Whether the image carries the prepared Windows programs folder.
    pub runs_windows_programs: bool,
    /// Declared file types handled by programs in this image.
    pub program_types: Vec<ProgramTypes>,
    /// Human-readable `(stem, display_name)` pairs from `.desktop` entries.
    pub names: Vec<(String, String)>,
}

/// Parsed ext4 inode fields needed for read-only traversal and random access.
#[derive(Clone, Copy)]
pub struct Inode {
    /// POSIX file type and permissions (`i_mode`).
    pub mode: u16,
    /// 64-bit logical file size in bytes.
    pub size: u64,
    /// Ext4 inode flags (`i_flags`, e.g. `EXT4_EXTENTS_FL`).
    pub flags: u32,
    /// Inline `i_block[0..60]` extent header or direct block pointers / fast symlink bytes.
    pub block_data: [u8; 60],
    /// Generation and timestamp fingerprint words (`i_generation`, ctime/mtime fields).
    pub age: [u32; 5],
}

impl Inode {
    /// Decodes an ext4 inode from its leading 256 bytes.
    pub fn parse(raw: &[u8; 256]) -> Self {
        let mode = le16(raw, 0x00);
        let size_hi = if (mode & 0xF000) == 0x8000 {
            le32(raw, 0x6C) as u64
        } else {
            0
        };
        let mut block_data = [0u8; 60];
        block_data.copy_from_slice(&raw[0x28..0x64]);
        Self {
            mode,
            size: le32(raw, 0x04) as u64 | (size_hi << 32),
            flags: le32(raw, 0x20),
            block_data,
            age: [0x64, 0x0C, 0x84, 0x10, 0x88].map(|at| le32(raw, at)),
        }
    }

    /// Returns `true` when this inode is a directory (`S_IFDIR`).
    pub fn is_dir(&self) -> bool {
        (self.mode & 0xF000) == 0x4000
    }

    /// Returns `true` when this inode is a regular file (`S_IFREG`).
    pub fn is_regular(&self) -> bool {
        (self.mode & 0xF000) == 0x8000
    }

    /// Returns `true` when this inode is a symbolic link (`S_IFLNK`).
    pub fn is_symlink(&self) -> bool {
        (self.mode & 0xF000) == 0xA000
    }
}

/// Destination sink for streaming ext4 extent data into either safe slices or physical DMA buffers.
pub trait Ext4Sink {
    /// Copies `len` bytes starting at partition-relative offset `disk_rel` into `dst_off`.
    fn write_from_disk(
        &mut self,
        dst_off: u64,
        disk_rel: u64,
        len: usize,
    ) -> Result<(), &'static str>;

    /// Zero-fills `len` bytes starting at `dst_off` (sparse holes and unwritten extents).
    fn zero_range(&mut self, dst_off: u64, len: usize) -> Result<(), &'static str>;
}

/// Pure-safe [`Ext4Sink`] backed by a mutable byte slice and a [`BlockReader`].
pub struct SliceSink<'a, R> {
    reader: &'a R,
    part_byte_start: u64,
    dst: &'a mut [u8],
}

impl<'a, R: BlockReader> SliceSink<'a, R> {
    /// Creates a new slice sink reading from `part_byte_start` on `reader` into `dst`.
    pub fn new(reader: &'a R, part_byte_start: u64, dst: &'a mut [u8]) -> Self {
        Self {
            reader,
            part_byte_start,
            dst,
        }
    }
}

impl<R: BlockReader> Ext4Sink for SliceSink<'_, R> {
    fn write_from_disk(
        &mut self,
        dst_off: u64,
        disk_rel: u64,
        len: usize,
    ) -> Result<(), &'static str> {
        let start = usize::try_from(dst_off).map_err(|_| "ext4 slice offset overflow")?;
        let end = start.checked_add(len).ok_or("ext4 slice length overflow")?;
        if end > self.dst.len() {
            return Err("ext4 slice write out of bounds");
        }
        self.reader
            .read_bytes(self.part_byte_start + disk_rel, &mut self.dst[start..end])
    }

    fn zero_range(&mut self, dst_off: u64, len: usize) -> Result<(), &'static str> {
        let start = usize::try_from(dst_off).map_err(|_| "ext4 zero offset overflow")?;
        let end = start.checked_add(len).ok_or("ext4 zero length overflow")?;
        if end > self.dst.len() {
            return Err("ext4 slice zero out of bounds");
        }
        self.dst[start..end].fill(0);
        Ok(())
    }
}

#[inline]
fn le16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn le32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn zero_gap(
    sink: &mut impl Ext4Sink,
    done: &mut u64,
    until: u64,
    total: u64,
    on_progress: &mut dyn FnMut(u64, u64) -> Result<(), &'static str>,
) -> Result<(), &'static str> {
    if until < *done || until > total {
        return Err("inconsistent ext4 extent order");
    }
    while *done < until {
        let step = (until - *done).min(8 * 1024 * 1024);
        sink.zero_range(*done, step as usize)?;
        *done += step;
        on_progress(*done, total)?;
    }
    Ok(())
}

/// Parses an ext4 primary superblock (`1024` bytes located at partition offset `1024`).
pub fn parse_super(sb: &[u8; 1024]) -> Option<Ext4Super> {
    if le16(sb, 0x38) != EXT4_SUPER_MAGIC {
        return None;
    }
    let log_bs = le32(sb, 0x18);
    if log_bs > 6 {
        return None;
    }
    let block_size = 1024u64 << log_bs;
    let inodes_per_group = le32(sb, 0x28);
    if inodes_per_group == 0 {
        return None;
    }
    let rev = le32(sb, 0x4C);
    let inode_size = if rev >= 1 { le16(sb, 0x58) } else { 128 };
    let incompat = le32(sb, 0x60);
    let is_64bit = (incompat & EXT4_FEATURE_INCOMPAT_64BIT) != 0;
    let desc_size = if is_64bit {
        let d = le16(sb, 0xFE);
        if d >= 64 { d } else { 64 }
    } else {
        32
    };
    Some(Ext4Super {
        block_size,
        inodes_per_group,
        inode_size,
        desc_size,
        is_64bit,
    })
}

/// Extracts the trimmed UTF-8 volume label from an ext4 superblock.
pub fn label(sb: &[u8; 1024]) -> String {
    String::from(ext4_parse_label_str(sb))
}

/// Extracts `general.name` and `general.architecture` from the leading bytes of a `.gguf` header.
pub fn peek_gguf_metadata_bytes(hdr: &[u8]) -> (String, String) {
    let (name, arch) = peek_gguf_metadata_borrowed(hdr);
    (String::from(name), String::from(arch))
}

/// Returns `true` when the ext4 superblock at `part_byte_start` reports no pending journal recovery.
pub fn is_settled(reader: &impl BlockReader, part_byte_start: u64) -> Result<bool, &'static str> {
    let mut superblock = [0u8; 1024];
    reader.read_bytes(part_byte_start + 1024, &mut superblock)?;
    Ok(cranos_runtime::storage_service::ext4_is_settled(
        &superblock,
    ))
}

impl<R: BlockReader> Ext4Volume<R> {
    /// Mounts a read-only ext4 volume by reading and validating its superblock at `part_byte_start + 1024`.
    pub fn mount(
        reader: R,
        vol_idx: usize,
        disk_idx: usize,
        part_byte_start: u64,
        part_bytes: u64,
    ) -> Option<(Self, String)> {
        let mut superblock = [0u8; 1024];
        reader
            .read_bytes(part_byte_start + 1024, &mut superblock)
            .ok()?;
        let sb = parse_super(&superblock)?;
        let vol_label = label(&superblock);
        Some((
            Self {
                reader,
                vol_idx,
                disk_idx,
                part_byte_start,
                part_bytes,
                sb,
            },
            vol_label,
        ))
    }

    /// Reads partition-relative bytes from this volume.
    pub fn read_bytes(&self, rel_off: u64, dst: &mut [u8]) -> Result<(), &'static str> {
        self.reader.read_bytes(self.part_byte_start + rel_off, dst)
    }

    /// Reads and parses ext4 inode `ino`.
    pub fn read_inode(&self, ino: u32) -> Result<Inode, &'static str> {
        let (desc_off, ino_in_table) = ext4_inode_table_offsets(
            ino,
            self.sb.inodes_per_group,
            self.sb.block_size,
            self.sb.desc_size,
            self.sb.inode_size,
        )
        .ok_or("invalid inode 0")?;
        let mut desc = [0u8; 64];
        let want_d = self.sb.desc_size.min(64) as usize;
        self.read_bytes(desc_off, &mut desc[..want_d])?;
        let inode_table_blk =
            ext4_parse_bgdt_inode_table_blk(&desc[..want_d], self.sb.is_64bit, self.sb.desc_size)
                .ok_or("truncated ext4 block group descriptor")?;
        let inode_off = inode_table_blk
            .checked_mul(self.sb.block_size)
            .and_then(|b| b.checked_add(ino_in_table))
            .ok_or("ext4 inode offset overflow")?;
        let mut raw = [0u8; 256];
        let to_read = (self.sb.inode_size as usize).min(256);
        self.read_bytes(inode_off, &mut raw[..to_read])?;
        Ok(Inode::parse(&raw))
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn read_extent_internal_children(
        &self,
        node: &[u8],
        entries: usize,
        start_blk: u64,
        range_start: u64,
        range_end: u64,
        sink: &mut impl Ext4Sink,
        done: &mut u64,
        total: u64,
        level: usize,
        on_progress: &mut dyn FnMut(u64, u64) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let bs = self.sb.block_size;
        let mut child_buf = StackOrHeapBuf::<4096>::new(bs as usize);
        let start_idx = ext4_range_start_index(node, entries, start_blk);
        for i in start_idx..entries {
            let Some(idx_entry) = parse_ext4_extent_idx(node, i) else {
                break;
            };
            if idx_entry.logical_block.saturating_mul(bs) >= range_end {
                break;
            }
            if let Some(next_entry) = (i + 1 < entries)
                .then(|| parse_ext4_extent_idx(node, i + 1))
                .flatten()
                && next_entry.logical_block.saturating_mul(bs) <= range_start
            {
                continue;
            }
            self.read_bytes(idx_entry.child_block * bs, child_buf.as_mut_slice())?;
            self.read_extent_node_range(
                child_buf.as_slice(),
                range_start,
                range_end,
                sink,
                done,
                total,
                level + 1,
                on_progress,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn read_extent_node_range(
        &self,
        node: &[u8],
        range_start: u64,
        range_end: u64,
        sink: &mut impl Ext4Sink,
        done: &mut u64,
        total: u64,
        level: usize,
        on_progress: &mut dyn FnMut(u64, u64) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let hdr = parse_ext4_extent_header(node)?;
        let bs = self.sb.block_size;
        let start_blk = range_start / bs;

        if hdr.depth == 0 {
            let start_idx = ext4_range_start_index(node, hdr.entries, start_blk);
            let max_step = if total <= 4 * 1024 * 1024 {
                64 * 1024
            } else {
                512 * 1024
            };
            for i in start_idx..hdr.entries {
                let Some(leaf) = parse_ext4_extent_leaf(node, i) else {
                    break;
                };
                let ext_start = leaf.logical_block.saturating_mul(bs);
                if ext_start >= range_end {
                    break;
                }
                let ext_end = ext_start.saturating_add(leaf.block_count.saturating_mul(bs));
                let ov_start = ext_start.max(range_start);
                let ov_end = ext_end.min(range_end);
                if ov_start >= ov_end {
                    continue;
                }

                zero_gap(sink, done, ov_start - range_start, total, on_progress)?;
                let mut cur = ov_start;
                while cur < ov_end {
                    let step = (ov_end - cur).min(max_step) as usize;
                    let dst_off = cur - range_start;
                    if leaf.unwritten {
                        sink.zero_range(dst_off, step)?;
                    } else {
                        let disk_rel = leaf.phys_block * bs + (cur - ext_start);
                        sink.write_from_disk(dst_off, disk_rel, step)?;
                    }
                    cur += step as u64;
                    *done = done.saturating_add(step as u64);
                    on_progress(*done, total)?;
                }
            }
            return Ok(());
        }

        if level >= MAX_EXT4_EXTENT_DEPTH {
            return Err("ext4 extent tree too deep");
        }
        self.read_extent_internal_children(
            node,
            hdr.entries,
            start_blk,
            range_start,
            range_end,
            sink,
            done,
            total,
            level,
            on_progress,
        )
    }

    #[inline(never)]
    fn collect_extent_internal_children(
        &self,
        node: &[u8],
        entries: usize,
        total: u64,
        level: usize,
        out: &mut Vec<DiskExtent>,
    ) -> Result<(), &'static str> {
        let bs = self.sb.block_size;
        let mut child_buf = StackOrHeapBuf::<4096>::new(bs as usize);
        for i in 0..entries {
            let Some(idx_entry) = parse_ext4_extent_idx(node, i) else {
                break;
            };
            if idx_entry.logical_block.saturating_mul(bs) >= total {
                break;
            }
            self.read_bytes(idx_entry.child_block * bs, child_buf.as_mut_slice())?;
            self.collect_extent_node(child_buf.as_slice(), total, level + 1, out)?;
        }
        Ok(())
    }

    fn collect_extent_node(
        &self,
        node: &[u8],
        total: u64,
        level: usize,
        out: &mut Vec<DiskExtent>,
    ) -> Result<(), &'static str> {
        let hdr = parse_ext4_extent_header(node)?;
        let bs = self.sb.block_size;
        if hdr.depth == 0 {
            for i in 0..hdr.entries {
                let Some(leaf) = parse_ext4_extent_leaf(node, i) else {
                    break;
                };
                let file_off = leaf.logical_block.saturating_mul(bs);
                if file_off >= total {
                    break;
                }
                let len = leaf.block_count.saturating_mul(bs).min(total - file_off);
                if len == 0 {
                    continue;
                }
                push_coalesced_disk_extent(
                    out,
                    DiskExtent {
                        file_off,
                        disk_off: if leaf.unwritten {
                            0
                        } else {
                            self.part_byte_start
                                .saturating_add(leaf.phys_block.saturating_mul(bs))
                        },
                        len,
                        zero: leaf.unwritten,
                    },
                );
            }
            return Ok(());
        }

        if level >= MAX_EXT4_EXTENT_DEPTH {
            return Err("ext4 extent tree too deep");
        }
        self.collect_extent_internal_children(node, hdr.entries, total, level, out)
    }

    /// Collects coalesced physical disk extents covering the entire `inode`.
    pub fn collect_inode_extents(&self, inode: &Inode) -> Result<Vec<DiskExtent>, &'static str> {
        if inode.size == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(8);
        let bs = self.sb.block_size;
        if (inode.flags & EXT4_EXTENTS_FL) == 0 {
            let mut file_off = 0u64;
            let mut blk_idx = 0usize;
            while file_off < inode.size {
                if blk_idx >= 12 {
                    return Err("indirect non-extent ext4 blocks unsupported");
                }
                let phys_blk = le32(&inode.block_data, blk_idx * 4) as u64;
                let len = bs.min(inode.size - file_off);
                push_coalesced_disk_extent(
                    &mut out,
                    DiskExtent {
                        file_off,
                        disk_off: if phys_blk == 0 {
                            0
                        } else {
                            self.part_byte_start
                                .saturating_add(phys_blk.saturating_mul(bs))
                        },
                        len,
                        zero: phys_blk == 0,
                    },
                );
                file_off += len;
                blk_idx += 1;
            }
            return Ok(out);
        }
        self.collect_extent_node(&inode.block_data, inode.size, 0, &mut out)?;
        Ok(out)
    }

    /// Streams `[offset, offset + len)` from `inode` into `sink`, reporting progress callbacks.
    pub fn read_inode_range_sink(
        &self,
        inode: &Inode,
        offset: u64,
        len: usize,
        sink: &mut impl Ext4Sink,
        on_progress: &mut dyn FnMut(u64, u64) -> Result<(), &'static str>,
    ) -> Result<usize, &'static str> {
        if offset >= inode.size || len == 0 {
            return Ok(0);
        }
        let actual_len = (len as u64).min(inode.size - offset) as usize;
        if (inode.flags & EXT4_EXTENTS_FL) == 0 {
            let bs = self.sb.block_size;
            let mut copied = 0usize;
            while copied < actual_len {
                let pos = offset + copied as u64;
                let blk_idx = (pos / bs) as usize;
                let in_blk = (pos % bs) as usize;
                if blk_idx >= 12 {
                    return Err("indirect non-extent ext4 blocks unsupported");
                }
                let phys_blk = le32(&inode.block_data, blk_idx * 4) as u64;
                let take = (actual_len - copied).min(bs as usize - in_blk);
                if phys_blk == 0 {
                    sink.zero_range(copied as u64, take)?;
                } else {
                    sink.write_from_disk(copied as u64, phys_blk * bs + in_blk as u64, take)?;
                }
                copied += take;
            }
            on_progress(actual_len as u64, actual_len as u64)?;
            return Ok(actual_len);
        }

        let mut done = 0u64;
        self.read_extent_node_range(
            &inode.block_data,
            offset,
            offset + actual_len as u64,
            sink,
            &mut done,
            actual_len as u64,
            0,
            on_progress,
        )?;
        zero_gap(
            sink,
            &mut done,
            actual_len as u64,
            actual_len as u64,
            on_progress,
        )?;
        Ok(actual_len)
    }

    /// Reads `[offset, offset + dst.len())` from `inode` into `dst`.
    pub fn read_inode_range(
        &self,
        inode: &Inode,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<usize, &'static str> {
        let len = dst.len();
        let mut sink = SliceSink::new(&self.reader, self.part_byte_start, dst);
        let mut noop = |_, _| Ok(());
        self.read_inode_range_sink(inode, offset, len, &mut sink, &mut noop)
    }

    /// Reads the leading `min(inode.size, max_bytes)` bytes of `inode` into `buf`.
    pub fn read_inode_prefix_into(
        &self,
        inode: &Inode,
        max_bytes: usize,
        buf: &mut Vec<u8>,
    ) -> Result<(), &'static str> {
        let len = (inode.size as usize).min(max_bytes);
        buf.clear();
        buf.resize(len, 0);
        if len == 0 {
            return Ok(());
        }
        self.read_inode_range(inode, 0, buf)?;
        Ok(())
    }

    /// Visits every directory entry inside `dir_ino` until `on_entry` returns `false`.
    pub fn visit_dir_inode<F>(&self, dir_ino: u32, mut on_entry: F) -> Result<(), &'static str>
    where
        F: FnMut(u32, &str, u8) -> bool,
    {
        let inode = self.read_inode(dir_ino)?;
        if !inode.is_dir() {
            return Err("not a directory");
        }
        let total = (inode.size as usize).min(4 * 1024 * 1024);
        let bs = (self.sb.block_size as usize).max(1024);
        let mut blk_buf = StackOrHeapBuf::<4096>::new(bs);
        let mut off = 0usize;
        let mut keep_going = true;
        while off < total && keep_going {
            let chunk = bs.min(total - off);
            let buf = &mut blk_buf.as_mut_slice()[..chunk];
            let got = self.read_inode_range(&inode, off as u64, buf)?;
            if got == 0 {
                break;
            }
            for_each_ext4_dir_entry(&buf[..got], bs, |entry_ino, name, ftype| {
                keep_going = on_entry(entry_ino, name, ftype);
                keep_going
            });
            off += bs;
        }
        Ok(())
    }

    /// Lists all entries inside directory inode `dir_ino`.
    pub fn list_dir_inode(&self, dir_ino: u32) -> Result<Vec<FsDirEntry>, &'static str> {
        self.list_dir_inode_opts(dir_ino, true)
    }

    /// Lists entries inside directory inode `dir_ino`, optionally skipping per-entry inode size reads.
    pub fn list_dir_inode_opts(
        &self,
        dir_ino: u32,
        fetch_sizes: bool,
    ) -> Result<Vec<FsDirEntry>, &'static str> {
        let mut entries = Vec::with_capacity(16);
        self.visit_dir_inode(dir_ino, |entry_ino, name, ftype| {
            let (is_dir, file_size) = if ftype == 2 {
                (true, 0)
            } else if ftype == 1 {
                let sz = if fetch_sizes {
                    self.read_inode(entry_ino).map(|i| i.size).unwrap_or(0)
                } else {
                    0
                };
                (false, sz)
            } else if fetch_sizes {
                match self.read_inode(entry_ino) {
                    Ok(ci) => (ci.is_dir(), if ci.is_dir() { 0 } else { ci.size }),
                    Err(_) => (false, 0),
                }
            } else {
                (false, 0)
            };
            entries.push(FsDirEntry {
                name: String::from(name),
                inode: entry_ino,
                is_dir,
                size: file_size,
            });
            true
        })?;
        Ok(entries)
    }

    /// Looks up a single direct child entry named `target` in directory inode `dir_ino`.
    pub fn find_child_inode(&self, dir_ino: u32, target: &str) -> Result<u32, &'static str> {
        let inode = self.read_inode(dir_ino)?;
        if !inode.is_dir() {
            return Err("not a directory");
        }
        let total = (inode.size as usize).min(4 * 1024 * 1024);
        let bs = (self.sb.block_size as usize).max(1024);
        let target_bytes = target.as_bytes();
        let mut blk_buf = StackOrHeapBuf::<4096>::new(bs);
        let mut off = 0usize;
        while off < total {
            let chunk = bs.min(total - off);
            let buf = &mut blk_buf.as_mut_slice()[..chunk];
            let got = self.read_inode_range(&inode, off as u64, buf)?;
            if got == 0 {
                break;
            }
            if let Some(found) = find_ext4_dir_entry_in_block(&buf[..got], target_bytes) {
                return Ok(found);
            }
            off += bs;
        }
        Err("path not found")
    }

    fn read_symlink_target_into<'a>(
        &self,
        inode: &Inode,
        buf: &'a mut [u8; 4096],
    ) -> Result<&'a str, &'static str> {
        let sz = inode.size as usize;
        if sz == 0 || sz > buf.len() {
            return Err("invalid symlink length");
        }
        if sz <= 60 && (inode.flags & EXT4_EXTENTS_FL) == 0 {
            buf[..sz].copy_from_slice(&inode.block_data[..sz]);
            return core::str::from_utf8(&buf[..sz]).map_err(|_| "non-UTF8 symlink target");
        }
        let got = self.read_inode_range(inode, 0, &mut buf[..sz])?;
        core::str::from_utf8(&buf[..got]).map_err(|_| "non-UTF8 symlink target")
    }

    /// Reads the stored UTF-8 symlink target of `inode`.
    pub fn read_symlink_target(&self, inode: &Inode) -> Result<String, &'static str> {
        let mut stack = [0u8; 4096];
        let s = self.read_symlink_target_into(inode, &mut stack)?;
        Ok(String::from(s))
    }

    /// Resolves `path` following up to 8 symlinks and writes its canonical path into `out`.
    pub fn resolve_canonical_into(
        &self,
        path: &str,
        depth: usize,
        out: &mut String,
    ) -> Result<u32, &'static str> {
        if depth > 8 {
            return Err("symlink loop");
        }
        let comps = PathComponents::parse(path);
        let stack = comps.as_slice();
        let mut cur_ino = ROOT_INO;
        for (idx, &part) in stack.iter().enumerate() {
            let next_ino = self.find_child_inode(cur_ino, part)?;
            let inode = self.read_inode(next_ino)?;
            if inode.is_symlink() {
                let mut target_buf = [0u8; 4096];
                let target = self.read_symlink_target_into(&inode, &mut target_buf)?;
                let mut rebuilt = String::with_capacity(path.len() + target.len() + 2);
                write_ext4_rebuilt_symlink_into(
                    &stack[..idx],
                    target,
                    &stack[idx + 1..],
                    &mut rebuilt,
                );
                return self.resolve_canonical_into(&rebuilt, depth + 1, out);
            }
            cur_ino = next_ino;
        }
        out.clear();
        if stack.is_empty() {
            out.push('/');
        } else {
            let total_len: usize = stack.iter().map(|s| 1 + s.len()).sum();
            out.reserve(total_len);
            for part in stack {
                out.push('/');
                out.push_str(part);
            }
        }
        Ok(cur_ino)
    }

    fn resolve_path_only(&self, path: &str, depth: usize) -> Result<u32, &'static str> {
        if depth > 8 {
            return Err("symlink loop");
        }
        let comps = PathComponents::parse(path);
        let stack = comps.as_slice();
        let mut cur_ino = ROOT_INO;
        for (idx, &part) in stack.iter().enumerate() {
            let next_ino = self.find_child_inode(cur_ino, part)?;
            let inode = self.read_inode(next_ino)?;
            if inode.is_symlink() {
                let mut target_buf = [0u8; 4096];
                let target = self.read_symlink_target_into(&inode, &mut target_buf)?;
                let mut rebuilt = String::with_capacity(path.len() + target.len() + 2);
                write_ext4_rebuilt_symlink_into(
                    &stack[..idx],
                    target,
                    &stack[idx + 1..],
                    &mut rebuilt,
                );
                return self.resolve_path_only(&rebuilt, depth + 1);
            }
            cur_ino = next_ino;
        }
        Ok(cur_ino)
    }

    /// Resolves `path` to its target inode, following up to 8 symlinks.
    pub fn resolve_path(&self, path: &str) -> Result<u32, &'static str> {
        self.resolve_path_only(path, 0)
    }

    /// Peeks GGUF `(title, arch)` metadata from the first 32 KiB of `inode`.
    pub fn peek_gguf_metadata_with_scratch(
        &self,
        inode: &Inode,
        hdr_scratch: &mut Vec<u8>,
    ) -> (String, String) {
        if self
            .read_inode_prefix_into(inode, 32 * 1024, hdr_scratch)
            .is_err()
        {
            return (String::new(), String::new());
        }
        peek_gguf_metadata_bytes(hdr_scratch)
    }

    /// Lists and sorts directory entries for inode `ino`.
    pub fn list_dir_sorted(&self, ino: u32) -> Result<Vec<FsDirEntry>, &'static str> {
        let mut entries = self.list_dir_inode(ino)?;
        entries.sort_by(|a, b| {
            b.is_dir
                .cmp(&a.is_dir)
                .then_with(|| a.name.starts_with('.').cmp(&b.name.starts_with('.')))
                .then_with(|| {
                    a.name
                        .as_bytes()
                        .iter()
                        .map(u8::to_ascii_lowercase)
                        .cmp(b.name.as_bytes().iter().map(u8::to_ascii_lowercase))
                })
                .then_with(|| a.name.cmp(&b.name))
        });
        Ok(entries)
    }

    /// Reads a numbered UTF-8 text preview window from regular file inode `ino`.
    pub fn read_text_inode(
        &self,
        ino: u32,
        start_line: usize,
        max_lines: usize,
        max_bytes: usize,
    ) -> Result<String, &'static str> {
        let inode = self.read_inode(ino)?;
        if !inode.is_regular() {
            return Err("not a regular file");
        }
        let cap = (inode.size as usize).min(256 * 1024);
        let mut data_buf = StackOrHeapBuf::<4096>::new(cap);
        if cap > 0 {
            self.read_inode_range(&inode, 0, data_buf.as_mut_slice())?;
        }
        let text = core::str::from_utf8(data_buf.as_slice())
            .map_err(|_| "file is binary or invalid UTF-8")?;
        let mut out = String::with_capacity(max_bytes.min(4096));
        write_numbered_text_lines_into(
            text,
            TextPreviewWindow {
                start_line,
                max_lines,
                max_bytes,
            },
            "...[truncated]\n",
            Some("(empty or past end of file)"),
            &mut out,
        );
        Ok(out)
    }

    /// Reads a byte range from regular file inode `ino` (capped at 4 MiB).
    pub fn read_file_range_inode(
        &self,
        ino: u32,
        offset: u64,
        max_len: usize,
    ) -> Result<(Vec<u8>, u64), &'static str> {
        let inode = self.read_inode(ino)?;
        if !inode.is_regular() {
            return Err("not a regular file");
        }
        if offset >= inode.size {
            return Ok((Vec::new(), inode.size));
        }
        let cap = max_len.min(4 * 1024 * 1024);
        let take = ((inode.size - offset) as usize).min(cap);
        let mut buf = vec![0u8; take];
        let got = self.read_inode_range(&inode, offset, &mut buf)?;
        buf.truncate(got);
        Ok((buf, inode.size))
    }

    /// Reads an entire regular file inode up to `max_bytes`.
    pub fn read_file_all_inode(
        &self,
        path_label: &str,
        ino: u32,
        max_bytes: usize,
    ) -> Result<Vec<u8>, String> {
        let err_with = |e: &str| {
            let mut msg = String::with_capacity(path_label.len() + e.len() + 16);
            write_ext4_read_err_into(path_label, e, &mut msg);
            msg
        };
        let inode = self.read_inode(ino).map_err(err_with)?;
        if !inode.is_regular() {
            return Err(err_with("not a regular file"));
        }
        if inode.size > max_bytes as u64 {
            let mut msg = String::with_capacity(path_label.len() + 64);
            write_ext4_size_limit_err_into(path_label, max_bytes, inode.size, &mut msg);
            return Err(msg);
        }
        let total = inode.size as usize;
        if total == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![0u8; total];
        let got = self
            .read_inode_range(&inode, 0, &mut out)
            .map_err(err_with)?;
        out.truncate(got);
        Ok(out)
    }

    /// Searches filenames case-insensitively under directory `(rel, start_ino)`.
    pub fn search_files_from(
        &self,
        rel: &str,
        start_ino: u32,
        query: &str,
        max_results: usize,
    ) -> Result<Vec<String>, &'static str> {
        if query.is_empty() {
            return Err("empty search query");
        }
        let mut results = Vec::with_capacity(max_results.min(32));
        let mut stack: Vec<(String, u32, usize)> = vec![(String::from(rel), start_ino, 0)];
        let mut visited_dirs = 0usize;

        while let Some((cur_path, ino, depth)) = stack.pop() {
            if results.len() >= max_results || visited_dirs >= 64 {
                break;
            }
            visited_dirs += 1;
            let _ = self.visit_dir_inode(ino, |entry_ino, name, ftype| {
                if results.len() >= max_results {
                    return false;
                }
                if ext4_is_skipped_search_dir(name) {
                    return true;
                }
                let is_dir = ftype == 2
                    || (ftype == 0 && self.read_inode(entry_ino).is_ok_and(|ci| ci.is_dir()));
                let matched = ascii_contains_ignore_case(name, query);
                let push_child = is_dir && depth < 3;
                if !matched && !push_child {
                    return true;
                }
                let mut full = String::with_capacity(cur_path.len() + name.len() + 2);
                ext4_write_joined_path_into(
                    &cur_path,
                    name,
                    matched && !push_child && is_dir,
                    &mut full,
                );
                if matched {
                    if push_child {
                        let mut hit = String::with_capacity(cur_path.len() + name.len() + 2);
                        ext4_write_joined_path_into(&cur_path, name, true, &mut hit);
                        results.push(hit);
                        stack.push((full, entry_ino, depth + 1));
                    } else {
                        results.push(full);
                    }
                } else if push_child {
                    stack.push((full, entry_ino, depth + 1));
                }
                true
            });
        }
        Ok(results)
    }

    /// Recursively greps UTF-8 files under `(rel, start_ino)` for case-insensitive `pattern`.
    pub fn grep_dir_from(
        &self,
        dir_label: &str,
        rel: &str,
        start_ino: u32,
        pattern: &str,
        max_hits: usize,
    ) -> Result<String, &'static str> {
        let pat = pattern.trim();
        if pat.is_empty() {
            return Err("empty grep pattern");
        }
        let limit = max_hits.clamp(1, 40);
        let mut out = String::with_capacity(512);
        let mut file_scratch = Vec::new();
        let mut hits = 0usize;
        let mut files_scanned = 0usize;
        let mut dirs_visited = 0usize;
        let mut stack: Vec<(String, u32, usize)> = vec![(String::from(rel), start_ino, 0)];

        while let Some((cur_path, ino, depth)) = stack.pop() {
            if hits >= limit || dirs_visited >= 64 || files_scanned >= 256 {
                break;
            }
            dirs_visited += 1;
            let _ = self.visit_dir_inode(ino, |entry_ino, name, ftype| {
                if hits >= limit || files_scanned >= 256 {
                    return false;
                }
                if ext4_is_skipped_search_dir(name) {
                    return true;
                }
                if ftype == 2 {
                    if depth < 3 {
                        let mut full = String::with_capacity(cur_path.len() + name.len() + 2);
                        ext4_write_joined_path_into(&cur_path, name, false, &mut full);
                        stack.push((full, entry_ino, depth + 1));
                    }
                    return true;
                }
                let Ok(inode) = self.read_inode(entry_ino) else {
                    return true;
                };
                if inode.is_dir() {
                    if depth < 3 {
                        let mut full = String::with_capacity(cur_path.len() + name.len() + 2);
                        ext4_write_joined_path_into(&cur_path, name, false, &mut full);
                        stack.push((full, entry_ino, depth + 1));
                    }
                    return true;
                }
                if !inode.is_regular() || inode.size == 0 || inode.size > 512 * 1024 {
                    return true;
                }
                files_scanned += 1;
                let cap = (inode.size as usize).min(128 * 1024);
                if self
                    .read_inode_prefix_into(&inode, cap, &mut file_scratch)
                    .is_err()
                {
                    return true;
                }
                let data = file_scratch.as_slice();
                if ext4_should_skip_binary_sample(data) {
                    return true;
                }
                let Ok(text) = core::str::from_utf8(data) else {
                    return true;
                };
                for (li, line) in text.lines().enumerate() {
                    if ascii_contains_ignore_case(line, pat) {
                        let snippet = ext4_truncate_utf8_at_max(line.trim(), 140);
                        write_ext4_grep_hit_line_into(&mut out, &cur_path, name, li + 1, snippet);
                        hits += 1;
                        if hits >= limit || out.len() >= 2600 {
                            break;
                        }
                    }
                }
                true
            });
        }
        if hits == 0 {
            write_ext4_grep_zero_summary_into(&mut out, pattern, dir_label, files_scanned);
            Ok(out)
        } else {
            write_ext4_grep_hits_summary_into(&mut out, hits, files_scanned);
            Ok(out)
        }
    }
}

/// Physical disk index and `(optional_disk_byte_offset, byte_len)` spans for a file range.
pub type Ext4Places = (usize, Vec<(Option<u64>, usize)>);

/// Cached random-access reader for large ext4 files (with a 32-slot extent-block LRU cache).
#[derive(Clone)]
pub struct Ext4OpenFile {
    /// Mounted volume index chosen by caller.
    pub vol_idx: usize,
    /// Inode number.
    pub number: u32,
    /// Cached parsed inode.
    pub inode: Inode,
    ext_cache: Vec<(u64, Vec<u8>)>,
    last_ext: Option<(u64, u64, u64, bool)>,
}

impl Ext4OpenFile {
    /// Opens regular file inode `ino` on `vol`.
    pub fn open_inode<R: BlockReader>(vol: &Ext4Volume<R>, ino: u32) -> Result<Self, &'static str> {
        let inode = vol.read_inode(ino)?;
        if !inode.is_regular() {
            return Err("not a regular file");
        }
        let ext_cache = if (inode.flags & EXT4_EXTENTS_FL) != 0
            && ext4_inode_needs_ext_cache(&inode.block_data)
        {
            Vec::with_capacity(32)
        } else {
            Vec::new()
        };
        Ok(Self {
            vol_idx: vol.vol_idx,
            number: ino,
            inode,
            ext_cache,
            last_ext: None,
        })
    }

    /// Returns the logical file size in bytes.
    pub fn size(&self) -> u64 {
        self.inode.size
    }

    /// Formats the content fingerprint (`uuid:ino:size:age...`) of this file on `vol`.
    pub fn stamp_on<R: BlockReader>(&self, vol: &Ext4Volume<R>) -> Result<String, &'static str> {
        let mut uuid = [0u8; 16];
        vol.read_bytes(1024 + 0x68, &mut uuid)?;
        let mut out = String::with_capacity(80);
        write_ext4_openfile_stamp_into(
            u128::from_be_bytes(uuid),
            self.number,
            self.inode.size,
            self.inode.age,
            &mut out,
        );
        Ok(out)
    }

    fn load_ext_block<'a, R: BlockReader>(
        vol: &Ext4Volume<R>,
        cache: &'a mut Vec<(u64, Vec<u8>)>,
        blk: u64,
    ) -> Result<&'a [u8], &'static str> {
        if let Some(pos) = cache.iter().position(|(b, _)| *b == blk) {
            if pos + 1 < cache.len() {
                let entry = cache.remove(pos);
                cache.push(entry);
            }
            return Ok(cache[cache.len() - 1].1.as_slice());
        }
        let bs = vol.sb.block_size as usize;
        let mut buf = if cache.len() >= 32 {
            let mut reused = cache.remove(0).1;
            if reused.len() != bs {
                reused.resize(bs, 0);
            }
            reused
        } else {
            vec![0u8; bs]
        };
        vol.read_bytes(blk * vol.sb.block_size, &mut buf)?;
        cache.push((blk, buf));
        Ok(cache[cache.len() - 1].1.as_slice())
    }

    /// Looks up the extent or sparse hole covering byte position `pos`.
    pub fn lookup_extent<R: BlockReader>(
        &mut self,
        vol: &Ext4Volume<R>,
        pos: u64,
    ) -> Result<(u64, u64, u64, bool), &'static str> {
        if let Some(e) = self.last_ext
            && pos >= e.0
            && pos < e.1
        {
            return Ok(e);
        }
        let bs = vol.sb.block_size;
        let lblk = pos / bs;
        let mut cur_blk: Option<u64> = None;
        for _depth in 0..8 {
            let node: &[u8] = match cur_blk {
                None => &self.inode.block_data,
                Some(b) => Self::load_ext_block(vol, &mut self.ext_cache, b)?,
            };
            let hdr = parse_ext4_extent_header(node)?;
            if hdr.entries == 0 {
                return Ok((pos, self.inode.size, 0, true));
            }
            let lo = ext4_upper_bound(node, hdr.entries, lblk);
            if hdr.depth == 0 {
                if lo == 0 {
                    let first_b = le32(node, 12) as u64;
                    return Ok((lblk * bs, (first_b * bs).min(self.inode.size), 0, true));
                }
                let idx = lo - 1;
                let leaf = parse_ext4_extent_leaf(node, idx).ok_or("truncated ext4 extent node")?;
                let ext_start = leaf.logical_block * bs;
                let ext_end = ext_start.saturating_add(leaf.block_count * bs);
                if pos < ext_end {
                    let res = (ext_start, ext_end, leaf.phys_block * bs, leaf.unwritten);
                    self.last_ext = Some(res);
                    return Ok(res);
                }
                let hole_end = if idx + 1 < hdr.entries {
                    (le32(node, 12 + (idx + 1) * 12) as u64) * bs
                } else {
                    (lblk + 1) * bs
                };
                return Ok((ext_end, hole_end.max(pos + 1), 0, true));
            }
            if lo == 0 {
                let first_b = le32(node, 12) as u64;
                return Ok((lblk * bs, (first_b * bs).min(self.inode.size), 0, true));
            }
            let idx_entry =
                parse_ext4_extent_idx(node, lo - 1).ok_or("truncated ext4 extent node")?;
            cur_blk = Some(idx_entry.child_block);
        }
        Err("ext4 extent tree too deep")
    }

    /// Reads up to `dst.len()` bytes starting at `offset` on `vol`.
    pub fn read_at_on<R: BlockReader>(
        &mut self,
        vol: &Ext4Volume<R>,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<usize, &'static str> {
        if offset >= self.inode.size || dst.is_empty() {
            return Ok(0);
        }
        let want = (dst.len() as u64).min(self.inode.size - offset) as usize;
        if (self.inode.flags & EXT4_EXTENTS_FL) == 0 {
            return vol.read_inode_range(&self.inode, offset, &mut dst[..want]);
        }
        let mut done = 0usize;
        while done < want {
            let (place, take) = self.next_place(vol, offset + done as u64, want - done)?;
            let part = &mut dst[done..done + take];
            match place {
                None => part.fill(0),
                Some(at) => vol.read_bytes(at, part)?,
            }
            done += take;
        }
        Ok(done)
    }

    fn next_place<R: BlockReader>(
        &mut self,
        vol: &Ext4Volume<R>,
        at: u64,
        len: usize,
    ) -> Result<(Option<u64>, usize), &'static str> {
        let (start, end, phys, unwritten) = self.lookup_extent(vol, at)?;
        let take = ((end - at) as usize).min(len).max(1);
        Ok(((!unwritten).then(|| phys + (at - start)), take))
    }

    /// Returns `(disk_idx, [(Option<disk_byte_offset>, len)])` for `[offset, offset + len)`.
    pub fn places_on<R: BlockReader>(
        &mut self,
        vol: &Ext4Volume<R>,
        offset: u64,
        len: usize,
    ) -> Result<Ext4Places, &'static str> {
        if (self.inode.flags & EXT4_EXTENTS_FL) == 0 {
            return Err("the file has no extents");
        }
        let end = offset.saturating_add(len as u64).min(self.inode.size);
        let (mut at, mut places) = (offset, Vec::with_capacity(8));
        while at < end {
            let (place, take) = self.next_place(vol, at, (end - at) as usize)?;
            places.push((place.map(|place| vol.part_byte_start + place), take));
            at += take as u64;
        }
        Ok((vol.disk_idx, places))
    }

    /// Resolves and verifies non-sparse, initialized 4 KiB-aligned physical extents covering `[0, required_bytes)`.
    pub fn verified_physical_extents_on<R: BlockReader>(
        &mut self,
        vol: &Ext4Volume<R>,
        required_bytes: u64,
    ) -> Result<Vec<PhysicalExtent>, &'static str> {
        const MAX_HOME_EXTENTS: usize = 4096;
        if required_bytes == 0 || !required_bytes.is_multiple_of(4096) {
            return Err("home image size not 4 KiB-aligned");
        }
        if self.inode.size < required_bytes {
            return Err("home image smaller than CRANVOL1 header capacity");
        }
        if (self.inode.flags & EXT4_EXTENTS_FL) == 0 {
            return Err("home image does not use ext4 extents");
        }
        if vol.sb.block_size < 4096 || !vol.part_byte_start.is_multiple_of(4096) {
            return Err("ext4 partition not 4 KiB-aligned");
        }

        let mut extents: Vec<PhysicalExtent> = Vec::with_capacity(8);
        let mut pos = 0u64;
        while pos < required_bytes {
            let (es, ee, phys_rel, unwritten) = self.lookup_extent(vol, pos)?;
            if unwritten || ee <= pos || es > pos {
                return Err("home image contains sparse hole or unwritten extent");
            }
            let take = (ee - pos).min(required_bytes - pos);
            if take == 0 || !take.is_multiple_of(4096) {
                return Err("home image extent not 4 KiB-aligned");
            }
            let inner = pos - es;
            let rel_phys = phys_rel
                .checked_add(inner)
                .ok_or("extent offset overflow")?;
            let rel_end = rel_phys.checked_add(take).ok_or("extent end overflow")?;
            if rel_end > vol.part_bytes {
                return Err("home image extent escapes ext4 partition");
            }
            let abs_phys = vol
                .part_byte_start
                .checked_add(rel_phys)
                .ok_or("NVMe physical offset overflow")?;
            if !abs_phys.is_multiple_of(4096) {
                return Err("home image physical offset not 4 KiB-aligned");
            }
            if let Some(prev) = extents.last_mut()
                && prev.phys_start.checked_add(prev.len) == Some(abs_phys)
            {
                prev.len = prev.len.checked_add(take).ok_or("extent length overflow")?;
            } else {
                if extents.len() >= MAX_HOME_EXTENTS {
                    return Err("home image exceeds maximum extent count");
                }
                extents.push(PhysicalExtent {
                    log_start: pos,
                    phys_start: abs_phys,
                    len: take,
                });
            }
            pos = pos.checked_add(take).ok_or("extent cursor overflow")?;
        }
        Ok(extents)
    }
}

/// Random-access reader trait for nested ext4 container `.img` files.
pub trait NestedExt4Reader {
    /// Reads up to `dst.len()` bytes starting at `offset`, returning the byte count read.
    fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<usize, &'static str>;
}

fn nested_parse_super<F: NestedExt4Reader>(file: &mut F) -> Option<Ext4Super> {
    let mut sb = [0u8; SUPERBLOCK];
    (file.read_at(SUPERBLOCK as u64, &mut sb).ok()? == sb.len()).then(|| parse_super(&sb))?
}

fn nested_read_inode<F: NestedExt4Reader>(file: &mut F, sb: &Ext4Super, ino: u32) -> Option<Inode> {
    if ino == 0 {
        return None;
    }
    let (desc_off, ino_in_table) = ext4_inode_table_offsets(
        ino,
        sb.inodes_per_group,
        sb.block_size,
        sb.desc_size,
        sb.inode_size,
    )?;
    let mut desc = [0u8; 64];
    let want_d = (sb.desc_size as usize).min(64);
    if file.read_at(desc_off, &mut desc[..want_d]).ok()? != want_d {
        return None;
    }
    let inode_table_blk =
        ext4_parse_bgdt_inode_table_blk(&desc[..want_d], sb.is_64bit, sb.desc_size)?;
    let inode_off = inode_table_blk
        .checked_mul(sb.block_size)?
        .checked_add(ino_in_table)?;
    let mut raw = [0u8; 256];
    let to_read = (sb.inode_size as usize).min(256);
    if file.read_at(inode_off, &mut raw[..to_read]).ok()? != to_read {
        return None;
    }
    Some(Inode::parse(&raw))
}

fn nested_read_bytes_slice<F: NestedExt4Reader>(
    file: &mut F,
    sb: &Ext4Super,
    inode: &Inode,
    out: &mut [u8],
) -> Option<()> {
    let total = out.len();
    let bs = sb.block_size;
    if (inode.flags & EXT4_EXTENTS_FL) != 0 {
        let node = &inode.block_data;
        if ext4_nested_leaf_extent(node, 0, bs, total).is_err() {
            return None;
        }
        for i in 0..4usize {
            let Ok(Some(copy)) = ext4_nested_leaf_extent(node, i, bs, total) else {
                continue;
            };
            let _ = file.read_at(
                copy.phys_byte_off,
                &mut out[copy.dst_start..copy.dst_start + copy.copy_len],
            );
        }
        Some(())
    } else {
        for i in 0..12usize {
            let dst_start = i * (bs as usize);
            if dst_start >= total {
                break;
            }
            let blk = le32(&inode.block_data, i * 4) as u64;
            if blk == 0 {
                continue;
            }
            let len = (bs as usize).min(total - dst_start);
            let _ = file.read_at(blk * bs, &mut out[dst_start..dst_start + len]);
        }
        Some(())
    }
}

fn nested_read_bytes_into<F: NestedExt4Reader>(
    file: &mut F,
    sb: &Ext4Super,
    inode: &Inode,
    out: &mut Vec<u8>,
) -> Option<()> {
    let total = (inode.size as usize).min(256 * 1024);
    out.clear();
    out.resize(total, 0);
    nested_read_bytes_slice(file, sb, inode, out)
}

fn nested_read_dir_bytes_into<F: NestedExt4Reader>(
    file: &mut F,
    sb: &Ext4Super,
    dir_ino: u32,
    out: &mut Vec<u8>,
) -> Option<()> {
    let inode = nested_read_inode(file, sb, dir_ino).filter(Inode::is_dir)?;
    nested_read_bytes_into(file, sb, &inode, out)
}

fn nested_read_text<F: NestedExt4Reader>(
    file: &mut F,
    sb: &Ext4Super,
    ino: u32,
    most: usize,
) -> Option<String> {
    let inode = nested_read_inode(file, sb, ino)
        .filter(|inode| inode.is_regular() && inode.size as usize <= most)?;
    let mut bytes = Vec::new();
    nested_read_bytes_into(file, sb, &inode, &mut bytes)?;
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

fn nested_find_child_with_buf<F: NestedExt4Reader>(
    file: &mut F,
    sb: &Ext4Super,
    dir_ino: u32,
    target: &[u8],
    scratch: &mut Vec<u8>,
) -> Option<u32> {
    nested_read_dir_bytes_into(file, sb, dir_ino, scratch)?;
    find_ext4_dir_entry_multi_block(scratch, sb.block_size as usize, target)
}

fn nested_desktop_entries<F: NestedExt4Reader>(
    file: &mut F,
    sb: &Ext4Super,
    scratch: &mut Vec<u8>,
) -> Vec<String> {
    let folder = ["usr", "share", "applications"]
        .iter()
        .try_fold(ROOT_INO, |ino, name| {
            nested_find_child_with_buf(file, sb, ino, name.as_bytes(), scratch)
        });
    if folder
        .and_then(|ino| nested_read_dir_bytes_into(file, sb, ino, scratch))
        .is_none()
    {
        return Vec::new();
    }
    let mut entries: Vec<_> = Ext4DirEntryIter::new(scratch, sb.block_size as usize)
        .filter(|(_, name)| name.ends_with(b".desktop"))
        .collect();
    entries.sort_unstable_by_key(|(_, name)| *name);
    entries
        .into_iter()
        .take(MAX_ENTRIES)
        .filter_map(|(ino, _)| nested_read_text(file, sb, ino, MAX_ENTRY_BYTES))
        .collect()
}

/// Inspects a nested ext4 container image for `/apps/*.sh`, `/etc/cran-*` markers, and `.desktop` entries.
pub fn inspect_container_image<F: NestedExt4Reader>(
    mut file: F,
    image: String,
    path: String,
    size_bytes: u64,
) -> Option<DiscoveredContainerImage> {
    let sb = nested_parse_super(&mut file)?;
    let mut dir_scratch = Vec::with_capacity(sb.block_size as usize);
    nested_read_dir_bytes_into(&mut file, &sb, ROOT_INO, &mut dir_scratch)?;
    let root = scan_ext4_root_markers(&dir_scratch, sb.block_size as usize);

    let mut programs: Vec<String> = Vec::new();
    let mut program_types: Vec<ProgramTypes> = Vec::new();
    let mut names = Vec::new();
    if let Some(aino) = root.apps_ino
        && nested_read_dir_bytes_into(&mut file, &sb, aino, &mut dir_scratch).is_some()
    {
        let bs = sb.block_size as usize;
        for (_, name_bytes) in Ext4DirEntryIter::new(&dir_scratch, bs) {
            if let Ok(name) = core::str::from_utf8(name_bytes)
                && let Some(stem) = name.strip_suffix(".sh")
                && ext4_is_valid_container_ident(stem)
                && !programs.iter().any(|p| p == stem)
            {
                programs.push(String::from(stem));
            }
        }
        if root.has_cran_open_v1 {
            let mut open_buf = Vec::new();
            program_types.reserve(programs.len());
            for stem in &programs {
                let loaded = find_ext4_suffixed_inode(&dir_scratch, bs, stem, ".open")
                    .and_then(|ino| nested_read_inode(&mut file, &sb, ino))
                    .filter(|inode| inode.is_regular() && inode.size as usize <= MAX_TYPES_BYTES)
                    .and_then(|inode| nested_read_bytes_into(&mut file, &sb, &inode, &mut open_buf))
                    .is_some();
                if loaded {
                    match core::str::from_utf8(&open_buf) {
                        Ok(text) => program_types.push(ProgramTypes::new(&image, stem, Some(text))),
                        Err(_) => {
                            let lossy = String::from_utf8_lossy(&open_buf);
                            program_types.push(ProgramTypes::new(
                                &image,
                                stem,
                                Some(lossy.as_ref()),
                            ));
                        }
                    }
                } else {
                    program_types.push(ProgramTypes::new(&image, stem, None));
                }
            }
        }
        let scripts: Vec<_> = programs
            .iter()
            .map(|stem| find_ext4_suffixed_inode(&dir_scratch, bs, stem, ".sh"))
            .collect();
        let entries = nested_desktop_entries(&mut file, &sb, &mut dir_scratch);
        for (stem, ino) in programs.iter().zip(scripts) {
            let script = ino
                .filter(|_| !entries.is_empty())
                .and_then(|ino| nested_read_text(&mut file, &sb, ino, MAX_ENTRY_BYTES));
            let Some(found) = script.and_then(|text| described_by_entries(&text, &entries)) else {
                continue;
            };
            if !root.has_cran_open_v1 {
                program_types.push(ProgramTypes {
                    image: image.clone(),
                    program: stem.clone(),
                    opens: Opens::Listed(found.types),
                });
            }
            names.extend(found.name.map(|name| (stem.clone(), name)));
        }
    }
    programs.sort();

    let etc = root
        .etc_ino
        .and_then(|eino| {
            nested_read_dir_bytes_into(&mut file, &sb, eino, &mut dir_scratch)?;
            Some(scan_ext4_etc_markers(&dir_scratch, sb.block_size as usize))
        })
        .unwrap_or_default();
    if !etc.is_guest && programs.is_empty() {
        return None;
    }
    Some(DiscoveredContainerImage {
        image,
        path,
        size_mib: size_bytes >> 20,
        programs,
        has_home: etc.has_home,
        has_audio: etc.has_audio,
        has_vfs_ro: etc.has_vfs_ro,
        has_venus_core: etc.has_venus_core,
        has_vr_audio: etc.has_vr_audio,
        runs_windows_programs: root.has_windows_folder,
        program_types,
        names,
    })
}

/// Reads UTF-8 text file `file_name` from the root directory of a nested container image.
pub fn read_nested_root_file<F: NestedExt4Reader>(
    mut file: F,
    file_name: &str,
) -> Result<Option<String>, String> {
    let broken = || String::from("cannot read the installed image");
    let sb = nested_parse_super(&mut file).ok_or_else(broken)?;
    let mut scratch = Vec::with_capacity(sb.block_size as usize);
    nested_read_dir_bytes_into(&mut file, &sb, ROOT_INO, &mut scratch).ok_or_else(broken)?;
    let Some(ino) =
        find_ext4_dir_entry_multi_block(&scratch, sb.block_size as usize, file_name.as_bytes())
    else {
        return Ok(None);
    };
    let inode = nested_read_inode(&mut file, &sb, ino)
        .filter(Inode::is_regular)
        .ok_or_else(broken)?;
    nested_read_bytes_into(&mut file, &sb, &inode, &mut scratch).ok_or_else(broken)?;
    String::from_utf8(scratch).map(Some).map_err(|_| broken())
}

/// Lists entry names inside `folder` of a nested ext4 container image.
pub fn read_nested_folder<F: NestedExt4Reader>(mut file: F, folder: &str) -> Option<Vec<String>> {
    let sb = nested_parse_super(&mut file)?;
    let mut ino = ROOT_INO;
    let mut scratch = Vec::with_capacity(sb.block_size as usize);
    for part in folder.split('/') {
        ino = nested_find_child_with_buf(&mut file, &sb, ino, part.as_bytes(), &mut scratch)?;
    }
    nested_read_dir_bytes_into(&mut file, &sb, ino, &mut scratch)?;
    let mut out = Vec::new();
    for (_, name_bytes) in Ext4DirEntryIter::new(&scratch, sb.block_size as usize) {
        if let Ok(name) = core::str::from_utf8(name_bytes) {
            out.push(String::from(name));
        }
    }
    Some(out)
}

/// Returns `true` when `file_name` exists in the root directory of a nested ext4 container image.
pub fn nested_has_root_file<F: NestedExt4Reader>(mut file: F, file_name: &str) -> bool {
    let Some(sb) = nested_parse_super(&mut file) else {
        return false;
    };
    let Some(inode) = nested_read_inode(&mut file, &sb, ROOT_INO).filter(Inode::is_dir) else {
        return false;
    };
    let total = (inode.size as usize).min(256 * 1024);
    let mut dir_buf = StackOrHeapBuf::<4096>::new(total);
    if nested_read_bytes_slice(&mut file, &sb, &inode, dir_buf.as_mut_slice()).is_none() {
        return false;
    }
    find_ext4_dir_entry_multi_block(
        dir_buf.as_slice(),
        sb.block_size as usize,
        file_name.as_bytes(),
    )
    .is_some()
}

/// Reads up to 256 KiB from `/apps/<name>` inside a nested ext4 container image.
pub fn read_nested_app_file<F: NestedExt4Reader>(
    mut file: F,
    name: &str,
) -> Result<Option<Vec<u8>>, String> {
    let broken = || String::from("cannot read the installed image");
    let sb = nested_parse_super(&mut file).ok_or_else(broken)?;
    let mut ino = ROOT_INO;
    let mut scratch = Vec::with_capacity(sb.block_size as usize);
    for part in ["apps", name] {
        nested_read_dir_bytes_into(&mut file, &sb, ino, &mut scratch).ok_or_else(broken)?;
        let Some(found) =
            find_ext4_dir_entry_multi_block(&scratch, sb.block_size as usize, part.as_bytes())
        else {
            return Ok(None);
        };
        ino = found;
    }
    let inode = nested_read_inode(&mut file, &sb, ino)
        .filter(Inode::is_regular)
        .ok_or_else(broken)?;
    nested_read_bytes_into(&mut file, &sb, &inode, &mut scratch).ok_or_else(broken)?;
    Ok(Some(scratch))
}
