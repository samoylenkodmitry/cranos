//! Read-only GPT + ext4 (64-bit extents) filesystem driver over bare-metal NVMe.
//!
//! Powers:
//! - Instant SSD discovery of `.gguf` models (with fast header metadata peeking)
//!   and high-speed DMA streaming directly into the 2 MiB-aligned Model Arena.
//! - Read-only LLM file exploration tools (`list_files`, `read_file`, `search_files`).

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::disk_look::DiskPartition;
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
    ModelSourcePrefix, for_each_ext4_dir_entry, write_ext4_home_subpath_into,
    write_ext4_joined_path_into, write_ext4_openfile_stamp_into, write_ext4_read_err_into,
    write_ext4_rebuilt_symlink_into, write_ext4_size_limit_err_into, write_model_display_path_into,
};
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::{
    ext4_is_gguf_filename, ext4_is_skipped_search_dir, ext4_is_valid_container_ident,
    ext4_parse_label_str, ext4_truncate_utf8_at_max, ext4_write_joined_path_into,
    write_ext4_grep_hit_line_into, write_ext4_grep_hits_summary_into,
    write_ext4_grep_zero_summary_into,
};
use cranos_runtime::kernel_pass3_net_snap_nvexec_ext4_hotpath::{
    ext4_inode_needs_ext_cache, find_ext4_suffixed_inode,
};
use cranos_runtime::linux_app::image_disk;
use cranos_runtime::program_types::{
    MAX_ENTRIES, MAX_ENTRY_BYTES, MAX_TYPES_BYTES, Opens, ProgramTypes, described_by_entries,
};
use cranos_runtime::read_later::Kept;
use cranos_runtime::storage_fs_hotpath::{
    Ext4DirEntryIter, PathComponents, TextPreviewWindow, ascii_contains_ignore_case,
    find_ext4_dir_entry_multi_block, peek_gguf_metadata_borrowed, scan_ext4_etc_markers,
    scan_ext4_root_markers, write_numbered_text_lines_into,
};
use cranos_runtime::storage_service::Ext4Part;

use crate::block;
use crate::kprintln;
use crate::sync::SpinMutex;

const EXT4_SUPER_MAGIC: u16 = 0xEF53;
const EXT4_FEATURE_INCOMPAT_64BIT: u32 = 0x0080;
const EXT4_EXTENTS_FL: u32 = 0x0008_0000;
const ROOT_INO: u32 = 2;
const MAX_EXT4_EXTENT_DEPTH: usize = 6;

#[derive(Clone, Copy)]
struct Ext4Super {
    block_size: u64,
    inodes_per_group: u32,
    inode_size: u16,
    desc_size: u16,
    is_64bit: bool,
}

#[derive(Clone)]
pub struct Ext4Volume {
    pub vol_idx: usize,
    pub disk_idx: usize,
    pub part_byte_start: u64,
    pub part_bytes: u64,
    sb: Ext4Super,
}

#[derive(Clone, Debug)]
pub struct FsDirEntry {
    pub name: String,
    #[expect(dead_code)]
    pub inode: u32,
    pub is_dir: bool,
    pub size: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelSource {
    Ext4,
    Exfat,
    Iso,
}

#[derive(Clone, Debug)]
pub struct DiscoveredModel {
    pub source: ModelSource,
    pub vol_idx: usize,
    pub inode: u32,
    pub path: String,
    pub filename: String,
    pub size_bytes: u64,
    pub arch: String,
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

#[derive(Clone, Copy)]
struct Inode {
    mode: u16,
    size: u64,
    flags: u32,
    block_data: [u8; 60],
    age: [u32; 5],
}

impl Inode {
    fn parse(raw: &[u8; 256]) -> Self {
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

    fn is_dir(&self) -> bool {
        (self.mode & 0xF000) == 0x4000
    }

    fn is_regular(&self) -> bool {
        (self.mode & 0xF000) == 0x8000
    }

    fn is_symlink(&self) -> bool {
        (self.mode & 0xF000) == 0xA000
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
    dst_phys: u64,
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
        unsafe { core::ptr::write_bytes((dst_phys + *done) as *mut u8, 0, step as usize) };
        *done += step;
        on_progress(*done, total)?;
    }
    Ok(())
}

impl Ext4Volume {
    fn read_bytes(&self, rel_off: u64, dst: &mut [u8]) -> Result<(), &'static str> {
        block::read_bytes(self.disk_idx, self.part_byte_start + rel_off, dst)
    }

    fn read_bytes_phys(&self, rel_off: u64, dst_phys: u64, len: usize) -> Result<(), &'static str> {
        block::read_bytes_phys(self.disk_idx, self.part_byte_start + rel_off, dst_phys, len)
    }

    fn read_inode(&self, ino: u32) -> Result<Inode, &'static str> {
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
        dst_phys: u64,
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
                dst_phys,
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
        dst_phys: u64,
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

                zero_gap(dst_phys, done, ov_start - range_start, total, on_progress)?;
                let mut cur = ov_start;
                while cur < ov_end {
                    let step = (ov_end - cur).min(max_step) as usize;
                    let dst_off = cur - range_start;
                    let target_phys = dst_phys + dst_off;
                    if leaf.unwritten {
                        unsafe {
                            core::ptr::write_bytes(target_phys as *mut u8, 0, step);
                        }
                    } else {
                        let disk_rel = leaf.phys_block * bs + (cur - ext_start);
                        self.read_bytes_phys(disk_rel, target_phys, step)?;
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
            dst_phys,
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
        out: &mut Vec<cranos_runtime::model_load::DiskExtent>,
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
        out: &mut Vec<cranos_runtime::model_load::DiskExtent>,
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
                    cranos_runtime::model_load::DiskExtent {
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

    fn collect_inode_extents(
        &self,
        inode: &Inode,
    ) -> Result<Vec<cranos_runtime::model_load::DiskExtent>, &'static str> {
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
                    cranos_runtime::model_load::DiskExtent {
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

    fn read_inode_range_phys(
        &self,
        inode: &Inode,
        offset: u64,
        len: usize,
        dst_phys: u64,
        on_progress: &mut dyn FnMut(u64, u64) -> Result<(), &'static str>,
    ) -> Result<usize, &'static str> {
        if offset >= inode.size || len == 0 {
            return Ok(0);
        }
        let actual_len = (len as u64).min(inode.size - offset) as usize;
        if (inode.flags & EXT4_EXTENTS_FL) == 0 {
            // Classic ext2/ext3 direct blocks fallback (first 12 blocks) for tiny files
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
                let target = dst_phys + copied as u64;
                if phys_blk == 0 {
                    unsafe { core::ptr::write_bytes(target as *mut u8, 0, take) };
                } else {
                    self.read_bytes_phys(phys_blk * bs + in_blk as u64, target, take)?;
                }
                copied += take;
            }
            on_progress(actual_len as u64, actual_len as u64)?;
            return Ok(actual_len);
        }

        // Track logical progress across leaves, including sparse ranges.
        let mut done = 0u64;
        self.read_extent_node_range(
            &inode.block_data,
            offset,
            offset + actual_len as u64,
            dst_phys,
            &mut done,
            actual_len as u64,
            0,
            on_progress,
        )?;
        zero_gap(
            dst_phys,
            &mut done,
            actual_len as u64,
            actual_len as u64,
            on_progress,
        )?;
        Ok(actual_len)
    }

    fn read_inode_prefix_into(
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
        let mut noop = |_, _| Ok(());
        self.read_inode_range_phys(inode, 0, len, buf.as_mut_ptr() as u64, &mut noop)?;
        Ok(())
    }

    fn visit_dir_inode<F>(&self, dir_ino: u32, mut on_entry: F) -> Result<(), &'static str>
    where
        F: FnMut(u32, &str, u8) -> bool,
    {
        let inode = self.read_inode(dir_ino)?;
        if !inode.is_dir() {
            return Err("not a directory");
        }
        let total = (inode.size as usize).min(4 * 1024 * 1024);
        let bs = (self.sb.block_size as usize).max(1024);
        let mut noop = |_, _| Ok(());
        let mut blk_buf = StackOrHeapBuf::<4096>::new(bs);
        let mut off = 0usize;
        let mut keep_going = true;
        while off < total && keep_going {
            let chunk = bs.min(total - off);
            let buf = &mut blk_buf.as_mut_slice()[..chunk];
            let got = self.read_inode_range_phys(
                &inode,
                off as u64,
                chunk,
                buf.as_mut_ptr() as u64,
                &mut noop,
            )?;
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

    fn list_dir_inode(&self, dir_ino: u32) -> Result<Vec<FsDirEntry>, &'static str> {
        self.list_dir_inode_opts(dir_ino, true)
    }

    fn list_dir_inode_opts(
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

    fn find_child_inode(&self, dir_ino: u32, target: &str) -> Result<u32, &'static str> {
        let inode = self.read_inode(dir_ino)?;
        if !inode.is_dir() {
            return Err("not a directory");
        }
        let total = (inode.size as usize).min(4 * 1024 * 1024);
        let bs = (self.sb.block_size as usize).max(1024);
        let target_bytes = target.as_bytes();
        let mut noop = |_, _| Ok(());
        let mut blk_buf = StackOrHeapBuf::<4096>::new(bs);
        let mut off = 0usize;
        while off < total {
            let chunk = bs.min(total - off);
            let buf = &mut blk_buf.as_mut_slice()[..chunk];
            let got = self.read_inode_range_phys(
                &inode,
                off as u64,
                chunk,
                buf.as_mut_ptr() as u64,
                &mut noop,
            )?;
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
        // Fast symlink (< 60 bytes) is stored inline inside i_block[0..60].
        if sz <= 60 && (inode.flags & EXT4_EXTENTS_FL) == 0 {
            buf[..sz].copy_from_slice(&inode.block_data[..sz]);
            return core::str::from_utf8(&buf[..sz]).map_err(|_| "non-UTF8 symlink target");
        }
        let mut noop = |_, _| Ok(());
        let got = self.read_inode_range_phys(inode, 0, sz, buf.as_mut_ptr() as u64, &mut noop)?;
        core::str::from_utf8(&buf[..got]).map_err(|_| "non-UTF8 symlink target")
    }

    fn read_symlink_target(&self, inode: &Inode) -> Result<String, &'static str> {
        let mut stack = [0u8; 4096];
        let s = self.read_symlink_target_into(inode, &mut stack)?;
        Ok(String::from(s))
    }

    fn resolve_canonical_into(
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

    fn resolve_path(&self, path: &str) -> Result<u32, &'static str> {
        self.resolve_path_only(path, 0)
    }
}

fn parse_super(sb: &[u8; 1024]) -> Option<Ext4Super> {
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

fn label(sb: &[u8; 1024]) -> String {
    String::from(ext4_parse_label_str(sb))
}

/// Extracts `general.name` and `general.architecture` from the leading bytes of a `.gguf` header.
pub fn peek_gguf_metadata_bytes(hdr: &[u8]) -> (String, String) {
    let (name, arch) = peek_gguf_metadata_borrowed(hdr);
    (String::from(name), String::from(arch))
}

fn peek_gguf_metadata_with_scratch(
    vol: &Ext4Volume,
    inode: &Inode,
    hdr_scratch: &mut Vec<u8>,
) -> (String, String) {
    if vol
        .read_inode_prefix_into(inode, 32 * 1024, hdr_scratch)
        .is_err()
    {
        return (String::new(), String::new());
    }
    peek_gguf_metadata_bytes(hdr_scratch)
}

static mut EXT4_VOLUMES: Vec<Ext4Volume> = Vec::new();

#[inline]
fn volumes() -> &'static [Ext4Volume] {
    let ptr = &raw const EXT4_VOLUMES;
    unsafe { &*ptr }
}

#[inline]
fn drafters() -> &'static [DiscoveredModel] {
    let ptr = &raw const DFLASH_DRAFTERS;
    unsafe { &*ptr }
}

fn open_volume(found: Ext4Part) -> Option<Ext4Volume> {
    let Ext4Part {
        number,
        disk,
        part,
        superblock,
    } = found;
    let (sb, label) = (parse_super(&superblock)?, label(&superblock));
    let name = block::disk_info(disk)?.name;
    let gib = part.byte_len / (1024 * 1024 * 1024);
    kprintln!(
        "[ext4] Mounted vol{number} ({name}p{}, {gib} GiB, bs={}, label='{label}')",
        part.part_num,
        sb.block_size
    );
    Some(Ext4Volume {
        vol_idx: number,
        disk_idx: disk,
        part_byte_start: part.byte_start,
        part_bytes: part.byte_len,
        sb,
    })
}

/// Takes the ext4 volumes of the first look at the disks. They have the numbers of their names in the table of the
/// storage service, so this reader makes no scan of its own.
pub fn init(found: Vec<Ext4Part>) -> usize {
    let mut vols = Vec::with_capacity(found.len());
    for part in found {
        if let Some(vol) = open_volume(part) {
            vols.push(vol);
        }
    }
    let count = vols.len();
    unsafe {
        EXT4_VOLUMES = vols;
    }
    count
}

/// Appends the ext4 volumes of disks that came later, for example USB storage. The first one gets this number.
pub fn scan_additional_disks(start_disk: usize, mut number: usize) {
    let vols_ptr = &raw mut EXT4_VOLUMES;
    let vols = unsafe { &mut *vols_ptr };
    for disk in start_disk..block::disk_count() {
        let Some(info) = block::disk_info(disk) else {
            continue;
        };
        let mut parts = block::disk_partitions(disk);
        if parts.is_empty() {
            parts.push((
                0,
                0,
                info.total_sectors.saturating_mul(info.sector_size as u64),
            ));
        }
        for (part_num, byte_start, byte_len) in parts {
            let mut superblock = [0; 1024];
            if block::read_bytes(disk, byte_start + 1024, &mut superblock).is_err() {
                continue;
            }
            let part = DiskPartition {
                part_num,
                byte_start,
                byte_len,
                is_esp: false,
            };
            if let Some(volume) = open_volume(Ext4Part {
                number,
                disk,
                part,
                superblock,
            }) {
                vols.push(volume);
                number += 1;
            }
        }
    }
}

/// Each volume has a smaller number. A number can be without a volume that the kernel can read.
pub fn volume_count() -> usize {
    volumes().last().map_or(0, |vol| vol.vol_idx + 1)
}

fn volume(number: usize) -> Result<&'static Ext4Volume, &'static str> {
    volumes()
        .iter()
        .find(|vol| vol.vol_idx == number)
        .ok_or("invalid ext4 volume")
}

fn scan_dir_for_gguf(
    vol: &Ext4Volume,
    dir_path: &str,
    hdr_scratch: &mut Vec<u8>,
    out: &mut Vec<DiscoveredModel>,
) {
    let Ok(dir_ino) = vol.resolve_path(dir_path) else {
        return;
    };
    let _ = vol.visit_dir_inode(dir_ino, |entry_ino, name, ftype| {
        if ftype == 2 {
            return true;
        }
        if !ext4_is_gguf_filename(name) {
            return true;
        }
        let Ok(inode) = vol.read_inode(entry_ino) else {
            return true;
        };
        if !inode.is_regular() || inode.size < 1024 * 1024 {
            return true;
        }
        // Deduplicate hardlinks pointing to the same (vol_idx, inode), keeping the more
        // descriptive filename over generic `model.gguf`.
        if let Some(existing) = out
            .iter_mut()
            .find(|m| m.vol_idx == vol.vol_idx && m.inode == entry_ino)
        {
            if existing.filename == "model.gguf" && name != "model.gguf" {
                existing.filename.clear();
                existing.filename.push_str(name);
                write_ext4_joined_path_into(dir_path, name, &mut existing.path);
            }
            return true;
        }
        let mut full_path = String::with_capacity(dir_path.len() + 1 + name.len());
        write_ext4_joined_path_into(dir_path, name, &mut full_path);
        let (title, arch) = peek_gguf_metadata_with_scratch(vol, &inode, hdr_scratch);
        out.push(DiscoveredModel {
            source: ModelSource::Ext4,
            vol_idx: vol.vol_idx,
            inode: entry_ino,
            path: full_path,
            filename: String::from(name),
            size_bytes: inode.size,
            arch,
            title,
        });
        true
    });
}

fn discover_models_raw() -> (Vec<DiscoveredModel>, Vec<DiscoveredModel>) {
    let mut found = Vec::new();
    let mut hdr_scratch = Vec::new();
    let mut home_path = String::with_capacity(64);
    let vols = volumes();
    for vol in vols {
        for base in ["/cranos", "/models", "/"] {
            scan_dir_for_gguf(vol, base, &mut hdr_scratch, &mut found);
        }
        if let Ok(home_ino) = vol.resolve_path("/home") {
            let _ = vol.visit_dir_inode(home_ino, |_, user, ftype| {
                if ftype != 2 {
                    return true;
                }
                for sub in ["", "/models", "/Downloads", "/cranos", "/cranos-stage"] {
                    write_ext4_home_subpath_into(user, sub, &mut home_path);
                    scan_dir_for_gguf(vol, &home_path, &mut hdr_scratch, &mut found);
                }
                true
            });
        }
    }
    found.extend(crate::exfat::discover_models());
    found.extend(crate::iso9660::discover_models());
    // Separate companion DFlash/DFlash2 speculative drafters from standalone chat models.
    let mut chat_models = Vec::with_capacity(found.len());
    let mut drafters = Vec::new();
    for m in found {
        if m.arch.eq_ignore_ascii_case("dflash") || m.arch.eq_ignore_ascii_case("dflash2") {
            drafters.push(m);
        } else {
            chat_models.push(m);
        }
    }
    // Sort `/cranos/` models first, then larger models first.
    chat_models.sort_by(|a, b| {
        let a_cranos = a.path.starts_with("/cranos/");
        let b_cranos = b.path.starts_with("/cranos/");
        b_cranos
            .cmp(&a_cranos)
            .then_with(|| b.size_bytes.cmp(&a.size_bytes))
    });
    (chat_models, drafters)
}

fn commit_discovered_models(
    chat_models: Vec<DiscoveredModel>,
    drafters_in: Vec<DiscoveredModel>,
) -> Vec<DiscoveredModel> {
    let vols = volumes();
    let d_ptr = &raw mut DFLASH_DRAFTERS;
    unsafe {
        *d_ptr = drafters_in;
    }
    let d_ref = drafters();
    kprintln!(
        "[ext4] Discovered {} .gguf model(s) + {} drafter(s) across {} volume(s)",
        chat_models.len(),
        d_ref.len(),
        vols.len()
    );
    for m in &chat_models {
        kprintln!(
            "[ext4]   vol{}:{} ({} MiB, arch='{}', title='{}')",
            m.vol_idx,
            m.path,
            m.size_bytes / (1024 * 1024),
            m.arch,
            m.title
        );
    }
    for d in d_ref {
        kprintln!(
            "[ext4]   [drafter] vol{}:{} ({} MiB, arch='{}')",
            d.vol_idx,
            d.path,
            d.size_bytes / (1024 * 1024),
            d.arch
        );
    }
    chat_models
}

/// Discovers `.gguf` models across all mounted ext4 NVMe volumes (scanning `/cranos`,
/// `/models`, `/`, and `/home/*/{models,Downloads,cranos}`).
pub fn discover_models() -> Vec<DiscoveredModel> {
    let (chat_models, drafters) = discover_models_raw();
    commit_discovered_models(chat_models, drafters)
}

/// Discovers `.gguf` models cooperatively without blocking the desktop loop on NVMe reads.
pub async fn discover_models_later() -> Vec<DiscoveredModel> {
    let (chat_models, drafters) = crate::read_later::read_later(discover_models_raw).await;
    commit_discovered_models(chat_models, drafters)
}

/// Physical block-device extent map for streaming a `.gguf` model asynchronously into RAM.
pub struct ModelExtentMap {
    pub disk_idx: usize,
    pub total_bytes: u64,
    pub extents: Vec<cranos_runtime::model_load::DiskExtent>,
}

/// Resolves a discovered `.gguf` model's on-disk extents (`Ext4` or `Exfat`).
/// Returns `Ok(None)` for file-backed ISOs that stream via chunked `iso9660` reads.
/// Safe to invoke inside `read_later::read_later`.
pub fn collect_model_extents(
    model: &DiscoveredModel,
) -> Result<Option<ModelExtentMap>, &'static str> {
    match model.source {
        ModelSource::Ext4 => {
            let vol = volume(model.vol_idx)?;
            let inode = vol.read_inode(model.inode)?;
            if inode.size != model.size_bytes {
                return Err("model file size changed");
            }
            let extents = vol.collect_inode_extents(&inode)?;
            Ok(Some(ModelExtentMap {
                disk_idx: vol.disk_idx,
                total_bytes: model.size_bytes,
                extents,
            }))
        }
        ModelSource::Exfat => {
            let full = model.display_path();
            let f = crate::exfat::open_file(&full)?;
            if f.size != model.size_bytes {
                return Err("exFAT model file size changed");
            }
            let (disk_idx, extents) = f.collect_extents()?;
            Ok(Some(ModelExtentMap {
                disk_idx,
                total_bytes: model.size_bytes,
                extents,
            }))
        }
        ModelSource::Iso => Ok(None),
    }
}

static mut DFLASH_DRAFTERS: Vec<DiscoveredModel> = Vec::new();

pub fn discovered_drafters() -> Vec<DiscoveredModel> {
    drafters().to_vec()
}

fn resolve_vol_and_path(raw_path: &str) -> Result<(&'static Ext4Volume, &str), &'static str> {
    let vols = volumes();
    if vols.is_empty() {
        return Err("no ext4 NVMe volumes mounted");
    }
    let trimmed = raw_path.trim();
    if let Some(rest) = trimmed.strip_prefix("vol")
        && let Some((num_s, p)) = rest.split_once(':')
        && let Ok(idx) = num_s.parse::<usize>()
        && let Ok(v) = volume(idx)
    {
        return Ok((v, if p.is_empty() { "/" } else { p }));
    }
    let norm = if trimmed.is_empty() { "/" } else { trimmed };
    for v in vols {
        if v.resolve_path(norm).is_ok() {
            return Ok((v, norm));
        }
    }
    Err("path not found on any mounted ext4 volume")
}

fn resolve_vol_and_inode(raw_path: &str) -> Result<(&'static Ext4Volume, &str, u32), &'static str> {
    let vols = volumes();
    if vols.is_empty() {
        return Err("no ext4 NVMe volumes mounted");
    }
    let trimmed = raw_path.trim();
    if let Some(rest) = trimmed.strip_prefix("vol")
        && let Some((num_s, p)) = rest.split_once(':')
        && let Ok(idx) = num_s.parse::<usize>()
        && let Ok(v) = volume(idx)
    {
        let rel = if p.is_empty() { "/" } else { p };
        let ino = v.resolve_path(rel)?;
        return Ok((v, rel, ino));
    }
    let norm = if trimmed.is_empty() { "/" } else { trimmed };
    for v in vols {
        if let Ok(ino) = v.resolve_path(norm) {
            return Ok((v, norm, ino));
        }
    }
    Err("path not found on any mounted ext4 volume")
}

/// Returns true when the links in `path` lead out of `folder`. Both name a volume, like `vol0:/data`.
pub fn leaves(path: &str, folder: &str) -> bool {
    let Ok((vol_p, rel_p)) = resolve_vol_and_path(path) else {
        return false;
    };
    let mut path_canon = String::with_capacity(rel_p.len().max(1));
    if vol_p
        .resolve_canonical_into(rel_p, 0, &mut path_canon)
        .is_err()
    {
        return false;
    }
    let Ok((vol_f, rel_f)) = resolve_vol_and_path(folder) else {
        return true;
    };
    let mut folder_canon = String::with_capacity(rel_f.len().max(1));
    if vol_f
        .resolve_canonical_into(rel_f, 0, &mut folder_canon)
        .is_err()
    {
        return true;
    }
    if folder_canon == "/" {
        return false;
    }
    let within = path_canon == folder_canon
        || (path_canon.starts_with(folder_canon.as_str())
            && path_canon.as_bytes().get(folder_canon.len()) == Some(&b'/'));
    !within
}

/// Target of a link as the disk stores it. The path names a volume, like `vol0:/etc/localtime`.
pub fn link_target(path: &str) -> Option<String> {
    let (vol, rel) = resolve_vol_and_path(path).ok()?;
    let (folder, name) = rel.rsplit_once('/')?;
    let inode = vol
        .read_inode(
            vol.find_child_inode(vol.resolve_path(folder).ok()?, name)
                .ok()?,
        )
        .ok()?;
    if inode.is_symlink() {
        vol.read_symlink_target(&inode).ok()
    } else {
        None
    }
}

pub fn list_dir(path: &str) -> Result<Vec<FsDirEntry>, &'static str> {
    let (vol, _, ino) = resolve_vol_and_inode(path)?;
    let mut entries = vol.list_dir_inode(ino)?;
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

pub fn read_text_file(
    path: &str,
    start_line: usize,
    max_lines: usize,
    max_bytes: usize,
) -> Result<String, &'static str> {
    let (vol, _, ino) = resolve_vol_and_inode(path)?;
    let inode = vol.read_inode(ino)?;
    if !inode.is_regular() {
        return Err("not a regular file");
    }
    let cap = (inode.size as usize).min(256 * 1024);
    let mut data_buf = StackOrHeapBuf::<4096>::new(cap);
    if cap > 0 {
        let mut noop = |_, _| Ok(());
        vol.read_inode_range_phys(
            &inode,
            0,
            cap,
            data_buf.as_mut_slice().as_mut_ptr() as u64,
            &mut noop,
        )?;
    }
    let text =
        core::str::from_utf8(data_buf.as_slice()).map_err(|_| "file is binary or invalid UTF-8")?;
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

/// Reads an arbitrary byte range `(offset..offset+max_len)` from a regular ext4 file for HTTP rescue pull.
/// Returns `(bytes, total_file_size)`.
pub fn read_file_range(
    path: &str,
    offset: u64,
    max_len: usize,
) -> Result<(Vec<u8>, u64), &'static str> {
    let (vol, _, ino) = resolve_vol_and_inode(path)?;
    let inode = vol.read_inode(ino)?;
    if !inode.is_regular() {
        return Err("not a regular file");
    }
    if offset >= inode.size {
        return Ok((Vec::new(), inode.size));
    }
    let cap = max_len.min(4 * 1024 * 1024);
    let take = ((inode.size - offset) as usize).min(cap);
    let mut buf = vec![0u8; take];
    let mut noop = |_, _| Ok(());
    let got =
        vol.read_inode_range_phys(&inode, offset, take, buf.as_mut_ptr() as u64, &mut noop)?;
    buf.truncate(got);
    Ok((buf, inode.size))
}

/// Reads an entire regular ext4 file up to `max_bytes` directly into one destination buffer.
pub fn read_file_all(path: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
    let err_with = |e: &str| {
        let mut msg = String::with_capacity(path.len() + e.len() + 16);
        write_ext4_read_err_into(path, e, &mut msg);
        msg
    };
    let (vol, _, ino) = resolve_vol_and_inode(path).map_err(err_with)?;
    let inode = vol.read_inode(ino).map_err(err_with)?;
    if !inode.is_regular() {
        return Err(err_with("not a regular file"));
    }
    if inode.size > max_bytes as u64 {
        let mut msg = String::with_capacity(path.len() + 64);
        write_ext4_size_limit_err_into(path, max_bytes, inode.size, &mut msg);
        return Err(msg);
    }
    let total = inode.size as usize;
    if total == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![0u8; total];
    let mut noop = |_, _| Ok(());
    let got = vol
        .read_inode_range_phys(&inode, 0, total, out.as_mut_ptr() as u64, &mut noop)
        .map_err(err_with)?;
    out.truncate(got);
    Ok(out)
}

pub fn search_files(
    dir: &str,
    query: &str,
    max_results: usize,
) -> Result<Vec<String>, &'static str> {
    let (vol, rel, start_ino) = resolve_vol_and_inode(dir)?;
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
        let _ = vol.visit_dir_inode(ino, |entry_ino, name, ftype| {
            if results.len() >= max_results {
                return false;
            }
            if ext4_is_skipped_search_dir(name) {
                return true;
            }
            let is_dir =
                ftype == 2 || (ftype == 0 && vol.read_inode(entry_ino).is_ok_and(|ci| ci.is_dir()));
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

/// Recursive case-insensitive full-text grep across UTF-8 config/log files on ext4 SSDs
/// (designed for offline rescue inspection of `/etc`, `/var/log`, `/boot`, or user projects).
pub fn grep_dir(dir: &str, pattern: &str, max_hits: usize) -> Result<String, &'static str> {
    let (vol, rel, start_ino) = resolve_vol_and_inode(dir)?;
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
        let _ = vol.visit_dir_inode(ino, |entry_ino, name, ftype| {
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
            let Ok(inode) = vol.read_inode(entry_ino) else {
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
            if vol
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
        write_ext4_grep_zero_summary_into(&mut out, pattern, dir, files_scanned);
        Ok(out)
    } else {
        write_ext4_grep_hits_summary_into(&mut out, hits, files_scanned);
        Ok(out)
    }
}

/// A disk with places of a file on it, see [`OpenFile::places`].
pub type Places = (usize, Vec<(Option<u64>, usize)>);

/// Cached random-access reader for large ext4 files (such as >100 GiB `.zim` archives).
/// Holds the resolved `Inode` plus a 32-slot LRU cache of extent-tree internal blocks
/// so O(log N) random seeks avoid repeating path/inode/extent-node disk reads.
#[derive(Clone)]
pub struct OpenFile {
    vol_idx: usize,
    number: u32,
    inode: Inode,
    ext_cache: Vec<(u64, Vec<u8>)>,
    last_ext: Option<(u64, u64, u64, bool)>, // (log_start_byte, log_end_byte, phys_byte_start, unwritten)
}

impl OpenFile {
    pub fn open(path: &str) -> Result<Self, &'static str> {
        let (vol, _, ino) = resolve_vol_and_inode(path)?;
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

    pub fn size(&self) -> u64 {
        self.inode.size
    }

    /// The disk takes requests while the caller goes on.
    pub fn has_queue(&self) -> bool {
        volume(self.vol_idx).is_ok_and(|vol| vol.disk_idx < crate::nvme::disk_count())
    }

    /// The path in the form of the storage service, like `/vol0/cranos/first.img`. `path` opened this file.
    pub fn path_with_volume(&self, path: &str) -> String {
        let path = path.trim();
        let path = match path.split_once(':') {
            Some((vol, path)) if vol.starts_with("vol") => path,
            _ => path,
        };
        let mut out = String::with_capacity(path.len() + 8);
        out.push_str("/vol");
        cranos_runtime::kernel_svm_smp_uefi_hotpath::push_u64_dec(&mut out, self.vol_idx as u64);
        if !path.starts_with('/') {
            out.push('/');
        }
        out.push_str(path);
        out
    }

    /// Names this content of the file: the volume, the number of the file, its size and the times of
    /// its last change, as they were at `open`. Each system that writes to the file changes a time.
    pub fn stamp(&self) -> Result<String, &'static str> {
        let vol = volume(self.vol_idx)?;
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

    fn load_ext_block<'a>(
        vol: &Ext4Volume,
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
        // Reuse the evicted LRU block buffer when full to avoid steady-state heap churn.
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

    fn lookup_extent(
        &mut self,
        vol: &Ext4Volume,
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

    /// The disk of the file repairs itself. The same read can work soon.
    pub fn is_recovering(&self) -> bool {
        let vols = volumes();
        // An index past the NVMe disks belongs to another driver.
        vols.get(self.vol_idx)
            .is_some_and(|vol| crate::nvme::is_recovering(vol.disk_idx))
    }

    pub fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<usize, &'static str> {
        if offset >= self.inode.size || dst.is_empty() {
            return Ok(0);
        }
        let vol = volume(self.vol_idx)?;
        let want = (dst.len() as u64).min(self.inode.size - offset) as usize;
        if (self.inode.flags & EXT4_EXTENTS_FL) == 0 {
            let mut noop = |_, _| Ok(());
            return vol.read_inode_range_phys(
                &self.inode,
                offset,
                want,
                dst.as_mut_ptr() as u64,
                &mut noop,
            );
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

    fn next_place(
        &mut self,
        vol: &Ext4Volume,
        at: u64,
        len: usize,
    ) -> Result<(Option<u64>, usize), &'static str> {
        let (start, end, phys, unwritten) = self.lookup_extent(vol, at)?;
        let take = ((end - at) as usize).min(len).max(1);
        Ok(((!unwritten).then(|| phys + (at - start)), take))
    }

    /// Returns the disk of the file and the places of a range on it, see [`Self::next_place`]. They end
    /// at the end of the file.
    pub fn places(&mut self, offset: u64, len: usize) -> Result<Places, &'static str> {
        if (self.inode.flags & EXT4_EXTENTS_FL) == 0 {
            return Err("the file has no extents");
        }
        let vol = volume(self.vol_idx)?;
        let end = offset.saturating_add(len as u64).min(self.inode.size);
        let (mut at, mut places) = (offset, Vec::with_capacity(8));
        while at < end {
            let (place, take) = self.next_place(vol, at, (end - at) as usize)?;
            places.push((place.map(|place| vol.part_byte_start + place), take));
            at += take as u64;
        }
        Ok((vol.disk_idx, places))
    }

    /// Resolves and strictly verifies non-sparse, initialized physical NVMe extents covering
    /// `[0, required_bytes)` for a file-backed `CRANVOL1` writable guest home image.
    /// Fails closed on non-NVMe volumes, non-extent inodes, sparse holes, unwritten extents,
    /// unaligned partition offsets, or excessive fragmentation.
    pub fn verified_nvme_extents(
        &mut self,
        required_bytes: u64,
    ) -> Result<
        (
            usize,
            usize,
            Vec<cranos_runtime::block_volume::PhysicalExtent>,
        ),
        &'static str,
    > {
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
        let vol = volume(self.vol_idx)?;
        if vol.disk_idx >= crate::nvme::disk_count() {
            return Err("home image is not on an NVMe namespace");
        }
        let info = crate::nvme::disk_info(vol.disk_idx).ok_or("missing NVMe namespace")?;
        if vol.sb.block_size < 4096 || !vol.part_byte_start.is_multiple_of(4096) {
            return Err("ext4 partition not 4 KiB-aligned");
        }

        let mut extents: Vec<cranos_runtime::block_volume::PhysicalExtent> = Vec::with_capacity(8);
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
                extents.push(cranos_runtime::block_volume::PhysicalExtent {
                    log_start: pos,
                    phys_start: abs_phys,
                    len: take,
                });
            }
            pos = pos.checked_add(take).ok_or("extent cursor overflow")?;
        }
        Ok((vol.disk_idx, info.sector_size, extents))
    }
}

/// Returns the disk, the first byte of the partition and the path of a file without links, like
/// `/cranos/snapshots.img`.
pub fn locate(path: &str) -> Result<(usize, u64, String), &'static str> {
    let (vol, rel) = resolve_vol_and_path(path)?;
    let mut joined = String::with_capacity(rel.len().max(1));
    vol.resolve_canonical_into(rel, 0, &mut joined)?;
    Ok((vol.disk_idx, vol.part_byte_start, joined))
}

/// Returns true when no change of the file system waits in its journal.
pub fn is_settled(disk_idx: usize, part_byte_start: u64) -> Result<bool, &'static str> {
    let mut superblock = [0u8; 1024];
    block::read_bytes(disk_idx, part_byte_start + 1024, &mut superblock)?;
    Ok(cranos_runtime::storage_service::ext4_is_settled(
        &superblock,
    ))
}

/// Returns ext4 volume indices backed by writable bare-metal NVMe disks.
pub fn nvme_vol_indices() -> Vec<usize> {
    let n_nvme = crate::nvme::disk_count();
    let vols = volumes();
    let mut out = Vec::with_capacity(vols.len());
    for v in vols {
        if v.disk_idx < n_nvme {
            out.push(v.vol_idx);
        }
    }
    out
}

/// Metadata discovered from an installed read-only ext4 container image under `vol0:/cranos/*.img`.
#[derive(Clone, Debug)]
pub struct DiscoveredContainerImage {
    pub image: String,
    pub path: String,
    pub size_mib: u64,
    pub programs: Vec<String>,
    pub has_home: bool,
    pub has_audio: bool,
    pub has_vfs_ro: bool,
    pub has_venus_core: bool,
    pub has_vr_audio: bool,
    /// The image brings the prepared folder for Windows programs.
    pub runs_windows_programs: bool,
    /// What the packages say about the files of the programs. A program of an older image can be missing.
    pub program_types: Vec<ProgramTypes>,
    /// Each program with its name for a person. A program without a desktop entry is missing.
    pub names: Vec<(String, String)>,
}

fn valid_ident(s: &str) -> bool {
    ext4_is_valid_container_ident(s)
}

/// The superblock has this size and also starts at this byte.
const SUPERBLOCK: usize = 1024;

fn nested_parse_super(file: &mut crate::svm_mmio::GuestDiskFile) -> Option<Ext4Super> {
    let mut sb = [0u8; SUPERBLOCK];
    (file.read_at(SUPERBLOCK as u64, &mut sb).ok()? == sb.len()).then(|| parse_super(&sb))?
}

fn nested_read_inode(
    file: &mut crate::svm_mmio::GuestDiskFile,
    sb: &Ext4Super,
    ino: u32,
) -> Option<Inode> {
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

fn nested_read_bytes_slice(
    file: &mut crate::svm_mmio::GuestDiskFile,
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

// Reads the first 256 KiB of a directory or a file in a container image into `out`,
// reusing its heap buffer across consecutive directory hops.
fn nested_read_bytes_into(
    file: &mut crate::svm_mmio::GuestDiskFile,
    sb: &Ext4Super,
    inode: &Inode,
    out: &mut Vec<u8>,
) -> Option<()> {
    let total = (inode.size as usize).min(256 * 1024);
    out.clear();
    out.resize(total, 0);
    nested_read_bytes_slice(file, sb, inode, out)
}

fn nested_read_dir_bytes_into(
    file: &mut crate::svm_mmio::GuestDiskFile,
    sb: &Ext4Super,
    dir_ino: u32,
    out: &mut Vec<u8>,
) -> Option<()> {
    let inode = nested_read_inode(file, sb, dir_ino).filter(Inode::is_dir)?;
    nested_read_bytes_into(file, sb, &inode, out)
}

fn nested_read_text(
    file: &mut crate::svm_mmio::GuestDiskFile,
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

// The desktop entries that the packages brought into a container image, in the order of their file names.
fn nested_desktop_entries(
    file: &mut crate::svm_mmio::GuestDiskFile,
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

fn nested_find_child_with_buf(
    file: &mut crate::svm_mmio::GuestDiskFile,
    sb: &Ext4Super,
    dir_ino: u32,
    target: &[u8],
    scratch: &mut Vec<u8>,
) -> Option<u32> {
    nested_read_dir_bytes_into(file, sb, dir_ino, scratch)?;
    find_ext4_dir_entry_multi_block(scratch, sb.block_size as usize, target)
}

/// Reads the same data from the image of a catalog entry, also when the App Installer made it.
pub fn inspect_installed_image(image: &str) -> Result<Option<DiscoveredContainerImage>, String> {
    let path = image_disk(image);
    let file = crate::svm_mmio::GuestDiskFile::look(&path)?;
    let size = file.size();
    Ok(inspect_container_image(
        file,
        String::from(image),
        path,
        size,
    ))
}

fn inspect_container_image(
    mut file: crate::svm_mmio::GuestDiskFile,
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
                && valid_ident(stem)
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

/// Returns `true` when the nested ext4 container image at `disk_path` ships `/vfs_ro`
/// (capable of mounting `/grants` and `/host/<alias>` via `HC_VFS_RO`).
pub fn container_image_has_vfs_ro(disk_path: &str) -> bool {
    container_image_has_root_file(disk_path, "vfs_ro")
}

/// Reads the text file `file_name` in the root directory of a container image. Returns `None` for an
/// image without this file. The text has at most 256 KiB.
pub fn read_container_root_file(
    disk_path: &str,
    file_name: &str,
) -> Result<Option<String>, String> {
    let mut file = crate::svm_mmio::GuestDiskFile::look(disk_path)?;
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

/// The names in the folder `folder` of a container image.
pub fn container_folder(disk_path: &str, folder: &str) -> Option<Vec<String>> {
    let mut file = crate::svm_mmio::GuestDiskFile::look(disk_path).ok()?;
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

/// Returns true when the root directory of a container image has an entry called `file_name`.
pub fn container_image_has_root_file(disk_path: &str, file_name: &str) -> bool {
    let Ok(mut file) = crate::svm_mmio::GuestDiskFile::look(disk_path) else {
        return false;
    };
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

/// The content of an image: the stamp of its file and the superblock inside. Linux changes the superblock when
/// it writes to a mounted image. A guest writes to the image without a change of the file times.
type ImageMark = (String, Box<[u8; SUPERBLOCK]>);

static LOOKED: SpinMutex<Kept<ImageMark, Option<DiscoveredContainerImage>>> = SpinMutex::new(Kept::new());

/// The next look reads each image again.
pub fn forget_images() {
    LOOKED.lock().clear();
}

/// Reads an image once for each content of it.
fn look_into_image(image: &str, path: String, size: u64) -> Option<DiscoveredContainerImage> {
    let file = OpenFile::open(&path).ok()?;
    let stamp = file.stamp().ok()?;
    let mut file = crate::svm_mmio::GuestDiskFile::ext4(file);
    let mut superblock = Box::new([0; SUPERBLOCK]);
    if file.read_at(SUPERBLOCK as u64, &mut superblock[..]).ok()? != SUPERBLOCK {
        return None;
    }
    let mark = (stamp, superblock);
    if let Some(found) = LOOKED.lock().get(&path, &mark) {
        return found.clone();
    }
    let failures = crate::read_later::failures();
    let found = inspect_container_image(file, String::from(image), path.clone(), size);
    // A part of the data can be missing, and the look comes again.
    if failures.is_some() && failures == crate::read_later::failures() {
        LOOKED.lock().put(&path, mark, found.clone());
    }
    found
}

/// Scans `vol0:/cranos/*.img` for installed CranOS Linux container ext4 images and inspects
/// their `/apps/*.sh` entrypoints and `/etc/cran-*` capability markers read-only.
pub fn discover_container_images() -> Vec<DiscoveredContainerImage> {
    let Ok(entries) = list_dir("vol0:/cranos") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries {
        if entry.is_dir {
            continue;
        }
        let Some(stem) = entry.name.strip_suffix(".img") else {
            continue;
        };
        if !valid_ident(stem) {
            continue;
        }
        let path = image_disk(stem);
        if let Some(info) = look_into_image(stem, path, entry.size) {
            out.push(info);
        }
    }
    out.sort_by(|a, b| a.image.cmp(&b.image));
    out
}

/// Reads the file `name` in the folder `apps` of a container image. Returns `None` for an image
/// without this file. The file has at most 256 KiB.
pub fn read_container_app_file(disk_path: &str, name: &str) -> Result<Option<Vec<u8>>, String> {
    let mut file = crate::svm_mmio::GuestDiskFile::look(disk_path)?;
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
