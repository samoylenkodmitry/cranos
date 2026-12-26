//! Read-only GPT + ext4 (64-bit extents) filesystem driver over bare-metal NVMe.
//!
//! Powers:
//! - Instant SSD discovery of `.gguf` models (with fast header metadata peeking)
//!   and high-speed DMA streaming directly into the 2 MiB-aligned Model Arena.
//! - Read-only LLM file exploration tools (`list_files`, `read_file`, `search_files`).

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::disk_look::DiskPartition;
use cranos_runtime::fs_hotpath::{
    EXT4_EXT_MAGIC, ext4_range_start_index, ext4_upper_bound, find_ext4_dir_entry_in_block,
    parse_ext4_extent_header, parse_ext4_extent_idx, parse_ext4_extent_leaf,
    push_coalesced_disk_extent,
};
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::{
    ModelSourcePrefix, for_each_ext4_dir_entry, write_ext4_home_subpath_into,
    write_ext4_joined_path_into, write_ext4_openfile_stamp_into, write_ext4_read_err_into,
    write_ext4_rebuilt_symlink_into, write_ext4_size_limit_err_into,
    write_model_display_path_into,
};
use cranos_runtime::linux_app::image_disk;
use cranos_runtime::program_types::{MAX_TYPES_BYTES, ProgramTypes};
use cranos_runtime::storage_fs_hotpath::{
    Ext4DirEntryIter, PathComponents, TextPreviewWindow, ascii_contains_ignore_case,
    find_ext4_dir_entry_multi_block, peek_gguf_metadata_borrowed, scan_ext4_etc_markers,
    scan_ext4_root_markers, write_numbered_text_lines_into,
};
use cranos_runtime::storage_service::Ext4Part;

use crate::block;
use crate::kprintln;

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
    /// The generation, the two times of the last change and their finer parts.
    age: [u32; 5],
}

impl Inode {
    /// `raw` holds 256 bytes. A small inode ends earlier, and the rest is zero.
    fn parse(raw: &[u8; 256]) -> Self {
        let mode = le16(raw, 0x00);
        let size_hi = if (mode & 0xF000) == 0x8000 { le32(raw, 0x6C) as u64 } else { 0 };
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

/// Logical holes have no disk extent. The destination can be a reused
/// model arena, so zero only the uncovered bytes, including a sparse tail.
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
        if ino == 0 {
            return Err("invalid inode 0");
        }
        let group = (ino - 1) / self.sb.inodes_per_group;
        let index = (ino - 1) % self.sb.inodes_per_group;

        let bgdt_block = if self.sb.block_size == 1024 { 2u64 } else { 1u64 };
        let desc_off = bgdt_block * self.sb.block_size + (group as u64) * (self.sb.desc_size as u64);
        let mut desc = [0u8; 64];
        self.read_bytes(desc_off, &mut desc[..self.sb.desc_size.min(64) as usize])?;

        let mut inode_table_blk = le32(&desc, 8) as u64;
        if self.sb.is_64bit && self.sb.desc_size >= 64 {
            inode_table_blk |= (le32(&desc, 40) as u64) << 32;
        }

        let inode_off =
            inode_table_blk * self.sb.block_size + (index as u64) * (self.sb.inode_size as u64);
        let mut raw = [0u8; 256];
        let to_read = (self.sb.inode_size as usize).min(256);
        self.read_bytes(inode_off, &mut raw[..to_read])?;

        Ok(Inode::parse(&raw))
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
        depth_bufs: &mut [Vec<u8>; MAX_EXT4_EXTENT_DEPTH],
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
        let start_idx = ext4_range_start_index(node, hdr.entries, start_blk);
        for i in start_idx..hdr.entries {
            let Some(idx_entry) = parse_ext4_extent_idx(node, i) else {
                break;
            };
            if idx_entry.logical_block.saturating_mul(bs) >= range_end {
                break;
            }
            if let Some(next_entry) = (i + 1 < hdr.entries)
                .then(|| parse_ext4_extent_idx(node, i + 1))
                .flatten()
                && next_entry.logical_block.saturating_mul(bs) <= range_start
            {
                continue;
            }
            let bs_usize = bs as usize;
            if depth_bufs[level].len() != bs_usize {
                depth_bufs[level].resize(bs_usize, 0);
            }
            self.read_bytes(idx_entry.child_block * bs, &mut depth_bufs[level])?;
            let child = core::mem::take(&mut depth_bufs[level]);
            let res = self.read_extent_node_range(
                &child,
                range_start,
                range_end,
                dst_phys,
                done,
                total,
                level + 1,
                depth_bufs,
                on_progress,
            );
            depth_bufs[level] = child;
            res?;
        }
        Ok(())
    }

    fn collect_extent_node(
        &self,
        node: &[u8],
        total: u64,
        level: usize,
        depth_bufs: &mut [Vec<u8>; MAX_EXT4_EXTENT_DEPTH],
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
        for i in 0..hdr.entries {
            let Some(idx_entry) = parse_ext4_extent_idx(node, i) else {
                break;
            };
            if idx_entry.logical_block.saturating_mul(bs) >= total {
                break;
            }
            let bs_usize = bs as usize;
            if depth_bufs[level].len() != bs_usize {
                depth_bufs[level].resize(bs_usize, 0);
            }
            self.read_bytes(idx_entry.child_block * bs, &mut depth_bufs[level])?;
            let child = core::mem::take(&mut depth_bufs[level]);
            let res = self.collect_extent_node(&child, total, level + 1, depth_bufs, out);
            depth_bufs[level] = child;
            res?;
        }
        Ok(())
    }

    fn collect_inode_extents(
        &self,
        inode: &Inode,
    ) -> Result<Vec<cranos_runtime::model_load::DiskExtent>, &'static str> {
        let mut out = Vec::new();
        if inode.size == 0 {
            return Ok(out);
        }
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
        let mut depth_bufs: [Vec<u8>; MAX_EXT4_EXTENT_DEPTH] = Default::default();
        self.collect_extent_node(&inode.block_data, inode.size, 0, &mut depth_bufs, &mut out)?;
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
        let mut depth_bufs: [Vec<u8>; MAX_EXT4_EXTENT_DEPTH] = Default::default();
        self.read_extent_node_range(
            &inode.block_data,
            offset,
            offset + actual_len as u64,
            dst_phys,
            &mut done,
            actual_len as u64,
            0,
            &mut depth_bufs,
            on_progress,
        )?;
        zero_gap(dst_phys, &mut done, actual_len as u64, actual_len as u64, on_progress)?;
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

    fn read_inode_prefix(&self, inode: &Inode, max_bytes: usize) -> Result<Vec<u8>, &'static str> {
        let mut buf = Vec::new();
        self.read_inode_prefix_into(inode, max_bytes, &mut buf)?;
        Ok(buf)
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
        let mut stack_blk = [0u8; 4096];
        let mut heap_blk = if bs > stack_blk.len() {
            vec![0u8; bs]
        } else {
            Vec::new()
        };
        let mut off = 0usize;
        let mut keep_going = true;
        while off < total && keep_going {
            let chunk = bs.min(total - off);
            let buf = if bs <= stack_blk.len() {
                &mut stack_blk[..chunk]
            } else {
                &mut heap_blk[..chunk]
            };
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
        let mut entries = Vec::new();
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
        let mut stack_blk = [0u8; 4096];
        let mut heap_blk = if bs > stack_blk.len() {
            vec![0u8; bs]
        } else {
            Vec::new()
        };
        let mut off = 0usize;
        while off < total {
            let chunk = bs.min(total - off);
            let buf = if bs <= stack_blk.len() {
                &mut stack_blk[..chunk]
            } else {
                &mut heap_blk[..chunk]
            };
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

    /// Returns the inode and the path without links.
    fn resolve_path_depth(&self, path: &str, depth: usize) -> Result<(u32, Vec<String>), &'static str> {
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
                return self.resolve_path_depth(&rebuilt, depth + 1);
            }
            cur_ino = next_ino;
        }
        Ok((cur_ino, stack.iter().copied().map(String::from).collect()))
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
    Some(Ext4Super { block_size, inodes_per_group, inode_size, desc_size, is_64bit })
}

fn label(sb: &[u8; 1024]) -> String {
    let raw = &sb[0x78..0x88];
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    String::from(core::str::from_utf8(&raw[..end]).unwrap_or("").trim())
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
    if vol.read_inode_prefix_into(inode, 32 * 1024, hdr_scratch).is_err() {
        return (String::new(), String::new());
    }
    peek_gguf_metadata_bytes(hdr_scratch)
}

static mut EXT4_VOLUMES: Vec<Ext4Volume> = Vec::new();

/// Opens a volume that the kernel can read.
fn open_volume(found: Ext4Part) -> Option<Ext4Volume> {
    let Ext4Part { number, disk, part, superblock } = found;
    let (sb, label) = (parse_super(&superblock)?, label(&superblock));
    let name = block::disk_info(disk)?.name;
    let gib = part.byte_len / (1024 * 1024 * 1024);
    kprintln!("[ext4] Mounted vol{number} ({name}p{}, {gib} GiB, bs={}, label='{label}')", part.part_num, sb.block_size);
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
    let vols: Vec<_> = found.into_iter().filter_map(open_volume).collect();
    let count = vols.len();
    unsafe {
        EXT4_VOLUMES = vols;
    }
    count
}

/// Appends the ext4 volumes of disks that came later, for example USB storage. The first one gets this number.
pub fn scan_additional_disks(start_disk: usize, mut number: usize) {
    let vols = unsafe { &mut *(&raw mut EXT4_VOLUMES) };
    for disk in start_disk..block::disk_count() {
        let Some(info) = block::disk_info(disk) else {
            continue;
        };
        let mut parts = block::disk_partitions(disk);
        if parts.is_empty() {
            parts.push((0, 0, info.total_sectors.saturating_mul(info.sector_size as u64)));
        }
        for (part_num, byte_start, byte_len) in parts {
            let mut superblock = [0; 1024];
            if block::read_bytes(disk, byte_start + 1024, &mut superblock).is_err() {
                continue;
            }
            let part = DiskPartition { part_num, byte_start, byte_len, is_esp: false };
            if let Some(volume) = open_volume(Ext4Part { number, disk, part, superblock }) {
                vols.push(volume);
                number += 1;
            }
        }
    }
}

/// Each volume has a smaller number. A number can be without a volume that the kernel can read.
pub fn volume_count() -> usize {
    unsafe { (*(&raw const EXT4_VOLUMES)).last().map_or(0, |vol| vol.vol_idx + 1) }
}

fn volume(number: usize) -> Result<&'static Ext4Volume, &'static str> {
    let vols = unsafe { &*(&raw const EXT4_VOLUMES) };
    vols.iter().find(|vol| vol.vol_idx == number).ok_or("invalid ext4 volume")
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
        // Check `.gguf` suffix on raw UTF-8 bytes so multi-byte filenames never hit a char-boundary panic.
        let nb = name.as_bytes();
        let lower_match = nb.len() > 5 && nb[nb.len() - 5..].eq_ignore_ascii_case(b".gguf");
        if !lower_match {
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
        let mut full_path = String::new();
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
    let vols = unsafe { &*(&raw const EXT4_VOLUMES) };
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

fn commit_discovered_models(chat_models: Vec<DiscoveredModel>, drafters: Vec<DiscoveredModel>) -> Vec<DiscoveredModel> {
    let vols = unsafe { &*(&raw const EXT4_VOLUMES) };
    unsafe {
        *(&raw mut DFLASH_DRAFTERS) = drafters;
    }
    let d_ref = unsafe { &*(&raw const DFLASH_DRAFTERS) };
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
pub fn collect_model_extents(model: &DiscoveredModel) -> Result<Option<ModelExtentMap>, &'static str> {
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
    unsafe { (*(&raw const DFLASH_DRAFTERS)).clone() }
}

/// Parses optional `volN:/path` prefix or searches mounted ext4 volumes for `path`.
fn resolve_vol_and_path(raw_path: &str) -> Result<(&'static Ext4Volume, &str), &'static str> {
    let vols = unsafe { &*(&raw const EXT4_VOLUMES) };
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

/// Resolves `(vol, rel, inode_number)` in a single directory walk even for unprefixed paths.
fn resolve_vol_and_inode(raw_path: &str) -> Result<(&'static Ext4Volume, &str, u32), &'static str> {
    let vols = unsafe { &*(&raw const EXT4_VOLUMES) };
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
    let real = |path| {
        let (vol, rel) = resolve_vol_and_path(path).ok()?;
        Some(vol.resolve_path_depth(rel, 0).ok()?.1)
    };
    // A missing file leaves no folder. The caller reports it.
    real(path).is_some_and(|path| !real(folder).is_some_and(|folder| path.starts_with(&folder)))
}

/// Target of a link as the disk stores it. The path names a volume, like `vol0:/etc/localtime`.
pub fn link_target(path: &str) -> Option<String> {
    let (vol, rel) = resolve_vol_and_path(path).ok()?;
    let (folder, name) = rel.rsplit_once('/')?;
    let inode = vol.read_inode(vol.find_child_inode(vol.resolve_path(folder).ok()?, name).ok()?).ok()?;
    if inode.is_symlink() { vol.read_symlink_target(&inode).ok() } else { None }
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
    let data = vol.read_inode_prefix(&inode, cap)?;
    let text = core::str::from_utf8(&data).map_err(|_| "file is binary or invalid UTF-8")?;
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
    let got = vol.read_inode_range_phys(&inode, offset, take, buf.as_mut_ptr() as u64, &mut noop)?;
    buf.truncate(got);
    Ok((buf, inode.size))
}

/// Reads an entire regular ext4 file up to `max_bytes` directly into one destination buffer.
pub fn read_file_all(path: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
    let err_with = |e: &str| {
        let mut msg = String::new();
        write_ext4_read_err_into(path, e, &mut msg);
        msg
    };
    let (vol, _, ino) = resolve_vol_and_inode(path).map_err(err_with)?;
    let inode = vol.read_inode(ino).map_err(err_with)?;
    if !inode.is_regular() {
        return Err(err_with("not a regular file"));
    }
    if inode.size > max_bytes as u64 {
        let mut msg = String::new();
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

pub fn search_files(dir: &str, query: &str, max_results: usize) -> Result<Vec<String>, &'static str> {
    let (vol, rel, start_ino) = resolve_vol_and_inode(dir)?;
    if query.is_empty() {
        return Err("empty search query");
    }
    let mut results = Vec::new();
    let mut stack: Vec<(String, u32, usize)> = vec![(String::from(rel), start_ino, 0)];
    let mut visited_dirs = 0usize;

    while let Some((cur_path, ino, depth)) = stack.pop() {
        if results.len() >= max_results || visited_dirs >= 64 {
            break;
        }
        visited_dirs += 1;
        let Ok(entries) = vol.list_dir_inode(ino) else {
            continue;
        };
        for e in entries {
            if results.len() >= max_results {
                break;
            }
            if e.name.starts_with('.') || e.name == "target" || e.name == "node_modules" {
                continue;
            }
            let matched = ascii_contains_ignore_case(&e.name, query);
            let push_child = e.is_dir && depth < 3;
            if !matched && !push_child {
                continue;
            }
            let mut full = String::with_capacity(
                (if cur_path == "/" { 1 } else { cur_path.len() + 1 }) + e.name.len() + 1,
            );
            if cur_path != "/" {
                full.push_str(&cur_path);
            }
            full.push('/');
            full.push_str(&e.name);
            if matched {
                if push_child {
                    let mut hit = String::with_capacity(full.len() + 1);
                    hit.push_str(&full);
                    hit.push('/');
                    results.push(hit);
                    stack.push((full, e.inode, depth + 1));
                } else {
                    if e.is_dir {
                        full.push('/');
                    }
                    results.push(full);
                }
            } else if push_child {
                stack.push((full, e.inode, depth + 1));
            }
        }
    }
    Ok(results)
}

/// Recursive case-insensitive full-text grep across UTF-8 config/log files on ext4 SSDs
/// (designed for offline rescue inspection of `/etc`, `/var/log`, `/boot`, or user projects).
pub fn grep_dir(dir: &str, pattern: &str, max_hits: usize) -> Result<String, &'static str> {
    use core::fmt::Write as _;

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
        let Ok(entries) = vol.list_dir_inode(ino) else {
            continue;
        };
        for e in entries {
            if hits >= limit || files_scanned >= 256 {
                break;
            }
            if e.name.starts_with('.') || e.name == "target" || e.name == "node_modules" {
                continue;
            }
            if e.is_dir {
                if depth < 3 {
                    let mut full = String::with_capacity(
                        (if cur_path == "/" { 1 } else { cur_path.len() + 1 }) + e.name.len(),
                    );
                    if cur_path != "/" {
                        full.push_str(&cur_path);
                    }
                    full.push('/');
                    full.push_str(&e.name);
                    stack.push((full, e.inode, depth + 1));
                }
                continue;
            }
            if e.size == 0 || e.size > 512 * 1024 {
                continue;
            }
            let Ok(inode) = vol.read_inode(e.inode) else {
                continue;
            };
            if !inode.is_regular() {
                continue;
            }
            files_scanned += 1;
            let cap = (inode.size as usize).min(128 * 1024);
            if vol.read_inode_prefix_into(&inode, cap, &mut file_scratch).is_err() {
                continue;
            }
            let data = file_scratch.as_slice();
            if data.iter().take(512).any(|&b| b == 0) {
                continue; // skip binary files
            }
            let Ok(text) = core::str::from_utf8(&data) else {
                continue;
            };
            for (li, line) in text.lines().enumerate() {
                if ascii_contains_ignore_case(line, pat) {
                    let trimmed = line.trim();
                    let snippet = if trimmed.len() > 140 {
                        let mut cut = 140;
                        while cut > 0 && !trimmed.is_char_boundary(cut) {
                            cut -= 1;
                        }
                        &trimmed[..cut]
                    } else {
                        trimmed
                    };
                    if cur_path != "/" {
                        out.push_str(&cur_path);
                    }
                    let _ = writeln!(out, "/{}:{}: {}", e.name, li + 1, snippet);
                    hits += 1;
                    if hits >= limit || out.len() >= 2600 {
                        break;
                    }
                }
            }
        }
    }
    if hits == 0 {
        let _ = write!(
            out,
            "0 matches for '{pattern}' under {dir} (scanned {files_scanned} files)",
        );
        Ok(out)
    } else {
        let _ = write!(out, "({hits} match(es) across {files_scanned} scanned files)");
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
        Ok(Self {
            vol_idx: vol.vol_idx,
            number: ino,
            inode,
            ext_cache: Vec::with_capacity(32),
            last_ext: None,
        })
    }

    pub fn size(&self) -> u64 {
        self.inode.size
    }

    /// Names this content of the file: the volume, the number of the file, its size and the times of
    /// its last change, as they were at `open`. Each system that writes to the file changes a time.
    pub fn stamp(&self) -> Result<String, &'static str> {
        let vol = volume(self.vol_idx)?;
        let mut uuid = [0u8; 16];
        vol.read_bytes(1024 + 0x68, &mut uuid)?;
        let mut out = String::new();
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

    /// Maps logical file byte offset `pos` to `(ext_start, ext_end, phys_start, is_unwritten)`.
    /// Returns `None` for sparse holes up to the next allocated extent (or EOF).
    fn lookup_extent(&mut self, vol: &Ext4Volume, pos: u64) -> Result<(u64, u64, u64, bool), &'static str> {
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
        let vols = unsafe { &*(&raw const EXT4_VOLUMES) };
        // An index past the NVMe disks belongs to another driver.
        vols.get(self.vol_idx).is_some_and(|vol| crate::nvme::is_recovering(vol.disk_idx))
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

    /// Returns the place of these bytes in the partition and their number. Bytes without a place are
    /// zeros.
    fn next_place(&mut self, vol: &Ext4Volume, at: u64, len: usize) -> Result<(Option<u64>, usize), &'static str> {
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
        let (mut at, mut places) = (offset, Vec::new());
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
    ) -> Result<(usize, usize, Vec<cranos_runtime::block_volume::PhysicalExtent>), &'static str> {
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

        let mut extents: Vec<cranos_runtime::block_volume::PhysicalExtent> = Vec::new();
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
            let rel_phys = phys_rel.checked_add(inner).ok_or("extent offset overflow")?;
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
    let names = vol.resolve_path_depth(rel, 0)?.1;
    let total_len: usize = names.iter().map(|n| 1 + n.len()).sum::<usize>().max(1);
    let mut joined = String::with_capacity(total_len);
    if names.is_empty() {
        joined.push('/');
    } else {
        for name in &names {
            joined.push('/');
            joined.push_str(name);
        }
    }
    Ok((vol.disk_idx, vol.part_byte_start, joined))
}

/// Returns true when no change of the file system waits in its journal.
pub fn is_settled(disk_idx: usize, part_byte_start: u64) -> Result<bool, &'static str> {
    let mut superblock = [0u8; 1024];
    block::read_bytes(disk_idx, part_byte_start + 1024, &mut superblock)?;
    Ok(cranos_runtime::storage_service::ext4_is_settled(&superblock))
}

/// Returns ext4 volume indices backed by writable bare-metal NVMe disks.
pub fn nvme_vol_indices() -> Vec<usize> {
    let n_nvme = crate::nvme::disk_count();
    let vols = unsafe { &*(&raw const EXT4_VOLUMES) };
    vols.iter()
        .filter(|v| v.disk_idx < n_nvme)
        .map(|v| v.vol_idx)
        .collect()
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
    /// What the packages say about the files of the programs. Empty for an image from an older builder.
    pub program_types: Vec<ProgramTypes>,
}

fn valid_ident(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 48
        && s.as_bytes()[0].is_ascii_alphanumeric()
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
}

fn nested_parse_super(file: &mut crate::svm_mmio::GuestDiskFile) -> Option<Ext4Super> {
    let mut sb = [0u8; 1024];
    (file.read_at(1024, &mut sb).ok()? == sb.len()).then(|| parse_super(&sb))?
}

fn nested_read_inode(file: &mut crate::svm_mmio::GuestDiskFile, sb: &Ext4Super, ino: u32) -> Option<Inode> {
    if ino == 0 {
        return None;
    }
    let group = (ino - 1) / sb.inodes_per_group;
    let index = (ino - 1) % sb.inodes_per_group;
    let bgdt_block = if sb.block_size == 1024 { 2u64 } else { 1u64 };
    let desc_off = bgdt_block * sb.block_size + (group as u64) * (sb.desc_size as u64);
    let mut desc = [0u8; 64];
    let want_d = (sb.desc_size as usize).min(64);
    if file.read_at(desc_off, &mut desc[..want_d]).ok()? != want_d {
        return None;
    }
    let mut inode_table_blk = le32(&desc, 8) as u64;
    if sb.is_64bit && sb.desc_size >= 64 {
        inode_table_blk |= (le32(&desc, 40) as u64) << 32;
    }
    let inode_off = inode_table_blk * sb.block_size + (index as u64) * (sb.inode_size as u64);
    let mut raw = [0u8; 256];
    let to_read = (sb.inode_size as usize).min(256);
    if file.read_at(inode_off, &mut raw[..to_read]).ok()? != to_read {
        return None;
    }
    Some(Inode::parse(&raw))
}

/// Reads the first 256 KiB of a directory or a file in a container image.
fn nested_read_bytes(file: &mut crate::svm_mmio::GuestDiskFile, sb: &Ext4Super, inode: &Inode) -> Option<Vec<u8>> {
    let total = (inode.size as usize).min(256 * 1024);
    let mut out = vec![0u8; total];
    let bs = sb.block_size;
    if (inode.flags & EXT4_EXTENTS_FL) != 0 {
        let node = &inode.block_data;
        if le16(node, 0) != EXT4_EXT_MAGIC || le16(node, 6) != 0 {
            return None;
        }
        let entries = (le16(node, 2) as usize).min(4);
        for i in 0..entries {
            let off = 12 + i * 12;
            let ee_block = le32(node, off) as u64;
            let raw_len = le16(node, off + 4);
            if raw_len > 32768 {
                continue;
            }
            let ee_len = raw_len as u64;
            let phys_blk = (le32(node, off + 8) as u64) | ((le16(node, off + 6) as u64) << 32);
            let dst_start = (ee_block * bs) as usize;
            if dst_start >= total {
                continue;
            }
            let len = ((ee_len * bs) as usize).min(total - dst_start);
            let _ = file.read_at(phys_blk * bs, &mut out[dst_start..dst_start + len]);
        }
        Some(out)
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
        Some(out)
    }
}

fn nested_read_dir_bytes(
    file: &mut crate::svm_mmio::GuestDiskFile,
    sb: &Ext4Super,
    dir_ino: u32,
) -> Option<Vec<u8>> {
    let inode = nested_read_inode(file, sb, dir_ino).filter(Inode::is_dir)?;
    nested_read_bytes(file, sb, &inode)
}

fn nested_find_child(
    file: &mut crate::svm_mmio::GuestDiskFile,
    sb: &Ext4Super,
    dir_ino: u32,
    target: &[u8],
) -> Option<u32> {
    let data = nested_read_dir_bytes(file, sb, dir_ino)?;
    find_ext4_dir_entry_multi_block(&data, sb.block_size as usize, target)
}

fn nested_list_dir(
    file: &mut crate::svm_mmio::GuestDiskFile,
    sb: &Ext4Super,
    dir_ino: u32,
) -> Option<Vec<(String, u32)>> {
    let data = nested_read_dir_bytes(file, sb, dir_ino)?;
    let mut out = Vec::new();
    for (entry_ino, name_bytes) in Ext4DirEntryIter::new(&data, sb.block_size as usize) {
        if let Ok(name) = core::str::from_utf8(name_bytes) {
            out.push((String::from(name), entry_ino));
        }
    }
    Some(out)
}

/// Reads the same data from the image of a catalog entry, also when the App Installer made it.
pub fn inspect_installed_image(image: &str) -> Result<Option<DiscoveredContainerImage>, String> {
    let path = image_disk(image);
    let file = crate::svm_mmio::GuestDiskFile::look(&path)?;
    let size = file.size();
    Ok(inspect_container_image(file, String::from(image), path, size))
}

fn inspect_container_image(
    mut file: crate::svm_mmio::GuestDiskFile,
    image: String,
    path: String,
    size_bytes: u64,
) -> Option<DiscoveredContainerImage> {
    let sb = nested_parse_super(&mut file)?;
    let root_data = nested_read_dir_bytes(&mut file, &sb, ROOT_INO)?;
    let root = scan_ext4_root_markers(&root_data, sb.block_size as usize);

    let mut programs: Vec<String> = Vec::new();
    let mut program_types: Vec<ProgramTypes> = Vec::new();
    if let Some(aino) = root.apps_ino
        && let Some(entries) = nested_list_dir(&mut file, &sb, aino)
    {
        for (name, _) in &entries {
            if let Some(stem) = name.strip_suffix(".sh")
                && valid_ident(stem)
                && !programs.iter().any(|p| p == stem)
            {
                programs.push(String::from(stem));
                if root.has_cran_open_v1 {
                    let text = entries
                        .iter()
                        .find(|(n, _)| n.strip_suffix(".open") == Some(stem))
                        .and_then(|(_, ino)| nested_read_inode(&mut file, &sb, *ino))
                        .filter(|inode| inode.is_regular() && inode.size as usize <= MAX_TYPES_BYTES)
                        .and_then(|inode| nested_read_bytes(&mut file, &sb, &inode))
                        .map(|bytes| String::from_utf8_lossy(&bytes).into_owned());
                    program_types.push(ProgramTypes::new(&image, stem, text.as_deref()));
                }
            }
        }
    }
    programs.sort();

    let etc = root
        .etc_ino
        .and_then(|eino| nested_read_dir_bytes(&mut file, &sb, eino))
        .map(|data| scan_ext4_etc_markers(&data, sb.block_size as usize))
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
        program_types,
    })
}

/// Returns `true` when the nested ext4 container image at `disk_path` ships `/vfs_ro`
/// (capable of mounting `/grants` and `/host/<alias>` via `HC_VFS_RO`).
pub fn container_image_has_vfs_ro(disk_path: &str) -> bool {
    container_image_has_root_file(disk_path, "vfs_ro")
}

/// Reads the text file `file_name` in the root directory of a container image. Returns `None` for an
/// image without this file. The text has at most 256 KiB.
pub fn read_container_root_file(disk_path: &str, file_name: &str) -> Result<Option<String>, String> {
    let mut file = crate::svm_mmio::GuestDiskFile::look(disk_path)?;
    let broken = || String::from("cannot read the installed image");
    let sb = nested_parse_super(&mut file).ok_or_else(broken)?;
    let root_data = nested_read_dir_bytes(&mut file, &sb, ROOT_INO).ok_or_else(broken)?;
    let Some(ino) = find_ext4_dir_entry_multi_block(
        &root_data,
        sb.block_size as usize,
        file_name.as_bytes(),
    ) else {
        return Ok(None);
    };
    let inode = nested_read_inode(&mut file, &sb, ino)
        .filter(Inode::is_regular)
        .ok_or_else(broken)?;
    let bytes = nested_read_bytes(&mut file, &sb, &inode).ok_or_else(broken)?;
    String::from_utf8(bytes).map(Some).map_err(|_| broken())
}

/// The names in the folder `folder` of a container image.
pub fn container_folder(disk_path: &str, folder: &str) -> Option<Vec<String>> {
    let mut file = crate::svm_mmio::GuestDiskFile::look(disk_path).ok()?;
    let sb = nested_parse_super(&mut file)?;
    let mut ino = ROOT_INO;
    for part in folder.split('/') {
        ino = nested_find_child(&mut file, &sb, ino, part.as_bytes())?;
    }
    let entries = nested_list_dir(&mut file, &sb, ino)?;
    Some(entries.into_iter().map(|(name, _)| name).collect())
}

/// Returns true when the root directory of a container image has an entry called `file_name`.
pub fn container_image_has_root_file(disk_path: &str, file_name: &str) -> bool {
    let Ok(mut file) = crate::svm_mmio::GuestDiskFile::look(disk_path) else {
        return false;
    };
    let Some(sb) = nested_parse_super(&mut file) else {
        return false;
    };
    nested_find_child(&mut file, &sb, ROOT_INO, file_name.as_bytes()).is_some()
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
        let Ok(file) = OpenFile::open(&path) else {
            continue;
        };
        let file = crate::svm_mmio::GuestDiskFile::ext4(file);
        if let Some(info) = inspect_container_image(file, String::from(stem), path, entry.size) {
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
    for part in ["apps", name] {
        let dir_data = nested_read_dir_bytes(&mut file, &sb, ino).ok_or_else(broken)?;
        let Some(found) =
            find_ext4_dir_entry_multi_block(&dir_data, sb.block_size as usize, part.as_bytes())
        else {
            return Ok(None);
        };
        ino = found;
    }
    let inode = nested_read_inode(&mut file, &sb, ino).filter(Inode::is_regular).ok_or_else(broken)?;
    nested_read_bytes(&mut file, &sb, &inode).ok_or_else(broken).map(Some)
}
