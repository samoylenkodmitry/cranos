use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::xapian_hwid_hotpath::{
    GlassTableRoot, glass_branch_child, glass_leaf_lookup_exact, glass_leaf_lookup_ge_prefix,
    parse_glass_header,
};

const BLOCK_CACHE_CAP: usize = 64; // 64 * 8 KiB = 512 KiB max per open index

pub struct GlassIndex {
    blob_offset: u64,
    blob_len: u64,
    pub(super) postlist: GlassTableRoot,
    pub(super) docdata: GlassTableRoot,
    block_cache: Vec<(u32, Vec<u8>)>,
    spare_block: Option<Vec<u8>>,
}

fn decode_tag_into(tag: &[u8], compressed: bool, out: &mut Vec<u8>) -> bool {
    out.clear();
    if !compressed {
        out.extend_from_slice(tag);
        return true;
    }
    let Ok(dec) = miniz_oxide::inflate::decompress_to_vec_with_limit(tag, 128 * 1024) else {
        return false;
    };
    *out = dec;
    true
}

/// Block reader callback for reading byte ranges from a Xapian Glass index blob.
pub type XapianBlockReader<'a> = &'a mut dyn FnMut(u64, &mut [u8]) -> Result<(), String>;

impl GlassIndex {
    pub fn open(
        blob_offset: u64,
        blob_len: u64,
        read_fn: XapianBlockReader<'_>,
    ) -> Result<Self, String> {
        if blob_len < 512 {
            return Err(String::from("Xapian blob too small"));
        }
        let mut hdr = [0u8; 512];
        read_fn(blob_offset, &mut hdr)?;
        let tables = parse_glass_header(&hdr).map_err(String::from)?;
        Ok(Self {
            blob_offset,
            blob_len,
            postlist: tables[0],
            docdata: tables[1],
            block_cache: Vec::with_capacity(BLOCK_CACHE_CAP),
            spare_block: None,
        })
    }

    fn read_block<'a>(
        &'a mut self,
        blk_num: u32,
        bs: usize,
        read_fn: XapianBlockReader<'_>,
    ) -> Result<&'a [u8], String> {
        if let Some(pos) = self.block_cache.iter().position(|(b, _)| *b == blk_num) {
            if pos + 1 < self.block_cache.len() {
                let entry = self.block_cache.remove(pos);
                self.block_cache.push(entry);
            }
            return Ok(self.block_cache[self.block_cache.len() - 1].1.as_slice());
        }
        let rel = (blk_num as u64).saturating_mul(bs as u64);
        if rel.saturating_add(bs as u64) > self.blob_len {
            return Err(String::from("Xapian block out of range"));
        }
        let mut buf = if let Some(mut spare) = self.spare_block.take() {
            spare.resize(bs, 0);
            spare
        } else if self.block_cache.len() >= BLOCK_CACHE_CAP {
            let (_, mut evicted) = self.block_cache.remove(0);
            evicted.resize(bs, 0);
            evicted
        } else {
            vec![0u8; bs]
        };
        if let Err(err) = read_fn(self.blob_offset + rel, &mut buf) {
            self.spare_block = Some(buf);
            return Err(err);
        }
        self.block_cache.push((blk_num, buf));
        Ok(self.block_cache[self.block_cache.len() - 1].1.as_slice())
    }

    fn descend_to_leaf(
        &mut self,
        tbl: GlassTableRoot,
        key: &[u8],
        read_fn: XapianBlockReader<'_>,
    ) -> Result<u32, String> {
        let mut blk = tbl.root;
        for _ in 0..tbl.level {
            let data = self.read_block(blk, tbl.block_size, read_fn)?;
            blk = glass_branch_child(data, key).map_err(String::from)?;
        }
        Ok(blk)
    }

    pub(super) fn lookup_exact_into(
        &mut self,
        tbl: GlassTableRoot,
        key: &[u8],
        read_fn: XapianBlockReader<'_>,
        out: &mut Vec<u8>,
    ) -> Result<bool, String> {
        let leaf = self.descend_to_leaf(tbl, key, read_fn)?;
        let data = self.read_block(leaf, tbl.block_size, read_fn)?;
        if let Some((tag, comp)) = glass_leaf_lookup_exact(data, key) {
            return Ok(decode_tag_into(tag, comp, out));
        }
        Ok(false)
    }

    pub(super) fn lookup_ge_prefix_into(
        &mut self,
        tbl: GlassTableRoot,
        seek_key: &[u8],
        prefix: &[u8],
        read_fn: XapianBlockReader<'_>,
        key_out: &mut Vec<u8>,
        tag_out: &mut Vec<u8>,
    ) -> Result<bool, String> {
        let leaf = self.descend_to_leaf(tbl, seek_key, read_fn)?;
        let data = self.read_block(leaf, tbl.block_size, read_fn)?;
        if let Some((mk, tag, comp)) = glass_leaf_lookup_ge_prefix(data, seek_key, prefix) {
            key_out.clear();
            key_out.extend_from_slice(mk);
            return Ok(decode_tag_into(tag, comp, tag_out));
        }
        Ok(false)
    }
}
