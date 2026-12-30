use alloc::vec::Vec;

use cranos_runtime::xapian_hwid_hotpath::{
    pack_docid, parse_chunk_postings, unpack_docid, unpack_uint,
};

use super::btree::{GlassIndex, XapianBlockReader};

pub(super) const MAX_POSTINGS_PER_TERM: usize = 6_000;
const MAX_CHUNKS_PER_TERM: usize = 24;

impl GlassIndex {
    pub(super) fn peek_term_freq_into(
        &mut self,
        term: &[u8],
        read_fn: XapianBlockReader<'_>,
        tag_out: &mut Vec<u8>,
    ) -> Option<u64> {
        if !self
            .lookup_exact_into(self.postlist, term, read_fn, tag_out)
            .ok()?
        {
            return None;
        }
        let mut p = 0usize;
        unpack_uint(tag_out, &mut p)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn fetch_term_postings_into(
        &mut self,
        term: &[u8],
        first_tag: &[u8],
        cap: usize,
        read_fn: XapianBlockReader<'_>,
        posts: &mut Vec<(u32, u16)>,
        seek: &mut Vec<u8>,
        ckey: &mut Vec<u8>,
        ctag: &mut Vec<u8>,
    ) -> u64 {
        posts.clear();
        let Some((tf, mut last_did, mut is_last)) =
            parse_chunk_postings(first_tag, true, 0, posts, cap)
        else {
            return 0;
        };
        if is_last || posts.len() >= cap {
            return tf;
        }
        let prefix_len = term.len() + 1;
        seek.clear();
        seek.reserve(prefix_len + 5);
        seek.extend_from_slice(term);
        seek.push(0);
        for _ in 0..MAX_CHUNKS_PER_TERM {
            if is_last || posts.len() >= cap {
                break;
            }
            let (pd, plen) = pack_docid(last_did.saturating_add(1));
            seek.truncate(prefix_len);
            seek.extend_from_slice(&pd[..plen]);
            let found = self.lookup_ge_prefix_into(
                self.postlist,
                seek,
                &seek[..prefix_len],
                read_fn,
                ckey,
                ctag,
            );
            let Ok(true) = found else {
                break;
            };
            let Some(c_first) = unpack_docid(&ckey[prefix_len..]) else {
                break;
            };
            let Some((_, next_last, next_is_last)) =
                parse_chunk_postings(ctag, false, c_first, posts, cap)
            else {
                break;
            };
            if next_last <= last_did {
                break;
            }
            last_did = next_last;
            is_last = next_is_last;
        }
        tf
    }
}
