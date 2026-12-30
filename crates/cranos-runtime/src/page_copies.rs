//! Which pages of a stored guest a container copied for itself (#415 point 123).
//!
//! The memory of a stored guest has pieces of 2 MiB. A container writes to a few pages of almost each piece,
//! so a copy of the whole piece takes ten times the memory that changes. With this table a container copies
//! small groups of pages. A piece with many changed pages becomes one private piece again, because the
//! processor finds an address in it with fewer steps.

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ops::Range;

use crate::npt_plan::{PAGE_2M, PAGE_4K};

/// The pages of one piece.
pub const PAGES: usize = (PAGE_2M / PAGE_4K) as usize;

const NAME: &[u8; 16] = b"cranos pages 1\0\0";
const HEAD: usize = NAME.len() + 32 + 4;
const ROW: usize = 4 + PAGES / 8;

/// Pages of the memory of a guest, with one bit for each page of a piece.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PageSet(BTreeMap<usize, [u64; PAGES / 64]>);

impl PageSet {
    pub fn insert(&mut self, piece: usize, page: usize) {
        if page < PAGES {
            self.0.entry(piece).or_default()[page / 64] |= 1 << (page % 64);
        }
    }

    pub fn insert_piece(&mut self, piece: usize) {
        self.0.insert(piece, [u64::MAX; PAGES / 64]);
    }

    /// Merges a 512-page bitset mask for `piece` in one map lookup, ignoring all-zero masks.
    pub fn insert_mask(&mut self, piece: usize, mask: [u64; PAGES / 64]) {
        if mask.iter().all(|&w| w == 0) {
            return;
        }
        let entry = self.0.entry(piece).or_default();
        for (dst, src) in entry.iter_mut().zip(mask) {
            *dst |= src;
        }
    }

    #[inline]
    pub fn contains(&self, piece: usize, page: usize) -> bool {
        page < PAGES
            && self
                .0
                .get(&piece)
                .is_some_and(|bits| (bits[page / 64] >> (page % 64)) & 1 != 0)
    }

    /// Returns the raw 512-page bitset for `piece`, if any pages in `piece` are set.
    #[inline]
    pub fn bits(&self, piece: usize) -> Option<&[u64; PAGES / 64]> {
        self.0.get(&piece)
    }

    /// Appends each set page index of `piece` into `out` after clearing it, reusing `out`.
    pub fn pages_into(&self, piece: usize, out: &mut Vec<usize>) {
        out.clear();
        if let Some(bits) = self.0.get(&piece) {
            visit_bits(bits, |page| out.push(page));
        }
    }

    /// Visits each set page index of `piece` in ascending order without allocating.
    pub fn visit_pages(&self, piece: usize, f: impl FnMut(usize)) {
        if let Some(bits) = self.0.get(&piece) {
            visit_bits(bits, f);
        }
    }

    /// Visits each piece and its raw 512-page bitset words in ascending piece order.
    pub fn visit_pieces(&self, mut f: impl FnMut(usize, &[u64; PAGES / 64])) {
        for (&piece, bits) in &self.0 {
            f(piece, bits);
        }
    }

    /// Each piece with its pages in order.
    pub fn pieces(&self) -> impl Iterator<Item = (usize, Vec<usize>)> {
        self.0.iter().map(|(&piece, bits)| {
            let mut out = Vec::with_capacity(count(bits));
            visit_bits(bits, |page| out.push(page));
            (piece, out)
        })
    }

    /// The number of the pages.
    pub fn count(&self) -> usize {
        self.0.values().map(count).sum()
    }

    /// The set in bytes, for the container of the stored guest `of`.
    pub fn to_bytes(&self, of: &[u8; 32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(HEAD + self.0.len() * ROW);
        bytes.extend_from_slice(NAME);
        bytes.extend_from_slice(of);
        bytes.extend_from_slice(&(self.0.len() as u32).to_le_bytes());
        for (&piece, bits) in &self.0 {
            bytes.extend_from_slice(&(piece as u32).to_le_bytes());
            bits.iter()
                .for_each(|word| bytes.extend_from_slice(&word.to_le_bytes()));
        }
        bytes
    }

    /// The set from [`Self::to_bytes`]. `None`: it belongs to another stored guest, or it is damaged.
    pub fn from_bytes(bytes: &[u8], of: &[u8; 32]) -> Option<Self> {
        let rows = bytes.strip_prefix(NAME)?.strip_prefix(of)?;
        let (count, rows) = rows.split_first_chunk::<4>()?;
        let rows = rows.get(..(u32::from_le_bytes(*count) as usize).checked_mul(ROW)?)?;
        let (row_chunks, _) = rows.as_chunks::<ROW>();
        let mut map = BTreeMap::new();
        for chunk in row_chunks {
            let piece = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
            let bits = core::array::from_fn(|at| {
                let off = 4 + at * 8;
                u64::from_le_bytes([
                    chunk[off],
                    chunk[off + 1],
                    chunk[off + 2],
                    chunk[off + 3],
                    chunk[off + 4],
                    chunk[off + 5],
                    chunk[off + 6],
                    chunk[off + 7],
                ])
            });
            map.insert(piece, bits);
        }
        Some(Self(map))
    }

    // The pages that are in both sets.
    fn both(&self, other: &Self) -> Self {
        let mut map = BTreeMap::new();
        for (&piece, bits) in &self.0 {
            let Some(others) = other.0.get(&piece) else {
                continue;
            };
            let masked = core::array::from_fn(|word| bits[word] & others[word]);
            if count(&masked) > 0 {
                map.insert(piece, masked);
            }
        }
        Self(map)
    }

    // The pages that appear in at least two of the three sets: `(a ∩ b) ∪ (b ∩ c) ∪ (a ∩ c)`.
    fn in_at_least_two(a: &Self, b: &Self, c: &Self) -> Self {
        let mut map = BTreeMap::new();
        let mut add_both = |left: &Self, right: &Self| {
            let (small, large) = if left.0.len() <= right.0.len() {
                (&left.0, &right.0)
            } else {
                (&right.0, &left.0)
            };
            for (&piece, bits) in small {
                let Some(others) = large.get(&piece) else {
                    continue;
                };
                let masked = core::array::from_fn(|word| bits[word] & others[word]);
                if count(&masked) > 0 {
                    let entry = map.entry(piece).or_insert([0u64; PAGES / 64]);
                    for word in 0..(PAGES / 64) {
                        entry[word] |= masked[word];
                    }
                }
            }
        };
        add_both(a, b);
        add_both(b, c);
        add_both(a, c);
        Self(map)
    }

    // Counts intersecting set pages without allocating a temporary `BTreeMap`.
    fn count_both(&self, other: &Self) -> usize {
        let (small, large) = if self.0.len() <= other.0.len() {
            (&self.0, &other.0)
        } else {
            (&other.0, &self.0)
        };
        let mut total = 0usize;
        for (piece, bits) in small {
            if let Some(others) = large.get(piece) {
                for word in 0..(PAGES / 64) {
                    total += (bits[word] & others[word]).count_ones() as usize;
                }
            }
        }
        total
    }

    // The first pieces, with at most `most` pages.
    fn up_to(self, most: usize) -> Self {
        let mut pages = 0usize;
        let mut map = BTreeMap::new();
        for (piece, bits) in self.0 {
            pages += count(&bits);
            if pages > most {
                break;
            }
            map.insert(piece, bits);
        }
        Self(map)
    }
}

#[inline]
fn count(bits: &[u64; PAGES / 64]) -> usize {
    bits.iter().map(|word| word.count_ones() as usize).sum()
}

#[inline]
fn visit_bits(bits: &[u64; PAGES / 64], mut f: impl FnMut(usize)) {
    for (wi, &word) in bits.iter().enumerate() {
        let mut w = word;
        let base = wi * 64;
        while w != 0 {
            f(base + w.trailing_zeros() as usize);
            w &= w - 1;
        }
    }
}

fn pages_of(bits: &[u64; PAGES / 64]) -> impl Iterator<Item = usize> + '_ {
    bits.iter().enumerate().flat_map(|(wi, &word)| {
        let mut w = word;
        let base = wi * 64;
        core::iter::from_fn(move || {
            if w == 0 {
                return None;
            }
            let page = base + w.trailing_zeros() as usize;
            w &= w - 1;
            Some(page)
        })
    })
}

/// The pages that each container of one stored guest changes after its start.
///
/// The system of the guest goes on with the same work in each container, so two containers change nearly the
/// same pages, also with different programs. A new container gets private copies of these pages before its
/// guest runs. Without them the processor of the guest stops at the first write to each group of pages.
#[derive(Default)]
pub struct StartPages {
    prev: Option<PageSet>,
    last: Option<PageSet>,
    known: Arc<PageSet>,
    // What the disk has.
    saved: Arc<PageSet>,
    is_new: bool,
}

impl StartPages {
    /// A quarter of the memory of a guest with 4 GiB. A copy of it takes less than a quarter of a second.
    pub const MOST: usize = 1 << 18;

    /// One more container changed these pages. A page counts once at least two of the last three
    /// containers changed it (while a single cold container counts alone so the second start is
    /// already fast). That keeps one-off large programs out of later containers while preventing a
    /// single fast start from evicting boundary pages and oscillating between fast and slow starts.
    pub fn learn(&mut self, changed: PageSet) {
        let known = match (&self.prev, &self.last) {
            (Some(prev), Some(last)) => PageSet::in_at_least_two(prev, last, &changed),
            (None, Some(last)) => last.both(&changed),
            _ => changed.clone(),
        };
        self.known = Arc::new(known.up_to(Self::MOST));
        self.prev = self.last.replace(changed);
        let same = self.known.count_both(&self.saved);
        let most = self.known.count().max(self.saved.count());
        self.is_new = most - same > most / 8;
    }

    /// The pages from the disk. Both recent slots start from the verified on-disk set so a single
    /// unusually fast or small start does not evict proven pages, while pages unused across two
    /// consecutive starts still retire cleanly. When the disk has no pages, the next container
    /// counts alone.
    pub fn from_disk(saved: PageSet) -> Self {
        let known = Arc::new(saved.up_to(Self::MOST));
        let seed = (known.count() > 0).then(|| PageSet::clone(&known));
        Self {
            prev: seed.clone(),
            last: seed,
            saved: known.clone(),
            known,
            is_new: false,
        }
    }

    pub fn known(&self) -> Arc<PageSet> {
        self.known.clone()
    }

    /// The disk lost its list.
    pub fn save_again(&mut self) {
        self.saved = Arc::default();
        self.is_new = self.known.count() > 0;
    }

    /// The pages for the disk, when more than an eighth of them is new or gone.
    pub fn take_for_disk(&mut self) -> Option<Arc<PageSet>> {
        core::mem::take(&mut self.is_new).then(|| {
            self.saved = self.known.clone();
            self.known()
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    /// The page is private already.
    Nothing,
    /// Copy these pages.
    Copy(Range<usize>),
    /// Copy the whole piece into one new piece.
    Join,
}

/// Up to [`PageCopies::LONGEST`] shared pages inside one 2 MiB piece (across at most two adjacent
/// 64-page words) to copy in a single CoW shootdown batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageBatch {
    first_word: u8,
    lo: u64,
    hi: u64,
}

impl PageBatch {
    /// Builds a batch from a contiguous page range (`1 <= range.len() <= PageCopies::LONGEST`).
    #[inline]
    pub fn from_range(range: Range<usize>) -> Self {
        debug_assert!(
            !range.is_empty() && range.len() <= PageCopies::LONGEST && range.end <= PAGES
        );
        let w0 = range.start >> 6;
        let w1 = (range.end - 1) >> 6;
        let b0 = range.start & 63;
        if w0 == w1 {
            let span = range.end - range.start;
            let mask = if span == 64 {
                u64::MAX
            } else {
                ((1u64 << span) - 1) << b0
            };
            Self {
                first_word: w0 as u8,
                lo: mask,
                hi: 0,
            }
        } else {
            let lo = u64::MAX << b0;
            let hi_bits = range.end - (w1 << 6);
            let hi = if hi_bits == 64 {
                u64::MAX
            } else {
                (1u64 << hi_bits) - 1
            };
            Self {
                first_word: w0 as u8,
                lo,
                hi,
            }
        }
    }

    /// Builds a batch from a single 64-page word index (`0..8`) and non-zero bitmask.
    #[inline]
    pub const fn from_word_mask(word: usize, mask: u64) -> Self {
        debug_assert!(word < PAGES / 64 && mask != 0);
        Self {
            first_word: word as u8,
            lo: mask,
            hi: 0,
        }
    }

    /// Number of 4 KiB pages included in this batch.
    #[inline]
    pub const fn len(&self) -> usize {
        (self.lo.count_ones() + self.hi.count_ones()) as usize
    }

    /// Returns `true` when the batch contains no pages.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.lo == 0 && self.hi == 0
    }

    /// Returns `true` if `page` is included in this batch.
    #[inline]
    pub const fn contains(&self, page: usize) -> bool {
        if page >= PAGES {
            return false;
        }
        let w = page >> 6;
        let b = page & 63;
        let fw = self.first_word as usize;
        if w == fw {
            (self.lo >> b) & 1 != 0
        } else if w == fw + 1 {
            (self.hi >> b) & 1 != 0
        } else {
            false
        }
    }

    /// Returns `(first_word, lo_mask, hi_mask)`.
    #[inline]
    pub const fn word_masks(&self) -> (usize, u64, u64) {
        (self.first_word as usize, self.lo, self.hi)
    }

    /// Visits every page index in this batch in ascending order without allocating.
    #[inline]
    pub fn visit(&self, mut f: impl FnMut(usize)) {
        let base0 = (self.first_word as usize) << 6;
        let mut w = self.lo;
        while w != 0 {
            f(base0 + w.trailing_zeros() as usize);
            w &= w - 1;
        }
        if self.hi != 0 {
            let base1 = base0 + 64;
            let mut w = self.hi;
            while w != 0 {
                f(base1 + w.trailing_zeros() as usize);
                w &= w - 1;
            }
        }
    }
}

/// Batched CoW plan returned by [`PageCopies::step_batch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchStep {
    /// The faulting page is already private.
    Nothing,
    /// Copy these guaranteed-shared pages in one two-phase CoW shootdown.
    Copy(PageBatch),
    /// Promote the whole 2 MiB piece to a single private 2 MiB frame.
    Join,
}

#[inline]
fn count_contiguous_ones_before(bits: &[u64; PAGES / 64], limit: usize, cap: usize) -> usize {
    if limit == 0 {
        return 0;
    }
    let last = limit - 1;
    let wi = last >> 6;
    let bi = last & 63;
    let in_hi = (bits[wi] << (63 - bi)).leading_ones() as usize;
    if in_hi <= bi || wi == 0 || in_hi >= cap {
        in_hi.min(cap)
    } else {
        (in_hi + bits[wi - 1].leading_ones() as usize).min(cap)
    }
}

#[inline]
fn count_contiguous_ones_after(bits: &[u64; PAGES / 64], start: usize, cap: usize) -> usize {
    if start >= PAGES {
        return 0;
    }
    let wi = start >> 6;
    let bi = start & 63;
    let in_lo = (bits[wi] >> bi).trailing_ones() as usize;
    if in_lo < 64 - bi || wi + 1 >= PAGES / 64 || in_lo >= cap {
        in_lo.min(cap)
    } else {
        (in_lo + bits[wi + 1].trailing_ones() as usize).min(cap)
    }
}

#[inline]
fn find_first_one_in(bits: &[u64; PAGES / 64], from: usize, end_limit: usize) -> usize {
    if from >= end_limit {
        return end_limit;
    }
    let w0 = from >> 6;
    let w1 = (end_limit - 1) >> 6;
    let tail0 = bits[w0] >> (from & 63);
    if w0 == w1 {
        let span = end_limit - from;
        let masked = if span == 64 {
            tail0
        } else {
            tail0 & ((1u64 << span) - 1)
        };
        if masked != 0 {
            from + masked.trailing_zeros() as usize
        } else {
            end_limit
        }
    } else if tail0 != 0 {
        from + tail0.trailing_zeros() as usize
    } else {
        let rem1 = end_limit - (w1 << 6);
        let masked1 = if rem1 == 64 {
            bits[w1]
        } else {
            bits[w1] & ((1u64 << rem1) - 1)
        };
        if masked1 != 0 {
            (w1 << 6) + masked1.trailing_zeros() as usize
        } else {
            end_limit
        }
    }
}

#[inline]
fn find_last_one_below(bits: &[u64; PAGES / 64], start_limit: usize, page: usize) -> usize {
    if start_limit >= page {
        return start_limit;
    }
    let last = page - 1;
    let w1 = last >> 6;
    let w0 = start_limit >> 6;
    let b1 = last & 63;
    if w0 == w1 {
        let b0 = start_limit & 63;
        let span = page - start_limit;
        let mask = if span == 64 {
            u64::MAX
        } else {
            ((1u64 << span) - 1) << b0
        };
        let prev = bits[w1] & mask;
        if prev != 0 {
            (w1 << 6) + (63 - prev.leading_zeros() as usize) + 1
        } else {
            start_limit
        }
    } else {
        let hi_mask = if b1 == 63 {
            u64::MAX
        } else {
            (1u64 << (b1 + 1)) - 1
        };
        let prev1 = bits[w1] & hi_mask;
        if prev1 != 0 {
            (w1 << 6) + (63 - prev1.leading_zeros() as usize) + 1
        } else {
            let b0 = start_limit & 63;
            let lo_mask = u64::MAX << b0;
            let prev0 = bits[w0] & lo_mask;
            if prev0 != 0 {
                (w0 << 6) + (63 - prev0.leading_zeros() as usize) + 1
            } else {
                start_limit
            }
        }
    }
}

#[derive(Default)]
pub struct PageCopies {
    // The private pages of the pieces that the container shares in part.
    private: PageSet,
    // The pieces that are private as a whole.
    whole: Vec<usize>,
    // Places of 4 KiB that no page uses.
    free: Vec<u64>,
}

impl PageCopies {
    /// A program often writes to the next pages too, and each copy stops the processor.
    pub const GROUP: usize = 4;
    /// The most pages of one copy. A program that fills its memory writes to one page after another, so each
    /// copy behind private pages has as many pages as they are.
    pub const LONGEST: usize = 64;
    /// A piece with more private pages becomes one private piece. The pages that it had stay with the container
    /// for later copies, so an early join costs memory: with 128 a container of Windows had twice as much.
    pub const MANY: usize = 384;

    /// Minimum private pages in a 16-page (64 KiB) aligned block (37.5%) before
    /// [`Self::step_batch`] coalesces the remaining shared holes in that block into one CoW
    /// shootdown.
    pub const HOT_BLOCK_TRIGGER: u32 = 6;
    /// Minimum private pages in a 64-page (256 KiB) aligned slab (37.5%) before
    /// [`Self::step_batch`] coalesces the remaining shared holes in that slab into one CoW
    /// shootdown.
    pub const HOT_SLAB_TRIGGER: u32 = 24;

    pub fn is_private(&self, piece: usize, page: usize) -> bool {
        self.private.contains(piece, page)
    }

    /// The private pages of the pieces that the container shares in part, and the pieces without a shared page.
    pub fn private(&self) -> (&PageSet, &[usize]) {
        (&self.private, &self.whole)
    }

    /// What a write to `page` of `piece` needs first. A copy always has `page` in it and no private page. The known
    /// pages of a container can be single ones, so a part of a group can be private.
    pub fn step(&self, piece: usize, page: usize) -> Step {
        if page >= PAGES {
            return Step::Nothing;
        }
        let group = page & !(Self::GROUP - 1);
        let Some(bits) = self.private.0.get(&piece) else {
            return Step::Copy(group..(group + Self::GROUP).min(PAGES));
        };
        if (bits[page >> 6] >> (page & 63)) & 1 != 0 {
            return Step::Nothing;
        }
        let first = find_last_one_below(bits, group, page);
        let before = count_contiguous_ones_before(bits, first, Self::LONGEST);
        let end_limit = (first + before).max(group + Self::GROUP).min(PAGES);
        let end = find_first_one_in(bits, page + 1, end_limit);
        let total = count(bits);
        if total + (end - first) > Self::MANY {
            Step::Join
        } else {
            Step::Copy(first..end)
        }
    }

    /// Batched CoW step that preserves small 16 KiB copies on cold pieces while coalescing
    /// Swiss-cheese holes in hot 64 KiB / 256 KiB slabs and growing symmetrically on downward
    /// sequential writes (stacks, LIFO page allocators) to minimize stop-the-world NPT shootdowns
    /// and full-ASID TLB flushes.
    pub fn step_batch(&self, piece: usize, page: usize) -> BatchStep {
        if page >= PAGES {
            return BatchStep::Nothing;
        }
        let group = page & !(Self::GROUP - 1);
        let Some(bits) = self.private.0.get(&piece) else {
            return BatchStep::Copy(PageBatch::from_range(
                group..(group + Self::GROUP).min(PAGES),
            ));
        };
        let wi = page >> 6;
        let bi = page & 63;
        let word = bits[wi];
        if (word >> bi) & 1 != 0 {
            return BatchStep::Nothing;
        }
        let batch = if word.count_ones() >= Self::HOT_SLAB_TRIGGER {
            PageBatch::from_word_mask(wi, !word)
        } else {
            let blk_mask = 0xFFFFu64 << (bi & !15);
            if (word & blk_mask).count_ones() >= Self::HOT_BLOCK_TRIGGER {
                PageBatch::from_word_mask(wi, blk_mask & !word)
            } else {
                let first = find_last_one_below(bits, group, page);
                let group_end = (group + Self::GROUP).min(PAGES);
                let end_in_group = find_first_one_in(bits, page + 1, group_end);
                let before = count_contiguous_ones_before(bits, first, Self::LONGEST);
                let after = count_contiguous_ones_after(bits, end_in_group, Self::LONGEST);
                if before > 0 && before >= after {
                    let end_limit = (first + before).max(group_end).min(PAGES);
                    let end = find_first_one_in(bits, page + 1, end_limit);
                    PageBatch::from_range(first..end)
                } else if after > 0 {
                    let start_limit = end_in_group.saturating_sub(after.max(Self::GROUP));
                    let start = find_last_one_below(bits, start_limit, page);
                    PageBatch::from_range(start..end_in_group)
                } else {
                    PageBatch::from_range(first..end_in_group)
                }
            }
        };
        let total = count(bits);
        if total + batch.len() > Self::MANY {
            BatchStep::Join
        } else {
            BatchStep::Copy(batch)
        }
    }

    /// Makes sure that `count` places are free. It takes at most one piece of memory. `false`: there is none,
    /// and nothing changed.
    pub fn reserve(&mut self, count: usize, alloc_piece: impl FnOnce() -> Option<u64>) -> bool {
        debug_assert!(count <= PAGES);
        if self.free.len() < count {
            let Some(piece) = alloc_piece() else {
                return false;
            };
            self.free
                .extend((0..PAGES as u64).rev().map(|page| piece + page * PAGE_4K));
        }
        true
    }

    /// Ensures at least `count` private 4 KiB slots exist, claims the pages set in `bits`
    /// for `piece` in a single `BTreeMap` update, and writes each claimed page's address into
    /// `out_hpas[page]`. Returns `false` without mutating `private` if `alloc_piece` fails.
    pub fn reserve_and_claim_piece(
        &mut self,
        piece: usize,
        bits: &[u64; PAGES / 64],
        page_count: usize,
        alloc_piece: impl FnOnce() -> Option<u64>,
        out_hpas: &mut [u64; PAGES],
    ) -> bool {
        if !self.reserve(page_count, alloc_piece) {
            return false;
        }
        let entry = self.private.0.entry(piece).or_default();
        for word in 0..(PAGES / 64) {
            entry[word] |= bits[word];
        }
        visit_bits(bits, |page| {
            out_hpas[page] = self
                .free
                .pop()
                .expect("reserve ensured enough free 4 KiB slots");
        });
        true
    }

    /// Ensures at least `range.len()` private 4 KiB slots exist, pops their addresses into
    /// `out_hpas[..range.len()]`, and marks `range` private in `piece` in one map lookup.
    pub fn reserve_and_take_range(
        &mut self,
        piece: usize,
        range: Range<usize>,
        alloc_piece: impl FnOnce() -> Option<u64>,
        out_hpas: &mut [u64],
    ) -> bool {
        let len = range.len();
        debug_assert!(len <= out_hpas.len() && range.end <= PAGES);
        if !self.reserve(len, alloc_piece) {
            return false;
        }
        let entry = self.private.0.entry(piece).or_default();
        for (dst, page) in out_hpas[..len].iter_mut().zip(range) {
            *dst = self
                .free
                .pop()
                .expect("reserve ensured enough free 4 KiB slots");
            entry[page / 64] |= 1u64 << (page % 64);
        }
        true
    }

    /// Ensures at least `batch.len()` private 4 KiB slots exist, pops their addresses into
    /// `out_hpas[..batch.len()]`, and marks every page in `batch` private in `piece` in one map
    /// lookup.
    pub fn reserve_and_take_batch(
        &mut self,
        piece: usize,
        batch: PageBatch,
        alloc_piece: impl FnOnce() -> Option<u64>,
        out_hpas: &mut [u64],
    ) -> bool {
        let len = batch.len();
        debug_assert!(len > 0 && len <= out_hpas.len());
        if !self.reserve(len, alloc_piece) {
            return false;
        }
        let (fw, lo, hi) = batch.word_masks();
        let entry = self.private.0.entry(piece).or_default();
        debug_assert_eq!(entry[fw] & lo, 0);
        entry[fw] |= lo;
        if hi != 0 {
            debug_assert_eq!(entry[fw + 1] & hi, 0);
            entry[fw + 1] |= hi;
        }
        for dst in &mut out_hpas[..len] {
            *dst = self
                .free
                .pop()
                .expect("reserve ensured enough free 4 KiB slots");
        }
        true
    }

    /// A free place for the private copy of `page`.
    pub fn take(&mut self, piece: usize, page: usize) -> Option<u64> {
        let place = self.free.pop()?;
        self.private.insert(piece, page);
        Some(place)
    }

    /// The whole piece is private now. `place_of` names the old place of each page of this piece.
    pub fn joined(&mut self, piece: usize, place_of: impl Fn(usize) -> Option<u64>) {
        self.whole.push(piece);
        let Some(bits) = self.private.0.remove(&piece) else {
            return;
        };
        self.free.extend(pages_of(&bits).filter_map(place_of));
    }
}
