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
    last: Option<PageSet>,
    known: Arc<PageSet>,
    // What the disk has.
    saved: Arc<PageSet>,
    is_new: bool,
}

impl StartPages {
    /// A quarter of the memory of a guest with 4 GiB. A copy of it takes less than a quarter of a second.
    pub const MOST: usize = 1 << 18;

    /// One more container changed these pages. A page counts when the last two containers changed it, so the
    /// memory of one large program does not go to all later containers.
    pub fn learn(&mut self, changed: PageSet) {
        let known = self
            .last
            .as_ref()
            .map_or_else(|| changed.clone(), |last| last.both(&changed));
        self.known = Arc::new(known.up_to(Self::MOST));
        self.last = Some(changed);
        let same = self.known.count_both(&self.saved);
        let most = self.known.count().max(self.saved.count());
        self.is_new = most - same > most / 8;
    }

    /// The pages from the disk. The next container counts alone when there are none.
    pub fn from_disk(saved: PageSet) -> Self {
        let known = Arc::new(saved.up_to(Self::MOST));
        let last = (known.count() > 0).then(|| PageSet::clone(&known));
        Self {
            last,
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
        // `group` and `page` are in the same 4-page group and therefore always in the same `u64` word.
        let first = if page == group {
            group
        } else {
            let group_bit = group & 63;
            let mask = ((1u64 << (page - group)) - 1) << group_bit;
            let prev = bits[page >> 6] & mask;
            if prev == 0 {
                group
            } else {
                (page & !63) + (63 - prev.leading_zeros() as usize) + 1
            }
        };
        let before = if first == 0 {
            0
        } else {
            let last = first - 1;
            let wi = last >> 6;
            let bi = last & 63;
            let in_hi = (bits[wi] << (63 - bi)).leading_ones() as usize;
            if in_hi <= bi || wi == 0 || in_hi >= Self::LONGEST {
                in_hi.min(Self::LONGEST)
            } else {
                (in_hi + bits[wi - 1].leading_ones() as usize).min(Self::LONGEST)
            }
        };
        let end_limit = (first + before).max(group + Self::GROUP).min(PAGES);
        let search_from = page + 1;
        let end = if search_from >= end_limit {
            end_limit
        } else {
            let w0 = search_from >> 6;
            let w1 = (end_limit - 1) >> 6;
            let tail0 = bits[w0] >> (search_from & 63);
            if w0 == w1 {
                let span = end_limit - search_from;
                let masked = if span == 64 {
                    tail0
                } else {
                    tail0 & ((1u64 << span) - 1)
                };
                if masked != 0 {
                    search_from + masked.trailing_zeros() as usize
                } else {
                    end_limit
                }
            } else if tail0 != 0 {
                search_from + tail0.trailing_zeros() as usize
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
        };
        let total = count(bits);
        if total + (end - first) > Self::MANY {
            Step::Join
        } else {
            Step::Copy(first..end)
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
