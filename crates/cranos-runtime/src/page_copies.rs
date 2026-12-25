//! Which pages of a stored guest a container copied for itself (#415 point 123).
//!
//! The memory of a stored guest has pieces of 2 MiB. A container writes to a few pages of almost each piece,
//! so a copy of the whole piece takes ten times the memory that changes. With this table a container copies
//! small groups of pages. A piece with many changed pages becomes one private piece again, because the
//! processor finds an address in it with fewer steps.

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ops::Range;

use crate::npt_plan::{PAGE_2M, PAGE_4K};

/// The pages of one piece.
pub const PAGES: usize = (PAGE_2M / PAGE_4K) as usize;

/// Pages of the memory of a guest, with one bit for each page of a piece.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PageSet(BTreeMap<usize, [u64; PAGES / 64]>);

impl PageSet {
    pub fn insert(&mut self, piece: usize, page: usize) {
        self.0.entry(piece).or_default()[page / 64] |= 1 << (page % 64);
    }

    pub fn insert_piece(&mut self, piece: usize) {
        self.0.insert(piece, [u64::MAX; PAGES / 64]);
    }

    pub fn contains(&self, piece: usize, page: usize) -> bool {
        self.0.get(&piece).is_some_and(|bits| bits[page / 64] >> (page % 64) & 1 != 0)
    }

    /// Each piece with its pages in order.
    pub fn pieces(&self) -> impl Iterator<Item = (usize, Vec<usize>)> {
        self.0.iter().map(|(&piece, bits)| (piece, pages_of(bits).collect()))
    }

    /// The number of the pages.
    pub fn count(&self) -> usize {
        self.0.values().map(count).sum()
    }

    /// The pages that are in both sets.
    fn both(&self, other: &Self) -> Self {
        let both = self.0.iter().filter_map(|(piece, bits)| {
            let others = other.0.get(piece)?;
            let bits = core::array::from_fn(|word| bits[word] & others[word]);
            (count(&bits) > 0).then_some((*piece, bits))
        });
        Self(both.collect())
    }

    /// The first pieces, with at most `most` pages.
    fn up_to(self, most: usize) -> Self {
        let mut pages = 0;
        let fits = |(_, bits): &(usize, [u64; PAGES / 64])| {
            pages += count(bits);
            pages <= most
        };
        Self(self.0.into_iter().take_while(fits).collect())
    }
}

fn count(bits: &[u64; PAGES / 64]) -> usize {
    bits.iter().map(|word| word.count_ones() as usize).sum()
}

fn pages_of(bits: &[u64; PAGES / 64]) -> impl Iterator<Item = usize> {
    (0..PAGES).filter(|page| bits[page / 64] >> (page % 64) & 1 != 0)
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
}

impl StartPages {
    /// CranOS looks at a container this long after its start.
    pub const LOOK_NS: u64 = 30_000_000_000;
    /// A quarter of the memory of a guest with 4 GiB. A copy of it takes less than a quarter of a second.
    pub const MOST: usize = 1 << 18;

    /// One more container changed these pages. A page counts when the last two containers changed it, so the
    /// memory of one large program does not go to all later containers.
    pub fn learn(&mut self, changed: PageSet) {
        let known = self.last.as_ref().map_or_else(|| changed.clone(), |last| last.both(&changed));
        self.known = Arc::new(known.up_to(Self::MOST));
        self.last = Some(changed);
    }

    pub fn known(&self) -> Arc<PageSet> {
        self.known.clone()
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
    /// The private pages of the pieces that the container shares in part.
    private: PageSet,
    /// The pieces that are private as a whole.
    whole: Vec<usize>,
    /// Places of 4 KiB that no page uses.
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
        let private = |&page: &usize| self.is_private(piece, page);
        if private(&page) {
            return Step::Nothing;
        }
        let group = page - page % Self::GROUP;
        let first = (group..page).rev().find(private).map_or(group, |page| page + 1);
        let before = (0..first).rev().take(Self::LONGEST).take_while(private).count();
        let end = (first + before).max(group + Self::GROUP).min(PAGES);
        let end = (page..end).find(private).unwrap_or(end);
        let count = self.private.0.get(&piece).map_or(0, count);
        if count + (end - first) > Self::MANY { Step::Join } else { Step::Copy(first..end) }
    }

    /// Makes sure that `count` places are free. It takes at most one piece of memory. `false`: there is none,
    /// and nothing changed.
    pub fn reserve(&mut self, count: usize, alloc_piece: impl FnOnce() -> Option<u64>) -> bool {
        debug_assert!(count <= PAGES);
        if self.free.len() < count {
            let Some(piece) = alloc_piece() else { return false };
            self.free.extend((0..PAGES as u64).rev().map(|page| piece + page * PAGE_4K));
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
        let Some(bits) = self.private.0.remove(&piece) else { return };
        self.free.extend(pages_of(&bits).filter_map(place_of));
    }
}
