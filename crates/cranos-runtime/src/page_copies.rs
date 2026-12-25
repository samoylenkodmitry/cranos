//! Which pages of a stored guest a container copied for itself (#415 point 123).
//!
//! The memory of a stored guest has pieces of 2 MiB. A container writes to a few pages of almost each piece,
//! so a copy of the whole piece takes ten times the memory that changes. With this table a container copies
//! small groups of pages. A piece with many changed pages becomes one private piece again, because the
//! processor finds an address in it with fewer steps.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::ops::Range;

use crate::npt_plan::{PAGE_2M, PAGE_4K};

/// The pages of one piece.
pub const PAGES: usize = (PAGE_2M / PAGE_4K) as usize;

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
    /// The private pages of each piece that the container shares in part, one bit for each page.
    private: BTreeMap<usize, [u64; PAGES / 64]>,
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
        self.private.get(&piece).is_some_and(|bits| bits[page / 64] >> (page % 64) & 1 != 0)
    }

    fn count(&self, piece: usize) -> usize {
        self.private.get(&piece).map_or(0, |bits| bits.iter().map(|word| word.count_ones() as usize).sum())
    }

    /// What a write to `page` of `piece` needs first.
    pub fn step(&self, piece: usize, page: usize) -> Step {
        if self.is_private(piece, page) {
            return Step::Nothing;
        }
        let first = page - page % Self::GROUP;
        let before = (0..first).rev().take(Self::LONGEST).take_while(|&page| self.is_private(piece, page)).count();
        let end = (first + before.max(Self::GROUP)).min(PAGES);
        let end = (first..end).find(|&page| self.is_private(piece, page)).unwrap_or(end);
        if self.count(piece) + (end - first) > Self::MANY { Step::Join } else { Step::Copy(first..end) }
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
        self.private.entry(piece).or_default()[page / 64] |= 1 << (page % 64);
        Some(place)
    }

    /// The whole piece is private now. `place_of` names the old place of each page of this piece.
    pub fn joined(&mut self, piece: usize, place_of: impl Fn(usize) -> Option<u64>) {
        let Some(bits) = self.private.remove(&piece) else { return };
        let old = (0..PAGES).filter(|page| bits[page / 64] >> (page % 64) & 1 != 0).filter_map(place_of);
        self.free.extend(old);
    }
}
