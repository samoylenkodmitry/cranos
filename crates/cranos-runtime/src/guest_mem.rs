//! Lock-free guest physical RAM translation supporting both contiguous (IOMMU) and sparse
//! non-contiguous 2 MiB physical frame backing.
//!
//! - Contiguous mode (`linear_base != 0`): O(1) offset arithmetic matching `GuestRamLayout`.
//! - Sparse mode (`linear_base == 0`): O(1) atomic lookup in a flat 2 MiB chunk table so
//!   demand-paged VMs claim physical 2 MiB frames only as touched and return reclaimed frames
//!   live via `virtio-balloon` while handling host reads/writes that straddle 2 MiB boundaries.
//! - A container shares each piece with its stored guest until the first write. The table refuses a write into a shared
//!   piece. Else the data of one container would lie in the memory of all later ones.
//! - A container of a stored guest can have a piece with pages in different places, see
//!   [`crate::page_copies`]. Then the entry of the piece names a list with the place of each page.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

use crate::guest_memory::GuestRamLayout;
use crate::npt_plan::{PAGE_2M, PAGE_4K};
use crate::page_copies::PAGES;

// The entry of a piece whose pages lie in different places. No piece of 2 MiB begins at this address.
const IN_PAGES: u64 = 1;
// This bit beside the address of a piece says that the piece still belongs to the stored guest.
const SHARED: u64 = 2;

type PageList = [AtomicU64; PAGES];

/// Lock-free translation table from guest physical addresses (`GPA`) to host physical addresses (`HPA`).
pub struct GuestMemTable {
    layout: GuestRamLayout,
    linear_base: u64,
    frames: Box<[AtomicU64]>,
    // The list of a piece stays until the end of the table, because a reader takes no lock.
    lists: Box<[AtomicPtr<PageList>]>,
}

impl Drop for GuestMemTable {
    fn drop(&mut self) {
        for list in self
            .lists
            .iter_mut()
            .map(|list| *list.get_mut())
            .filter(|list| !list.is_null())
        {
            drop(unsafe { Box::from_raw(list) });
        }
    }
}

impl GuestMemTable {
    /// Creates a linear contiguous mapping over `[base_hpa, base_hpa + size_bytes)`.
    pub fn linear(base_hpa: u64, size_bytes: usize) -> Self {
        Self {
            layout: GuestRamLayout::new(size_bytes),
            linear_base: base_hpa,
            frames: Vec::new().into_boxed_slice(),
            lists: Vec::new().into_boxed_slice(),
        }
    }

    /// Creates an initially empty sparse 2 MiB frame table covering `size_bytes` of guest RAM.
    pub fn sparse(size_bytes: usize) -> Self {
        let layout = GuestRamLayout::new(size_bytes);
        let chunks = (layout.total_bytes() / PAGE_2M) as usize;
        let mut vec = Vec::with_capacity(chunks);
        let mut lists = Vec::with_capacity(chunks);
        for _ in 0..chunks {
            vec.push(AtomicU64::new(0));
            lists.push(AtomicPtr::new(core::ptr::null_mut()));
        }
        Self {
            layout,
            linear_base: 0,
            frames: vec.into_boxed_slice(),
            lists: lists.into_boxed_slice(),
        }
    }

    #[inline]
    pub const fn layout(&self) -> GuestRamLayout {
        self.layout
    }

    #[inline]
    pub const fn ram_bytes(&self) -> usize {
        self.layout.total_bytes() as usize
    }

    #[inline]
    pub const fn is_sparse(&self) -> bool {
        self.linear_base == 0
    }

    #[inline]
    pub const fn linear_base(&self) -> Option<u64> {
        if self.linear_base != 0 {
            Some(self.linear_base)
        } else {
            None
        }
    }

    #[inline]
    pub fn chunk_count(&self) -> usize {
        (self.layout.total_bytes() / PAGE_2M) as usize
    }

    /// Records the backing 2 MiB host physical address for `chunk_idx` in sparse mode.
    #[inline]
    pub fn set_chunk_hpa(&self, chunk_idx: usize, hpa: u64) {
        if let Some(slot) = self.frames.get(chunk_idx) {
            slot.store(hpa, Ordering::Release);
        }
    }

    /// Records a piece of the stored guest. The container only reads it. [`Self::set_chunk_hpa`] with the copy of the
    /// container ends this.
    #[inline]
    pub fn set_shared_chunk_hpa(&self, chunk_idx: usize, hpa: u64) {
        self.set_chunk_hpa(chunk_idx, hpa | SHARED);
    }

    /// Clears and returns the backing 2 MiB host physical address for `chunk_idx` in sparse mode.
    #[inline]
    pub fn clear_chunk_hpa(&self, chunk_idx: usize) -> u64 {
        let old = self
            .frames
            .get(chunk_idx)
            .map_or(0, |slot| slot.swap(0, Ordering::AcqRel));
        if old == IN_PAGES { 0 } else { old & !SHARED }
    }

    /// Gives each page of the piece a place of its own, populated directly from `hpas`.
    pub fn split_chunk_with_pages(&self, chunk_idx: usize, hpas: &[u64; PAGES]) -> bool {
        let Some(list) = self.lists.get(chunk_idx) else {
            return false;
        };
        let old = list.load(Ordering::Acquire);
        if old.is_null() {
            let new: Box<PageList> =
                Box::new(core::array::from_fn(|page| AtomicU64::new(hpas[page])));
            list.store(Box::into_raw(new), Ordering::Release);
        } else {
            for (page, slot) in unsafe { &*old }.iter().enumerate() {
                slot.store(hpas[page], Ordering::Release);
            }
        }
        self.set_chunk_hpa(chunk_idx, IN_PAGES);
        true
    }

    /// Gives each page of the piece a place of its own. At first these are the places of today.
    pub fn split_chunk(&self, chunk_idx: usize) -> bool {
        let (Some(base), Some(list)) = (self.chunk_hpa(chunk_idx), self.lists.get(chunk_idx))
        else {
            return false;
        };
        let place = |page: usize| base + page as u64 * PAGE_4K;
        let old = list.load(Ordering::Acquire);
        if old.is_null() {
            let new: Box<PageList> =
                Box::new(core::array::from_fn(|page| AtomicU64::new(place(page))));
            list.store(Box::into_raw(new), Ordering::Release);
        } else {
            for (page, slot) in unsafe { &*old }.iter().enumerate() {
                slot.store(place(page), Ordering::Release);
            }
        }
        self.set_chunk_hpa(chunk_idx, IN_PAGES);
        true
    }

    fn list(&self, chunk_idx: usize) -> Option<&PageList> {
        let list = self.lists.get(chunk_idx)?.load(Ordering::Acquire);
        // A list stays until the end of `self`.
        unsafe { list.as_ref() }
    }

    /// `true` when the pages of the piece can lie in different places.
    pub fn is_split(&self, chunk_idx: usize) -> bool {
        self.frames
            .get(chunk_idx)
            .is_some_and(|slot| slot.load(Ordering::Acquire) == IN_PAGES)
    }

    /// Moves one page of a split piece.
    pub fn set_page_hpa(&self, chunk_idx: usize, page: usize, hpa: u64) {
        if let Some(slot) = self.list(chunk_idx).and_then(|list| list.get(page)) {
            slot.store(hpa, Ordering::Release);
        }
    }

    /// The place of one page, in a split piece or in a whole one.
    pub fn page_hpa(&self, chunk_idx: usize, page: usize) -> Option<u64> {
        if self.is_split(chunk_idx) {
            return Some(self.list(chunk_idx)?.get(page)?.load(Ordering::Acquire));
        }
        self.chunk_hpa(chunk_idx)?
            .checked_add(page as u64 * PAGE_4K)
    }

    /// Returns the host physical base of 2 MiB chunk `chunk_idx` if backed. A split piece has no such base.
    #[inline]
    pub fn chunk_hpa(&self, chunk_idx: usize) -> Option<u64> {
        if chunk_idx >= self.chunk_count() {
            return None;
        }
        if self.linear_base != 0 {
            return self.linear_base.checked_add((chunk_idx as u64) * PAGE_2M);
        }
        let hpa = self.frames.get(chunk_idx)?.load(Ordering::Acquire) & !SHARED;
        (hpa != 0 && hpa != IN_PAGES).then_some(hpa)
    }

    /// Translates the contiguous prefix of `[gpa, gpa + len)` within a single backing frame.
    /// Returns `Some((host_pa, avail_bytes))` where `1 <= avail_bytes <= len`, or `None` if
    /// `[gpa, gpa + len)` is outside guest RAM or the first chunk is not currently backed.
    #[inline]
    pub fn translate_chunk(&self, gpa: u64, len: usize) -> Option<(u64, usize)> {
        self.translate(gpa, len, true)
    }

    /// The place for a write, see [`Self::translate_chunk`]. `None` also stands for a shared piece. In a piece with
    /// places for single pages the owner of the table looks at each page before the write.
    #[inline]
    pub fn translate_for_write(&self, gpa: u64, len: usize) -> Option<(u64, usize)> {
        self.translate(gpa, len, false)
    }

    #[inline]
    fn translate(&self, gpa: u64, len: usize, only_reads: bool) -> Option<(u64, usize)> {
        if len == 0 {
            return None;
        }
        let off = self.layout.gpa_to_offset(gpa, len)?;
        if self.linear_base != 0 {
            return Some((self.linear_base.checked_add(off as u64)?, len));
        }
        let chunk_idx = off >> 21;
        let in_chunk = off & ((PAGE_2M as usize) - 1);
        let entry = self.frames.get(chunk_idx)?.load(Ordering::Acquire);
        let chunk_hpa = entry & !SHARED;
        if chunk_hpa == 0 || !only_reads && entry != chunk_hpa {
            return None;
        }
        if chunk_hpa == IN_PAGES {
            let in_page = in_chunk & ((PAGE_4K as usize) - 1);
            let place = self.list(chunk_idx)?[in_chunk >> 12].load(Ordering::Acquire);
            return Some((
                place.checked_add(in_page as u64)?,
                ((PAGE_4K as usize) - in_page).min(len),
            ));
        }
        let avail = ((PAGE_2M as usize) - in_chunk).min(len);
        Some((chunk_hpa.checked_add(in_chunk as u64)?, avail))
    }

    /// Visits each contiguous host physical byte span `(host_pa, span_len)` backing
    /// `[gpa, gpa + len)` in guest order, coalescing contiguous 4 KiB pages within split chunks.
    ///
    /// Returns `false` if `[gpa, gpa + len)` is out of bounds, hits an unbacked 2 MiB chunk,
    /// or `f` returns `false`.
    pub fn visit_translated(
        &self,
        gpa: u64,
        len: usize,
        f: impl FnMut(u64, usize) -> bool,
    ) -> bool {
        self.visit(gpa, len, true, f)
    }

    /// The places for a write, see [`Self::visit_translated`] and [`Self::translate_for_write`]. The places before a
    /// shared piece are visited.
    pub fn visit_for_write(&self, gpa: u64, len: usize, f: impl FnMut(u64, usize) -> bool) -> bool {
        self.visit(gpa, len, false, f)
    }

    fn visit(
        &self,
        gpa: u64,
        len: usize,
        only_reads: bool,
        mut f: impl FnMut(u64, usize) -> bool,
    ) -> bool {
        if len == 0 {
            return true;
        }
        let Some(mut off) = self.layout.gpa_to_offset(gpa, len) else {
            return false;
        };
        if self.linear_base != 0 {
            let Some(hpa) = self.linear_base.checked_add(off as u64) else {
                return false;
            };
            return f(hpa, len);
        }
        let mut rem = len;
        while rem > 0 {
            let chunk_idx = off >> 21;
            let in_chunk = off & ((PAGE_2M as usize) - 1);
            let chunk_rem = ((PAGE_2M as usize) - in_chunk).min(rem);
            let Some(slot) = self.frames.get(chunk_idx) else {
                return false;
            };
            let entry = slot.load(Ordering::Acquire);
            let chunk_hpa = entry & !SHARED;
            if chunk_hpa == 0 || !only_reads && entry != chunk_hpa {
                return false;
            }
            if chunk_hpa == IN_PAGES {
                let Some(list) = self.list(chunk_idx) else {
                    return false;
                };
                let mut pos_in_chunk = in_chunk;
                let end_in_chunk = in_chunk + chunk_rem;
                let mut run_hpa = 0u64;
                let mut run_len = 0usize;
                while pos_in_chunk < end_in_chunk {
                    let page_idx = pos_in_chunk >> 12;
                    let in_page = pos_in_chunk & ((PAGE_4K as usize) - 1);
                    let take = ((PAGE_4K as usize) - in_page).min(end_in_chunk - pos_in_chunk);
                    let page_base = list[page_idx].load(Ordering::Acquire);
                    let Some(page_hpa) = page_base.checked_add(in_page as u64) else {
                        return false;
                    };
                    if run_len == 0 {
                        run_hpa = page_hpa;
                        run_len = take;
                    } else if run_hpa.checked_add(run_len as u64) == Some(page_hpa) {
                        run_len += take;
                    } else {
                        if !f(run_hpa, run_len) {
                            return false;
                        }
                        run_hpa = page_hpa;
                        run_len = take;
                    }
                    pos_in_chunk += take;
                }
                if run_len > 0 && !f(run_hpa, run_len) {
                    return false;
                }
            } else {
                let Some(hpa) = chunk_hpa.checked_add(in_chunk as u64) else {
                    return false;
                };
                if !f(hpa, chunk_rem) {
                    return false;
                }
            }
            off += chunk_rem;
            rem -= chunk_rem;
        }
        true
    }

    /// Appends all contiguous host physical byte spans backing `[gpa, gpa + len)` into `out`,
    /// reusing `out`'s capacity. Clears `out` and returns `false` on any translation error.
    pub fn translate_all_into(&self, gpa: u64, len: usize, out: &mut Vec<(u64, usize)>) -> bool {
        out.clear();
        let ok = self.visit_translated(gpa, len, |hpa, span| {
            out.push((hpa, span));
            true
        });
        if !ok {
            out.clear();
        }
        ok
    }

    /// Returns `true` when every 2 MiB guest RAM chunk overlapping `[gpa, gpa + len)` is backed.
    #[inline]
    pub fn is_range_backed(&self, gpa: u64, len: usize) -> bool {
        if len == 0 {
            return true;
        }
        let Some(off) = self.layout.gpa_to_offset(gpa, len) else {
            return false;
        };
        if self.linear_base != 0 {
            return true;
        }
        let first = off >> 21;
        let last = (off + len - 1) >> 21;
        let Some(slice) = self.frames.get(first..=last) else {
            return false;
        };
        slice.iter().all(|slot| slot.load(Ordering::Acquire) != 0)
    }

    /// Copies `dst.len()` bytes out of guest physical memory starting at `gpa`, spanning 2 MiB
    /// chunk boundaries transparently. Returns `false` if any byte is unmapped or out of bounds.
    ///
    /// # Safety
    /// All backed host physical addresses in `self` must be valid identity-mapped RAM.
    pub unsafe fn read_bytes(&self, gpa: u64, dst: &mut [u8]) -> bool {
        let mut pos = 0usize;
        self.visit_translated(gpa, dst.len(), |hpa, avail| {
            unsafe {
                core::ptr::copy_nonoverlapping(hpa as *const u8, dst.as_mut_ptr().add(pos), avail);
            }
            pos += avail;
            true
        })
    }

    /// Copies `src` into guest physical memory starting at `gpa`, spanning 2 MiB chunk
    /// boundaries transparently. Returns `false` if any byte is unmapped or out of bounds.
    ///
    /// # Safety
    /// All backed host physical addresses in `self` must be valid identity-mapped writable RAM.
    pub unsafe fn write_bytes(&self, gpa: u64, src: &[u8]) -> bool {
        let mut pos = 0usize;
        self.visit_for_write(gpa, src.len(), |hpa, avail| {
            unsafe {
                core::ptr::copy_nonoverlapping(src.as_ptr().add(pos), hpa as *mut u8, avail);
            }
            pos += avail;
            true
        })
    }

    /// Zeroes `len` bytes of guest physical memory starting at `gpa`, spanning 2 MiB boundaries.
    ///
    /// # Safety
    /// All backed host physical addresses in `self` must be valid identity-mapped writable RAM.
    pub unsafe fn zero_range(&self, gpa: u64, len: usize) -> bool {
        self.visit_for_write(gpa, len, |hpa, avail| {
            unsafe {
                core::ptr::write_bytes(hpa as *mut u8, 0, avail);
            }
            true
        })
    }

    /// Invokes `f` on each contiguous host byte slice backing `[gpa, gpa + len)` in order.
    ///
    /// # Safety
    /// All backed host physical addresses in `self` must be valid identity-mapped RAM.
    pub unsafe fn visit_chunks(
        &self,
        gpa: u64,
        len: usize,
        f: impl FnMut(u64, usize) -> bool,
    ) -> bool {
        self.visit_translated(gpa, len, f)
    }

    /// Reads one volatile byte at `gpa`.
    ///
    /// # Safety
    /// All backed host physical addresses in `self` must be valid identity-mapped RAM.
    #[inline]
    pub unsafe fn read_u8(&self, gpa: u64) -> Option<u8> {
        let (hpa, _) = self.translate_chunk(gpa, 1)?;
        Some(unsafe { core::ptr::read_volatile(hpa as *const u8) })
    }

    /// Reads one little-endian `u16` at `gpa`, spanning chunk boundaries if needed.
    ///
    /// # Safety
    /// All backed host physical addresses in `self` must be valid identity-mapped RAM.
    #[inline]
    pub unsafe fn read_u16(&self, gpa: u64) -> Option<u16> {
        let (hpa, avail) = self.translate_chunk(gpa, 2)?;
        if avail >= 2 {
            return Some(unsafe { core::ptr::read_unaligned(hpa as *const u16) });
        }
        let mut buf = [0u8; 2];
        unsafe { self.read_bytes(gpa, &mut buf) }.then(|| u16::from_le_bytes(buf))
    }

    /// Reads one little-endian `u32` at `gpa`, spanning chunk boundaries if needed.
    ///
    /// # Safety
    /// All backed host physical addresses in `self` must be valid identity-mapped RAM.
    #[inline]
    pub unsafe fn read_u32(&self, gpa: u64) -> Option<u32> {
        let (hpa, avail) = self.translate_chunk(gpa, 4)?;
        if avail >= 4 {
            return Some(unsafe { core::ptr::read_unaligned(hpa as *const u32) });
        }
        let mut buf = [0u8; 4];
        unsafe { self.read_bytes(gpa, &mut buf) }.then(|| u32::from_le_bytes(buf))
    }

    /// Reads one little-endian `u64` at `gpa`, spanning chunk boundaries if needed.
    ///
    /// # Safety
    /// All backed host physical addresses in `self` must be valid identity-mapped RAM.
    #[inline]
    pub unsafe fn read_u64(&self, gpa: u64) -> Option<u64> {
        let (hpa, avail) = self.translate_chunk(gpa, 8)?;
        if avail >= 8 {
            return Some(unsafe { core::ptr::read_unaligned(hpa as *const u64) });
        }
        let mut buf = [0u8; 8];
        unsafe { self.read_bytes(gpa, &mut buf) }.then(|| u64::from_le_bytes(buf))
    }

    /// Writes one volatile byte at `gpa`.
    ///
    /// # Safety
    /// All backed host physical addresses in `self` must be valid identity-mapped writable RAM.
    #[inline]
    pub unsafe fn write_u8(&self, gpa: u64, val: u8) -> bool {
        let Some((hpa, _)) = self.translate_for_write(gpa, 1) else {
            return false;
        };
        unsafe { core::ptr::write_volatile(hpa as *mut u8, val) };
        true
    }

    /// Writes one little-endian `u16` at `gpa`, spanning chunk boundaries if needed.
    ///
    /// # Safety
    /// All backed host physical addresses in `self` must be valid identity-mapped writable RAM.
    #[inline]
    pub unsafe fn write_u16(&self, gpa: u64, val: u16) -> bool {
        let Some((hpa, avail)) = self.translate_for_write(gpa, 2) else {
            return false;
        };
        if avail >= 2 {
            unsafe { core::ptr::write_unaligned(hpa as *mut u16, val) };
            return true;
        }
        unsafe { self.write_bytes(gpa, &val.to_le_bytes()) }
    }

    /// Writes one little-endian `u32` at `gpa`, spanning chunk boundaries if needed.
    ///
    /// # Safety
    /// All backed host physical addresses in `self` must be valid identity-mapped writable RAM.
    #[inline]
    pub unsafe fn write_u32(&self, gpa: u64, val: u32) -> bool {
        let Some((hpa, avail)) = self.translate_for_write(gpa, 4) else {
            return false;
        };
        if avail >= 4 {
            unsafe { core::ptr::write_unaligned(hpa as *mut u32, val) };
            return true;
        }
        unsafe { self.write_bytes(gpa, &val.to_le_bytes()) }
    }

    /// Writes one little-endian `u64` at `gpa`, spanning chunk boundaries if needed.
    ///
    /// # Safety
    /// All backed host physical addresses in `self` must be valid identity-mapped writable RAM.
    #[inline]
    pub unsafe fn write_u64(&self, gpa: u64, val: u64) -> bool {
        let Some((hpa, avail)) = self.translate_for_write(gpa, 8) else {
            return false;
        };
        if avail >= 8 {
            unsafe { core::ptr::write_unaligned(hpa as *mut u64, val) };
            return true;
        }
        unsafe { self.write_bytes(gpa, &val.to_le_bytes()) }
    }
}
