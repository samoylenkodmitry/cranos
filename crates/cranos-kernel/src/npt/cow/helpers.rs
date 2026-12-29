use alloc::boxed::Box;
use alloc::string::String;
use core::sync::atomic::{AtomicU64, Ordering, fence};

use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::npt_plan::PAGE_4K;
use cranos_runtime::page_change;
use cranos_runtime::page_copies::PAGES;

use super::super::bitmap::DemandRamBitmap;
use super::super::construct::NptShootdown;
use super::super::pages::{
    NPT_ADDR_MASK, NPT_PRESENT, NPT_PS_HUGE, NPT_TABLE_FLAGS, NPT_USER, NPT_WRITABLE, NptPage,
    alloc_page_filled,
};

pub(super) struct CommitGuard<'a>(Option<&'a dyn NptShootdown>);

impl<'a> CommitGuard<'a> {
    pub(super) fn enter(shootdown: Option<&'a dyn NptShootdown>) -> Self {
        if let Some(shootdown) = shootdown {
            shootdown.begin_commit();
        }
        Self(shootdown)
    }
}

impl Drop for CommitGuard<'_> {
    fn drop(&mut self) {
        if let Some(shootdown) = self.0 {
            shootdown.end_commit();
        }
    }
}

#[inline]
fn split_pde_4k_flags(pde: u64) -> u64 {
    let mut flags_4k = pde & (NPT_PRESENT | NPT_WRITABLE | NPT_USER | (1 << 3) | (1 << 4));
    if (pde & (1 << 12)) != 0 {
        flags_4k |= 1 << 7;
    }
    flags_4k
}

pub(super) fn build_split_ro_pt(pde: u64) -> Result<Box<NptPage>, String> {
    let base_hpa = pde & 0x000F_FFFF_FFE0_0000;
    let flags_4k = split_pde_4k_flags(pde);
    alloc_page_filled(|slot| (base_hpa + (slot as u64) * PAGE_4K) | flags_4k)
}

pub(super) fn iter_bitset_pages(
    bits: [u64; PAGES / 64],
    invert: bool,
) -> impl Iterator<Item = usize> {
    bits.into_iter().enumerate().flat_map(move |(wi, word)| {
        let mut w = if invert { !word } else { word };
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

pub(super) fn publish_cow_pde(
    entry: &mut u64,
    mem_table: &GuestMemTable,
    cow_shared: Option<&DemandRamBitmap>,
    chunk_idx: usize,
    dst_hpa: u64,
    mut flush_tlb: impl FnMut(),
) -> Option<u64> {
    let rw_entry = (dst_hpa & NPT_ADDR_MASK) | NPT_TABLE_FLAGS | NPT_PS_HUGE;
    // SAFETY: the entry stays where it is during the call. The processors of the guest read it.
    let old = page_change::replace(unsafe { AtomicU64::from_ptr(entry) }, rw_entry, || {
        flush_tlb();
        mem_table.set_chunk_hpa(chunk_idx, dst_hpa);
    });
    // Publish copied bytes, GuestMemTable HPA, and writable leaf before clearing CoW bit.
    fence(Ordering::SeqCst);
    if let Some(cbm) = cow_shared {
        cbm.clear_chunk_mapped(chunk_idx);
    }
    fence(Ordering::SeqCst);
    ((old & NPT_PRESENT) != 0 && (old & NPT_PS_HUGE) == 0).then_some(old & NPT_ADDR_MASK)
}
