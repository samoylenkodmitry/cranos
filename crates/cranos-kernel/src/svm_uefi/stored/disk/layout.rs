use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::kernel_submod_snap_mmio_blk_hotpath::compute_processor_fingerprint;
use cranos_runtime::packed_chunk::CHUNK;
use cranos_runtime::virtual_nvme::COW_PAGE_BYTES;

use super::super::StoredGuest;
use crate::mem;
use crate::vm_snapshot_store::pack::Memory;
use crate::vm_snapshot_store::system::Missing;

pub(super) const PAGES: usize = CHUNK / COW_PAGE_BYTES;
pub(super) const FULL: Missing = Missing::NotNow("the memory is full");
pub(super) const WRONG: Missing = Missing::Useless("its record does not fit its memory");

pub(super) fn processor() -> [u8; 32] {
    const LEAVES: [u32; 11] = [
        0,
        1,
        7,
        0xD,
        0x8000_0001,
        0x8000_0002,
        0x8000_0003,
        0x8000_0004,
        0x8000_0008,
        0x8000_000A,
        0x8000_0021,
    ];
    let mut words = [[0u32; 4]; 11];
    for (dst, &leaf) in words.iter_mut().zip(&LEAVES) {
        let (a, mut b, mut c, d) = crate::ring0::cpuid_read(leaf, 0);
        match leaf {
            // The number of the processor that asks, and what CranOS has switched on.
            1 => (b, c) = (0, c & !(1 << 27)),
            0xD => b = 0,
            _ => {}
        }
        *dst = [a, b, c, d];
    }
    compute_processor_fingerprint(&words)
}

pub(super) struct Parts {
    copy: Arc<StoredGuest>,
    pages: Vec<(usize, u32)>,
}

impl Parts {
    pub(super) fn new(copy: Arc<StoredGuest>) -> Self {
        let mut pages = Vec::new();
        let mut scratch = Vec::new();
        for (disk, layer) in copy.disks.iter().enumerate() {
            layer.places_into(&mut scratch);
            pages.reserve(scratch.len());
            for &place in &scratch {
                pages.push((disk, place));
            }
        }
        Self { copy, pages }
    }

    #[inline]
    fn frame_count(&self) -> usize {
        self.copy.ram.len() + self.copy.picture.len()
    }

    #[inline]
    fn frame_at(&self, number: usize) -> Option<u64> {
        let ram_len = self.copy.ram.len();
        if number < ram_len {
            Some(self.copy.ram[number].1)
        } else {
            self.copy
                .picture
                .get(number - ram_len)
                .map(|&(_, frame)| frame)
        }
    }
}

impl Memory for Parts {
    fn chunks(&self) -> usize {
        self.frame_count() + self.pages.len().div_ceil(PAGES)
    }

    fn chunk(&self, number: usize) -> Option<&[u8]> {
        // SAFETY: the copy keeps the frame, and nobody writes into it.
        self.frame_at(number)
            .map(|frame| unsafe { core::slice::from_raw_parts(frame as *const u8, CHUNK) })
    }

    fn collect(&self, number: usize) -> Vec<u8> {
        let mut all = Vec::with_capacity(CHUNK);
        let start = (number - self.frame_count()) * PAGES;
        let end = (start + PAGES).min(self.pages.len());
        for &(disk, place) in &self.pages[start..end] {
            all.extend_from_slice(self.copy.disks[disk].page_at(place));
        }
        all.resize(CHUNK, 0);
        all
    }
}

pub(super) struct Frames(pub(super) SparseVmId);

impl Drop for Frames {
    fn drop(&mut self) {
        mem::release_all_sparse_guest_frames(self.0);
    }
}
