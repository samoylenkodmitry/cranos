use alloc::alloc::{Layout, alloc_zeroed, dealloc};
use alloc::string::String;
use alloc::sync::Arc;
use core::ptr::null_mut;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::kernel_driver_build_intents_hotpath::format_dma_alloc_err;

pub(super) struct PinnedPages {
    pub(super) ptr: *mut u8,
    pub(super) layout: Layout,
    pub(super) bytes: usize,
    pub(super) quarantined: Arc<AtomicBool>,
}

unsafe impl Send for PinnedPages {}

impl PinnedPages {
    pub(super) fn alloc_zeroed_pages(bytes: usize) -> Result<Self, String> {
        let layout =
            Layout::from_size_align(bytes, 4096).map_err(|_| format_dma_alloc_err(true, bytes))?;
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(format_dma_alloc_err(false, bytes));
        }
        Ok(Self {
            ptr,
            layout,
            bytes,
            quarantined: Arc::new(AtomicBool::new(false)),
        })
    }

    pub(super) fn phys_addr(&self) -> u64 {
        self.ptr as u64
    }

    pub(super) fn quarantine_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.quarantined)
    }

    pub(super) fn is_quarantined(&self) -> bool {
        self.quarantined.load(Ordering::Acquire)
    }

    pub(super) fn release_reusable(mut self) {
        if !self.ptr.is_null() && !self.is_quarantined() {
            unsafe { dealloc(self.ptr, self.layout) };
            self.ptr = null_mut();
        }
    }

    pub(super) fn quarantine_forever(mut self) {
        // Deliberately do NOT deallocate: physical pages stay pinned so a faulting/undrained
        // PCI device can never corrupt reused kernel memory.
        self.quarantined.store(true, Ordering::Release);
        self.ptr = null_mut();
    }
}

impl Drop for PinnedPages {
    fn drop(&mut self) {
        if !self.ptr.is_null() && !self.is_quarantined() {
            unsafe { dealloc(self.ptr, self.layout) };
            self.ptr = null_mut();
        }
    }
}
