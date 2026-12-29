use alloc::alloc::{alloc_zeroed, dealloc};
use core::alloc::Layout;
use core::arch::asm;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use cranos_runtime::process::BASE;

static ALLOCATED: AtomicUsize = AtomicUsize::new(0);
static CORE_SERVICE_ALLOCATED: AtomicUsize = AtomicUsize::new(0);
static PAGE_ALLOCS: AtomicU64 = AtomicU64::new(0);

pub fn allocated() -> usize {
    ALLOCATED.load(Ordering::Relaxed)
}

pub fn core_service_allocated() -> usize {
    CORE_SERVICE_ALLOCATED.load(Ordering::Relaxed)
}

pub fn page_alloc_count() -> u64 {
    PAGE_ALLOCS.load(Ordering::Relaxed)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PagePool {
    User,
    CoreService,
}

pub(crate) const PAGE: usize = 4096;
pub(super) const STACK: u64 = BASE + (66 << 20);
pub(super) const STACK_LEN: usize = 2 << 20;
pub(super) const EXCHANGE: u64 = BASE + (70 << 20);
pub(super) const EXIT: u64 = BASE + PAGE as u64;
pub(super) const USER: u64 = 4;
pub(crate) const WRITE: u64 = 2;
pub(super) const PRESENT: u64 = 1;
pub(crate) const NX: u64 = 1 << 63;
pub(super) const TABLE: u64 = PRESENT | USER | WRITE;
pub(super) const MASK: u64 = 0x000f_ffff_ffff_f000;

pub(super) struct Pages {
    pub(super) address: usize,
    pub(super) len: usize,
    pool: PagePool,
}

impl Pages {
    pub(super) fn new_in(bytes: usize, pool: PagePool) -> Result<Self, String> {
        let len = bytes.next_multiple_of(PAGE);
        let layout = Layout::from_size_align(len, PAGE).map_err(|_| "invalid page count")?;
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err("insufficient process memory".into());
        }
        match pool {
            PagePool::User => {
                ALLOCATED.fetch_add(len, Ordering::Relaxed);
                PAGE_ALLOCS.fetch_add(1, Ordering::Relaxed);
            }
            PagePool::CoreService => {
                CORE_SERVICE_ALLOCATED.fetch_add(len, Ordering::Relaxed);
            }
        }
        Ok(Self {
            address: ptr as usize,
            len,
            pool,
        })
    }

    pub(super) fn bytes(&mut self) -> &mut [u8] {
        // The allocator returns page-aligned identity-mapped kernel memory.
        // A user entry never runs while a slice into these pages is live.
        unsafe { core::slice::from_raw_parts_mut(self.address as *mut u8, self.len) }
    }

    pub(super) fn bytes_ref(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.address as *const u8, self.len) }
    }

    pub(super) fn page(&mut self) -> &mut [u64; 512] {
        debug_assert_eq!(self.len, PAGE);
        unsafe { &mut *(self.address as *mut [u64; 512]) }
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        unsafe {
            let layout = Layout::from_size_align_unchecked(self.len, PAGE);
            dealloc(self.address as *mut u8, layout);
        }
        match self.pool {
            PagePool::User => {
                ALLOCATED.fetch_sub(self.len, Ordering::Relaxed);
            }
            PagePool::CoreService => {
                CORE_SERVICE_ALLOCATED.fetch_sub(self.len, Ordering::Relaxed);
            }
        }
    }
}

pub(crate) fn current_root() -> u64 {
    let root: u64;
    unsafe {
        asm!("mov {}, cr3", out(reg) root, options(nostack, preserves_flags));
    }
    root
}
