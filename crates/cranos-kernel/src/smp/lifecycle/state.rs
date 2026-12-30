use core::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use crate::sync::SpinMutex;
use cranos_runtime::kernel_core_npt_fat32_hotpath::SavedApList;

use super::super::bringup;
use super::super::dispatch::MAX_WORKERS;
use super::super::trampoline;

// Fixed physical addresses in conventional low memory (< 1 MiB) for real-mode SIPI startup.
pub(super) const TRAMPOLINE_PHYS: u64 = trampoline::PHYS_BASE as u64; // SIPI vector 0x08
pub(super) const MAILBOX_PHYS: u64 = 0x7000;

#[repr(C)]
pub(super) struct ApMailbox {
    pub(super) pml4_phys: u64,        // +0
    pub(super) entry_addr: u64,       // +8
    pub(super) stack_top: u64,        // +16
    pub(super) worker_id: u32,        // +24
    pub(super) reply: bringup::Reply, // +28
    pub(super) tls_base: u64,         // +32
}

pub(super) static ONLINE_CORES: AtomicUsize = AtomicUsize::new(1);
pub(super) static PHYSICAL_CORES: AtomicUsize = AtomicUsize::new(1);
pub(super) static SUSPEND_APS: AtomicBool = AtomicBool::new(false);
pub(super) static APS_PARKED: AtomicUsize = AtomicUsize::new(0);
pub(super) static WARM_PARK_REQUEST: AtomicBool = AtomicBool::new(false);
pub(super) static WARM_PARKED_APS: AtomicU32 = AtomicU32::new(0);

pub(super) static AP_BOOT_LIST: SpinMutex<SavedApList<MAX_WORKERS>> =
    SpinMutex::new(SavedApList::new());
pub(super) static L3_SHARING_THREADS: AtomicU32 = AtomicU32::new(0);

pub fn online_cores() -> usize {
    ONLINE_CORES.load(Ordering::Acquire)
}

pub fn physical_cores() -> usize {
    PHYSICAL_CORES.load(Ordering::Acquire).max(1)
}
