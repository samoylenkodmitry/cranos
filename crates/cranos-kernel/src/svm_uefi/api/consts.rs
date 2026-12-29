use super::config::Role;
use crate::sync::{CachePadded, SpinMutex};
use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU64};
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::win_lifecycle::{
    ActiveWindowsBacking, TempDiskOverlayId, TempDiskWarningTracker,
};
use cranos_runtime::win_platform::BOCHS_FB_SIZE;
use cranos_runtime::windows_container::MOST_PROCESSORS;

pub(in crate::svm_uefi) const MAX_OVMF_BYTES: usize = 8 << 20;
pub(in crate::svm_uefi) const LAPIC_BASE: u64 = 0xFEE0_0000;
pub(in crate::svm_uefi) const LAPIC_END: u64 = LAPIC_BASE + 0x1000;
pub(in crate::svm_uefi) const BOCHS_FB_FRAMES: usize = (BOCHS_FB_SIZE / PAGE_2M) as usize;
pub(in crate::svm_uefi) const MAX_DEBUG_LOG_BYTES: usize = 32 * 1024;
pub(in crate::svm_uefi) const VMEXIT_SHUTDOWN: u64 = 0x7F;
pub(in crate::svm_uefi) const VMEXIT_VINTR: u64 = 0x64;
pub(in crate::svm_uefi) const INTERCEPT_VINTR: u32 = 1 << 4;
pub(in crate::svm_uefi) const BASE_MISC1_INTERCEPTS: u32 =
    (1 << 0) | (1 << 1) | (1 << 18) | (1 << 24) | (1 << 27) | (1 << 28) | (1 << 31);
pub(in crate::svm_uefi) const SLICE_BUDGET_NS: u64 = 4_000_000; // 4 ms cooperative slice so desktop stays 60+ fps
pub(in crate::svm_uefi) const LONGEST_REST_NS: u64 = 100_000_000;
pub(in crate::svm_uefi) const MOST_UNSEEN_LINES: u64 = 8;
pub(in crate::svm_uefi) const LOOK_AGAIN_NS: u64 = 1_000_000;
pub(super) const LOOK_FOR_MEMORY_NS: u64 = 10_000_000;
pub(in crate::svm_uefi) const SLICE_MAX_EXITS: u32 = 2048; // Hard exit cap per cooperative slice (never starve Core 0)
pub(in crate::svm_uefi) const HV_CALL_NOTIFY_LONG_SPIN_WAIT: u16 = 0x0008;
pub(in crate::svm_uefi) const HV_STATUS_INVALID_HYPERCALL_CODE: u64 = 2;
pub(in crate::svm_uefi) const X2APIC_MSR_ICR: u32 = 0x830;
pub(in crate::svm_uefi) const INJECT_NMI: u64 = 1 << 31 | 2 << 8 | 2;
pub(in crate::svm_uefi) const MOST_HYPERCALLS: usize = 32;
pub(in crate::svm_uefi) const FB_PRESENT_INTERVAL_NS: u64 = 16_666_667; // 60 Hz desktop window refresh
pub(in crate::svm_uefi) const PERIPH_POLL_INTERVAL_NS: u64 = 2_000_000; // 500 Hz safety fallback; host wakes & guest MMIO trigger immediately
pub(in crate::svm_uefi) const NET_RX_POLL_INTERVAL_NS: u64 = 1_000_000; // 1 kHz bound-net fallback; HLT/inbound IRQ/refill poll immediately
pub(in crate::svm_uefi) const NET_RX_BURST_MAX: usize = 16;
pub(in crate::svm_uefi) const DEBUG_SNAPSHOT_INTERVAL_NS: u64 = 250_000_000; // Throttle heavy guest-memory status snapshots
pub(in crate::svm_uefi) const DEFAULT_FIRMWARE_PATH: &str = "vol0:/cranos/OVMF.fd";
pub(super) const ESP_FIRMWARE_PATH: &str = "/esp/EFI/cranos/OVMF.fd";
pub(in crate::svm_uefi) const OTHERS_NEED_MEMORY: &str = "other programs use the memory";
pub(in crate::svm_uefi) const NO_COPY: &str = "no stored Windows fits: ";

pub(in crate::svm_uefi) static UEFI_RUNNING: AtomicBool = AtomicBool::new(false);
pub(in crate::svm_uefi) static UEFI_IN_POOL: AtomicU64 = AtomicU64::new(0);
pub(in crate::svm_uefi) static UEFI_HOST_WAKES: CachePadded<AtomicU64> =
    CachePadded::new(AtomicU64::new(0));
pub(in crate::svm_uefi) static UEFI_WAKES: [CachePadded<AtomicU64>; MOST_PROCESSORS] =
    [const { CachePadded::new(AtomicU64::new(0)) }; MOST_PROCESSORS];
pub(in crate::svm_uefi) static UEFI_AGENT_MODE: AtomicBool = AtomicBool::new(false);
pub(in crate::svm_uefi) static UEFI_STOP_REQ: AtomicBool = AtomicBool::new(false);
pub(in crate::svm_uefi) static UEFI_GRACEFUL_SHUTDOWN_REQ: AtomicBool = AtomicBool::new(false);
pub(in crate::svm_uefi) static UEFI_STORE_REQ: AtomicBool = AtomicBool::new(false);
pub(in crate::svm_uefi) static UEFI_NOBODY_WAITS: AtomicBool = AtomicBool::new(false);
pub(in crate::svm_uefi) static UEFI_GIVES_MEMORY: AtomicBool = AtomicBool::new(false);
pub(in crate::svm_uefi) static UEFI_CLOCK_READS: CachePadded<AtomicU64> =
    CachePadded::new(AtomicU64::new(0));
pub(in crate::svm_uefi) static UEFI_CLOCK_READ_NS: CachePadded<AtomicU64> =
    CachePadded::new(AtomicU64::new(0));
pub(in crate::svm_uefi) static UEFI_ROLE: SpinMutex<Role> = SpinMutex::new(Role::Desktop);
pub(in crate::svm_uefi) static UEFI_ACPI_POWER_BUTTON_READY: AtomicBool = AtomicBool::new(false);
pub(in crate::svm_uefi) static UEFI_ACTIVE_BACKING: SpinMutex<Option<ActiveWindowsBacking>> =
    SpinMutex::new(None);
pub(in crate::svm_uefi) static UEFI_PENDING_TOAST_ERR: SpinMutex<Option<String>> =
    SpinMutex::new(None);
pub(in crate::svm_uefi) static NEXT_TEMP_DISK_OVERLAY_ID: AtomicU64 = AtomicU64::new(1);
pub(in crate::svm_uefi) static TEMP_DISK_TRACKER: SpinMutex<TempDiskWarningTracker> =
    SpinMutex::new(TempDiskWarningTracker::new());

pub(in crate::svm_uefi) struct TempDiskOverlayGuard(pub(in crate::svm_uefi) TempDiskOverlayId);

impl Drop for TempDiskOverlayGuard {
    fn drop(&mut self) {
        TEMP_DISK_TRACKER.lock().end_overlay(self.0);
    }
}
