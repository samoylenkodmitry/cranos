use alloc::vec::Vec;
use core::arch::asm;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};

use cranos_boot_info::slots::BootInfoV2;
use cranos_runtime::kernel_boot_s3_search_hotpath::StackSha256Hex;

use crate::sync::SpinMutex;
use crate::{
    cpu, fat32, hw_watchdog, iommu, kprintln, net, nvgpu, nvme, serial, smp, store_key, svm, xhci,
};

use super::page_tables::PageBlock;
use super::trampoline::TrampolineArgs;

static HANDOFF_PENDING: AtomicBool = AtomicBool::new(false);
static HANDOFF_EXECUTE_AT_NS: AtomicU64 = AtomicU64::new(0);
static PENDING: SpinMutex<Option<PreparedWarmHandoff>> = SpinMutex::new(None);

pub(super) struct PreparedWarmHandoff {
    // Keep source ELF, destination image buffer, and new stack alive until jump.
    pub(super) _source_elf: Vec<u8>,
    pub(super) _dest_kernel_buf: PageBlock,
    pub(super) _stack_buf: PageBlock,
    pub(super) trampoline_phys: u64,
    pub(super) args_phys: u64,
    pub(super) boot_info_phys: u64,
    pub(super) new_cr3: u64,
    pub(super) entry_virt: u64,
    pub(super) effective_watchdog_secs: u32,
    pub(super) target_label: &'static str,
    pub(super) copy_ops_count: usize,
    pub(super) zero_ops_count: usize,
    pub(super) sha256_hex: StackSha256Hex,
}

pub(super) fn arm_prepared(prepared: PreparedWarmHandoff, flush_delay_ns: u64) {
    *PENDING.lock() = Some(prepared);
    HANDOFF_EXECUTE_AT_NS.store(
        cpu::now_nanos().saturating_add(flush_delay_ns),
        Ordering::Release,
    );
    HANDOFF_PENDING.store(true, Ordering::Release);
}

/// Returns `true` when a validated warm handoff is armed and waiting for its TCP flush timer.
pub fn has_pending() -> bool {
    HANDOFF_PENDING.load(Ordering::Acquire)
}

/// Returns `true` when the armed warm handoff's TCP flush delay has elapsed.
pub fn is_ready_to_execute() -> bool {
    if !HANDOFF_PENDING.load(Ordering::Acquire) {
        return false;
    }
    cpu::now_nanos() >= HANDOFF_EXECUTE_AT_NS.load(Ordering::Acquire)
}

fn flush_com1_tx() {
    let deadline = cpu::now_nanos().saturating_add(2_000_000);
    while cpu::now_nanos() < deadline {
        let lsr = unsafe { serial::inb(0x3F8 + 5) };
        if lsr == 0xFF || (lsr & 0x40) != 0 {
            break;
        }
        core::hint::spin_loop();
    }
}

/// Executes a staged warm kernel handoff once its TCP flush window has elapsed.
/// Re-checks isolation preconditions before tearing down devices; if a VM or IOMMU domain became
/// active during the 200 ms flush window, aborts cleanly without destabilizing the running system.
pub fn execute_pending_if_ready() {
    if !is_ready_to_execute() {
        return;
    }
    let Some(prepared) = PENDING.lock().take() else {
        HANDOFF_PENDING.store(false, Ordering::Release);
        return;
    };
    HANDOFF_PENDING.store(false, Ordering::Release);

    if iommu::is_quarantined() || iommu::is_busy() || smp::has_reserved_dedicated_aps() {
        kprintln!(
            "[warm-handoff] aborted before teardown: IOMMU or dedicated AP became active during flush window"
        );
        return;
    }

    let handoff_start_tsc = cranos_boot_info::timing::stamp();
    kprintln!(
        "[warm-handoff] starting CranOS -> CranOS warm handoff (slot={} sha256={}...)",
        prepared.target_label,
        prepared.sha256_hex.prefix16()
    );

    // 1. Flush persistence & unmount guest storage cleanly before stopping DMA controllers.
    crate::interactive::checkpoint();
    crate::storage_bridge::unmount_before_restart();
    let _ = crate::vr_captures::finish(5_000_000_000);
    let _ = fat32::finish(5_000_000_000);

    // 2. Quiesce all PCI/DMA devices in reverse dependency order.
    crate::wifi::shutdown_for_reboot();
    net::shutdown_for_reboot();
    crate::hda::shutdown();
    nvgpu::shutdown_if_active();
    iommu::shutdown_for_warm_handoff();
    svm::quiesce_for_warm_handoff();
    xhci::shutdown();
    crate::ahci::shutdown();
    nvme::shutdown();
    crate::power::restore_auto_fans();
    hw_watchdog::prepare_for_warm_handoff(prepared.effective_watchdog_secs);

    // 3. Park all Application Processors into Wait-for-SIPI and stop BSP LAPIC timer.
    let parked_aps = smp::park_aps_for_warm_handoff();
    smp::stop_bsp_lapic_for_warm_handoff();

    // 4. Move the single live BoardKey into the outgoing BootInfoV2 and stamp exit TSC.
    unsafe {
        let out_v2 = &mut *(prepared.boot_info_phys as *mut BootInfoV2);
        store_key::move_to_handoff(&mut out_v2.board_key);
    }
    let handoff_exit_tsc =
        cranos_boot_info::timing::stamp().max(handoff_start_tsc.saturating_add(1));
    unsafe {
        let args = &mut *(prepared.args_phys as *mut TrampolineArgs);
        args.loader_tsc = handoff_start_tsc;
        args.exit_tsc = handoff_exit_tsc;
    }

    kprintln!(
        "[warm-handoff] jumping to trampoline={:#x} entry={:#x} cr3={:#x} boot_info={:#x} parked_aps={} copy_ops={} zero_ops={}",
        prepared.trampoline_phys,
        prepared.entry_virt,
        prepared.new_cr3,
        prepared.boot_info_phys,
        parked_aps,
        prepared.copy_ops_count,
        prepared.zero_ops_count,
    );
    flush_com1_tx();

    // Prevent RAII drops from touching the allocator while we jump out of Boot 1.
    let trampoline_phys = prepared.trampoline_phys;
    let args_phys = prepared.args_phys;
    core::mem::forget(prepared);

    fence(Ordering::SeqCst);
    unsafe {
        asm!(
            "cli",
            "jmp rax",
            in("rax") trampoline_phys,
            in("rdi") args_phys,
            options(noreturn)
        );
    }
}
