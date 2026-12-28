use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::close_wait::{Order, SaveOrder};
use cranos_runtime::kernel_svm_smp_uefi_hotpath::{PageWaitsSnap, SmpExitStatsSnap};
use cranos_runtime::mp_table::{GPU_SERVICE_MAX_VCPUS, MAX_VM_VCPUS};

use super::pool;
use crate::mem;
use crate::smp::ApHandle;
use crate::svm::V_INTR_MASKING;
use crate::svm_mmio::ApBlkChannel;
use crate::sync::SpinMutex;

pub(super) const VMEXIT_VINTR: u64 = 0x64;
pub(super) const INTERCEPT_VINTR: u32 = 1 << 4;
pub(super) const LAPIC_BASE: u64 = 0xFEE0_0000;
pub(super) const LAPIC_END: u64 = LAPIC_BASE + 0x1000;
pub(super) const V_IRQ_ARM: u32 = V_INTR_MASKING | (1 << 8) | (0xF << 16) | (1 << 20);
pub(super) const BASE_MISC1_INTERCEPTS: u32 =
    (1 << 0) | (1 << 1) | (1 << 18) | (1 << 24) | (1 << 27) | (1 << 28) | (1 << 31);
pub(super) const HALT_POLL_START_US: u64 = 4;
pub(super) const HALT_POLL_MAX_US: u64 = 30;
pub(super) const SERVICE_WAIT_US: u64 = 16;

#[derive(Clone, Copy)]
pub(super) struct VcpuDmaPages {
    pub(super) vmcb_pa: u64,
    pub(super) hsave_pa: u64,
    pub(super) host_vmcb_pa: u64,
}

/// Maximum concurrent multi-vCPU Linux application VMs running simultaneously across the
/// shared preemptive AP vCPU pool (matching `APP_SLOTS`).
pub const MAX_SMP_APP_SLOTS: usize = cranos_runtime::vcpu_sched::MAX_APP_SLOTS;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SmpSlot {
    App(usize),
    GpuService,
}

pub(super) static SMP_APP_PAGES: [SpinMutex<Option<[VcpuDmaPages; MAX_VM_VCPUS]>>;
    MAX_SMP_APP_SLOTS] = [const { SpinMutex::new(None) }; MAX_SMP_APP_SLOTS];
pub(super) static SMP_SVC_PAGES: SpinMutex<Option<[VcpuDmaPages; GPU_SERVICE_MAX_VCPUS]>> =
    SpinMutex::new(None);
pub(super) static SMP_APP_ACTIVE: [AtomicBool; MAX_SMP_APP_SLOTS] =
    [const { AtomicBool::new(false) }; MAX_SMP_APP_SLOTS];
pub(super) static SMP_SVC_ACTIVE: AtomicBool = AtomicBool::new(false);
pub(super) static SMP_SVC_DONE: AtomicBool = AtomicBool::new(true);
pub(super) static SMP_SVC_STATS_READY: AtomicBool = AtomicBool::new(false);
pub(super) static SMP_APP_INSTANCES: [AtomicU64; MAX_SMP_APP_SLOTS] =
    [const { AtomicU64::new(0) }; MAX_SMP_APP_SLOTS];
pub(super) static SMP_APP_SURFACES: [AtomicU64; MAX_SMP_APP_SLOTS] =
    [const { AtomicU64::new(0) }; MAX_SMP_APP_SLOTS];
pub(super) static SMP_APP_SAVE_ORDER: [SaveOrder; MAX_SMP_APP_SLOTS] =
    [const { SaveOrder::new() }; MAX_SMP_APP_SLOTS];
pub(super) static SMP_APP_WAITS_MEMORY: [AtomicBool; MAX_SMP_APP_SLOTS] =
    [const { AtomicBool::new(false) }; MAX_SMP_APP_SLOTS];
pub(super) static SMP_APP_EXTERNAL_STILL: [AtomicBool; MAX_SMP_APP_SLOTS] =
    [const { AtomicBool::new(false) }; MAX_SMP_APP_SLOTS];
pub static SMP_APP_BLK_CHANNELS: [ApBlkChannel; MAX_SMP_APP_SLOTS] =
    [const { ApBlkChannel::new() }; MAX_SMP_APP_SLOTS];

/// Gives an order to the supervisor of the pooled SMP app that owns `surface_id`.
pub fn give_order(surface_id: u64, order: Order) -> bool {
    let Some(slot) = app_slot(surface_id) else {
        return false;
    };
    SMP_APP_SAVE_ORDER[slot].give(order);
    let _ = pool::wake_vm_vcpu(slot, 0);
    true
}

/// Lets all processors of a guest stand still, or lets them go on. Returns false before its first
/// instruction.
pub fn set_still(surface_id: u64, still: bool) -> bool {
    app_slot(surface_id)
        .inspect(|&slot| {
            SMP_APP_EXTERNAL_STILL[slot].store(still, Ordering::Release);
            let effective = still || SMP_APP_WAITS_MEMORY[slot].load(Ordering::Acquire);
            pool::set_still(slot, effective);
        })
        .is_some()
}

/// True when the Linux guest owning `surface_id` is paused waiting for free memory.
pub fn waits_for_memory(surface_id: u64) -> bool {
    app_slot(surface_id).is_some_and(|slot| SMP_APP_WAITS_MEMORY[slot].load(Ordering::Acquire))
}

/// A processor of this guest runs now.
pub fn works_now(surface_id: u64) -> bool {
    app_slot(surface_id).is_some_and(pool::works_now)
}

/// A guest that nobody waits for uses the processors after all others.
pub fn set_background(surface_id: u64, background: bool) {
    if let Some(slot) = app_slot(surface_id) {
        pool::set_background(slot, background);
    }
}

fn app_slot(surface_id: u64) -> Option<usize> {
    (0..MAX_SMP_APP_SLOTS).find(|&i| {
        SMP_APP_ACTIVE[i].load(Ordering::Acquire)
            && SMP_APP_SURFACES[i].load(Ordering::Acquire) == surface_id
    })
}

pub fn save_order(surface_id: u64) -> Option<&'static SaveOrder> {
    app_slot(surface_id).map(|slot| &SMP_APP_SAVE_ORDER[slot])
}

/// Returns the surface of the first active pooled SMP app slot (used by `POST /vm/snapshot/app`).
pub fn active_app_surface() -> Option<u64> {
    (0..MAX_SMP_APP_SLOTS)
        .filter(|&i| SMP_APP_ACTIVE[i].load(Ordering::Acquire))
        .map(|i| SMP_APP_SURFACES[i].load(Ordering::Acquire))
        .find(|sid| *sid != 0)
}

#[derive(Clone, Copy)]
#[repr(usize)]
pub(super) enum ExitStat {
    Intr = 0,
    Vintr = 1,
    Hlt = 2,
    Io = 3,
    Msr = 4,
    X2apicMsr = 5,
    NpfLapic = 6,
    NpfPci = 7,
    NpfMmio = 8,
    Vmmcall = 9,
    Cpuid = 10,
    Xsetbv = 11,
    HaltPollHit = 12,
    IpiSkipped = 13,
    HaltWake = 14,
}

pub(super) const EXIT_STAT_COUNT: usize = 15;

#[derive(Default)]
pub(super) struct LocalExitCounts([u64; EXIT_STAT_COUNT]);

impl LocalExitCounts {
    #[inline]
    pub(super) fn inc(&mut self, kind: ExitStat) {
        self.0[kind as usize] += 1;
    }
}

pub(super) struct AtomicExitStats([AtomicU64; EXIT_STAT_COUNT]);

impl AtomicExitStats {
    pub(super) const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; EXIT_STAT_COUNT])
    }

    pub(super) fn reset(&self) {
        for slot in &self.0 {
            slot.store(0, Ordering::Relaxed);
        }
    }

    pub(super) fn flush_from(&self, local: &mut LocalExitCounts) {
        for (dst, src) in self.0.iter().zip(local.0.iter_mut()) {
            if *src != 0 {
                dst.fetch_add(*src, Ordering::Relaxed);
                *src = 0;
            }
        }
    }

    pub(super) fn load(&self, kind: ExitStat) -> u64 {
        self.0[kind as usize].load(Ordering::Relaxed)
    }
}

pub(super) static SMP_EXIT_STATS: AtomicExitStats = AtomicExitStats::new();
pub(super) static SMP_SVC_EXIT_STATS: AtomicExitStats = AtomicExitStats::new();

pub(crate) fn record_ipi_skipped() {
    SMP_EXIT_STATS.0[ExitStat::IpiSkipped as usize].fetch_add(1, Ordering::Relaxed);
}

fn load_exit_stats_snap(stats: &AtomicExitStats, extra_ipi_skipped: u64) -> SmpExitStatsSnap {
    SmpExitStatsSnap {
        intr: stats.load(ExitStat::Intr),
        vintr: stats.load(ExitStat::Vintr),
        hlt: stats.load(ExitStat::Hlt),
        io: stats.load(ExitStat::Io),
        msr: stats.load(ExitStat::Msr),
        x2apic_msr: stats.load(ExitStat::X2apicMsr),
        npf_lapic: stats.load(ExitStat::NpfLapic),
        npf_pci: stats.load(ExitStat::NpfPci),
        npf_mmio: stats.load(ExitStat::NpfMmio),
        vmmcall: stats.load(ExitStat::Vmmcall),
        cpuid: stats.load(ExitStat::Cpuid),
        xsetbv: stats.load(ExitStat::Xsetbv),
        halt_poll_hit: stats.load(ExitStat::HaltPollHit),
        ipi_skipped: stats
            .load(ExitStat::IpiSkipped)
            .saturating_add(extra_ipi_skipped),
        halt_wake: stats.load(ExitStat::HaltWake),
    }
}

pub(super) struct PageWaits {
    count: AtomicU64,
    ticks: AtomicU64,
    most: AtomicU64,
}

pub(super) static PAGE_WAITS: PageWaits = PageWaits {
    count: AtomicU64::new(0),
    ticks: AtomicU64::new(0),
    most: AtomicU64::new(0),
};

impl PageWaits {
    pub(super) fn reset(&self) {
        for number in [&self.count, &self.ticks, &self.most] {
            number.store(0, Ordering::Relaxed);
        }
    }

    pub(super) fn record(&self, ticks: u64) {
        self.count.fetch_add(1, Ordering::Relaxed);
        self.ticks.fetch_add(ticks, Ordering::Relaxed);
        self.most.fetch_max(ticks, Ordering::Relaxed);
    }
}

pub(crate) fn page_waits_snap() -> PageWaitsSnap {
    let hz = crate::cpu::tsc_hz().max(1);
    let us = |ticks: &AtomicU64| ticks.load(Ordering::Relaxed).saturating_mul(1_000_000) / hz;
    let PageWaits { count, ticks, most } = &PAGE_WAITS;
    PageWaitsSnap {
        count: count.load(Ordering::Relaxed),
        us: us(ticks),
        most_us: us(most),
    }
}

pub(crate) fn exit_stats_snap() -> SmpExitStatsSnap {
    load_exit_stats_snap(&SMP_EXIT_STATS, 0)
}

pub(crate) fn smp_service_exit_stats_snap() -> Option<SmpExitStatsSnap> {
    SMP_SVC_STATS_READY.load(Ordering::Acquire).then(|| {
        load_exit_stats_snap(
            &SMP_SVC_EXIT_STATS,
            crate::gpu_bridge::service_ipi_skipped(),
        )
    })
}

pub(crate) fn clear_smp_service_stats_flag() {
    SMP_SVC_STATS_READY.store(false, Ordering::Release);
}

pub(crate) fn is_smp_service_active() -> bool {
    SMP_SVC_ACTIVE.load(Ordering::Acquire)
}

pub(crate) fn is_smp_service_done() -> bool {
    SMP_SVC_DONE.load(Ordering::Acquire)
}
pub static SMP_APP_VOL_CHANNELS: [ApBlkChannel; MAX_SMP_APP_SLOTS] =
    [const { ApBlkChannel::new() }; MAX_SMP_APP_SLOTS];
pub(super) static SMP_PROXY_PENDING: [AtomicBool; MAX_SMP_APP_SLOTS] =
    [const { AtomicBool::new(false) }; MAX_SMP_APP_SLOTS];
pub(super) static SMP_VFS_PENDING: [AtomicBool; MAX_SMP_APP_SLOTS] =
    [const { AtomicBool::new(false) }; MAX_SMP_APP_SLOTS];

pub(super) fn has_disk_request(slot: usize) -> bool {
    SMP_APP_BLK_CHANNELS[slot].has_pending()
        || SMP_APP_VOL_CHANNELS[slot].has_pending()
        || SMP_VFS_PENDING[slot].load(Ordering::Acquire)
}

/// A guest that waits for a slow disk can be silent for a long time. It is not dead. Each request ends
/// after a limit, also without an answer of the disk.
pub fn waits_for_disk(surface_id: u64) -> bool {
    app_slot(surface_id).is_some_and(has_disk_request)
}

#[inline]
pub(super) fn any_other_smp_app_pending(self_slot: usize) -> bool {
    for i in 0..MAX_SMP_APP_SLOTS {
        if i == self_slot || !SMP_APP_ACTIVE[i].load(Ordering::Relaxed) {
            continue;
        }
        if has_disk_request(i) || SMP_PROXY_PENDING[i].load(Ordering::Acquire) {
            return true;
        }
    }
    false
}

/// Returns all active SMP AP app instance IDs that need an immediate BSP tick.
pub fn smp_app_pending_instances() -> ([u64; MAX_SMP_APP_SLOTS], usize) {
    let mut out = [0u64; MAX_SMP_APP_SLOTS];
    let mut count = 0usize;
    for i in 0..MAX_SMP_APP_SLOTS {
        if !SMP_APP_ACTIVE[i].load(Ordering::Acquire) {
            continue;
        }
        if has_disk_request(i) || SMP_PROXY_PENDING[i].load(Ordering::Acquire) {
            let id = SMP_APP_INSTANCES[i].load(Ordering::Acquire);
            if id != 0 {
                out[count] = id;
                count += 1;
            }
        }
    }
    (out, count)
}

pub(crate) fn try_acquire_smp_slot_for(slot: SmpSlot) -> bool {
    let flag = match slot {
        SmpSlot::App(i) if i < MAX_SMP_APP_SLOTS => &SMP_APP_ACTIVE[i],
        SmpSlot::App(_) => return false,
        SmpSlot::GpuService => &SMP_SVC_ACTIVE,
    };
    flag.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
}

pub(crate) fn release_smp_slot_for(slot: SmpSlot) {
    match slot {
        SmpSlot::App(i) if i < MAX_SMP_APP_SLOTS => {
            SMP_APP_INSTANCES[i].store(0, Ordering::Release);
            let sid = SMP_APP_SURFACES[i].swap(0, Ordering::AcqRel);
            if sid != 0 {
                #[cfg(feature = "wgpu-custom")]
                crate::wgpu_custom::revoke_surface_shaders(sid);
            }
            SMP_APP_SAVE_ORDER[i].clear();
            SMP_APP_WAITS_MEMORY[i].store(false, Ordering::Release);
            SMP_APP_EXTERNAL_STILL[i].store(false, Ordering::Release);
            SMP_PROXY_PENDING[i].store(false, Ordering::Release);
            SMP_VFS_PENDING[i].store(false, Ordering::Release);
            SMP_APP_ACTIVE[i].store(false, Ordering::Release);
        }
        SmpSlot::App(_) => {}
        SmpSlot::GpuService => {
            SMP_SVC_DONE.store(true, Ordering::Release);
            SMP_SVC_ACTIVE.store(false, Ordering::Release);
        }
    }
}

/// Acquires any free multi-vCPU AP app slot (`0..MAX_SMP_APP_SLOTS`).
pub fn try_acquire_smp_app_slot() -> Option<usize> {
    (0..MAX_SMP_APP_SLOTS).find(|&i| try_acquire_smp_slot_for(SmpSlot::App(i)))
}

pub fn release_smp_app_slot(slot_idx: usize) {
    release_smp_slot_for(SmpSlot::App(slot_idx));
}

pub(crate) fn wake_app_vcpu0(slot_idx: usize) -> bool {
    pool::wake_vm_vcpu(slot_idx, 0)
}

pub(super) enum ReservationMode {
    Dedicated(Vec<ApHandle>),
    Pooled { vcpu_count: usize, active: bool },
}

pub(crate) struct SmpVcpuReservation {
    slot: SmpSlot,
    mode: ReservationMode,
}

impl SmpVcpuReservation {
    pub fn new_for_slot(slot: SmpSlot, handles: Vec<ApHandle>) -> Self {
        Self {
            slot,
            mode: ReservationMode::Dedicated(handles),
        }
    }

    pub fn new_pooled(slot_idx: usize, vcpu_count: usize) -> Self {
        Self {
            slot: SmpSlot::App(slot_idx),
            mode: ReservationMode::Pooled {
                vcpu_count,
                active: true,
            },
        }
    }

    pub fn slot(&self) -> SmpSlot {
        self.slot
    }

    pub fn len(&self) -> usize {
        match &self.mode {
            ReservationMode::Dedicated(h) => h.len(),
            ReservationMode::Pooled { vcpu_count, .. } => *vcpu_count,
        }
    }

    pub fn first_apic_id(&self) -> Option<u32> {
        match &self.mode {
            ReservationMode::Dedicated(h) => h.first().map(|ap| ap.apic_id),
            ReservationMode::Pooled { .. } => None,
        }
    }

    pub(super) fn take_mode(&mut self) -> ReservationMode {
        core::mem::replace(
            &mut self.mode,
            ReservationMode::Pooled {
                vcpu_count: 0,
                active: false,
            },
        )
    }
}

impl Drop for SmpVcpuReservation {
    fn drop(&mut self) {
        match &mut self.mode {
            ReservationMode::Dedicated(handles) => {
                if !handles.is_empty() {
                    for h in handles.drain(..) {
                        crate::smp::cancel_unstarted_ap(h);
                    }
                    release_smp_slot_for(self.slot);
                }
            }
            ReservationMode::Pooled { active, .. } => {
                if *active {
                    *active = false;
                    release_smp_slot_for(self.slot);
                }
            }
        }
    }
}

fn alloc_vcpu_dma_array<const N: usize>(
    lock: &SpinMutex<Option<[VcpuDmaPages; N]>>,
) -> Result<[VcpuDmaPages; N], String> {
    let mut guard = lock.lock();
    if let Some(pages) = *guard {
        return Ok(pages);
    }
    let mut pages = [VcpuDmaPages {
        vmcb_pa: 0,
        hsave_pa: 0,
        host_vmcb_pa: 0,
    }; N];
    for slot in &mut pages {
        slot.vmcb_pa = mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("SMP VMCB page allocation failed"))?;
        slot.hsave_pa = mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("SMP HSAVE page allocation failed"))?;
        slot.host_vmcb_pa = mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("SMP host VMCB page allocation failed"))?;
    }
    *guard = Some(pages);
    Ok(pages)
}

pub(super) fn ensure_vcpu_dma_pages(slot: SmpSlot) -> Result<[VcpuDmaPages; MAX_VM_VCPUS], String> {
    match slot {
        SmpSlot::App(i) if i < MAX_SMP_APP_SLOTS => alloc_vcpu_dma_array(&SMP_APP_PAGES[i]),
        SmpSlot::App(_) => Err(String::from("invalid SMP app slot index")),
        SmpSlot::GpuService => {
            let mut pages = [VcpuDmaPages {
                vmcb_pa: 0,
                hsave_pa: 0,
                host_vmcb_pa: 0,
            }; MAX_VM_VCPUS];
            pages[..GPU_SERVICE_MAX_VCPUS].copy_from_slice(&alloc_vcpu_dma_array(&SMP_SVC_PAGES)?);
            Ok(pages)
        }
    }
}
