//! Multi-vCPU AP-core AMD `SVM` execution engine for Linux guest applications.
//!
//! Runs `2..=8` guest vCPUs concurrently on dedicated physical AP cores reserved via
//! [`crate::smp::alloc_dedicated_ap`], leaving Core 0 (BSP) free for CranOS desktop,
//! network, USB, storage, and host-side proxy service. Works identically for both
//! Shared Venus (`render=venus+vcpus=N`) and Exclusive Direct-GPU (`render=direct+vcpus=N`).

pub(crate) mod direct_vfs;
mod pool;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::arch::asm;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use cranos_runtime::ap_service::{ApBlkMailbox, ReplyWait};
use cranos_runtime::close_wait::{Order, SaveOrder};
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_memory_wait::{
    GuestMemoryWait, MemoryWaitAction, MemoryWaitEligibility, ParkedVcpuMask,
};
use cranos_runtime::guest_user::CopyError;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::{
    InlineHpaBuf, PageWaitsSnap, SerialChunkBuf, SmpExitStatsSnap,
};
use cranos_runtime::kernel_tail_13mod_hotpath::append_smp_snapshot_name_into;
use cranos_runtime::mp_table::{GPU_SERVICE_MAX_VCPUS, MAX_VM_VCPUS};
use cranos_runtime::page_change::{Changes, Inside};
use cranos_runtime::start_record::{Part, StartRecord, Step, Stop};
use cranos_runtime::storage_rpc::{
    FreezeVfsAction, PooledVfsChannel, PooledVfsReq, PooledVfsResume, PooledVfsSubmit, RpcTicket,
    STATUS_NOT_SENT,
};
use cranos_runtime::surface::Binding;
use cranos_runtime::vcpu_sched::{DEFAULT_SLICE_US, InitialVcpuState};
use cranos_runtime::vlapic::{
    APIC_BASE_EN, APIC_BASE_EXTD, HaltPollState, IcrAction, IpiDest, VirtualLapic, VlapicState,
    X2APIC_MSR_BASE, X2APIC_MSR_END, pci_msi_ipi_dest,
};
use cranos_runtime::vm_snapshot::{
    DeviceSnapshot, HC_SNAPSHOT_POLL, HC_SNAPSHOT_READY, LapicSnapshot, PlatformSnapshot,
    SNAP_FLAG_CARD, SNAP_FLAG_EXIT_AFTER_CAPTURE, SNAP_FLAG_LIVE_SESSION, SNAPSHOT_CARD_BUSY,
    SmpVcpuSnapshot, SnapshotCookie, VcpuSnapshot,
};

pub(crate) use pool::{
    Attached, PooledGuest, Turn, core_waits_json, ensure_pool_workers_for_demand,
    reap_drained_workers, reap_drained_workers_if_any, vcpu_pool_stats_json, wake_sleeper,
    wake_vm_vcpu as wake_processor, wanted_clock,
};
pub use pool::{
    LlmComputePoolClaim, guests_run, reclaim_idle_pool_aps_nonblocking,
    reclaim_pool_aps_for_dedicated, shared_pool_capacity_aps,
};

use crate::ended_programs::MemoryQuestion;
use crate::gpu_bridge::parking::may_copy;
use crate::mem;
use crate::npt::{DemandRamBitmap, NptTable};
use crate::pci_passthrough::GpuPassthroughRuntime;
use crate::smp::ApHandle;
use crate::storage_bridge::{
    HC_STORAGE_SVC_HELLO, HC_STORAGE_SVC_RECV, HC_STORAGE_SVC_SEND, Service,
};
use crate::svm::{
    DecodedVfsHypercall, EFER_LMA, EFER_LME, EFER_NXE, EFER_SVME, GuestRegs, HC_AUDIO_RECV,
    HC_AUDIO_SEND, HC_CANCEL_ON_DISPLAY, HC_CANCEL_ON_UNMAP, HC_CLIPBOARD_GET, HC_CLIPBOARD_POLL,
    HC_CLIPBOARD_PUT, HC_CLOCK, HC_GPU_SVC_RECV, HC_GPU_SVC_SEND, HC_NET_RECV, HC_NET_SEND,
    HC_OPEN_INBOX_POLL, HC_OPEN_INBOX_READ, HC_SHUTDOWN, HC_SURFACE_META, HC_USB_NET_RECV,
    HC_USB_NET_SEND, HC_VENUS_PRESENT, HC_VFS_RO, HC_WINDOW_MARK, HC_WINDOW_META_V2,
    HC_WINDOW_POLL_EVENT, HC_WINDOW_POLL_V2, HC_WINDOW_PRESENT, HC_WINDOW_PRESENT_GVA,
    HC_WINDOW_PRESENT_V2, HC_WINDOW_XRGB_GVA, INTERCEPT_XSETBV, LAST_WINDOW_H,
    LAST_WINDOW_PRESENTS, LAST_WINDOW_W, MAX_VM_WINDOW_H, MAX_VM_WINDOW_W, MSR_EFER,
    MSR_VM_HSAVE_PA, SAVE_CPL, SAVE_CR0, SAVE_CR2, SAVE_CR3, SAVE_CR4, SAVE_CS, SAVE_CSTAR,
    SAVE_DR6, SAVE_DR7, SAVE_DS, SAVE_EFER, SAVE_ES, SAVE_FS, SAVE_FS_BASE, SAVE_G_PAT, SAVE_GDTR,
    SAVE_GS, SAVE_GS_BASE, SAVE_IDTR, SAVE_KERNEL_GS_BASE, SAVE_LDTR, SAVE_LSTAR, SAVE_RAX,
    SAVE_RFLAGS, SAVE_RIP, SAVE_RSP, SAVE_SFMASK, SAVE_SS, SAVE_STAR, SAVE_TR, SvmProbePages,
    Uart16550, V_INTR_MASKING, VMCB_CLEAN, VMCB_CLEAN_ALL, VMCB_CLEAN_CR2, VMCB_CLEAN_CRX,
    VMCB_CLEAN_INTERCEPTS, VMCB_CLEAN_NP, VMCB_CLEAN_TPR_IRQ, VMCB_EVENTINJ, VMCB_EXITCODE,
    VMCB_EXITINFO1, VMCB_EXITINFO2, VMCB_EXITINTINFO, VMCB_GUEST_ASID, VMCB_INT_CTL,
    VMCB_INT_SHADOW, VMCB_INTERCEPT_EXCEPTIONS, VMCB_INTERCEPT_MISC1, VMCB_INTERCEPT_MISC2,
    VMCB_IOPM_BASE_PA, VMCB_MSRPM_BASE_PA, VMCB_N_CR3, VMCB_NEXT_RIP, VMCB_NP_ENABLE,
    VMCB_TLB_CONTROL, VMEXIT_CPUID, VMEXIT_HLT, VMEXIT_INTR, VMEXIT_IOIO, VMEXIT_MSR, VMEXIT_NMI,
    VMEXIT_NPF, VMEXIT_PAUSE, VMEXIT_VMMCALL, VMEXIT_XSETBV, Window, XsaveState,
    decode_vfs_ro_hypercall, fill_alpha_opaque_swar, handle_clipboard_get, handle_clipboard_poll,
    handle_clipboard_put, handle_gpu_svc_recv, handle_gpu_svc_send, handle_guest_xsetbv,
    handle_open_inbox_poll, handle_open_inbox_read, handle_storage_svc_hello,
    handle_storage_svc_recv, handle_storage_svc_send, handle_vfs_ro_hypercall,
    handle_window_meta_v2, handle_window_present_v2, handle_zygote_event, handle_zygote_hello,
    handle_zygote_recv, inject_user_page_fault, pending_device_irq, probe_host_xsave_avx, rd_u64,
    rdmsr, run_vmrun_with_state, wr_u8, wr_u32, wr_u64, write_seg, write_vfs_ro_reply, wrmsr,
};
use crate::svm_mmio::{ApBlkChannel, MmioBus, MmioOp};
use crate::sync::SpinMutex;
use crate::zygote_bridge::{HC_ZYGOTE_EVENT, HC_ZYGOTE_HELLO, HC_ZYGOTE_RECV};

const VMEXIT_VINTR: u64 = 0x64;
const INTERCEPT_VINTR: u32 = 1 << 4;
const LAPIC_BASE: u64 = 0xFEE0_0000;
const LAPIC_END: u64 = LAPIC_BASE + 0x1000;
const V_IRQ_ARM: u32 = V_INTR_MASKING | (1 << 8) | (0xF << 16) | (1 << 20);
const BASE_MISC1_INTERCEPTS: u32 =
    (1 << 0) | (1 << 1) | (1 << 18) | (1 << 24) | (1 << 27) | (1 << 28) | (1 << 31);
const HALT_POLL_START_US: u64 = 4;
const HALT_POLL_MAX_US: u64 = 30;
const SERVICE_WAIT_US: u64 = 16;

#[derive(Clone, Copy)]
struct VcpuDmaPages {
    vmcb_pa: u64,
    hsave_pa: u64,
    host_vmcb_pa: u64,
}

/// Maximum concurrent multi-vCPU Linux application VMs running simultaneously across the
/// shared preemptive AP vCPU pool (matching `APP_SLOTS`).
pub const MAX_SMP_APP_SLOTS: usize = cranos_runtime::vcpu_sched::MAX_APP_SLOTS;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SmpSlot {
    App(usize),
    GpuService,
}

static SMP_APP_PAGES: [SpinMutex<Option<[VcpuDmaPages; MAX_VM_VCPUS]>>; MAX_SMP_APP_SLOTS] =
    [const { SpinMutex::new(None) }; MAX_SMP_APP_SLOTS];
static SMP_SVC_PAGES: SpinMutex<Option<[VcpuDmaPages; GPU_SERVICE_MAX_VCPUS]>> =
    SpinMutex::new(None);
static SMP_APP_ACTIVE: [AtomicBool; MAX_SMP_APP_SLOTS] =
    [const { AtomicBool::new(false) }; MAX_SMP_APP_SLOTS];
static SMP_SVC_ACTIVE: AtomicBool = AtomicBool::new(false);
static SMP_SVC_DONE: AtomicBool = AtomicBool::new(true);
static SMP_SVC_STATS_READY: AtomicBool = AtomicBool::new(false);
static SMP_APP_INSTANCES: [AtomicU64; MAX_SMP_APP_SLOTS] =
    [const { AtomicU64::new(0) }; MAX_SMP_APP_SLOTS];
static SMP_APP_SURFACES: [AtomicU64; MAX_SMP_APP_SLOTS] =
    [const { AtomicU64::new(0) }; MAX_SMP_APP_SLOTS];
static SMP_APP_SAVE_ORDER: [SaveOrder; MAX_SMP_APP_SLOTS] =
    [const { SaveOrder::new() }; MAX_SMP_APP_SLOTS];
static SMP_APP_WAITS_MEMORY: [AtomicBool; MAX_SMP_APP_SLOTS] =
    [const { AtomicBool::new(false) }; MAX_SMP_APP_SLOTS];
static SMP_APP_EXTERNAL_STILL: [AtomicBool; MAX_SMP_APP_SLOTS] =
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
enum ExitStat {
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

const EXIT_STAT_COUNT: usize = 15;

#[derive(Default)]
struct LocalExitCounts([u64; EXIT_STAT_COUNT]);

impl LocalExitCounts {
    #[inline]
    fn inc(&mut self, kind: ExitStat) {
        self.0[kind as usize] += 1;
    }
}

struct AtomicExitStats([AtomicU64; EXIT_STAT_COUNT]);

impl AtomicExitStats {
    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; EXIT_STAT_COUNT])
    }

    fn reset(&self) {
        for slot in &self.0 {
            slot.store(0, Ordering::Relaxed);
        }
    }

    fn flush_from(&self, local: &mut LocalExitCounts) {
        for (dst, src) in self.0.iter().zip(local.0.iter_mut()) {
            if *src != 0 {
                dst.fetch_add(*src, Ordering::Relaxed);
                *src = 0;
            }
        }
    }

    fn load(&self, kind: ExitStat) -> u64 {
        self.0[kind as usize].load(Ordering::Relaxed)
    }
}

static SMP_EXIT_STATS: AtomicExitStats = AtomicExitStats::new();
static SMP_SVC_EXIT_STATS: AtomicExitStats = AtomicExitStats::new();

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

struct PageWaits {
    count: AtomicU64,
    ticks: AtomicU64,
    most: AtomicU64,
}

static PAGE_WAITS: PageWaits = PageWaits {
    count: AtomicU64::new(0),
    ticks: AtomicU64::new(0),
    most: AtomicU64::new(0),
};

impl PageWaits {
    fn reset(&self) {
        for number in [&self.count, &self.ticks, &self.most] {
            number.store(0, Ordering::Relaxed);
        }
    }

    fn record(&self, ticks: u64) {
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
static SMP_PROXY_PENDING: [AtomicBool; MAX_SMP_APP_SLOTS] =
    [const { AtomicBool::new(false) }; MAX_SMP_APP_SLOTS];
static SMP_VFS_PENDING: [AtomicBool; MAX_SMP_APP_SLOTS] =
    [const { AtomicBool::new(false) }; MAX_SMP_APP_SLOTS];

fn has_disk_request(slot: usize) -> bool {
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
fn any_other_smp_app_pending(self_slot: usize) -> bool {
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

enum ReservationMode {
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

    fn take_mode(&mut self) -> ReservationMode {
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

fn ensure_vcpu_dma_pages(slot: SmpSlot) -> Result<[VcpuDmaPages; MAX_VM_VCPUS], String> {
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

#[repr(align(64))]
struct VcpuNotify {
    host_apic_id: AtomicU32,
    sipi_vector: AtomicU32,
    ldr: AtomicU32,
    polling: AtomicBool,
    seen_npt_gen: AtomicU64,
    inside: Inside,
    irr: [AtomicU64; 4],
}

impl VcpuNotify {
    const fn new() -> Self {
        Self {
            host_apic_id: AtomicU32::new(0),
            sipi_vector: AtomicU32::new(u32::MAX),
            ldr: AtomicU32::new(0),
            polling: AtomicBool::new(false),
            seen_npt_gen: AtomicU64::new(u64::MAX),
            inside: Inside::new(),
            irr: [const { AtomicU64::new(0) }; 4],
        }
    }

    #[inline]
    fn raise_vector_local(&self, vec: u8) {
        let idx = (vec >> 6) as usize;
        let bit = 1u64 << (vec & 63);
        self.irr[idx].fetch_or(bit, Ordering::Release);
    }

    #[inline]
    fn raise_vector_pooled(&self, vec: u8) -> bool {
        let idx = (vec >> 6) as usize;
        let bit = 1u64 << (vec & 63);
        self.irr[idx].fetch_or(bit, Ordering::SeqCst);
        self.polling.load(Ordering::SeqCst)
    }

    #[inline]
    fn raise_vector_remote(&self, vec: u8) -> bool {
        let idx = (vec >> 6) as usize;
        let bit = 1u64 << (vec & 63);
        self.irr[idx].fetch_or(bit, Ordering::SeqCst);
        if self.polling.load(Ordering::SeqCst) {
            return true;
        }
        crate::smp::wake_ap(self.host_apic_id.load(Ordering::Acquire));
        false
    }

    #[inline]
    fn snapshot_irr(&self) -> [u64; 4] {
        [
            self.irr[0].load(Ordering::Acquire),
            self.irr[1].load(Ordering::Acquire),
            self.irr[2].load(Ordering::Acquire),
            self.irr[3].load(Ordering::Acquire),
        ]
    }

    #[inline]
    fn restore_irr(&self, irr: [u64; 4]) {
        for (slot, val) in self.irr.iter().zip(irr.iter()) {
            slot.store(*val, Ordering::Release);
        }
    }

    #[inline]
    fn snapshot_irr_if_nonempty(&self) -> Option<[u64; 4]> {
        let out = self.snapshot_irr();
        ((out[0] | out[1] | out[2] | out[3]) != 0).then_some(out)
    }

    #[inline]
    fn clear_vector(&self, vec: u8) {
        let idx = (vec >> 6) as usize;
        let bit = 1u64 << (vec & 63);
        self.irr[idx].fetch_and(!bit, Ordering::AcqRel);
    }

    #[inline]
    fn has_any_irr(&self) -> bool {
        (self.irr[0].load(Ordering::Acquire)
            | self.irr[1].load(Ordering::Acquire)
            | self.irr[2].load(Ordering::Acquire)
            | self.irr[3].load(Ordering::Acquire))
            != 0
    }
}

enum ProxyRequest {
    None,
    UsbNetTransfer {
        id: Binding,
        buf: *mut u8,
        len: usize,
        send: bool,
    },
    WindowGpuXrgbPresent {
        id: Binding,
        w: u32,
        h: u32,
        buf: *mut Vec<u8>,
    },
    VfsRpc {
        id: Binding,
        mem: *const GuestMemTable,
        cr3: u64,
        gva: u64,
        len: usize,
    },
}

struct BspVmProxy {
    app_slot_idx: Option<usize>,
    caller_lock: SpinMutex<()>,
    mailbox: ApBlkMailbox,
    caller_apic_id: AtomicU32,
    req: UnsafeCell<ProxyRequest>,
    reply_u64: UnsafeCell<u64>,
}

unsafe impl Sync for BspVmProxy {}
unsafe impl Send for BspVmProxy {}

impl BspVmProxy {
    fn new(slot: SmpSlot) -> Self {
        Self {
            app_slot_idx: match slot {
                SmpSlot::App(i) => Some(i),
                SmpSlot::GpuService => None,
            },
            caller_lock: SpinMutex::new(()),
            mailbox: ApBlkMailbox::new(),
            caller_apic_id: AtomicU32::new(0),
            req: UnsafeCell::new(ProxyRequest::None),
            reply_u64: UnsafeCell::new(0),
        }
    }

    #[inline]
    fn set_pending(&self, val: bool) {
        if let Some(i) = self.app_slot_idx {
            SMP_PROXY_PENDING[i].store(val, Ordering::Release);
        }
    }

    fn abort(&self) {
        self.mailbox.abort();
        self.set_pending(false);
    }

    fn call(&self, caller_apic_id: u32, req: ProxyRequest, stop: &AtomicBool) -> Option<u64> {
        let _guard = self.caller_lock.lock();
        if stop.load(Ordering::Acquire) || self.mailbox.is_aborted() {
            return None;
        }
        unsafe {
            *self.req.get() = req;
            *self.reply_u64.get() = 0;
        }
        self.caller_apic_id.store(caller_apic_id, Ordering::Release);
        if !self.mailbox.submit() {
            return None;
        }
        self.set_pending(true);
        crate::smp::wake_bsp();
        loop {
            // Once submitted, wait for BSP to either complete `service_once` or abort on
            // `DedicatedApGroupGuard::drop` so stack-owned request buffers stay alive for BSP.
            if let Some(ok) = self.mailbox.poll_result() {
                if !ok {
                    return None;
                }
                return Some(unsafe { *self.reply_u64.get() });
            }
            core::hint::spin_loop();
        }
    }

    fn service_once(&self) -> bool {
        if !self.mailbox.has_pending() {
            self.set_pending(false);
            return false;
        }
        let req = unsafe { core::mem::replace(&mut *self.req.get(), ProxyRequest::None) };
        let mut out_val = u64::MAX;
        match req {
            ProxyRequest::None => {}
            ProxyRequest::UsbNetTransfer { id, buf, len, send } => {
                let page = unsafe { core::slice::from_raw_parts_mut(buf, len) };
                if !send && crate::net::usb::is_owner(id) && !crate::net::usb::readable(id) {
                    crate::xhci::poll_transfers_only();
                }
                let res = crate::net::usb::transfer(id, page, send).map(|n| n as u64);
                if send && matches!(res, Some(n) if n > 0) {
                    crate::xhci::pump_usb_net();
                }
                if let Some(n) = res {
                    out_val = n;
                }
            }
            ProxyRequest::WindowGpuXrgbPresent { id, w, h, buf } => {
                let pixels = unsafe { &mut *buf };
                crate::live_window::import_xrgb(id, w, h, pixels);
                crate::live_window::publish(id, w, h, pixels);
                crate::boot_trace::maybe_record_first_app_pixel(id.surface);
                out_val = 0;
            }
            ProxyRequest::VfsRpc {
                id,
                mem,
                cr3,
                gva,
                len,
            } => {
                out_val = unsafe { handle_vfs_ro_hypercall(id, &*mem, cr3, gva, len) }
                    .unwrap_or(u64::MAX);
            }
        }
        unsafe {
            *self.reply_u64.get() = out_val;
        }
        self.set_pending(false);
        let _ = self.mailbox.complete(true);
        crate::smp::wake_ap(self.caller_apic_id.load(Ordering::Acquire));
        true
    }
}

struct BspPendingVfs {
    req: PooledVfsReq,
    max_payload: usize,
    out_magic: u32,
    ticket: RpcTicket,
    pending_reply: crate::vfs_ro::PendingStorageReply,
    completed: bool,
}

impl Drop for BspPendingVfs {
    fn drop(&mut self) {
        if !self.completed {
            crate::storage_bridge::cancel_vfs2_rpc(self.ticket);
        }
    }
}

fn wake_vcpu_mask(slot_idx: usize, mut mask: u8) {
    while mask != 0 {
        let v = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let _ = pool::wake_vm_vcpu(slot_idx, v);
    }
}

fn finish_pooled_vfs(slot_idx: usize, shared: &SmpShared<'_>, vcpu_id: u8, ret: u64) {
    let wake = {
        let mut ch = shared.pooled_vfs.lock();
        let wake = ch.complete(vcpu_id, ret);
        SMP_VFS_PENDING[slot_idx].store(ch.needs_bsp_poll(), Ordering::Release);
        wake
    };
    if wake {
        let _ = pool::wake_vm_vcpu(slot_idx, vcpu_id as usize);
    }
}

fn poll_pooled_vfs(
    slot_idx: usize,
    shared: &SmpShared<'_>,
    pending: &mut Option<BspPendingVfs>,
) -> bool {
    let mut progressed = false;

    if pending.is_none() {
        *pending = shared.handed_vfs.lock().take();
    }
    if pending.is_none() {
        let submitted = shared.pooled_vfs.lock().take_submitted();
        if let Some(req) = submitted {
            progressed = true;
            let Some(DecodedVfsHypercall {
                max_payload,
                reply_magic,
                decoded,
            }) = (unsafe {
                decode_vfs_ro_hypercall(req.binding, &shared.mem, req.cr3, req.gva, req.len)
            })
            else {
                finish_pooled_vfs(slot_idx, shared, req.vcpu_id, u64::MAX);
                return true;
            };
            match decoded {
                Err(status) => {
                    let reply = crate::vfs_ro::VfsReply {
                        op: 0,
                        status,
                        arg0: 0,
                        arg1: 0,
                        aux0: 0,
                        aux1: 0,
                        payload: Vec::new(),
                    };
                    let ret = unsafe {
                        write_vfs_ro_reply(
                            &shared.mem,
                            req.cr3,
                            req.gva,
                            max_payload,
                            reply_magic,
                            &reply,
                        )
                    }
                    .unwrap_or(u64::MAX);
                    finish_pooled_vfs(slot_idx, shared, req.vcpu_id, ret);
                    return true;
                }
                Ok((out_magic, vfs_req)) => {
                    let dispatch = crate::vfs_ro::prepare_rpc_v2(req.binding, vfs_req, max_payload);
                    match dispatch.run_local() {
                        crate::vfs_ro::DesktopDispatch::Reply(reply) => {
                            let ret = unsafe {
                                write_vfs_ro_reply(
                                    &shared.mem,
                                    req.cr3,
                                    req.gva,
                                    max_payload,
                                    out_magic,
                                    &reply,
                                )
                            }
                            .unwrap_or(u64::MAX);
                            finish_pooled_vfs(slot_idx, shared, req.vcpu_id, ret);
                            return true;
                        }
                        crate::vfs_ro::DesktopDispatch::Later { .. } => {
                            shared.pooled_vfs.lock().put_back(req);
                            return false;
                        }
                        crate::vfs_ro::DesktopDispatch::StorageService(fwd) => {
                            let op = fwd.opcode();
                            match fwd.submit(req.binding) {
                                Ok((ticket, pending_reply)) => {
                                    *pending = Some(BspPendingVfs {
                                        req,
                                        max_payload,
                                        out_magic,
                                        ticket,
                                        pending_reply,
                                        completed: false,
                                    });
                                }
                                Err(STATUS_NOT_SENT) => {
                                    shared.pooled_vfs.lock().put_back(req);
                                    return false;
                                }
                                Err(status) => {
                                    let reply = crate::vfs_ro::VfsReply {
                                        op,
                                        status,
                                        arg0: 0,
                                        arg1: 0,
                                        aux0: 0,
                                        aux1: 0,
                                        payload: Vec::new(),
                                    };
                                    let ret = unsafe {
                                        write_vfs_ro_reply(
                                            &shared.mem,
                                            req.cr3,
                                            req.gva,
                                            max_payload,
                                            out_magic,
                                            &reply,
                                        )
                                    }
                                    .unwrap_or(u64::MAX);
                                    finish_pooled_vfs(slot_idx, shared, req.vcpu_id, ret);
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if let Some(cur) = pending.as_mut()
        && let Some(res) = crate::storage_bridge::poll_guest_rpc(cur.ticket)
    {
        cur.completed = true;
        let mut cur = pending.take().expect("pending checked");
        if res == Err(STATUS_NOT_SENT) {
            shared.pooled_vfs.lock().put_back(cur.req);
            cur.pending_reply.not_sent();
            return progressed;
        }
        let reply = cur.pending_reply.finish(res);
        let ret = unsafe {
            write_vfs_ro_reply(
                &shared.mem,
                cur.req.cr3,
                cur.req.gva,
                cur.max_payload,
                cur.out_magic,
                &reply,
            )
        }
        .unwrap_or(u64::MAX);
        finish_pooled_vfs(slot_idx, shared, cur.req.vcpu_id, ret);
        progressed = true;
    }

    progressed
}

pub(crate) struct SmpDevices<'a> {
    pub pci_rt: Option<GpuPassthroughRuntime>,
    pub mmio_bus: MmioBus<'a>,
    pub uart: Uart16550,
    pub serial_out: Vec<u8>,
    pub pit: cranos_runtime::pit::Timer,
    pub last_tick: u64,
    pub pic_icw_step: u8,
    pub pic_has_icw4: bool,
    pub pic_vec_base: u8,
    pub pic_imr: u8,
    pub next_device_irq: usize,
    pub shutdown: Option<u64>,
    pub captured_snapshot_us: u64,
    pub window_presents: u32,
    pub window_rejected: u32,
    pub window_w: u32,
    pub window_h: u32,
    pub window_rgba: Vec<u8>,
    pub input_events: &'a [u64],
    pub event_cursor: usize,
    pub total_exits: u32,
    pub io_exits: u32,
    pub msr_exits: u32,
    pub cpuid_exits: u32,
    pub intr_exits: u32,
    pub mmio_exits: u32,
    pub exit_code: u64,
    pub exit_info1: u64,
    pub exit_info2: u64,
    pub guest_rax: u64,
    pub guest_rip: u64,
    pub guest_cr2: u64,
    pub guest_cr3: u64,
    pub guest_cr4: u64,
}

impl SmpDevices<'_> {
    fn pit_runs(&self) -> bool {
        self.pit.runs()
            && self.pic_icw_step == 0
            && self.pic_vec_base >= 0x20
            && self.pic_imr & 1 == 0
    }
}

pub(super) struct SmpShared<'a> {
    slot: SmpSlot,
    pooled_slot: Option<usize>,
    mem: Arc<GuestMemTable>,
    sparse_vm_id: Option<SparseVmId>,
    vcpu_count: u8,
    npt_root_pa: u64,
    iopm_pa: u64,
    msrpm_pa: u64,
    tsc_hz: u64,
    pub(crate) window: Option<Window>,
    pub(crate) surface: Option<Binding>,
    start: Arc<StartRecord>,
    pub(crate) direct_gpu: bool,
    pub(crate) gpu_service_ctrl: bool,
    pub(crate) storage_service: Option<&'static Service>,
    pub(crate) has_gpu_ctrl: bool,
    pub(crate) venus_grant: Option<crate::gpu_bridge::VenusGuestInfo>,
    // Drop order matches `svm.rs`: `devices` (`pci_rt`) drops before `npt`.
    pub(crate) devices: SpinMutex<SmpDevices<'a>>,
    pub(crate) npt: SpinMutex<Option<NptTable>>,
    pub(crate) demand_bitmap: Option<Arc<DemandRamBitmap>>,
    pub(crate) cow_bitmap: Option<Arc<DemandRamBitmap>>,
    npt_gen: Changes,
    has_deferred_frees: AtomicBool,
    deferred_frees: SpinMutex<Vec<(u64, u64)>>,
    pub(crate) vcpu0_pit_runs: AtomicBool,
    pub(crate) vcpu0_dev_irq_hint: AtomicBool,
    blk_wait: ReplyWait,
    pub(crate) stop: AtomicBool,
    pub(crate) memory_wait: AtomicBool,
    memory_wait_parked: ParkedVcpuMask,
    pub(crate) live_vcpus: AtomicU32,
    pub(crate) cow_active: AtomicBool,
    pub(crate) snapshot_freeze: AtomicBool,
    snapshot_req_vcpu: AtomicU32,
    snapshot_req_cookie_gva: AtomicU64,
    snapshot_req_flags: AtomicU64,
    snapshot_req_cr3: AtomicU64,
    snapshot_req_next_rip: AtomicU64,
    notify: [VcpuNotify; MAX_VM_VCPUS],
    proxy: BspVmProxy,
    pooled_vfs: SpinMutex<PooledVfsChannel>,
    handed_vfs: SpinMutex<Option<BspPendingVfs>>,
}

impl<'a> SmpShared<'a> {
    fn has_picture(&self, surface: u64) {
        crate::boot_trace::maybe_record_first_app_pixel(surface);
        // Nobody waits for a program that CranOS prepares.
        if self.start.mark(Step::Picture, crate::cpu::now_nanos)
            && !crate::live_window::is_hidden(surface)
        {
            for line in self.start.lines() {
                crate::kprintln!("[start] {line}");
            }
        }
    }

    #[inline]
    fn is_stopping_or_frozen(&self) -> bool {
        self.stop.load(Ordering::Acquire) || self.snapshot_freeze.load(Ordering::Acquire)
    }

    #[inline]
    fn can_pause_for_memory(&self) -> bool {
        let hidden = self
            .surface
            .is_some_and(|id| crate::live_window::is_hidden(id.surface));
        MemoryWaitEligibility {
            is_app_slot: matches!(self.slot, SmpSlot::App(_)),
            has_surface: self.surface.is_some(),
            hidden,
            has_sparse_ram: self.sparse_vm_id.is_some(),
            is_infra_service: self.gpu_service_ctrl || self.storage_service.is_some(),
        }
        .can_pause()
    }

    fn request_memory_pause(&self) {
        if let SmpSlot::App(slot_idx) = self.slot {
            SMP_APP_WAITS_MEMORY[slot_idx].store(true, Ordering::Release);
        }
        let was_waiting = self.memory_wait.swap(true, Ordering::SeqCst);
        crate::smp::wake_bsp();
        if !was_waiting {
            self.wake_all_aps();
        }
    }

    #[inline]
    pub(super) fn is_snapshot_frozen(&self) -> bool {
        self.snapshot_freeze.load(Ordering::Acquire)
    }

    #[inline]
    fn exit_stats(&self) -> &'static AtomicExitStats {
        match self.slot {
            SmpSlot::App(_) => &SMP_EXIT_STATS,
            SmpSlot::GpuService => &SMP_SVC_EXIT_STATS,
        }
    }

    #[inline]
    fn alloc_sparse_frame(&self) -> Option<u64> {
        self.sparse_vm_id.and_then(mem::alloc_sparse_guest_frame)
    }

    #[inline]
    fn free_sparse_frame(&self, hpa: u64) {
        if let Some(id) = self.sparse_vm_id {
            let _ = mem::free_sparse_guest_frame(id, hpa);
        }
    }

    fn ns_since(&self, began: u64) -> u64 {
        // SAFETY: the instruction only reads the clock of this processor.
        self.ns_between(began, unsafe { core::arch::x86_64::_rdtsc() })
    }

    fn ns_between(&self, began: u64, ended: u64) -> u64 {
        ended.saturating_sub(began).saturating_mul(1000) / (self.tsc_hz / 1_000_000).max(1)
    }

    fn ensure_ram_mapped(&self, gpa: u64, len: usize) -> bool {
        if self.cow_active.load(Ordering::Acquire) {
            // Check CoW BEFORE demand (matching `reclaim_demand_chunk`'s demand -> fence -> CoW
            // clear order) so private writable chunks take a lock-free fast path without missing
            // a concurrent reclaim.
            let need_cow = self
                .cow_bitmap
                .as_ref()
                .is_some_and(|cbm| cbm.any_in_range_mapped(gpa, len));
            let need_demand = self
                .demand_bitmap
                .as_ref()
                .is_some_and(|bm| !bm.is_range_mapped(gpa, len));
            if !need_cow && !need_demand {
                return true;
            }
            let began = unsafe { core::arch::x86_64::_rdtsc() };
            let done = self.npt.lock().as_mut().is_some_and(|npt| {
                npt.ensure_ram_range_writable_with(
                    gpa,
                    len,
                    || self.alloc_sparse_frame(),
                    || _ = self.leave_old_pages(),
                )
                .is_ok()
            });
            self.start
                .part(if need_cow { Part::Copy } else { Part::Empty }, || {
                    self.ns_since(began)
                });
            return done;
        }
        if let Some(ref bm) = self.demand_bitmap
            && !bm.is_range_mapped(gpa, len)
        {
            let began = unsafe { core::arch::x86_64::_rdtsc() };
            let done = self.npt.lock().as_mut().is_some_and(|npt| {
                npt.ensure_ram_range_mapped_with(gpa, len, || self.alloc_sparse_frame())
                    .is_ok()
            });
            self.start.part(Part::Empty, || self.ns_since(began));
            return done;
        }
        true
    }

    unsafe fn ensure_gva_range_writable(&self, cr3: u64, gva: u64, len: usize) {
        if len == 0 || !self.cow_active.load(Ordering::Acquire) {
            return;
        }
        let mut off = 0usize;
        while off < len {
            let Some(cur) = gva.checked_add(off as u64) else {
                break;
            };
            let page_rem = 0x1000usize - ((cur as usize) & 0xFFF);
            let chunk = (len - off).min(page_rem);
            if let Some(gpa) = unsafe { crate::svm_mmio::translate_gva(&self.mem, cr3, cur) } {
                self.ensure_ram_mapped(gpa, chunk);
            }
            off += chunk;
        }
    }

    fn leave_old_pages(&self) -> u64 {
        let processors = &self.notify[..self.vcpu_count as usize];
        // SAFETY: the instruction only reads the clock of this processor.
        let clock = || unsafe { core::arch::x86_64::_rdtsc() };
        let began = clock();
        let change = self.npt_gen.leave_old(
            processors.iter().map(|processor| &processor.inside),
            |index| {
                crate::smp::wake_ap(processors[index].host_apic_id.load(Ordering::Acquire));
            },
        );
        PAGE_WAITS.record(clock().saturating_sub(began));
        change
    }

    unsafe fn leave_old_pages_from(
        &self,
        vcpu_id: u8,
        vmcb: u64,
        flush: u8,
        vmcb_clean: &mut u32,
        local_npt_gen: &mut u64,
    ) {
        unsafe { wr_u8(vmcb, VMCB_TLB_CONTROL, flush) };
        *vmcb_clean &= !VMCB_CLEAN_NP;
        *local_npt_gen = self.leave_old_pages();
        self.notify[vcpu_id as usize]
            .seen_npt_gen
            .store(*local_npt_gen, Ordering::Release);
    }

    fn defer_sparse_frees(&self, required_npt_gen: u64, hpas: &[u64]) {
        if self.sparse_vm_id.is_none() || hpas.is_empty() {
            return;
        }
        {
            let mut q = self.deferred_frees.lock();
            for &hpa in hpas {
                q.push((required_npt_gen, hpa));
            }
            self.has_deferred_frees.store(true, Ordering::SeqCst);
        }
        if self.pooled_slot.is_none() {
            // A processor with its own core keeps its slice while it sleeps. It must see the change first.
            self.wake_all_aps();
        }
        self.drain_deferred_frees();
    }

    fn drain_deferred_frees(&self) {
        let Some(vm_id) = self.sparse_vm_id else {
            return;
        };
        let mut min_seen = u64::MAX;
        for i in 0..self.vcpu_count {
            let s = self.notify[i as usize].seen_npt_gen.load(Ordering::SeqCst);
            if s < min_seen {
                min_seen = s;
            }
        }
        let mut q = self.deferred_frees.lock();
        if q.is_empty() {
            self.has_deferred_frees.store(false, Ordering::Release);
            return;
        }
        let mut i = 0;
        while i < q.len() {
            if q[i].0 <= min_seen {
                let (_, hpa) = q.swap_remove(i);
                mem::free_sparse_guest_frame(vm_id, hpa);
            } else {
                i += 1;
            }
        }
        if q.is_empty() {
            self.has_deferred_frees.store(false, Ordering::Release);
        }
    }

    fn wake_all_aps(&self) {
        if let Some(slot_idx) = self.pooled_slot {
            pool::wake_running_vm_vcpus(slot_idx, None);
            crate::smp::wake_bsp();
        } else {
            for i in 0..self.vcpu_count {
                crate::smp::wake_ap(self.notify[i as usize].host_apic_id.load(Ordering::Acquire));
            }
        }
    }

    fn wake_vcpu0(&self, sender_vcpu: u8, local_exits: &mut LocalExitCounts) {
        if sender_vcpu != 0 && !self.wake_vcpu0_from_host() {
            local_exits.inc(ExitStat::IpiSkipped);
        }
    }

    fn note_pit(&self, dev: &SmpDevices<'_>, sender_vcpu: u8, local_exits: &mut LocalExitCounts) {
        let runs = dev.pit_runs();
        if !self.vcpu0_pit_runs.swap(runs, Ordering::SeqCst) && runs {
            self.wake_vcpu0(sender_vcpu, local_exits);
        }
    }

    fn wake_vcpu0_from_host(&self) -> bool {
        if self.notify[0].polling.load(Ordering::SeqCst) {
            return false;
        }
        if let Some(slot_idx) = self.pooled_slot {
            let _ = pool::wake_vm_vcpu(slot_idx, 0);
        } else {
            crate::smp::wake_ap(self.notify[0].host_apic_id.load(Ordering::Acquire));
        }
        true
    }

    fn has_blk_reply(&self) -> bool {
        (match self.slot {
            SmpSlot::App(i) => {
                SMP_APP_BLK_CHANNELS[i].has_reply() || SMP_APP_VOL_CHANNELS[i].has_reply()
            }
            SmpSlot::GpuService => crate::svm::AP_GPU_BLK_CHANNEL.has_reply(),
        }) || self
            .storage_service
            .is_some_and(|service| service.disks.has_reply())
    }

    fn has_free_blk_reply(&self) -> bool {
        self.blk_wait.is_free(self.has_blk_reply())
    }

    fn wait_for_disk(&self, gpa: u64, channel: &ApBlkChannel) {
        channel.wait(
            &self.blk_wait,
            || {
                self.stop.load(Ordering::Acquire)
                    || self.snapshot_freeze.load(Ordering::Acquire)
                    || self.memory_wait.load(Ordering::Acquire)
            },
            || self.has_blk_reply(),
            || {
                let mut dev = self.devices.lock();
                self.pump_blk(&mut dev, true);
                dev.mmio_bus.fast_reply(gpa).is_some()
            },
        );
    }

    fn pump_blk(&self, dev: &mut SmpDevices<'_>, start: bool) -> bool {
        let mut ensure_ram = |gpa: u64, len: usize| {
            self.ensure_ram_mapped(gpa, len);
        };
        unsafe { dev.mmio_bus.pump_blk(start, &self.mem, &mut ensure_ram) }
    }

    fn complete_blk(&self) {
        if let Some(mut dev) = self.devices.try_lock() {
            self.pump_blk(&mut dev, true);
            let mut peek = dev.next_device_irq;
            if pending_device_irq(&dev.mmio_bus, dev.pic_imr, &mut peek).is_none() {
                return;
            }
        }
        self.vcpu0_dev_irq_hint.store(true, Ordering::SeqCst);
        self.wake_vcpu0_from_host();
    }

    fn dispatch_icr(&self, sender: u8, action: IcrAction, local_exits: &mut LocalExitCounts) {
        match action {
            IcrAction::None | IcrAction::Init { .. } => {}
            IcrAction::Sipi { dest, vector } => {
                for target in 1..self.vcpu_count {
                    if self.matches_dest(target, dest, sender) {
                        let slot = &self.notify[target as usize];
                        if slot
                            .sipi_vector
                            .compare_exchange(
                                u32::MAX,
                                vector as u32,
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            )
                            .is_ok()
                        {
                            if let Some(slot_idx) = self.pooled_slot {
                                pool::deliver_vm_sipi(slot_idx, target as usize);
                            } else {
                                crate::smp::wake_ap(slot.host_apic_id.load(Ordering::Acquire));
                            }
                        }
                    }
                }
            }
            IcrAction::Fixed { dest, vector } => {
                for target in 0..self.vcpu_count {
                    if self.matches_dest(target, dest, sender) {
                        if target == sender {
                            self.notify[target as usize].raise_vector_local(vector);
                        } else if let Some(slot_idx) = self.pooled_slot {
                            if self.notify[target as usize].raise_vector_pooled(vector) {
                                local_exits.inc(ExitStat::IpiSkipped);
                            } else {
                                let _ = pool::wake_vm_vcpu(slot_idx, target as usize);
                            }
                        } else if self.notify[target as usize].raise_vector_remote(vector) {
                            local_exits.inc(ExitStat::IpiSkipped);
                        }
                    }
                }
            }
            IcrAction::Nmi { dest } => {
                for target in 0..self.vcpu_count {
                    if target != sender && self.matches_dest(target, dest, sender) {
                        if let Some(slot_idx) = self.pooled_slot {
                            let _ = pool::wake_vm_vcpu(slot_idx, target as usize);
                        } else {
                            crate::smp::wake_ap(
                                self.notify[target as usize]
                                    .host_apic_id
                                    .load(Ordering::Acquire),
                            );
                        }
                    }
                }
            }
        }
    }

    fn matches_dest(&self, target: u8, dest: IpiDest, sender: u8) -> bool {
        match dest {
            IpiDest::Physical(id) => id == 0xFF || id == target,
            IpiDest::Logical(mask) => {
                ((self.notify[target as usize].ldr.load(Ordering::Acquire) >> 24) as u8 & mask) != 0
            }
            IpiDest::LogicalX2(mask) => VirtualLapic::matches_x2apic_logical(target, mask),
            IpiDest::SelfOnly => target == sender,
            IpiDest::AllIncludingSelf => true,
            IpiDest::AllExcludingSelf => target != sender,
        }
    }
}

struct VcpuRunner {
    shared: *const SmpShared<'static>,
    vcpu_id: u8,
    host_apic_id: u32,
    pages: VcpuDmaPages,
    entry_gpa: u64,
    initial_rsi: u64,
    initial_rsp: u64,
}

unsafe impl Send for VcpuRunner {}

struct DedicatedApGroupGuard<'s, 'a> {
    handles: Vec<ApHandle>,
    shared: &'s SmpShared<'a>,
}

impl Drop for DedicatedApGroupGuard<'_, '_> {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.memory_wait.store(false, Ordering::SeqCst);
        match self.shared.slot {
            SmpSlot::App(i) => {
                SMP_APP_BLK_CHANNELS[i].abort();
                SMP_APP_VOL_CHANNELS[i].abort();
                self.shared.proxy.abort();
            }
            SmpSlot::GpuService => {
                crate::svm::AP_GPU_BLK_CHANNEL.abort();
            }
        }
        self.shared.wake_all_aps();
        let mut spins = 0u32;
        while !self.handles.iter().all(|&h| crate::smp::is_ap_done(h)) {
            spins = spins.wrapping_add(1);
            if (spins & 0x3FFF) == 0 {
                self.shared.wake_all_aps();
            }
            core::hint::spin_loop();
        }
        for &h in &self.handles {
            crate::smp::release_dedicated_ap_handle(h);
        }
        match self.shared.slot {
            SmpSlot::App(i) => {
                crate::gpu_bridge::set_smp_client_wake_apic(i, None);
            }
            SmpSlot::GpuService => {
                crate::gpu_bridge::set_service_wake_apic(None);
                crate::gpu_bridge::set_service_dedicated_ap(false);
            }
        }
        release_smp_slot_for(self.shared.slot);
    }
}

struct PooledVmGuard<'s, 'a> {
    slot_idx: usize,
    shared: &'s SmpShared<'a>,
}

impl Drop for PooledVmGuard<'_, '_> {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.memory_wait.store(false, Ordering::SeqCst);
        SMP_APP_BLK_CHANNELS[self.slot_idx].abort();
        SMP_APP_VOL_CHANNELS[self.slot_idx].abort();
        if let Some(service) = self.shared.storage_service {
            service.disks.abort();
        }
        self.shared.proxy.abort();
        let vfs_wakes = self.shared.pooled_vfs.lock().abort();
        SMP_VFS_PENDING[self.slot_idx].store(false, Ordering::Release);
        wake_vcpu_mask(self.slot_idx, vfs_wakes);
        pool::stop_and_detach_pooled_vm(self.slot_idx);
        // No processor of the guest runs any more. A request that nobody took ends here.
        drop(self.shared.handed_vfs.lock().take());
        crate::gpu_bridge::set_smp_client_wake_apic(self.slot_idx, None);
        release_smp_slot_for(self.shared.slot);
    }
}

unsafe fn init_vmcb_64_bsp(
    v: u64,
    shared: &SmpShared<'_>,
    entry_gpa: u64,
    initial_rsp: u64,
    intercept_xsetbv: bool,
    asid: u32,
) {
    unsafe {
        core::ptr::write_bytes(v as *mut u8, 0, 4096);
        wr_u32(v, VMCB_INTERCEPT_EXCEPTIONS, 1 << 8);
        wr_u32(v, VMCB_INTERCEPT_MISC1, BASE_MISC1_INTERCEPTS);
        wr_u32(
            v,
            VMCB_INTERCEPT_MISC2,
            (1 << 0)
                | (1 << 1)
                | if intercept_xsetbv {
                    INTERCEPT_XSETBV
                } else {
                    0
                },
        );
        wr_u32(v, VMCB_INT_CTL, V_INTR_MASKING);
        wr_u64(v, VMCB_IOPM_BASE_PA, shared.iopm_pa);
        wr_u64(v, VMCB_MSRPM_BASE_PA, shared.msrpm_pa);
        wr_u32(v, VMCB_GUEST_ASID, asid.max(1));
        wr_u8(v, VMCB_TLB_CONTROL, 1);
        wr_u64(v, VMCB_NP_ENABLE, 1);
        wr_u64(v, VMCB_N_CR3, shared.npt_root_pa);

        // Linux GDT was written at GPA 0x1800 (`0x10` = 64-bit code, `0x18` = data).
        write_seg(v, SAVE_ES, 0x18, 0x0093, 0xFFFF_FFFF, 0);
        write_seg(v, SAVE_CS, 0x10, 0x029B, 0xFFFF_FFFF, 0);
        write_seg(v, SAVE_SS, 0x18, 0x0093, 0xFFFF_FFFF, 0);
        write_seg(v, SAVE_DS, 0x18, 0x0093, 0xFFFF_FFFF, 0);
        write_seg(v, SAVE_GDTR, 0, 0, 0x1F, 0x1800);
        write_seg(v, SAVE_IDTR, 0, 0, 0, 0);
        wr_u8(v, SAVE_CPL, 0);
        wr_u64(v, SAVE_EFER, EFER_SVME | EFER_NXE | EFER_LMA | EFER_LME);
        wr_u64(v, SAVE_CR4, (1 << 10) | (1 << 9) | (1 << 5) | (1 << 4));
        wr_u64(v, SAVE_CR3, 0x2000);
        wr_u64(v, SAVE_CR0, (1 << 31) | (1 << 4) | 1);
        wr_u64(v, SAVE_DR7, 0x0400);
        wr_u64(v, SAVE_DR6, 0xFFFF_0FF0);
        wr_u64(v, SAVE_RFLAGS, 0x0002);
        wr_u64(v, SAVE_RIP, entry_gpa);
        wr_u64(v, SAVE_RSP, initial_rsp);
        wr_u64(v, SAVE_RAX, 0);
        wr_u64(v, SAVE_G_PAT, 0x0007_0406_0007_0406);
    }
}

unsafe fn init_vmcb_real_mode_sipi(
    v: u64,
    shared: &SmpShared<'_>,
    sipi_vector: u8,
    intercept_xsetbv: bool,
    asid: u32,
) {
    unsafe {
        core::ptr::write_bytes(v as *mut u8, 0, 4096);
        wr_u32(v, VMCB_INTERCEPT_EXCEPTIONS, 1 << 8);
        wr_u32(v, VMCB_INTERCEPT_MISC1, BASE_MISC1_INTERCEPTS);
        wr_u32(
            v,
            VMCB_INTERCEPT_MISC2,
            (1 << 0)
                | (1 << 1)
                | if intercept_xsetbv {
                    INTERCEPT_XSETBV
                } else {
                    0
                },
        );
        wr_u32(v, VMCB_INT_CTL, V_INTR_MASKING);
        wr_u64(v, VMCB_IOPM_BASE_PA, shared.iopm_pa);
        wr_u64(v, VMCB_MSRPM_BASE_PA, shared.msrpm_pa);
        wr_u32(v, VMCB_GUEST_ASID, asid.max(1));
        wr_u8(v, VMCB_TLB_CONTROL, 1);
        wr_u64(v, VMCB_NP_ENABLE, 1);
        wr_u64(v, VMCB_N_CR3, shared.npt_root_pa);

        let cs_sel = (sipi_vector as u16) << 8;
        let cs_base = (sipi_vector as u64) << 12;
        write_seg(v, SAVE_CS, cs_sel, 0x009B, 0xFFFF, cs_base);
        write_seg(v, SAVE_ES, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_SS, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_DS, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_FS, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_GS, 0, 0x0093, 0xFFFF, 0);
        write_seg(v, SAVE_GDTR, 0, 0, 0xFFFF, 0);
        write_seg(v, SAVE_LDTR, 0, 0x0082, 0xFFFF, 0);
        write_seg(v, SAVE_IDTR, 0, 0, 0xFFFF, 0);
        write_seg(v, SAVE_TR, 0, 0x008B, 0xFFFF, 0);
        wr_u8(v, SAVE_CPL, 0);
        wr_u64(v, SAVE_EFER, EFER_SVME);
        wr_u64(v, SAVE_CR4, 0);
        wr_u64(v, SAVE_CR3, 0);
        wr_u64(v, SAVE_CR0, 0x0010); // ET=1, real mode (PE=0, PG=0)
        wr_u64(v, SAVE_DR7, 0x0400);
        wr_u64(v, SAVE_DR6, 0xFFFF_0FF0);
        wr_u64(v, SAVE_RFLAGS, 0x0002);
        wr_u64(v, SAVE_RIP, 0);
        wr_u64(v, SAVE_RSP, 0);
        wr_u64(v, SAVE_RAX, 0);
        wr_u64(v, SAVE_G_PAT, 0x0007_0406_0007_0406);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ApHostTimer {
    Periodic1ms,
    Oneshot {
        deadline_tsc: Option<u64>,
        horizon_ms: u32,
        expired_possible: bool,
    },
}

const HALTED_SLEEP_MS: u32 = 100;

#[derive(Clone, Copy)]
struct ApTimerFlags {
    need_1ms_poll: bool,
    halted: bool,
    pooled_preempt_cap: bool,
}

fn sync_ap_host_timer(
    vlapic: &VirtualLapic,
    now_tsc: u64,
    tsc_hz: u64,
    host_ticks_per_ms: u32,
    flags: ApTimerFlags,
    host_timer: &mut ApHostTimer,
) {
    let ApTimerFlags {
        need_1ms_poll,
        halted,
        pooled_preempt_cap,
    } = flags;
    let max_horizon_ms = if need_1ms_poll {
        1
    } else if halted {
        HALTED_SLEEP_MS
    } else if pooled_preempt_cap {
        2
    } else {
        4
    };
    let cap_ms = if need_1ms_poll {
        1
    } else if halted {
        HALTED_SLEEP_MS
    } else if pooled_preempt_cap {
        2
    } else {
        16
    };
    if let Some(deadline) = vlapic.next_timer_deadline()
        && let Some(rem) = vlapic.remaining_timer_cycles(now_tsc)
        && let Some(ticks) =
            cranos_runtime::vlapic::oneshot_host_lapic_ticks(rem, tsc_hz, host_ticks_per_ms, cap_ms)
    {
        let desired = ApHostTimer::Oneshot {
            deadline_tsc: Some(deadline),
            horizon_ms: cap_ms,
            expired_possible: false,
        };
        if *host_timer != desired {
            crate::smp::arm_ap_oneshot_timer_ticks(ticks);
            *host_timer = desired;
        }
        return;
    }
    if !need_1ms_poll && host_ticks_per_ms > 0 {
        let desired = ApHostTimer::Oneshot {
            deadline_tsc: None,
            horizon_ms: max_horizon_ms,
            expired_possible: false,
        };
        if *host_timer != desired {
            crate::smp::arm_ap_oneshot_timer_ticks(
                host_ticks_per_ms.saturating_mul(max_horizon_ms).max(1),
            );
            *host_timer = desired;
        }
        return;
    }
    if *host_timer != ApHostTimer::Periodic1ms {
        crate::smp::restore_ap_periodic_timer();
        *host_timer = ApHostTimer::Periodic1ms;
    }
}

#[inline]
unsafe fn arm_vintr(v: u64, vec: u8, vintr_armed: &mut bool, vmcb_clean: &mut u32) {
    if !*vintr_armed {
        unsafe {
            wr_u32(v, VMCB_INT_CTL, V_IRQ_ARM);
            wr_u8(v, VMCB_INT_CTL + 4, vec);
            wr_u32(
                v,
                VMCB_INTERCEPT_MISC1,
                BASE_MISC1_INTERCEPTS | INTERCEPT_VINTR,
            );
        }
        *vintr_armed = true;
        *vmcb_clean &= !(VMCB_CLEAN_INTERCEPTS | VMCB_CLEAN_TPR_IRQ);
    }
}

#[inline]
unsafe fn clear_vintr(v: u64, vintr_armed: &mut bool, vmcb_clean: &mut u32) {
    if *vintr_armed {
        unsafe {
            wr_u32(v, VMCB_INT_CTL, V_INTR_MASKING);
            wr_u32(v, VMCB_INTERCEPT_MISC1, BASE_MISC1_INTERCEPTS);
        }
        *vintr_armed = false;
        *vmcb_clean &= !(VMCB_CLEAN_INTERCEPTS | VMCB_CLEAN_TPR_IRQ);
    }
}

pub(super) struct ApHostContext {
    pub(super) host_apic_id: u32,
    pub(super) hsave_pa: u64,
    pub(super) host_vmcb_pa: u64,
    pub(super) host_fx: XsaveState,
    pub(super) host_xsave: Option<crate::svm::HostXsaveCaps>,
    pub(super) host_ticks_per_ms: u32,
    pub(super) host_timer: ApHostTimer,
    pub(super) last_vmcb_pa: u64,
    pub(super) vmcb_clean_supported: bool,
    pub(super) flush_by_asid: bool,
    pub(super) policy_epoch: u64,
}

#[derive(Clone, Copy)]
struct SnapshotVcpuRestore {
    capture_tsc: u64,
    capture_hz: u64,
    now_tsc: u64,
    intercept_xsetbv: bool,
}

pub(super) struct VcpuExecContext {
    pub(super) vcpu_id: u8,
    pub(super) vmcb_pa: u64,
    pub(super) asid: u32,
    vmcb_asid: u32,
    last_host_apic_id: u32,
    pub(super) initialized: bool,
    pub(super) force_tlb_flush: bool,
    entry_gpa: u64,
    initial_rsi: u64,
    initial_rsp: u64,
    regs: GuestRegs,
    guest_fx: XsaveState,
    guest_xcr0: u64,
    vlapic: VirtualLapic,
    apic_base: u64,
    local_npt_gen: u64,
    halted: bool,
    waiting_pooled_vfs: bool,
    vintr_armed: bool,
    vmcb_clean: u32,
    local_exits: LocalExitCounts,
    halt_poll: HaltPollState,
    present_buf: Vec<u8>,
}

impl VcpuExecContext {
    fn new(
        vcpu_id: u8,
        vmcb_pa: u64,
        asid: u32,
        entry_gpa: u64,
        initial_rsi: u64,
        initial_rsp: u64,
        tsc_hz: u64,
    ) -> Self {
        let mut regs = GuestRegs::default();
        if vcpu_id == 0 {
            regs.rsi = initial_rsi;
        }
        let mut vlapic = VirtualLapic::new(vcpu_id, tsc_hz);
        // Pre-enable x2APIC on guest vCPU 0 (like modern x2APIC firmware handoff) so Linux
        // `check_x2apic()` activates `x2apic_phys` directly without requiring an IOMMU IR table,
        // replacing NPF xAPIC MMIO walks with single-instruction MSR EOI/ICR/timer exits.
        // Secondary vCPUs reset in xAPIC mode on SIPI and switch to x2APIC via `MSR 0x1B` in
        // Linux `x2apic_setup()`.
        let apic_base: u64 = if vcpu_id == 0 {
            vlapic.set_x2apic(true);
            0xFEE0_0000 | APIC_BASE_EN | APIC_BASE_EXTD | 0x100
        } else {
            0xFEE0_0000 | APIC_BASE_EN
        };
        Self {
            vcpu_id,
            vmcb_pa,
            asid: asid.max(1),
            vmcb_asid: 0,
            last_host_apic_id: u32::MAX,
            initialized: false,
            force_tlb_flush: false,
            entry_gpa,
            initial_rsi,
            initial_rsp,
            regs,
            guest_fx: XsaveState::reset_default(),
            guest_xcr0: 1,
            vlapic,
            apic_base,
            local_npt_gen: 0,
            halted: false,
            waiting_pooled_vfs: false,
            vintr_armed: false,
            vmcb_clean: 0,
            local_exits: LocalExitCounts::default(),
            halt_poll: HaltPollState::new(tsc_hz, HALT_POLL_START_US, HALT_POLL_MAX_US),
            present_buf: Vec::new(),
        }
    }

    unsafe fn ensure_initialized(
        &mut self,
        shared: &SmpShared<'_>,
        intercept_xsetbv: bool,
    ) -> bool {
        if self.initialized {
            return true;
        }
        if self.vcpu_id == 0 {
            self.regs.rsi = self.initial_rsi;
            unsafe {
                init_vmcb_64_bsp(
                    self.vmcb_pa,
                    shared,
                    self.entry_gpa,
                    self.initial_rsp,
                    intercept_xsetbv,
                    self.asid,
                );
            }
        } else {
            let sipi = shared.notify[self.vcpu_id as usize]
                .sipi_vector
                .load(Ordering::Acquire);
            if sipi == u32::MAX {
                return false;
            }
            unsafe {
                init_vmcb_real_mode_sipi(
                    self.vmcb_pa,
                    shared,
                    sipi as u8,
                    intercept_xsetbv,
                    self.asid,
                );
            }
        }
        self.local_npt_gen = shared.npt_gen.newest();
        self.vmcb_asid = self.asid.max(1);
        self.vmcb_clean = 0;
        self.initialized = true;
        true
    }

    unsafe fn from_snapshot(
        vcpu_id: u8,
        vmcb_pa: u64,
        asid: u32,
        shared: &SmpShared<'_>,
        vc_snap: &VcpuSnapshot,
        smp_meta: Option<&SmpVcpuSnapshot>,
        restore: SnapshotVcpuRestore,
    ) -> Self {
        let SnapshotVcpuRestore {
            capture_tsc,
            capture_hz,
            now_tsc,
            intercept_xsetbv,
        } = restore;
        let mut ctx = Self::new(vcpu_id, vmcb_pa, asid, 0, 0, 0, shared.tsc_hz);
        let initialized = smp_meta.map_or(vcpu_id == 0, |m| m.initialized);
        if !initialized {
            return ctx;
        }
        unsafe {
            core::ptr::write_bytes(vmcb_pa as *mut u8, 0, 4096);
            wr_u32(vmcb_pa, VMCB_INTERCEPT_EXCEPTIONS, 1 << 8);
            wr_u32(vmcb_pa, VMCB_INTERCEPT_MISC1, BASE_MISC1_INTERCEPTS);
            wr_u32(
                vmcb_pa,
                VMCB_INTERCEPT_MISC2,
                (1 << 0)
                    | (1 << 1)
                    | if intercept_xsetbv {
                        INTERCEPT_XSETBV
                    } else {
                        0
                    },
            );
            wr_u32(vmcb_pa, VMCB_INT_CTL, V_INTR_MASKING);
            wr_u64(vmcb_pa, VMCB_IOPM_BASE_PA, shared.iopm_pa);
            wr_u64(vmcb_pa, VMCB_MSRPM_BASE_PA, shared.msrpm_pa);
            wr_u32(vmcb_pa, VMCB_GUEST_ASID, asid.max(1));
            wr_u8(vmcb_pa, VMCB_TLB_CONTROL, 1);
            wr_u64(vmcb_pa, VMCB_NP_ENABLE, 1);
            wr_u64(vmcb_pa, VMCB_N_CR3, shared.npt_root_pa);
            crate::guest_clock::resume(vmcb_pa, capture_tsc, capture_hz, now_tsc);
            crate::vm_snapshot_host::restore_vcpu_to_vmcb_full(
                vmcb_pa,
                vc_snap,
                &mut ctx.regs,
                &mut ctx.guest_fx,
                &mut ctx.guest_xcr0,
            );
        }
        if let Some(meta) = smp_meta {
            ctx.apic_base = meta.apic_base;
            ctx.halted = meta.halted && !meta.capturing;
            ctx.vlapic.restore_state(
                &VlapicState {
                    x2apic: meta.x2apic,
                    tpr: meta.lapic.tpr,
                    ldr: meta.lapic.ldr,
                    dfr: meta.lapic.dfr,
                    svr: meta.lapic.svr,
                    icr_lo: meta.lapic.icr_lo,
                    icr_hi: meta.lapic.icr_hi,
                    lvt: meta.lapic.lvt,
                    timer_init: meta.lapic.timer_init,
                    timer_dcr: meta.lapic.timer_dcr,
                    timer_remaining_tsc: meta.timer_remaining_tsc,
                    timer_period_tsc: meta.timer_period_tsc,
                    isr: meta.isr,
                },
                now_tsc,
            );
        }
        ctx.local_npt_gen = shared.npt_gen.newest();
        ctx.vmcb_asid = ctx.asid.max(1);
        ctx.vmcb_clean = 0;
        ctx.initialized = true;
        ctx
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum VcpuSliceResult {
    Preempted,
    Halted { deadline_tsc: Option<u64> },
    Exited,
}

pub(super) unsafe fn run_vcpu_slice(
    vc: &mut VcpuExecContext,
    shared: &SmpShared<'_>,
    ap: &mut ApHostContext,
    pool_ap_idx: Option<usize>,
) -> VcpuSliceResult {
    let vcpu_id = vc.vcpu_id;
    let notify = &shared.notify[vcpu_id as usize];
    let host_xsave = ap.host_xsave;
    if !unsafe { vc.ensure_initialized(shared, host_xsave.is_some()) } {
        shared.stop.store(true, Ordering::Release);
        shared.wake_all_aps();
        return VcpuSliceResult::Exited;
    }

    let v = vc.vmcb_pa;
    if vc.waiting_pooled_vfs {
        if let Some(slot_idx) = shared.pooled_slot {
            let resume = shared.pooled_vfs.lock().poll_vcpu_resume(vcpu_id);
            match resume {
                PooledVfsResume::Ready {
                    ret,
                    next_rip,
                    wake_waiters_mask,
                } => {
                    unsafe {
                        wr_u64(v, SAVE_RAX, ret);
                        wr_u64(v, SAVE_RIP, next_rip);
                    }
                    vc.waiting_pooled_vfs = false;
                    wake_vcpu_mask(slot_idx, wake_waiters_mask);
                }
                PooledVfsResume::StillWaiting => {
                    if shared.stop.load(Ordering::Acquire) {
                        vc.waiting_pooled_vfs = false;
                        return VcpuSliceResult::Exited;
                    }
                    return VcpuSliceResult::Halted { deadline_tsc: None };
                }
                PooledVfsResume::Aborted => {
                    vc.waiting_pooled_vfs = false;
                    return VcpuSliceResult::Exited;
                }
                PooledVfsResume::NotOwner => {
                    vc.waiting_pooled_vfs = false;
                }
            }
        } else {
            vc.waiting_pooled_vfs = false;
        }
    }
    let desired_asid = vc.asid.max(1);
    if vc.vmcb_asid != desired_asid {
        unsafe { wr_u32(v, VMCB_GUEST_ASID, desired_asid) };
        vc.vmcb_asid = desired_asid;
        vc.vmcb_clean = 0;
    }
    if vc.last_host_apic_id != ap.host_apic_id {
        // AMD APM Vol 2 §15.15.3 & §15.16: migrating a VMCB to a different physical core
        // invalidates cached VMCB state and requires flushing this vCPU's ASID TLB entries
        // on the destination core in case it ran here earlier before guest `invlpg`s.
        vc.vmcb_clean = 0;
        if vc.last_host_apic_id != u32::MAX {
            let cur_tlb = unsafe { *((v as *const u8).add(VMCB_TLB_CONTROL)) };
            if cur_tlb != 1 {
                unsafe { wr_u8(v, VMCB_TLB_CONTROL, if ap.flush_by_asid { 3 } else { 1 }) };
            }
        }
        vc.last_host_apic_id = ap.host_apic_id;
        notify
            .host_apic_id
            .store(ap.host_apic_id, Ordering::Release);
    }
    if ap.last_vmcb_pa != v {
        vc.vmcb_clean = 0;
        ap.last_vmcb_pa = v;
    }
    if vc.force_tlb_flush {
        unsafe { wr_u8(v, VMCB_TLB_CONTROL, 1) };
        vc.vmcb_clean &= !VMCB_CLEAN_NP;
        vc.force_tlb_flush = false;
    }

    let VcpuExecContext {
        regs,
        guest_fx,
        vlapic,
        local_exits,
        halt_poll,
        present_buf,
        ..
    } = vc;
    let mut guest_xcr0 = vc.guest_xcr0;
    let mut apic_base = vc.apic_base;
    let mut local_npt_gen = vc.local_npt_gen;
    let mut policy_epoch = ap.policy_epoch;
    let mut halted = vc.halted;
    let mut waiting_pooled_vfs = vc.waiting_pooled_vfs;
    let mut vintr_armed = vc.vintr_armed;
    let mut vmcb_clean = vc.vmcb_clean;
    let host_ticks_per_ms = ap.host_ticks_per_ms;
    let mut host_timer = ap.host_timer;
    let host_fx = &mut ap.host_fx;
    let vmcb_clean_supported = ap.vmcb_clean_supported;

    // Dekker SeqCst publication: makes this vCPU visible to concurrent `drain_deferred_frees`
    // before checking `npt_gen` at the top of the loop so no reclaimed frame is freed early.
    notify.seen_npt_gen.store(local_npt_gen, Ordering::SeqCst);

    let slice_cycles = (shared.tsc_hz / 250).max(1);
    let preempt_cycles = (shared.tsc_hz.saturating_mul(DEFAULT_SLICE_US) / 1_000_000).max(1);
    let mut slice_start = unsafe { core::arch::x86_64::_rdtsc() };
    let mut preempt_start = slice_start;
    let mut slice_result = VcpuSliceResult::Exited;
    // The last stop of this guest and its time, until CranOS has answered it.
    let mut stopped: Option<(Stop, u64)> = None;

    unsafe {
        while !shared.stop.load(Ordering::Acquire) {
            let cur_gen = shared.npt_gen.newest();
            if cur_gen != local_npt_gen {
                wr_u8(v, VMCB_TLB_CONTROL, 1);
                vmcb_clean &= !VMCB_CLEAN_NP;
                local_npt_gen = cur_gen;
                notify.seen_npt_gen.store(cur_gen, Ordering::SeqCst);
                if shared.has_deferred_frees.load(Ordering::SeqCst) {
                    shared.drain_deferred_frees();
                }
            }
            if vcpu_id == 0
                && ((shared.gpu_service_ctrl && crate::gpu_bridge::is_service_stopping())
                    || shared.storage_service.is_some_and(Service::is_stopping))
            {
                shared.stop.store(true, Ordering::Release);
                shared.wake_all_aps();
                break;
            }
            if shared.memory_wait.load(Ordering::Acquire) {
                if pool_ap_idx.is_some() {
                    shared.memory_wait_parked.mark(vcpu_id);
                    if !shared.memory_wait.load(Ordering::SeqCst) {
                        shared.memory_wait_parked.clear(vcpu_id);
                        continue;
                    }
                    slice_result = VcpuSliceResult::Halted { deadline_tsc: None };
                    break;
                }
                let idle_now = core::arch::x86_64::_rdtsc();
                sync_ap_host_timer(
                    vlapic,
                    idle_now,
                    shared.tsc_hz,
                    host_ticks_per_ms,
                    ApTimerFlags {
                        need_1ms_poll: false,
                        halted: true,
                        pooled_preempt_cap: false,
                    },
                    &mut host_timer,
                );
                crate::smp::enter_deep_idle_sti();
                crate::power::sync_current_core_policy(&mut policy_epoch);
                if let ApHostTimer::Oneshot {
                    expired_possible, ..
                } = &mut host_timer
                {
                    *expired_possible = true;
                }
                continue;
            }
            let now = core::arch::x86_64::_rdtsc();
            if let Some(ap_idx) = pool_ap_idx {
                let eventinj_pending = (rd_u64(v, VMCB_EVENTINJ) & (1 << 31)) != 0;
                if (!eventinj_pending && shared.snapshot_freeze.load(Ordering::Acquire))
                    || pool::is_worker_draining_fast(ap_idx)
                {
                    slice_result = VcpuSliceResult::Preempted;
                    break;
                }
                if now.wrapping_sub(preempt_start) >= preempt_cycles {
                    if pool::needs_worker(now) {
                        slice_result = VcpuSliceResult::Preempted;
                        break;
                    }
                    preempt_start = now;
                }
            }
            if now.wrapping_sub(slice_start) >= slice_cycles {
                crate::power::sync_current_core_policy(&mut policy_epoch);
                if !halted && (!shared.gpu_service_ctrl || crate::gpu_bridge::has_active_clients())
                {
                    crate::power::note_guest_activity(
                        shared.direct_gpu
                            || (shared.gpu_service_ctrl && crate::gpu_bridge::has_active_clients())
                            || shared.venus_grant.is_some(),
                    );
                }
                shared.exit_stats().flush_from(local_exits);
                slice_start = now;
            }

            // 1. Virtual LAPIC timer + cross-vCPU IPI IRR delivery.
            if let Some(tvec) = vlapic.poll_timer(now) {
                notify.raise_vector_local(tvec);
            }
            let can_accept_irq = (rd_u64(v, SAVE_RFLAGS) & (1 << 9)) != 0
                && (rd_u64(v, VMCB_INT_SHADOW) & 1) == 0
                && (rd_u64(v, VMCB_EVENTINJ) & (1 << 31)) == 0;
            if can_accept_irq {
                clear_vintr(v, &mut vintr_armed, &mut vmcb_clean);
            }
            if let Some(irr) = notify.snapshot_irr_if_nonempty()
                && let Some(vec) = vlapic.select_deliverable(&irr)
            {
                if can_accept_irq {
                    notify.clear_vector(vec);
                    vlapic.mark_in_service(vec);
                    wr_u64(v, VMCB_EVENTINJ, (1u64 << 31) | (vec as u64));
                    clear_vintr(v, &mut vintr_armed, &mut vmcb_clean);
                } else {
                    arm_vintr(v, vec, &mut vintr_armed, &mut vmcb_clean);
                }
            }

            // 2. vCPU 0 services Venus completions, direct-GPU MSIs, and legacy PIC/PIT IRQs.
            // Lock `shared.devices` only when a host GPU MSI fired, Venus/gpu_ctrl is active,
            // legacy PIT IRQ 0 is unmasked, or a device MMIO/IO exit raised `vcpu0_dev_irq_hint`.
            if vcpu_id == 0 {
                let msi_pending = (shared.direct_gpu || shared.gpu_service_ctrl)
                    && crate::idt::has_gpu_msi_pending();
                let eventinj_free = (rd_u64(v, VMCB_EVENTINJ) & (1 << 31)) == 0;
                let gpu_ctrl_needs_poll = shared.has_gpu_ctrl
                    && (!shared.gpu_service_ctrl
                        || !crate::gpu_bridge::is_service_hypercall_active()
                        || crate::gpu_bridge::has_service_hypercall_wake());
                let hinted = cranos_runtime::ap_service::look_at_devices(
                    &shared.vcpu0_dev_irq_hint,
                    eventinj_free,
                    || {
                        gpu_ctrl_needs_poll
                            || shared.storage_service.is_some_and(Service::must_ring)
                            || shared
                                .venus_grant
                                .is_some_and(crate::gpu_bridge::has_guest_work_for_grant)
                            || shared.vcpu0_pit_runs.load(Ordering::Acquire)
                    },
                );
                let need_dev_poll = hinted || msi_pending || shared.has_free_blk_reply();
                if need_dev_poll {
                    let mut dev = shared.devices.lock();
                    if !shared.blk_wait.is_taken() {
                        shared.pump_blk(&mut dev, true);
                    }
                    if msi_pending && let Some(pci) = dev.pci_rt.as_mut() {
                        let mut any_msi = false;
                        let x2apic_active = vlapic.is_x2apic();
                        pci.drain_pending_guest_irqs(|msi_vec, dest_id, logical| {
                            any_msi = true;
                            let dest = pci_msi_ipi_dest(dest_id, logical, x2apic_active);
                            shared.dispatch_icr(
                                0,
                                IcrAction::Fixed {
                                    dest,
                                    vector: msi_vec,
                                },
                                local_exits,
                            );
                        });
                        if any_msi
                            && let Some(irr2) = notify.snapshot_irr_if_nonempty()
                            && let Some(vec) = vlapic.select_deliverable(&irr2)
                        {
                            let eventinj_free = (rd_u64(v, VMCB_EVENTINJ) & (1 << 31)) == 0;
                            if eventinj_free && can_accept_irq {
                                notify.clear_vector(vec);
                                vlapic.mark_in_service(vec);
                                wr_u64(v, VMCB_EVENTINJ, (1u64 << 31) | (vec as u64));
                                clear_vintr(v, &mut vintr_armed, &mut vmcb_clean);
                            } else {
                                arm_vintr(v, vec, &mut vintr_armed, &mut vmcb_clean);
                            }
                        }
                    }
                    if (rd_u64(v, VMCB_EVENTINJ) & (1 << 31)) == 0 {
                        if dev.mmio_bus.has_gpu_ctrl() {
                            let mut ensure_ram = |gpa: u64, len: usize| {
                                shared.ensure_ram_mapped(gpa, len);
                            };
                            let _ = dev
                                .mmio_bus
                                .pump_gpu_ctrl_with_ram(&shared.mem, &mut ensure_ram);
                        }
                        if dev.mmio_bus.venus_grant().is_some() {
                            let mut npt_guard = shared.npt.lock();
                            if let Some(npt) = npt_guard.as_mut() {
                                let _ = dev.mmio_bus.pump_venus_completions(
                                    npt,
                                    || {
                                        shared.leave_old_pages_from(
                                            vcpu_id,
                                            v,
                                            1,
                                            &mut vmcb_clean,
                                            &mut local_npt_gen,
                                        );
                                    },
                                    || shared.alloc_sparse_frame(),
                                    &shared.mem,
                                );
                            }
                        }
                        // Deliver legacy PIT IRQ 0 and PIC device IRQs when EVENTINJ is still empty.
                        let d = &mut *dev;
                        let pic_ok = d.pic_icw_step == 0 && d.pic_vec_base >= 0x20;
                        if can_accept_irq {
                            let pit_fired = if pic_ok && (d.pic_imr & 1) == 0 {
                                let base = d.pic_vec_base;
                                let last_tick = &mut d.last_tick;
                                d.pit.deliver_if_due(now, || {
                                    wr_u64(v, VMCB_EVENTINJ, (1u64 << 31) | (base as u64));
                                    *last_tick = core::arch::x86_64::_rdtsc();
                                    true
                                })
                            } else {
                                false
                            };
                            if pit_fired {
                                shared.vcpu0_pit_runs.store(d.pit_runs(), Ordering::Release);
                            }
                            if !pit_fired
                                && pic_ok
                                && let Some(irq) = pending_device_irq(
                                    &d.mmio_bus,
                                    d.pic_imr,
                                    &mut d.next_device_irq,
                                )
                            {
                                wr_u64(
                                    v,
                                    VMCB_EVENTINJ,
                                    (1u64 << 31) | (d.pic_vec_base.wrapping_add(irq) as u64),
                                );
                                let mut peek_more = d.next_device_irq;
                                if pending_device_irq(&d.mmio_bus, d.pic_imr, &mut peek_more)
                                    .is_some()
                                {
                                    shared.vcpu0_dev_irq_hint.store(true, Ordering::Release);
                                }
                            }
                        } else if pic_ok {
                            let mut peek_next = d.next_device_irq;
                            let dev_pending =
                                pending_device_irq(&d.mmio_bus, d.pic_imr, &mut peek_next)
                                    .is_some();
                            if dev_pending {
                                shared.vcpu0_dev_irq_hint.store(true, Ordering::Release);
                            }
                            let pic_pending =
                                ((d.pic_imr & 1) == 0 && d.pit.due(now)) || dev_pending;
                            if pic_pending {
                                arm_vintr(v, d.pic_vec_base, &mut vintr_armed, &mut vmcb_clean);
                            }
                        }
                    } else {
                        // The guest gets another interrupt now. The disk interrupt follows it.
                        let pic_ok = dev.pic_icw_step == 0 && dev.pic_vec_base >= 0x20;
                        let mut peek = dev.next_device_irq;
                        if pic_ok
                            && pending_device_irq(&dev.mmio_bus, dev.pic_imr, &mut peek).is_some()
                        {
                            shared.vcpu0_dev_irq_hint.store(true, Ordering::Release);
                            arm_vintr(v, dev.pic_vec_base, &mut vintr_armed, &mut vmcb_clean);
                        }
                    }
                }
            }

            let gpu_ctrl_needs_1ms = shared.has_gpu_ctrl
                && (!shared.gpu_service_ctrl || !crate::gpu_bridge::is_service_hypercall_active());
            let need_1ms_poll = vcpu_id == 0
                && (gpu_ctrl_needs_1ms || shared.vcpu0_pit_runs.load(Ordering::Acquire));

            if halted {
                // The wait after a halt is no work.
                if let Some((stop, left)) = stopped.take() {
                    shared.start.answered(stop, shared.ns_between(left, now));
                }
                if (rd_u64(v, VMCB_EVENTINJ) & (1 << 31)) == 0 {
                    if shared.stop.load(Ordering::Acquire) {
                        break;
                    }
                    let check_wake = |ts: u64| -> bool {
                        notify.has_any_irr()
                            || vlapic.timer_due(ts)
                            || shared.npt_gen.newest() != local_npt_gen
                            || (vcpu_id == 0
                                && (((shared.direct_gpu || shared.gpu_service_ctrl)
                                    && crate::idt::has_gpu_msi_pending())
                                    || shared.vcpu0_dev_irq_hint.load(Ordering::Acquire)
                                    || shared.has_free_blk_reply()
                                    || (shared.gpu_service_ctrl
                                        && (crate::gpu_bridge::is_service_stopping()
                                            || crate::gpu_bridge::service_vcpu0_needs_wake()))
                                    || shared.storage_service.is_some_and(|service| {
                                        service.is_stopping() || service.keeps_awake()
                                    })
                                    || shared
                                        .venus_grant
                                        .is_some_and(crate::gpu_bridge::has_guest_work_for_grant)))
                    };
                    let check_now = core::arch::x86_64::_rdtsc();
                    if check_wake(check_now) {
                        local_exits.inc(ExitStat::HaltWake);
                        continue;
                    }
                    shared.start.sleeps(
                        vcpu_id,
                        || shared.pooled_slot.is_some_and(has_disk_request),
                        crate::cpu::now_nanos,
                    );
                    if let Some(ap_idx) = pool_ap_idx
                        && (pool::needs_worker(check_now) || pool::is_worker_draining_fast(ap_idx))
                    {
                        let cycles_1ms = (shared.tsc_hz / 1000).max(1);
                        let deadline_tsc = match (vlapic.next_timer_deadline(), need_1ms_poll) {
                            (Some(d), true) => Some(d.min(check_now.saturating_add(cycles_1ms))),
                            (None, true) => Some(check_now.saturating_add(cycles_1ms)),
                            (d, false) => d,
                        };
                        slice_result = VcpuSliceResult::Halted { deadline_tsc };
                        break;
                    }
                    let poll_budget = halt_poll.poll_cycles();
                    if poll_budget > 0 {
                        let venus_app_slot = match shared.slot {
                            SmpSlot::App(i) if vcpu_id == 0 && shared.venus_grant.is_some() => {
                                Some(i)
                            }
                            _ => None,
                        };
                        let is_service_vcpu0 = vcpu_id == 0 && shared.gpu_service_ctrl;
                        let polling_storage = shared.storage_service.filter(|_| vcpu_id == 0);
                        notify.polling.store(true, Ordering::Release);
                        if let Some(slot_i) = venus_app_slot {
                            crate::gpu_bridge::set_smp_client_polling(slot_i, true);
                        }
                        if is_service_vcpu0 {
                            crate::gpu_bridge::set_service_polling(true);
                        }
                        if let Some(service) = polling_storage {
                            service.set_polling(true);
                        }
                        let mut hit = false;
                        loop {
                            let poll_now = core::arch::x86_64::_rdtsc();
                            if shared.stop.load(Ordering::Relaxed) || check_wake(poll_now) {
                                hit = true;
                                break;
                            }
                            if poll_now.wrapping_sub(check_now) >= poll_budget
                                || pool_ap_idx.is_some_and(|ap| {
                                    pool::needs_worker(poll_now)
                                        || pool::is_worker_draining_fast(ap)
                                })
                            {
                                break;
                            }
                            if vcpu_id == 0 && (shared.direct_gpu || shared.gpu_service_ctrl) {
                                asm!("sti; pause; cli", options(nomem, nostack));
                                if let ApHostTimer::Oneshot {
                                    expired_possible, ..
                                } = &mut host_timer
                                {
                                    *expired_possible = true;
                                }
                            } else {
                                core::hint::spin_loop();
                            }
                        }
                        shared.start.part(Part::Wait, || shared.ns_since(check_now));
                        // SeqCst barrier ensures any concurrent sender seeing `polling == true`
                        // has already made its IRR bit or Venus/NVENC/service hint visible
                        // before the next `check_wake` or `hlt`.
                        notify.polling.store(false, Ordering::SeqCst);
                        if let Some(slot_i) = venus_app_slot {
                            crate::gpu_bridge::set_smp_client_polling(slot_i, false);
                        }
                        if is_service_vcpu0 {
                            crate::gpu_bridge::set_service_polling(false);
                        }
                        if let Some(service) = polling_storage {
                            service.set_polling(false);
                        }
                        if hit
                            || shared.stop.load(Ordering::Acquire)
                            || check_wake(core::arch::x86_64::_rdtsc())
                        {
                            halt_poll.record_hit();
                            local_exits.inc(ExitStat::HaltPollHit);
                            continue;
                        }
                        halt_poll.record_miss();
                    }
                    if pool_ap_idx.is_some() {
                        let after_now = core::arch::x86_64::_rdtsc();
                        let cycles_1ms = (shared.tsc_hz / 1000).max(1);
                        let deadline_tsc = match (vlapic.next_timer_deadline(), need_1ms_poll) {
                            (Some(d), true) => Some(d.min(after_now.saturating_add(cycles_1ms))),
                            (None, true) => Some(after_now.saturating_add(cycles_1ms)),
                            (d, false) => d,
                        };
                        slice_result = VcpuSliceResult::Halted { deadline_tsc };
                        break;
                    }
                    let block_start = core::arch::x86_64::_rdtsc();
                    sync_ap_host_timer(
                        vlapic,
                        block_start,
                        shared.tsc_hz,
                        host_ticks_per_ms,
                        ApTimerFlags {
                            need_1ms_poll,
                            halted: true,
                            pooled_preempt_cap: false,
                        },
                        &mut host_timer,
                    );
                    crate::smp::enter_deep_idle_sti();
                    crate::power::sync_current_core_policy(&mut policy_epoch);
                    if let ApHostTimer::Oneshot {
                        expired_possible, ..
                    } = &mut host_timer
                    {
                        *expired_possible = true;
                    }
                    let block_cycles = core::arch::x86_64::_rdtsc().wrapping_sub(block_start);
                    halt_poll.record_block(block_cycles);
                    continue;
                }
                halted = false;
            }

            sync_ap_host_timer(
                vlapic,
                now,
                shared.tsc_hz,
                host_ticks_per_ms,
                ApTimerFlags {
                    need_1ms_poll,
                    halted: false,
                    pooled_preempt_cap: pool_ap_idx.is_some(),
                },
                &mut host_timer,
            );
            // Another processor waits from here to `leave`, so nothing between them takes a lock.
            let pages_changed = notify.inside.enter(&shared.npt_gen, &mut local_npt_gen);
            if pages_changed {
                wr_u8(v, VMCB_TLB_CONTROL, 1);
                vmcb_clean &= !VMCB_CLEAN_NP;
                notify.seen_npt_gen.store(local_npt_gen, Ordering::SeqCst);
            }
            wr_u32(
                v,
                VMCB_CLEAN,
                if vmcb_clean_supported { vmcb_clean } else { 0 },
            );
            let entered = core::arch::x86_64::_rdtsc();
            if let Some((stop, left)) = stopped.take() {
                shared
                    .start
                    .answered(stop, shared.ns_between(left, entered));
            }
            let event = || {
                Some(rd_u64(v, VMCB_EVENTINJ))
                    .filter(|event| event & (1 << 31) != 0)
                    .map(|event| event as u8)
            };
            shared.start.works(vcpu_id, event, crate::cpu::now_nanos);
            run_vmrun_with_state(
                v,
                ap.host_vmcb_pa,
                regs,
                host_fx,
                guest_fx,
                host_xsave,
                guest_xcr0,
            );
            let left = core::arch::x86_64::_rdtsc();
            shared
                .start
                .part(Part::Inside, || shared.ns_between(entered, left));
            notify.inside.leave();
            if pages_changed && shared.has_deferred_frees.load(Ordering::SeqCst) {
                shared.drain_deferred_frees();
            }
            wr_u8(v, VMCB_TLB_CONTROL, 0);
            vmcb_clean = VMCB_CLEAN_ALL;

            let exit_code = rd_u64(v, VMCB_EXITCODE);
            let exit_info1 = rd_u64(v, VMCB_EXITINFO1);
            let exit_info2 = rd_u64(v, VMCB_EXITINFO2);
            let exit_int_info = rd_u64(v, VMCB_EXITINTINFO);
            if !shared.start.is_over() {
                let stop = match Stop::of(exit_code, exit_info2, regs.rcx as u32) {
                    Stop::Device if crate::svm_mmio::is_disk(exit_info2) => Stop::Disk,
                    stop => stop,
                };
                stopped = Some((stop, left));
            }
            if (exit_int_info & (1 << 31)) != 0 {
                // AMD APM §15.20: Event delivery (e.g. LAPIC timer/IPI vector) was intercepted
                // by a VMEXIT such as a CoW VMEXIT_NPF on kernel stack push. Re-inject it into
                // VMCB_EVENTINJ so the interrupt is never dropped and vlapic.isr never wedges.
                wr_u64(v, VMCB_EVENTINJ, exit_int_info);
            }

            match exit_code {
                VMEXIT_INTR | VMEXIT_NMI => {
                    local_exits.inc(ExitStat::Intr);
                    if let ApHostTimer::Oneshot {
                        expired_possible, ..
                    } = &mut host_timer
                    {
                        *expired_possible = true;
                    }
                    let host_if: u64;
                    asm!("pushfq; pop {}", out(reg) host_if, options(nomem));
                    if (host_if & 0x200) == 0 {
                        asm!("sti; nop; nop; cli", options(nomem, nostack));
                    } else {
                        asm!("nop; nop", options(nomem, nostack));
                    }
                }
                VMEXIT_VINTR => {
                    local_exits.inc(ExitStat::Vintr);
                    clear_vintr(v, &mut vintr_armed, &mut vmcb_clean);
                }
                VMEXIT_CPUID => {
                    local_exits.inc(ExitStat::Cpuid);
                    let leaf = rd_u64(v, SAVE_RAX) as u32;
                    let sub = regs.rcx as u32;
                    let (mut a, mut b, mut c, mut d) = match leaf {
                        0x4000_0000 => (0x4000_0000, 0x6E61_7243, 0x694D_534F, 0x566F_7263),
                        0xB => cranos_runtime::vlapic::cpuid_x2apic_topology_leaf(
                            sub,
                            vcpu_id,
                            shared.vcpu_count,
                        ),
                        0xD => cranos_runtime::svm_xstate::cpuid_xsave_leaf(
                            sub,
                            guest_xcr0,
                            host_xsave.map_or(0, |x| x.host_sub1_eax),
                            host_xsave.is_some(),
                        ),
                        0xA | 0xC | 0xF | 0x10 | 0x1F | 0x8000_001D | 0x8000_001E | 0x8000_001F => {
                            (0, 0, 0, 0)
                        }
                        _ => crate::ring0::cpuid_read(leaf, sub),
                    };
                    if leaf == 0 {
                        a = a.min(if host_xsave.is_some() { 0xD } else { 0xB });
                    } else if leaf == 1 {
                        c = cranos_runtime::svm_xstate::filter_cpuid_leaf1_ecx(
                            c,
                            rd_u64(v, SAVE_CR4),
                            host_xsave.is_some(),
                            true,
                        );
                        b = (b & 0x0000_FFFF)
                            | ((vcpu_id as u32) << 24)
                            | ((shared.vcpu_count as u32) << 16);
                        d |= (1 << 9) | (1 << 28);
                    } else if leaf == 7 && sub == 0 {
                        b = cranos_runtime::svm_xstate::filter_cpuid_leaf7_ebx(
                            b,
                            host_xsave.is_some(),
                            true,
                        );
                        c &= !(1 << 22); // Hide RDPID (host TSC_AUX is not virtualized per vCPU)
                        d = cranos_runtime::svm_xstate::filter_cpuid_leaf7_edx(d);
                    } else if leaf == 0x8000_0001 {
                        // Hide nested SVM, IBS, SKINIT, WDT, TopoExt, unemulated PMU/uncore, MONITORX.
                        c &= !((1 << 2)
                            | (1 << 10)
                            | (1 << 12)
                            | (1 << 13)
                            | (1 << 22)
                            | (1 << 23)
                            | (1 << 24)
                            | (1 << 28)
                            | (1 << 29));
                        d &= !(1 << 27); // Hide RDTSCP (host TSC_AUX is not virtualized per vCPU)
                    } else if leaf == 0x8000_0008 {
                        b = cranos_runtime::svm_xstate::filter_cpuid_ext8_ebx(b);
                        // NC = vcpu_count - 1; ApicIdSize = 3 bits (up to 8 vCPUs).
                        c = (c & !0xFFFF)
                            | (3 << 12)
                            | ((shared.vcpu_count.saturating_sub(1)) as u32);
                    }
                    wr_u64(v, SAVE_RAX, a as u64);
                    regs.rbx = b as u64;
                    regs.rcx = c as u64;
                    regs.rdx = d as u64;
                    let nrip = rd_u64(v, VMCB_NEXT_RIP);
                    wr_u64(
                        v,
                        SAVE_RIP,
                        if nrip != 0 {
                            nrip
                        } else {
                            rd_u64(v, SAVE_RIP) + 2
                        },
                    );
                }
                VMEXIT_XSETBV => {
                    local_exits.inc(ExitStat::Xsetbv);
                    handle_guest_xsetbv(v, regs, host_xsave, &mut guest_xcr0);
                }
                VMEXIT_MSR => {
                    let msr = regs.rcx as u32;
                    let is_write = (exit_info1 & 1) != 0;
                    if (X2APIC_MSR_BASE..=X2APIC_MSR_END).contains(&msr) && vlapic.is_x2apic() {
                        local_exits.inc(ExitStat::X2apicMsr);
                        if is_write {
                            let val = (rd_u64(v, SAVE_RAX) & 0xFFFF_FFFF) | (regs.rdx << 32);
                            let now_tsc = if msr == 0x838 {
                                core::arch::x86_64::_rdtsc()
                            } else {
                                0
                            };
                            if let Some(action) = vlapic.x2apic_write_msr(msr, val, now_tsc)
                                && !matches!(action, IcrAction::None)
                            {
                                shared.dispatch_icr(vcpu_id, action, local_exits);
                            }
                        } else {
                            let now_tsc = if msr == 0x839 {
                                core::arch::x86_64::_rdtsc()
                            } else {
                                0
                            };
                            let irr_snap = if (0x820..=0x827).contains(&msr) {
                                notify.snapshot_irr()
                            } else {
                                [0; 4]
                            };
                            let val = vlapic.x2apic_read_msr(msr, now_tsc, &irr_snap).unwrap_or(0);
                            wr_u64(v, SAVE_RAX, val & 0xFFFF_FFFF);
                            regs.rdx = val >> 32;
                        }
                    } else if is_write {
                        local_exits.inc(ExitStat::Msr);
                        let val = (rd_u64(v, SAVE_RAX) & 0xFFFF_FFFF) | (regs.rdx << 32);
                        match msr {
                            MSR_EFER => {
                                wr_u64(v, SAVE_EFER, val | EFER_SVME);
                                vmcb_clean &= !VMCB_CLEAN_CRX;
                            }
                            0x0000_001B => {
                                apic_base = val;
                                let x2 = (val & (APIC_BASE_EN | APIC_BASE_EXTD))
                                    == (APIC_BASE_EN | APIC_BASE_EXTD);
                                vlapic.set_x2apic(x2);
                            }
                            0x0000_0277 => {
                                wr_u64(v, SAVE_G_PAT, val);
                                vmcb_clean &= !VMCB_CLEAN_NP;
                            }
                            0xC000_0081 => wr_u64(v, SAVE_STAR, val),
                            0xC000_0082 => wr_u64(v, SAVE_LSTAR, val),
                            0xC000_0083 => wr_u64(v, SAVE_CSTAR, val),
                            0xC000_0084 => wr_u64(v, SAVE_SFMASK, val),
                            0xC000_0100 => wr_u64(v, SAVE_FS_BASE, val),
                            0xC000_0101 => wr_u64(v, SAVE_GS_BASE, val),
                            0xC000_0102 => wr_u64(v, SAVE_KERNEL_GS_BASE, val),
                            _ => {}
                        }
                    } else {
                        local_exits.inc(ExitStat::Msr);
                        let val = match msr {
                            MSR_EFER => rd_u64(v, SAVE_EFER) & !EFER_SVME,
                            0x0000_001B => apic_base,
                            0x0000_0277 => rd_u64(v, SAVE_G_PAT),
                            0xC000_0081 => rd_u64(v, SAVE_STAR),
                            0xC000_0082 => rd_u64(v, SAVE_LSTAR),
                            0xC000_0083 => rd_u64(v, SAVE_CSTAR),
                            0xC000_0084 => rd_u64(v, SAVE_SFMASK),
                            0xC000_0100 => rd_u64(v, SAVE_FS_BASE),
                            0xC000_0101 => rd_u64(v, SAVE_GS_BASE),
                            0xC000_0102 => rd_u64(v, SAVE_KERNEL_GS_BASE),
                            crate::pci_passthrough::MSR_FAM10H_MMIO_CONF_BASE
                                if shared.direct_gpu =>
                            {
                                crate::pci_passthrough::VIRTUAL_ECAM_MSR_VALUE
                            }
                            _ => 0,
                        };
                        wr_u64(v, SAVE_RAX, val & 0xFFFF_FFFF);
                        regs.rdx = val >> 32;
                    }
                    let nrip = rd_u64(v, VMCB_NEXT_RIP);
                    wr_u64(
                        v,
                        SAVE_RIP,
                        if nrip != 0 {
                            nrip
                        } else {
                            rd_u64(v, SAVE_RIP) + 2
                        },
                    );
                }
                VMEXIT_PAUSE => {
                    let nrip = rd_u64(v, VMCB_NEXT_RIP);
                    wr_u64(
                        v,
                        SAVE_RIP,
                        if nrip != 0 {
                            nrip
                        } else {
                            rd_u64(v, SAVE_RIP) + 2
                        },
                    );
                }
                VMEXIT_IOIO => {
                    local_exits.inc(ExitStat::Io);
                    let is_in = (exit_info1 & 1) != 0;
                    let is_str = (exit_info1 & (1 << 2)) != 0;
                    let port = ((exit_info1 >> 16) & 0xFFFF) as u16;
                    let width = if (exit_info1 & (1 << 6)) != 0 {
                        cranos_runtime::pci_passthrough::AccessWidth::Dword
                    } else if (exit_info1 & (1 << 5)) != 0 {
                        cranos_runtime::pci_passthrough::AccessWidth::Word
                    } else {
                        cranos_runtime::pci_passthrough::AccessWidth::Byte
                    };
                    if is_str {
                        if !is_in && port == 0x3F8 {
                            let is_rep = (exit_info1 & (1 << 3)) != 0;
                            let count = if is_rep { regs.rcx } else { 1 }.min(4096);
                            let mut remaining = count;
                            let mut pushed = SerialChunkBuf::new();
                            while remaining > 0 {
                                let chunk = remaining.min(256);
                                pushed.clear();
                                {
                                    let mut dev = shared.devices.lock();
                                    let d = &mut *dev;
                                    for _ in 0..chunk {
                                        if let Some(b) = shared.mem.read_u8(regs.rsi)
                                            && let Some(tx) =
                                                d.uart.write_port_tx(port, b, &mut d.serial_out)
                                            && shared.gpu_service_ctrl
                                        {
                                            let _ = pushed.push(tx);
                                        }
                                        regs.rsi = regs.rsi.wrapping_add(1);
                                    }
                                }
                                if !pushed.is_empty() {
                                    crate::gpu_bridge::push_service_serial(pushed.as_slice());
                                }
                                remaining -= chunk;
                            }
                            if is_rep {
                                regs.rcx = regs.rcx.saturating_sub(count);
                            }
                        }
                    } else {
                        let rax = rd_u64(v, SAVE_RAX);
                        let byte = (rax & 0xFF) as u8;
                        // Fast lock-free path for high-frequency 8259A PIC EOI / slave writes,
                        // status reads, and port 0x80 io_delay probes so vCPUs never contend on
                        // `shared.devices.lock()` for no-op port accesses.
                        if is_in && (port == 0x20 || port == 0xA0 || port == 0xA1 || port == 0x80) {
                            let mask = width.mask() as u64;
                            wr_u64(v, SAVE_RAX, rax & !mask);
                        } else if !is_in
                            && ((port == 0x20 && (byte & 0x10) == 0)
                                || port == 0xA0
                                || port == 0xA1
                                || port == 0x80)
                        {
                            // Non-ICW 8259A EOI / slave PIC / port 0x80 io_delay: no state change.
                        } else {
                            let mut pushed_byte: Option<u8> = None;
                            {
                                let mut dev = shared.devices.lock();
                                dev.io_exits = dev.io_exits.saturating_add(1);
                                if is_in {
                                    let val = if let Some(pci_val) =
                                        dev.pci_rt.as_ref().and_then(|pci| pci.io_read(port, width))
                                    {
                                        pci_val as u64
                                    } else if port == 0x40 {
                                        dev.pit.read(core::arch::x86_64::_rdtsc()) as u64
                                    } else if port == 0x21 {
                                        dev.pic_imr as u64
                                    } else {
                                        dev.uart.read_port(port)
                                    };
                                    let mask = width.mask() as u64;
                                    wr_u64(v, SAVE_RAX, (rax & !mask) | (val & mask));
                                } else {
                                    if (port == 0x064 && byte == 0xFE)
                                        || (port == 0x0CF9 && (byte & 0x04) != 0)
                                    {
                                        dev.shutdown = Some(0);
                                        shared.stop.store(true, Ordering::Release);
                                        shared.wake_all_aps();
                                        break;
                                    }
                                    let pci_handled = if let Some(pci) = dev.pci_rt.as_mut() {
                                        let prev_syncs = pci.npt_sync_count();
                                        let mut npt_guard = shared.npt.lock();
                                        let res = if let Some(npt) = npt_guard.as_mut() {
                                            pci.io_write(port, width, rax as u32, npt, || {
                                                shared.leave_old_pages_from(
                                                    vcpu_id,
                                                    v,
                                                    1,
                                                    &mut vmcb_clean,
                                                    &mut local_npt_gen,
                                                );
                                            })
                                        } else {
                                            Ok(false)
                                        };
                                        if pci.npt_sync_count() != prev_syncs {
                                            if shared.gpu_service_ctrl {
                                                crate::gpu_bridge::update_service_bar1(
                                                    pci.primary_bar1_mapping(),
                                                );
                                            } else if shared.direct_gpu {
                                                crate::gpu_bridge::update_direct_gpu_bar1(
                                                    pci.primary_bar1_mapping(),
                                                    false,
                                                );
                                            }
                                        }
                                        res.unwrap_or(false)
                                    } else {
                                        false
                                    };
                                    if pci_handled {
                                        // Handled by PCI Type-1 passthrough bus.
                                    } else if port == 0x43 {
                                        dev.pit.control(byte, core::arch::x86_64::_rdtsc());
                                        shared.note_pit(&dev, vcpu_id, local_exits);
                                    } else if port == 0x40 {
                                        dev.pit.write(byte, core::arch::x86_64::_rdtsc());
                                        shared.note_pit(&dev, vcpu_id, local_exits);
                                    } else if port == 0x20 {
                                        if (byte & 0x10) != 0 {
                                            dev.pic_icw_step = 1;
                                            dev.pic_has_icw4 = (byte & 1) != 0;
                                            shared.note_pit(&dev, vcpu_id, local_exits);
                                        }
                                    } else if port == 0x21 {
                                        match dev.pic_icw_step {
                                            1 => {
                                                dev.pic_vec_base = byte & 0xF8;
                                                dev.pic_icw_step = 2;
                                            }
                                            2 => {
                                                dev.pic_icw_step =
                                                    if dev.pic_has_icw4 { 3 } else { 0 }
                                            }
                                            3 => dev.pic_icw_step = 0,
                                            _ => dev.pic_imr = byte,
                                        }
                                        shared.note_pit(&dev, vcpu_id, local_exits);
                                        let mut peek = dev.next_device_irq;
                                        if pending_device_irq(&dev.mmio_bus, dev.pic_imr, &mut peek)
                                            .is_some()
                                        {
                                            shared.vcpu0_dev_irq_hint.store(true, Ordering::SeqCst);
                                            shared.wake_vcpu0(vcpu_id, local_exits);
                                        }
                                    } else {
                                        let d = &mut *dev;
                                        if let Some(tx) =
                                            d.uart.write_port_tx(port, byte, &mut d.serial_out)
                                            && shared.gpu_service_ctrl
                                        {
                                            pushed_byte = Some(tx);
                                        }
                                    }
                                }
                            }
                            if let Some(b) = pushed_byte {
                                crate::gpu_bridge::push_service_serial(&[b]);
                            }
                        }
                    }
                    wr_u64(v, SAVE_RIP, exit_info2);
                }
                VMEXIT_NPF => {
                    if let Some(ref demand_bm) = shared.demand_bitmap
                        && let Some(ram_off) = shared.mem.layout().gpa_to_offset(exit_info2, 1)
                    {
                        enum NpfRamOutcome {
                            Handled,
                            Oom,
                            Unhandled,
                        }
                        let flush_ctrl = if ap.flush_by_asid { 3u8 } else { 1u8 };
                        let began = core::arch::x86_64::_rdtsc();
                        let is_copy = (exit_info1 & 0x03) == 0x03;
                        let outcome = if is_copy {
                            let cow_src = shared
                                .npt
                                .lock()
                                .as_ref()
                                .and_then(|npt| npt.cow_source_hpa(exit_info2));
                            if let Some(src_hpa) = cow_src {
                                if let Some(dst_hpa) = shared.alloc_sparse_frame() {
                                    if !dst_hpa.is_multiple_of(cranos_runtime::npt_plan::PAGE_2M) {
                                        shared.free_sparse_frame(dst_hpa);
                                        NpfRamOutcome::Unhandled
                                    } else {
                                        core::ptr::copy_nonoverlapping(
                                            src_hpa as *const u8,
                                            dst_hpa as *mut u8,
                                            cranos_runtime::npt_plan::PAGE_2M as usize,
                                        );
                                        let commit = shared.npt.lock().as_mut().map(|npt| {
                                            npt.commit_cow_frame(exit_info2, dst_hpa, || {
                                                shared.leave_old_pages_from(
                                                    vcpu_id,
                                                    v,
                                                    flush_ctrl,
                                                    &mut vmcb_clean,
                                                    &mut local_npt_gen,
                                                );
                                            })
                                        });
                                        match commit {
                                            Some(Ok(true)) => NpfRamOutcome::Handled,
                                            Some(Ok(false)) => {
                                                shared.free_sparse_frame(dst_hpa);
                                                wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl);
                                                vmcb_clean &= !VMCB_CLEAN_NP;
                                                NpfRamOutcome::Handled
                                            }
                                            _ => {
                                                shared.free_sparse_frame(dst_hpa);
                                                NpfRamOutcome::Unhandled
                                            }
                                        }
                                    }
                                } else {
                                    let already_done = shared
                                        .npt
                                        .lock()
                                        .as_ref()
                                        .is_some_and(|npt| !npt.is_cow_gpa(exit_info2));
                                    if already_done {
                                        wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl);
                                        vmcb_clean &= !VMCB_CLEAN_NP;
                                        NpfRamOutcome::Handled
                                    } else {
                                        NpfRamOutcome::Oom
                                    }
                                }
                            } else {
                                // Another vCPU already upgraded this CoW leaf to RW; flush
                                // this vCPU's stale RO NPT TLB entry and retry instruction.
                                wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl);
                                vmcb_clean &= !VMCB_CLEAN_NP;
                                NpfRamOutcome::Handled
                            }
                        } else if shared.sparse_vm_id.is_some() {
                            let chunk_idx = ram_off >> 21;
                            if demand_bm.is_chunk_mapped(chunk_idx) {
                                wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl);
                                vmcb_clean &= !VMCB_CLEAN_NP;
                                NpfRamOutcome::Handled
                            } else if let Some(dst_hpa) = shared.alloc_sparse_frame() {
                                if !dst_hpa.is_multiple_of(cranos_runtime::npt_plan::PAGE_2M) {
                                    shared.free_sparse_frame(dst_hpa);
                                    NpfRamOutcome::Unhandled
                                } else {
                                    crate::npt::zero_page_2m(dst_hpa);
                                    let commit =
                                        shared.npt.lock().as_mut().map(|npt| {
                                            npt.commit_demand_frame(exit_info2, dst_hpa)
                                        });
                                    match commit {
                                        Some(Ok(true)) => NpfRamOutcome::Handled,
                                        Some(Ok(false)) => {
                                            shared.free_sparse_frame(dst_hpa);
                                            wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl);
                                            vmcb_clean &= !VMCB_CLEAN_NP;
                                            NpfRamOutcome::Handled
                                        }
                                        _ => {
                                            shared.free_sparse_frame(dst_hpa);
                                            NpfRamOutcome::Unhandled
                                        }
                                    }
                                }
                            } else if demand_bm.is_chunk_mapped(chunk_idx) {
                                wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl);
                                vmcb_clean &= !VMCB_CLEAN_NP;
                                NpfRamOutcome::Handled
                            } else {
                                NpfRamOutcome::Oom
                            }
                        } else {
                            let mut npt_guard = shared.npt.lock();
                            if let Some(npt) = npt_guard.as_mut() {
                                match npt.fault_demand_ram_with(exit_info2, || {
                                    shared.alloc_sparse_frame()
                                }) {
                                    Ok(true) => NpfRamOutcome::Handled,
                                    Ok(false) => {
                                        wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl);
                                        vmcb_clean &= !VMCB_CLEAN_NP;
                                        NpfRamOutcome::Handled
                                    }
                                    Err(_) => NpfRamOutcome::Unhandled,
                                }
                            } else {
                                NpfRamOutcome::Unhandled
                            }
                        };
                        match outcome {
                            NpfRamOutcome::Handled => {
                                shared
                                    .start
                                    .part(if is_copy { Part::Copy } else { Part::Empty }, || {
                                        shared.ns_since(began)
                                    });
                                continue;
                            }
                            NpfRamOutcome::Oom if shared.can_pause_for_memory() => {
                                shared.request_memory_pause();
                                if pool_ap_idx.is_some() {
                                    shared.memory_wait_parked.mark(vcpu_id);
                                    if !shared.memory_wait.load(Ordering::SeqCst) {
                                        shared.memory_wait_parked.clear(vcpu_id);
                                        continue;
                                    }
                                    slice_result = VcpuSliceResult::Halted { deadline_tsc: None };
                                    break;
                                }
                                continue;
                            }
                            NpfRamOutcome::Oom | NpfRamOutcome::Unhandled => {}
                        }
                    }
                    let cr3 = rd_u64(v, SAVE_CR3);
                    let rip = rd_u64(v, SAVE_RIP);
                    let mut rax = rd_u64(v, SAVE_RAX);
                    if (LAPIC_BASE..LAPIC_END).contains(&exit_info2) {
                        local_exits.inc(ExitStat::NpfLapic);
                        // Lock-free per-vCPU virtual xAPIC register access.
                        let mut icr_action = IcrAction::None;
                        let now_tsc = core::arch::x86_64::_rdtsc();
                        let irr_snap = notify.snapshot_irr();
                        let ilen = crate::svm_mmio::emulate_npf_access(
                            &shared.mem,
                            cr3,
                            rip,
                            exit_info2,
                            &mut rax,
                            regs,
                            |op| match op {
                                MmioOp::Read(addr, _) => {
                                    (LAPIC_BASE..LAPIC_END).contains(&addr).then(|| {
                                        vlapic.read32(
                                            (addr - LAPIC_BASE) as u32,
                                            now_tsc,
                                            &irr_snap,
                                        )
                                    })
                                }
                                MmioOp::Write(addr, _, val) => {
                                    if !(LAPIC_BASE..LAPIC_END).contains(&addr) {
                                        return None;
                                    }
                                    let off = (addr - LAPIC_BASE) as u32;
                                    if off == 0x0D0 {
                                        notify.ldr.store(val & 0xFF00_0000, Ordering::Release);
                                    }
                                    icr_action = vlapic.write32(off, val, now_tsc);
                                    Some(0)
                                }
                            },
                        );
                        if let Some(ilen) = ilen {
                            wr_u64(v, SAVE_RAX, rax);
                            wr_u64(v, SAVE_RIP, rip.wrapping_add(ilen));
                            if !matches!(icr_action, IcrAction::None) {
                                shared.dispatch_icr(vcpu_id, icr_action, local_exits);
                            }
                        } else {
                            shared.stop.store(true, Ordering::Release);
                            shared.wake_all_aps();
                            break;
                        }
                    } else {
                        let mut dev = shared.devices.lock();
                        let mut pci_err = false;
                        let pci_handled = if let Some(pci) = dev.pci_rt.as_mut()
                            && pci.handles_mmio(exit_info2)
                        {
                            let prev_syncs = pci.npt_sync_count();
                            let mut npt_guard = shared.npt.lock();
                            let ilen = if let Some(npt) = npt_guard.as_mut() {
                                crate::svm_mmio::emulate_npf_access(
                                    &shared.mem,
                                    cr3,
                                    rip,
                                    exit_info2,
                                    &mut rax,
                                    regs,
                                    |op| match op {
                                        MmioOp::Read(addr, width) => pci
                                            .handles_mmio(addr)
                                            .then(|| pci.mmio_read(addr, width)),
                                        MmioOp::Write(addr, width, val) => {
                                            if !pci.handles_mmio(addr) {
                                                return None;
                                            }
                                            if pci
                                                .mmio_write(addr, width, val, npt, || {
                                                    shared.leave_old_pages_from(
                                                        vcpu_id,
                                                        v,
                                                        1,
                                                        &mut vmcb_clean,
                                                        &mut local_npt_gen,
                                                    );
                                                })
                                                .is_err()
                                            {
                                                pci_err = true;
                                                return None;
                                            }
                                            Some(0)
                                        }
                                    },
                                )
                            } else {
                                None
                            };
                            if pci.npt_sync_count() != prev_syncs {
                                if shared.gpu_service_ctrl {
                                    crate::gpu_bridge::update_service_bar1(
                                        pci.primary_bar1_mapping(),
                                    );
                                } else if shared.direct_gpu {
                                    crate::gpu_bridge::update_direct_gpu_bar1(
                                        pci.primary_bar1_mapping(),
                                        false,
                                    );
                                }
                            }
                            ilen
                        } else {
                            None
                        };
                        if pci_err {
                            shared.stop.store(true, Ordering::Release);
                            shared.wake_all_aps();
                            break;
                        }
                        let mut mmio_oom = false;
                        if let Some(ilen) = pci_handled {
                            local_exits.inc(ExitStat::NpfPci);
                            dev.mmio_exits = dev.mmio_exits.saturating_add(1);
                            wr_u64(v, SAVE_RAX, rax);
                            wr_u64(v, SAVE_RIP, rip.wrapping_add(ilen));
                        } else if let Some(ilen) = {
                            let mut ensure_ram = |gpa: u64, len: usize| {
                                let ok = shared.ensure_ram_mapped(gpa, len);
                                if !ok && shared.mem.layout().gpa_to_offset(gpa, len).is_some() {
                                    mmio_oom = true;
                                }
                                ok
                            };
                            crate::svm_mmio::emulate_npf_with_ram(
                                &mut dev.mmio_bus,
                                &shared.mem,
                                cr3,
                                rip,
                                exit_info2,
                                &mut rax,
                                regs,
                                &mut ensure_ram,
                            )
                        } {
                            local_exits.inc(ExitStat::NpfMmio);
                            dev.mmio_exits = dev.mmio_exits.saturating_add(1);
                            wr_u64(v, SAVE_RAX, rax);
                            wr_u64(v, SAVE_RIP, rip.wrapping_add(ilen));
                            if dev.mmio_bus.venus_grant().is_some() {
                                let mut npt_guard = shared.npt.lock();
                                if let Some(npt) = npt_guard.as_mut() {
                                    let _ = dev.mmio_bus.pump_venus_completions(
                                        npt,
                                        || {
                                            shared.leave_old_pages_from(
                                                vcpu_id,
                                                v,
                                                1,
                                                &mut vmcb_clean,
                                                &mut local_npt_gen,
                                            );
                                        },
                                        || shared.alloc_sparse_frame(),
                                        &shared.mem,
                                    );
                                }
                            }
                            let mut deferred_reclaim: Option<(u64, InlineHpaBuf)> = None;
                            if dev.mmio_bus.has_balloon_reclaims() {
                                let mut npt_guard = shared.npt.lock();
                                if let Some(npt) = npt_guard.as_mut() {
                                    let mut flushed = false;
                                    let mut reclaimed_hpas = InlineHpaBuf::new();
                                    for chunk_gpa in dev.mmio_bus.drain_balloon_reclaims() {
                                        if let Some(hpa) =
                                            npt.reclaim_demand_chunk(chunk_gpa, || flushed = true)
                                        {
                                            reclaimed_hpas.push(hpa);
                                        }
                                    }
                                    // One wait serves all pieces. Until then `npt` keeps each new use out.
                                    if flushed {
                                        shared.leave_old_pages_from(
                                            vcpu_id,
                                            v,
                                            1,
                                            &mut vmcb_clean,
                                            &mut local_npt_gen,
                                        );
                                        if !reclaimed_hpas.is_empty() {
                                            deferred_reclaim =
                                                Some((local_npt_gen, reclaimed_hpas));
                                        }
                                    }
                                }
                            }
                            if dev.mmio_bus.has_gpu_ctrl() {
                                let mut ensure_ram = |gpa: u64, len: usize| {
                                    shared.ensure_ram_mapped(gpa, len);
                                };
                                let _ = dev
                                    .mmio_bus
                                    .pump_gpu_ctrl_with_ram(&shared.mem, &mut ensure_ram);
                            }
                            if let Some(channel) = dev.mmio_bus.fast_reply(exit_info2) {
                                drop(dev);
                                shared.wait_for_disk(exit_info2, channel);
                                dev = shared.devices.lock();
                            }
                            let mut peek = dev.next_device_irq;
                            let dev_irq_pending =
                                pending_device_irq(&dev.mmio_bus, dev.pic_imr, &mut peek).is_some();
                            drop(dev);
                            if let Some((req_gen, hpas)) = deferred_reclaim {
                                shared.defer_sparse_frees(req_gen, hpas.as_slice());
                            }
                            if dev_irq_pending {
                                shared.vcpu0_dev_irq_hint.store(true, Ordering::SeqCst);
                                shared.wake_vcpu0(vcpu_id, local_exits);
                            }
                        } else if mmio_oom && shared.can_pause_for_memory() {
                            drop(dev);
                            shared.request_memory_pause();
                            if pool_ap_idx.is_some() {
                                shared.memory_wait_parked.mark(vcpu_id);
                                if !shared.memory_wait.load(Ordering::SeqCst) {
                                    shared.memory_wait_parked.clear(vcpu_id);
                                    continue;
                                }
                                slice_result = VcpuSliceResult::Halted { deadline_tsc: None };
                                break;
                            }
                            continue;
                        } else {
                            dev.exit_code = exit_code;
                            dev.exit_info1 = exit_info1;
                            dev.exit_info2 = exit_info2;
                            shared.stop.store(true, Ordering::Release);
                            shared.wake_all_aps();
                            break;
                        }
                    }
                }
                VMEXIT_VMMCALL => {
                    local_exits.inc(ExitStat::Vmmcall);
                    let hc = rd_u64(v, SAVE_RAX);
                    let nrip = rd_u64(v, VMCB_NEXT_RIP);
                    let next_pc = if nrip != 0 {
                        nrip
                    } else {
                        rd_u64(v, SAVE_RIP) + 3
                    };
                    match hc {
                        HC_SHUTDOWN => {
                            shared.devices.lock().shutdown = Some(regs.rbx);
                            wr_u64(v, SAVE_RIP, next_pc);
                            shared.stop.store(true, Ordering::Release);
                            shared.wake_all_aps();
                            break;
                        }
                        HC_CLOCK => {
                            wr_u64(v, SAVE_RAX, crate::local_time::guest_answer(regs.rcx));
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_NET_SEND | HC_NET_RECV | HC_AUDIO_SEND | HC_AUDIO_RECV => {
                            let result = (|| -> Option<u64> {
                                let Window::Application(id, ..) = shared.window? else {
                                    return None;
                                };
                                let len = regs.rcx as usize;
                                if !(1..=cranos_runtime::guest_net::MTU).contains(&len) {
                                    return None;
                                }
                                let cr3 = rd_u64(v, SAVE_CR3);
                                let gpa = crate::svm_mmio::packet_page(&shared.mem, cr3, regs.rbx)?;
                                if hc == HC_NET_RECV || hc == HC_AUDIO_RECV {
                                    shared.ensure_ram_mapped(gpa, len);
                                }
                                let (host, avail) = shared.mem.translate_chunk(gpa, len)?;
                                if avail < len {
                                    return None;
                                }
                                if hc == HC_AUDIO_SEND {
                                    return crate::hda::stream::packet(id, host, len);
                                }
                                if hc == HC_AUDIO_RECV {
                                    let dst = core::slice::from_raw_parts_mut(host as *mut u8, len);
                                    return Some(crate::audio::read_mic_pcm(id.surface, dst) as u64);
                                }
                                let page = core::slice::from_raw_parts_mut(host as *mut u8, len);
                                crate::net::guest::transfer(id, page, hc == HC_NET_SEND)
                                    .map(|n| n as u64)
                            })();
                            wr_u64(v, SAVE_RAX, result.unwrap_or(u64::MAX));
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_USB_NET_SEND | HC_USB_NET_RECV => {
                            let result = (|| -> Option<u64> {
                                let Window::Application(id, ..) = shared.window? else {
                                    return None;
                                };
                                let len = regs.rcx as usize;
                                if !(1..=cranos_runtime::usb_ncm::MAX_ETH_FRAME).contains(&len) {
                                    return None;
                                }
                                let cr3 = rd_u64(v, SAVE_CR3);
                                let gpa = crate::svm_mmio::packet_page(&shared.mem, cr3, regs.rbx)?;
                                if hc == HC_USB_NET_RECV {
                                    shared.ensure_ram_mapped(gpa, len);
                                }
                                let (host, avail) = shared.mem.translate_chunk(gpa, len)?;
                                if avail < len {
                                    return None;
                                }
                                let val = shared.proxy.call(
                                    ap.host_apic_id,
                                    ProxyRequest::UsbNetTransfer {
                                        id,
                                        buf: host as *mut u8,
                                        len,
                                        send: hc == HC_USB_NET_SEND,
                                    },
                                    &shared.stop,
                                )?;
                                (val != u64::MAX).then_some(val)
                            })();
                            wr_u64(v, SAVE_RAX, result.unwrap_or(u64::MAX));
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_WINDOW_POLL_EVENT => {
                            let ev = if let Some(id) = shared.surface {
                                let Some(ev) = crate::live_window::poll(id) else {
                                    shared.stop.store(true, Ordering::Release);
                                    shared.wake_all_aps();
                                    break;
                                };
                                ev
                            } else {
                                let mut dev = shared.devices.lock();
                                if dev.event_cursor < dev.input_events.len() {
                                    let e = dev.input_events[dev.event_cursor];
                                    dev.event_cursor += 1;
                                    e
                                } else {
                                    0
                                }
                            };
                            wr_u64(v, SAVE_RAX, ev);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_WINDOW_MARK => {
                            let val = if let Some(Window::Application(id, ..)) = shared.window {
                                if crate::live_window::mark(id, [regs.rbx, regs.rcx, regs.rdx]) {
                                    0
                                } else {
                                    u64::MAX
                                }
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_CANCEL_ON_UNMAP | HC_CANCEL_ON_DISPLAY => {
                            let accepted = matches!(
                                shared.window,
                                Some(Window::Application(id, _, None))
                                    if shared.venus_grant.is_some()
                                        && crate::gpu_bridge::arm_cancel_probe(id, hc == HC_CANCEL_ON_DISPLAY)
                            );
                            wr_u64(v, SAVE_RAX, if accepted { 0 } else { u64::MAX });
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_GPU_SVC_SEND => {
                            let cr3 = rd_u64(v, SAVE_CR3);
                            let val = if shared.gpu_service_ctrl {
                                handle_gpu_svc_send(&shared.mem, cr3, regs.rbx, regs.rcx as usize)
                                    .unwrap_or(u64::MAX)
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_GPU_SVC_RECV => {
                            let cr3 = rd_u64(v, SAVE_CR3);
                            let val = if shared.gpu_service_ctrl {
                                handle_gpu_svc_recv(
                                    &shared.mem,
                                    cr3,
                                    regs.rbx,
                                    regs.rcx as usize,
                                    regs.rdx,
                                )
                                .unwrap_or(u64::MAX)
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_STORAGE_SVC_HELLO | HC_STORAGE_SVC_RECV | HC_STORAGE_SVC_SEND => {
                            let handler = match hc {
                                HC_STORAGE_SVC_HELLO => handle_storage_svc_hello,
                                HC_STORAGE_SVC_RECV => handle_storage_svc_recv,
                                _ => handle_storage_svc_send,
                            };
                            if let Some(service) = shared.storage_service
                                && hc == HC_STORAGE_SVC_RECV
                                && regs.rcx != 0
                                && service.waits_for_next()
                            {
                                // The next request often follows at once.
                                let limit = SERVICE_WAIT_US * (shared.tsc_hz / 1_000_000).max(1);
                                let began = core::arch::x86_64::_rdtsc();
                                service.set_polling(true);
                                loop {
                                    let at = core::arch::x86_64::_rdtsc();
                                    if service.has_news()
                                        || at.wrapping_sub(began) >= limit
                                        || shared.is_stopping_or_frozen()
                                        || notify.has_any_irr()
                                        || vlapic.timer_due(at)
                                        || shared.vcpu0_dev_irq_hint.load(Ordering::Acquire)
                                        || shared.has_free_blk_reply()
                                        || pool_ap_idx.is_some_and(|ap| {
                                            pool::needs_worker(at)
                                                || pool::is_worker_draining_fast(ap)
                                        })
                                    {
                                        break;
                                    }
                                    core::hint::spin_loop();
                                }
                                service.set_polling(false);
                            }
                            let result = if let Some(service) = shared.storage_service {
                                handler(
                                    service,
                                    &shared.mem,
                                    rd_u64(v, SAVE_CR3),
                                    regs.rbx,
                                    regs.rcx as usize,
                                )
                            } else {
                                Err(CopyError::Address)
                            };
                            match result {
                                Err(CopyError::Page(fault)) if inject_user_page_fault(v, fault) => {
                                    vmcb_clean &= !VMCB_CLEAN_CR2;
                                    crate::storage_bridge::note_page_fault(fault);
                                }
                                _ => {
                                    wr_u64(v, SAVE_RAX, result.unwrap_or(u64::MAX));
                                    wr_u64(v, SAVE_RIP, next_pc);
                                }
                            }
                        }
                        HC_SNAPSHOT_POLL => {
                            let id = match shared.window {
                                Some(Window::Application(id, ..)) => Some(id),
                                _ => None,
                            };
                            let order = shared
                                .pooled_slot
                                .and_then(|slot| SMP_APP_SAVE_ORDER.get(slot));
                            let val = crate::home_mark::guest_asks(id, order, regs.rbx, regs.rcx);
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_SNAPSHOT_READY => {
                            if !may_copy(regs.rcx, shared.venus_grant) {
                                wr_u64(v, SAVE_RAX, SNAPSHOT_CARD_BUSY);
                                wr_u64(v, SAVE_RIP, next_pc);
                            } else if let Some(slot_idx) = shared.pooled_slot
                                && shared
                                    .snapshot_req_vcpu
                                    .compare_exchange(
                                        u32::MAX,
                                        vcpu_id as u32,
                                        Ordering::AcqRel,
                                        Ordering::Acquire,
                                    )
                                    .is_ok()
                            {
                                let cr3 = rd_u64(v, SAVE_CR3);
                                shared
                                    .snapshot_req_cookie_gva
                                    .store(regs.rbx, Ordering::Relaxed);
                                shared.snapshot_req_flags.store(regs.rcx, Ordering::Relaxed);
                                shared.snapshot_req_cr3.store(cr3, Ordering::Relaxed);
                                shared
                                    .snapshot_req_next_rip
                                    .store(next_pc, Ordering::Relaxed);
                                // Original VM resumes cleanly with `rax = 0`; captured snapshot
                                // records `rax = 1` on this vCPU so restored clones know they
                                // woke up from a snapshot.
                                wr_u64(v, SAVE_RAX, 0);
                                wr_u64(v, SAVE_RIP, next_pc);
                                shared.snapshot_freeze.store(true, Ordering::Release);
                                pool::wake_running_vm_vcpus(slot_idx, Some(vcpu_id));
                                crate::smp::wake_bsp();
                                slice_result = VcpuSliceResult::Preempted;
                                break;
                            } else {
                                wr_u64(v, SAVE_RAX, u64::MAX);
                                wr_u64(v, SAVE_RIP, next_pc);
                            }
                        }
                        HC_ZYGOTE_HELLO => {
                            let val = if let Some(Window::Application(id, ..)) = shared.window
                                && crate::zygote_bridge::is_zygote_host(id)
                            {
                                handle_zygote_hello(id, regs.rbx as u32)
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_ZYGOTE_RECV => {
                            let val = if let Some(Window::Application(id, ..)) = shared.window
                                && crate::zygote_bridge::is_zygote_host(id)
                            {
                                let cr3 = rd_u64(v, SAVE_CR3);
                                shared.ensure_gva_range_writable(cr3, regs.rbx, regs.rcx as usize);
                                handle_zygote_recv(
                                    id,
                                    &shared.mem,
                                    cr3,
                                    regs.rbx,
                                    regs.rcx as usize,
                                )
                                .unwrap_or(u64::MAX)
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_ZYGOTE_EVENT => {
                            let val = if let Some(Window::Application(id, ..)) = shared.window
                                && crate::zygote_bridge::is_zygote_host(id)
                            {
                                let cr3 = rd_u64(v, SAVE_CR3);
                                handle_zygote_event(
                                    id,
                                    &shared.mem,
                                    cr3,
                                    regs.rbx,
                                    regs.rcx as usize,
                                )
                                .unwrap_or(u64::MAX)
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_VFS_RO => {
                            let cr3 = rd_u64(v, SAVE_CR3);
                            if let Some(ap_idx) = pool_ap_idx
                                && let Some(slot_idx) = shared.pooled_slot
                            {
                                if let Some(Window::Application(id, ..)) = shared.window {
                                    shared.ensure_gva_range_writable(
                                        cr3,
                                        regs.rbx,
                                        regs.rcx as usize,
                                    );
                                    let req = PooledVfsReq {
                                        vcpu_id,
                                        binding: id,
                                        cr3,
                                        gva: regs.rbx,
                                        len: regs.rcx as usize,
                                        next_rip: next_pc,
                                    };
                                    let submit = shared.pooled_vfs.lock().submit_direct(req);
                                    match submit {
                                        PooledVfsSubmit::SubmittedYield => {
                                            match direct_vfs::run(slot_idx, ap_idx, shared, req) {
                                                direct_vfs::Direct::Done(ret) => {
                                                    wr_u64(v, SAVE_RAX, ret);
                                                    wr_u64(v, SAVE_RIP, next_pc);
                                                }
                                                direct_vfs::Direct::Desktop => {
                                                    waiting_pooled_vfs = true;
                                                    shared.start.sleeps(
                                                        vcpu_id,
                                                        || true,
                                                        crate::cpu::now_nanos,
                                                    );
                                                    crate::smp::wake_bsp();
                                                    slice_result = VcpuSliceResult::Halted {
                                                        deadline_tsc: None,
                                                    };
                                                    break;
                                                }
                                                direct_vfs::Direct::Ended => {
                                                    wr_u64(v, SAVE_RAX, u64::MAX);
                                                    wr_u64(v, SAVE_RIP, next_pc);
                                                }
                                            }
                                        }
                                        PooledVfsSubmit::BusyYield => {
                                            shared.start.sleeps(
                                                vcpu_id,
                                                || true,
                                                crate::cpu::now_nanos,
                                            );
                                            slice_result =
                                                VcpuSliceResult::Halted { deadline_tsc: None };
                                            break;
                                        }
                                        PooledVfsSubmit::Aborted => {
                                            wr_u64(v, SAVE_RAX, u64::MAX);
                                            wr_u64(v, SAVE_RIP, next_pc);
                                        }
                                    }
                                } else {
                                    wr_u64(v, SAVE_RAX, u64::MAX);
                                    wr_u64(v, SAVE_RIP, next_pc);
                                }
                            } else {
                                let val = if let Some(Window::Application(id, ..)) = shared.window {
                                    shared.ensure_gva_range_writable(
                                        cr3,
                                        regs.rbx,
                                        regs.rcx as usize,
                                    );
                                    shared
                                        .proxy
                                        .call(
                                            ap.host_apic_id,
                                            ProxyRequest::VfsRpc {
                                                id,
                                                mem: (&*shared.mem) as *const GuestMemTable,
                                                cr3,
                                                gva: regs.rbx,
                                                len: regs.rcx as usize,
                                            },
                                            &shared.stop,
                                        )
                                        .unwrap_or(u64::MAX)
                                } else {
                                    u64::MAX
                                };
                                wr_u64(v, SAVE_RAX, val);
                                wr_u64(v, SAVE_RIP, next_pc);
                            }
                        }
                        HC_OPEN_INBOX_POLL => {
                            let cr3 = rd_u64(v, SAVE_CR3);
                            let val = if let Some(Window::Application(id, ..)) = shared.window {
                                shared.ensure_gva_range_writable(cr3, regs.rbx, regs.rcx as usize);
                                handle_open_inbox_poll(
                                    id,
                                    &shared.mem,
                                    cr3,
                                    regs.rbx,
                                    regs.rcx as usize,
                                    regs.rdx,
                                )
                                .unwrap_or(u64::MAX)
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_OPEN_INBOX_READ => {
                            let cr3 = rd_u64(v, SAVE_CR3);
                            let val = if let Some(Window::Application(id, ..)) = shared.window {
                                shared.ensure_gva_range_writable(cr3, regs.rbx, regs.rdx as usize);
                                handle_open_inbox_read(
                                    id,
                                    &shared.mem,
                                    cr3,
                                    regs.rbx,
                                    regs.rcx,
                                    regs.rdx,
                                )
                                .unwrap_or(u64::MAX)
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_CLIPBOARD_PUT => {
                            let cr3 = rd_u64(v, SAVE_CR3);
                            let val = if let Some(Window::Application(id, ..)) = shared.window {
                                handle_clipboard_put(
                                    id,
                                    &shared.mem,
                                    cr3,
                                    regs.rbx,
                                    regs.rcx as usize,
                                )
                                .unwrap_or(u64::MAX)
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_SURFACE_META => {
                            let val = if regs.rbx
                                == cranos_runtime::window_protocol_v2::WM_V2_PROBE_RBX
                                && regs.rcx == cranos_runtime::window_protocol_v2::WM_V2_PROBE_RCX
                            {
                                cranos_runtime::window_protocol_v2::WM_V2_MAGIC
                            } else if let Some(Window::Application(id, ..)) = shared.window {
                                crate::live_window::update_surface_meta(
                                    id,
                                    regs.rbx,
                                    regs.rcx as u32,
                                    regs.rdx as u32,
                                );
                                0
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_WINDOW_META_V2 => {
                            let cr3 = rd_u64(v, SAVE_CR3);
                            let val = if let Some(Window::Application(id, ..)) = shared.window {
                                shared.start.mark(Step::Window, crate::cpu::now_nanos);
                                handle_window_meta_v2(
                                    id,
                                    &shared.mem,
                                    cr3,
                                    regs.rbx,
                                    regs.rcx as usize,
                                )
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_WINDOW_POLL_V2 => {
                            let ev = if let Some(Window::Application(id, ..)) = shared.window {
                                let Some(ev) = crate::live_window::poll_event_v2(id) else {
                                    shared.stop.store(true, Ordering::Release);
                                    shared.wake_all_aps();
                                    break;
                                };
                                ev
                            } else {
                                cranos_runtime::window_protocol_v2::PollEventV2::EMPTY
                            };
                            regs.rdx = ev.rdx;
                            regs.r8 = ev.r8;
                            regs.r9 = ev.r9;
                            regs.r10 = ev.r10;
                            wr_u64(v, SAVE_RAX, ev.rax);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_WINDOW_PRESENT_V2 => {
                            let cr3 = rd_u64(v, SAVE_CR3);
                            let val = if let Some(Window::Application(id, ..)) = shared.window {
                                let res = handle_window_present_v2(
                                    id,
                                    &shared.mem,
                                    cr3,
                                    regs.rbx,
                                    regs.rcx as usize,
                                );
                                if res == 0 {
                                    shared.has_picture(id.surface);
                                }
                                res
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_CLIPBOARD_POLL => {
                            let val = if let Some(Window::Application(id, ..)) = shared.window {
                                handle_clipboard_poll(id)
                            } else {
                                0
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_CLIPBOARD_GET => {
                            let cr3 = rd_u64(v, SAVE_CR3);
                            let val = if let Some(Window::Application(id, ..)) = shared.window {
                                shared.ensure_gva_range_writable(cr3, regs.rbx, regs.rdx as usize);
                                handle_clipboard_get(
                                    id,
                                    &shared.mem,
                                    cr3,
                                    regs.rbx,
                                    regs.rcx,
                                    regs.rdx,
                                )
                                .unwrap_or(u64::MAX)
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_VENUS_PRESENT => {
                            let w = (regs.rcx >> 32) as u32;
                            let h = regs.rcx as u32;
                            let mut accepted = false;
                            if let (Some(Window::Application(id, ..)), Some(info)) =
                                (shared.window, shared.venus_grant)
                                && (1..=MAX_VM_WINDOW_W).contains(&w)
                                && (1..=MAX_VM_WINDOW_H).contains(&h)
                                && regs.rdx <= 1
                            {
                                let start = crate::cpu::now_nanos();
                                let cr3 = rd_u64(v, SAVE_CR3);
                                present_buf.resize((w * h * 4) as usize, 0);
                                let copied = {
                                    let npt_guard = shared.npt.lock();
                                    npt_guard.as_ref().is_some_and(|npt| {
                                        crate::gpu_bridge::copy_frame(
                                            info.grant,
                                            regs.rbx,
                                            present_buf,
                                            |va| {
                                                let gpa = crate::svm_mmio::user_read_gpa(
                                                    &shared.mem,
                                                    cr3,
                                                    va,
                                                )?;
                                                Some((gpa, npt.dynamic_hpa(gpa)?))
                                            },
                                        )
                                    })
                                };
                                if copied {
                                    if regs.rdx == 0 {
                                        cranos_runtime::surface::convert_xrgb(present_buf);
                                    } else {
                                        fill_alpha_opaque_swar(present_buf);
                                    }
                                    accepted = crate::live_window::publish_venus(
                                        id,
                                        w,
                                        h,
                                        present_buf,
                                        start,
                                    );
                                    if accepted {
                                        crate::smp::wake_bsp();
                                    }
                                }
                            }
                            if accepted {
                                if let Some(Window::Application(id, ..)) = shared.window {
                                    shared.has_picture(id.surface);
                                }
                                let mut dev = shared.devices.lock();
                                dev.window_w = w;
                                dev.window_h = h;
                                dev.window_presents = dev.window_presents.saturating_add(1);
                                LAST_WINDOW_W.store(w as u64, Ordering::Relaxed);
                                LAST_WINDOW_H.store(h as u64, Ordering::Relaxed);
                                LAST_WINDOW_PRESENTS.fetch_add(1, Ordering::Relaxed);
                            }
                            wr_u64(v, SAVE_RAX, if accepted { 0 } else { u64::MAX });
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_WINDOW_PRESENT | HC_WINDOW_PRESENT_GVA | HC_WINDOW_XRGB_GVA => {
                            let w = (regs.rcx >> 32) as u32;
                            let h = regs.rcx as u32;
                            let stride = regs.rdx as usize;
                            let row_bytes = (w as usize).saturating_mul(4);
                            let dims_ok = (hc != HC_WINDOW_XRGB_GVA
                                || matches!(shared.window, Some(Window::Application(..))))
                                && (1..=MAX_VM_WINDOW_W).contains(&w)
                                && (1..=MAX_VM_WINDOW_H).contains(&h)
                                && stride >= row_bytes
                                && stride.checked_mul(h as usize).is_some();
                            let mut ok_copy = false;
                            if dims_ok {
                                present_buf.resize(row_bytes * h as usize, 0);
                                if hc == HC_WINDOW_PRESENT {
                                    if let Some(span) = stride.checked_mul(h as usize)
                                        && shared.mem.is_range_backed(regs.rbx, span)
                                    {
                                        let mut ok_rows = true;
                                        for y in 0..h as usize {
                                            if !shared.mem.read_bytes(
                                                regs.rbx + (y * stride) as u64,
                                                &mut present_buf
                                                    [y * row_bytes..(y + 1) * row_bytes],
                                            ) {
                                                ok_rows = false;
                                                break;
                                            }
                                        }
                                        ok_copy = ok_rows;
                                    }
                                } else {
                                    let cr3 = rd_u64(v, SAVE_CR3);
                                    let mut ok_rows = true;
                                    'rows: for y in 0..h as usize {
                                        let Some(row_gva) =
                                            regs.rbx.checked_add((y * stride) as u64)
                                        else {
                                            ok_rows = false;
                                            break;
                                        };
                                        let mut off = 0usize;
                                        while off < row_bytes {
                                            let Some(gva) = row_gva.checked_add(off as u64) else {
                                                ok_rows = false;
                                                break 'rows;
                                            };
                                            let page_rem = 0x1000usize - ((gva as usize) & 0xFFF);
                                            let chunk = (row_bytes - off).min(page_rem);
                                            let Some(gpa) = crate::svm_mmio::translate_gva(
                                                &shared.mem,
                                                cr3,
                                                gva,
                                            ) else {
                                                ok_rows = false;
                                                break 'rows;
                                            };
                                            if !shared.mem.read_bytes(
                                                gpa,
                                                &mut present_buf[y * row_bytes + off
                                                    ..y * row_bytes + off + chunk],
                                            ) {
                                                ok_rows = false;
                                                break 'rows;
                                            }
                                            off += chunk;
                                        }
                                    }
                                    ok_copy = ok_rows;
                                }
                            }
                            if ok_copy {
                                if let Some(id) = shared.surface {
                                    shared.has_picture(id.surface);
                                    if hc != HC_WINDOW_XRGB_GVA {
                                        if crate::live_window::publish(id, w, h, present_buf) {
                                            crate::smp::wake_bsp();
                                        }
                                    } else if crate::nvgpu_ui::is_ready()
                                        && crate::vram_arbiter::can_submit_ui_gpu()
                                    {
                                        let _ = shared.proxy.call(
                                            ap.host_apic_id,
                                            ProxyRequest::WindowGpuXrgbPresent {
                                                id,
                                                w,
                                                h,
                                                buf: present_buf as *mut Vec<u8>,
                                            },
                                            &shared.stop,
                                        );
                                    } else {
                                        let import_start = crate::cpu::now_nanos();
                                        cranos_runtime::surface::convert_xrgb(present_buf);
                                        if crate::live_window::publish_cpu_xrgb(
                                            id,
                                            w,
                                            h,
                                            present_buf,
                                            import_start,
                                        ) {
                                            crate::smp::wake_bsp();
                                        }
                                    }
                                }
                                let mut dev = shared.devices.lock();
                                dev.window_w = w;
                                dev.window_h = h;
                                dev.window_presents = dev.window_presents.saturating_add(1);
                                if shared.surface.is_none() {
                                    dev.window_rgba = core::mem::take(present_buf);
                                }
                                LAST_WINDOW_W.store(w as u64, Ordering::Relaxed);
                                LAST_WINDOW_H.store(h as u64, Ordering::Relaxed);
                                LAST_WINDOW_PRESENTS.fetch_add(1, Ordering::Relaxed);
                                wr_u64(v, SAVE_RAX, 0);
                            } else {
                                if let Some(id) = shared.surface {
                                    crate::live_window::rejected(id);
                                }
                                let mut dev = shared.devices.lock();
                                dev.window_rejected = dev.window_rejected.saturating_add(1);
                                wr_u64(v, SAVE_RAX, u64::MAX);
                            }
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        _ => {
                            shared.stop.store(true, Ordering::Release);
                            shared.wake_all_aps();
                            break;
                        }
                    }
                }
                VMEXIT_HLT => {
                    local_exits.inc(ExitStat::Hlt);
                    let nrip = rd_u64(v, VMCB_NEXT_RIP);
                    let next_pc = if nrip != 0 {
                        nrip
                    } else {
                        rd_u64(v, SAVE_RIP) + 1
                    };
                    wr_u64(v, VMCB_INT_SHADOW, rd_u64(v, VMCB_INT_SHADOW) & !1);
                    wr_u64(v, SAVE_RIP, next_pc);
                    if (rd_u64(v, SAVE_RFLAGS) & (1 << 9)) == 0 {
                        // CLI + HLT on vCPU 0 means guest halted permanently.
                        if vcpu_id == 0 {
                            shared.stop.store(true, Ordering::Release);
                            shared.wake_all_aps();
                            break;
                        }
                    }
                    halted = true;
                }
                _ => {
                    let mut dev = shared.devices.lock();
                    dev.exit_code = exit_code;
                    dev.exit_info1 = exit_info1;
                    dev.exit_info2 = exit_info2;
                    dev.guest_rax = rd_u64(v, SAVE_RAX);
                    dev.guest_rip = rd_u64(v, SAVE_RIP);
                    dev.guest_cr2 = rd_u64(v, SAVE_CR2);
                    dev.guest_cr3 = rd_u64(v, SAVE_CR3);
                    dev.guest_cr4 = rd_u64(v, SAVE_CR4);
                    shared.stop.store(true, Ordering::Release);
                    shared.wake_all_aps();
                    break;
                }
            }
        }

        shared.exit_stats().flush_from(local_exits);
        if let Some(service) = shared.storage_service
            && shared.stop.load(Ordering::Acquire)
        {
            service.stopped();
        }
        if slice_result == VcpuSliceResult::Exited && vcpu_id == 0 {
            let mut dev = shared.devices.lock();
            dev.guest_rax = rd_u64(v, SAVE_RAX);
            dev.guest_rip = rd_u64(v, SAVE_RIP);
            dev.guest_cr2 = rd_u64(v, SAVE_CR2);
            dev.guest_cr3 = rd_u64(v, SAVE_CR3);
            dev.guest_cr4 = rd_u64(v, SAVE_CR4);
        }
        notify.seen_npt_gen.store(u64::MAX, Ordering::SeqCst);
        if shared.has_deferred_frees.load(Ordering::SeqCst) {
            shared.drain_deferred_frees();
        }
    }

    shared.exit_stats().flush_from(local_exits);
    vc.guest_xcr0 = guest_xcr0;
    vc.apic_base = apic_base;
    vc.local_npt_gen = local_npt_gen;
    ap.policy_epoch = policy_epoch;
    vc.halted = halted;
    vc.waiting_pooled_vfs = waiting_pooled_vfs;
    vc.vintr_armed = vintr_armed;
    vc.vmcb_clean = vmcb_clean;
    ap.host_timer = host_timer;
    slice_result
}

extern "C" fn smp_vcpu_entry(ctx: *mut ()) {
    let runner = unsafe { &*(ctx as *const VcpuRunner) };
    let shared = unsafe { &*runner.shared };

    // Reload host CR3 so this AP sees UC ECAM/MSI-X/DMA mappings added on BSP.
    unsafe {
        let cr3: u64;
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack));
        asm!("mov cr3, {}", in(reg) cr3, options(nomem, nostack));
    }

    let vcpu_id = runner.vcpu_id;
    let notify = &shared.notify[vcpu_id as usize];
    unsafe {
        core::ptr::write_bytes(runner.pages.hsave_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(runner.pages.host_vmcb_pa as *mut u8, 0, 4096);
    }

    if vcpu_id != 0 {
        // Wait in C1 HLT until guest vCPU 0 sends SIPI (or the VM stops).
        loop {
            if shared.stop.load(Ordering::Acquire) {
                if shared.live_vcpus.fetch_sub(1, Ordering::AcqRel) == 1
                    && shared.slot == SmpSlot::GpuService
                {
                    SMP_SVC_DONE.store(true, Ordering::Release);
                    crate::smp::wake_bsp();
                }
                return;
            }
            if notify.sipi_vector.load(Ordering::Acquire) != u32::MAX {
                break;
            }
            unsafe { asm!("sti; hlt; cli", options(nomem, nostack)) };
        }
    }

    let svm_caps = crate::svm::probe();
    let mut ap = ApHostContext {
        host_apic_id: runner.host_apic_id,
        hsave_pa: runner.pages.hsave_pa,
        host_vmcb_pa: runner.pages.host_vmcb_pa,
        host_fx: XsaveState::reset_default(),
        host_xsave: probe_host_xsave_avx(),
        host_ticks_per_ms: crate::smp::ap_lapic_ticks_per_ms(),
        host_timer: ApHostTimer::Periodic1ms,
        last_vmcb_pa: 0,
        vmcb_clean_supported: svm_caps.vmcb_clean,
        flush_by_asid: svm_caps.flush_by_asid,
        policy_epoch: 0,
    };
    crate::power::sync_current_core_policy(&mut ap.policy_epoch);
    let mut vc = VcpuExecContext::new(
        vcpu_id,
        runner.pages.vmcb_pa,
        1,
        runner.entry_gpa,
        runner.initial_rsi,
        runner.initial_rsp,
        shared.tsc_hz,
    );

    unsafe {
        let orig_efer = rdmsr(MSR_EFER);
        let orig_hsave = rdmsr(MSR_VM_HSAVE_PA);
        wrmsr(MSR_EFER, orig_efer | EFER_SVME);
        wrmsr(MSR_VM_HSAVE_PA, ap.hsave_pa);

        let _ = run_vcpu_slice(&mut vc, shared, &mut ap, None);

        wrmsr(MSR_VM_HSAVE_PA, orig_hsave);
        wrmsr(MSR_EFER, orig_efer);
        if shared.live_vcpus.fetch_sub(1, Ordering::AcqRel) == 1
            && shared.slot == SmpSlot::GpuService
        {
            SMP_SVC_DONE.store(true, Ordering::Release);
            crate::smp::wake_bsp();
        }
    }
}

pub(crate) struct SmpSnapshotCaptureCfg {
    pub app_key: String,
    pub image: cranos_runtime::vm_snapshot::SnapshotImage,
    /// Without copies the guest still writes its files before CranOS ends it.
    pub copies: bool,
}

pub(crate) struct SmpRunArgs<'a> {
    /// The begin of the work for this guest.
    pub asked_ns: u64,
    pub reservation: SmpVcpuReservation,
    pub pages: &'static SvmProbePages,
    pub mem: Arc<GuestMemTable>,
    pub sparse_vm_id: Option<SparseVmId>,
    pub npt_root_pa: u64,
    pub entry_gpa: u64,
    pub initial_rsi: u64,
    pub initial_rsp: u64,
    pub window: Option<Window>,
    pub surface: Option<Binding>,
    pub direct_gpu: bool,
    pub gpu_service_ctrl: bool,
    pub storage_service: Option<&'static Service>,
    pub venus_grant: Option<crate::gpu_bridge::VenusGuestInfo>,
    pub npt: Option<NptTable>,
    pub devices: SmpDevices<'a>,
    pub bsp_blk_ro: Option<crate::svm_mmio::GuestDiskFile>,
    pub bsp_volume: Option<crate::guest_volume::Volume>,
    pub snapshot_capture: Option<SmpSnapshotCaptureCfg>,
    pub snapshot_restore: Option<(Arc<crate::vm_snapshot_host::LiveVmSnapshot>, SnapshotCookie)>,
}

fn step_linux_memory_wait(
    shared: &SmpShared<'_>,
    mem_wait: &mut GuestMemoryWait,
    memory_question: &mut Option<MemoryQuestion>,
) {
    if !shared.memory_wait.load(Ordering::Acquire) {
        return;
    }
    let now_ns = crate::cpu::now_nanos();
    if !mem_wait.is_waiting() && mem_wait.on_oom_fault(now_ns) == MemoryWaitAction::EnterPause {
        if let Some(slot_idx) = shared.pooled_slot {
            pool::set_still(slot_idx, true);
        }
        if let Some(binding) = shared.surface {
            let label = crate::live_window::guest_label(binding);
            let name = if label.is_empty() {
                "Linux program"
            } else {
                label.as_str()
            };
            crate::kprintln!(
                "[svm-smp] '{name}' stands still: {} MiB are free",
                mem::free_guest_ram_bytes() >> 20
            );
            let is_app = matches!(shared.window, Some(Window::Application(..)));
            *memory_question = Some(MemoryQuestion::new_linux(binding, name, is_app));
        }
    }
    let can_grow = shared
        .npt
        .try_lock()
        .is_none_or(|guard| guard.as_ref().is_none_or(NptTable::can_grow));
    if mem_wait.poll(now_ns, mem::free_guest_ram_bytes(), can_grow) == MemoryWaitAction::Resume {
        let had_question = memory_question.take().is_some();
        if let SmpSlot::App(slot_idx) = shared.slot {
            SMP_APP_WAITS_MEMORY[slot_idx].store(false, Ordering::Release);
        }
        shared.memory_wait.store(false, Ordering::SeqCst);
        if let Some(slot_idx) = shared.pooled_slot {
            if !SMP_APP_EXTERNAL_STILL[slot_idx].load(Ordering::Acquire) {
                pool::set_still(slot_idx, false);
            }
            let parked = shared.memory_wait_parked.take_all();
            wake_vcpu_mask(slot_idx, parked as u8);
        } else {
            let _ = shared.memory_wait_parked.take_all();
            shared.wake_all_aps();
        }
        if had_question {
            crate::kprintln!(
                "[svm-smp] Linux guest has memory and goes on ({} MiB free)",
                mem::free_guest_ram_bytes() >> 20
            );
        }
    }
}

fn serve_disks(
    slot_idx: usize,
    shared: &SmpShared<'_>,
    file: &mut Option<crate::svm_mmio::GuestDiskFile>,
    volume: &mut Option<crate::guest_volume::Volume>,
) -> bool {
    let image = &SMP_APP_BLK_CHANNELS[slot_idx];
    let came = file
        .as_ref()
        .is_some_and(|file| file.step_start(shared.start.picture()));
    let mut ended = file.as_mut().is_some_and(|file| image.service_once(file));
    if ended {
        let [bytes, ns, until_taken] = image.last_reply();
        shared.start.mark(Step::Read, crate::cpu::now_nanos);
        shared.start.read(bytes, ns);
        shared.start.part(Part::Taken, || until_taken);
    }
    ended |= volume
        .as_mut()
        .is_some_and(|volume| SMP_APP_VOL_CHANNELS[slot_idx].service_volume_once(volume));
    ended |= shared
        .storage_service
        .is_some_and(|service| service.disks.step());
    if ended && !shared.blk_wait.is_taken() {
        shared.complete_blk();
    }
    ended || came
}

async fn freeze_and_drain_pooled_vfs(
    slot_idx: usize,
    shared: &SmpShared<'_>,
    copy: bool,
    bsp_blk_file: &mut Option<crate::svm_mmio::GuestDiskFile>,
    bsp_vol: &mut Option<crate::guest_volume::Volume>,
    bsp_vfs: &mut Option<BspPendingVfs>,
) -> (FreezeVfsAction, Option<u64>) {
    pool::freeze_pooled_vm(slot_idx, || {
        if let Some(file) = bsp_blk_file.as_mut() {
            let _ = SMP_APP_BLK_CHANNELS[slot_idx].service_once(file);
        }
        if let Some(vol) = bsp_vol.as_mut() {
            let _ = SMP_APP_VOL_CHANNELS[slot_idx].service_volume_once(vol);
        }
        crate::storage_bridge::serve_disks();
        let _ = shared.proxy.service_once();
        let _ = poll_pooled_vfs(slot_idx, shared, bsp_vfs);
    });

    let drain_deadline = crate::cpu::now_nanos().saturating_add(16_000_000_000);
    let ended = || crate::cpu::now_nanos() >= drain_deadline || shared.stop.load(Ordering::Acquire);
    // A snapshot cannot hold a request that the disk works on. The other requests stay in the
    // queue of the guest. vCPU 0 starts them after the snapshot. The guest is frozen, so it wakes then.
    shared.vcpu0_dev_irq_hint.store(true, Ordering::SeqCst);
    shared.wake_vcpu0_from_host();
    while !shared.pump_blk(&mut shared.devices.lock(), false) {
        if ended() {
            return (FreezeVfsAction::DeclineSnapshot, None);
        }
        if let Some(file) = bsp_blk_file.as_mut() {
            let _ = SMP_APP_BLK_CHANNELS[slot_idx].service_once(file);
        }
        if let Some(vol) = bsp_vol.as_mut() {
            let _ = SMP_APP_VOL_CHANNELS[slot_idx].service_volume_once(vol);
        }
        crate::storage_bridge::serve_disks();
        cranos_runtime::checkpoint().await;
    }
    let saved_home = match bsp_vol {
        Some(vol) if copy => {
            let Some(fingerprint) = vol.save_for_snapshot(ended).await else {
                return (FreezeVfsAction::DeclineSnapshot, None);
            };
            Some(fingerprint)
        }
        _ => None,
    };
    loop {
        let action = shared.pooled_vfs.lock().finish_for_freeze(ended());
        match action {
            FreezeVfsAction::NeedDrain => {
                crate::storage_bridge::serve_disks();
                let _ = poll_pooled_vfs(slot_idx, shared, bsp_vfs);
                cranos_runtime::checkpoint().await;
            }
            other => return (other, saved_home),
        }
    }
}

struct PooledCaptureArgs<'a> {
    copy: bool,
    saved_home: Option<u64>,
    vfs_action: FreezeVfsAction,
    capture_cfg: Option<&'a SmpSnapshotCaptureCfg>,
    t0: u64,
}

unsafe fn perform_pooled_snapshot_capture(
    slot_idx: usize,
    shared: &SmpShared<'_>,
    vcpus: &[UnsafeCell<VcpuExecContext>],
    args: PooledCaptureArgs<'_>,
) -> bool {
    let PooledCaptureArgs {
        copy,
        saved_home,
        vfs_action,
        capture_cfg,
        t0,
    } = args;
    // vCPU 0 looks at the queues of the disks again.
    let mut resolved_vfs_wake_mask = 1u8;
    let vfs_ready = match vfs_action {
        FreezeVfsAction::ReadyToSnapshot => true,
        FreezeVfsAction::ApplyReply {
            vcpu_id,
            next_rip,
            ret,
            wake_waiters_mask,
        } => {
            if let Some(cell) = vcpus.get(vcpu_id as usize) {
                let vc = unsafe { &mut *cell.get() };
                unsafe {
                    wr_u64(vc.vmcb_pa, SAVE_RAX, ret);
                    wr_u64(vc.vmcb_pa, SAVE_RIP, next_rip);
                }
                vc.waiting_pooled_vfs = false;
            }
            if vcpu_id < 8 {
                resolved_vfs_wake_mask |= 1u8 << vcpu_id;
            }
            resolved_vfs_wake_mask |= wake_waiters_mask;
            SMP_VFS_PENDING[slot_idx].store(false, Ordering::Release);
            true
        }
        FreezeVfsAction::NeedDrain | FreezeVfsAction::DeclineSnapshot => false,
    };
    let group = match shared.window {
        Some(Window::Application(id, ..)) if vfs_ready && copy => crate::zygote_bridge::saved(id),
        _ => Ok(None),
    };
    let declined = if vfs_ready {
        group.as_ref().err().copied()
    } else {
        Some("a file or disk request did not end")
    };
    if let Some(reason) = declined {
        crate::kprintln!("[vm-snapshot-smp] declined capture on slot {slot_idx}: {reason}");
        SMP_APP_SAVE_ORDER[slot_idx].clear();
        shared.snapshot_req_vcpu.store(u32::MAX, Ordering::Release);
        shared.snapshot_freeze.store(false, Ordering::Release);
        pool::unfreeze_pooled_vm(slot_idx);
        wake_vcpu_mask(slot_idx, resolved_vfs_wake_mask);
        return false;
    }

    let req_vcpu = shared.snapshot_req_vcpu.load(Ordering::Acquire) as usize;
    let cookie_gva = shared.snapshot_req_cookie_gva.load(Ordering::Relaxed);
    let flags = shared.snapshot_req_flags.load(Ordering::Relaxed);
    let cr3 = shared.snapshot_req_cr3.load(Ordering::Relaxed);
    let next_rip = shared.snapshot_req_next_rip.load(Ordering::Relaxed);
    let exit_after = (flags & SNAP_FLAG_EXIT_AFTER_CAPTURE) != 0;
    let with_card = flags & SNAP_FLAG_CARD != 0;

    // Another processor of the guest can use the card between the question and the freeze.
    if copy && !may_copy(flags, shared.venus_grant) {
        if let Some(cell) = vcpus.get(req_vcpu) {
            unsafe { wr_u64((*cell.get()).vmcb_pa, SAVE_RAX, SNAPSHOT_CARD_BUSY) };
        }
        shared.snapshot_req_vcpu.store(u32::MAX, Ordering::Release);
        shared.snapshot_freeze.store(false, Ordering::Release);
        pool::unfreeze_pooled_vm(slot_idx);
        wake_vcpu_mask(slot_idx, resolved_vfs_wake_mask);
        return false;
    }

    if !copy {
        // The guest has written its files, and its requests have ended. The end of the volume flushes
        // the disk.
        SMP_APP_SAVE_ORDER[slot_idx].clear();
        shared.snapshot_req_vcpu.store(u32::MAX, Ordering::Release);
        shared.snapshot_freeze.store(false, Ordering::Release);
        if exit_after {
            let mut dev = shared.devices.lock();
            dev.captured_snapshot_us = 1;
            dev.shutdown = Some(0);
            drop(dev);
            shared.stop.store(true, Ordering::Release);
        } else {
            pool::unfreeze_pooled_vm(slot_idx);
            wake_vcpu_mask(slot_idx, resolved_vfs_wake_mask);
        }
        return exit_after;
    }

    // The file requests of the guest have ended, so the mark covers all of its own changes.
    let home = saved_home
        .or_else(|| crate::home_mark::keep(SMP_APP_SURFACES[slot_idx].load(Ordering::Acquire)));
    let home_write_seq = home.unwrap_or(0);

    let host_tsc = unsafe { core::arch::x86_64::_rdtsc() };
    let (capture_tsc, guest_hz) = vcpus.first().map_or((host_tsc, shared.tsc_hz), |c| unsafe {
        let vmcb = (*c.get()).vmcb_pa;
        (
            crate::guest_clock::guest_tsc(vmcb, host_tsc),
            crate::guest_clock::guest_hz(vmcb),
        )
    });
    let cookie_gpa = if cookie_gva != 0 {
        unsafe { crate::svm_mmio::packet_page(&shared.mem, cr3, cookie_gva) }.unwrap_or(0)
    } else {
        0
    };

    let mut vcpu_snaps = Vec::with_capacity(vcpus.len());
    let mut smp_vcpus = Vec::with_capacity(vcpus.len());
    for (i, cell) in vcpus.iter().enumerate() {
        let vc = unsafe { &*cell.get() };
        let is_cap = i == req_vcpu;
        let vc_snap = if vc.initialized {
            let rip = if is_cap {
                next_rip
            } else {
                unsafe { rd_u64(vc.vmcb_pa, SAVE_RIP) }
            };
            let rax = if is_cap {
                1u64
            } else {
                unsafe { rd_u64(vc.vmcb_pa, SAVE_RAX) }
            };
            unsafe {
                crate::vm_snapshot_host::capture_vcpu_from_vmcb_id(
                    i as u8,
                    vc.vmcb_pa,
                    &vc.regs,
                    &vc.guest_fx,
                    vc.guest_xcr0,
                    rip,
                    rax,
                )
            }
        } else {
            VcpuSnapshot {
                vcpu_id: i as u8,
                ..VcpuSnapshot::default()
            }
        };
        vcpu_snaps.push(vc_snap);

        let vst = vc.vlapic.snapshot_state(host_tsc);
        let irr = shared.notify[i].snapshot_irr();
        smp_vcpus.push(SmpVcpuSnapshot {
            apic_base: vc.apic_base,
            x2apic: vst.x2apic,
            lapic: LapicSnapshot {
                apic_base: vc.apic_base,
                tpr: vst.tpr,
                ldr: vst.ldr,
                dfr: vst.dfr,
                svr: vst.svr,
                icr_lo: vst.icr_lo,
                icr_hi: vst.icr_hi,
                lvt: vst.lvt,
                timer_init: vst.timer_init,
                timer_dcr: vst.timer_dcr,
            },
            timer_remaining_tsc: vst.timer_remaining_tsc,
            timer_period_tsc: vst.timer_period_tsc,
            isr: vst.isr,
            irr,
            initialized: vc.initialized,
            halted: vc.halted,
            capturing: is_cap,
        });
    }

    let (device_snap, platform_snap) = {
        let dev = shared.devices.lock();
        let (pit_access, pit_periodic, pit_period) = dev.pit.snapshot_state();
        let mut virtio_devs = dev.mmio_bus.snapshot_virtio();
        // The guest gave the card back, and the next start brings another one.
        virtio_devs.retain(|d| with_card || d.base_gpa != crate::svm_mmio::RENDER_BASE);
        let (uart_ier, uart_lcr, uart_mcr, uart_scr) = dev.uart.snapshot_state();
        let dev_snap = DeviceSnapshot {
            pic_master_imr: dev.pic_imr,
            pic_slave_imr: 0xFF,
            pic_master_vec: dev.pic_vec_base,
            pic_slave_vec: dev.pic_vec_base.wrapping_add(8),
            uart_ier,
            uart_lcr,
        };
        let app_key = capture_cfg.map_or_else(String::new, |c| c.app_key.clone());
        let image = capture_cfg.map(|c| c.image).unwrap_or_default();
        let lapic0 = smp_vcpus
            .first()
            .map_or_else(LapicSnapshot::default, |s| s.lapic);
        let plat = PlatformSnapshot {
            pic_icw_step: dev.pic_icw_step,
            pic_has_icw4: dev.pic_has_icw4,
            uart_mcr,
            uart_scr,
            pit_access,
            pit_periodic,
            pit_period,
            capture_tsc,
            lapic: lapic0,
            cookie_gpa,
            cookie_gva,
            virtio_devs,
            smp_vcpus,
            app_key,
            image,
            home_write_seq,
            group: group.unwrap_or_default(),
        };
        (dev_snap, plat)
    };

    let raw_key = capture_cfg.map_or("smp_app", |c| c.app_key.as_str());
    let image_size = platform_snap.image.size;
    let is_base_template = (flags & cranos_runtime::vm_snapshot::SNAP_FLAG_BASE_TEMPLATE) != 0;
    let mut snap_name = String::with_capacity(5 + raw_key.len());
    append_smp_snapshot_name_into(Some(raw_key), is_base_template, &mut snap_name);
    let store_home_seq = if is_base_template { 0 } else { home_write_seq };

    // A passed-through device could still write into the memory. No processor of the guest runs again
    // after `stop`, and the freeze waited for the requests to the disks and to the storage service.
    let ended = shared
        .sparse_vm_id
        .filter(|_| exit_after && shared.devices.lock().pci_rt.is_none());
    let npt_guard = shared.npt.lock();
    if let Some(npt) = npt_guard.as_ref() {
        match crate::vm_snapshot_host::LiveVmSnapshot::capture_from_npt_v2(
            &snap_name,
            npt,
            guest_hz,
            vcpu_snaps,
            device_snap,
            Some(platform_snap),
            ended,
        ) {
            Ok(snap) => {
                drop(npt_guard);
                let cap_us = crate::cpu::now_nanos().saturating_sub(t0) / 1_000;
                {
                    let mut dev = shared.devices.lock();
                    dev.captured_snapshot_us = cap_us;
                    if exit_after {
                        dev.shutdown = Some(0);
                    }
                }
                crate::kprintln!(
                    "[vm-snapshot-smp] captured '{}' ({} vcpus, {} chunks = {} MiB, cookie_gpa={:#x}, home_seq={:#x}) in {} us",
                    snap_name,
                    snap.manifest.vcpus.len(),
                    snap.chunk_frames.len(),
                    snap.chunk_frames.len() * 2,
                    cookie_gpa,
                    home_write_seq,
                    cap_us,
                );
                // No later start could prove that such a copy fits the files.
                if home != Some(0) {
                    if let Some(client) = shared.venus_grant
                        && let Some(token) = snap.manifest.card(crate::svm_mmio::RENDER_BASE)
                    {
                        crate::gpu_bridge::parking::expect(client.grant, token);
                    }
                    let store_key = if is_base_template {
                        snap_name
                    } else {
                        String::from(raw_key)
                    };
                    crate::vm_snapshot_host::keep(crate::vm_snapshot_store::save::Copy {
                        snap,
                        key: store_key,
                        image_size,
                        home_write_seq: store_home_seq,
                        prepared: crate::live_window::is_hidden(
                            SMP_APP_SURFACES[slot_idx].load(Ordering::Acquire),
                        ),
                    });
                }
            }
            Err(err) => {
                crate::kprintln!("[vm-snapshot-smp] capture '{}' failed: {err}", snap_name);
            }
        }
    }

    SMP_APP_SAVE_ORDER[slot_idx].clear();
    shared.snapshot_req_vcpu.store(u32::MAX, Ordering::Release);
    shared.snapshot_freeze.store(false, Ordering::Release);
    if exit_after {
        shared.stop.store(true, Ordering::Release);
    } else {
        pool::unfreeze_pooled_vm(slot_idx);
        wake_vcpu_mask(slot_idx, resolved_vfs_wake_mask);
    }
    exit_after
}

pub(crate) async fn run_smp_guest<'a>(
    mut args: SmpRunArgs<'a>,
) -> Result<(Option<NptTable>, SmpDevices<'a>), String> {
    let slot = args.reservation.slot();
    let vcpu_count = args.reservation.len();
    let max_vcpus = match slot {
        SmpSlot::App(_) => MAX_VM_VCPUS,
        SmpSlot::GpuService => GPU_SERVICE_MAX_VCPUS,
    };
    if !(2..=max_vcpus).contains(&vcpu_count) {
        return Err(String::from("invalid SMP vCPU handle count"));
    }
    let dma_pages = ensure_vcpu_dma_pages(slot)?;
    let mode = args.reservation.take_mode();
    let pooled_slot = match (&mode, slot) {
        (ReservationMode::Pooled { active: true, .. }, SmpSlot::App(i)) => Some(i),
        _ => None,
    };
    if args.direct_gpu || args.gpu_service_ctrl || args.venus_grant.is_some() {
        crate::power::pre_spin_for_gpu_workload();
    }

    match slot {
        SmpSlot::App(i) => {
            SMP_EXIT_STATS.reset();
            PAGE_WAITS.reset();
            SMP_APP_BLK_CHANNELS[i].reset();
            SMP_APP_VOL_CHANNELS[i].reset();
        }
        SmpSlot::GpuService => {
            SMP_SVC_EXIT_STATS.reset();
            crate::gpu_bridge::reset_service_ipi_skipped();
            SMP_SVC_STATS_READY.store(true, Ordering::Release);
            SMP_SVC_DONE.store(false, Ordering::Release);
        }
    }
    // The console of a storage guest gets a byte only after a wake, so nobody looks at it each millisecond.
    let has_gpu_ctrl = args.devices.mmio_bus.has_gpu_ctrl() && args.storage_service.is_none();
    let start = Arc::new(StartRecord::new(args.asked_ns));
    args.devices.mmio_bus.record(&start);
    let demand_bitmap = args.npt.as_ref().and_then(NptTable::demand_bitmap);
    let cow_bitmap = args.npt.as_ref().and_then(NptTable::cow_bitmap);
    let tsc_hz = crate::cpu::tsc_hz();
    let restore_bundle = args.snapshot_restore.take();
    let capture_cfg = args.snapshot_capture.take();
    let is_cow_restore = restore_bundle.is_some();

    // If restoring a multi-vCPU snapshot, restore platform devices + inject per-clone cookie now.
    let restore_now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
    if let Some((ref snap, ref cookie)) = restore_bundle
        && let Some(ref plat) = snap.manifest.platform
    {
        args.devices.pic_imr = snap.manifest.device.pic_master_imr;
        args.devices.pic_vec_base = snap.manifest.device.pic_master_vec;
        args.devices.pic_icw_step = plat.pic_icw_step;
        args.devices.pic_has_icw4 = plat.pic_has_icw4;
        args.devices.uart.restore_state(
            snap.manifest.device.uart_ier,
            snap.manifest.device.uart_lcr,
            plat.uart_mcr,
            plat.uart_scr,
        );
        args.devices.pit.restore_state(
            plat.pit_access,
            plat.pit_periodic,
            plat.pit_period,
            restore_now_tsc,
        );
        args.devices.mmio_bus.restore_virtio(&plat.virtio_devs);
        if plat.cookie_gpa != 0
            && let Some(npt) = args.npt.as_mut()
        {
            crate::vm_snapshot_host::inject_cookie(
                npt,
                &args.mem,
                args.sparse_vm_id,
                plat.cookie_gpa,
                snap.cookie_version(),
                cookie,
                || {},
            )?;
        }
    }

    let shared = Box::new(SmpShared {
        slot,
        pooled_slot,
        mem: args.mem,
        sparse_vm_id: args.sparse_vm_id,
        vcpu_count: vcpu_count as u8,
        npt_root_pa: args.npt_root_pa,
        iopm_pa: args.pages.iopm_pa,
        msrpm_pa: args.pages.msrpm_pa,
        tsc_hz,
        window: args.window,
        surface: args.surface,
        start,
        direct_gpu: args.direct_gpu,
        gpu_service_ctrl: args.gpu_service_ctrl,
        storage_service: args.storage_service,
        has_gpu_ctrl,
        venus_grant: args.venus_grant,
        npt: SpinMutex::new(args.npt),
        demand_bitmap,
        cow_bitmap,
        npt_gen: Changes::new(),
        has_deferred_frees: AtomicBool::new(false),
        deferred_frees: SpinMutex::new(Vec::new()),
        vcpu0_pit_runs: AtomicBool::new(args.devices.pit_runs()),
        vcpu0_dev_irq_hint: AtomicBool::new(true),
        blk_wait: ReplyWait::new(),
        devices: SpinMutex::new(args.devices),
        stop: AtomicBool::new(false),
        memory_wait: AtomicBool::new(false),
        memory_wait_parked: ParkedVcpuMask::new(),
        live_vcpus: AtomicU32::new(vcpu_count as u32),
        cow_active: AtomicBool::new(is_cow_restore),
        snapshot_freeze: AtomicBool::new(false),
        snapshot_req_vcpu: AtomicU32::new(u32::MAX),
        snapshot_req_cookie_gva: AtomicU64::new(0),
        snapshot_req_flags: AtomicU64::new(0),
        snapshot_req_cr3: AtomicU64::new(0),
        snapshot_req_next_rip: AtomicU64::new(0),
        notify: [const { VcpuNotify::new() }; MAX_VM_VCPUS],
        proxy: BspVmProxy::new(slot),
        pooled_vfs: SpinMutex::new(PooledVfsChannel::new()),
        handed_vfs: SpinMutex::new(None),
    });

    if let Some(slot_idx) = pooled_slot {
        if let Some(id) = args.surface {
            SMP_APP_INSTANCES[slot_idx].store(id.instance, Ordering::Release);
            SMP_APP_SURFACES[slot_idx].store(id.surface, Ordering::Release);
        }
        let mut memory = crate::guest_room::Watch::of(args.surface, args.sparse_vm_id);
        pool::set_background(
            slot_idx,
            args.surface
                .is_some_and(|id| crate::live_window::is_hidden(id.surface)),
        );
        SMP_APP_SAVE_ORDER[slot_idx].open(capture_cfg.as_ref().is_some_and(|cfg| cfg.copies));
        if let Some(vg) = args.venus_grant {
            // Non-sentinel value marks slot active so `gpu_bridge` dispatches to `wake_app_vcpu0`.
            crate::gpu_bridge::set_smp_client_wake_target(
                slot_idx,
                Some(0),
                vg.grant.client_generation,
            );
        }
        if let Some(service) = args.storage_service {
            service.set_pooled_slot(Some(slot_idx));
        }
        if let Some(Window::Application(id, ..)) = args.window
            && crate::zygote_bridge::is_zygote_host(id)
        {
            crate::zygote_bridge::set_group_pooled_slot(id, Some(slot_idx));
        }

        let (vcpus, init_states): (
            Box<[UnsafeCell<VcpuExecContext>]>,
            Option<[InitialVcpuState; MAX_VM_VCPUS]>,
        ) = if let Some((ref snap, _)) = restore_bundle
            && let Some(ref plat) = snap.manifest.platform
        {
            let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
            let intercept_xsetbv = crate::svm::probe_host_xsave_avx().is_some();
            let mut states = [InitialVcpuState::WaitingSipi; MAX_VM_VCPUS];
            let mut vec: Vec<UnsafeCell<VcpuExecContext>> = Vec::with_capacity(vcpu_count);
            for i in 0..vcpu_count {
                let vc_snap = snap
                    .manifest
                    .vcpus
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| VcpuSnapshot {
                        vcpu_id: i as u8,
                        ..VcpuSnapshot::default()
                    });
                let meta = plat.smp_vcpus.get(i);
                if let Some(m) = meta {
                    shared.notify[i].ldr.store(m.lapic.ldr, Ordering::Release);
                    shared.notify[i].restore_irr(m.irr);
                    if m.initialized {
                        shared.notify[i].sipi_vector.store(0, Ordering::Release);
                    }
                    states[i] = if !m.initialized {
                        InitialVcpuState::WaitingSipi
                    } else {
                        // Start every initialized vCPU Runnable so its first 1-us slice
                        // drains IRR/timers/vcpu0 IRQs and registers its exact LAPIC timer
                        // deadline in the pool scheduler instead of stranding in Halted.
                        InitialVcpuState::Runnable
                    };
                } else {
                    states[i] = if i == 0 {
                        InitialVcpuState::Runnable
                    } else {
                        InitialVcpuState::WaitingSipi
                    };
                }
                vec.push(UnsafeCell::new(unsafe {
                    VcpuExecContext::from_snapshot(
                        i as u8,
                        dma_pages[i].vmcb_pa,
                        1,
                        &shared,
                        &vc_snap,
                        meta,
                        SnapshotVcpuRestore {
                            capture_tsc: plat.capture_tsc,
                            capture_hz: snap.manifest.tsc_hz,
                            now_tsc,
                            intercept_xsetbv,
                        },
                    )
                }));
            }
            let cap_vcpu = plat.smp_vcpus.iter().position(|m| m.capturing).unwrap_or(0);
            crate::kprintln!(
                "[vm-snapshot-smp] restoring '{}' ({} vcpus, cap_vcpu={}, pic_imr={:#x}, pic_vec={:#x}, cookie_gpa={:#x})",
                snap.name,
                vcpu_count,
                cap_vcpu,
                snap.manifest.device.pic_master_imr,
                snap.manifest.device.pic_master_vec,
                plat.cookie_gpa,
            );
            (vec.into_boxed_slice(), Some(states))
        } else {
            let mut vec: Vec<UnsafeCell<VcpuExecContext>> = Vec::with_capacity(vcpu_count);
            for (i, page) in dma_pages.iter().enumerate().take(vcpu_count) {
                vec.push(UnsafeCell::new(VcpuExecContext::new(
                    i as u8,
                    page.vmcb_pa,
                    1,
                    args.entry_gpa,
                    args.initial_rsi,
                    args.initial_rsp,
                    tsc_hz,
                )));
            }
            (vec.into_boxed_slice(), None)
        };
        let shared_static_ptr: *const SmpShared<'static> = core::ptr::from_ref(&*shared).cast();
        let vcpus_ptr = (&*vcpus) as *const [UnsafeCell<VcpuExecContext>];
        let attach_res = if let Some(ref states) = init_states {
            pool::attach_pooled_vm_with_states(
                slot_idx,
                &states[..vcpu_count],
                shared_static_ptr,
                vcpus_ptr,
            )
        } else {
            pool::attach_pooled_vm(slot_idx, vcpu_count, shared_static_ptr, vcpus_ptr)
        };
        if let Err(err) = attach_res {
            crate::gpu_bridge::set_smp_client_wake_apic(slot_idx, None);
            release_smp_slot_for(slot);
            return Err(err);
        }

        shared.start.mark(Step::Runs, crate::cpu::now_nanos);

        // Declared BEFORE `pool_guard` so async cancellation drops `pool_guard` first (quiescing
        // every pool AP worker) before BSP releases `vcpus`, `shared`, ext4 file, or volume lease.
        let mut bsp_blk_file = args.bsp_blk_ro;
        let mut bsp_vol = args.bsp_volume;
        let pool_guard = PooledVmGuard {
            slot_idx,
            shared: &shared,
        };
        // Declared AFTER `pool_guard` so async cancellation cancels any broker ticket and removes
        // any active memory-wait panel first, before `pool_guard` aborts the channel and quiesces APs.
        let mut bsp_vfs: Option<BspPendingVfs> = None;
        let mut mem_wait = GuestMemoryWait::default_linux();
        let mut memory_question: Option<MemoryQuestion> = None;

        while !shared.stop.load(Ordering::Acquire) {
            step_linux_memory_wait(&shared, &mut mem_wait, &mut memory_question);
            if shared.snapshot_freeze.load(Ordering::Acquire) {
                let t0 = crate::cpu::now_nanos();
                // The end of a session can end a guest without a copy of its memory.
                let copy =
                    shared.snapshot_req_flags.load(Ordering::Acquire) & SNAP_FLAG_LIVE_SESSION == 0
                        || SMP_APP_SAVE_ORDER[slot_idx].wants_copy();
                let (vfs_action, saved_home) = freeze_and_drain_pooled_vfs(
                    slot_idx,
                    &shared,
                    copy,
                    &mut bsp_blk_file,
                    &mut bsp_vol,
                    &mut bsp_vfs,
                )
                .await;
                let exited = unsafe {
                    perform_pooled_snapshot_capture(
                        slot_idx,
                        &shared,
                        &vcpus,
                        PooledCaptureArgs {
                            copy,
                            saved_home,
                            vfs_action,
                            capture_cfg: capture_cfg.as_ref(),
                            t0,
                        },
                    )
                };
                if exited {
                    break;
                }
            }
            let batch_deadline = crate::cpu::now_nanos().saturating_add(2_000_000);
            let mut coalesce_until = 0u64;
            loop {
                let mut did_work = serve_disks(slot_idx, &shared, &mut bsp_blk_file, &mut bsp_vol);
                if shared.proxy.service_once() {
                    did_work = true;
                }
                if poll_pooled_vfs(slot_idx, &shared, &mut bsp_vfs) {
                    did_work = true;
                }
                let now = crate::cpu::now_nanos();
                if did_work {
                    if now >= batch_deadline {
                        break;
                    }
                    // Coalesce bursty back-to-back block reads/writes without yielding to the
                    // full desktop tick between consecutive 4 KiB ext4 requests.
                    coalesce_until = now.saturating_add(150_000).min(batch_deadline);
                    continue;
                }
                if coalesce_until == 0
                    || now >= coalesce_until
                    || any_other_smp_app_pending(slot_idx)
                {
                    break;
                }
                core::hint::spin_loop();
            }
            crate::gpu_bridge::drain_pending_fb_updates();
            let _ = pool::reap_drained_workers();
            memory.look();
            cranos_runtime::checkpoint().await;
        }

        drop(memory_question);
        drop(bsp_vfs);
        drop(pool_guard);
        drop(vcpus);
        shared.drain_deferred_frees();
        crate::gpu_bridge::drain_pending_fb_updates();

        let npt = shared.npt.lock().take();
        let shared = *shared;
        let devices = shared.devices.into_inner();
        return Ok((npt, devices));
    }

    let handles = match mode {
        ReservationMode::Dedicated(h) => h,
        ReservationMode::Pooled { .. } => {
            release_smp_slot_for(slot);
            return Err(String::from("invalid dedicated SMP reservation"));
        }
    };
    for (i, h) in handles.iter().enumerate() {
        shared.notify[i]
            .host_apic_id
            .store(h.apic_id, Ordering::Release);
    }
    match slot {
        SmpSlot::App(i) => {
            if let Some(id) = args.surface {
                SMP_APP_INSTANCES[i].store(id.instance, Ordering::Release);
            }
            if let Some(vg) = args.venus_grant {
                crate::gpu_bridge::set_smp_client_wake_target(
                    i,
                    Some(handles[0].apic_id),
                    vg.grant.client_generation,
                );
            }
        }
        SmpSlot::GpuService => {
            crate::gpu_bridge::set_service_wake_apic(Some(handles[0].apic_id));
            crate::gpu_bridge::set_service_dedicated_ap(true);
        }
    }

    let runners = {
        let shared_static_ptr: *const SmpShared<'static> = core::ptr::from_ref(&*shared).cast();
        let mut runners: Vec<VcpuRunner> = Vec::with_capacity(vcpu_count);
        for (i, &h) in handles.iter().enumerate() {
            runners.push(VcpuRunner {
                shared: shared_static_ptr,
                vcpu_id: i as u8,
                host_apic_id: h.apic_id,
                pages: dma_pages[i],
                entry_gpa: args.entry_gpa,
                initial_rsi: args.initial_rsi,
                initial_rsp: args.initial_rsp,
            });
        }
        let runners = runners.into_boxed_slice();
        let mut dispatch: [(ApHandle, extern "C" fn(*mut ()), *mut ()); MAX_VM_VCPUS] =
            [(handles[0], smp_vcpu_entry, core::ptr::null_mut()); MAX_VM_VCPUS];
        for (i, &h) in handles.iter().enumerate() {
            dispatch[i] = (
                h,
                smp_vcpu_entry,
                (&runners[i] as *const VcpuRunner) as *mut (),
            );
        }
        unsafe { crate::smp::start_dedicated_aps(&dispatch[..vcpu_count]) };
        runners
    };

    // Declared BEFORE `ap_guard` so async cancellation drops `ap_guard` first (aborting the
    // channels and joining every AP) before BSP releases the ext4 file or NVMe volume lease.
    let mut bsp_blk_file = args.bsp_blk_ro;
    let mut bsp_vol = args.bsp_volume;

    // Declared AFTER `shared`, `runners`, and BSP storage handles so async cancellation drops
    // `memory_question` and `ap_guard` first, stopping and joining every AP core before cleanup.
    let ap_guard = DedicatedApGroupGuard {
        handles,
        shared: &shared,
    };
    let mut mem_wait = GuestMemoryWait::default_linux();
    let mut memory_question: Option<MemoryQuestion> = None;

    let boot_start_ns = crate::cpu::now_nanos();
    let mut next_bar1_verify_ns = boot_start_ns.saturating_add(1_500_000_000);
    while !ap_guard.handles.iter().all(|&h| crate::smp::is_ap_done(h)) {
        step_linux_memory_wait(&shared, &mut mem_wait, &mut memory_question);
        let batch_deadline = crate::cpu::now_nanos().saturating_add(2_000_000);
        match slot {
            SmpSlot::GpuService => {
                if let Some(ref mut file) = bsp_blk_file {
                    while crate::svm::AP_GPU_BLK_CHANNEL.service_once(file) {
                        if !shared.blk_wait.is_taken() {
                            shared.complete_blk();
                        }
                        if crate::cpu::now_nanos() >= batch_deadline {
                            break;
                        }
                        // Catch immediate sequential block reads during boot without sleeping.
                        let wait_until = crate::cpu::now_nanos().saturating_add(150_000);
                        while !crate::svm::AP_GPU_BLK_CHANNEL.has_pending()
                            && !ap_guard.handles.iter().all(|&h| crate::smp::is_ap_done(h))
                            && crate::cpu::now_nanos() < wait_until
                        {
                            core::hint::spin_loop();
                        }
                    }
                }
                if crate::gpu_bridge::is_service_stopping() {
                    shared.stop.store(true, Ordering::Release);
                    shared.wake_all_aps();
                }
            }
            SmpSlot::App(i) => loop {
                let mut did_work = serve_disks(i, &shared, &mut bsp_blk_file, &mut bsp_vol);
                if shared.proxy.service_once() {
                    did_work = true;
                }
                if !did_work || crate::cpu::now_nanos() >= batch_deadline {
                    break;
                }
            },
        }
        let now_ns = crate::cpu::now_nanos();
        if shared.direct_gpu && !crate::fb::bar1_writes_allowed() && now_ns >= next_bar1_verify_ns {
            next_bar1_verify_ns = now_ns.saturating_add(500_000_000);
            // Non-blocking try_lock prevents AB-BA deadlock if an AP holds `devices` while
            // waiting for BSP to service `SMP_APP_BLK_CHANNEL` or `SMP_APP_VOL_CHANNEL`.
            let bar1 = shared.devices.try_lock().and_then(|dev| {
                dev.pci_rt
                    .as_ref()
                    .and_then(crate::pci_passthrough::GpuPassthroughRuntime::primary_bar1_mapping)
            });
            if bar1.is_some() {
                crate::fb::try_verify_service_bar1_console(bar1);
            }
        }
        crate::gpu_bridge::drain_pending_fb_updates();
        cranos_runtime::checkpoint().await;
    }

    drop(memory_question);
    drop(ap_guard);
    drop(runners);
    shared.drain_deferred_frees();
    crate::gpu_bridge::drain_pending_fb_updates();

    let npt = shared.npt.lock().take();
    let shared = *shared;
    let devices = shared.devices.into_inner();
    Ok((npt, devices))
}
