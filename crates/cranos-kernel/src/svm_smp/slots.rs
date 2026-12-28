use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Index;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use cranos_runtime::close_wait::{Order, SaveOrder};
use cranos_runtime::guest_memory::{MAX_DYNAMIC_SLOTS, MAX_SLOT_CHUNKS, SLOT_CHUNK_SIZE};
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

/// Maximum concurrent multi-vCPU Linux application VMs supported across dynamically allocated
/// lock-free 32-slot slab chunks (`16 * 32 = 512`, zero extra RAM allocated past Chunk 0 for
/// `1..=32` concurrent programs).
pub const MAX_SMP_APP_SLOTS: usize = MAX_DYNAMIC_SLOTS;

// Lock-free, non-relocating chunked slot slab backed by lazily initialized `OnceLock<Box<[T]>>`
// chunks. Hot-path lookups perform a single acquire load with zero allocation; chunks beyond
// Chunk 0 remain unallocated until higher slot indices are actually claimed.
pub(crate) struct ChunkedSlab<T, const CHUNK: usize, const MAX_CHUNKS: usize> {
    chunks: [std::sync::OnceLock<Box<[T]>>; MAX_CHUNKS],
    allocated_chunks: AtomicUsize,
}

impl<T, const CHUNK: usize, const MAX_CHUNKS: usize> ChunkedSlab<T, CHUNK, MAX_CHUNKS> {
    pub(crate) const fn new() -> Self {
        Self {
            chunks: [const { std::sync::OnceLock::new() }; MAX_CHUNKS],
            allocated_chunks: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub(crate) fn get(&self, idx: usize) -> Option<&T> {
        let chunk = idx / CHUNK;
        let offset = idx % CHUNK;
        self.chunks.get(chunk)?.get()?.get(offset)
    }

    #[inline]
    pub(crate) fn get_or_init(&self, idx: usize, mut make: impl FnMut() -> T) -> Option<&T> {
        let chunk = idx / CHUNK;
        let offset = idx % CHUNK;
        let cell = self.chunks.get(chunk)?;
        if let Some(slice) = cell.get() {
            return slice.get(offset);
        }
        let slice = cell.get_or_init(|| {
            let mut entries = Vec::with_capacity(CHUNK);
            for _ in 0..CHUNK {
                entries.push(make());
            }
            entries.into_boxed_slice()
        });
        self.allocated_chunks.fetch_max(chunk + 1, Ordering::AcqRel);
        slice.get(offset)
    }

    #[inline]
    pub(crate) fn for_each_allocated(&self, mut f: impl FnMut(usize, &T)) {
        let count = self
            .allocated_chunks
            .load(Ordering::Acquire)
            .min(MAX_CHUNKS);
        for (chunk_idx, cell) in self.chunks.iter().enumerate().take(count) {
            if let Some(slice) = cell.get() {
                let base = chunk_idx * CHUNK;
                for (off, item) in slice.iter().enumerate() {
                    f(base + off, item);
                }
            }
        }
    }

    #[inline]
    pub(crate) fn find_allocated(
        &self,
        mut pred: impl FnMut(usize, &T) -> bool,
    ) -> Option<(usize, &T)> {
        let count = self
            .allocated_chunks
            .load(Ordering::Acquire)
            .min(MAX_CHUNKS);
        for (chunk_idx, cell) in self.chunks.iter().enumerate().take(count) {
            if let Some(slice) = cell.get() {
                let base = chunk_idx * CHUNK;
                for (off, item) in slice.iter().enumerate() {
                    if pred(base + off, item) {
                        return Some((base + off, item));
                    }
                }
            }
        }
        None
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SmpSlot {
    App(usize),
    GpuService,
}

pub(super) struct SmpAppSlot {
    pub(super) pages: SpinMutex<Option<[VcpuDmaPages; MAX_VM_VCPUS]>>,
    pub(super) active: AtomicBool,
    pub(super) instance: AtomicU64,
    pub(super) surface: AtomicU64,
    pub(super) save_order: SaveOrder,
    pub(super) waits_memory: AtomicBool,
    /// The person ends this program.
    pub(super) ends: AtomicBool,
    pub(super) external_still: AtomicBool,
    pub(super) proxy_pending: AtomicBool,
    pub(super) vfs_pending: AtomicBool,
    pub(super) blk_channel: ApBlkChannel,
    pub(super) vol_channel: ApBlkChannel,
}

impl SmpAppSlot {
    fn new() -> Self {
        Self {
            pages: SpinMutex::new(None),
            active: AtomicBool::new(false),
            instance: AtomicU64::new(0),
            surface: AtomicU64::new(0),
            save_order: SaveOrder::new(),
            waits_memory: AtomicBool::new(false),
            ends: AtomicBool::new(false),
            external_still: AtomicBool::new(false),
            proxy_pending: AtomicBool::new(false),
            vfs_pending: AtomicBool::new(false),
            blk_channel: ApBlkChannel::new(),
            vol_channel: ApBlkChannel::new(),
        }
    }
}

static SMP_APP_SLOTS: ChunkedSlab<SmpAppSlot, SLOT_CHUNK_SIZE, MAX_SLOT_CHUNKS> =
    ChunkedSlab::new();
pub(super) static SMP_SVC_PAGES: SpinMutex<Option<[VcpuDmaPages; GPU_SERVICE_MAX_VCPUS]>> =
    SpinMutex::new(None);
pub(super) static SMP_SVC_ACTIVE: AtomicBool = AtomicBool::new(false);
pub(super) static SMP_SVC_DONE: AtomicBool = AtomicBool::new(true);
pub(super) static SMP_SVC_STATS_READY: AtomicBool = AtomicBool::new(false);

#[inline]
pub(super) fn try_app_slot_entry(slot: usize) -> Option<&'static SmpAppSlot> {
    SMP_APP_SLOTS.get(slot)
}

#[inline]
pub(super) fn app_slot_entry(slot: usize) -> &'static SmpAppSlot {
    SMP_APP_SLOTS
        .get_or_init(slot, SmpAppSlot::new)
        .expect("SMP app slot index within MAX_SMP_APP_SLOTS")
}

/// Lock-free indexable view of per-app block-image proxy channels backed by chunked slabs.
pub struct SmpAppBlkChannels;

impl Index<usize> for SmpAppBlkChannels {
    type Output = ApBlkChannel;

    #[inline]
    fn index(&self, slot: usize) -> &Self::Output {
        &app_slot_entry(slot).blk_channel
    }
}

/// Lock-free indexable view of per-app writable volume proxy channels backed by chunked slabs.
pub struct SmpAppVolChannels;

impl Index<usize> for SmpAppVolChannels {
    type Output = ApBlkChannel;

    #[inline]
    fn index(&self, slot: usize) -> &Self::Output {
        &app_slot_entry(slot).vol_channel
    }
}

pub(super) struct SmpVfsPendingFlags;

impl Index<usize> for SmpVfsPendingFlags {
    type Output = AtomicBool;

    #[inline]
    fn index(&self, slot: usize) -> &Self::Output {
        &app_slot_entry(slot).vfs_pending
    }
}

/// Per-app block-image proxy channels (dynamically grown in 32-slot chunks).
pub static SMP_APP_BLK_CHANNELS: SmpAppBlkChannels = SmpAppBlkChannels;
/// Per-app writable volume proxy channels (dynamically grown in 32-slot chunks).
pub static SMP_APP_VOL_CHANNELS: SmpAppVolChannels = SmpAppVolChannels;
pub(super) static SMP_VFS_PENDING: SmpVfsPendingFlags = SmpVfsPendingFlags;

/// Gives an order to the supervisor of the pooled SMP app that owns `surface_id`.
pub fn give_order(surface_id: u64, order: Order) -> bool {
    let Some((slot, entry)) = app_slot_with_entry(surface_id) else {
        return false;
    };
    entry.save_order.give(order);
    let _ = pool::wake_vm_vcpu(slot, 0);
    true
}

/// Lets all processors of a guest stand still, or lets them go on. Returns false before its first
/// instruction.
pub fn set_still(surface_id: u64, still: bool) -> bool {
    app_slot_with_entry(surface_id)
        .inspect(|&(slot, entry)| {
            entry.external_still.store(still, Ordering::Release);
            let effective = still || entry.waits_memory.load(Ordering::Acquire);
            pool::set_still(slot, effective);
        })
        .is_some()
}

/// True when the Linux guest owning `surface_id` is paused waiting for free memory.
pub fn waits_for_memory(surface_id: u64) -> bool {
    app_slot_with_entry(surface_id)
        .is_some_and(|(_, entry)| entry.waits_memory.load(Ordering::Acquire))
}

/// A program that ends gets some of the memory that the others leave free. `false`: the person keeps it after all.
pub fn set_ending(surface_id: u64, ends: bool) {
    if let Some((_, entry)) = app_slot_with_entry(surface_id) {
        entry.ends.store(ends, Ordering::Release);
    }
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

fn app_slot_with_entry(surface_id: u64) -> Option<(usize, &'static SmpAppSlot)> {
    SMP_APP_SLOTS.find_allocated(|_, entry| {
        entry.active.load(Ordering::Acquire) && entry.surface.load(Ordering::Acquire) == surface_id
    })
}

fn app_slot(surface_id: u64) -> Option<usize> {
    app_slot_with_entry(surface_id).map(|(slot, _)| slot)
}

pub fn save_order(surface_id: u64) -> Option<&'static SaveOrder> {
    app_slot_with_entry(surface_id).map(|(_, entry)| &entry.save_order)
}

/// Returns the surface of the first active pooled SMP app slot (used by `POST /vm/snapshot/app`).
pub fn active_app_surface() -> Option<u64> {
    let mut found = None;
    SMP_APP_SLOTS.for_each_allocated(|_, entry| {
        if found.is_none() && entry.active.load(Ordering::Acquire) {
            let sid = entry.surface.load(Ordering::Acquire);
            if sid != 0 {
                found = Some(sid);
            }
        }
    });
    found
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
#[inline]
fn slot_has_disk_request(entry: &SmpAppSlot) -> bool {
    entry.blk_channel.has_pending()
        || entry.vol_channel.has_pending()
        || entry.vfs_pending.load(Ordering::Acquire)
}

pub(super) fn has_disk_request(slot: usize) -> bool {
    try_app_slot_entry(slot).is_some_and(slot_has_disk_request)
}

/// A guest that waits for a slow disk can be silent for a long time. It is not dead. Each request ends
/// after a limit, also without an answer of the disk.
pub fn waits_for_disk(surface_id: u64) -> bool {
    app_slot_with_entry(surface_id).is_some_and(|(_, entry)| slot_has_disk_request(entry))
}

#[inline]
pub(super) fn any_other_smp_app_pending(self_slot: usize) -> bool {
    SMP_APP_SLOTS
        .find_allocated(|i, entry| {
            i != self_slot
                && entry.active.load(Ordering::Relaxed)
                && (slot_has_disk_request(entry) || entry.proxy_pending.load(Ordering::Acquire))
        })
        .is_some()
}

/// Returns `true` if any active SMP AP app slot currently needs an immediate BSP tick.
#[inline]
pub fn any_smp_app_pending() -> bool {
    SMP_APP_SLOTS
        .find_allocated(|_, entry| {
            entry.active.load(Ordering::Acquire)
                && (slot_has_disk_request(entry) || entry.proxy_pending.load(Ordering::Acquire))
                && entry.instance.load(Ordering::Acquire) != 0
        })
        .is_some()
}

/// Invokes `f` with each active SMP AP app instance ID that needs an immediate BSP tick, without
/// stack array limits or heap allocation.
pub fn for_each_pending_smp_app_instance(mut f: impl FnMut(u64)) {
    SMP_APP_SLOTS.for_each_allocated(|_, entry| {
        if !entry.active.load(Ordering::Acquire) {
            return;
        }
        if slot_has_disk_request(entry) || entry.proxy_pending.load(Ordering::Acquire) {
            let id = entry.instance.load(Ordering::Acquire);
            if id != 0 {
                f(id);
            }
        }
    });
}

pub(crate) fn try_acquire_smp_slot_for(slot: SmpSlot) -> bool {
    let flag = match slot {
        SmpSlot::App(i) => match SMP_APP_SLOTS.get_or_init(i, SmpAppSlot::new) {
            Some(entry) => &entry.active,
            None => return false,
        },
        SmpSlot::GpuService => &SMP_SVC_ACTIVE,
    };
    flag.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
}

pub(crate) fn release_smp_slot_for(slot: SmpSlot) {
    match slot {
        SmpSlot::App(i) => {
            if let Some(entry) = try_app_slot_entry(i) {
                entry.instance.store(0, Ordering::Release);
                let sid = entry.surface.swap(0, Ordering::AcqRel);
                if sid != 0 {
                    #[cfg(feature = "wgpu-custom")]
                    crate::wgpu_custom::revoke_surface_shaders(sid);
                }
                entry.save_order.clear();
                entry.waits_memory.store(false, Ordering::Release);
                entry.ends.store(false, Ordering::Release);
                entry.external_still.store(false, Ordering::Release);
                entry.proxy_pending.store(false, Ordering::Release);
                entry.vfs_pending.store(false, Ordering::Release);
                entry.active.store(false, Ordering::Release);
            }
        }
        SmpSlot::GpuService => {
            SMP_SVC_DONE.store(true, Ordering::Release);
            SMP_SVC_ACTIVE.store(false, Ordering::Release);
        }
    }
}

/// Acquires the lowest free multi-vCPU AP app slot (`0..MAX_SMP_APP_SLOTS`), allocating a new
/// 32-slot chunk only when all lower chunks are full.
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
        SmpSlot::App(i) => match SMP_APP_SLOTS.get_or_init(i, SmpAppSlot::new) {
            Some(entry) => alloc_vcpu_dma_array(&entry.pages),
            None => Err(String::from("invalid SMP app slot index")),
        },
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
