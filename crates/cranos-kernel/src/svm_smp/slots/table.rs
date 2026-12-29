use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::close_wait::{Order, SaveOrder};
use cranos_runtime::guest_memory::{MAX_DYNAMIC_SLOTS, MAX_SLOT_CHUNKS, SLOT_CHUNK_SIZE};
use cranos_runtime::mp_table::{GPU_SERVICE_MAX_VCPUS, MAX_VM_VCPUS};

use super::super::pool;
use super::consts::{SmpSlot, VcpuDmaPages};
use super::slab::ChunkedSlab;
use crate::svm_mmio::ApBlkChannel;
use crate::sync::SpinMutex;

/// Maximum concurrent multi-vCPU Linux application VMs supported across dynamically allocated
/// lock-free 32-slot slab chunks (`16 * 32 = 512`, zero extra RAM allocated past Chunk 0 for
/// `1..=32` concurrent programs).
pub const MAX_SMP_APP_SLOTS: usize = MAX_DYNAMIC_SLOTS;

pub(in super::super) struct SmpAppSlot {
    pub(in super::super) pages: SpinMutex<Option<[VcpuDmaPages; MAX_VM_VCPUS]>>,
    pub(in super::super) active: AtomicBool,
    pub(in super::super) instance: AtomicU64,
    pub(in super::super) surface: AtomicU64,
    pub(in super::super) save_order: SaveOrder,
    pub(in super::super) waits_memory: AtomicBool,
    // The person ends this program.
    pub(in super::super) ends: AtomicBool,
    pub(in super::super) external_still: AtomicBool,
    pub(in super::super) proxy_pending: AtomicBool,
    pub(in super::super) vfs_pending: AtomicBool,
    pub(in super::super) blk_channel: ApBlkChannel,
    pub(in super::super) vol_channel: ApBlkChannel,
}

impl SmpAppSlot {
    pub(super) fn new() -> Self {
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

pub(super) static SMP_APP_SLOTS: ChunkedSlab<SmpAppSlot, SLOT_CHUNK_SIZE, MAX_SLOT_CHUNKS> =
    ChunkedSlab::new();
pub(super) static SMP_SVC_PAGES: SpinMutex<Option<[VcpuDmaPages; GPU_SERVICE_MAX_VCPUS]>> =
    SpinMutex::new(None);
static SMP_SVC_ACTIVE: AtomicBool = AtomicBool::new(false);
pub(in super::super) static SMP_SVC_DONE: AtomicBool = AtomicBool::new(true);
pub(in super::super) static SMP_SVC_STATS_READY: AtomicBool = AtomicBool::new(false);

#[inline]
pub(in super::super) fn try_app_slot_entry(slot: usize) -> Option<&'static SmpAppSlot> {
    SMP_APP_SLOTS.get(slot)
}

#[inline]
pub(in super::super) fn app_slot_entry(slot: usize) -> &'static SmpAppSlot {
    SMP_APP_SLOTS
        .get_or_init(slot, SmpAppSlot::new)
        .expect("SMP app slot index within MAX_SMP_APP_SLOTS")
}

pub(super) fn app_slot_with_entry(surface_id: u64) -> Option<(usize, &'static SmpAppSlot)> {
    SMP_APP_SLOTS.find_allocated(|_, entry| {
        entry.active.load(Ordering::Acquire) && entry.surface.load(Ordering::Acquire) == surface_id
    })
}

fn app_slot(surface_id: u64) -> Option<usize> {
    app_slot_with_entry(surface_id).map(|(slot, _)| slot)
}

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

pub(crate) fn is_smp_service_active() -> bool {
    SMP_SVC_ACTIVE.load(Ordering::Acquire)
}

pub(crate) fn is_smp_service_done() -> bool {
    SMP_SVC_DONE.load(Ordering::Acquire)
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
