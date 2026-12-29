use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use cranos_runtime::ap_service::ReplyWait;
use cranos_runtime::cow_in_flight::CowInFlight;
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_memory_wait::{
    LOOK_NS, MemoryWaitEligibility, ParkedVcpuMask, ROOM_FOR_DEVICES, SPARSE_FRAME_BYTES,
};
use cranos_runtime::mp_table::MAX_VM_VCPUS;
use cranos_runtime::page_change::Changes;
use cranos_runtime::start_record::{StartRecord, Step};
use cranos_runtime::storage_rpc::PooledVfsChannel;
use cranos_runtime::surface::Binding;

use super::super::channels::{BspPendingVfs, BspVmProxy, VcpuNotify, wake_vcpu_mask};
use super::super::slots::{
    AtomicExitStats, SMP_EXIT_STATS, SMP_SVC_EXIT_STATS, SmpSlot, app_slot_entry,
};
use crate::mem;
use crate::npt::{DemandRamBitmap, NptTable};
use crate::pci_passthrough::GpuPassthroughRuntime;
use crate::storage_bridge::Service;
use crate::svm::{Uart16550, Window};
use crate::svm_mmio::MmioBus;
use crate::sync::{CachePadded, SpinMutex};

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
    pub(in crate::svm_smp) fn pit_runs(&self) -> bool {
        self.pit.runs()
            && self.pic_icw_step == 0
            && self.pic_vec_base >= 0x20
            && self.pic_imr & 1 == 0
    }
}

pub(in crate::svm_smp) struct SmpShared<'a> {
    pub(in crate::svm_smp) slot: SmpSlot,
    pub(in crate::svm_smp) pooled_slot: Option<usize>,
    pub(in crate::svm_smp) mem: Arc<GuestMemTable>,
    pub(in crate::svm_smp) sparse_vm_id: Option<SparseVmId>,
    pub(in crate::svm_smp) vcpu_count: u8,
    pub(in crate::svm_smp) npt_root_pa: u64,
    pub(in crate::svm_smp) iopm_pa: u64,
    pub(in crate::svm_smp) msrpm_pa: u64,
    pub(in crate::svm_smp) tsc_hz: u64,
    pub(crate) window: Option<Window>,
    pub(crate) surface: Option<Binding>,
    pub(in crate::svm_smp) start: Arc<StartRecord>,
    pub(crate) direct_gpu: bool,
    pub(crate) gpu_service_ctrl: bool,
    pub(crate) storage_service: Option<&'static Service>,
    pub(crate) has_gpu_ctrl: bool,
    pub(crate) venus_grant: Option<crate::gpu_bridge::VenusGuestInfo>,
    // Drop order matches `svm.rs`: `devices` (`pci_rt`) drops before `npt`.
    pub(crate) devices: CachePadded<SpinMutex<SmpDevices<'a>>>,
    pub(crate) npt: CachePadded<SpinMutex<Option<NptTable>>>,
    pub(crate) demand_bitmap: Option<Arc<DemandRamBitmap>>,
    pub(crate) cow_bitmap: Option<Arc<DemandRamBitmap>>,
    pub(in crate::svm_smp) cow_in_flight: CowInFlight,
    pub(in crate::svm_smp) npt_gen: CachePadded<Changes>,
    pub(in crate::svm_smp) has_deferred_frees: AtomicBool,
    pub(in crate::svm_smp) deferred_frees: SpinMutex<Vec<(u64, u64)>>,
    pub(crate) vcpu0_pit_runs: AtomicBool,
    pub(crate) vcpu0_dev_irq_hint: CachePadded<AtomicBool>,
    pub(in crate::svm_smp) blk_wait: CachePadded<ReplyWait>,
    pub(crate) stop: AtomicBool,
    pub(crate) memory_wait: AtomicBool,
    pub(in crate::svm_smp) memory_wait_parked: ParkedVcpuMask,
    pub(crate) live_vcpus: AtomicU32,
    pub(crate) cow_active: AtomicBool,
    pub(crate) snapshot_freeze: AtomicBool,
    pub(in crate::svm_smp) snapshot_req_vcpu: AtomicU32,
    pub(in crate::svm_smp) snapshot_req_cookie_gva: AtomicU64,
    pub(in crate::svm_smp) snapshot_req_flags: AtomicU64,
    pub(in crate::svm_smp) snapshot_req_cr3: AtomicU64,
    pub(in crate::svm_smp) snapshot_req_next_rip: AtomicU64,
    pub(in crate::svm_smp) notify: [VcpuNotify; MAX_VM_VCPUS],
    pub(in crate::svm_smp) proxy: BspVmProxy,
    pub(in crate::svm_smp) pooled_vfs: SpinMutex<PooledVfsChannel>,
    pub(in crate::svm_smp) handed_vfs: SpinMutex<Option<BspPendingVfs>>,
}

impl SmpShared<'_> {
    pub(in crate::svm_smp) fn has_picture(&self, surface: u64) {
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
    pub(in crate::svm_smp) fn is_stopping_or_frozen(&self) -> bool {
        self.stop.load(Ordering::Acquire) || self.snapshot_freeze.load(Ordering::Acquire)
    }

    #[inline]
    pub(in crate::svm_smp) fn can_pause_for_memory(&self) -> bool {
        self.memory_rules().can_pause()
    }

    pub(super) fn memory_rules(&self) -> MemoryWaitEligibility {
        MemoryWaitEligibility {
            is_app_slot: matches!(self.slot, SmpSlot::App(_)),
            has_surface: self.surface.is_some(),
            hidden: self
                .surface
                .is_some_and(|id| crate::live_window::is_hidden(id.surface)),
            has_sparse_ram: self.sparse_vm_id.is_some(),
            is_infra_service: self.gpu_service_ctrl || self.storage_service.is_some(),
            serves_disks: self.storage_service.is_some(),
            ends: self.is_ending() || self.storage_service.is_some_and(Service::closes_volumes),
        }
    }

    // True when the user is ending this program.
    pub(in crate::svm_smp) fn is_ending(&self) -> bool {
        matches!(self.slot, SmpSlot::App(slot) if app_slot_entry(slot).ends.load(Ordering::Acquire))
    }

    // Less memory is free than this guest must leave to others.
    pub(super) fn takes_last_memory(&self) -> bool {
        let free = mem::free_guest_ram_bytes();
        free < ROOM_FOR_DEVICES && free < self.memory_rules().leaves()
    }

    pub(in crate::svm_smp) fn request_memory_pause(&self) {
        let was_waiting = if let Some(service) = self.storage_service {
            service.stands_still(&self.memory_wait)
        } else {
            if let SmpSlot::App(slot_idx) = self.slot {
                app_slot_entry(slot_idx)
                    .waits_memory
                    .store(true, Ordering::Release);
            }
            self.memory_wait.swap(true, Ordering::SeqCst)
        };
        crate::smp::wake_bsp();
        if !was_waiting {
            self.wake_all_aps();
        }
    }

    // The storage service resumes once a frame is available because the desktop can wait on it.
    pub(in crate::svm_smp) fn service_has_memory(&self, service: &Service) -> bool {
        let now_ns = crate::cpu::now_nanos();
        if service
            .clock
            .stands_ns(now_ns)
            .is_some_and(|ns| ns < LOOK_NS)
            || mem::free_guest_ram_bytes() < self.memory_rules().leaves() + SPARSE_FRAME_BYTES
        {
            return false;
        }
        if service.goes_on(&self.memory_wait) {
            // The first processor starts the disk requests that found no memory.
            self.vcpu0_dev_irq_hint.store(true, Ordering::SeqCst);
            match self.pooled_slot {
                Some(slot) => wake_vcpu_mask(slot, !0),
                None => self.wake_all_aps(),
            }
        }
        true
    }

    #[inline]
    pub(in crate::svm_smp) fn is_snapshot_frozen(&self) -> bool {
        self.snapshot_freeze.load(Ordering::Acquire)
    }

    #[inline]
    pub(in crate::svm_smp) fn exit_stats(&self) -> &'static AtomicExitStats {
        match self.slot {
            SmpSlot::App(_) => &SMP_EXIT_STATS,
            SmpSlot::GpuService => &SMP_SVC_EXIT_STATS,
        }
    }
}
