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
use cranos_runtime::start_record::{Part, StartRecord, Step};
use cranos_runtime::storage_rpc::PooledVfsChannel;
use cranos_runtime::surface::Binding;
use cranos_runtime::vlapic::{IcrAction, IpiDest, VirtualLapic};

use super::channels::{BspPendingVfs, BspVmProxy, VcpuNotify, wake_vcpu_mask};
use super::pool;
use super::slots::{
    AtomicExitStats, ExitStat, LocalExitCounts, PAGE_WAITS, SMP_APP_BLK_CHANNELS,
    SMP_APP_VOL_CHANNELS, SMP_EXIT_STATS, SMP_SVC_EXIT_STATS, SMP_VFS_PENDING, SmpSlot,
    VcpuDmaPages, app_slot_entry, release_smp_slot_for,
};
use crate::mem;
use crate::npt::{DemandRamBitmap, NptTable};
use crate::pci_passthrough::GpuPassthroughRuntime;
use crate::smp::ApHandle;
use crate::storage_bridge::Service;
use crate::svm::{Uart16550, VMCB_CLEAN_NP, VMCB_TLB_CONTROL, Window, pending_device_irq, wr_u8};
use crate::svm_mmio::{ApBlkChannel, MmioBus};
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
    pub(super) fn pit_runs(&self) -> bool {
        self.pit.runs()
            && self.pic_icw_step == 0
            && self.pic_vec_base >= 0x20
            && self.pic_imr & 1 == 0
    }
}

pub(super) struct SmpShared<'a> {
    pub(super) slot: SmpSlot,
    pub(super) pooled_slot: Option<usize>,
    pub(super) mem: Arc<GuestMemTable>,
    pub(super) sparse_vm_id: Option<SparseVmId>,
    pub(super) vcpu_count: u8,
    pub(super) npt_root_pa: u64,
    pub(super) iopm_pa: u64,
    pub(super) msrpm_pa: u64,
    pub(super) tsc_hz: u64,
    pub(crate) window: Option<Window>,
    pub(crate) surface: Option<Binding>,
    pub(super) start: Arc<StartRecord>,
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
    pub(super) cow_in_flight: CowInFlight,
    pub(super) npt_gen: CachePadded<Changes>,
    pub(super) has_deferred_frees: AtomicBool,
    pub(super) deferred_frees: SpinMutex<Vec<(u64, u64)>>,
    pub(crate) vcpu0_pit_runs: AtomicBool,
    pub(crate) vcpu0_dev_irq_hint: CachePadded<AtomicBool>,
    pub(super) blk_wait: CachePadded<ReplyWait>,
    pub(crate) stop: AtomicBool,
    pub(crate) memory_wait: AtomicBool,
    pub(super) memory_wait_parked: ParkedVcpuMask,
    pub(crate) live_vcpus: AtomicU32,
    pub(crate) cow_active: AtomicBool,
    pub(crate) snapshot_freeze: AtomicBool,
    pub(super) snapshot_req_vcpu: AtomicU32,
    pub(super) snapshot_req_cookie_gva: AtomicU64,
    pub(super) snapshot_req_flags: AtomicU64,
    pub(super) snapshot_req_cr3: AtomicU64,
    pub(super) snapshot_req_next_rip: AtomicU64,
    pub(super) notify: [VcpuNotify; MAX_VM_VCPUS],
    pub(super) proxy: BspVmProxy,
    pub(super) pooled_vfs: SpinMutex<PooledVfsChannel>,
    pub(super) handed_vfs: SpinMutex<Option<BspPendingVfs>>,
}

impl<'a> SmpShared<'a> {
    pub(super) fn has_picture(&self, surface: u64) {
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
    pub(super) fn is_stopping_or_frozen(&self) -> bool {
        self.stop.load(Ordering::Acquire) || self.snapshot_freeze.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn can_pause_for_memory(&self) -> bool {
        self.memory_rules().can_pause()
    }

    fn memory_rules(&self) -> MemoryWaitEligibility {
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

    /// The person ends this program.
    pub(super) fn is_ending(&self) -> bool {
        matches!(self.slot, SmpSlot::App(slot) if app_slot_entry(slot).ends.load(Ordering::Acquire))
    }

    /// Less memory is free than this guest has to leave to others.
    fn takes_last_memory(&self) -> bool {
        let free = mem::free_guest_ram_bytes();
        free < ROOM_FOR_DEVICES && free < self.memory_rules().leaves()
    }

    pub(super) fn request_memory_pause(&self) {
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

    /// The storage service goes on when it finds a block for itself. Its processors look for it themselves, because the
    /// desktop can wait for an answer of the service.
    pub(super) fn service_has_memory(&self, service: &Service) -> bool {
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
    pub(super) fn is_snapshot_frozen(&self) -> bool {
        self.snapshot_freeze.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn exit_stats(&self) -> &'static AtomicExitStats {
        match self.slot {
            SmpSlot::App(_) => &SMP_EXIT_STATS,
            SmpSlot::GpuService => &SMP_SVC_EXIT_STATS,
        }
    }

    /// A block for a processor of the guest.
    #[inline]
    pub(super) fn alloc_sparse_frame(&self) -> Option<u64> {
        (!self.takes_last_memory())
            .then(|| self.frame_for_device())
            .flatten()
    }

    // A demand-zero block for a processor of the guest, preferring pre-zeroed free frames.
    #[inline]
    pub(super) fn alloc_sparse_frame_zeroed(&self) -> Option<(u64, bool)> {
        (!self.takes_last_memory())
            .then(|| self.frame_for_device_zeroed())
            .flatten()
    }

    /// A block for a device of the guest. The processors left the last ones for it.
    #[inline]
    pub(super) fn frame_for_device(&self) -> Option<u64> {
        self.sparse_vm_id.and_then(mem::alloc_sparse_guest_frame)
    }

    #[inline]
    pub(super) fn frame_for_device_zeroed(&self) -> Option<(u64, bool)> {
        self.sparse_vm_id
            .and_then(mem::alloc_sparse_guest_frame_zeroed)
    }

    #[inline]
    pub(super) fn free_sparse_frame(&self, hpa: u64) {
        if let Some(id) = self.sparse_vm_id {
            let _ = mem::free_sparse_guest_frame(id, hpa);
        }
    }

    #[inline]
    pub(super) fn free_sparse_frame_clean(&self, hpa: u64) {
        if let Some(id) = self.sparse_vm_id {
            let _ = mem::free_sparse_guest_frame_clean(id, hpa);
        }
    }

    pub(super) fn ns_since(&self, began: u64) -> u64 {
        // SAFETY: the instruction only reads the clock of this processor.
        self.ns_between(began, unsafe { core::arch::x86_64::_rdtsc() })
    }

    pub(super) fn ns_between(&self, began: u64, ended: u64) -> u64 {
        ended.saturating_sub(began).saturating_mul(1000) / (self.tsc_hz / 1_000_000).max(1)
    }

    /// Gives the guest own memory for a write of a device. `false`: no block is free, and the guest stands still or ends.
    /// The caller leaves the request as it is, and the guest asks again when it goes on. The graphics service cannot
    /// wait. It gets `true`, and [`GuestMemTable`] refuses the write.
    pub(super) fn ensure_ram_mapped(&self, gpa: u64, len: usize) -> bool {
        let Some(done) = self.map_ram(gpa, len) else {
            return true;
        };
        if done && !self.takes_last_memory() {
            return true;
        }
        let rules = self.memory_rules();
        if rules.can_pause() {
            self.request_memory_pause();
        } else if !done && rules.is_program() {
            // Nobody waits for a program that CranOS prepares. The others need the memory.
            self.stop.store(true, Ordering::Release);
            self.wake_all_aps();
        }
        done || !rules.is_program() && !rules.can_pause()
    }

    /// Returns `None` when the guest already has the whole range, else the success.
    fn map_ram(&self, gpa: u64, len: usize) -> Option<bool> {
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
                return None;
            }
            let began = unsafe { core::arch::x86_64::_rdtsc() };
            let done = self.npt.lock().as_mut().is_some_and(|npt| {
                npt.ensure_ram_range_writable_with_zeroed(
                    gpa,
                    len,
                    || self.frame_for_device_zeroed(),
                    || self.frame_for_device(),
                    || _ = self.leave_old_pages(),
                )
                .is_ok()
            });
            self.start
                .part(if need_cow { Part::Copy } else { Part::Empty }, || {
                    self.ns_since(began)
                });
            return Some(done);
        }
        if let Some(ref bm) = self.demand_bitmap
            && !bm.is_range_mapped(gpa, len)
        {
            let began = unsafe { core::arch::x86_64::_rdtsc() };
            let done = self.npt.lock().as_mut().is_some_and(|npt| {
                npt.ensure_ram_range_mapped_with_zeroed(gpa, len, || self.frame_for_device_zeroed())
                    .is_ok()
            });
            self.start.part(Part::Empty, || self.ns_since(began));
            return Some(done);
        }
        None
    }

    /// Calls [`Self::ensure_ram_mapped`] for the pages of a range that the guest names by its own addresses. A page that
    /// the guest does not have ends the range. The writer of the answer refuses it.
    pub(super) unsafe fn ensure_gva_range_writable(&self, cr3: u64, gva: u64, len: usize) -> bool {
        let mut off = 0usize;
        while off < len {
            let Some(cur) = gva.checked_add(off as u64) else {
                break;
            };
            let page_rem = 0x1000usize - ((cur as usize) & 0xFFF);
            let chunk = (len - off).min(page_rem);
            let Some(gpa) = (unsafe { crate::svm_mmio::translate_gva(&self.mem, cr3, cur) }) else {
                break;
            };
            if !self.ensure_ram_mapped(gpa, chunk) {
                return false;
            }
            off += chunk;
        }
        true
    }

    pub(super) fn leave_old_pages(&self) -> u64 {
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

    pub(super) unsafe fn leave_old_pages_from(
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

    pub(super) fn defer_sparse_frees(&self, required_npt_gen: u64, hpas: &[u64]) {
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

    pub(super) fn drain_deferred_frees(&self) {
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

    pub(super) fn wake_all_aps(&self) {
        if let Some(slot_idx) = self.pooled_slot {
            pool::wake_running_vm_vcpus(slot_idx, None);
            crate::smp::wake_bsp();
        } else {
            for i in 0..self.vcpu_count {
                crate::smp::wake_ap(self.notify[i as usize].host_apic_id.load(Ordering::Acquire));
            }
        }
    }

    pub(super) fn wake_vcpu0(&self, sender_vcpu: u8, local_exits: &mut LocalExitCounts) {
        if sender_vcpu != 0 && !self.wake_vcpu0_from_host() {
            local_exits.inc(ExitStat::IpiSkipped);
        }
    }

    pub(super) fn note_pit(
        &self,
        dev: &SmpDevices<'_>,
        sender_vcpu: u8,
        local_exits: &mut LocalExitCounts,
    ) {
        let runs = dev.pit_runs();
        if !self.vcpu0_pit_runs.swap(runs, Ordering::SeqCst) && runs {
            self.wake_vcpu0(sender_vcpu, local_exits);
        }
    }

    pub(super) fn wake_vcpu0_from_host(&self) -> bool {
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

    pub(super) fn has_blk_reply(&self) -> bool {
        (match self.slot {
            SmpSlot::App(i) => {
                SMP_APP_BLK_CHANNELS[i].has_reply() || SMP_APP_VOL_CHANNELS[i].has_reply()
            }
            SmpSlot::GpuService => crate::svm::AP_GPU_BLK_CHANNEL.has_reply(),
        }) || self
            .storage_service
            .is_some_and(|service| service.disks.has_reply())
    }

    pub(super) fn has_free_blk_reply(&self) -> bool {
        self.blk_wait.is_free(self.has_blk_reply())
    }

    pub(super) fn wait_for_disk(&self, gpa: u64, channel: &ApBlkChannel) {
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

    pub(super) fn pump_blk(&self, dev: &mut SmpDevices<'_>, start: bool) -> bool {
        let mut ensure_ram = |gpa: u64, len: usize| self.ensure_ram_mapped(gpa, len);
        unsafe { dev.mmio_bus.pump_blk(start, &self.mem, &mut ensure_ram) }
    }

    pub(super) fn complete_blk(&self) {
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

    pub(super) fn dispatch_icr(
        &self,
        sender: u8,
        action: IcrAction,
        local_exits: &mut LocalExitCounts,
    ) {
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

    pub(super) fn matches_dest(&self, target: u8, dest: IpiDest, sender: u8) -> bool {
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

pub(super) struct VcpuRunner {
    pub(super) shared: *const SmpShared<'static>,
    pub(super) vcpu_id: u8,
    pub(super) host_apic_id: u32,
    pub(super) pages: VcpuDmaPages,
    pub(super) entry_gpa: u64,
    pub(super) initial_rsi: u64,
    pub(super) initial_rsp: u64,
}

unsafe impl Send for VcpuRunner {}

pub(super) struct DedicatedApGroupGuard<'s, 'a> {
    pub(super) handles: Vec<ApHandle>,
    pub(super) shared: &'s SmpShared<'a>,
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
        if let Some(service) = self.shared.storage_service {
            service.goes_on(&self.shared.memory_wait);
        }
        release_smp_slot_for(self.shared.slot);
    }
}

pub(super) struct PooledVmGuard<'s, 'a> {
    pub(super) slot_idx: usize,
    pub(super) shared: &'s SmpShared<'a>,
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
        if let Some(service) = self.shared.storage_service {
            service.goes_on(&self.shared.memory_wait);
        }
        drop(self.shared.handed_vfs.lock().take());
        crate::gpu_bridge::set_smp_client_wake_apic(self.slot_idx, None);
        release_smp_slot_for(self.shared.slot);
    }
}
