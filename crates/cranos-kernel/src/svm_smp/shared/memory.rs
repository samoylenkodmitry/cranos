use core::sync::atomic::Ordering;

use cranos_runtime::start_record::Part;

use super::super::slots::PAGE_WAITS;
use super::state::SmpShared;
use crate::mem;
use crate::svm::{VMCB_CLEAN_NP, VMCB_TLB_CONTROL, wr_u8};

impl SmpShared<'_> {
    // A block for a processor of the guest.
    #[inline]
    pub(in crate::svm_smp) fn alloc_sparse_frame(&self) -> Option<u64> {
        (!self.takes_last_memory())
            .then(|| self.frame_for_device())
            .flatten()
    }

    // A demand-zero block for a processor of the guest, preferring pre-zeroed free frames.
    #[inline]
    pub(in crate::svm_smp) fn alloc_sparse_frame_zeroed(&self) -> Option<(u64, bool)> {
        (!self.takes_last_memory())
            .then(|| self.frame_for_device_zeroed())
            .flatten()
    }

    // A block for a device of the guest; processors reserve the last frames for devices.
    #[inline]
    pub(in crate::svm_smp) fn frame_for_device(&self) -> Option<u64> {
        self.sparse_vm_id.and_then(mem::alloc_sparse_guest_frame)
    }

    #[inline]
    pub(in crate::svm_smp) fn frame_for_device_zeroed(&self) -> Option<(u64, bool)> {
        self.sparse_vm_id
            .and_then(mem::alloc_sparse_guest_frame_zeroed)
    }

    #[inline]
    pub(in crate::svm_smp) fn free_sparse_frame(&self, hpa: u64) {
        if let Some(id) = self.sparse_vm_id {
            let _ = mem::free_sparse_guest_frame(id, hpa);
        }
    }

    #[inline]
    pub(in crate::svm_smp) fn free_sparse_frame_clean(&self, hpa: u64) {
        if let Some(id) = self.sparse_vm_id {
            let _ = mem::free_sparse_guest_frame_clean(id, hpa);
        }
    }

    pub(in crate::svm_smp) fn ns_since(&self, began: u64) -> u64 {
        // SAFETY: the instruction only reads the clock of this processor.
        self.ns_between(began, unsafe { core::arch::x86_64::_rdtsc() })
    }

    pub(in crate::svm_smp) fn ns_between(&self, began: u64, ended: u64) -> u64 {
        ended.saturating_sub(began).saturating_mul(1000) / (self.tsc_hz / 1_000_000).max(1)
    }

    // Gives the guest own memory for a device write. Returns `false` when no block is free and
    // the guest pauses or stops; the graphics service cannot wait and gets `true`.
    pub(in crate::svm_smp) fn ensure_ram_mapped(&self, gpa: u64, len: usize) -> bool {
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

    // Returns `None` when the guest already has the whole range, else whether mapping succeeded.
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

    // Calls `ensure_ram_mapped` across guest-virtual pages; stops at an unmapped page.
    pub(in crate::svm_smp) unsafe fn ensure_gva_range_writable(
        &self,
        cr3: u64,
        gva: u64,
        len: usize,
    ) -> bool {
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

    pub(in crate::svm_smp) fn leave_old_pages(&self) -> u64 {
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

    pub(in crate::svm_smp) unsafe fn leave_old_pages_from(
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

    pub(in crate::svm_smp) fn defer_sparse_frees(&self, required_npt_gen: u64, hpas: &[u64]) {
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

    pub(in crate::svm_smp) fn drain_deferred_frees(&self) {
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
}
