use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use cranos_runtime::page_change::Inside;

use crate::svm_smp::pool;
use crate::sync::CachePadded;

#[repr(align(64))]
pub(in crate::svm_smp) struct VcpuNotify {
    pub(in crate::svm_smp) host_apic_id: AtomicU32,
    pub(in crate::svm_smp) sipi_vector: AtomicU32,
    pub(in crate::svm_smp) ldr: AtomicU32,
    pub(in crate::svm_smp) polling: AtomicBool,
    pub(in crate::svm_smp) seen_npt_gen: AtomicU64,
    pub(in crate::svm_smp) inside: Inside,
    // Keep remote-written IRQ bits on a second cache line so IPI delivery never bounces the
    // owning core's `inside` / `seen_npt_gen` VMRUN entry/exit line.
    pub(in crate::svm_smp) irr: CachePadded<[AtomicU64; 4]>,
}

impl VcpuNotify {
    pub(in crate::svm_smp) const fn new() -> Self {
        Self {
            host_apic_id: AtomicU32::new(0),
            sipi_vector: AtomicU32::new(u32::MAX),
            ldr: AtomicU32::new(0),
            polling: AtomicBool::new(false),
            seen_npt_gen: AtomicU64::new(u64::MAX),
            inside: Inside::new(),
            irr: CachePadded::new([const { AtomicU64::new(0) }; 4]),
        }
    }

    #[inline]
    pub(in crate::svm_smp) fn raise_vector_local(&self, vec: u8) {
        let idx = (vec >> 6) as usize;
        let bit = 1u64 << (vec & 63);
        self.irr[idx].fetch_or(bit, Ordering::Release);
    }

    #[inline]
    pub(in crate::svm_smp) fn raise_vector_pooled(&self, vec: u8) -> bool {
        let idx = (vec >> 6) as usize;
        let bit = 1u64 << (vec & 63);
        self.irr[idx].fetch_or(bit, Ordering::SeqCst);
        self.polling.load(Ordering::SeqCst)
    }

    #[inline]
    pub(in crate::svm_smp) fn raise_vector_remote(&self, vec: u8) -> bool {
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
    pub(in crate::svm_smp) fn snapshot_irr(&self) -> [u64; 4] {
        [
            self.irr[0].load(Ordering::Acquire),
            self.irr[1].load(Ordering::Acquire),
            self.irr[2].load(Ordering::Acquire),
            self.irr[3].load(Ordering::Acquire),
        ]
    }

    #[inline]
    pub(in crate::svm_smp) fn restore_irr(&self, irr: [u64; 4]) {
        for (slot, val) in self.irr.iter().zip(irr.iter()) {
            slot.store(*val, Ordering::Release);
        }
    }

    #[inline]
    pub(in crate::svm_smp) fn snapshot_irr_if_nonempty(&self) -> Option<[u64; 4]> {
        let out = self.snapshot_irr();
        ((out[0] | out[1] | out[2] | out[3]) != 0).then_some(out)
    }

    #[inline]
    pub(in crate::svm_smp) fn clear_vector(&self, vec: u8) {
        let idx = (vec >> 6) as usize;
        let bit = 1u64 << (vec & 63);
        self.irr[idx].fetch_and(!bit, Ordering::AcqRel);
    }

    #[inline]
    pub(in crate::svm_smp) fn has_any_irr(&self) -> bool {
        (self.irr[0].load(Ordering::Acquire)
            | self.irr[1].load(Ordering::Acquire)
            | self.irr[2].load(Ordering::Acquire)
            | self.irr[3].load(Ordering::Acquire))
            != 0
    }
}

pub(in crate::svm_smp) fn wake_vcpu_mask(slot_idx: usize, mut mask: u8) {
    while mask != 0 {
        let v = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let _ = pool::wake_vm_vcpu(slot_idx, v);
    }
}
