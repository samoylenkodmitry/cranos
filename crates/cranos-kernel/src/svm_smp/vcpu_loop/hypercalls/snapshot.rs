use core::sync::atomic::Ordering;

use crate::gpu_bridge::parking::may_copy;
use crate::svm::Window;
use crate::svm_smp::pool;
use crate::svm_smp::slots::try_app_slot_entry;
use crate::svm_smp::vcpu_loop::slice::SliceCtx;

pub(super) enum SnapshotReady {
    CardBusy,
    Rejected,
    Freeze { slot_idx: usize },
}

impl SliceCtx<'_, '_> {
    pub(super) fn handle_cancel_probe(&self, on_display: bool) -> u64 {
        let accepted = matches!(
            self.shared.window,
            Some(Window::Application(id, _, None))
                if self.shared.venus_grant.is_some()
                    && crate::gpu_bridge::arm_cancel_probe(id, on_display)
        );
        if accepted { 0 } else { u64::MAX }
    }

    pub(super) fn handle_snapshot_poll(&self) -> u64 {
        let id = match self.shared.window {
            Some(Window::Application(id, ..)) => Some(id),
            _ => None,
        };
        let order = self
            .shared
            .pooled_slot
            .and_then(try_app_slot_entry)
            .map(|entry| &entry.save_order);
        crate::home_mark::guest_asks(id, order, self.regs.rbx, self.regs.rcx)
    }

    pub(super) fn prepare_snapshot_ready(&self, cr3: u64, next_pc: u64) -> SnapshotReady {
        let shared = self.shared;
        if !may_copy(self.regs.rcx, shared.venus_grant) {
            return SnapshotReady::CardBusy;
        }
        let Some(slot_idx) = shared.pooled_slot else {
            return SnapshotReady::Rejected;
        };
        if shared
            .snapshot_req_vcpu
            .compare_exchange(
                u32::MAX,
                self.vcpu_id as u32,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return SnapshotReady::Rejected;
        }
        shared
            .snapshot_req_cookie_gva
            .store(self.regs.rbx, Ordering::Relaxed);
        shared
            .snapshot_req_flags
            .store(self.regs.rcx, Ordering::Relaxed);
        shared.snapshot_req_cr3.store(cr3, Ordering::Relaxed);
        shared
            .snapshot_req_next_rip
            .store(next_pc, Ordering::Relaxed);
        SnapshotReady::Freeze { slot_idx }
    }

    pub(super) fn commit_snapshot_freeze(&self, slot_idx: usize) {
        self.shared.snapshot_freeze.store(true, Ordering::Release);
        pool::wake_running_vm_vcpus(slot_idx, Some(self.vcpu_id));
        crate::smp::wake_bsp();
    }
}
