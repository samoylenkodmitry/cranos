use core::sync::atomic::Ordering;

use cranos_runtime::storage_rpc::PooledVfsResume;

use crate::svm::{
    SAVE_RAX, SAVE_RIP, VMCB_CLEAN_NP, VMCB_GUEST_ASID, VMCB_TLB_CONTROL, wr_u8, wr_u32, wr_u64,
};

use super::super::super::channels::wake_vcpu_mask;
use super::super::super::shared::SmpShared;
use super::super::super::vcpu::{ApHostContext, VcpuExecContext, VcpuSliceResult};

pub(super) fn prepare_vcpu_slice(
    vc: &mut VcpuExecContext,
    shared: &SmpShared<'_>,
    ap: &mut ApHostContext,
) -> Result<u64, VcpuSliceResult> {
    let vcpu_id = vc.vcpu_id;
    let notify = &shared.notify[vcpu_id as usize];
    let host_xsave = ap.host_xsave;
    let v = vc.vmcb_pa;
    unsafe {
        if !vc.ensure_initialized(shared, host_xsave.is_some()) {
            shared.stop.store(true, Ordering::Release);
            shared.wake_all_aps();
            return Err(VcpuSliceResult::Exited);
        }

        if vc.waiting_pooled_vfs {
            if let Some(slot_idx) = shared.pooled_slot {
                let resume = shared.pooled_vfs.lock().poll_vcpu_resume(vcpu_id);
                match resume {
                    PooledVfsResume::Ready {
                        ret,
                        next_rip,
                        wake_waiters_mask,
                    } => {
                        wr_u64(v, SAVE_RAX, ret);
                        wr_u64(v, SAVE_RIP, next_rip);
                        vc.waiting_pooled_vfs = false;
                        wake_vcpu_mask(slot_idx, wake_waiters_mask);
                    }
                    PooledVfsResume::StillWaiting => {
                        if shared.stop.load(Ordering::Acquire) {
                            vc.waiting_pooled_vfs = false;
                            return Err(VcpuSliceResult::Exited);
                        }
                        return Err(VcpuSliceResult::Halted { deadline_tsc: None });
                    }
                    PooledVfsResume::Aborted => {
                        vc.waiting_pooled_vfs = false;
                        return Err(VcpuSliceResult::Exited);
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
            wr_u32(v, VMCB_GUEST_ASID, desired_asid);
            vc.vmcb_asid = desired_asid;
            vc.vmcb_clean = 0;
        }
        if vc.last_host_apic_id != ap.host_apic_id {
            // AMD APM Vol 2 §15.15.3 & §15.16: migrating a VMCB to a different physical core
            // invalidates cached VMCB state and requires flushing this vCPU's ASID TLB entries
            // on the destination core in case it ran here earlier before guest `invlpg`s.
            vc.vmcb_clean = 0;
            if vc.last_host_apic_id != u32::MAX {
                let cur_tlb = *((v as *const u8).add(VMCB_TLB_CONTROL));
                if cur_tlb != 1 {
                    wr_u8(v, VMCB_TLB_CONTROL, if ap.flush_by_asid { 3 } else { 1 });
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
            wr_u8(v, VMCB_TLB_CONTROL, 1);
            vc.vmcb_clean &= !VMCB_CLEAN_NP;
            vc.force_tlb_flush = false;
        }
        Ok(core::arch::x86_64::_rdtsc())
    }
}
