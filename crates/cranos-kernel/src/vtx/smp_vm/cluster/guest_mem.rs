use alloc::format;
use alloc::string::String;
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vtx_ept::{
    EPT_ADDR_MASK_2M, EPT_ADDR_MASK_4K, EptPageSize, VmcsField, VmxCapabilities,
};
use cranos_runtime::vtx_mmio::{
    GuestIrqWindowState, IrqInjectAction, PROC_INTERRUPT_WINDOW_EXITING, PROC_NMI_WINDOW_EXITING,
};

use super::super::super::vmx_ops::{vmread, vmwrite};
use super::state::{VtxSmpCluster, VtxSmpSlotHw};

impl VtxSmpCluster {
    fn ept_translate_gpa(&self, gpa: u64) -> Option<u64> {
        let (entry, size) = self.ept.lookup_leaf(gpa)?;
        Some(match size {
            EptPageSize::Page2M => (entry & EPT_ADDR_MASK_2M) | (gpa & (PAGE_2M - 1)),
            EptPageSize::Page4K => (entry & EPT_ADDR_MASK_4K) | (gpa & (PAGE_4K - 1)),
        })
    }

    fn read_guest_gpa_u64(&self, gpa: u64) -> Option<u64> {
        if (gpa & (PAGE_4K - 1)) > (PAGE_4K - 8) {
            return None;
        }
        let hpa = self.ept_translate_gpa(gpa)?;
        Some(unsafe { (hpa as *const u64).read_unaligned() })
    }

    fn translate_guest_gva_to_gpa(&self, cr3: u64, gva: u64) -> Option<u64> {
        let pml4_pa = cr3 & EPT_ADDR_MASK_4K;
        let pml4e = self.read_guest_gpa_u64(pml4_pa + (((gva >> 39) & 0x1FF) * 8))?;
        if (pml4e & 1) == 0 {
            return None;
        }
        let pdpt_pa = pml4e & EPT_ADDR_MASK_4K;
        let pdpte = self.read_guest_gpa_u64(pdpt_pa + (((gva >> 30) & 0x1FF) * 8))?;
        if (pdpte & 1) == 0 {
            return None;
        }
        if (pdpte & (1 << 7)) != 0 {
            return Some((pdpte & 0x000F_FFFF_C000_0000) | (gva & 0x3FFF_FFFF));
        }
        let pd_pa = pdpte & EPT_ADDR_MASK_4K;
        let pde = self.read_guest_gpa_u64(pd_pa + (((gva >> 21) & 0x1FF) * 8))?;
        if (pde & 1) == 0 {
            return None;
        }
        if (pde & (1 << 7)) != 0 {
            return Some((pde & EPT_ADDR_MASK_2M) | (gva & (PAGE_2M - 1)));
        }
        let pt_pa = pde & EPT_ADDR_MASK_4K;
        let pte = self.read_guest_gpa_u64(pt_pa + (((gva >> 12) & 0x1FF) * 8))?;
        if (pte & 1) == 0 {
            return None;
        }
        Some((pte & EPT_ADDR_MASK_4K) | (gva & (PAGE_4K - 1)))
    }

    pub(super) fn read_guest_insn_bytes(
        &self,
        cr3: u64,
        guest_rip: u64,
        out: &mut [u8; 15],
    ) -> usize {
        let mut count = 0usize;
        while count < out.len() {
            let gva = guest_rip.wrapping_add(count as u64);
            let Some(gpa) = self.translate_guest_gva_to_gpa(cr3, gva) else {
                break;
            };
            let Some(hpa) = self.ept_translate_gpa(gpa) else {
                break;
            };
            let page_rem = (PAGE_4K as usize) - ((gva as usize) & ((PAGE_4K as usize) - 1));
            let take = (out.len() - count).min(page_rem);
            unsafe {
                core::ptr::copy_nonoverlapping(hpa as *const u8, out.as_mut_ptr().add(count), take);
            }
            count += take;
        }
        count
    }

    pub(super) fn prepare_vcpu_irq(&mut self, idx: usize) -> Result<bool, String> {
        let apic_id = self.vcpus[idx].apic_id;
        let Some(slot) = self.coordinator.vcpu_mut(apic_id) else {
            return Ok(false);
        };
        let set_win =
            |vcpu: &mut VtxSmpSlotHw, caps: &VmxCapabilities, bits: u32| -> Result<(), String> {
                let desired = vcpu.base_proc_based | (bits & caps.procbased.allowed_1);
                if desired != vcpu.cur_proc_based {
                    unsafe { vmwrite(VmcsField::ProcBasedVmExecControls, desired as u64) }
                        .map_err(|err| format!("SMP VMWRITE(ProcBased) failed: {err:?}"))?;
                    vcpu.cur_proc_based = desired;
                }
                Ok(())
            };
        if !slot.injector.has_pending() {
            set_win(&mut self.vcpus[idx], &self.caps, 0)?;
            return Ok(false);
        }
        let state = GuestIrqWindowState {
            guest_rflags: unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0x2),
            interruptibility_state: unsafe { vmread(VmcsField::GuestInterruptibilityState) }
                .unwrap_or(0) as u32,
            activity_state: unsafe { vmread(VmcsField::GuestActivityState) }.unwrap_or(0) as u32,
        };
        match slot.injector.next_action(state) {
            IrqInjectAction::None => {
                set_win(&mut self.vcpus[idx], &self.caps, 0)?;
                Ok(false)
            }
            IrqInjectAction::Inject {
                info,
                more_pending_window_bits,
            } => {
                unsafe { vmwrite(VmcsField::VmEntryIntrInfo, info.encode() as u64) }
                    .map_err(|err| format!("SMP VMWRITE(VmEntryIntrInfo) failed: {err:?}"))?;
                self.vcpus[idx].bus.note_injected_vector(info.vector);
                if state.activity_state == 1 {
                    let _ = unsafe { vmwrite(VmcsField::GuestActivityState, 0) };
                }
                set_win(&mut self.vcpus[idx], &self.caps, more_pending_window_bits)?;
                Ok(true)
            }
            IrqInjectAction::RequestInterruptWindow => {
                set_win(
                    &mut self.vcpus[idx],
                    &self.caps,
                    PROC_INTERRUPT_WINDOW_EXITING,
                )?;
                Ok(false)
            }
            IrqInjectAction::RequestNmiWindow => {
                set_win(&mut self.vcpus[idx], &self.caps, PROC_NMI_WINDOW_EXITING)?;
                Ok(false)
            }
        }
    }
}
