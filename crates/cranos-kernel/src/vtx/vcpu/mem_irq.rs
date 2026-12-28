use alloc::format;
use alloc::string::String;
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vtx_ept::{
    EFER_LMA, EPT_ADDR_MASK_2M, EPT_ADDR_MASK_4K, EptMemoryType, EptPageSize, EptPermissions,
    EptSpan, GuestMode, VmcsField, VmcsGuestSegment,
};
use cranos_runtime::vtx_mmio::{
    GuestIrqWindowState, IrqInjectAction, PROC_INTERRUPT_WINDOW_EXITING, PROC_NMI_WINDOW_EXITING,
    VmEntryIntrInfo, VtxGuestSnapshot, VtxSnapshotGuestState,
};

use super::super::vmx_ops::{
    AlignedPage4K, InveptKind, alloc_zeroed_page_4k, invept, vmread, vmwrite,
};

use super::lifecycle::VtxVcpu;

impl VtxVcpu {
    pub(in crate::vtx) fn ept_translate_gpa(&self, gpa: u64) -> Option<u64> {
        self.ept.translate_gpa(gpa)
    }

    pub(in crate::vtx) fn read_guest_gpa_u64(&self, gpa: u64) -> Option<u64> {
        if (gpa & (PAGE_4K - 1)) > (PAGE_4K - 8) {
            return None;
        }
        let hpa = self.ept_translate_gpa(gpa)?;
        Some(unsafe { (hpa as *const u64).read_unaligned() })
    }

    pub(in crate::vtx) fn translate_guest_gva_to_gpa(&self, cr3: u64, gva: u64) -> Option<u64> {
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

    pub(in crate::vtx) fn read_guest_insn_bytes(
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

    pub(in crate::vtx) fn set_window_exiting_bits(
        &mut self,
        window_bits: u32,
    ) -> Result<(), String> {
        let allowed_bits = window_bits & self.caps.procbased.allowed_1;
        let desired = self.base_proc_based | allowed_bits;
        if desired != self.cur_proc_based {
            unsafe { vmwrite(VmcsField::ProcBasedVmExecControls, desired as u64) }
                .map_err(|err| format!("VMWRITE(ProcBased, {desired:#x}) failed: {err:?}"))?;
            self.cur_proc_based = desired;
        }
        Ok(())
    }

    pub(in crate::vtx) fn prepare_irq_injection(&mut self) -> Result<bool, String> {
        if !self.irq_injector.has_pending() {
            self.set_window_exiting_bits(0)?;
            return Ok(false);
        }
        let state = GuestIrqWindowState {
            guest_rflags: unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0x2),
            interruptibility_state: unsafe { vmread(VmcsField::GuestInterruptibilityState) }
                .unwrap_or(0) as u32,
            activity_state: unsafe { vmread(VmcsField::GuestActivityState) }.unwrap_or(0) as u32,
        };
        match self.irq_injector.next_action(state) {
            IrqInjectAction::None => {
                self.set_window_exiting_bits(0)?;
                Ok(false)
            }
            IrqInjectAction::Inject {
                info,
                more_pending_window_bits,
            } => {
                unsafe { vmwrite(VmcsField::VmEntryIntrInfo, info.encode() as u64) }
                    .map_err(|err| format!("VMWRITE(VmEntryIntrInfo) failed: {err:?}"))?;
                if state.activity_state == 1 {
                    let _ = unsafe { vmwrite(VmcsField::GuestActivityState, 0) };
                }
                self.set_window_exiting_bits(more_pending_window_bits)?;
                Ok(true)
            }
            IrqInjectAction::RequestInterruptWindow => {
                self.set_window_exiting_bits(PROC_INTERRUPT_WINDOW_EXITING)?;
                Ok(false)
            }
            IrqInjectAction::RequestNmiWindow => {
                self.set_window_exiting_bits(PROC_NMI_WINDOW_EXITING)?;
                Ok(false)
            }
        }
    }

    pub(in crate::vtx) fn requeue_idt_vectoring_if_aborted(&mut self) {
        let raw = unsafe { vmread(VmcsField::IdtVectoringInfo) }.unwrap_or(0) as u32;
        if let Some(aborted) = VmEntryIntrInfo::decode(raw) {
            self.irq_injector.requeue_aborted_injection(aborted);
        }
    }

    pub(in crate::vtx) fn handle_ept_cow_fault(&mut self, gpa: u64) -> Result<(), String> {
        let page_gpa = gpa & !(PAGE_4K - 1);
        let src_hpa = self
            .ept_translate_gpa(page_gpa)
            .ok_or_else(|| format!("CoW EPT fault GPA {page_gpa:#x} has no backing translation"))?;
        let mut private_page = alloc_zeroed_page_4k("EPT CoW private page")?;
        unsafe {
            core::ptr::copy_nonoverlapping(
                src_hpa as *const u8,
                private_page.0.as_mut_ptr() as *mut u8,
                PAGE_4K as usize,
            );
        }
        let new_hpa = private_page.as_ref() as *const AlignedPage4K as u64;
        self.cow_pages.push(private_page);
        self.ept.map_span(EptSpan {
            guest_gpa: page_gpa,
            host_hpa: new_hpa,
            page_size: EptPageSize::Page4K,
            page_count: 1,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        })?;
        if self.caps.invept_single_context {
            unsafe { invept(InveptKind::SingleContext, self.ept.eptp()) }
                .map_err(|err| format!("INVEPT(single) after CoW split failed: {err:?}"))?;
        } else if self.caps.invept_all_context {
            unsafe { invept(InveptKind::AllContext, 0) }
                .map_err(|err| format!("INVEPT(all) after CoW split failed: {err:?}"))?;
        }
        Ok(())
    }

    pub(in crate::vtx) fn capture_snapshot(
        &mut self,
        guest_ram_bytes: u64,
    ) -> Result<VtxGuestSnapshot, String> {
        let rd = |f: VmcsField| -> Result<u64, String> {
            unsafe { vmread(f) }.map_err(|err| format!("VMREAD({f:?}) failed: {err:?}"))
        };
        let rd_seg = |sel: VmcsField,
                      base: VmcsField,
                      lim: VmcsField,
                      ar: VmcsField|
         -> Result<VmcsGuestSegment, String> {
            Ok(VmcsGuestSegment {
                selector: rd(sel)? as u16,
                base: rd(base)?,
                limit: rd(lim)? as u32,
                access_rights: rd(ar)? as u32,
            })
        };

        let dirty = self.harvest_dirty_pages(true)?;
        let ia32_efer = rd(VmcsField::GuestIa32Efer)?;
        let live_mode = if (ia32_efer & EFER_LMA) != 0 {
            GuestMode::LongMode64
        } else {
            self.guest_mode
        };
        Ok(VtxGuestSnapshot {
            guest_ram_bytes,
            state: VtxSnapshotGuestState {
                mode: live_mode,
                regs: self.regs.to_arch_regs(),
                rip: rd(VmcsField::GuestRip)?,
                rsp: rd(VmcsField::GuestRsp)?,
                rflags: rd(VmcsField::GuestRflags)?,
                cr0: rd(VmcsField::GuestCr0)?,
                cr3: rd(VmcsField::GuestCr3)?,
                cr4: rd(VmcsField::GuestCr4)?,
                dr7: rd(VmcsField::GuestDr7)?,
                ia32_debugctl: rd(VmcsField::GuestIa32Debugctl)?,
                ia32_pat: rd(VmcsField::GuestIa32Pat)?,
                ia32_efer,
                sysenter_cs: rd(VmcsField::GuestSysenterCs)? as u32,
                sysenter_esp: rd(VmcsField::GuestSysenterEsp)?,
                sysenter_eip: rd(VmcsField::GuestSysenterEip)?,
                es: rd_seg(
                    VmcsField::GuestEsSelector,
                    VmcsField::GuestEsBase,
                    VmcsField::GuestEsLimit,
                    VmcsField::GuestEsAccessRights,
                )?,
                cs: rd_seg(
                    VmcsField::GuestCsSelector,
                    VmcsField::GuestCsBase,
                    VmcsField::GuestCsLimit,
                    VmcsField::GuestCsAccessRights,
                )?,
                ss: rd_seg(
                    VmcsField::GuestSsSelector,
                    VmcsField::GuestSsBase,
                    VmcsField::GuestSsLimit,
                    VmcsField::GuestSsAccessRights,
                )?,
                ds: rd_seg(
                    VmcsField::GuestDsSelector,
                    VmcsField::GuestDsBase,
                    VmcsField::GuestDsLimit,
                    VmcsField::GuestDsAccessRights,
                )?,
                fs: rd_seg(
                    VmcsField::GuestFsSelector,
                    VmcsField::GuestFsBase,
                    VmcsField::GuestFsLimit,
                    VmcsField::GuestFsAccessRights,
                )?,
                gs: rd_seg(
                    VmcsField::GuestGsSelector,
                    VmcsField::GuestGsBase,
                    VmcsField::GuestGsLimit,
                    VmcsField::GuestGsAccessRights,
                )?,
                ldtr: rd_seg(
                    VmcsField::GuestLdtrSelector,
                    VmcsField::GuestLdtrBase,
                    VmcsField::GuestLdtrLimit,
                    VmcsField::GuestLdtrAccessRights,
                )?,
                tr: rd_seg(
                    VmcsField::GuestTrSelector,
                    VmcsField::GuestTrBase,
                    VmcsField::GuestTrLimit,
                    VmcsField::GuestTrAccessRights,
                )?,
                gdtr_base: rd(VmcsField::GuestGdtrBase)?,
                gdtr_limit: rd(VmcsField::GuestGdtrLimit)? as u32,
                idtr_base: rd(VmcsField::GuestIdtrBase)?,
                idtr_limit: rd(VmcsField::GuestIdtrLimit)? as u32,
                activity_state: rd(VmcsField::GuestActivityState)? as u32,
                interruptibility_state: rd(VmcsField::GuestInterruptibilityState)? as u32,
                pending_irqs: self.irq_injector.raw_pending_irqs(),
                pending_nmi: self.irq_injector.pending_nmi(),
            },
            dirty_4k_gpas: dirty.dirty_4k_gpas,
            dirty_2m_gpas: dirty.dirty_2m_gpas,
        })
    }

    pub(in crate::vtx) fn read_guest_gpa_slice(&self, gpa: u64, dst: &mut [u8]) -> bool {
        let mut done = 0usize;
        while done < dst.len() {
            let Some(cur_gpa) = gpa.checked_add(done as u64) else {
                return false;
            };
            let Some(hpa) = self.ept_translate_gpa(cur_gpa) else {
                return false;
            };
            let page_rem = (PAGE_4K as usize) - ((cur_gpa as usize) & ((PAGE_4K as usize) - 1));
            let take = (dst.len() - done).min(page_rem);
            unsafe {
                core::ptr::copy_nonoverlapping(hpa as *const u8, dst.as_mut_ptr().add(done), take);
            }
            done += take;
        }
        true
    }

    pub(in crate::vtx) fn write_guest_gpa_slice(&self, gpa: u64, src: &[u8]) -> bool {
        let mut done = 0usize;
        while done < src.len() {
            let Some(cur_gpa) = gpa.checked_add(done as u64) else {
                return false;
            };
            let Some(hpa) = self.ept_translate_gpa(cur_gpa) else {
                return false;
            };
            let page_rem = (PAGE_4K as usize) - ((cur_gpa as usize) & ((PAGE_4K as usize) - 1));
            let take = (src.len() - done).min(page_rem);
            unsafe {
                core::ptr::copy_nonoverlapping(src.as_ptr().add(done), hpa as *mut u8, take);
            }
            done += take;
        }
        true
    }
}
