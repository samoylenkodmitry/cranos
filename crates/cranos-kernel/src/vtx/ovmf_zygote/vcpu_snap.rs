use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vtx_ept::{
    EFER_LMA, ENTRY_IA32E_MODE_GUEST, EptMemoryType, EptPermissions, EptPlan, EptRangeRequest,
    GuestMode, VmcsField, VmcsGuestSegment, VmxCapabilities,
};
use cranos_runtime::vtx_mmio::{VtxGuestSnapshot, VtxSnapshotGuestState, crc32_ieee};

use super::super::ept::{EptTable, SparseVmFramesGuard};
use super::super::smp_vm::ParallelSmpCoreVcpu;
use super::super::vcpu::VtxVcpu;
use super::super::vmx_ops::{OvmfCowEptLayout, vmread, vmwrite};

impl ParallelSmpCoreVcpu {
    pub(in crate::vtx) fn sync_ia32e_entry(&self) {
        let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
        let entry_ctls = unsafe { vmread(VmcsField::VmEntryControls) }.unwrap_or(0) as u32;
        let want = (efer & EFER_LMA) != 0;
        let has = (entry_ctls & ENTRY_IA32E_MODE_GUEST) != 0;
        if want != has {
            let next = if want {
                entry_ctls | ENTRY_IA32E_MODE_GUEST
            } else {
                entry_ctls & !ENTRY_IA32E_MODE_GUEST
            };
            let _ = unsafe { vmwrite(VmcsField::VmEntryControls, u64::from(next)) };
        }
    }

    pub(in crate::vtx) fn requeue_idt_vectoring(&self) {
        let vec_info = unsafe { vmread(VmcsField::IdtVectoringInfo) }.unwrap_or(0) as u32;
        if (vec_info & (1 << 31)) != 0 {
            let _ =
                unsafe { vmwrite(VmcsField::VmEntryIntrInfo, u64::from(vec_info & !(1 << 12))) };
        }
    }

    pub(in crate::vtx) fn read_gpr_idx(&self, idx: u8) -> u64 {
        match idx & 0xF {
            0 => self.regs.rax,
            1 => self.regs.rcx,
            2 => self.regs.rdx,
            3 => self.regs.rbx,
            4 => unsafe { vmread(VmcsField::GuestRsp) }.unwrap_or(0),
            5 => self.regs.rbp,
            6 => self.regs.rsi,
            7 => self.regs.rdi,
            8 => self.regs.r8,
            9 => self.regs.r9,
            10 => self.regs.r10,
            11 => self.regs.r11,
            12 => self.regs.r12,
            13 => self.regs.r13,
            14 => self.regs.r14,
            15 => self.regs.r15,
            _ => 0,
        }
    }

    pub(in crate::vtx) fn write_gpr_idx(&mut self, idx: u8, val: u64) {
        match idx & 0xF {
            0 => self.regs.rax = val,
            1 => self.regs.rcx = val,
            2 => self.regs.rdx = val,
            3 => self.regs.rbx = val,
            4 => {
                let _ = unsafe { vmwrite(VmcsField::GuestRsp, val) };
            }
            5 => self.regs.rbp = val,
            6 => self.regs.rsi = val,
            7 => self.regs.rdi = val,
            8 => self.regs.r8 = val,
            9 => self.regs.r9 = val,
            10 => self.regs.r10 = val,
            11 => self.regs.r11 = val,
            12 => self.regs.r12 = val,
            13 => self.regs.r13 = val,
            14 => self.regs.r14 = val,
            15 => self.regs.r15 = val,
            _ => {}
        }
    }

    pub(in crate::vtx) fn gprs_to_array(&self) -> [u64; 16] {
        let rsp = unsafe { vmread(VmcsField::GuestRsp) }.unwrap_or(0);
        [
            self.regs.rax,
            self.regs.rcx,
            self.regs.rdx,
            self.regs.rbx,
            rsp,
            self.regs.rbp,
            self.regs.rsi,
            self.regs.rdi,
            self.regs.r8,
            self.regs.r9,
            self.regs.r10,
            self.regs.r11,
            self.regs.r12,
            self.regs.r13,
            self.regs.r14,
            self.regs.r15,
        ]
    }

    pub(in crate::vtx) fn array_to_gprs(&mut self, a: &[u64; 16]) {
        self.regs.rax = a[0];
        self.regs.rcx = a[1];
        self.regs.rdx = a[2];
        self.regs.rbx = a[3];
        let _ = unsafe { vmwrite(VmcsField::GuestRsp, a[4]) };
        self.regs.rbp = a[5];
        self.regs.rsi = a[6];
        self.regs.rdi = a[7];
        self.regs.r8 = a[8];
        self.regs.r9 = a[9];
        self.regs.r10 = a[10];
        self.regs.r11 = a[11];
        self.regs.r12 = a[12];
        self.regs.r13 = a[13];
        self.regs.r14 = a[14];
        self.regs.r15 = a[15];
    }

    pub(in crate::vtx) fn capture_snapshot_shared(
        &self,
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
        let ia32_efer = rd(VmcsField::GuestIa32Efer)?;
        let mode = if (ia32_efer & EFER_LMA) != 0 {
            GuestMode::LongMode64
        } else {
            GuestMode::UnrestrictedBoot
        };
        Ok(VtxGuestSnapshot {
            guest_ram_bytes,
            state: VtxSnapshotGuestState {
                mode,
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
                pending_irqs: [0; 4],
                pending_nmi: false,
            },
            dirty_4k_gpas: Vec::new(),
            dirty_2m_gpas: Vec::new(),
        })
    }
}

pub(in crate::vtx) fn scan_fb_banner_crc_frames(
    frames: &SparseVmFramesGuard,
    fb_start: usize,
    width: u16,
) -> u32 {
    let w = usize::from(width.max(640));
    let total_bytes = (w * 16 * 4).min(PAGE_2M as usize);
    let Some(hpa) = frames.frames.get(fb_start).copied().flatten() else {
        return 0;
    };
    let slice = unsafe { core::slice::from_raw_parts(hpa as *const u8, total_bytes) };
    crc32_ieee(slice)
}

pub(in crate::vtx) fn scan_fb_banner_crc_vcpu(
    vcpu: &VtxVcpu,
    bochs_fb_gpa: u64,
    width: u16,
) -> u32 {
    let w = usize::from(width.max(640));
    let total_bytes = (w * 16 * 4).min(PAGE_2M as usize);
    let mut buf = alloc::vec![0u8; total_bytes];
    if !vcpu.read_guest_gpa_slice(bochs_fb_gpa, &mut buf) {
        return 0;
    }
    crc32_ieee(&buf)
}

pub(in crate::vtx) fn build_ovmf_cow_ept(
    caps: &VmxCapabilities,
    frames: &SparseVmFramesGuard,
    layout: OvmfCowEptLayout,
) -> Result<EptTable, String> {
    let OvmfCowEptLayout {
        ram_chunks,
        fb_start,
        fb_chunks,
        bochs_fb_gpa,
        fw_start,
        fw_chunks,
        flash_gpa,
    } = layout;
    let mut ranges = Vec::with_capacity(ram_chunks + fb_chunks + fw_chunks);
    for (idx, slot) in frames.frames.iter().enumerate().take(ram_chunks) {
        let hpa = slot.ok_or_else(|| format!("missing CoW RAM frame {idx}"))?;
        ranges.push(EptRangeRequest {
            guest_gpa: (idx as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RX,
            ignore_pat: false,
        });
    }
    for i in 0..fb_chunks {
        let hpa = frames.frames[fb_start + i].ok_or_else(|| format!("missing CoW FB frame {i}"))?;
        ranges.push(EptRangeRequest {
            guest_gpa: bochs_fb_gpa + (i as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RX,
            ignore_pat: false,
        });
    }
    for i in 0..fw_chunks {
        let hpa =
            frames.frames[fw_start + i].ok_or_else(|| format!("missing CoW flash frame {i}"))?;
        ranges.push(EptRangeRequest {
            guest_gpa: flash_gpa + (i as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RX,
            ignore_pat: false,
        });
    }
    let plan = EptPlan::from_ranges(&ranges, caps.ept_2m_pages, caps.ept_execute_only)
        .map_err(|err| format!("Phase 18 CoW EPT plan failed: {err:?}"))?;
    let mut ept = EptTable::from_plan(caps, &plan)?;
    let _ = ept.enable_ad_bits()?;
    Ok(ept)
}
