use cranos_runtime::npt_plan::PAGE_4K;
use cranos_runtime::virtual_nvme::NvmeGuestMem;
use cranos_runtime::vtx_ept::{EFER_LMA, ENTRY_IA32E_MODE_GUEST, VmcsField};

use crate::vtx::vcpu::VtxVcpu;
use crate::vtx::vmx_ops::{vmread, vmwrite};

pub(in crate::vtx::ovmf_platform) struct VtxVcpuNvmeMem<'a> {
    pub(in crate::vtx::ovmf_platform) vcpu: &'a mut VtxVcpu,
    pub(in crate::vtx::ovmf_platform) allow_cow: bool,
}

impl NvmeGuestMem for VtxVcpuNvmeMem<'_> {
    fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
        self.vcpu.read_guest_gpa_slice(gpa, dst)
    }

    fn write_gpa(&mut self, gpa: u64, src: &[u8]) -> bool {
        self.vcpu
            .write_guest_gpa_slice_cow(gpa, src, self.allow_cow)
    }
}

impl VtxVcpu {
    pub(in crate::vtx) fn write_guest_gpa_slice_cow(
        &mut self,
        gpa: u64,
        src: &[u8],
        allow_cow: bool,
    ) -> bool {
        let mut done = 0usize;
        while done < src.len() {
            let Some(cur_gpa) = gpa.checked_add(done as u64) else {
                return false;
            };
            let page_gpa = cur_gpa & !(PAGE_4K - 1);
            if allow_cow {
                let Some((entry, _)) = self.ept.lookup_leaf(page_gpa) else {
                    return false;
                };
                if (entry & 0x2) == 0 && self.handle_ept_cow_fault(page_gpa).is_err() {
                    return false;
                }
            }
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

    pub(in crate::vtx) fn uefi_read_gpr_by_index(&self, idx: u8) -> u64 {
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

    pub(in crate::vtx) fn uefi_write_gpr_by_index(&mut self, idx: u8, val: u64) {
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

    pub(in crate::vtx) fn sync_ia32e_entry_control(&self) {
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
}
