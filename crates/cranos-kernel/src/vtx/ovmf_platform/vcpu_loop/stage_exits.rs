use alloc::format;
use alloc::string::String;
use cranos_runtime::vtx_ept::{
    CR0_PG, CR4_VMXE, DEFAULT_GUEST_PAT, EFER_LMA, EFER_LME, EptViolationInfo, GuestMode,
    IoAccessSize, IoDirection, IoExitInfo, MSR_IA32_APIC_BASE, MSR_IA32_EFER, MSR_IA32_PAT,
    MSR_IA32_TSC, VmcsField, advance_guest_rip,
};
use cranos_runtime::vtx_mmio::{apply_mmio_load, decode_mmio_insn, extract_mmio_store};
use cranos_runtime::vtx_ovmf_platform::{
    VTX_PLAT_VMCALL_CHECKPOINT, VTX_PLAT_VMCALL_DONE, VTX_PLAT_VMCALL_INJECT_XHCI, VtxOvmfPlatform,
};
use cranos_runtime::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;

use crate::cpu;
use crate::vtx::vcpu::VtxVcpu;
use crate::vtx::vmx_ops::{vmread, vmwrite};

use super::super::devices::PlatformLoopStop;
use super::super::uefi_vcpu::VtxVcpuNvmeMem;

pub(super) enum PlatformExitAction {
    AdvanceRip,
    KeepRip,
    SetRip(u64),
    Stop(PlatformLoopStop),
}

impl VtxVcpu {
    pub(super) fn handle_platform_io_exit(
        &mut self,
        plat: &mut VtxOvmfPlatform,
        allow_cow: bool,
        qual: u64,
        guest_rip: u64,
    ) -> Result<(), String> {
        let Some(io) = IoExitInfo::from_qualification(qual) else {
            return Err(format!(
                "Platform unsupported I/O qual={qual:#x} rip={guest_rip:#x}"
            ));
        };
        let width = match io.size {
            IoAccessSize::Byte1 => 1,
            IoAccessSize::Word2 => 2,
            IoAccessSize::Dword4 => 4,
        };
        match io.direction {
            IoDirection::In => {
                let val = plat.pio_in(io.port, width, cpu::now_nanos());
                self.regs.rax = match io.size {
                    IoAccessSize::Byte1 => (self.regs.rax & !0xFF) | u64::from(val & 0xFF),
                    IoAccessSize::Word2 => (self.regs.rax & !0xFFFF) | u64::from(val & 0xFFFF),
                    IoAccessSize::Dword4 => u64::from(val),
                };
            }
            IoDirection::Out => {
                let out_val = self.regs.rax as u32;
                let vcpu_cell = core::cell::RefCell::new(&mut *self);
                plat.pio_out(
                    io.port,
                    out_val,
                    |g, d| vcpu_cell.borrow().read_guest_gpa_slice(g, d),
                    |g, s| {
                        vcpu_cell
                            .borrow_mut()
                            .write_guest_gpa_slice_cow(g, s, allow_cow)
                    },
                );
            }
        }
        Ok(())
    }

    pub(super) fn handle_platform_rdmsr(&mut self) {
        let msr = self.regs.rcx as u32;
        let val = match msr {
            MSR_IA32_EFER => unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0),
            MSR_IA32_PAT => unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(DEFAULT_GUEST_PAT),
            MSR_IA32_APIC_BASE => VTX_LAPIC_MMIO_BASE | 0x900,
            MSR_IA32_TSC => unsafe { core::arch::x86_64::_rdtsc() },
            _ => 0,
        };
        self.regs.rax = val & 0xFFFF_FFFF;
        self.regs.rdx = val >> 32;
    }

    pub(super) fn handle_platform_wrmsr(&mut self) {
        let msr = self.regs.rcx as u32;
        let val = (self.regs.rax & 0xFFFF_FFFF) | ((self.regs.rdx & 0xFFFF_FFFF) << 32);
        if msr == MSR_IA32_EFER {
            let guest_cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
            let eff = if (guest_cr0 & CR0_PG) != 0 && (val & EFER_LME) != 0 {
                val | EFER_LMA
            } else {
                val & !EFER_LMA
            };
            let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, eff) };
        } else if msr == MSR_IA32_PAT {
            let _ = unsafe { vmwrite(VmcsField::GuestIa32Pat, val) };
        }
    }

    pub(super) fn handle_platform_cr_access(
        &mut self,
        qual: u64,
        guest_rip: u64,
    ) -> Result<(), String> {
        let cr_num = (qual & 0xF) as u8;
        let access_type = ((qual >> 4) & 0x3) as u8;
        let gpr = ((qual >> 8) & 0xF) as u8;
        if cr_num == 4 && access_type == 0 {
            let raw_val = self.uefi_read_gpr_by_index(gpr);
            let hw_cr4 = (raw_val | CR4_VMXE) & self.caps.cr4_fixed1;
            unsafe {
                let _ = vmwrite(VmcsField::GuestCr4, hw_cr4);
                let _ = vmwrite(VmcsField::Cr4ReadShadow, raw_val & !CR4_VMXE);
            }
        } else if cr_num == 4 && access_type == 1 {
            let shadow = unsafe { vmread(VmcsField::Cr4ReadShadow) }.unwrap_or(0);
            self.uefi_write_gpr_by_index(gpr, shadow);
        } else {
            return Err(format!(
                "Platform unsupported CR access qual={qual:#x} rip={guest_rip:#x}"
            ));
        }
        Ok(())
    }

    pub(super) fn handle_platform_ept_violation(
        &mut self,
        plat: &mut VtxOvmfPlatform,
        allow_cow: bool,
        qual: u64,
        guest_rip: u64,
    ) -> Result<PlatformExitAction, String> {
        let info = EptViolationInfo::from_qualification(qual);
        let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
        if allow_cow && info.is_write_protect() {
            self.handle_ept_cow_fault(gpa)?;
            return Ok(PlatformExitAction::KeepRip);
        }
        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let mut insn = [0u8; 15];
        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn);
        let access = decode_mmio_insn(&insn[..n]).map_err(|err| {
            format!("Platform MMIO decode failed rip={guest_rip:#x} gpa={gpa:#x} n={n}: {err:?}")
        })?;
        let width = access.width.bytes() as u8;
        if access.is_write {
            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
            let val = extract_mmio_store(reg_val, &access);
            let msi_res = {
                let mut mem_bridge = VtxVcpuNvmeMem {
                    vcpu: self,
                    allow_cow,
                };
                plat.mmio_write(gpa, width, val, &mut mem_bridge)
            };
            match msi_res {
                Some(Some(target)) => {
                    let _ = self.irq_injector.enqueue_external_irq(target.vector);
                }
                Some(None) => {}
                None => {
                    return Err(format!(
                        "Platform unmapped MMIO write gpa={gpa:#x} width={width} val={val:#x} rip={guest_rip:#x}"
                    ));
                }
            }
        } else {
            let val = plat
                .mmio_read(gpa, width, cpu::now_nanos())
                .ok_or_else(|| {
                    format!(
                        "Platform unmapped MMIO read gpa={gpa:#x} width={width} rip={guest_rip:#x}"
                    )
                })?;
            if let Some(reg) = access.reg {
                let old = self.regs.read_mmio_reg(reg);
                self.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, u64::from(val), &access));
            }
        }
        Ok(PlatformExitAction::SetRip(
            guest_rip.wrapping_add(u64::from(access.insn_len)),
        ))
    }

    pub(super) fn handle_platform_vmcall(
        &mut self,
        plat: &mut VtxOvmfPlatform,
        guest_rip: u64,
        inst_len: u32,
        exits: u32,
    ) -> Result<PlatformExitAction, String> {
        let next_rip = advance_guest_rip(guest_rip, inst_len)
            .ok_or_else(|| format!("invalid VMCALL insn len={inst_len}"))?;
        let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
        match self.regs.rax {
            VTX_PLAT_VMCALL_INJECT_XHCI => {
                if self.regs.rdi == 1 {
                    plat.xhci
                        .push_abs_pointer(320, 240, 1280, 800, Some((272, true)));
                } else {
                    plat.xhci
                        .push_abs_pointer(960, 600, 1280, 800, Some((273, true)));
                }
                Ok(PlatformExitAction::KeepRip)
            }
            VTX_PLAT_VMCALL_CHECKPOINT => {
                let guest_efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                if (guest_efer & EFER_LMA) != 0 {
                    self.guest_mode = GuestMode::LongMode64;
                }
                Ok(PlatformExitAction::Stop(PlatformLoopStop::Checkpoint {
                    exits,
                }))
            }
            VTX_PLAT_VMCALL_DONE => Ok(PlatformExitAction::Stop(PlatformLoopStop::Done {
                exits,
                clone_tag: self.regs.rdi,
                nvme_readback: self.regs.rsi,
            })),
            other => Err(format!(
                "Platform unexpected VMCALL rax={other:#x} rip={guest_rip:#x}"
            )),
        }
    }
}
