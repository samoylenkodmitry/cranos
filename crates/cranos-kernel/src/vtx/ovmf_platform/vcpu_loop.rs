use crate::cpu;
use alloc::format;
use alloc::string::String;
use cranos_runtime::vtx_ept::{
    CR0_PG, CR4_VMXE, DEFAULT_GUEST_PAT, EFER_LMA, EFER_LME, EptViolationInfo, GuestMode,
    IoAccessSize, IoDirection, IoExitInfo, MSR_IA32_APIC_BASE, MSR_IA32_EFER, MSR_IA32_PAT,
    MSR_IA32_TSC, VmcsField, VmxExitReason, advance_guest_rip,
};
use cranos_runtime::vtx_mmio::{
    INTR_BLOCK_STI, apply_mmio_load, decode_mmio_insn, extract_mmio_store,
};
use cranos_runtime::vtx_ovmf_platform::{
    VTX_PLAT_VMCALL_CHECKPOINT, VTX_PLAT_VMCALL_DONE, VTX_PLAT_VMCALL_INJECT_XHCI, VtxOvmfPlatform,
};
use cranos_runtime::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;

use super::super::vcpu::VtxVcpu;
use super::super::vmx_ops::{
    InveptKind, IrqDisableGuard, VtxGuestRegs, invept, vmread, vmwrite, vtx_enter_guest,
};

use super::devices::PlatformLoopStop;
use super::uefi_vcpu::VtxVcpuNvmeMem;

impl VtxVcpu {
    pub(in crate::vtx) fn invalidate_ept(&self) -> Result<(), String> {
        if self.caps.invept_single_context {
            unsafe { invept(InveptKind::SingleContext, self.ept.eptp()) }
                .map_err(|err| format!("INVEPT(single) failed: {err:?}"))?;
        } else if self.caps.invept_all_context {
            unsafe { invept(InveptKind::AllContext, 0) }
                .map_err(|err| format!("INVEPT(all) failed: {err:?}"))?;
        }
        Ok(())
    }

    pub(in crate::vtx) fn read_guest_gpa_u32(&self, gpa: u64) -> Option<u32> {
        let mut b = [0u8; 4];
        self.read_guest_gpa_slice(gpa, &mut b)
            .then(|| u32::from_le_bytes(b))
    }

    pub(in crate::vtx) fn translate_any_mode_gva(
        &self,
        cr0: u64,
        cr3: u64,
        cr4: u64,
        efer: u64,
        gva: u64,
    ) -> Option<u64> {
        if (cr0 & CR0_PG) == 0 {
            return Some(gva & 0xFFFF_FFFF);
        }
        if (efer & EFER_LMA) != 0 {
            return self.translate_guest_gva_to_gpa(cr3, gva);
        }
        let va32 = gva & 0xFFFF_FFFF;
        if (cr4 & (1 << 5)) != 0 {
            const MASK: u64 = 0x000F_FFFF_FFFF_F000;
            let pdpt = cr3 & 0xFFFF_FFE0;
            let e3 = self.read_guest_gpa_u64(pdpt + ((va32 >> 30) & 3) * 8)?;
            if (e3 & 1) == 0 {
                return None;
            }
            let e2 = self.read_guest_gpa_u64((e3 & MASK) + ((va32 >> 21) & 0x1FF) * 8)?;
            if (e2 & 1) == 0 {
                return None;
            }
            if (e2 & (1 << 7)) != 0 {
                return Some((e2 & 0x000F_FFFF_FFE0_0000) | (va32 & 0x001F_FFFF));
            }
            let e1 = self.read_guest_gpa_u64((e2 & MASK) + ((va32 >> 12) & 0x1FF) * 8)?;
            if (e1 & 1) == 0 {
                return None;
            }
            Some((e1 & MASK) | (va32 & 0xFFF))
        } else {
            let pd = cr3 & 0xFFFF_F000;
            let pde = u64::from(self.read_guest_gpa_u32(pd + ((va32 >> 22) & 0x3FF) * 4)?);
            if (pde & 1) == 0 {
                return None;
            }
            if (pde & (1 << 7)) != 0 {
                return Some((pde & 0xFFC0_0000) | (va32 & 0x003F_FFFF));
            }
            let pte = u64::from(
                self.read_guest_gpa_u32((pde & 0xFFFF_F000) + ((va32 >> 12) & 0x3FF) * 4)?,
            );
            if (pte & 1) == 0 {
                return None;
            }
            Some((pte & 0xFFFF_F000) | (va32 & 0xFFF))
        }
    }

    pub(in crate::vtx) fn fetch_any_mode_insn(
        &self,
        cr0: u64,
        cr3: u64,
        cr4: u64,
        efer: u64,
        cs_base: u64,
        rip: u64,
    ) -> Option<[u8; 15]> {
        let linear = if (efer & EFER_LMA) != 0 {
            rip
        } else {
            cs_base.wrapping_add(rip) & 0xFFFF_FFFF
        };
        let mut out = [0u8; 15];
        let mut got = 0usize;
        for (i, slot) in out.iter_mut().enumerate() {
            let cur = linear.wrapping_add(i as u64);
            let Some(gpa) = self.translate_any_mode_gva(cr0, cr3, cr4, efer, cur) else {
                break;
            };
            let mut byte = [0u8; 1];
            if !self.read_guest_gpa_slice(gpa, &mut byte) {
                break;
            }
            *slot = byte[0];
            got += 1;
        }
        (got > 0).then_some(out)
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

    pub(super) fn run_platform_stage_loop(
        &mut self,
        plat: &mut VtxOvmfPlatform,
        allow_cow: bool,
        max_exits: u32,
    ) -> Result<PlatformLoopStop, String> {
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(4096);
        let mut exits = 0u32;
        let mut intr_exits = 0u32;

        while exits < max_exits {
            self.sync_ia32e_entry_control();
            let _ = self.prepare_irq_injection()?;
            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
            if status != 0 {
                let vm_err = if status == 2 {
                    unsafe { vmread(VmcsField::VmInstructionError) }.ok()
                } else {
                    None
                };
                return Err(format!(
                    "Platform VMLAUNCH/VMRESUME failed status={status} vm_err={vm_err:?} exits={exits}"
                ));
            }
            self.launched = true;
            self.requeue_idt_vectoring_if_aborted();

            let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }
                .map_err(|err| format!("VMREAD(VmExitReason) failed: {err:?}"))?
                as u32;
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                return Err(format!(
                    "Platform VM-entry failure reason={:?} code={} qual={qual:#x} rip={guest_rip:#x} cr0={cr0:#x} efer={efer:#x}",
                    decoded.reason, decoded.basic_code
                ));
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if intr_exits >= max_intr_exits {
                    return Err(format!(
                        "Platform excessive host ExternalInterrupt exits ({intr_exits}) at rip={guest_rip:#x}"
                    ));
                }
                continue;
            }

            exits += 1;
            let mut advance_rip = true;
            let mut custom_next_rip: Option<u64> = None;

            match decoded.reason {
                VmxExitReason::IoInstruction => {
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
                                IoAccessSize::Byte1 => {
                                    (self.regs.rax & !0xFF) | u64::from(val & 0xFF)
                                }
                                IoAccessSize::Word2 => {
                                    (self.regs.rax & !0xFFFF) | u64::from(val & 0xFFFF)
                                }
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
                }
                VmxExitReason::Rdmsr => {
                    let msr = self.regs.rcx as u32;
                    let val = match msr {
                        MSR_IA32_EFER => unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0),
                        MSR_IA32_PAT => {
                            unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(DEFAULT_GUEST_PAT)
                        }
                        MSR_IA32_APIC_BASE => VTX_LAPIC_MMIO_BASE | 0x900,
                        MSR_IA32_TSC => unsafe { core::arch::x86_64::_rdtsc() },
                        _ => 0,
                    };
                    self.regs.rax = val & 0xFFFF_FFFF;
                    self.regs.rdx = val >> 32;
                }
                VmxExitReason::Wrmsr => {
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
                VmxExitReason::CrAccess => {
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
                }
                VmxExitReason::EptViolation => {
                    let info = EptViolationInfo::from_qualification(qual);
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    if allow_cow && info.is_write_protect() {
                        self.handle_ept_cow_fault(gpa)?;
                        advance_rip = false;
                    } else {
                        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                        let mut insn = [0u8; 15];
                        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn);
                        let access = decode_mmio_insn(&insn[..n]).map_err(|err| {
                            format!(
                                "Platform MMIO decode failed rip={guest_rip:#x} gpa={gpa:#x} n={n}: {err:?}"
                            )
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
                            let val = plat.mmio_read(gpa, width, cpu::now_nanos()).ok_or_else(|| {
                                format!(
                                    "Platform unmapped MMIO read gpa={gpa:#x} width={width} rip={guest_rip:#x}"
                                )
                            })?;
                            if let Some(reg) = access.reg {
                                let old = self.regs.read_mmio_reg(reg);
                                self.regs.write_mmio_reg(
                                    reg,
                                    apply_mmio_load(old, u64::from(val), &access),
                                );
                            }
                        }
                        advance_rip = false;
                        custom_next_rip = Some(guest_rip.wrapping_add(u64::from(access.insn_len)));
                    }
                }
                VmxExitReason::Hlt => {
                    if !self.irq_injector.has_pending() {
                        return Err(format!(
                            "Platform unexpected HLT with no pending MSI rip={guest_rip:#x} exits={exits}"
                        ));
                    }
                    let intr_state =
                        unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0);
                    if (intr_state & u64::from(INTR_BLOCK_STI)) != 0 {
                        let _ = unsafe {
                            vmwrite(
                                VmcsField::GuestInterruptibilityState,
                                intr_state & !u64::from(INTR_BLOCK_STI),
                            )
                        };
                    }
                    advance_rip = true;
                }
                VmxExitReason::InterruptWindow => {
                    self.set_window_exiting_bits(0)?;
                    advance_rip = false;
                }
                VmxExitReason::Vmcall => {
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
                            continue;
                        }
                        VTX_PLAT_VMCALL_CHECKPOINT => {
                            let guest_efer =
                                unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                            if (guest_efer & EFER_LMA) != 0 {
                                self.guest_mode = GuestMode::LongMode64;
                            }
                            return Ok(PlatformLoopStop::Checkpoint { exits });
                        }
                        VTX_PLAT_VMCALL_DONE => {
                            return Ok(PlatformLoopStop::Done {
                                exits,
                                clone_tag: self.regs.rdi,
                                nvme_readback: self.regs.rsi,
                            });
                        }
                        other => {
                            return Err(format!(
                                "Platform unexpected VMCALL rax={other:#x} rip={guest_rip:#x}"
                            ));
                        }
                    }
                }
                other => {
                    return Err(format!(
                        "Platform unexpected VM-exit {other:?} (code={}) qual={qual:#x} rip={guest_rip:#x} exits={exits}",
                        decoded.basic_code
                    ));
                }
            }

            if let Some(next_rip) = custom_next_rip {
                unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                    .map_err(|err| format!("VMWRITE(GuestRip) failed: {err:?}"))?;
            } else if advance_rip {
                let next_rip = advance_guest_rip(guest_rip, inst_len)
                    .ok_or_else(|| format!("invalid VM-exit insn len={inst_len}"))?;
                unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                    .map_err(|err| format!("VMWRITE(GuestRip) failed: {err:?}"))?;
            }
        }
        Err(format!("Platform stage exceeded max_exits ({max_exits})"))
    }
}
