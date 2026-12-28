use crate::cpu;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::virtual_nvme::NvmeGuestMem;
use cranos_runtime::vtx_ept::{
    CR0_PG, CR4_VMXE, DEFAULT_GUEST_PAT, EFER_LMA, EFER_LME, ENTRY_IA32E_MODE_GUEST, EptMemoryType,
    EptPermissions, EptPlan, EptRangeRequest, EptViolationInfo, GuestMode, IoAccessSize,
    IoDirection, IoExitInfo, MSR_IA32_APIC_BASE, MSR_IA32_EFER, MSR_IA32_PAT, MSR_IA32_TSC,
    VmcsField, VmxCapabilities, VmxExitReason, advance_guest_rip,
};
use cranos_runtime::vtx_mmio::{
    INTR_BLOCK_STI, apply_mmio_load, decode_mmio_insn, extract_mmio_store,
};
use cranos_runtime::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;
use cranos_runtime::vtx_uefi_ovmf::{
    VTX_UEFI_BOCHS_LFB_GPA, VTX_UEFI_BOCHS_LFB_SIZE, VTX_UEFI_GUEST_RAM_BYTES, VTX_UEFI_ROM_GPA,
    VTX_UEFI_ROM_SIZE, VTX_UEFI_VMCALL_CHECKPOINT, VTX_UEFI_VMCALL_DONE, VtxUefiPlatform,
};

use super::super::ept::{EptTable, SparseVmFramesGuard};
use super::super::vcpu::VtxVcpu;
use super::super::vmx_ops::{IrqDisableGuard, VtxGuestRegs, vmread, vmwrite, vtx_enter_guest};

// ============================================================================
// Intel VT-x Phase 16: Unrestricted-Guest 16->32->64-Bit UEFI Reset Vector,
// `fw_cfg`, CMOS/RTC, ACPI PM Timer, PCIe NVMe + MSI, Bochs VBE GOP & CoW Fork
// ============================================================================

pub(in crate::vtx) const VTX_UEFI_RAM_CHUNKS: usize = VTX_UEFI_GUEST_RAM_BYTES / (PAGE_2M as usize); // 16 x 2 MiB
pub(in crate::vtx) const VTX_UEFI_LFB_CHUNKS: usize = VTX_UEFI_BOCHS_LFB_SIZE / (PAGE_2M as usize); // 2 x 2 MiB
pub(super) const VTX_UEFI_ROM_CHUNK_IDX: usize = VTX_UEFI_RAM_CHUNKS + VTX_UEFI_LFB_CHUNKS; // chunk 18
pub(super) const VTX_UEFI_TOTAL_CHUNKS: usize = VTX_UEFI_ROM_CHUNK_IDX + 1; // 19 x 2 MiB = 38 MiB

pub(super) struct VtxVcpuNvmeMem<'a> {
    pub(super) vcpu: &'a mut VtxVcpu,
    pub(super) allow_cow: bool,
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

pub(super) enum UefiLoopStop {
    Checkpoint {
        exits: u32,
        guest_efer: u64,
        guest_cs_ar: u32,
    },
    Done {
        exits: u32,
        clone_tag: u64,
        lba4_magic: u64,
    },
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

    pub(super) fn run_uefi_stage_loop(
        &mut self,
        plat: &mut VtxUefiPlatform,
        allow_cow: bool,
        max_exits: u32,
    ) -> Result<UefiLoopStop, String> {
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
                    "UEFI VMLAUNCH/VMRESUME failed status={status} vm_err={vm_err:?} exits={exits}"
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
                let cs_ar = unsafe { vmread(VmcsField::GuestCsAccessRights) }.unwrap_or(0);
                return Err(format!(
                    "UEFI VM-entry failure reason={:?} code={} qual={qual:#x} rip={guest_rip:#x} cr0={cr0:#x} efer={efer:#x} cs_ar={cs_ar:#x}",
                    decoded.reason, decoded.basic_code
                ));
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if intr_exits >= max_intr_exits {
                    return Err(format!(
                        "UEFI excessive host ExternalInterrupt exits ({intr_exits}) at rip={guest_rip:#x}"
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
                            "UEFI unsupported I/O exit qualification={qual:#x} rip={guest_rip:#x}"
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
                            plat.pio_out(
                                io.port,
                                out_val,
                                |g, d| self.read_guest_gpa_slice(g, d),
                                |g, s| self.write_guest_gpa_slice(g, s),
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
                            "UEFI unsupported CR access qual={qual:#x} rip={guest_rip:#x}"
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
                                "UEFI MMIO decode failed rip={guest_rip:#x} gpa={gpa:#x} n={n}: {err:?}"
                            )
                        })?;
                        let width = access.width.bytes() as u8;
                        if access.is_write {
                            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                            let val = extract_mmio_store(reg_val, &access) as u32;
                            let msi_res = {
                                let mut nvme_mem = VtxVcpuNvmeMem {
                                    vcpu: self,
                                    allow_cow,
                                };
                                plat.mmio_write(gpa, width, val, &mut nvme_mem)
                            };
                            match msi_res {
                                Some(Some(target)) => {
                                    let _ = self.irq_injector.enqueue_external_irq(target.vector);
                                }
                                Some(None) => {}
                                None => {
                                    return Err(format!(
                                        "UEFI unmapped MMIO write gpa={gpa:#x} val={val:#x} rip={guest_rip:#x}"
                                    ));
                                }
                            }
                        } else {
                            let val = plat.mmio_read(gpa, width).ok_or_else(|| {
                                format!("UEFI unmapped MMIO read gpa={gpa:#x} rip={guest_rip:#x}")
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
                            "UEFI unexpected HLT with no pending MSI at rip={guest_rip:#x} exits={exits}"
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
                    if self.regs.rax == VTX_UEFI_VMCALL_CHECKPOINT {
                        let guest_efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                        let guest_cs_ar =
                            unsafe { vmread(VmcsField::GuestCsAccessRights) }.unwrap_or(0) as u32;
                        if (guest_efer & EFER_LMA) != 0 {
                            self.guest_mode = GuestMode::LongMode64;
                        }
                        return Ok(UefiLoopStop::Checkpoint {
                            exits,
                            guest_efer,
                            guest_cs_ar,
                        });
                    }
                    if self.regs.rax == VTX_UEFI_VMCALL_DONE {
                        return Ok(UefiLoopStop::Done {
                            exits,
                            clone_tag: self.regs.rdi,
                            lba4_magic: self.regs.rsi,
                        });
                    }
                    return Err(format!(
                        "UEFI unexpected VMCALL rax={:#x} rip={guest_rip:#x}",
                        self.regs.rax
                    ));
                }
                other => {
                    return Err(format!(
                        "UEFI unexpected VM-exit {other:?} (code={}) qual={qual:#x} rip={guest_rip:#x} exits={exits}",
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
        Err(format!("UEFI stage exceeded max_exits ({max_exits})"))
    }
}

pub(super) fn build_uefi_ept(
    caps: &VmxCapabilities,
    frames: &SparseVmFramesGuard,
    read_only_cow: bool,
) -> Result<EptTable, String> {
    let rw_perms = if read_only_cow {
        EptPermissions::RX
    } else {
        EptPermissions::RWX
    };
    let mut ranges = Vec::with_capacity(VTX_UEFI_TOTAL_CHUNKS);
    // 1. 32 MiB Guest RAM (`0x0000_0000..0x0200_0000`, 16 x 2 MiB EPT hugepages).
    for idx in 0..VTX_UEFI_RAM_CHUNKS {
        let hpa = frames
            .frames
            .get(idx)
            .and_then(|x| *x)
            .ok_or_else(|| format!("missing UEFI RAM frame {idx}"))?;
        ranges.push(EptRangeRequest {
            guest_gpa: (idx as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: rw_perms,
            ignore_pat: false,
        });
    }
    // 2. 4 MiB Bochs VBE GOP LFB (`0xC000_0000..0xC040_0000`, 2 x 2 MiB EPT hugepages).
    for i in 0..VTX_UEFI_LFB_CHUNKS {
        let idx = VTX_UEFI_RAM_CHUNKS + i;
        let hpa = frames
            .frames
            .get(idx)
            .and_then(|x| *x)
            .ok_or_else(|| format!("missing UEFI LFB frame {i}"))?;
        ranges.push(EptRangeRequest {
            guest_gpa: VTX_UEFI_BOCHS_LFB_GPA + (i as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: rw_perms,
            ignore_pat: false,
        });
    }
    // 3. 64 KiB UEFI Reset-Vector Flash ROM (`0xFFFF_0000..0x1_0000_0000`, 16 x 4 KiB RX leaves).
    let rom_hpa = frames
        .frames
        .get(VTX_UEFI_ROM_CHUNK_IDX)
        .and_then(|x| *x)
        .ok_or_else(|| String::from("missing UEFI ROM frame"))?;
    ranges.push(EptRangeRequest {
        guest_gpa: VTX_UEFI_ROM_GPA,
        host_hpa: rom_hpa,
        size: VTX_UEFI_ROM_SIZE as u64,
        memory_type: EptMemoryType::WriteBack,
        permissions: EptPermissions::RX,
        ignore_pat: false,
    });

    let plan = EptPlan::from_ranges(&ranges, caps.ept_2m_pages, caps.ept_execute_only)
        .map_err(|err| format!("failed to build UEFI EPT plan: {err:?}"))?;
    let mut ept = EptTable::from_plan(caps, &plan)?;
    let _ = ept.enable_ad_bits()?;
    Ok(ept)
}

pub(super) fn read_lfb_from_sparse_frames(
    frames: &SparseVmFramesGuard,
    gpa: u64,
    dst: &mut [u8],
) -> bool {
    let Some(off_in_lfb) = gpa.checked_sub(VTX_UEFI_BOCHS_LFB_GPA) else {
        return false;
    };
    let mut done = 0usize;
    while done < dst.len() {
        let cur = off_in_lfb + (done as u64);
        let lfb_chunk = (cur / PAGE_2M) as usize;
        if lfb_chunk >= VTX_UEFI_LFB_CHUNKS {
            return false;
        }
        let Some(Some(hpa)) = frames.frames.get(VTX_UEFI_RAM_CHUNKS + lfb_chunk) else {
            return false;
        };
        let off = (cur & (PAGE_2M - 1)) as usize;
        let take = (dst.len() - done).min((PAGE_2M as usize) - off);
        unsafe {
            core::ptr::copy_nonoverlapping(
                (*hpa as *const u8).add(off),
                dst.as_mut_ptr().add(done),
                take,
            );
        }
        done += take;
    }
    true
}
