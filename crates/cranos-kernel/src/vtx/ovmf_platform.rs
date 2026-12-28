use crate::{cpu, idt, mem, ring0};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::guest_acpi::{
    ACPI_ECAM_BASE, ACPI_ECAM_SIZE, ACPI_RESET_PORT, GuestAcpiConfig,
};
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::ioapic::{IOAPIC_MMIO_BASE, IOAPIC_MMIO_SIZE, VirtualIoapic};
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::pci_passthrough::AccessWidth;
use cranos_runtime::uefi_mmio::{UefiMmioBus, UefiMmioContext, UefiMmioOp, emulate_uefi_mmio};
use cranos_runtime::virtual_e1000::{
    E1000_DEVICE_ID, E1000_VENDOR_ID, VIRTUAL_E1000_BAR0_SIZE, VIRTUAL_E1000_GSI,
    VIRTUAL_E1000_IO_SIZE, VirtualE1000,
};
use cranos_runtime::virtual_nvme::{NvmeGuestMem, VIRTUAL_NVME_BAR0_SIZE, VirtualNvme};
use cranos_runtime::virtual_pci::{BOCHS_MMIO_SIZE, NvmeIrqUpdate, VirtualPciBus};
use cranos_runtime::virtual_xhci::{VIRTUAL_XHCI_BAR0_SIZE, VirtualXhci};
use cranos_runtime::vlapic::{
    APIC_BASE_EN, APIC_BASE_EXTD, IcrAction, VirtualLapic, X2APIC_MSR_BASE, X2APIC_MSR_END,
};
use cranos_runtime::vtx_ept::{
    CR0_PG, CR4_VMXE, DEFAULT_GUEST_PAT, EFER_LMA, EFER_LME, ENTRY_IA32E_MODE_GUEST, EptMemoryType,
    EptPageSize, EptPermissions, EptPlan, EptRangeRequest, EptSpan, EptViolationInfo, GuestMode,
    IoAccessSize, IoDirection, IoExitInfo, MSR_IA32_APIC_BASE, MSR_IA32_EFER, MSR_IA32_MISC_ENABLE,
    MSR_IA32_PAT, MSR_IA32_TSC, PROC_PAUSE_EXITING, VmcsField, VmxCapabilities, VmxExitReason,
    advance_guest_rip,
};
use cranos_runtime::vtx_mmio::{
    INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, PROC_INTERRUPT_WINDOW_EXITING, RFLAGS_IF_BIT,
    VmEntryIntrInfo, VtxIrqInjector, apply_mmio_load, crc32_ieee, decode_mmio_insn,
    extract_mmio_store,
};
use cranos_runtime::vtx_ovmf_platform::{
    EFI_SYSTEM_TABLE_SIGNATURE, VTX_OVMF_DEBUGCON_PORT, VTX_OVMF_VMCALL_BOOTX64_OK,
    VTX_PLAT_CLONE_NVME_LBA, VTX_PLAT_CLONE_NVME_MAGIC, VTX_PLAT_CLONE_TAG,
    VTX_PLAT_E1000_BAR0_GPA, VTX_PLAT_E1000_BASE_TX_TAG, VTX_PLAT_E1000_CLONE_TX_TAG,
    VTX_PLAT_E1000_ECHO_XOR, VTX_PLAT_MAILBOX_GPA, VTX_PLAT_PE64_MARKER,
    VTX_PLAT_VMCALL_CHECKPOINT, VTX_PLAT_VMCALL_DONE, VTX_PLAT_VMCALL_INJECT_XHCI,
    VTX_PLAT_XHCI_BAR0_GPA, VTX_PLAT_XHCI_DEVICE_ID, VTX_PLAT_XHCI_VENDOR_ID, VtxLegacyPcPorts,
    VtxOvmfPlatform, VtxOvmfPlatformSummary, VtxPlatformMailbox, VtxPlatformSnapshot,
    VtxShadowMtrrs, VtxUefiBootDisk, build_vtx_pe_loader_rom,
};
use cranos_runtime::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;
use cranos_runtime::vtx_uefi_ovmf::{
    VBE_DISPI_ID5, VTX_UEFI_BOCHS_DEVICE_ID, VTX_UEFI_BOCHS_LFB_GPA, VTX_UEFI_BOCHS_LFB_SIZE,
    VTX_UEFI_BOCHS_VENDOR_ID, VTX_UEFI_BOOT_LBA, VTX_UEFI_BOOT_SECTOR_MAGIC, VTX_UEFI_CLONE_LBA,
    VTX_UEFI_CLONE_SECTOR_MAGIC, VTX_UEFI_CLONE_TAG, VTX_UEFI_GUEST_RAM_BYTES,
    VTX_UEFI_MAILBOX_GPA, VTX_UEFI_NVME_BAR0_GPA, VTX_UEFI_NVME_CLASS_REV, VTX_UEFI_NVME_DEVICE_ID,
    VTX_UEFI_NVME_LBA2_GPA, VTX_UEFI_NVME_LBA4_GPA, VTX_UEFI_NVME_VENDOR_ID,
    VTX_UEFI_RESET_CS_BASE, VTX_UEFI_RESET_RIP, VTX_UEFI_ROM_GPA, VTX_UEFI_ROM_SIZE,
    VTX_UEFI_STAGE32_MARKER, VTX_UEFI_STAGE64_MARKER, VTX_UEFI_VMCALL_CHECKPOINT,
    VTX_UEFI_VMCALL_DONE, VtxUefiMailbox, VtxUefiPlatform, VtxUefiProbeSummary, VtxUefiSnapshot,
    build_vtx_uefi_rom, uefi_reset_vector_guest_state,
};
use cranos_runtime::win_platform::{
    AcpiPm, BOCHS_FB_GPA, BOCHS_FB_SIZE, BochsVbe, FW_CFG_DATA_PORT, FW_CFG_DMA_HI_PORT,
    FW_CFG_DMA_LO_PORT, FW_CFG_SEL_PORT, FwCfg, HPET_MMIO_BASE, HPET_MMIO_SIZE, Ps2Controller,
    RtcUtc, VBE_DISPI_DATA_PORT, VBE_DISPI_INDEX_PORT, VirtualCmos, VirtualHpet,
};

use super::ept::{EptTable, GuestRamBacking, SparseVmFramesGuard};
use super::vcpu::VtxVcpu;
use super::vmx_ops::{
    InveptKind, IrqDisableGuard, VTX_PROBE_LOCK, VmxRootGuard, VtxGuestRegs,
    format_vtx_probe_err_fields, invept, merge_json_object, probe, vmread, vmwrite,
    vtx_enter_guest,
};

// ============================================================================
// Intel VT-x Phase 16: Unrestricted-Guest 16->32->64-Bit UEFI Reset Vector,
// `fw_cfg`, CMOS/RTC, ACPI PM Timer, PCIe NVMe + MSI, Bochs VBE GOP & CoW Fork
// ============================================================================

pub(super) const VTX_UEFI_RAM_CHUNKS: usize = VTX_UEFI_GUEST_RAM_BYTES / (PAGE_2M as usize); // 16 x 2 MiB
pub(super) const VTX_UEFI_LFB_CHUNKS: usize = VTX_UEFI_BOCHS_LFB_SIZE / (PAGE_2M as usize); // 2 x 2 MiB
const VTX_UEFI_ROM_CHUNK_IDX: usize = VTX_UEFI_RAM_CHUNKS + VTX_UEFI_LFB_CHUNKS; // chunk 18
const VTX_UEFI_TOTAL_CHUNKS: usize = VTX_UEFI_ROM_CHUNK_IDX + 1; // 19 x 2 MiB = 38 MiB

struct VtxVcpuNvmeMem<'a> {
    vcpu: &'a mut VtxVcpu,
    allow_cow: bool,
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

enum UefiLoopStop {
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
    pub(super) fn write_guest_gpa_slice_cow(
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

    pub(super) fn uefi_read_gpr_by_index(&self, idx: u8) -> u64 {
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

    pub(super) fn uefi_write_gpr_by_index(&mut self, idx: u8, val: u64) {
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

    pub(super) fn sync_ia32e_entry_control(&self) {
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

    fn run_uefi_stage_loop(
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

fn build_uefi_ept(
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

fn read_lfb_from_sparse_frames(frames: &SparseVmFramesGuard, gpa: u64, dst: &mut [u8]) -> bool {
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

/// Runs the Intel VT-x Phase 16 UEFI/OVMF reset-vector, `fw_cfg`, CMOS/RTC, ACPI PM Timer,
/// PCIe NVMe + MSI, Bochs VBE GOP, and sub-millisecond `CRNVTXU1` CoW fork probe
/// (`POST /vm/vtx_uefi_ovmf_probe`).
pub fn run_vtx_uefi_ovmf_probe() -> (&'static str, String) {
    let vtx_probe = probe();
    let Some(caps) = vtx_probe.caps else {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_uefi_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    };
    if !vtx_probe.is_ready() || !caps.unrestricted_guest {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("unrestricted guest unsupported");
        return (
            "501 Not Implemented",
            format_uefi_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }

    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 26,
        hour: 8,
        minute: 15,
        second: 42,
    };

    let run_res: Result<(VtxUefiProbeSummary, serde_json::Value), String> = (|| {
        let frames = SparseVmFramesGuard::acquire(VTX_UEFI_TOTAL_CHUNKS)?;
        // Copy 64 KiB UEFI flash ROM into chunk 18.
        let rom = build_vtx_uefi_rom();
        let rom_hpa = frames.frames[VTX_UEFI_ROM_CHUNK_IDX]
            .ok_or_else(|| String::from("missing UEFI ROM HPA"))?;
        unsafe {
            core::ptr::copy_nonoverlapping(rom.as_ptr(), rom_hpa as *mut u8, rom.len());
        }

        let vmx_root = VmxRootGuard::enter(caps)?;
        let start_ns = cpu::now_nanos();
        let mut base_plat = VtxUefiPlatform::new(VTX_UEFI_GUEST_RAM_BYTES, start_ns, utc);
        let reset_guest = uefi_reset_vector_guest_state(&caps)
            .map_err(|err| format!("reset vector VMCS build failed: {err:?}"))?;
        let base_ept = build_uefi_ept(&caps, &frames, false)?;
        let mut base_vcpu = VtxVcpu::new_configured_inner(
            caps,
            base_ept,
            GuestRamBacking::ExternalBorrowed,
            reset_guest,
            VtxGuestRegs::default(),
            VtxIrqInjector::new(),
            Some(&vmx_root),
        )?;
        let base_vpid = base_vcpu.vpid;

        let boot_t0 = cpu::now_nanos();
        let (base_exits, guest_efer, guest_cs_ar) =
            match base_vcpu.run_uefi_stage_loop(&mut base_plat, false, 4096)? {
                UefiLoopStop::Checkpoint {
                    exits,
                    guest_efer,
                    guest_cs_ar,
                } => (exits, guest_efer, guest_cs_ar),
                UefiLoopStop::Done { .. } => {
                    return Err(String::from("base UEFI VM hit DONE before CHECKPOINT"));
                }
            };
        let uefi_boot_us = cpu::now_nanos().saturating_sub(boot_t0) / 1_000;

        let mut mb_bytes = [0u8; 128];
        if !base_vcpu.read_guest_gpa_slice(VTX_UEFI_MAILBOX_GPA, &mut mb_bytes) {
            return Err(String::from("failed reading base UEFI mailbox"));
        }
        let base_mb = VtxUefiMailbox::decode(&mb_bytes);

        let transitioned_16_to_32_to_64 = (guest_efer & EFER_LMA) != 0
            && (guest_cs_ar & (1 << 13)) != 0
            && base_mb.stage32_marker == VTX_UEFI_STAGE32_MARKER
            && base_mb.stage64_marker == VTX_UEFI_STAGE64_MARKER;

        let fw_cfg_verified = base_mb.fw_cfg_sig == u32::from_le_bytes(*b"QEMU")
            && base_mb.fw_cfg_dma_hi_sig == u32::from_le_bytes(*b"QEMU")
            && base_mb.fw_cfg_dma_lo_sig == u32::from_le_bytes(*b" CFG")
            && base_mb.fw_cfg_dma_status == 0
            && base_mb.fw_cfg_e820_len == (VTX_UEFI_GUEST_RAM_BYTES as u64)
            && base_plat.fw_cfg.dma_ops() >= 1;

        let cmos_rtc_verified = base_mb.cmos_packed == 0x2601_0080;
        let pm_timer_monotonic = base_mb.pm_timer_t1 > base_mb.pm_timer_t0;

        let expected_nvme_id =
            u32::from(VTX_UEFI_NVME_VENDOR_ID) | (u32::from(VTX_UEFI_NVME_DEVICE_ID) << 16);
        let expected_bochs_id =
            u32::from(VTX_UEFI_BOCHS_VENDOR_ID) | (u32::from(VTX_UEFI_BOCHS_DEVICE_ID) << 16);
        let pcie_nvme_probed = base_mb.nvme_pci_id == expected_nvme_id
            && base_mb.nvme_pci_class == VTX_UEFI_NVME_CLASS_REV
            && (base_mb.nvme_bar0 & !0xF) == (VTX_UEFI_NVME_BAR0_GPA as u32)
            && base_mb.bochs_pci_id == expected_bochs_id
            && (base_mb.bochs_bar0 & !0xF) == (VTX_UEFI_BOCHS_LFB_GPA as u32)
            && base_mb.nvme_vs == 0x0001_0400
            && (base_mb.nvme_csts & 1) == 1;

        let nvme_msi_count_base = base_mb.nvme_msi_count;
        let nvme_msi_delivered = nvme_msi_count_base >= 4 && base_plat.nvme.msi_deliveries() >= 4;

        let mut sec2 = [0u8; 512];
        if !base_vcpu.read_guest_gpa_slice(VTX_UEFI_NVME_LBA2_GPA, &mut sec2) {
            return Err(String::from("failed reading LBA 2 DMA buffer from base VM"));
        }
        let lba2_crc = crc32_ieee(&sec2);
        let expected_lba2_crc = base_plat
            .disk
            .sector_crc32(VTX_UEFI_BOOT_LBA)
            .ok_or_else(|| String::from("missing expected LBA 2 CRC"))?;
        let nvme_sector_crc_ok =
            lba2_crc == expected_lba2_crc && base_mb.nvme_lba2_magic == VTX_UEFI_BOOT_SECTOR_MAGIC;

        let bochs_gop_enabled =
            base_mb.vbe_id == u32::from(VBE_DISPI_ID5) && base_plat.gop.is_lfb_enabled();
        let frame1 = base_plat
            .gop
            .scan_lfb_digest(|g, d| base_vcpu.read_guest_gpa_slice(g, d))
            .ok_or_else(|| String::from("failed computing Bochs GOP Frame 1 digest"))?;

        // Capture, encode, verify, and decode `CRNVTXU1` authenticated UEFI snapshot!
        let vcpu_snap = base_vcpu.capture_snapshot(VTX_UEFI_GUEST_RAM_BYTES as u64)?;
        let uefi_snap = base_plat.capture_uefi_snapshot(vcpu_snap, frame1.crc32, lba2_crc);
        let encoded_snap = uefi_snap.encode();
        let snapshot_bytes = encoded_snap.len();
        let decoded_snap = VtxUefiSnapshot::decode(&encoded_snap)
            .map_err(|err| format!("CRNVTXU1 decode failed: {err:?}"))?;
        let snapshot_crc_ok = decoded_snap == uefi_snap;
        let decoded_vcpu = decoded_snap
            .decode_vcpu()
            .map_err(|err| format!("CRNVTXU1 vCPU decode failed: {err:?}"))?;

        // Release Base VMCS cleanly before launching CoW Clone directly in 64-bit Long Mode.
        drop(base_vcpu);

        // Pre-instantiate the static platform scaffold (disk + ACPI fw_cfg blobs) once, then
        // time the live sub-millisecond CoW fork: CoW EPT + snapshot restore + VMCS + clone run!
        let mut clone_plat = VtxUefiPlatform::new(VTX_UEFI_GUEST_RAM_BYTES, start_ns, utc);
        let fork_t0 = cpu::now_nanos();
        clone_plat
            .restore_uefi_snapshot(&decoded_snap)
            .map_err(|err| format!("restore_uefi_snapshot failed: {err}"))?;
        let clone_ept = build_uefi_ept(&caps, &frames, true)?;
        let mut clone_regs = VtxGuestRegs::from_arch_regs(decoded_vcpu.state.regs);
        clone_regs.rax = VTX_UEFI_CLONE_TAG;
        let clone_guest = decoded_vcpu.state.to_vmcs_guest_state();
        let clone_irq = VtxIrqInjector::from_raw(
            decoded_vcpu.state.pending_irqs,
            decoded_vcpu.state.pending_nmi,
        );
        let mut clone_vcpu = VtxVcpu::new_configured_inner(
            caps,
            clone_ept,
            GuestRamBacking::ExternalBorrowed,
            clone_guest,
            clone_regs,
            clone_irq,
            Some(&vmx_root),
        )?;
        let uefi_cow_fork_us = cpu::now_nanos().saturating_sub(fork_t0) / 1_000;
        let clone_vpid = clone_vcpu.vpid;

        let exec_t0 = cpu::now_nanos();
        let (clone_exits, clone_tag_out, clone_lba4_out) =
            match clone_vcpu.run_uefi_stage_loop(&mut clone_plat, true, 4096)? {
                UefiLoopStop::Done {
                    exits,
                    clone_tag,
                    lba4_magic,
                } => (exits, clone_tag, lba4_magic),
                UefiLoopStop::Checkpoint { .. } => {
                    return Err(String::from("clone UEFI VM unexpectedly hit CHECKPOINT"));
                }
            };
        let clone_exec_us = cpu::now_nanos().saturating_sub(exec_t0) / 1_000;

        let mut clone_mb_bytes = [0u8; 128];
        if !clone_vcpu.read_guest_gpa_slice(VTX_UEFI_MAILBOX_GPA, &mut clone_mb_bytes) {
            return Err(String::from("failed reading clone UEFI mailbox"));
        }
        let clone_mb = VtxUefiMailbox::decode(&clone_mb_bytes);

        let mut sec4 = [0u8; 512];
        if !clone_vcpu.read_guest_gpa_slice(VTX_UEFI_NVME_LBA4_GPA, &mut sec4) {
            return Err(String::from(
                "failed reading LBA 4 DMA buffer from clone VM",
            ));
        }
        let lba4_crc = crc32_ieee(&sec4);
        let expected_lba4_crc = clone_plat
            .disk
            .sector_crc32(VTX_UEFI_CLONE_LBA)
            .ok_or_else(|| String::from("missing expected LBA 4 CRC"))?;
        let nvme_clone_sector_crc_ok = lba4_crc == expected_lba4_crc
            && clone_mb.nvme_lba4_magic == VTX_UEFI_CLONE_SECTOR_MAGIC
            && clone_lba4_out == VTX_UEFI_CLONE_SECTOR_MAGIC;

        let frame2 = clone_plat
            .gop
            .scan_lfb_digest(|g, d| clone_vcpu.read_guest_gpa_slice(g, d))
            .ok_or_else(|| String::from("failed computing Bochs GOP Frame 2 digest"))?;

        // Verify strict physical CoW isolation directly on Base backing frames!
        let base_frame1_after = base_plat
            .gop
            .scan_lfb_digest(|g, d| read_lfb_from_sparse_frames(&frames, g, d))
            .ok_or_else(|| String::from("failed verifying base LFB preservation"))?;
        let base_frame1_preserved = base_frame1_after.crc32 == frame1.crc32;

        let mut base_tag_after = [0u8; 8];
        let mut base_lba4_after = [0u8; 8];
        let _ = frames.read_gpa(VTX_UEFI_MAILBOX_GPA + 0x50, &mut base_tag_after);
        let _ = frames.read_gpa(VTX_UEFI_NVME_LBA4_GPA, &mut base_lba4_after);
        let clone_isolated = base_frame1_preserved
            && clone_tag_out == VTX_UEFI_CLONE_TAG
            && clone_mb.clone_tag == VTX_UEFI_CLONE_TAG
            && u64::from_le_bytes(base_tag_after) == 0
            && u64::from_le_bytes(base_lba4_after) == 0;

        let clone_cow_4k_pages = clone_vcpu.cow_pages.len();
        let clone_ept_stats = clone_vcpu
            .ept
            .hugepage_stats(VTX_UEFI_GUEST_RAM_BYTES as u64, clone_cow_4k_pages);

        drop(clone_vcpu);
        drop(vmx_root);
        drop(frames);

        let summary = VtxUefiProbeSummary {
            reset_cs_base: VTX_UEFI_RESET_CS_BASE,
            reset_rip: VTX_UEFI_RESET_RIP,
            unrestricted_guest: caps.unrestricted_guest,
            transitioned_16_to_32_to_64,
            fw_cfg_verified,
            cmos_rtc_verified,
            pm_timer_monotonic,
            pcie_nvme_probed,
            nvme_msi_delivered,
            nvme_msi_count_base,
            nvme_msi_count_clone: clone_mb.nvme_msi_count,
            nvme_sector_crc_ok,
            nvme_clone_sector_crc_ok,
            bochs_gop_enabled,
            gop_frame1_crc: frame1.crc32,
            gop_frame2_crc: frame2.crc32,
            base_frame1_preserved,
            snapshot_bytes,
            snapshot_crc_ok,
            uefi_cow_fork_us,
            clone_cow_4k_pages,
            clone_isolated,
            arena_bytes_after: 0, // filled right after outer scope
        };
        let extra = serde_json::json!({
            "uefi_boot_us": uefi_boot_us,
            "clone_exec_us": clone_exec_us,
            "base_exits": base_exits,
            "clone_exits": clone_exits,
            "base_vpid": base_vpid,
            "clone_vpid": clone_vpid,
            "pm_timer_t0": base_mb.pm_timer_t0,
            "pm_timer_t1": base_mb.pm_timer_t1,
            "lba2_crc32": lba2_crc,
            "lba4_crc32": lba4_crc,
            "gop_width": frame1.width,
            "gop_height": frame1.height,
            "gop_frame1_nonzero_px": frame1.non_zero_pixels,
            "gop_frame2_nonzero_px": frame2.non_zero_pixels,
            "clone_lazy_splits_2m_to_4k": clone_ept_stats.lazy_splits_2m_to_4k,
            "clone_untouched_huge_2m": clone_ept_stats.huge_2m_leaves,
        });
        Ok((summary, extra))
    })();

    let (mut summary, extra) = match run_res {
        Ok(v) => v,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_uefi_probe_err(true, err),
            );
        }
    };
    summary.arena_bytes_after = mem::vm_arena_used_bytes();
    let ok = summary.all_passed();
    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "reset_cs_base": summary.reset_cs_base,
        "reset_rip": summary.reset_rip,
        "unrestricted_guest": summary.unrestricted_guest,
        "transitioned_16_to_32_to_64": summary.transitioned_16_to_32_to_64,
        "fw_cfg_verified": summary.fw_cfg_verified,
        "cmos_rtc_verified": summary.cmos_rtc_verified,
        "pm_timer_monotonic": summary.pm_timer_monotonic,
        "pcie_nvme_probed": summary.pcie_nvme_probed,
        "nvme_msi_delivered": summary.nvme_msi_delivered,
        "nvme_msi_count_base": summary.nvme_msi_count_base,
        "nvme_msi_count_clone": summary.nvme_msi_count_clone,
        "nvme_sector_crc_ok": summary.nvme_sector_crc_ok,
        "nvme_clone_sector_crc_ok": summary.nvme_clone_sector_crc_ok,
        "bochs_gop_enabled": summary.bochs_gop_enabled,
        "gop_frame1_crc": summary.gop_frame1_crc,
        "gop_frame2_crc": summary.gop_frame2_crc,
        "base_frame1_preserved": summary.base_frame1_preserved,
        "snapshot_bytes": summary.snapshot_bytes,
        "snapshot_crc_ok": summary.snapshot_crc_ok,
        "uefi_cow_fork_us": summary.uefi_cow_fork_us,
        "clone_cow_4k_pages": summary.clone_cow_4k_pages,
        "clone_isolated": summary.clone_isolated,
        "arena_bytes_after": summary.arena_bytes_after,
        "error": if ok { serde_json::Value::Null } else { serde_json::Value::String(String::from("UEFI Phase 16 invariant failed")) },
    });
    merge_json_object(&mut payload, extra);
    let mut out = payload.to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_uefi_probe_err(supported: bool, error: String) -> String {
    format_vtx_probe_err_fields(
        supported,
        &[
            "unrestricted_guest",
            "transitioned_16_to_32_to_64",
            "fw_cfg_verified",
            "cmos_rtc_verified",
            "pm_timer_monotonic",
            "pcie_nvme_probed",
            "nvme_msi_delivered",
            "nvme_sector_crc_ok",
            "bochs_gop_enabled",
            "clone_isolated",
        ],
        &error,
    )
}

// ============================================================================
// Intel VT-x Phase 17: Real `OVMF.4m.fd` UEFI Firmware Boot + Virtual PCIe
// xHCI HID Tablet (`00:04.0`) + Virtual PCIe E1000 NIC (`00:05.0`) + PE32+
// `\EFI\BOOT\BOOTX64.EFI` + `CRNVTXW1` Sub-Millisecond CoW Fork
// ============================================================================

pub(super) const VTX_OVMF_RAM_CHUNKS: usize = 128; // 256 MiB RAM (128 x 2 MiB EPT hugepages)
const VTX_OVMF_RAM_BYTES: usize = VTX_OVMF_RAM_CHUNKS * (PAGE_2M as usize);
pub(super) const VTX_OVMF_FB_CHUNKS: usize = (BOCHS_FB_SIZE / PAGE_2M) as usize; // 8 x 2 MiB = 16 MiB
pub(super) const VTX_OVMF_MAX_EXITS: u32 = 2_000_000;
pub(super) const VTX_OVMF_WALL_TIMEOUT_NS: u64 = 25_000_000_000;

enum PlatformLoopStop {
    Checkpoint {
        exits: u32,
    },
    Done {
        exits: u32,
        clone_tag: u64,
        nvme_readback: u64,
    },
}

struct RealOvmfOutcome {
    present: bool,
    bootx64_executed: bool,
    fw_bytes: usize,
    exits: u32,
    boot_us: u64,
    nvme_reads: u64,
    vbe_enabled: bool,
    vbe_width: u16,
    vbe_height: u16,
    efi_revision: u32,
    efi_signature_ok: bool,
    debugcon_marker_seen: bool,
    debugcon_tail: String,
    arena_bytes_after: usize,
    error: Option<String>,
}

impl RealOvmfOutcome {
    fn absent() -> Self {
        Self {
            present: false,
            bootx64_executed: false,
            fw_bytes: 0,
            exits: 0,
            boot_us: 0,
            nvme_reads: 0,
            vbe_enabled: false,
            vbe_width: 0,
            vbe_height: 0,
            efi_revision: 0,
            efi_signature_ok: false,
            debugcon_marker_seen: false,
            debugcon_tail: String::new(),
            arena_bytes_after: mem::vm_arena_used_bytes(),
            error: None,
        }
    }
}

pub(super) struct VtxOvmfDevices {
    pub(super) pci: VirtualPciBus,
    pub(super) vbe: BochsVbe,
    pub(super) nvme: VirtualNvme,
    pub(super) disk: VtxUefiBootDisk,
    pub(super) xhci: VirtualXhci,
    pub(super) e1000: VirtualE1000,
    pub(super) ioapic: VirtualIoapic,
    pub(super) hpet: VirtualHpet,
    pub(super) acpi_pm: AcpiPm,
    pub(super) cmos: VirtualCmos,
    pub(super) fw_cfg: FwCfg,
    pub(super) lapic: VirtualLapic,
    pub(super) irr: [u64; 4],
    pub(super) apic_base: u64,
    pub(super) mtrrs: VtxShadowMtrrs,
    pub(super) legacy: VtxLegacyPcPorts,
    pub(super) ps2: Ps2Controller,
    pub(super) uart_ier: u8,
    pub(super) uart_lcr: u8,
    pub(super) uart_mcr: u8,
    pub(super) uart_scr: u8,
    pub(super) debug_log: Vec<u8>,
    pub(super) bochs_fb_gpa: u64,
    pub(super) fb_frames: Vec<u64>,
    pub(super) utc: RtcUtc,
}

impl VtxOvmfDevices {
    #[inline]
    pub(super) fn set_irr(&mut self, vec: u8) {
        self.irr[(vec >> 6) as usize] |= 1u64 << (vec & 63);
    }

    pub(super) fn apply_pci_irq_update(&mut self, gsi: u8, upd: NvmeIrqUpdate) {
        if let Some(deliv) = self.ioapic.set_irq(gsi, upd.ioapic_level) {
            self.set_irr(deliv.vector);
        }
        if let Some(msi) = upd.msi {
            self.set_irr(msi.vector);
        }
    }

    pub(super) fn apply_e1000_irq(&mut self) {
        let level = self.pci.recompute_e1000_irq(self.e1000.irq_asserted());
        if let Some(deliv) = self.ioapic.set_irq(VIRTUAL_E1000_GSI, level) {
            self.set_irr(deliv.vector);
        }
    }

    pub(super) fn sync_pci_device_bars(&mut self, vcpu: &mut VtxVcpu) {
        let new_fb = self.pci.bochs_fb_bar();
        let ecam_hit = self
            .pci
            .pciexbar()
            .is_some_and(|(eb, es)| new_fb < eb + es && new_fb + BOCHS_FB_SIZE > eb);
        if !ecam_hit
            && new_fb != self.bochs_fb_gpa
            && new_fb != 0
            && new_fb.is_multiple_of(PAGE_2M)
            && self.fb_frames.len() == VTX_OVMF_FB_CHUNKS
        {
            let mut ok = true;
            for idx in 0..VTX_OVMF_FB_CHUNKS {
                let old_gpa = self.bochs_fb_gpa + (idx as u64) * PAGE_2M;
                let _ = vcpu.ept.unmap_2m(old_gpa);
            }
            for (idx, &hpa) in self.fb_frames.iter().enumerate() {
                if vcpu
                    .ept
                    .map_span(EptSpan {
                        guest_gpa: new_fb + (idx as u64) * PAGE_2M,
                        host_hpa: hpa,
                        page_size: EptPageSize::Page2M,
                        page_count: 1,
                        memory_type: EptMemoryType::WriteBack,
                        permissions: EptPermissions::RWX,
                        ignore_pat: false,
                    })
                    .is_err()
                {
                    ok = false;
                }
            }
            if ok {
                self.bochs_fb_gpa = new_fb;
                let _ = vcpu.invalidate_ept();
            }
        }
        let bm = self.pci.e1000_bus_master();
        let mut mem_bridge = VtxVcpuNvmeMem {
            vcpu,
            allow_cow: false,
        };
        self.e1000.set_bus_master(bm, &mut mem_bridge, |_| {});
        self.apply_e1000_irq();
    }

    pub(super) fn push_debug_byte(&mut self, b: u8) {
        if self.debug_log.len() >= 16_384 {
            let drain = self.debug_log.len() - 8_192;
            self.debug_log.drain(..drain);
        }
        self.debug_log.push(b);
    }

    pub(super) fn pio_read(&mut self, port: u16, width: u8, now_ns: u64) -> u32 {
        let e1000_io = self.pci.e1000_io_bar();
        if e1000_io != 0
            && (e1000_io..e1000_io.saturating_add(VIRTUAL_E1000_IO_SIZE)).contains(&port)
        {
            let off = port - e1000_io;
            let shift = ((off & 3) * 8) as u32;
            let v = self.e1000.io_read32(off) >> shift;
            self.apply_e1000_irq();
            return v;
        }
        let pm = self.pci.pmbase();
        match port {
            0x03F8 => 0,
            0x03F9 => u32::from(self.uart_ier),
            0x03FA => 0x01, // no interrupt pending
            0x03FB => u32::from(self.uart_lcr),
            0x03FC => u32::from(self.uart_mcr),
            0x03FD => 0x60, // THRE | TEMT
            0x03FE => 0xB0, // DCD | DSR | CTS
            0x03FF => u32::from(self.uart_scr),
            p if p == VTX_OVMF_DEBUGCON_PORT => 0xE9,
            0x0060 => u32::from(self.ps2.read_data()),
            0x0064 => u32::from(self.ps2.read_status()),
            0x0071 => u32::from(self.cmos.answer(Some(self.utc))),
            0x0CF8 => self.pci.read_cf8(),
            0x0CFC..=0x0CFF => self.pci.read_cfc(port - 0x0CFC, width),
            p if p == VBE_DISPI_DATA_PORT => u32::from(self.vbe.read_data()),
            p if p == FW_CFG_DATA_PORT => u32::from(self.fw_cfg.read_data_byte()),
            p if p == FW_CFG_DMA_HI_PORT || p == FW_CFG_DMA_LO_PORT => {
                self.fw_cfg.read_dma_sig(port)
            }
            p if (pm..pm.saturating_add(0x40)).contains(&p) => {
                self.acpi_pm.read_offset(p - pm, now_ns)
            }
            0x0020..=0x0021
            | 0x0040..=0x0043
            | 0x0061..=0x0063
            | 0x0092
            | 0x00A0..=0x00A1
            | 0x03B0..=0x03DF => u32::from(self.legacy.read_port(port, now_ns)),
            p if p == ACPI_RESET_PORT => u32::from(self.legacy.read_port(p, now_ns)),
            _ => 0xFFFF_FFFF,
        }
    }

    pub(super) fn pio_write(&mut self, port: u16, width: u8, val: u32, vcpu: &mut VtxVcpu) {
        let e1000_io = self.pci.e1000_io_bar();
        if e1000_io != 0
            && (e1000_io..e1000_io.saturating_add(VIRTUAL_E1000_IO_SIZE)).contains(&port)
        {
            let mut mem_bridge = VtxVcpuNvmeMem {
                vcpu,
                allow_cow: false,
            };
            self.e1000
                .io_write32(port - e1000_io, val, &mut mem_bridge, |_| {});
            self.apply_e1000_irq();
            return;
        }
        let pm = self.pci.pmbase();
        match port {
            0x03F8 => {
                if (self.uart_lcr & 0x80) == 0 {
                    self.push_debug_byte(val as u8);
                }
            }
            0x03F9 => {
                if (self.uart_lcr & 0x80) == 0 {
                    self.uart_ier = val as u8;
                }
            }
            0x03FB => self.uart_lcr = val as u8,
            0x03FC => self.uart_mcr = val as u8,
            0x03FF => self.uart_scr = val as u8,
            p if p == VTX_OVMF_DEBUGCON_PORT => self.push_debug_byte(val as u8),
            0x0060 => {
                self.ps2.write_data(val as u8);
                if let Some(gsi) = self.ps2.take_pending_irq()
                    && let Some(deliv) = self.ioapic.pulse_irq(gsi)
                {
                    self.set_irr(deliv.vector);
                }
            }
            0x0064 => {
                self.ps2.write_cmd(val as u8);
                if let Some(gsi) = self.ps2.take_pending_irq()
                    && let Some(deliv) = self.ioapic.pulse_irq(gsi)
                {
                    self.set_irr(deliv.vector);
                }
            }
            0x0070 => self.cmos.write_index(val as u8),
            0x0071 => self.cmos.write_data(val as u8),
            0x0CF8 => self.pci.write_cf8(val),
            0x0CFC..=0x0CFF => {
                self.pci.write_cfc(port - 0x0CFC, width, val);
                self.sync_pci_device_bars(vcpu);
            }
            p if p == VBE_DISPI_INDEX_PORT => self.vbe.write_index(val as u16),
            p if p == VBE_DISPI_DATA_PORT => self.vbe.write_data(val as u16),
            p if p == FW_CFG_SEL_PORT => self.fw_cfg.write_selector(val as u16),
            p if p == FW_CFG_DMA_HI_PORT => self.fw_cfg.write_dma_hi(val),
            p if p == FW_CFG_DMA_LO_PORT => {
                self.fw_cfg.execute_dma(
                    val,
                    |gpa, dst| vcpu.read_guest_gpa_slice(gpa, dst),
                    |gpa, src| vcpu.write_guest_gpa_slice(gpa, src),
                );
            }
            p if (pm..pm.saturating_add(0x40)).contains(&p) => {
                self.acpi_pm.write_offset(p - pm, val);
            }
            0x0020..=0x0021
            | 0x0040..=0x0043
            | 0x0061..=0x0063
            | 0x0092
            | 0x00A0..=0x00A1
            | 0x03B0..=0x03DF => self.legacy.write_port(port, val as u8),
            p if p == ACPI_RESET_PORT => self.legacy.write_port(p, val as u8),
            _ => {}
        }
    }
}

struct VtxOvmfMmioBus<'a> {
    vcpu: &'a mut VtxVcpu,
    dev: &'a mut VtxOvmfDevices,
    cr0: u64,
    cr3: u64,
    cr4: u64,
    efer: u64,
    now_ns: u64,
    now_tsc: u64,
    pci_bar_changed: bool,
}

impl UefiMmioBus for VtxOvmfMmioBus<'_> {
    fn mmio(&mut self, op: UefiMmioOp) -> Option<u64> {
        let nvme_bar = self.dev.pci.nvme_bar();
        let xhci_bar = self.dev.pci.xhci_bar();
        let e1000_bar = self.dev.pci.e1000_bar();
        let bochs_mmio_bar = self.dev.pci.bochs_mmio_bar();
        let (ecam_base, ecam_size) = self
            .dev
            .pci
            .pciexbar()
            .unwrap_or((ACPI_ECAM_BASE, ACPI_ECAM_SIZE));

        match op {
            UefiMmioOp::Read64(addr) => {
                if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
                    Some(
                        self.dev
                            .hpet
                            .read64((addr - HPET_MMIO_BASE) & !7, self.now_ns),
                    )
                } else if nvme_bar != 0
                    && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - nvme_bar) & !3;
                    let lo = u64::from(self.dev.nvme.read32(off));
                    let hi = u64::from(self.dev.nvme.read32(off + 4));
                    Some((hi << 32) | lo)
                } else if xhci_bar != 0
                    && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - xhci_bar) & !3;
                    let lo = u64::from(self.dev.xhci.read32(off, self.now_ns));
                    let hi = u64::from(self.dev.xhci.read32(off + 4, self.now_ns));
                    Some((hi << 32) | lo)
                } else if e1000_bar != 0
                    && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - e1000_bar) & !3;
                    let lo = u64::from(self.dev.e1000.read32(off));
                    let hi = u64::from(self.dev.e1000.read32(off + 4));
                    self.dev.apply_e1000_irq();
                    Some((hi << 32) | lo)
                } else if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                    let lo = u64::from(self.dev.pci.read_ecam(addr - ecam_base, 4));
                    let hi = u64::from(self.dev.pci.read_ecam(addr + 4 - ecam_base, 4));
                    Some((hi << 32) | lo)
                } else {
                    Some(0)
                }
            }
            UefiMmioOp::Write64(addr, val64) => {
                if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
                    self.dev
                        .hpet
                        .write64((addr - HPET_MMIO_BASE) & !7, val64, self.now_ns);
                } else if nvme_bar != 0
                    && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - nvme_bar) & !3;
                    let [u0, u1] = {
                        let mut mem_bridge = VtxVcpuNvmeMem {
                            vcpu: self.vcpu,
                            allow_cow: false,
                        };
                        self.dev.pci.nvme_mmio_write64(
                            &mut self.dev.nvme,
                            off,
                            val64,
                            &mut mem_bridge,
                            &mut self.dev.disk,
                        )
                    };
                    self.dev.apply_pci_irq_update(11, u0);
                    self.dev.apply_pci_irq_update(11, u1);
                } else if xhci_bar != 0
                    && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - xhci_bar) & !7;
                    let upd = {
                        let mut mem_bridge = VtxVcpuNvmeMem {
                            vcpu: self.vcpu,
                            allow_cow: false,
                        };
                        self.dev.pci.xhci_mmio_write64(
                            &mut self.dev.xhci,
                            off,
                            val64,
                            &mut mem_bridge,
                        )
                    };
                    self.dev.apply_pci_irq_update(10, upd);
                } else if e1000_bar != 0
                    && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - e1000_bar) & !3;
                    let mut mem_bridge = VtxVcpuNvmeMem {
                        vcpu: self.vcpu,
                        allow_cow: false,
                    };
                    self.dev
                        .e1000
                        .write32(off, val64 as u32, &mut mem_bridge, |_| {});
                    self.dev
                        .e1000
                        .write32(off + 4, (val64 >> 32) as u32, &mut mem_bridge, |_| {});
                    self.dev.apply_e1000_irq();
                } else if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                    let eoff = addr - ecam_base;
                    self.dev.pci.write_ecam(eoff, 4, val64 as u32);
                    self.dev.pci.write_ecam(eoff + 4, 4, (val64 >> 32) as u32);
                    self.pci_bar_changed = true;
                }
                Some(0)
            }
            UefiMmioOp::Read(addr, width) => {
                let w_bytes = match width {
                    AccessWidth::Byte => 1,
                    AccessWidth::Word => 2,
                    AccessWidth::Dword => 4,
                };
                let v32 = if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                    self.dev.pci.read_ecam(addr - ecam_base, w_bytes)
                } else if nvme_bar != 0
                    && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - nvme_bar) & !3;
                    let shift = ((addr & 3) * 8) as u32;
                    self.dev.nvme.read32(off) >> shift
                } else if xhci_bar != 0
                    && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - xhci_bar) & !3;
                    let shift = ((addr & 3) * 8) as u32;
                    self.dev.xhci.read32(off, self.now_ns) >> shift
                } else if e1000_bar != 0
                    && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - e1000_bar) & !3;
                    let shift = ((addr & 3) * 8) as u32;
                    let v = self.dev.e1000.read32(off) >> shift;
                    self.dev.apply_e1000_irq();
                    v
                } else if bochs_mmio_bar != 0
                    && (bochs_mmio_bar..bochs_mmio_bar + BOCHS_MMIO_SIZE).contains(&addr)
                {
                    let off = addr - bochs_mmio_bar;
                    if (0x0500..0x0520).contains(&off) {
                        let reg = ((off - 0x0500) / 2) as u16;
                        self.dev.vbe.write_index(reg);
                        u32::from(self.dev.vbe.read_data())
                    } else {
                        0
                    }
                } else if (IOAPIC_MMIO_BASE..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE).contains(&addr) {
                    self.dev.ioapic.read32(addr - IOAPIC_MMIO_BASE)
                } else if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
                    let off = addr - HPET_MMIO_BASE;
                    let val64 = self.dev.hpet.read64(off & !7, self.now_ns);
                    if (off & 4) != 0 {
                        (val64 >> 32) as u32
                    } else {
                        val64 as u32
                    }
                } else if (VTX_LAPIC_MMIO_BASE..VTX_LAPIC_MMIO_BASE + 0x1000).contains(&addr) {
                    let off = (addr - VTX_LAPIC_MMIO_BASE) as u32;
                    self.dev.lapic.read32(off, self.now_tsc, &self.dev.irr)
                } else if (0x000A_0000..0x000C_0000).contains(&addr) {
                    0
                } else {
                    0xFFFF_FFFF
                };
                Some(u64::from(v32))
            }
            UefiMmioOp::Write(addr, width, val) => {
                let w_bytes = match width {
                    AccessWidth::Byte => 1,
                    AccessWidth::Word => 2,
                    AccessWidth::Dword => 4,
                };
                if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                    self.dev.pci.write_ecam(addr - ecam_base, w_bytes, val);
                    self.pci_bar_changed = true;
                } else if nvme_bar != 0
                    && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - nvme_bar) & !3;
                    let upd = {
                        let mut mem_bridge = VtxVcpuNvmeMem {
                            vcpu: self.vcpu,
                            allow_cow: false,
                        };
                        self.dev.pci.nvme_mmio_write32(
                            &mut self.dev.nvme,
                            off,
                            val,
                            &mut mem_bridge,
                            &mut self.dev.disk,
                        )
                    };
                    self.dev.apply_pci_irq_update(11, upd);
                } else if xhci_bar != 0
                    && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - xhci_bar) & !3;
                    let upd = {
                        let mut mem_bridge = VtxVcpuNvmeMem {
                            vcpu: self.vcpu,
                            allow_cow: false,
                        };
                        self.dev.pci.xhci_mmio_write32(
                            &mut self.dev.xhci,
                            off,
                            val,
                            &mut mem_bridge,
                        )
                    };
                    self.dev.apply_pci_irq_update(10, upd);
                } else if e1000_bar != 0
                    && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - e1000_bar) & !3;
                    let shift = ((addr & 3) * 8) as u32;
                    let wval = match width {
                        AccessWidth::Dword => val,
                        AccessWidth::Byte | AccessWidth::Word => {
                            let mask = if width == AccessWidth::Byte {
                                0xFFu32 << shift
                            } else {
                                0xFFFFu32 << shift
                            };
                            (self.dev.e1000.read32(off) & !mask) | ((val << shift) & mask)
                        }
                    };
                    let mut mem_bridge = VtxVcpuNvmeMem {
                        vcpu: self.vcpu,
                        allow_cow: false,
                    };
                    self.dev.e1000.write32(off, wval, &mut mem_bridge, |_| {});
                    self.dev.apply_e1000_irq();
                } else if bochs_mmio_bar != 0
                    && (bochs_mmio_bar..bochs_mmio_bar + BOCHS_MMIO_SIZE).contains(&addr)
                {
                    let off = addr - bochs_mmio_bar;
                    if (0x0500..0x0520).contains(&off) {
                        let reg = ((off - 0x0500) / 2) as u16;
                        self.dev.vbe.write_index(reg);
                        self.dev.vbe.write_data(val as u16);
                    }
                } else if (IOAPIC_MMIO_BASE..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE).contains(&addr) {
                    if let Some(deliv) = self.dev.ioapic.write32(addr - IOAPIC_MMIO_BASE, val) {
                        self.dev.set_irr(deliv.vector);
                    }
                } else if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
                    self.dev
                        .hpet
                        .write32(addr - HPET_MMIO_BASE, val, self.now_ns);
                } else if (VTX_LAPIC_MMIO_BASE..VTX_LAPIC_MMIO_BASE + 0x1000).contains(&addr) {
                    let off = (addr - VTX_LAPIC_MMIO_BASE) as u32;
                    if off == 0xB0
                        && let Some(vec) = self.dev.lapic.highest_isr()
                        && let Some(deliv) = self.dev.ioapic.eoi(vec)
                    {
                        self.dev.set_irr(deliv.vector);
                    }
                    let act = self.dev.lapic.write32(off, val, self.now_tsc);
                    if let IcrAction::Fixed { dest, vector } = act
                        && self.dev.lapic.matches_dest(dest, 0)
                    {
                        self.dev.set_irr(vector);
                    }
                }
                Some(0)
            }
        }
    }

    fn translate_gva(&self, gva: u64) -> Option<u64> {
        self.vcpu
            .translate_any_mode_gva(self.cr0, self.cr3, self.cr4, self.efer, gva)
    }

    fn read_ram_linear(&mut self, gva: u64, dst: &mut [u8]) -> bool {
        let mut done = 0usize;
        while done < dst.len() {
            let cur = gva.wrapping_add(done as u64);
            let Some(gpa) = self.translate_gva(cur) else {
                return false;
            };
            let rem = (PAGE_4K as usize) - ((cur as usize) & ((PAGE_4K as usize) - 1));
            let take = (dst.len() - done).min(rem);
            if !self
                .vcpu
                .read_guest_gpa_slice(gpa, &mut dst[done..done + take])
            {
                return false;
            }
            done += take;
        }
        true
    }

    fn can_write_ram_linear(&self, gva: u64, len: usize) -> bool {
        let mut done = 0usize;
        while done < len {
            let cur = gva.wrapping_add(done as u64);
            let Some(gpa) = self.translate_gva(cur) else {
                return false;
            };
            if self.vcpu.ept_translate_gpa(gpa).is_none() {
                return false;
            }
            let rem = (PAGE_4K as usize) - ((cur as usize) & ((PAGE_4K as usize) - 1));
            done += (len - done).min(rem);
        }
        true
    }

    fn write_ram_linear(&mut self, gva: u64, src: &[u8]) -> bool {
        if !self.can_write_ram_linear(gva, src.len()) {
            return false;
        }
        let mut done = 0usize;
        while done < src.len() {
            let cur = gva.wrapping_add(done as u64);
            let Some(gpa) = self.translate_gva(cur) else {
                return false;
            };
            let rem = (PAGE_4K as usize) - ((cur as usize) & ((PAGE_4K as usize) - 1));
            let take = (src.len() - done).min(rem);
            if !self
                .vcpu
                .write_guest_gpa_slice(gpa, &src[done..done + take])
            {
                return false;
            }
            done += take;
        }
        true
    }
}

impl VtxVcpu {
    pub(super) fn invalidate_ept(&self) -> Result<(), String> {
        if self.caps.invept_single_context {
            unsafe { invept(InveptKind::SingleContext, self.ept.eptp()) }
                .map_err(|err| format!("INVEPT(single) failed: {err:?}"))?;
        } else if self.caps.invept_all_context {
            unsafe { invept(InveptKind::AllContext, 0) }
                .map_err(|err| format!("INVEPT(all) failed: {err:?}"))?;
        }
        Ok(())
    }

    pub(super) fn read_guest_gpa_u32(&self, gpa: u64) -> Option<u32> {
        let mut b = [0u8; 4];
        self.read_guest_gpa_slice(gpa, &mut b)
            .then(|| u32::from_le_bytes(b))
    }

    pub(super) fn translate_any_mode_gva(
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

    pub(super) fn fetch_any_mode_insn(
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

    pub(super) fn gprs_to_array(&self) -> [u64; 16] {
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

    pub(super) fn array_to_gprs(&mut self, a: &[u64; 16]) {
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

    fn run_platform_stage_loop(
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

pub(super) fn read_ovmf_firmware_from_esp() -> Option<Vec<u8>> {
    crate::fat32::read_file("/esp/EFI/cranos/OVMF.fd", 8 << 20)
        .or_else(|_| crate::fat32::read_file("/EFI/cranos/OVMF.fd", 8 << 20))
        .ok()
        .filter(|b| b.len() >= 0x20000 && b.len().is_multiple_of(4096))
}

fn run_real_ovmf_stage_b(caps: VmxCapabilities, utc: RtcUtc) -> RealOvmfOutcome {
    let Some(fw_bytes) = read_ovmf_firmware_from_esp() else {
        return RealOvmfOutcome::absent();
    };
    let fw_len = fw_bytes.len();
    let fw_aligned = (fw_len as u64).div_ceil(PAGE_2M) * PAGE_2M;
    let fw_chunks = (fw_aligned / PAGE_2M) as usize;
    let flash_gpa = 0x1_0000_0000u64 - fw_aligned;
    let fw_start_off = (fw_aligned as usize) - fw_len;
    let total_chunks = VTX_OVMF_RAM_CHUNKS + VTX_OVMF_FB_CHUNKS + fw_chunks;

    let mut out = RealOvmfOutcome {
        present: true,
        bootx64_executed: false,
        fw_bytes: fw_len,
        exits: 0,
        boot_us: 0,
        nvme_reads: 0,
        vbe_enabled: false,
        vbe_width: 0,
        vbe_height: 0,
        efi_revision: 0,
        efi_signature_ok: false,
        debugcon_marker_seen: false,
        debugcon_tail: String::new(),
        arena_bytes_after: 0,
        error: None,
    };

    let run_res: Result<(), String> = (|| {
        let frames = SparseVmFramesGuard::acquire(total_chunks)?;
        let fb_start = VTX_OVMF_RAM_CHUNKS;
        let fw_start = fb_start + VTX_OVMF_FB_CHUNKS;

        // Copy unmodified EDK2 OVMF firmware right-aligned to 4 GiB reset boundary.
        let mut copied = 0usize;
        while copied < fw_len {
            let off_in_window = fw_start_off + copied;
            let chunk_i = off_in_window / (PAGE_2M as usize);
            let off_in_chunk = off_in_window % (PAGE_2M as usize);
            let take = (fw_len - copied).min((PAGE_2M as usize) - off_in_chunk);
            let hpa = frames.frames[fw_start + chunk_i]
                .ok_or_else(|| format!("missing OVMF flash chunk {chunk_i}"))?;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    fw_bytes.as_ptr().add(copied),
                    (hpa as *mut u8).add(off_in_chunk),
                    take,
                );
            }
            copied += take;
        }

        // Build EPT: 256 MiB RAM + 16 MiB Bochs LFB + 4 MiB RWX OVMF Flash.
        let mut ranges = Vec::with_capacity(total_chunks);
        for idx in 0..VTX_OVMF_RAM_CHUNKS {
            let hpa = frames.frames[idx].ok_or_else(|| format!("missing OVMF RAM chunk {idx}"))?;
            ranges.push(EptRangeRequest {
                guest_gpa: (idx as u64) * PAGE_2M,
                host_hpa: hpa,
                size: PAGE_2M,
                memory_type: EptMemoryType::WriteBack,
                permissions: EptPermissions::RWX,
                ignore_pat: false,
            });
        }
        let mut fb_frames = Vec::with_capacity(VTX_OVMF_FB_CHUNKS);
        for i in 0..VTX_OVMF_FB_CHUNKS {
            let hpa =
                frames.frames[fb_start + i].ok_or_else(|| format!("missing OVMF FB chunk {i}"))?;
            fb_frames.push(hpa);
            ranges.push(EptRangeRequest {
                guest_gpa: BOCHS_FB_GPA + (i as u64) * PAGE_2M,
                host_hpa: hpa,
                size: PAGE_2M,
                memory_type: EptMemoryType::WriteBack,
                permissions: EptPermissions::RWX,
                ignore_pat: false,
            });
        }
        for i in 0..fw_chunks {
            let hpa = frames.frames[fw_start + i]
                .ok_or_else(|| format!("missing OVMF flash chunk {i}"))?;
            ranges.push(EptRangeRequest {
                guest_gpa: flash_gpa + (i as u64) * PAGE_2M,
                host_hpa: hpa,
                size: PAGE_2M,
                memory_type: EptMemoryType::WriteBack,
                permissions: EptPermissions::RWX,
                ignore_pat: false,
            });
        }
        let plan = EptPlan::from_ranges(&ranges, caps.ept_2m_pages, caps.ept_execute_only)
            .map_err(|err| format!("OVMF EPT plan failed: {err:?}"))?;
        let ept = EptTable::from_plan(&caps, &plan)?;

        let ram_layout = GuestRamLayout::new(VTX_OVMF_RAM_BYTES);
        let acpi_cfg = GuestAcpiConfig::new(1, ram_layout);
        let start_ns = cpu::now_nanos();
        let tsc_hz = cpu::tsc_hz().max(1_000_000_000);
        let disk = VtxUefiBootDisk::build();
        let nvme = VirtualNvme::new_namespace_specs(alloc::vec![disk.namespace_spec()]);
        let mut dev = VtxOvmfDevices {
            pci: VirtualPciBus::new(),
            vbe: BochsVbe::new(),
            nvme,
            disk,
            xhci: VirtualXhci::new(),
            e1000: VirtualE1000::new(true),
            ioapic: VirtualIoapic::new(0),
            hpet: VirtualHpet::new(start_ns),
            acpi_pm: AcpiPm::new(start_ns),
            cmos: VirtualCmos::new(ram_layout, 1),
            fw_cfg: FwCfg::new(&acpi_cfg),
            lapic: VirtualLapic::for_pc_firmware(0, tsc_hz),
            irr: [0u64; 4],
            apic_base: VTX_LAPIC_MMIO_BASE | APIC_BASE_EN | (1 << 8),
            mtrrs: VtxShadowMtrrs::new(),
            legacy: VtxLegacyPcPorts::default(),
            ps2: Ps2Controller::new(),
            uart_ier: 0,
            uart_lcr: 0,
            uart_mcr: 0,
            uart_scr: 0,
            debug_log: Vec::with_capacity(4096),
            bochs_fb_gpa: BOCHS_FB_GPA,
            fb_frames,
            utc,
        };

        let vmx_root = VmxRootGuard::enter(caps)?;
        let reset_guest = uefi_reset_vector_guest_state(&caps)
            .map_err(|err| format!("OVMF reset VMCS failed: {err:?}"))?;
        let mut vcpu = VtxVcpu::new_configured_inner(
            caps,
            ept,
            GuestRamBacking::ExternalBorrowed,
            reset_guest,
            VtxGuestRegs::default(),
            VtxIrqInjector::new(),
            Some(&vmx_root),
        )?;
        // Shadow CR0.CD|CR0.NW so OVMF MtrrLib toggles stay fast without disabling host caches,
        // and disable PAUSE exiting so single-vCPU firmware spin/delay loops run natively!
        unsafe {
            let _ = vmwrite(VmcsField::Cr0GuestHostMask, (1u64 << 30) | (1u64 << 29));
            let _ = vmwrite(VmcsField::Cr0ReadShadow, 0);
            if let Ok(proc_ctls) = vmread(VmcsField::ProcBasedVmExecControls) {
                let _ = vmwrite(
                    VmcsField::ProcBasedVmExecControls,
                    proc_ctls & !u64::from(PROC_PAUSE_EXITING),
                );
            }
        }

        let irq_guard = IrqDisableGuard::acquire();
        let mut exits = 0u32;
        let mut intr_exits = 0u32;
        let mut io_exits = 0u32;
        let mut mmio_exits = 0u32;
        let mut cpuid_exits = 0u32;
        let mut msr_exits = 0u32;
        let mut hlt_exits = 0u32;
        let mut last_io_port = 0u16;
        let mut last_mmio_gpa = 0u64;
        let mut virt_time_bias_ns = 0u64;
        let mut virt_tsc_bias = 0u64;
        let wall_t0 = cpu::now_nanos();
        let host_ucode_rev = idt::safe_rdmsr_local(0x8B).unwrap_or(0);
        let mut loop_err: Option<String> = None;

        while exits < VTX_OVMF_MAX_EXITS {
            let wall_now = cpu::now_nanos();
            if wall_now.saturating_sub(wall_t0) >= VTX_OVMF_WALL_TIMEOUT_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                loop_err = Some(format!(
                    "OVMF exceeded {} ms wall timeout exits={exits} rip={rip:#x} io={io_exits}(last={last_io_port:#x}) mmio={mmio_exits}(last={last_mmio_gpa:#x}) cpuid={cpuid_exits} msr={msr_exits} hlt={hlt_exits} nvme_r={}",
                    VTX_OVMF_WALL_TIMEOUT_NS / 1_000_000,
                    dev.disk.reads()
                ));
                break;
            }
            let now_ns = wall_now.saturating_add(virt_time_bias_ns);
            let now_tsc = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_add(virt_tsc_bias);

            if let Some(vec) = dev.lapic.poll_timer(now_tsc) {
                dev.set_irr(vec);
            }
            for gsi in dev.hpet.poll_irqs(now_ns).into_iter().flatten() {
                if let Some(deliv) = dev.ioapic.pulse_irq(gsi) {
                    dev.set_irr(deliv.vector);
                }
            }

            // Deliver next eligible pending IRQ or arm Interrupt-Window exiting.
            let entry_info = unsafe { vmread(VmcsField::VmEntryIntrInfo) }.unwrap_or(0) as u32;
            if (entry_info & (1 << 31)) == 0 {
                if let Some(vec) = dev.lapic.select_deliverable(&dev.irr) {
                    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                    let intr_state = unsafe { vmread(VmcsField::GuestInterruptibilityState) }
                        .unwrap_or(0) as u32;
                    if (rflags & RFLAGS_IF_BIT) != 0
                        && (intr_state & (INTR_BLOCK_STI | INTR_BLOCK_MOV_SS)) == 0
                        && let Ok(intr_info) = VmEntryIntrInfo::external_irq(vec)
                    {
                        dev.irr[(vec >> 6) as usize] &= !(1u64 << (vec & 63));
                        dev.lapic.mark_in_service(vec);
                        let enc = intr_info.encode();
                        let _ = unsafe { vmwrite(VmcsField::VmEntryIntrInfo, u64::from(enc)) };
                        vcpu.set_window_exiting_bits(0)?;
                    } else {
                        vcpu.set_window_exiting_bits(PROC_INTERRUPT_WINDOW_EXITING)?;
                    }
                } else {
                    vcpu.set_window_exiting_bits(0)?;
                }
            }

            vcpu.sync_ia32e_entry_control();
            let status = unsafe {
                vtx_enter_guest(
                    &mut vcpu.regs as *mut VtxGuestRegs,
                    u64::from(vcpu.launched),
                )
            };
            if status != 0 {
                let vm_err = if status == 2 {
                    unsafe { vmread(VmcsField::VmInstructionError) }.ok()
                } else {
                    None
                };
                return Err(format!(
                    "OVMF VMLAUNCH/VMRESUME failed status={status} vm_err={vm_err:?} exits={exits}"
                ));
            }
            vcpu.launched = true;
            vcpu.requeue_idt_vectoring_if_aborted();

            let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }
                .map_err(|err| format!("OVMF VMREAD(VmExitReason) failed: {err:?}"))?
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
                    "OVMF VM-entry failure reason={:?} code={} qual={qual:#x} rip={guest_rip:#x} cr0={cr0:#x} efer={efer:#x} cs_ar={cs_ar:#x}",
                    decoded.reason, decoded.basic_code
                ));
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if intr_exits >= VTX_OVMF_MAX_EXITS.saturating_mul(8) {
                    return Err(format!("OVMF excessive host interrupts ({intr_exits})"));
                }
                continue;
            }

            exits += 1;
            let mut advance_rip = true;
            let mut custom_next_rip: Option<u64> = None;

            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
                    vcpu.set_window_exiting_bits(0)?;
                    advance_rip = false;
                }
                VmxExitReason::Invd
                | VmxExitReason::Pause
                | VmxExitReason::Mwait
                | VmxExitReason::Monitor => {}
                VmxExitReason::Cpuid => {
                    cpuid_exits += 1;
                    let leaf = vcpu.regs.rax as u32;
                    let sub = vcpu.regs.rcx as u32;
                    let (mut a, mut b, mut c, mut d) = ring0::cpuid_read(leaf, sub);
                    match leaf {
                        0x0000_0001 => {
                            // Single-vCPU UP topology; mask MONITOR(3), VMX(5), PDCM(15),
                            // PCID(17), XSAVE(26), OSXSAVE(27) so OVMF never needs XSETBV.
                            b &= 0x0000_FFFF;
                            c = (c | (1 << 31))
                                & !((1 << 3)
                                    | (1 << 5)
                                    | (1 << 15)
                                    | (1 << 17)
                                    | (1 << 26)
                                    | (1 << 27));
                            d = (d | (1 << 9) | (1 << 12) | (1 << 16)) & !(1 << 28);
                        }
                        0x0000_0004 => {
                            a &= 0x0000_3FFF;
                        }
                        0x0000_000B | 0x0000_001F => {
                            b = if sub == 0 { 1 } else { 0 };
                            d = 0;
                        }
                        0x8000_0001 => {
                            c &= !((1 << 1) | (1 << 2) | (1 << 22));
                        }
                        0x8000_0007 => {
                            d |= 1 << 8;
                        }
                        0x8000_0008 => {
                            a = (a & !0xFF) | 39; // 39-bit physical width matching 4-level EPT
                            c = 0;
                        }
                        _ => {}
                    }
                    vcpu.regs.rax = u64::from(a);
                    vcpu.regs.rbx = u64::from(b);
                    vcpu.regs.rcx = u64::from(c);
                    vcpu.regs.rdx = u64::from(d);
                }
                VmxExitReason::Rdmsr => {
                    msr_exits += 1;
                    let msr = vcpu.regs.rcx as u32;
                    let val = match msr {
                        MSR_IA32_TSC => now_tsc,
                        MSR_IA32_EFER => unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0),
                        MSR_IA32_PAT => {
                            unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(DEFAULT_GUEST_PAT)
                        }
                        MSR_IA32_APIC_BASE => dev.apic_base,
                        X2APIC_MSR_BASE..=X2APIC_MSR_END => dev
                            .lapic
                            .x2apic_read_msr(msr, now_tsc, &dev.irr)
                            .unwrap_or(0),
                        0x008B => host_ucode_rev,
                        MSR_IA32_MISC_ENABLE => 0x0000_0001,
                        _ => dev.mtrrs.read(msr).unwrap_or(0),
                    };
                    vcpu.regs.rax = val & 0xFFFF_FFFF;
                    vcpu.regs.rdx = val >> 32;
                }
                VmxExitReason::Wrmsr => {
                    msr_exits += 1;
                    let msr = vcpu.regs.rcx as u32;
                    let val = (vcpu.regs.rax & 0xFFFF_FFFF) | ((vcpu.regs.rdx & 0xFFFF_FFFF) << 32);
                    match msr {
                        MSR_IA32_EFER => {
                            let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                            let eff = if (cr0 & CR0_PG) != 0 && (val & EFER_LME) != 0 {
                                val | EFER_LMA
                            } else {
                                val & !EFER_LMA
                            };
                            let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, eff) };
                        }
                        MSR_IA32_PAT => {
                            let _ = unsafe { vmwrite(VmcsField::GuestIa32Pat, val) };
                        }
                        MSR_IA32_APIC_BASE => {
                            dev.apic_base =
                                (val & !0xFFF) | (val & (APIC_BASE_EN | APIC_BASE_EXTD | (1 << 8)));
                            dev.lapic.set_x2apic((val & APIC_BASE_EXTD) != 0);
                        }
                        X2APIC_MSR_BASE..=X2APIC_MSR_END => {
                            if msr == 0x80B
                                && let Some(vec) = dev.lapic.highest_isr()
                                && let Some(deliv) = dev.ioapic.eoi(vec)
                            {
                                dev.set_irr(deliv.vector);
                            }
                            if let Some(IcrAction::Fixed { dest, vector }) =
                                dev.lapic.x2apic_write_msr(msr, val, now_tsc)
                                && dev.lapic.matches_dest(dest, 0)
                            {
                                dev.set_irr(vector);
                            }
                        }
                        _ => {
                            let _ = dev.mtrrs.write(msr, val);
                        }
                    }
                }
                VmxExitReason::CrAccess => {
                    let cr_num = (qual & 0xF) as u8;
                    let access_type = ((qual >> 4) & 0x3) as u8;
                    let gpr = ((qual >> 8) & 0xF) as u8;
                    match (cr_num, access_type) {
                        (0, 0) => {
                            let raw_val = vcpu.uefi_read_gpr_by_index(gpr);
                            let shadow = raw_val & ((1u64 << 30) | (1u64 << 29));
                            let hw_cr0 =
                                (raw_val & !((1u64 << 30) | (1u64 << 29))) & caps.cr0_fixed1;
                            unsafe {
                                let _ = vmwrite(VmcsField::GuestCr0, hw_cr0);
                                let _ = vmwrite(VmcsField::Cr0ReadShadow, shadow);
                            }
                            let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                            if (efer & EFER_LME) != 0 {
                                let eff = if (hw_cr0 & CR0_PG) != 0 {
                                    efer | EFER_LMA
                                } else {
                                    efer & !EFER_LMA
                                };
                                let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, eff) };
                            }
                        }
                        (0, 1) => {
                            let cur = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                            let sh = unsafe { vmread(VmcsField::Cr0ReadShadow) }.unwrap_or(0);
                            vcpu.uefi_write_gpr_by_index(
                                gpr,
                                (cur & !((1u64 << 30) | (1u64 << 29))) | sh,
                            );
                        }
                        (0, 2) => {
                            // CLTS: clear CR0.TS (bit 3)
                            let cur = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                            let _ = unsafe { vmwrite(VmcsField::GuestCr0, cur & !(1 << 3)) };
                        }
                        (0, 3) => {
                            // LMSW: low 4 bits of CR0 (cannot clear PE)
                            let src = (qual >> 16) & 0xFFFF;
                            let cur = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                            let next = (cur & !0xE) | (src & 0xF);
                            let _ = unsafe { vmwrite(VmcsField::GuestCr0, next) };
                        }
                        (4, 0) => {
                            let raw_val = vcpu.uefi_read_gpr_by_index(gpr);
                            let hw_cr4 = (raw_val | CR4_VMXE) & caps.cr4_fixed1;
                            unsafe {
                                let _ = vmwrite(VmcsField::GuestCr4, hw_cr4);
                                let _ = vmwrite(VmcsField::Cr4ReadShadow, raw_val & !CR4_VMXE);
                            }
                        }
                        (4, 1) => {
                            let cur = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
                            vcpu.uefi_write_gpr_by_index(gpr, cur & !CR4_VMXE);
                        }
                        (8, 0) => {
                            let val = vcpu.uefi_read_gpr_by_index(gpr) as u32;
                            let _ = dev.lapic.write32(0x80, (val & 0xF) << 4, now_tsc);
                        }
                        (8, 1) => {
                            let tpr = dev.lapic.read32(0x80, now_tsc, &dev.irr);
                            vcpu.uefi_write_gpr_by_index(gpr, u64::from((tpr >> 4) & 0xF));
                        }
                        _ => {
                            return Err(format!(
                                "OVMF unsupported CR access cr={cr_num} type={access_type} qual={qual:#x} rip={guest_rip:#x}"
                            ));
                        }
                    }
                }
                VmxExitReason::IoInstruction => {
                    io_exits += 1;
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        return Err(format!("OVMF invalid IO qual={qual:#x} rip={guest_rip:#x}"));
                    };
                    last_io_port = io.port;
                    let width: u8 = match io.size {
                        IoAccessSize::Byte1 => 1,
                        IoAccessSize::Word2 => 2,
                        IoAccessSize::Dword4 => 4,
                    };
                    if io.is_string {
                        let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                        let cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                        let cr4 = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
                        let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                        let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                        let instr_info =
                            unsafe { vmread(VmcsField::VmExitInstructionInfo) }.unwrap_or(0) as u32;
                        let addr_mask: u64 = match (instr_info >> 7) & 0x7 {
                            0 => 0xFFFF,
                            1 => 0xFFFF_FFFF,
                            _ => u64::MAX,
                        };
                        let seg_base = if (efer & EFER_LMA) != 0 {
                            0
                        } else if io.direction == IoDirection::In {
                            unsafe { vmread(VmcsField::GuestEsBase) }.unwrap_or(0)
                        } else {
                            let seg_field = match (instr_info >> 15) & 0x7 {
                                0 => VmcsField::GuestEsBase,
                                1 => VmcsField::GuestCsBase,
                                2 => VmcsField::GuestSsBase,
                                4 => VmcsField::GuestFsBase,
                                5 => VmcsField::GuestGsBase,
                                _ => VmcsField::GuestDsBase,
                            };
                            unsafe { vmread(seg_field) }.unwrap_or(0)
                        };
                        let dir_neg = (rflags & (1 << 10)) != 0;
                        let step = u64::from(width);
                        let mut rem = if io.is_rep {
                            vcpu.regs.rcx & addr_mask
                        } else {
                            1
                        };
                        let count = rem.min(4096);
                        for _ in 0..count {
                            if io.direction == IoDirection::In {
                                let val = dev.pio_read(io.port, width, now_ns);
                                let idx = vcpu.regs.rdi & addr_mask;
                                let gva = seg_base.wrapping_add(idx);
                                if let Some(gpa) =
                                    vcpu.translate_any_mode_gva(cr0, cr3, cr4, efer, gva)
                                {
                                    let bytes = &val.to_le_bytes()[..usize::from(width)];
                                    let _ = vcpu.write_guest_gpa_slice(gpa, bytes);
                                }
                                let next_idx = if dir_neg {
                                    idx.wrapping_sub(step)
                                } else {
                                    idx.wrapping_add(step)
                                } & addr_mask;
                                vcpu.regs.rdi = (vcpu.regs.rdi & !addr_mask) | next_idx;
                            } else {
                                let idx = vcpu.regs.rsi & addr_mask;
                                let gva = seg_base.wrapping_add(idx);
                                let mut bytes = [0u8; 4];
                                if let Some(gpa) =
                                    vcpu.translate_any_mode_gva(cr0, cr3, cr4, efer, gva)
                                {
                                    let _ = vcpu.read_guest_gpa_slice(
                                        gpa,
                                        &mut bytes[..usize::from(width)],
                                    );
                                }
                                let val = u32::from_le_bytes(bytes);
                                dev.pio_write(io.port, width, val, &mut vcpu);
                                let next_idx = if dir_neg {
                                    idx.wrapping_sub(step)
                                } else {
                                    idx.wrapping_add(step)
                                } & addr_mask;
                                vcpu.regs.rsi = (vcpu.regs.rsi & !addr_mask) | next_idx;
                            }
                            if io.is_rep {
                                rem = rem.saturating_sub(1);
                                vcpu.regs.rcx = (vcpu.regs.rcx & !addr_mask) | rem;
                            }
                        }
                        if io.is_rep && rem > 0 {
                            advance_rip = false;
                        }
                    } else if io.direction == IoDirection::In {
                        let val = dev.pio_read(io.port, width, now_ns);
                        vcpu.regs.rax = match io.size {
                            IoAccessSize::Byte1 => (vcpu.regs.rax & !0xFF) | u64::from(val & 0xFF),
                            IoAccessSize::Word2 => {
                                (vcpu.regs.rax & !0xFFFF) | u64::from(val & 0xFFFF)
                            }
                            IoAccessSize::Dword4 => u64::from(val),
                        };
                    } else {
                        let val = vcpu.regs.rax as u32;
                        dev.pio_write(io.port, width, val, &mut vcpu);
                    }
                }
                VmxExitReason::EptViolation => {
                    mmio_exits += 1;
                    let info = EptViolationInfo::from_qualification(qual);
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    last_mmio_gpa = gpa;
                    if info.execute {
                        return Err(format!(
                            "OVMF EPT exec fault gpa={gpa:#x} rip={guest_rip:#x} exits={exits}"
                        ));
                    }
                    let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                    let cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                    let cr4 = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
                    let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                    let cs_ar = unsafe { vmread(VmcsField::GuestCsAccessRights) }.unwrap_or(0);
                    let cs_base = unsafe { vmread(VmcsField::GuestCsBase) }.unwrap_or(0);
                    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                    let long_mode = (efer & EFER_LMA) != 0 && (cs_ar & (1 << 13)) != 0;
                    let cs_default_32 = (cs_ar & (1 << 14)) != 0;
                    let code = vcpu
                        .fetch_any_mode_insn(cr0, cr3, cr4, efer, cs_base, guest_rip)
                        .ok_or_else(|| {
                            format!(
                                "OVMF insn fetch failed rip={guest_rip:#x} cs={cs_base:#x} gpa={gpa:#x}"
                            )
                        })?;
                    let mmio_ctx = UefiMmioContext {
                        long_mode,
                        cs_default_32,
                        gpa,
                        is_write: info.write,
                        rflags,
                        cs_base,
                        ds_base: unsafe { vmread(VmcsField::GuestDsBase) }.unwrap_or(0),
                        es_base: unsafe { vmread(VmcsField::GuestEsBase) }.unwrap_or(0),
                        ss_base: unsafe { vmread(VmcsField::GuestSsBase) }.unwrap_or(0),
                        fs_base: unsafe { vmread(VmcsField::GuestFsBase) }.unwrap_or(0),
                        gs_base: unsafe { vmread(VmcsField::GuestGsBase) }.unwrap_or(0),
                    };
                    let mut gprs = vcpu.gprs_to_array();
                    let (ilen_opt, pci_changed) = {
                        let mut bus = VtxOvmfMmioBus {
                            vcpu: &mut vcpu,
                            dev: &mut dev,
                            cr0,
                            cr3,
                            cr4,
                            efer,
                            now_ns,
                            now_tsc,
                            pci_bar_changed: false,
                        };
                        let ilen = emulate_uefi_mmio(&code, &mmio_ctx, &mut gprs, &mut bus);
                        (ilen, bus.pci_bar_changed)
                    };
                    vcpu.array_to_gprs(&gprs);
                    if pci_changed {
                        dev.sync_pci_device_bars(&mut vcpu);
                    }
                    let ilen = ilen_opt.ok_or_else(|| {
                        format!(
                            "OVMF unsupported MMIO insn {:02x} {:02x} {:02x} {:02x} rip={guest_rip:#x} gpa={gpa:#x} (LM={long_mode}, D32={cs_default_32})",
                            code[0], code[1], code[2], code[3]
                        )
                    })?;
                    advance_rip = false;
                    custom_next_rip = Some(guest_rip.wrapping_add(ilen));
                }
                VmxExitReason::Hlt => {
                    hlt_exits += 1;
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
                    // Fast-forward virtual timer clock cleanly when OVMF waits in HLT so
                    // BDS timers & boot countdowns finish in milliseconds!
                    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                    if (rflags & RFLAGS_IF_BIT) == 0
                        && dev.lapic.select_deliverable(&dev.irr).is_none()
                    {
                        return Err(format!(
                            "OVMF halted with IF=0 at rip={guest_rip:#x} exits={exits}"
                        ));
                    }
                    if dev.lapic.select_deliverable(&dev.irr).is_none() {
                        let step_ns = 10_000_000u64; // 10 ms virtual tick
                        virt_time_bias_ns = virt_time_bias_ns.saturating_add(step_ns);
                        let step_tsc =
                            ((u128::from(step_ns) * u128::from(tsc_hz)) / 1_000_000_000) as u64;
                        virt_tsc_bias = virt_tsc_bias.wrapping_add(step_tsc);
                    }
                }
                VmxExitReason::Vmcall => {
                    if vcpu.regs.rax == VTX_OVMF_VMCALL_BOOTX64_OK {
                        out.bootx64_executed = true;
                        out.efi_revision = vcpu.regs.rdi as u32;
                        out.efi_signature_ok = vcpu.regs.rsi == EFI_SYSTEM_TABLE_SIGNATURE;
                        break;
                    }
                    vcpu.regs.rax = 0;
                }
                other => {
                    return Err(format!(
                        "OVMF unexpected VM-exit {other:?} (code={}) qual={qual:#x} rip={guest_rip:#x} exits={exits}",
                        decoded.basic_code
                    ));
                }
            }

            if let Some(next_rip) = custom_next_rip {
                unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                    .map_err(|err| format!("OVMF VMWRITE(GuestRip) failed: {err:?}"))?;
            } else if advance_rip {
                let next_rip = advance_guest_rip(guest_rip, inst_len)
                    .ok_or_else(|| format!("OVMF invalid insn len={inst_len}"))?;
                unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                    .map_err(|err| format!("OVMF VMWRITE(GuestRip) failed: {err:?}"))?;
            }
        }

        out.exits = exits;
        out.boot_us = cpu::now_nanos().saturating_sub(wall_t0) / 1_000;
        out.nvme_reads = dev.disk.reads();
        out.vbe_enabled = (dev.vbe.enable & 1) != 0;
        out.vbe_width = dev.vbe.xres;
        out.vbe_height = dev.vbe.yres;
        let log_str = String::from_utf8_lossy(&dev.debug_log);
        out.debugcon_marker_seen = log_str.contains("CRANOS_VTX_OVMF_BOOTX64_OK");
        let tail_start = log_str.len().saturating_sub(800);
        let mut s = tail_start;
        while s < log_str.len() && !log_str.is_char_boundary(s) {
            s += 1;
        }
        out.debugcon_tail = String::from(&log_str[s..]);

        drop(vcpu);
        drop(vmx_root);
        drop(frames);

        if let Some(err) = loop_err {
            return Err(err);
        }
        if !out.bootx64_executed {
            return Err(format!(
                "OVMF did not reach BOOTX64.EFI within {} exits (io={io_exits} mmio={mmio_exits} nvme_reads={})",
                exits, out.nvme_reads
            ));
        }
        Ok(())
    })();

    if let Err(err) = run_res {
        out.error = Some(err);
    }
    out.arena_bytes_after = mem::vm_arena_used_bytes();
    out
}

/// Runs the Intel VT-x Phase 17 full UEFI/Windows platform parity probe
/// (`POST /vm/vtx_ovmf_platform_probe`):
/// - Stage A (always on Intel VT-x): 16->32->64-bit PE32+ disk loader boots real
///   `\EFI\BOOT\BOOTX64.EFI` from a GPT+FAT32 virtual PCIe NVMe disk (`00:02.0`), exercises
///   Virtual PCIe xHCI USB 3.0 HID Tablet (`00:04.0`, MSI `0x53`), Virtual PCIe E1000 NIC
///   (`00:05.0`, MSI `0x54`, authenticated TX + Echo RX), and Bochs VBE GOP (`00:03.0`),
///   captures a CRC32-authenticated `CRNVTXW1` platform snapshot, forks an isolated CoW clone in
///   `< 1 ms`, and proves strict RAM/LFB/NVMe/xHCI/E1000 isolation + `arena_bytes_after == 0`.
/// - Stage B (whenever `/esp/EFI/cranos/OVMF.fd` is present): boots unmodified 4 MiB EDK2
///   `OVMF.4m.fd` live on Intel VT-x through SEC -> PEI -> DXE -> BDS -> `NvmExpressDxe` ->
///   `FatDxe` -> `\EFI\BOOT\BOOTX64.EFI`, verifying `"IBI SYST"` `EFI_SYSTEM_TABLE` +
///   `CRANOS_VTX_OVMF_BOOTX64_OK` debugcon output + `arena_bytes_after == 0`.
pub fn run_vtx_ovmf_platform_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let vtx_probe = probe();
    let Some(caps) = vtx_probe.caps else {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_ovmf_platform_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    };
    if !vtx_probe.is_ready() || !caps.unrestricted_guest {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("unrestricted guest unsupported");
        return (
            "501 Not Implemented",
            format_ovmf_platform_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }

    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 26,
        hour: 9,
        minute: 45,
        second: 0,
    };

    let stage_a_res: Result<(VtxOvmfPlatformSummary, serde_json::Value), String> = (|| {
        let frames = SparseVmFramesGuard::acquire(VTX_UEFI_TOTAL_CHUNKS)?;
        let rom = build_vtx_pe_loader_rom();
        let rom_hpa = frames.frames[VTX_UEFI_ROM_CHUNK_IDX]
            .ok_or_else(|| String::from("missing Phase 17 PE loader ROM HPA"))?;
        unsafe {
            core::ptr::copy_nonoverlapping(rom.as_ptr(), rom_hpa as *mut u8, rom.len());
        }

        let vmx_root = VmxRootGuard::enter(caps)?;
        let start_ns = cpu::now_nanos();
        let mut base_plat = VtxOvmfPlatform::new(VTX_UEFI_GUEST_RAM_BYTES, start_ns, utc);
        let reset_guest = uefi_reset_vector_guest_state(&caps)
            .map_err(|err| format!("Phase 17 reset VMCS failed: {err:?}"))?;
        let base_ept = build_uefi_ept(&caps, &frames, false)?;
        let mut base_vcpu = VtxVcpu::new_configured_inner(
            caps,
            base_ept,
            GuestRamBacking::ExternalBorrowed,
            reset_guest,
            VtxGuestRegs::default(),
            VtxIrqInjector::new(),
            Some(&vmx_root),
        )?;
        let base_vpid = base_vcpu.vpid;

        let boot_t0 = cpu::now_nanos();
        let base_exits = match base_vcpu.run_platform_stage_loop(&mut base_plat, false, 8192)? {
            PlatformLoopStop::Checkpoint { exits } => exits,
            PlatformLoopStop::Done { .. } => {
                return Err(String::from("Phase 17 Base VM hit DONE before CHECKPOINT"));
            }
        };
        let stage_a_boot_us = cpu::now_nanos().saturating_sub(boot_t0) / 1_000;

        let mut mb_bytes = [0u8; 192];
        if !base_vcpu.read_guest_gpa_slice(VTX_PLAT_MAILBOX_GPA, &mut mb_bytes) {
            return Err(String::from("failed reading Phase 17 Base mailbox"));
        }
        let base_mb = VtxPlatformMailbox::decode(&mb_bytes);

        let pe32_bootx64_loaded_from_nvme = base_mb.stage32_marker == VTX_UEFI_STAGE32_MARKER
            && base_mb.stage64_marker == VTX_UEFI_STAGE64_MARKER
            && base_mb.pe64_marker == VTX_PLAT_PE64_MARKER
            && base_mb.gpt_sig_lo == u32::from_le_bytes(*b"EFI ")
            && base_mb.pe_mz_pe_sig == 0x4550_5A4D;

        let expected_xhci_id =
            u32::from(VTX_PLAT_XHCI_VENDOR_ID) | (u32::from(VTX_PLAT_XHCI_DEVICE_ID) << 16);
        let expected_e1000_id = u32::from(E1000_VENDOR_ID) | (u32::from(E1000_DEVICE_ID) << 16);

        let xhci_tablet_probed = base_mb.xhci_pci_id == expected_xhci_id
            && (base_mb.xhci_bar0 & !0xF) == (VTX_PLAT_XHCI_BAR0_GPA as u32)
            && base_plat.xhci.tablet_active();

        let (base_btn, base_x, base_y) =
            VtxPlatformMailbox::decode_hid_report(base_mb.xhci_base_report);
        let xhci_base_msi_ok =
            base_mb.xhci_msi_count >= 4 && (base_btn & 1) != 0 && base_x > 0 && base_y > 0;

        let e1000_probed = base_mb.e1000_pci_id == expected_e1000_id
            && (base_mb.e1000_bar0 & !0xF) == (VTX_PLAT_E1000_BAR0_GPA as u32)
            && (base_mb.e1000_status & 2) != 0;
        let e1000_tx_crc_ok = base_plat.e1000.tx_captured() == 1;
        let e1000_rx_crc_ok = base_plat.e1000.rx_injected() == 1
            && base_mb.e1000_base_rx_tag == (VTX_PLAT_E1000_BASE_TX_TAG ^ VTX_PLAT_E1000_ECHO_XOR)
            && (base_mb.e1000_base_rx_status & 0x03) == 0x03;

        let frame1 = base_plat
            .gop
            .scan_lfb_digest(|g, d| base_vcpu.read_guest_gpa_slice(g, d))
            .ok_or_else(|| String::from("failed computing Phase 17 Frame 1 digest"))?;

        // Capture, encode, decode & verify CRNVTXW1 authenticated platform snapshot!
        let vcpu_snap = base_vcpu.capture_snapshot(VTX_UEFI_GUEST_RAM_BYTES as u64)?;
        let plat_snap = base_plat.capture_snapshot(vcpu_snap, frame1.crc32);
        let encoded_snap = plat_snap.encode();
        let snapshot_bytes = encoded_snap.len();
        let decoded_snap = VtxPlatformSnapshot::decode(&encoded_snap)
            .map_err(|err| format!("CRNVTXW1 decode failed: {err:?}"))?;
        let snapshot_crc_ok = decoded_snap == plat_snap;
        let decoded_vcpu = decoded_snap
            .decode_vcpu()
            .map_err(|err| format!("CRNVTXW1 vCPU decode failed: {err:?}"))?;

        drop(base_vcpu);

        // Pre-instantiate the static Clone platform shell (with cloned sparse disk), then time
        // the live sub-millisecond CRNVTXW1 CoW fork: restore + CoW EPT + VMCS + clone run!
        let mut clone_plat = VtxOvmfPlatform::new(VTX_UEFI_GUEST_RAM_BYTES, start_ns, utc);
        let fork_t0 = cpu::now_nanos();
        clone_plat
            .restore_snapshot(&decoded_snap)
            .map_err(|err| format!("Phase 17 restore_snapshot failed: {err}"))?;
        let clone_ept = build_uefi_ept(&caps, &frames, true)?;
        let mut clone_regs = VtxGuestRegs::from_arch_regs(decoded_vcpu.state.regs);
        clone_regs.rax = VTX_PLAT_CLONE_TAG;
        let clone_guest = decoded_vcpu.state.to_vmcs_guest_state();
        let clone_irq = VtxIrqInjector::from_raw(
            decoded_vcpu.state.pending_irqs,
            decoded_vcpu.state.pending_nmi,
        );
        let mut clone_vcpu = VtxVcpu::new_configured_inner(
            caps,
            clone_ept,
            GuestRamBacking::ExternalBorrowed,
            clone_guest,
            clone_regs,
            clone_irq,
            Some(&vmx_root),
        )?;
        let clone_vpid = clone_vcpu.vpid;
        let cow_fork_us = cpu::now_nanos().saturating_sub(fork_t0) / 1_000;

        let exec_t0 = cpu::now_nanos();
        let (clone_exits, clone_tag_out, clone_nvme_out) =
            match clone_vcpu.run_platform_stage_loop(&mut clone_plat, true, 8192)? {
                PlatformLoopStop::Done {
                    exits,
                    clone_tag,
                    nvme_readback,
                } => (exits, clone_tag, nvme_readback),
                PlatformLoopStop::Checkpoint { .. } => {
                    return Err(String::from(
                        "Phase 17 Clone VM unexpectedly hit CHECKPOINT",
                    ));
                }
            };
        let clone_exec_us = cpu::now_nanos().saturating_sub(exec_t0) / 1_000;

        let mut clone_mb_bytes = [0u8; 192];
        if !clone_vcpu.read_guest_gpa_slice(VTX_PLAT_MAILBOX_GPA, &mut clone_mb_bytes) {
            return Err(String::from("failed reading Phase 17 Clone mailbox"));
        }
        let clone_mb = VtxPlatformMailbox::decode(&clone_mb_bytes);

        let (clone_btn, clone_x, clone_y) =
            VtxPlatformMailbox::decode_hid_report(clone_mb.xhci_clone_report);
        let xhci_clone_msi_ok =
            clone_mb.xhci_msi_count > base_mb.xhci_msi_count && (clone_btn & 2) != 0;
        let xhci_coords_distinct =
            (base_btn, base_x, base_y) != (clone_btn, clone_x, clone_y) && clone_x > base_x;

        let e1000_clone_tx_rx_ok = clone_plat.e1000.tx_captured() == 2
            && clone_plat.e1000.rx_injected() == 2
            && clone_mb.e1000_clone_rx_tag
                == (VTX_PLAT_E1000_CLONE_TX_TAG ^ VTX_PLAT_E1000_ECHO_XOR)
            && (clone_mb.e1000_clone_rx_status & 0x03) == 0x03;
        let e1000_msi_delivered = base_mb.e1000_msi_count >= 1
            && clone_mb.e1000_msi_count > base_mb.e1000_msi_count
            && clone_plat.e1000.msi_deliveries() >= 2;

        let clone_nvme_write_isolated = clone_nvme_out == VTX_PLAT_CLONE_NVME_MAGIC
            && clone_mb.clone_nvme_readback == VTX_PLAT_CLONE_NVME_MAGIC
            && clone_mb.nvme_msi_count >= base_mb.nvme_msi_count + 2
            && clone_plat
                .disk
                .raw_sector(VTX_PLAT_CLONE_NVME_LBA)
                .is_some()
            && base_plat.disk.raw_sector(VTX_PLAT_CLONE_NVME_LBA).is_none();

        let frame2 = clone_plat
            .gop
            .scan_lfb_digest(|g, d| clone_vcpu.read_guest_gpa_slice(g, d))
            .ok_or_else(|| String::from("failed computing Phase 17 Frame 2 digest"))?;

        let base_frame1_after = base_plat
            .gop
            .scan_lfb_digest(|g, d| read_lfb_from_sparse_frames(&frames, g, d))
            .ok_or_else(|| String::from("failed checking Phase 17 Base LFB preservation"))?;
        let base_frame1_preserved = base_frame1_after.crc32 == frame1.crc32;

        let mut base_clone_tag_after = [0u8; 8];
        let mut base_clone_hid_after = [0u8; 8];
        let mut base_clone_nvme_after = [0u8; 8];
        let _ = frames.read_gpa(VTX_PLAT_MAILBOX_GPA + 0x58, &mut base_clone_tag_after);
        let _ = frames.read_gpa(VTX_PLAT_MAILBOX_GPA + 0x68, &mut base_clone_hid_after);
        let _ = frames.read_gpa(VTX_PLAT_MAILBOX_GPA + 0x80, &mut base_clone_nvme_after);
        let clone_isolated = base_frame1_preserved
            && clone_tag_out == VTX_PLAT_CLONE_TAG
            && clone_mb.clone_tag == VTX_PLAT_CLONE_TAG
            && u64::from_le_bytes(base_clone_tag_after) == 0
            && u64::from_le_bytes(base_clone_hid_after) == 0
            && u64::from_le_bytes(base_clone_nvme_after) == 0;

        let clone_cow_4k_pages = clone_vcpu.cow_pages.len();
        let clone_ept_stats = clone_vcpu
            .ept
            .hugepage_stats(VTX_UEFI_GUEST_RAM_BYTES as u64, clone_cow_4k_pages);

        drop(clone_vcpu);
        drop(vmx_root);
        drop(frames);

        let summary = VtxOvmfPlatformSummary {
            pe32_bootx64_loaded_from_nvme,
            xhci_tablet_probed,
            xhci_base_msi_ok,
            xhci_clone_msi_ok,
            xhci_coords_distinct,
            e1000_probed,
            e1000_tx_crc_ok,
            e1000_rx_crc_ok,
            e1000_clone_tx_rx_ok,
            e1000_msi_delivered,
            gop_frame1_crc: frame1.crc32,
            gop_frame2_crc: frame2.crc32,
            base_frame1_preserved,
            clone_nvme_write_isolated,
            snapshot_bytes,
            snapshot_crc_ok,
            cow_fork_us,
            clone_cow_4k_pages,
            clone_isolated,
            ovmf_present: false,
            ovmf_bootx64_executed: false,
            arena_bytes_after: 0,
        };
        let extra = serde_json::json!({
            "stage_a_boot_us": stage_a_boot_us,
            "clone_exec_us": clone_exec_us,
            "base_exits": base_exits,
            "clone_exits": clone_exits,
            "base_vpid": base_vpid,
            "clone_vpid": clone_vpid,
            "nvme_msi_base": base_mb.nvme_msi_count,
            "nvme_msi_clone": clone_mb.nvme_msi_count,
            "xhci_msi_base": base_mb.xhci_msi_count,
            "xhci_msi_clone": clone_mb.xhci_msi_count,
            "xhci_base_coords": [base_btn, base_x, base_y],
            "xhci_clone_coords": [clone_btn, clone_x, clone_y],
            "e1000_msi_base": base_mb.e1000_msi_count,
            "e1000_msi_clone": clone_mb.e1000_msi_count,
            "clone_lazy_splits_2m_to_4k": clone_ept_stats.lazy_splits_2m_to_4k,
            "clone_untouched_huge_2m": clone_ept_stats.huge_2m_leaves,
        });
        Ok((summary, extra))
    })();

    let (mut summary, extra) = match stage_a_res {
        Ok(v) => v,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_ovmf_platform_err(true, err),
            );
        }
    };

    // Stage B: Boot unmodified 4 MiB EDK2 `OVMF.4m.fd` live on Intel VT-x if staged on ESP!
    let ovmf = run_real_ovmf_stage_b(caps, utc);
    summary.ovmf_present = ovmf.present;
    summary.ovmf_bootx64_executed =
        ovmf.bootx64_executed && ovmf.efi_signature_ok && ovmf.debugcon_marker_seen;
    summary.arena_bytes_after = mem::vm_arena_used_bytes();

    let ok = summary.all_passed();
    let error = if ok {
        serde_json::Value::Null
    } else if let Some(ref e) = ovmf.error {
        serde_json::Value::String(e.clone())
    } else {
        serde_json::Value::String(String::from("Phase 17 OVMF platform invariant failed"))
    };

    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "pe32_bootx64_loaded_from_nvme": summary.pe32_bootx64_loaded_from_nvme,
        "xhci_tablet_probed": summary.xhci_tablet_probed,
        "xhci_base_msi_ok": summary.xhci_base_msi_ok,
        "xhci_clone_msi_ok": summary.xhci_clone_msi_ok,
        "xhci_coords_distinct": summary.xhci_coords_distinct,
        "e1000_probed": summary.e1000_probed,
        "e1000_tx_crc_ok": summary.e1000_tx_crc_ok,
        "e1000_rx_crc_ok": summary.e1000_rx_crc_ok,
        "e1000_clone_tx_rx_ok": summary.e1000_clone_tx_rx_ok,
        "e1000_msi_delivered": summary.e1000_msi_delivered,
        "gop_frame1_crc": summary.gop_frame1_crc,
        "gop_frame2_crc": summary.gop_frame2_crc,
        "base_frame1_preserved": summary.base_frame1_preserved,
        "clone_nvme_write_isolated": summary.clone_nvme_write_isolated,
        "snapshot_bytes": summary.snapshot_bytes,
        "snapshot_crc_ok": summary.snapshot_crc_ok,
        "cow_fork_us": summary.cow_fork_us,
        "clone_cow_4k_pages": summary.clone_cow_4k_pages,
        "clone_isolated": summary.clone_isolated,
        "ovmf_present": ovmf.present,
        "ovmf_bootx64_executed": summary.ovmf_bootx64_executed,
        "ovmf_fw_bytes": ovmf.fw_bytes,
        "ovmf_exits": ovmf.exits,
        "ovmf_boot_us": ovmf.boot_us,
        "ovmf_nvme_reads": ovmf.nvme_reads,
        "ovmf_vbe_enabled": ovmf.vbe_enabled,
        "ovmf_vbe_width": ovmf.vbe_width,
        "ovmf_vbe_height": ovmf.vbe_height,
        "ovmf_efi_revision": ovmf.efi_revision,
        "ovmf_efi_signature_ok": ovmf.efi_signature_ok,
        "ovmf_debugcon_marker_seen": ovmf.debugcon_marker_seen,
        "ovmf_debugcon_tail": ovmf.debugcon_tail,
        "arena_bytes_after": summary.arena_bytes_after,
        "error": error,
    });
    merge_json_object(&mut payload, extra);
    let mut out = payload.to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_ovmf_platform_err(supported: bool, error: String) -> String {
    format_vtx_probe_err_fields(
        supported,
        &[
            "pe32_bootx64_loaded_from_nvme",
            "xhci_tablet_probed",
            "e1000_probed",
            "clone_isolated",
            "ovmf_present",
            "ovmf_bootx64_executed",
        ],
        &error,
    )
}
