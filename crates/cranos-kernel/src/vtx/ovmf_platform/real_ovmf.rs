use crate::{cpu, idt, mem, ring0};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::guest_acpi::GuestAcpiConfig;
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::ioapic::VirtualIoapic;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::uefi_mmio::{UefiMmioContext, emulate_uefi_mmio};
use cranos_runtime::virtual_e1000::VirtualE1000;
use cranos_runtime::virtual_nvme::VirtualNvme;
use cranos_runtime::virtual_pci::VirtualPciBus;
use cranos_runtime::virtual_xhci::VirtualXhci;
use cranos_runtime::vlapic::{
    APIC_BASE_EN, APIC_BASE_EXTD, IcrAction, VirtualLapic, X2APIC_MSR_BASE, X2APIC_MSR_END,
};
use cranos_runtime::vtx_ept::{
    CR0_PG, CR4_VMXE, DEFAULT_GUEST_PAT, EFER_LMA, EFER_LME, EptMemoryType, EptPermissions,
    EptPlan, EptRangeRequest, EptViolationInfo, IoAccessSize, IoDirection, IoExitInfo,
    MSR_IA32_APIC_BASE, MSR_IA32_EFER, MSR_IA32_MISC_ENABLE, MSR_IA32_PAT, MSR_IA32_TSC,
    PROC_PAUSE_EXITING, VmcsField, VmxCapabilities, VmxExitReason, advance_guest_rip,
};
use cranos_runtime::vtx_mmio::{
    INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, PROC_INTERRUPT_WINDOW_EXITING, RFLAGS_IF_BIT,
    VmEntryIntrInfo, VtxIrqInjector,
};
use cranos_runtime::vtx_ovmf_platform::{
    EFI_SYSTEM_TABLE_SIGNATURE, VTX_OVMF_VMCALL_BOOTX64_OK, VtxLegacyPcPorts, VtxShadowMtrrs,
    VtxUefiBootDisk,
};
use cranos_runtime::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;
use cranos_runtime::vtx_uefi_ovmf::uefi_reset_vector_guest_state;
use cranos_runtime::win_platform::{
    AcpiPm, BOCHS_FB_GPA, BochsVbe, FwCfg, Ps2Controller, RtcUtc, VirtualCmos, VirtualHpet,
};

use super::super::ept::{EptTable, GuestRamBacking, SparseVmFramesGuard};
use super::super::vcpu::VtxVcpu;
use super::super::vmx_ops::{
    IrqDisableGuard, VmxRootGuard, VtxGuestRegs, vmread, vmwrite, vtx_enter_guest,
};

use super::devices::{
    RealOvmfOutcome, VTX_OVMF_FB_CHUNKS, VTX_OVMF_MAX_EXITS, VTX_OVMF_RAM_BYTES,
    VTX_OVMF_RAM_CHUNKS, VTX_OVMF_WALL_TIMEOUT_NS, VtxOvmfDevices, read_ovmf_firmware_from_esp,
};
use super::mmio_bus::VtxOvmfMmioBus;

pub(super) fn run_real_ovmf_stage_b(caps: VmxCapabilities, utc: RtcUtc) -> RealOvmfOutcome {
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
        for (idx, slot) in frames.frames.iter().enumerate().take(VTX_OVMF_RAM_CHUNKS) {
            let hpa = slot.ok_or_else(|| format!("missing OVMF RAM chunk {idx}"))?;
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
