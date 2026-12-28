use crate::{cpu, idt};
use alloc::format;
use alloc::string::String;
use core::sync::atomic::Ordering;
use cranos_runtime::uefi_mmio::{UefiMmioContext, emulate_uefi_mmio};
use cranos_runtime::vlapic::{
    APIC_BASE_EN, APIC_BASE_EXTD, VirtualLapic, X2APIC_MSR_BASE, X2APIC_MSR_END,
};
use cranos_runtime::vtx_ept::{
    CR0_PG, CR4_VMXE, DEFAULT_GUEST_PAT, EFER_LMA, EFER_LME, EptViolationInfo, IoAccessSize,
    IoDirection, IoExitInfo, MSR_IA32_APIC_BASE, MSR_IA32_EFER, MSR_IA32_MISC_ENABLE, MSR_IA32_PAT,
    MSR_IA32_TSC, VmcsField, VmcsGuestState, VmxExitReason, advance_guest_rip,
};
use cranos_runtime::vtx_mmio::{
    INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, PROC_INTERRUPT_WINDOW_EXITING, RFLAGS_IF_BIT,
    VmEntryIntrInfo, VtxGuestSnapshot,
};
use cranos_runtime::vtx_ovmf_platform::VtxShadowMtrrs;
use cranos_runtime::vtx_ovmf_zygote::VtxLapicSavedState;
use cranos_runtime::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;
use cranos_runtime::win_platform::BOCHS_FB_GPA;

use super::super::smp_vm::ParallelSmpCoreVcpu;
use super::super::vmx_ops::{
    InveptKind, IrqDisableGuard, VtxGuestRegs, current_lapic_id, ensure_ap_vmx_feature_control,
    ensure_current_core_tss_for_vmx, invept, vmread, vmwrite, vtx_enter_guest,
};

use super::bsp_worker::BaseBootCtx;
use super::mmio_bus::ParallelOvmfApMmioBus;
use super::smp_mem::{FrameBackedGuestMem, filter_ovmf_smp_cpuid, route_icr_action_smp};

pub(super) struct ApOut {
    pub(super) host_apic: u32,
    pub(super) exits: u32,
    pub(super) vcpu_snap: Option<VtxGuestSnapshot>,
    pub(super) lapic_saved: Option<VtxLapicSavedState>,
    pub(super) err: Option<String>,
}

pub(super) fn run_ap_worker(ctx: &BaseBootCtx<'_>) {
    let BaseBootCtx {
        caps,
        fw_chunks,
        flash_gpa,
        ram_chunks,
        fb_chunks,
        ram_bytes,
        fb_start,
        fw_start,
        frames,
        shared_eptp,
        tsc_hz,
        coord,
        ap_res,
        ..
    } = *ctx;
    let host_apic = current_lapic_id();
    let make_err = |msg: String| {
        coord.abort_barrier.store(true, Ordering::Release);
        *ap_res.lock() = Some(ApOut {
            host_apic,
            exits: 0,
            vcpu_snap: None,
            lapic_saved: None,
            err: Some(msg),
        });
    };

    if let Err(err) = ensure_current_core_tss_for_vmx() {
        make_err(err);
        return;
    }
    if let Err(err) = ensure_ap_vmx_feature_control() {
        make_err(err);
        return;
    }
    let mut ap = match ParallelSmpCoreVcpu::enter_root(caps, shared_eptp, 0, ram_bytes as usize) {
        Ok(v) => v,
        Err(err) => {
            make_err(err);
            return;
        }
    };

    coord.in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
    let bt0 = cpu::now_nanos();
    while coord.in_vmx_barrier.load(Ordering::Acquire) < 2 {
        if coord.abort_barrier.load(Ordering::Acquire)
            || cpu::now_nanos().saturating_sub(bt0) > 3_000_000_000
        {
            make_err(String::from("Phase 18 AP VMX barrier timeout"));
            return;
        }
        core::hint::spin_loop();
    }
    coord.both_in_vmx.store(true, Ordering::Release);

    let irq_guard = IrqDisableGuard::acquire();
    let mut ap_lapic = VirtualLapic::for_pc_firmware(1, tsc_hz);
    let mut ap_irr = [0u64; 4];
    let mut ap_apic_base = VTX_LAPIC_MMIO_BASE | APIC_BASE_EN;
    let mut ap_mtrrs = VtxShadowMtrrs::new();
    let host_ucode_rev = idt::safe_rdmsr_local(0x8B).unwrap_or(0);

    let mut seen_init = 0u32;
    let mut seen_sipi = 0u32;
    let mut seen_ept_gen = coord.ept_gen.load(Ordering::Acquire);
    let mut ap_running = false;
    let mut ap_halted = false;
    let mut ever_loaded = false;
    let mut exits = 0u32;
    let mut ap_err: Option<String> = None;

    while !coord.stop_ap.load(Ordering::Acquire) {
        let cur_init = coord.ap_init_seq.load(Ordering::Acquire);
        if cur_init > seen_init {
            seen_init = cur_init;
            ap_running = false;
            ap_halted = false;
        }
        let packed = coord.ap_sipi_packed.load(Ordering::Acquire);
        let cur_sipi_seq = (packed >> 8) as u32;
        let sipi_vec = (packed & 0xFF) as u8;
        if cur_sipi_seq > seen_sipi {
            seen_sipi = cur_sipi_seq;
            if !ap_running {
                let cs_sel = u16::from(sipi_vec) << 8;
                let guest = match VmcsGuestState::unrestricted_real_mode(&caps, cs_sel, 0, 0, 0) {
                    Ok(g) => g,
                    Err(err) => {
                        ap_err = Some(format!("AP real-mode VMCS failed: {err:?}"));
                        break;
                    }
                };
                ap.regs = VtxGuestRegs::default();
                if let Err(err) = ap.load_guest(guest) {
                    ap_err = Some(err);
                    break;
                }
                unsafe {
                    let _ = vmwrite(VmcsField::Cr0GuestHostMask, (1u64 << 30) | (1u64 << 29));
                    let _ = vmwrite(VmcsField::Cr0ReadShadow, 0);
                }
                ever_loaded = true;
                ap_running = true;
                ap_halted = false;
                coord.ap_sipi_wakeups.fetch_add(1, Ordering::SeqCst);
            }
        }

        if !ap_running {
            core::hint::spin_loop();
            continue;
        }

        coord.drain_ap_irr(&mut ap_irr);
        let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
        if let Some(vec) = ap_lapic.poll_timer(now_tsc) {
            ap_irr[(vec >> 6) as usize] |= 1u64 << (vec & 63);
        }

        if ap_halted {
            if ap_lapic.select_deliverable(&ap_irr).is_some() {
                ap_halted = false;
            } else {
                core::hint::spin_loop();
                continue;
            }
        }

        let cur_gen = coord.ept_gen.load(Ordering::Acquire);
        if cur_gen != seen_ept_gen {
            seen_ept_gen = cur_gen;
            if caps.invept_single_context {
                let _ = unsafe { invept(InveptKind::SingleContext, shared_eptp) };
            }
        }

        let entry_info = unsafe { vmread(VmcsField::VmEntryIntrInfo) }.unwrap_or(0) as u32;
        if (entry_info & (1 << 31)) == 0 {
            if let Some(vec) = ap_lapic.select_deliverable(&ap_irr) {
                let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                let intr_state =
                    unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0) as u32;
                if (rflags & RFLAGS_IF_BIT) != 0
                    && (intr_state & (INTR_BLOCK_STI | INTR_BLOCK_MOV_SS)) == 0
                    && let Ok(intr_info) = VmEntryIntrInfo::external_irq(vec)
                {
                    ap_irr[(vec >> 6) as usize] &= !(1u64 << (vec & 63));
                    ap_lapic.mark_in_service(vec);
                    let _ = unsafe {
                        vmwrite(VmcsField::VmEntryIntrInfo, u64::from(intr_info.encode()))
                    };
                    let _ = ap.set_window_bits(0);
                } else {
                    let _ = ap.set_window_bits(PROC_INTERRUPT_WINDOW_EXITING);
                }
            } else {
                let _ = ap.set_window_bits(0);
            }
        }

        ap.sync_ia32e_entry();
        let status =
            unsafe { vtx_enter_guest(&mut ap.regs as *mut VtxGuestRegs, u64::from(ap.launched)) };
        if status != 0 {
            let vm_err = if status == 2 {
                unsafe { vmread(VmcsField::VmInstructionError) }.ok()
            } else {
                None
            };
            ap_err = Some(format!(
                "Phase 18 AP VM-enter failed status={status} vm_err={vm_err:?}"
            ));
            break;
        }
        ap.launched = true;
        ap.requeue_idt_vectoring();

        let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }.unwrap_or(0) as u32;
        let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
        let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
        let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
        let decoded = VmxExitReason::decode_raw(raw_reason);

        if decoded.vm_entry_failure {
            ap_err = Some(format!(
                "Phase 18 AP VM-entry failure code={} qual={qual:#x} rip={guest_rip:#x}",
                decoded.basic_code
            ));
            break;
        }
        if decoded.reason == VmxExitReason::ExternalInterrupt {
            irq_guard.service_pending_interrupt();
            continue;
        }
        if decoded.reason == VmxExitReason::VmxPreemptionTimerExpired {
            if ap.preempt_ticks != 0 {
                let _ = unsafe { vmwrite(VmcsField::VmxPreemptionTimerValue, ap.preempt_ticks) };
            }
            continue;
        }

        exits += 1;
        let mut advance_rip = true;
        let mut custom_next_rip: Option<u64> = None;

        match decoded.reason {
            VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
                let _ = ap.set_window_bits(0);
                advance_rip = false;
            }
            VmxExitReason::Invd
            | VmxExitReason::Pause
            | VmxExitReason::Mwait
            | VmxExitReason::Monitor => {}
            VmxExitReason::Cpuid => {
                let (a, b, c, d) =
                    filter_ovmf_smp_cpuid(ap.regs.rax as u32, ap.regs.rcx as u32, 1, 2);
                ap.regs.rax = u64::from(a);
                ap.regs.rbx = u64::from(b);
                ap.regs.rcx = u64::from(c);
                ap.regs.rdx = u64::from(d);
            }
            VmxExitReason::Rdmsr => {
                let msr = ap.regs.rcx as u32;
                let val = match msr {
                    MSR_IA32_TSC => now_tsc,
                    MSR_IA32_EFER => unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0),
                    MSR_IA32_PAT => {
                        unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(DEFAULT_GUEST_PAT)
                    }
                    MSR_IA32_APIC_BASE => ap_apic_base,
                    X2APIC_MSR_BASE..=X2APIC_MSR_END => {
                        ap_lapic.x2apic_read_msr(msr, now_tsc, &ap_irr).unwrap_or(0)
                    }
                    0x008B => host_ucode_rev,
                    MSR_IA32_MISC_ENABLE => 0x0000_0001,
                    _ => ap_mtrrs.read(msr).unwrap_or(0),
                };
                ap.regs.rax = val & 0xFFFF_FFFF;
                ap.regs.rdx = val >> 32;
            }
            VmxExitReason::Wrmsr => {
                let msr = ap.regs.rcx as u32;
                let val = (ap.regs.rax & 0xFFFF_FFFF) | ((ap.regs.rdx & 0xFFFF_FFFF) << 32);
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
                        ap_apic_base = (val & !0xFFF) | (val & (APIC_BASE_EN | APIC_BASE_EXTD));
                        ap_lapic.set_x2apic((val & APIC_BASE_EXTD) != 0);
                    }
                    X2APIC_MSR_BASE..=X2APIC_MSR_END => {
                        if let Some(act) = ap_lapic.x2apic_write_msr(msr, val, now_tsc) {
                            route_icr_action_smp(1, act, coord, &ap_lapic, &mut ap_irr);
                        }
                    }
                    _ => {
                        let _ = ap_mtrrs.write(msr, val);
                    }
                }
            }
            VmxExitReason::CrAccess => {
                let cr_num = (qual & 0xF) as u8;
                let access_type = ((qual >> 4) & 0x3) as u8;
                let gpr = ((qual >> 8) & 0xF) as u8;
                match (cr_num, access_type) {
                    (0, 0) => {
                        let raw_val = ap.read_gpr_idx(gpr);
                        let shadow = raw_val & ((1u64 << 30) | (1u64 << 29));
                        let hw_cr0 = (raw_val & !((1u64 << 30) | (1u64 << 29))) & caps.cr0_fixed1;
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
                        ap.write_gpr_idx(gpr, (cur & !((1u64 << 30) | (1u64 << 29))) | sh);
                    }
                    (0, 2) => {
                        let cur = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                        let _ = unsafe { vmwrite(VmcsField::GuestCr0, cur & !(1 << 3)) };
                    }
                    (4, 0) => {
                        let raw_val = ap.read_gpr_idx(gpr);
                        let hw_cr4 = (raw_val | CR4_VMXE) & caps.cr4_fixed1;
                        unsafe {
                            let _ = vmwrite(VmcsField::GuestCr4, hw_cr4);
                            let _ = vmwrite(VmcsField::Cr4ReadShadow, raw_val & !CR4_VMXE);
                        }
                    }
                    (4, 1) => {
                        let cur = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
                        ap.write_gpr_idx(gpr, cur & !CR4_VMXE);
                    }
                    (8, 0) => {
                        let val = ap.read_gpr_idx(gpr) as u32;
                        let _ = ap_lapic.write32(0x80, (val & 0xF) << 4, now_tsc);
                    }
                    (8, 1) => {
                        let tpr = ap_lapic.read32(0x80, now_tsc, &ap_irr);
                        ap.write_gpr_idx(gpr, u64::from((tpr >> 4) & 0xF));
                    }
                    _ => {}
                }
            }
            VmxExitReason::IoInstruction => {
                if let Some(io) = IoExitInfo::from_qualification(qual)
                    && io.direction == IoDirection::In
                {
                    ap.regs.rax = match io.size {
                        IoAccessSize::Byte1 => (ap.regs.rax & !0xFF) | 0xFF,
                        IoAccessSize::Word2 => (ap.regs.rax & !0xFFFF) | 0xFFFF,
                        IoAccessSize::Dword4 => 0xFFFF_FFFF,
                    };
                }
            }
            VmxExitReason::EptViolation => {
                let info = EptViolationInfo::from_qualification(qual);
                let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                let cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                let cr4 = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
                let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                let cs_ar = unsafe { vmread(VmcsField::GuestCsAccessRights) }.unwrap_or(0);
                let cs_base = unsafe { vmread(VmcsField::GuestCsBase) }.unwrap_or(0);
                let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                let long_mode = (efer & EFER_LMA) != 0 && (cs_ar & (1 << 13)) != 0;
                let cs_default_32 = (cs_ar & (1 << 14)) != 0;
                let mem_view = FrameBackedGuestMem {
                    frames,
                    ram_chunks,
                    fb_start,
                    fb_chunks,
                    bochs_fb_gpa: BOCHS_FB_GPA,
                    flash_start: fw_start,
                    flash_chunks: fw_chunks,
                    flash_gpa,
                };
                if let Some(code) = mem_view.fetch_insn(cr0, cr3, cr4, efer, cs_base, guest_rip) {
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
                    let mut gprs = ap.gprs_to_array();
                    let mut bus = ParallelOvmfApMmioBus {
                        mem: mem_view,
                        lapic: &mut ap_lapic,
                        irr: &mut ap_irr,
                        coord,
                        cr0,
                        cr3,
                        cr4,
                        efer,
                        now_tsc,
                    };
                    if let Some(ilen) = emulate_uefi_mmio(&code, &mmio_ctx, &mut gprs, &mut bus) {
                        ap.array_to_gprs(&gprs);
                        advance_rip = false;
                        custom_next_rip = Some(guest_rip.wrapping_add(ilen));
                    } else {
                        ap_halted = true;
                        advance_rip = false;
                    }
                } else {
                    ap_halted = true;
                    advance_rip = false;
                }
            }
            VmxExitReason::Hlt => {
                ap_halted = true;
            }
            _ => {
                ap_halted = true;
                advance_rip = false;
            }
        }

        if let Some(next_rip) = custom_next_rip {
            let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
        } else if advance_rip && let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
            let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
        }
    }

    let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
    let vcpu_snap = if ever_loaded {
        ap.capture_snapshot_shared(ram_bytes).ok()
    } else {
        None
    };
    let lapic_saved = Some(VtxLapicSavedState {
        apic_id: 1,
        apic_base: ap_apic_base,
        irr: ap_irr,
        lapic: ap_lapic.snapshot_state(now_tsc),
    });
    drop(ap);

    *ap_res.lock() = Some(ApOut {
        host_apic,
        exits,
        vcpu_snap,
        lapic_saved,
        err: ap_err,
    });
}
