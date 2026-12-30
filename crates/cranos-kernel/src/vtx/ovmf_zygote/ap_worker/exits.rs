use cranos_runtime::vlapic::{APIC_BASE_EN, APIC_BASE_EXTD, X2APIC_MSR_BASE, X2APIC_MSR_END};
use cranos_runtime::vtx_ept::{
    CR0_PG, CR4_VMXE, DEFAULT_GUEST_PAT, EFER_LMA, EFER_LME, IoAccessSize, IoDirection, IoExitInfo,
    MSR_IA32_APIC_BASE, MSR_IA32_EFER, MSR_IA32_MISC_ENABLE, MSR_IA32_PAT, MSR_IA32_TSC, VmcsField,
    VmxExitReason,
};

use super::super::super::smp_vm::ParallelSmpCoreVcpu;
use super::super::super::vmx_ops::{vmread, vmwrite};
use super::super::bsp_worker::BaseBootCtx;
use super::super::smp_mem::{filter_ovmf_smp_cpuid, route_icr_action_smp};
use super::ept_mmio::handle_ap_ept_violation;
use super::loop_run::ApRunState;

#[derive(Clone, Copy)]
pub(super) struct ApExitEvent {
    pub(super) reason: VmxExitReason,
    pub(super) qual: u64,
    pub(super) guest_rip: u64,
    pub(super) now_tsc: u64,
}

pub(super) struct ApExitOutcome {
    pub(super) advance_rip: bool,
    pub(super) custom_next_rip: Option<u64>,
}

pub(super) fn handle_ap_vmexit(
    ctx: &BaseBootCtx<'_>,
    ap: &mut ParallelSmpCoreVcpu,
    state: &mut ApRunState,
    event: ApExitEvent,
) -> ApExitOutcome {
    let mut advance_rip = true;

    match event.reason {
        VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
            let _ = ap.set_window_bits(0);
            advance_rip = false;
        }
        VmxExitReason::Invd
        | VmxExitReason::Pause
        | VmxExitReason::Mwait
        | VmxExitReason::Monitor => {}
        VmxExitReason::Cpuid => {
            let (a, b, c, d) = filter_ovmf_smp_cpuid(ap.regs.rax as u32, ap.regs.rcx as u32, 1, 2);
            ap.regs.rax = u64::from(a);
            ap.regs.rbx = u64::from(b);
            ap.regs.rcx = u64::from(c);
            ap.regs.rdx = u64::from(d);
        }
        VmxExitReason::Rdmsr => {
            let msr = ap.regs.rcx as u32;
            let val = match msr {
                MSR_IA32_TSC => event.now_tsc,
                MSR_IA32_EFER => unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0),
                MSR_IA32_PAT => {
                    unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(DEFAULT_GUEST_PAT)
                }
                MSR_IA32_APIC_BASE => state.apic_base,
                X2APIC_MSR_BASE..=X2APIC_MSR_END => state
                    .lapic
                    .x2apic_read_msr(msr, event.now_tsc, &state.irr)
                    .unwrap_or(0),
                0x008B => state.host_ucode_rev,
                MSR_IA32_MISC_ENABLE => 0x0000_0001,
                _ => state.mtrrs.read(msr).unwrap_or(0),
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
                    state.apic_base = (val & !0xFFF) | (val & (APIC_BASE_EN | APIC_BASE_EXTD));
                    state.lapic.set_x2apic((val & APIC_BASE_EXTD) != 0);
                }
                X2APIC_MSR_BASE..=X2APIC_MSR_END => {
                    if let Some(act) = state.lapic.x2apic_write_msr(msr, val, event.now_tsc) {
                        route_icr_action_smp(1, act, ctx.coord, &state.lapic, &mut state.irr);
                    }
                }
                _ => {
                    let _ = state.mtrrs.write(msr, val);
                }
            }
        }
        VmxExitReason::CrAccess => {
            let cr_num = (event.qual & 0xF) as u8;
            let access_type = ((event.qual >> 4) & 0x3) as u8;
            let gpr = ((event.qual >> 8) & 0xF) as u8;
            match (cr_num, access_type) {
                (0, 0) => {
                    let raw_val = ap.read_gpr_idx(gpr);
                    let shadow = raw_val & ((1u64 << 30) | (1u64 << 29));
                    let hw_cr0 = (raw_val & !((1u64 << 30) | (1u64 << 29))) & ctx.caps.cr0_fixed1;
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
                    let hw_cr4 = (raw_val | CR4_VMXE) & ctx.caps.cr4_fixed1;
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
                    let _ = state.lapic.write32(0x80, (val & 0xF) << 4, event.now_tsc);
                }
                (8, 1) => {
                    let tpr = state.lapic.read32(0x80, event.now_tsc, &state.irr);
                    ap.write_gpr_idx(gpr, u64::from((tpr >> 4) & 0xF));
                }
                _ => {}
            }
        }
        VmxExitReason::IoInstruction => {
            if let Some(io) = IoExitInfo::from_qualification(event.qual)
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
            return handle_ap_ept_violation(ctx, ap, state, event);
        }
        VmxExitReason::Hlt => {
            state.halted = true;
        }
        _ => {
            state.halted = true;
            advance_rip = false;
        }
    }

    ApExitOutcome {
        advance_rip,
        custom_next_rip: None,
    }
}
