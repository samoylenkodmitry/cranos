use crate::ring0;
use alloc::format;
use alloc::string::String;
use cranos_runtime::vlapic::{
    APIC_BASE_EN, APIC_BASE_EXTD, IcrAction, X2APIC_MSR_BASE, X2APIC_MSR_END,
};
use cranos_runtime::vtx_ept::{
    CR0_PG, CR4_VMXE, DEFAULT_GUEST_PAT, EFER_LMA, EFER_LME, MSR_IA32_APIC_BASE, MSR_IA32_EFER,
    MSR_IA32_MISC_ENABLE, MSR_IA32_PAT, MSR_IA32_TSC, VmcsField, VmxCapabilities,
};

use super::super::super::vcpu::VtxVcpu;
use super::super::super::vmx_ops::{vmread, vmwrite};
use super::super::devices::VtxOvmfDevices;

pub(super) fn handle_cpuid(vcpu: &mut VtxVcpu) {
    let leaf = vcpu.regs.rax as u32;
    let sub = vcpu.regs.rcx as u32;
    let (mut a, mut b, mut c, mut d) = ring0::cpuid_read(leaf, sub);
    match leaf {
        0x0000_0001 => {
            // Single-vCPU UP topology; mask MONITOR(3), VMX(5), PDCM(15),
            // PCID(17), XSAVE(26), OSXSAVE(27) so OVMF never needs XSETBV.
            b &= 0x0000_FFFF;
            c = (c | (1 << 31))
                & !((1 << 3) | (1 << 5) | (1 << 15) | (1 << 17) | (1 << 26) | (1 << 27));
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

pub(super) fn handle_rdmsr(
    vcpu: &mut VtxVcpu,
    dev: &mut VtxOvmfDevices,
    now_tsc: u64,
    host_ucode_rev: u64,
) {
    let msr = vcpu.regs.rcx as u32;
    let val = match msr {
        MSR_IA32_TSC => now_tsc,
        MSR_IA32_EFER => unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0),
        MSR_IA32_PAT => unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(DEFAULT_GUEST_PAT),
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

pub(super) fn handle_wrmsr(vcpu: &mut VtxVcpu, dev: &mut VtxOvmfDevices, now_tsc: u64) {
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
            dev.apic_base = (val & !0xFFF) | (val & (APIC_BASE_EN | APIC_BASE_EXTD | (1 << 8)));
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

pub(super) fn handle_cr_access(
    vcpu: &mut VtxVcpu,
    dev: &mut VtxOvmfDevices,
    caps: VmxCapabilities,
    qual: u64,
    guest_rip: u64,
    now_tsc: u64,
) -> Result<(), String> {
    let cr_num = (qual & 0xF) as u8;
    let access_type = ((qual >> 4) & 0x3) as u8;
    let gpr = ((qual >> 8) & 0xF) as u8;
    match (cr_num, access_type) {
        (0, 0) => {
            let raw_val = vcpu.uefi_read_gpr_by_index(gpr);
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
            vcpu.uefi_write_gpr_by_index(gpr, (cur & !((1u64 << 30) | (1u64 << 29))) | sh);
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
    Ok(())
}
