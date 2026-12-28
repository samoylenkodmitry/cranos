use crate::{core_tls, idt};
use alloc::format;
use alloc::string::String;
use core::arch::asm;
use cranos_runtime::vtx_ept::{
    CR4_VMXE, DEFAULT_GUEST_PAT, EFER_LMA, EFER_LME, MSR_IA32_EFER, MSR_IA32_GS_BASE, MSR_IA32_PAT,
    MSR_IA32_SYSENTER_CS, MSR_IA32_SYSENTER_EIP, MSR_IA32_SYSENTER_ESP, VmcsHostState,
    VmxCapabilities, adjust_vmx_fixed_cr,
};

use super::guest_state::vtx_enter_guest;
use super::instr::{VmxRegion, vmxoff, vmxon};

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub(in crate::vtx) struct DescriptorTableReg {
    pub(in crate::vtx) limit: u16,
    pub(in crate::vtx) base: u64,
}

pub(in crate::vtx) struct IrqDisableGuard {
    pub(in crate::vtx) was_enabled: bool,
}

impl IrqDisableGuard {
    pub(in crate::vtx) fn acquire() -> Self {
        let rflags: u64;
        unsafe {
            asm!(
                "pushfq",
                "pop {flags}",
                "cli",
                flags = out(reg) rflags,
            );
        }
        Self {
            was_enabled: (rflags & (1 << 9)) != 0,
        }
    }

    pub(in crate::vtx) fn service_pending_interrupt(&self) {
        // Unconditionally open a two-NOP host interrupt window so any pending LAPIC vector
        // (e.g. 250 Hz timer vector 0x40 latched while Core 0 ran with IF = 0) is serviced
        // through CranOS's IDT and EOI'd instead of immediately re-triggering ExternalInterrupt.
        unsafe {
            asm!("sti", "nop", "nop", "cli", options(nomem, nostack));
        }
    }
}

impl Drop for IrqDisableGuard {
    fn drop(&mut self) {
        if self.was_enabled {
            unsafe {
                asm!("sti", options(nomem, nostack));
            }
        }
    }
}
#[inline]
pub(in crate::vtx) fn read_cr0() -> u64 {
    let val: u64;
    unsafe { asm!("mov {}, cr0", out(reg) val, options(nomem, nostack, preserves_flags)) };
    val
}

#[inline]
fn read_cr3() -> u64 {
    let val: u64;
    unsafe { asm!("mov {}, cr3", out(reg) val, options(nomem, nostack, preserves_flags)) };
    val
}

#[inline]
pub(in crate::vtx) fn read_cr4() -> u64 {
    let val: u64;
    unsafe { asm!("mov {}, cr4", out(reg) val, options(nomem, nostack, preserves_flags)) };
    val
}

#[inline]
pub(in crate::vtx) unsafe fn write_cr0(val: u64) {
    unsafe { asm!("mov cr0, {}", in(reg) val, options(nostack, preserves_flags)) };
}

#[inline]
pub(in crate::vtx) unsafe fn write_cr4(val: u64) {
    unsafe { asm!("mov cr4, {}", in(reg) val, options(nostack, preserves_flags)) };
}

#[inline]
pub(in crate::vtx) fn read_gdtr() -> DescriptorTableReg {
    let mut reg = DescriptorTableReg { limit: 0, base: 0 };
    unsafe { asm!("sgdt [{}]", in(reg) &mut reg, options(nostack, preserves_flags)) };
    reg
}

#[inline]
pub(in crate::vtx) fn read_idtr() -> DescriptorTableReg {
    let mut reg = DescriptorTableReg { limit: 0, base: 0 };
    unsafe { asm!("sidt [{}]", in(reg) &mut reg, options(nostack, preserves_flags)) };
    reg
}

#[inline]
pub(in crate::vtx) unsafe fn load_gdtr(reg: &DescriptorTableReg) {
    unsafe { asm!("lgdt [{}]", in(reg) reg, options(nostack, preserves_flags)) };
}

#[inline]
pub(in crate::vtx) unsafe fn load_idtr(reg: &DescriptorTableReg) {
    unsafe { asm!("lidt [{}]", in(reg) reg, options(nostack, preserves_flags)) };
}

fn decode_tss64_base(gdtr: &DescriptorTableReg, tr_selector: u16) -> Result<u64, String> {
    if tr_selector == 0 || (tr_selector & 0x7) != 0 {
        return Err(format!("invalid host TR selector {tr_selector:#x}"));
    }
    let offset = tr_selector as u32;
    let limit = { gdtr.limit } as u32;
    if offset + 15 > limit {
        return Err(format!(
            "host TR selector {tr_selector:#x} exceeds GDT limit {limit:#x}"
        ));
    }
    let gdt_base = { gdtr.base };
    let desc_ptr = (gdt_base + tr_selector as u64) as *const u64;
    let (low, high) = unsafe { (desc_ptr.read_unaligned(), desc_ptr.add(1).read_unaligned()) };
    let base =
        ((low >> 16) & 0x00FF_FFFF) | (((low >> 56) & 0xFF) << 24) | ((high & 0xFFFF_FFFF) << 32);
    Ok(base)
}

pub(in crate::vtx) fn capture_host_state(
    vmx_cr0: u64,
    vmx_cr4: u64,
    gdtr: &DescriptorTableReg,
    idtr: &DescriptorTableReg,
) -> Result<VmcsHostState, String> {
    let (cs, ss, ds, es, fs, gs, tr): (u16, u16, u16, u16, u16, u16, u16);
    let rsp: u64;
    unsafe {
        asm!("mov {:x}, cs", out(reg) cs, options(nomem, nostack, preserves_flags));
        asm!("mov {:x}, ss", out(reg) ss, options(nomem, nostack, preserves_flags));
        asm!("mov {:x}, ds", out(reg) ds, options(nomem, nostack, preserves_flags));
        asm!("mov {:x}, es", out(reg) es, options(nomem, nostack, preserves_flags));
        asm!("mov {:x}, fs", out(reg) fs, options(nomem, nostack, preserves_flags));
        asm!("mov {:x}, gs", out(reg) gs, options(nomem, nostack, preserves_flags));
        asm!("str {:x}", out(reg) tr, options(nomem, nostack, preserves_flags));
        asm!("mov {}, rsp", out(reg) rsp, options(nomem, nostack, preserves_flags));
    }
    let tr_base = decode_tss64_base(gdtr, tr)?;
    let fs_base = core_tls::current_fs_base();
    let gs_base = idt::safe_rdmsr_local(MSR_IA32_GS_BASE).unwrap_or(0);
    let ia32_pat = idt::safe_rdmsr_local(MSR_IA32_PAT).unwrap_or(DEFAULT_GUEST_PAT);
    let ia32_efer = idt::safe_rdmsr_local(MSR_IA32_EFER).unwrap_or(EFER_LME | EFER_LMA);
    let sysenter_cs = idt::safe_rdmsr_local(MSR_IA32_SYSENTER_CS).unwrap_or(0) as u32;
    let sysenter_esp = idt::safe_rdmsr_local(MSR_IA32_SYSENTER_ESP).unwrap_or(0);
    let sysenter_eip = idt::safe_rdmsr_local(MSR_IA32_SYSENTER_EIP).unwrap_or(0);
    let cr3 = read_cr3();
    let rip = vtx_enter_guest as *const () as u64;

    Ok(VmcsHostState {
        es_selector: es & !0x7,
        cs_selector: cs & !0x7,
        ss_selector: ss & !0x7,
        ds_selector: ds & !0x7,
        fs_selector: fs & !0x7,
        gs_selector: gs & !0x7,
        tr_selector: tr,
        cr0: vmx_cr0,
        cr3,
        cr4: vmx_cr4,
        fs_base,
        gs_base,
        tr_base,
        gdtr_base: { gdtr.base },
        idtr_base: { idtr.base },
        sysenter_cs,
        sysenter_esp,
        sysenter_eip,
        ia32_pat,
        ia32_efer,
        rsp,
        rip,
    })
}

pub(in crate::vtx) struct VmxRootGuard {
    pub(in crate::vtx) _vmxon_region: VmxRegion,
    pub(in crate::vtx) vmx_cr0: u64,
    pub(in crate::vtx) vmx_cr4: u64,
    pub(in crate::vtx) saved_cr0: u64,
    pub(in crate::vtx) saved_cr4: u64,
    pub(in crate::vtx) saved_gdtr: DescriptorTableReg,
    pub(in crate::vtx) saved_idtr: DescriptorTableReg,
    pub(in crate::vtx) vmx_active: bool,
    pub(in crate::vtx) cr_modified: bool,
}

impl VmxRootGuard {
    pub(in crate::vtx) fn enter(caps: VmxCapabilities) -> Result<Self, String> {
        let vmxon_region = VmxRegion::new(caps.vmcs_revision_id)?;
        let saved_cr0 = read_cr0();
        let saved_cr4 = read_cr4();
        let saved_gdtr = read_gdtr();
        let saved_idtr = read_idtr();
        let vmx_cr0 = adjust_vmx_fixed_cr(saved_cr0, caps.cr0_fixed0, caps.cr0_fixed1);
        let vmx_cr4 = adjust_vmx_fixed_cr(saved_cr4 | CR4_VMXE, caps.cr4_fixed0, caps.cr4_fixed1);
        let mut guard = Self {
            _vmxon_region: vmxon_region,
            vmx_cr0,
            vmx_cr4,
            saved_cr0,
            saved_cr4,
            saved_gdtr,
            saved_idtr,
            vmx_active: false,
            cr_modified: false,
        };
        unsafe {
            write_cr0(vmx_cr0);
            write_cr4(vmx_cr4);
        }
        guard.cr_modified = true;
        unsafe { vmxon(guard._vmxon_region.phys_addr()) }
            .map_err(|err| format!("pooled VMXON failed: {err:?}"))?;
        guard.vmx_active = true;
        Ok(guard)
    }
}

impl Drop for VmxRootGuard {
    fn drop(&mut self) {
        if self.vmx_active {
            let _ = unsafe { vmxoff() };
            self.vmx_active = false;
        }
        if self.cr_modified {
            unsafe {
                load_gdtr(&self.saved_gdtr);
                load_idtr(&self.saved_idtr);
                write_cr4(self.saved_cr4);
                write_cr0(self.saved_cr0);
            }
            self.cr_modified = false;
        }
    }
}
