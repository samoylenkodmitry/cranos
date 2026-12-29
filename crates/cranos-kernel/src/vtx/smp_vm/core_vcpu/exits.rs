use alloc::format;
use alloc::string::String;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::vtx_ept::{
    MSR_IA32_APIC_BASE, MSR_IA32_EFER, MSR_IA32_PAT, MsrAccessKind, MsrExitInfo, VmcsField,
    advance_guest_rip,
};
use cranos_runtime::vtx_mmio::{
    INTR_BLOCK_STI, RFLAGS_IF_BIT, apply_mmio_load, decode_mmio_insn, extract_mmio_store,
};
use cranos_runtime::vtx_smp_huge::{VTX_LAPIC_MMIO_BASE, VtxSmpGuest, VtxVirtualLapic};
use cranos_runtime::vtx_virtio_dual_os::VtxVirtioModernBus;

use super::super::super::vmx_ops::{vmread, vmwrite};
use super::lifecycle::ParallelSmpCoreVcpu;
use crate::cpu;
use crate::sync::SpinMutex;

impl ParallelSmpCoreVcpu {
    pub(super) fn handle_smp_msr_exit(&mut self, apic_id: u8, msr_info: MsrExitInfo) {
        match msr_info.kind {
            MsrAccessKind::Rdmsr => {
                let val = match msr_info.msr {
                    MSR_IA32_EFER => unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0),
                    MSR_IA32_PAT => unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(0),
                    MSR_IA32_APIC_BASE => {
                        VTX_LAPIC_MMIO_BASE | 0x800 | if apic_id == 0 { 0x100 } else { 0 }
                    }
                    _ => 0,
                };
                let (lo, hi) = MsrExitInfo::split_msr_value(val);
                self.regs.rax = lo;
                self.regs.rdx = hi;
            }
            MsrAccessKind::Wrmsr => {
                let val = msr_info.write_value.unwrap_or(0);
                if msr_info.msr == MSR_IA32_EFER {
                    let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, val) };
                } else if msr_info.msr == MSR_IA32_PAT {
                    let _ = unsafe { vmwrite(VmcsField::GuestIa32Pat, val) };
                }
            }
        }
    }

    pub(super) fn handle_smp_ept_violation(
        &mut self,
        apic_id: u8,
        guest_rip: u64,
        smp: &SpinMutex<VtxSmpGuest>,
        vmod_bus: Option<&SpinMutex<VtxVirtioModernBus>>,
    ) -> Result<(), String> {
        let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
        let mut insn_buf = [0u8; 15];
        let n = self.read_shared_ram_insn(guest_rip, &mut insn_buf);
        let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
            format!("vCPU {apic_id} MMIO decode failed rip={guest_rip:#x} gpa={gpa:#x}: {err:?}")
        })?;
        if VtxVirtualLapic::contains_gpa(gpa) {
            let off = gpa - VTX_LAPIC_MMIO_BASE;
            if access.is_write {
                let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                let written = extract_mmio_store(reg_val, &access) as u32;
                let _ = smp.lock().mmio_write(apic_id, off, written);
            } else {
                let val = u64::from(smp.lock().mmio_read(apic_id, off));
                if let Some(reg) = access.reg {
                    let old = self.regs.read_mmio_reg(reg);
                    self.regs
                        .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                }
            }
        } else if let Some(bus_lock) = vmod_bus {
            let ram_hpa = self.shared_ram_hpa;
            let ram_len = self.shared_ram_bytes;
            let mut read_gpa = |g: u64, dst: &mut [u8]| -> bool {
                let s = g as usize;
                if s.checked_add(dst.len()).is_none_or(|e| e > ram_len) {
                    return false;
                }
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        (ram_hpa + g) as *const u8,
                        dst.as_mut_ptr(),
                        dst.len(),
                    );
                }
                true
            };
            let mut write_gpa = |g: u64, src: &[u8]| -> bool {
                let s = g as usize;
                if s.checked_add(src.len()).is_none_or(|e| e > ram_len) {
                    return false;
                }
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        src.as_ptr(),
                        (ram_hpa + g) as *mut u8,
                        src.len(),
                    );
                }
                true
            };
            let mut bus = bus_lock.lock();
            if !bus.contains_gpa(gpa) {
                return Err(format!(
                    "vCPU {apic_id} unexpected EPT violation gpa={gpa:#x} rip={guest_rip:#x}"
                ));
            }
            if access.is_write {
                let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                let written = extract_mmio_store(reg_val, &access) as u32;
                let delivs = bus.mmio_write(
                    gpa,
                    access.width.bytes(),
                    written,
                    true,
                    &mut read_gpa,
                    &mut write_gpa,
                );
                drop(bus);
                for deliv in delivs.into_iter().flatten() {
                    if let Some(target) = smp.lock().vcpu_mut(deliv.dest_apic_id) {
                        target.lapic.latch_vector(deliv.vector);
                    }
                }
            } else {
                let val = u64::from(bus.mmio_read(gpa));
                if let Some(reg) = access.reg {
                    let old = self.regs.read_mmio_reg(reg);
                    self.regs
                        .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                }
            }
        } else {
            return Err(format!(
                "vCPU {apic_id} unexpected EPT violation gpa={gpa:#x} rip={guest_rip:#x}"
            ));
        }
        let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32)
            .ok_or_else(|| format!("vCPU {apic_id} invalid MMIO insn_len"))?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
        Ok(())
    }

    pub(super) fn handle_smp_hlt(
        &mut self,
        apic_id: u8,
        guest_rip: u64,
        inst_len: u32,
        smp: &SpinMutex<VtxSmpGuest>,
        abort: &AtomicBool,
        pending_vec: &mut Option<u8>,
    ) -> Result<(), String> {
        let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
        if (rflags & RFLAGS_IF_BIT) == 0 {
            return Err(format!(
                "vCPU {apic_id} halted with IF=0 before DONE VMCALL at rip={guest_rip:#x}"
            ));
        }
        let next_rip = advance_guest_rip(guest_rip, inst_len)
            .ok_or_else(|| format!("vCPU {apic_id} invalid HLT inst_len={inst_len}"))?;
        unsafe {
            vmwrite(VmcsField::GuestRip, next_rip)
                .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
            // HLT retires any preceding STI shadow so the wake vector injects cleanly.
            let is = vmread(VmcsField::GuestInterruptibilityState).unwrap_or(0);
            let _ = vmwrite(
                VmcsField::GuestInterruptibilityState,
                is & !u64::from(INTR_BLOCK_STI),
            );
        }
        if pending_vec.is_some() {
            return Ok(());
        }
        smp.lock().mark_halted(apic_id);
        let wait_t0 = cpu::now_nanos();
        loop {
            if let Some(vec) = smp.lock().pop_pending_irq(apic_id) {
                *pending_vec = Some(vec);
                break;
            }
            if abort.load(Ordering::Acquire) {
                return Err(format!("vCPU {apic_id} aborted during HLT wait"));
            }
            if cpu::now_nanos().saturating_sub(wait_t0) > 3_000_000_000 {
                return Err(format!(
                    "vCPU {apic_id} timed out waiting in HLT for cross-vCPU IPI"
                ));
            }
            core::hint::spin_loop();
        }
        Ok(())
    }
}
