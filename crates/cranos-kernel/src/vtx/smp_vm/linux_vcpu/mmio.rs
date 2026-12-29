use alloc::format;
use alloc::string::String;

use cranos_runtime::vtx_ept::{VmcsField, advance_guest_rip};
use cranos_runtime::vtx_mmio::{apply_mmio_load, decode_mmio_insn, extract_mmio_store};
use cranos_runtime::vtx_pci_smp_linux::{VTX_IOAPIC_MMIO_BASE, VtxVirtualIoapic};
use cranos_runtime::vtx_smp_huge::{VTX_LAPIC_MMIO_BASE, VtxVirtualLapic};

use super::super::super::vmx_ops::{vmread, vmwrite};
use super::super::core_vcpu::ParallelSmpCoreVcpu;
use super::cpuid_pio::SmpVcpuCtx;

impl ParallelSmpCoreVcpu {
    pub(super) fn handle_linux_smp_ept_violation(
        &mut self,
        ctx: &SmpVcpuCtx<'_>,
        guest_rip: u64,
    ) -> Result<(), String> {
        let apic_id = ctx.apic_id;
        let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let mut insn_buf = [0u8; 15];
        let n = ctx
            .sparse
            .read_gva_slice(guest_cr3, guest_rip, &mut insn_buf);
        let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
            format!(
                "vCPU {apic_id} MMIO decode failed rip={guest_rip:#x} gpa={gpa:#x} n={n}: {err:?}"
            )
        })?;
        let width = access.width.bytes() as u8;

        if VtxVirtualLapic::contains_gpa(gpa) {
            let off = gpa - VTX_LAPIC_MMIO_BASE;
            if access.is_write {
                let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                let written = extract_mmio_store(reg_val, &access) as u32;
                let _ = ctx.smp.lock().mmio_write(apic_id, off, written);
            } else {
                let val = u64::from(ctx.smp.lock().mmio_read(apic_id, off));
                if let Some(reg) = access.reg {
                    let old = self.regs.read_mmio_reg(reg);
                    self.regs
                        .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                }
            }
        } else {
            let mut d = ctx.devs.lock();
            if d.blk.contains_gpa(gpa) {
                let off = gpa - d.blk.mmio_base();
                if access.is_write {
                    let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                    let written = extract_mmio_store(reg_val, &access) as u32;
                    let eff = d.blk.mmio_write(off, width, written);
                    let gsi = d.blk.gsi();
                    d.bus.set_ioapic_irq(gsi, eff.irq_level);
                    if eff.notify_queue.is_some() {
                        let res = d.blk.process_queue(
                            |g, dst| ctx.sparse.read_gpa(g, dst),
                            |g, src| ctx.sparse.write_gpa(g, src),
                        );
                        let lvl = res.irq_level || d.blk.irq_asserted();
                        d.bus.set_ioapic_irq(gsi, lvl);
                    }
                } else {
                    let val = u64::from(d.blk.mmio_read(off, width));
                    if let Some(reg) = access.reg {
                        let old = self.regs.read_mmio_reg(reg);
                        self.regs
                            .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                    }
                }
            } else if d.balloon.contains_gpa(gpa) {
                d.balloon_mmio_accesses = d.balloon_mmio_accesses.saturating_add(1);
                let off = gpa - d.balloon.mmio_base();
                if access.is_write {
                    let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                    let written = extract_mmio_store(reg_val, &access) as u32;
                    let eff = d.balloon.mmio_write(off, width, written);
                    let gsi = d.balloon.gsi();
                    d.bus.set_ioapic_irq(gsi, eff.irq_level);
                } else {
                    let val = u64::from(d.balloon.mmio_read(off, width));
                    if let Some(reg) = access.reg {
                        let old = self.regs.read_mmio_reg(reg);
                        self.regs
                            .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                    }
                }
            } else if VtxVirtualIoapic::contains_gpa(gpa) {
                let off = gpa - VTX_IOAPIC_MMIO_BASE;
                if access.is_write {
                    let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                    let written = extract_mmio_store(reg_val, &access) as u32;
                    d.ioapic.mmio_write(off, written);
                } else {
                    let val = u64::from(d.ioapic.mmio_read(off));
                    if let Some(reg) = access.reg {
                        let old = self.regs.read_mmio_reg(reg);
                        self.regs
                            .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                    }
                }
            } else if d.ecam.contains_gpa(gpa) {
                let off = gpa - d.ecam.base_gpa();
                if access.is_write {
                    let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                    let written = extract_mmio_store(reg_val, &access) as u32;
                    d.ecam.mmio_write(off, width, written);
                } else {
                    let val = u64::from(d.ecam.mmio_read(off, width));
                    if let Some(reg) = access.reg {
                        let old = self.regs.read_mmio_reg(reg);
                        self.regs
                            .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                    }
                }
            } else if d.bus.handles_mmio(gpa) {
                if access.is_write {
                    let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                    let written = extract_mmio_store(reg_val, &access);
                    d.bus.mmio_write(gpa, width, written);
                } else {
                    let val = d.bus.mmio_read(gpa, width).unwrap_or(0);
                    if let Some(reg) = access.reg {
                        let old = self.regs.read_mmio_reg(reg);
                        self.regs
                            .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                    }
                }
            } else if !access.is_write
                && let Some(reg) = access.reg
            {
                // Gracefully ignore unmapped probe MMIO (e.g. legacy virtio slots) by returning 0!
                let old = self.regs.read_mmio_reg(reg);
                self.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, 0, &access));
            }
        }

        let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32)
            .ok_or_else(|| format!("vCPU {apic_id} invalid MMIO insn_len"))?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
        Ok(())
    }
}
