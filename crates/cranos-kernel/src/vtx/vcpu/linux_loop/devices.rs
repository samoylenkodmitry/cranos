use alloc::format;
use alloc::string::String;
use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{
    IoAccessSize, IoDirection, IoExitInfo, VmcsField, advance_guest_rip,
};
use cranos_runtime::vtx_mmio::{apply_mmio_load, decode_mmio_insn, extract_mmio_store};
use cranos_runtime::vtx_virtio::{VtxBlkStorage, VtxVirtioBlk};

use crate::vtx::vcpu::lifecycle::VtxVcpu;
use crate::vtx::vmx_ops::{vmread, vmwrite};

impl VtxVcpu {
    pub(in crate::vtx) fn dispatch_virtio_mmio<S: VtxBlkStorage>(
        &mut self,
        virtio: &mut VtxVirtioBlk<S>,
        bus: &mut VtxDeviceBus,
        gpa: u64,
        guest_rip: u64,
    ) -> Result<bool, String> {
        if !virtio.contains_gpa(gpa) {
            return Ok(false);
        }
        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let mut insn_buf = [0u8; 15];
        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
        let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
            format!("VirtIO MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}")
        })?;
        let off = gpa - virtio.mmio_base();
        let width = access.width.bytes() as u8;
        if access.is_write {
            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
            let written = extract_mmio_store(reg_val, &access) as u32;
            let eff = virtio.mmio_write(off, width, written);
            bus.set_ioapic_irq(virtio.gsi(), eff.irq_level);
            if eff.notify_queue == Some(0) {
                let qres = virtio.process_queue(
                    |g, d| self.read_guest_gpa_slice(g, d),
                    |g, s| self.write_guest_gpa_slice(g, s),
                );
                bus.set_ioapic_irq(virtio.gsi(), qres.irq_level);
            }
        } else {
            let val = u64::from(virtio.mmio_read(off, width));
            if let Some(reg) = access.reg {
                let old = self.regs.read_mmio_reg(reg);
                self.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
            }
        }
        let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32).ok_or_else(|| {
            format!(
                "invalid decoded VirtIO MMIO insn_len={} at rip={guest_rip:#x}",
                access.insn_len
            )
        })?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"))?;
        Ok(true)
    }

    pub(in crate::vtx) fn dispatch_device_pio(&mut self, bus: &mut VtxDeviceBus, io: IoExitInfo) {
        let width: u8 = match io.size {
            IoAccessSize::Byte1 => 1,
            IoAccessSize::Word2 => 2,
            IoAccessSize::Dword4 => 4,
        };
        match io.direction {
            IoDirection::Out => {
                if !io.is_string {
                    let mask = match io.size {
                        IoAccessSize::Byte1 => 0xFF,
                        IoAccessSize::Word2 => 0xFFFF,
                        IoAccessSize::Dword4 => 0xFFFF_FFFF,
                    };
                    bus.pio_out(io.port, width, (self.regs.rax & mask) as u32);
                }
            }
            IoDirection::In => {
                let val = u64::from(bus.pio_in(io.port, width));
                match io.size {
                    IoAccessSize::Byte1 => {
                        self.regs.rax = (self.regs.rax & !0xFF) | (val & 0xFF);
                    }
                    IoAccessSize::Word2 => {
                        self.regs.rax = (self.regs.rax & !0xFFFF) | (val & 0xFFFF);
                    }
                    IoAccessSize::Dword4 => {
                        self.regs.rax = val & 0xFFFF_FFFF;
                    }
                }
            }
        }
    }

    pub(in crate::vtx) fn dispatch_device_mmio(
        &mut self,
        bus: &mut VtxDeviceBus,
        gpa: u64,
        guest_rip: u64,
    ) -> Result<bool, String> {
        if !bus.handles_mmio(gpa) {
            return Ok(false);
        }
        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let mut insn_buf = [0u8; 15];
        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
        let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
            format!("device MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}")
        })?;
        let width = access.width.bytes() as u8;
        if access.is_write {
            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
            let written = extract_mmio_store(reg_val, &access);
            if !bus.mmio_write(gpa, width, written) {
                return Ok(false);
            }
        } else {
            let Some(val) = bus.mmio_read(gpa, width) else {
                return Ok(false);
            };
            if let Some(reg) = access.reg {
                let old = self.regs.read_mmio_reg(reg);
                self.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
            }
        }
        let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32).ok_or_else(|| {
            format!(
                "invalid decoded device MMIO insn_len={} at rip={guest_rip:#x}",
                access.insn_len
            )
        })?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"))?;
        Ok(true)
    }
}
