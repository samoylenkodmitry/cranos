use cranos_runtime::virtual_e1000::VIRTUAL_E1000_IO_SIZE;

use crate::svm_uefi::api::{Boot, Guest};
use crate::svm_uefi::device_events::{
    NvmeIrqCtx, apply_e1000_irq, forward_e1000_tx_frame, is_cfc_e1000_write, sync_e1000_pci_write,
};
use crate::svm_uefi::disks::SharedNvmeMem;
use crate::svm_uefi::guest_exits::io_ports::{clock_zone, uefi_io_read, uefi_io_write};

impl Guest<'_> {
    pub(super) fn read_io_port(&self, b: &mut Boot, port: u16, width: u8, io_now: u64) -> u32 {
        let Boot {
            ref mut exec,
            ref mut apics,
            ..
        } = *b;
        let exec = &mut **exec;
        let e1000_io = exec.pci.e1000_io_bar();
        if e1000_io != 0
            && (e1000_io..e1000_io.saturating_add(VIRTUAL_E1000_IO_SIZE)).contains(&port)
        {
            let off = port - e1000_io;
            let shift = ((off & 3) * 8) as u32;
            let v = exec.e1000.io_read32(off) >> shift;
            apply_e1000_irq(&mut exec.pci, &mut exec.e1000, &mut exec.ioapic, apics);
            v
        } else {
            uefi_io_read(
                port,
                width,
                io_now,
                clock_zone(self.cfg.role),
                &mut exec.uart,
                &mut exec.cmos,
                &mut exec.fw_cfg,
                &mut exec.pci,
                &mut exec.vbe,
                &exec.acpi_pm,
                &mut exec.legacy,
            )
        }
    }

    pub(super) fn write_io_port(
        &mut self,
        b: &mut Boot,
        port: u16,
        width: u8,
        val: u32,
        io_now: u64,
    ) -> bool {
        let exits = self.exits;
        let win_binding = self.win_binding;
        let Guest {
            ref mut agent_host,
            ref mut debug_out,
            ref mut net_lease,
            ref mut net_recovery,
            ref mut nvme_trace,
            ref mut serial_out,
            ..
        } = *self;
        let vm_id = b.vm_id;
        let Boot {
            ref mut npt,
            ref guest_mem,
            ref mut exec,
            ref mut apics,
            ref fb_frames,
            ..
        } = *b;
        let exec = &mut **exec;
        let e1000_io = exec.pci.e1000_io_bar();
        if e1000_io != 0
            && (e1000_io..e1000_io.saturating_add(VIRTUAL_E1000_IO_SIZE)).contains(&port)
        {
            let mut e1000_mem = SharedNvmeMem {
                npt,
                mem: guest_mem,
                vm_id,
            };
            let mut lease_lost = false;
            exec.e1000
                .io_write32(port - e1000_io, val, &mut e1000_mem, |frame| {
                    if forward_e1000_tx_frame(
                        frame,
                        &mut exec.eth_bridge,
                        agent_host,
                        win_binding,
                        net_lease,
                        net_recovery,
                        io_now,
                    ) {
                        lease_lost = true;
                    }
                });
            if lease_lost {
                exec.e1000.set_link_up(false);
            }
            apply_e1000_irq(&mut exec.pci, &mut exec.e1000, &mut exec.ioapic, apics);
            false
        } else {
            let remapped = uefi_io_write(
                port,
                width,
                val,
                &mut exec.uart,
                serial_out,
                debug_out,
                &mut exec.cmos,
                &mut exec.fw_cfg,
                &mut exec.pci,
                &mut exec.vbe,
                &mut exec.acpi_pm,
                &mut exec.legacy,
                npt,
                guest_mem,
                vm_id,
                &mut b.bochs_fb_gpa,
                fb_frames,
            );
            if is_cfc_e1000_write(&exec.pci, port) {
                let mut e1000_mem = SharedNvmeMem {
                    npt,
                    mem: guest_mem,
                    vm_id,
                };
                sync_e1000_pci_write(
                    &mut exec.pci,
                    &mut exec.e1000,
                    &mut exec.eth_bridge,
                    agent_host,
                    win_binding,
                    net_lease,
                    net_recovery,
                    io_now,
                    &mut e1000_mem,
                    &mut exec.ioapic,
                    apics,
                );
            } else {
                NvmeIrqCtx {
                    pci: &mut exec.pci,
                    nvme: &mut exec.nvme,
                    xhci: &mut exec.xhci,
                    ioapic: &mut exec.ioapic,
                    apics,
                    nvme_trace,
                    exits,
                }
                .after_cfc_write(port, width, val);
            }
            remapped
        }
    }
}
