use core::sync::atomic::Ordering;

use cranos_runtime::kernel_svm_smp_uefi_hotpath::SerialChunkBuf;

use super::super::slots::ExitStat;
use super::super::vcpu::VcpuSliceResult;
use super::slice::{LoopAction, SliceCtx};
use crate::svm::{SAVE_RAX, SAVE_RIP, pending_device_irq, rd_u64, wr_u64};

impl SliceCtx<'_, '_> {
    #[inline(always)]
    pub(super) fn handle_ioio(&mut self, exit_info1: u64, exit_info2: u64) -> LoopAction {
        let v = self.v;
        let vcpu_id = self.vcpu_id;
        let shared = self.shared;

        unsafe {
            self.local_exits.inc(ExitStat::Io);
            let is_in = (exit_info1 & 1) != 0;
            let is_str = (exit_info1 & (1 << 2)) != 0;
            let port = ((exit_info1 >> 16) & 0xFFFF) as u16;
            let width = if (exit_info1 & (1 << 6)) != 0 {
                cranos_runtime::pci_passthrough::AccessWidth::Dword
            } else if (exit_info1 & (1 << 5)) != 0 {
                cranos_runtime::pci_passthrough::AccessWidth::Word
            } else {
                cranos_runtime::pci_passthrough::AccessWidth::Byte
            };
            if is_str {
                if !is_in && port == 0x3F8 {
                    let is_rep = (exit_info1 & (1 << 3)) != 0;
                    let count = if is_rep { self.regs.rcx } else { 1 }.min(4096);
                    let mut remaining = count;
                    let mut pushed = SerialChunkBuf::new();
                    while remaining > 0 {
                        let chunk = remaining.min(256);
                        pushed.clear();
                        {
                            let mut dev = shared.devices.lock();
                            let d = &mut *dev;
                            for _ in 0..chunk {
                                if let Some(b) = shared.mem.read_u8(self.regs.rsi)
                                    && let Some(tx) =
                                        d.uart.write_port_tx(port, b, &mut d.serial_out)
                                    && shared.gpu_service_ctrl
                                {
                                    let _ = pushed.push(tx);
                                }
                                self.regs.rsi = self.regs.rsi.wrapping_add(1);
                            }
                        }
                        if !pushed.is_empty() {
                            crate::gpu_bridge::push_service_serial(pushed.as_slice());
                        }
                        remaining -= chunk;
                    }
                    if is_rep {
                        self.regs.rcx = self.regs.rcx.saturating_sub(count);
                    }
                }
            } else {
                let rax = rd_u64(v, SAVE_RAX);
                let byte = (rax & 0xFF) as u8;
                // Fast lock-free path for high-frequency 8259A PIC EOI / slave writes,
                // status reads, and port 0x80 io_delay probes so vCPUs never contend on
                // `shared.devices.lock()` for no-op port accesses.
                if is_in && (port == 0x20 || port == 0xA0 || port == 0xA1 || port == 0x80) {
                    let mask = width.mask() as u64;
                    wr_u64(v, SAVE_RAX, rax & !mask);
                } else if !is_in
                    && ((port == 0x20 && (byte & 0x10) == 0)
                        || port == 0xA0
                        || port == 0xA1
                        || port == 0x80)
                {
                    // Non-ICW 8259A EOI / slave PIC / port 0x80 io_delay: no state change.
                } else {
                    let mut pushed_byte: Option<u8> = None;
                    {
                        let mut dev = shared.devices.lock();
                        dev.io_exits = dev.io_exits.saturating_add(1);
                        if is_in {
                            let val = if let Some(pci_val) =
                                dev.pci_rt.as_ref().and_then(|pci| pci.io_read(port, width))
                            {
                                pci_val as u64
                            } else if port == 0x40 {
                                dev.pit.read(core::arch::x86_64::_rdtsc()) as u64
                            } else if port == 0x21 {
                                dev.pic_imr as u64
                            } else {
                                dev.uart.read_port(port)
                            };
                            let mask = width.mask() as u64;
                            wr_u64(v, SAVE_RAX, (rax & !mask) | (val & mask));
                        } else {
                            if (port == 0x064 && byte == 0xFE)
                                || (port == 0x0CF9 && (byte & 0x04) != 0)
                            {
                                dev.shutdown = Some(0);
                                shared.stop.store(true, Ordering::Release);
                                shared.wake_all_aps();
                                return LoopAction::Break(VcpuSliceResult::Exited);
                            }
                            let pci_handled = if let Some(pci) = dev.pci_rt.as_mut() {
                                let prev_syncs = pci.npt_sync_count();
                                let mut npt_guard = shared.npt.lock();
                                let res = if let Some(npt) = npt_guard.as_mut() {
                                    pci.io_write(port, width, rax as u32, npt, || {
                                        shared.leave_old_pages_from(
                                            vcpu_id,
                                            v,
                                            1,
                                            &mut self.vmcb_clean,
                                            &mut self.local_npt_gen,
                                        );
                                    })
                                } else {
                                    Ok(false)
                                };
                                if pci.npt_sync_count() != prev_syncs {
                                    if shared.gpu_service_ctrl {
                                        crate::gpu_bridge::update_service_bar1(
                                            pci.primary_bar1_mapping(),
                                        );
                                    } else if shared.direct_gpu {
                                        crate::gpu_bridge::update_direct_gpu_bar1(
                                            pci.primary_bar1_mapping(),
                                            false,
                                        );
                                    }
                                }
                                res.unwrap_or(false)
                            } else {
                                false
                            };
                            if pci_handled {
                                // Handled by PCI Type-1 passthrough bus.
                            } else if port == 0x43 {
                                dev.pit.control(byte, core::arch::x86_64::_rdtsc());
                                shared.note_pit(&dev, vcpu_id, self.local_exits);
                            } else if port == 0x40 {
                                dev.pit.write(byte, core::arch::x86_64::_rdtsc());
                                shared.note_pit(&dev, vcpu_id, self.local_exits);
                            } else if port == 0x20 {
                                if (byte & 0x10) != 0 {
                                    dev.pic_icw_step = 1;
                                    dev.pic_has_icw4 = (byte & 1) != 0;
                                    shared.note_pit(&dev, vcpu_id, self.local_exits);
                                }
                            } else if port == 0x21 {
                                match dev.pic_icw_step {
                                    1 => {
                                        dev.pic_vec_base = byte & 0xF8;
                                        dev.pic_icw_step = 2;
                                    }
                                    2 => dev.pic_icw_step = if dev.pic_has_icw4 { 3 } else { 0 },
                                    3 => dev.pic_icw_step = 0,
                                    _ => dev.pic_imr = byte,
                                }
                                shared.note_pit(&dev, vcpu_id, self.local_exits);
                                let mut peek = dev.next_device_irq;
                                if pending_device_irq(&dev.mmio_bus, dev.pic_imr, &mut peek)
                                    .is_some()
                                {
                                    shared.vcpu0_dev_irq_hint.store(true, Ordering::SeqCst);
                                    shared.wake_vcpu0(vcpu_id, self.local_exits);
                                }
                            } else {
                                let d = &mut *dev;
                                if let Some(tx) =
                                    d.uart.write_port_tx(port, byte, &mut d.serial_out)
                                    && shared.gpu_service_ctrl
                                {
                                    pushed_byte = Some(tx);
                                }
                            }
                        }
                    }
                    if let Some(b) = pushed_byte {
                        crate::gpu_bridge::push_service_serial(&[b]);
                    }
                }
            }
            wr_u64(v, SAVE_RIP, exit_info2);
        }
        LoopAction::Continue
    }
}
