use cranos_runtime::kernel_svm_smp_uefi_hotpath::SerialChunkBuf;

use super::super::super::hw::*;
use super::super::super::hypercalls::*;
use super::super::state::{StepOutcome, VmExecState};

impl VmExecState<'_> {
    pub(in super::super) fn handle_exit_ioio(&mut self, dedicated_ap: bool) -> StepOutcome {
        let v = self.pages.vmcb_pa;
        self.io_exits = self.io_exits.saturating_add(1);
        self.record_service_exit(dedicated_ap, ServiceExitStat::Io);
        let is_in = (self.exit_info1 & 1) != 0;
        let is_str = (self.exit_info1 & (1 << 2)) != 0;
        let port = ((self.exit_info1 >> 16) & 0xFFFF) as u16;
        if is_str {
            if !is_in && port == 0x3F8 {
                let is_rep = (self.exit_info1 & (1 << 3)) != 0;
                let count = if is_rep { self.regs.rcx } else { 1 }.min(4096);
                let mut pushed = SerialChunkBuf::new();
                for _ in 0..count {
                    if let Some(b) = unsafe { self.mem.read_u8(self.regs.rsi) }
                        && let Some(tx) = self.uart.write_port_tx(port, b, &mut self.serial_out)
                        && self.gpu_service_ctrl
                    {
                        let _ = pushed.push(tx);
                        if pushed.is_full() {
                            crate::gpu_bridge::push_service_serial(pushed.as_slice());
                            pushed.clear();
                        }
                    }
                    self.regs.rsi = self.regs.rsi.wrapping_add(1);
                }
                if !pushed.is_empty() {
                    crate::gpu_bridge::push_service_serial(pushed.as_slice());
                }
                if is_rep {
                    self.regs.rcx = self.regs.rcx.saturating_sub(count);
                }
            }
        } else {
            let rax = unsafe { rd_u64(v, SAVE_RAX) };
            let access_width = if (self.exit_info1 & (1 << 6)) != 0 {
                cranos_runtime::pci_passthrough::AccessWidth::Dword
            } else if (self.exit_info1 & (1 << 5)) != 0 {
                cranos_runtime::pci_passthrough::AccessWidth::Word
            } else {
                cranos_runtime::pci_passthrough::AccessWidth::Byte
            };
            if is_in {
                let val = if let Some(pci_val) = self
                    .pci_rt
                    .as_ref()
                    .and_then(|pci| pci.io_read(port, access_width))
                {
                    pci_val as u64
                } else if self.timed && port == 0x40 {
                    self.pit.read(unsafe { core::arch::x86_64::_rdtsc() }) as u64
                } else if port == 0x21 {
                    self.pic_imr as u64
                } else if port == 0x20 {
                    0
                } else {
                    self.uart.read_port(port)
                };
                let mask = access_width.mask() as u64;
                unsafe { wr_u64(v, SAVE_RAX, (rax & !mask) | (val & mask)) };
            } else {
                let byte = (rax & 0xFF) as u8;
                if (port == 0x064 && byte == 0xFE) || (port == 0x0CF9 && (byte & 0x04) != 0) {
                    unsafe { wr_u64(v, SAVE_RIP, self.exit_info2) };
                    return StepOutcome::Exit;
                }
                let pci_handled = if let (Some(pci), Some(npt)) =
                    (self.pci_rt.as_mut(), self.dynamic_npt.as_mut())
                {
                    let vmcb_clean = &mut self.vmcb_clean;
                    let prev_syncs = pci.npt_sync_count();
                    match pci.io_write(port, access_width, rax as u32, npt, || unsafe {
                        wr_u8(v, VMCB_TLB_CONTROL, 1);
                        *vmcb_clean &= !VMCB_CLEAN_NP;
                    }) {
                        Ok(handled) => {
                            if self.gpu_service_ctrl && pci.npt_sync_count() != prev_syncs {
                                crate::gpu_bridge::update_service_bar1(pci.primary_bar1_mapping());
                            } else if self.direct_gpu && pci.npt_sync_count() != prev_syncs {
                                crate::gpu_bridge::update_direct_gpu_bar1(
                                    pci.primary_bar1_mapping(),
                                    !dedicated_ap,
                                );
                            }
                            handled
                        }
                        Err(_) => return StepOutcome::Exit,
                    }
                } else {
                    false
                };
                if pci_handled {
                    // Handled by PCI Type-1 passthrough bus.
                } else if self.timed && port == 0x43 {
                    self.pit
                        .control(byte, unsafe { core::arch::x86_64::_rdtsc() });
                } else if self.timed && port == 0x40 {
                    self.pit
                        .write(byte, unsafe { core::arch::x86_64::_rdtsc() });
                } else if port == 0x20 && (byte & 0x10) != 0 {
                    self.pic_icw_step = 1;
                    self.pic_has_icw4 = (byte & 1) != 0;
                } else if port == 0x21 {
                    match self.pic_icw_step {
                        1 => {
                            self.pic_vec_base = byte & 0xF8;
                            self.pic_icw_step = 2;
                        }
                        2 => self.pic_icw_step = if self.pic_has_icw4 { 3 } else { 0 },
                        3 => self.pic_icw_step = 0,
                        _ => self.pic_imr = byte,
                    }
                } else if let Some(tx) = self.uart.write_port_tx(port, byte, &mut self.serial_out)
                    && self.gpu_service_ctrl
                {
                    crate::gpu_bridge::push_service_serial(&[tx]);
                }
            }
        }
        unsafe { wr_u64(v, SAVE_RIP, self.exit_info2) };
        StepOutcome::Continue
    }
}
