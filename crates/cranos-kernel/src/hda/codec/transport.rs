use core::sync::atomic::{Ordering, fence};

use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::HdaConnList;

use crate::cpu;

use super::super::regs::{
    REG_CORBWP, REG_ICS, REG_ICW, REG_IRR, REG_RIRBSTS, REG_RIRBWP, mmio_r16, mmio_r32, mmio_w8,
    mmio_w16, mmio_w32,
};
use super::controller::HdaController;

impl HdaController {
    fn send_verb_imm(&self, cmd: u32) -> Option<u32> {
        let deadline = cpu::now_nanos() + 10_000_000;
        while (mmio_r16(self.bar0, REG_ICS) & 1) != 0 {
            if cpu::now_nanos() >= deadline {
                return None;
            }
            core::hint::spin_loop();
        }
        // Clear IRV (write 1 to bit 1)
        mmio_w16(self.bar0, REG_ICS, 0x02);
        mmio_w32(self.bar0, REG_ICW, cmd);
        mmio_w16(self.bar0, REG_ICS, 0x01);
        let deadline2 = cpu::now_nanos() + 10_000_000;
        loop {
            let ics = mmio_r16(self.bar0, REG_ICS);
            if (ics & 0x02) != 0 && (ics & 0x01) == 0 {
                let resp = mmio_r32(self.bar0, REG_IRR);
                mmio_w16(self.bar0, REG_ICS, 0x02);
                return Some(resp);
            }
            if cpu::now_nanos() >= deadline2 {
                return None;
            }
            core::hint::spin_loop();
        }
    }

    fn send_verb_corb(&mut self, cmd: u32) -> Option<u32> {
        let next_wp = (self.corb_wp + 1) % self.corb_entries;
        unsafe {
            (self.corb_phys as *mut u32)
                .add(next_wp)
                .write_volatile(cmd);
        }
        fence(Ordering::SeqCst);
        self.corb_wp = next_wp;
        mmio_w16(self.bar0, REG_CORBWP, next_wp as u16);

        let deadline = cpu::now_nanos() + 12_000_000;
        loop {
            let hw_wp = (mmio_r16(self.bar0, REG_RIRBWP) as usize) % self.rirb_entries;
            if hw_wp != self.rirb_rp {
                fence(Ordering::SeqCst);
                while self.rirb_rp != hw_wp {
                    self.rirb_rp = (self.rirb_rp + 1) % self.rirb_entries;
                    let entry = unsafe {
                        let ptr = (self.rirb_phys as *const u32).add(self.rirb_rp * 2);
                        let resp = ptr.read_volatile();
                        let resp_ex = ptr.add(1).read_volatile();
                        (resp, resp_ex)
                    };
                    // Skip unsolicited responses (bit 4 in resp_ex)
                    if (entry.1 & 0x10) == 0 {
                        // Clear RINTFL/RIRBOIS so hardware/QEMU resets its RIRB response counter
                        mmio_w8(self.bar0, REG_RIRBSTS, 0x05);
                        return Some(entry.0);
                    }
                }
            }
            if cpu::now_nanos() >= deadline {
                return None;
            }
            core::hint::spin_loop();
        }
    }

    pub(in super::super) fn verb(&mut self, nid: u8, payload: u32) -> Option<u32> {
        let cmd = ((self.codec_addr as u32) << 28) | ((nid as u32) << 20) | (payload & 0xF_FFFF);
        if self.use_immediate {
            self.send_verb_imm(cmd)
        } else {
            self.send_verb_corb(cmd)
        }
    }

    pub(in super::super) fn param(&mut self, nid: u8, param: u8) -> u32 {
        self.verb(nid, 0xF0000 | (param as u32)).unwrap_or(0)
    }

    pub(super) fn conn_list(&mut self, nid: u8) -> HdaConnList {
        let raw_len = self.param(nid, 0x0E);
        let long_form = (raw_len & 0x80) != 0;
        let count = (raw_len & 0x7F) as usize;
        let mut raw_nodes = [0u16; 128];
        let step = if long_form { 2 } else { 4 };
        let mut idx = 0usize;
        while idx < count {
            let word = self.verb(nid, 0xF0200 | (idx as u32)).unwrap_or(0);
            for k in 0..step {
                if idx + k >= count {
                    break;
                }
                raw_nodes[idx + k] = if long_form {
                    ((word >> (k * 16)) & 0xFFFF) as u16
                } else {
                    ((word >> (k * 8)) & 0xFF) as u16
                };
            }
            idx += step;
        }
        HdaConnList::expand(&raw_nodes[..count], long_form)
    }

    pub(in super::super) fn set(&mut self, nid: u8, payload: u32) {
        if self.verb(nid, payload).is_some() {
            self.setup.push(nid, payload);
        }
    }
}
