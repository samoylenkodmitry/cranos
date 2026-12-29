use cranos_runtime::guest_acpi::ACPI_RESET_PORT;
use cranos_runtime::win_platform::{Ps2Controller, WarmResetSource};
use cranos_runtime::win_snapshot::{BinReader, BinWriter};

pub(in crate::svm_uefi) struct LegacyPcState {
    pub(in crate::svm_uefi) pic_imr_master: u8,
    pub(in crate::svm_uefi) pic_imr_slave: u8,
    pub(in crate::svm_uefi) port61: u8,
    pub(in crate::svm_uefi) a20_port92: u8,
    pub(in crate::svm_uefi) cf9: u8,
    pub(in crate::svm_uefi) pending_reset: Option<WarmResetSource>,
    pub(in crate::svm_uefi) pit_latch: [u16; 3],
    pub(in crate::svm_uefi) pit_toggle: [bool; 3],
    pub(in crate::svm_uefi) ps2: Ps2Controller,
    pub(in crate::svm_uefi) vga_misc: u8,
    pub(in crate::svm_uefi) vga_seq_idx: u8,
    pub(in crate::svm_uefi) vga_crtc_idx: u8,
    pub(in crate::svm_uefi) vga_attr_flip: bool,
}

impl LegacyPcState {
    pub(in crate::svm_uefi) fn new() -> Self {
        Self {
            pic_imr_master: 0xFF,
            pic_imr_slave: 0xFF,
            port61: 0x00,
            a20_port92: 0x02, // A20 enabled
            cf9: 0x00,
            pending_reset: None,
            pit_latch: [0xFFFF; 3],
            pit_toggle: [false; 3],
            ps2: Ps2Controller::new(),
            vga_misc: 0x67,
            vga_seq_idx: 0,
            vga_crtc_idx: 0,
            vga_attr_flip: false,
        }
    }

    pub(in crate::svm_uefi) fn save(&self, out: &mut BinWriter) {
        out.put_raw(&[
            self.pic_imr_master,
            self.pic_imr_slave,
            self.port61,
            self.a20_port92,
            self.cf9,
        ]);
        out.put_raw(&[self.vga_misc, self.vga_seq_idx, self.vga_crtc_idx]);
        out.put_bool(self.vga_attr_flip);
        for (latch, toggle) in self.pit_latch.into_iter().zip(self.pit_toggle) {
            out.put_u16(latch);
            out.put_bool(toggle);
        }
    }

    pub(in crate::svm_uefi) fn load(
        &mut self,
        from: &mut BinReader<'_>,
    ) -> Result<(), &'static str> {
        [
            self.pic_imr_master,
            self.pic_imr_slave,
            self.port61,
            self.a20_port92,
            self.cf9,
        ] = from.take_array()?;
        [self.vga_misc, self.vga_seq_idx, self.vga_crtc_idx] = from.take_array()?;
        self.vga_attr_flip = from.take_bool()?;
        for (latch, toggle) in self.pit_latch.iter_mut().zip(&mut self.pit_toggle) {
            *latch = from.take_u16()?;
            *toggle = from.take_bool()?;
        }
        Ok(())
    }

    pub(in crate::svm_uefi) fn has_reset_request(&self) -> bool {
        self.pending_reset.is_some()
    }

    pub(in crate::svm_uefi) fn take_reset_request(&mut self) -> Option<WarmResetSource> {
        self.pending_reset.take()
    }

    pub(in crate::svm_uefi) fn read_port(&mut self, port: u16, now_ns: u64) -> u8 {
        match port {
            0x0021 => self.pic_imr_master,
            0x00A1 => self.pic_imr_slave,
            0x0040..=0x0042 => {
                let ch = (port - 0x40) as usize;
                // 1.193182 MHz PIT down-counter
                let ticks = ((u128::from(now_ns) * 1_193_182) / 1_000_000_000) as u16;
                let val = 0xFFFFu16.wrapping_sub(ticks);
                self.pit_toggle[ch] = !self.pit_toggle[ch];
                if self.pit_toggle[ch] {
                    (val & 0xFF) as u8
                } else {
                    (val >> 8) as u8
                }
            }
            0x0060 => self.ps2.read_data(),
            0x0061 => {
                // Bit 4 toggles every ~15.085 us (DRAM refresh); Bit 5 = PIT ch2 output.
                let toggle = ((now_ns / 15_085) & 1) as u8;
                (self.port61 & 0x0F) | (toggle << 4) | (1 << 5)
            }
            0x0064 => self.ps2.read_status(),
            0x0092 => self.a20_port92,
            p if p == ACPI_RESET_PORT => self.cf9,
            0x03CC => self.vga_misc,
            0x03DA => {
                self.vga_attr_flip = false;
                // Toggle retrace bits so VGA/OVMF waits never spin forever.
                if ((now_ns / 8_000_000) & 1) == 0 {
                    0x09
                } else {
                    0x00
                }
            }
            _ => 0x00,
        }
    }

    pub(in crate::svm_uefi) fn write_port(&mut self, port: u16, val: u8) {
        match port {
            0x0021 => self.pic_imr_master = val,
            0x00A1 => self.pic_imr_slave = val,
            0x0040..=0x0042 => {
                let ch = (port - 0x40) as usize;
                self.pit_latch[ch] = u16::from(val);
            }
            0x0043 => {
                let ch = ((val >> 6) & 3) as usize;
                if ch < 3 {
                    self.pit_toggle[ch] = false;
                }
            }
            0x0060 => self.ps2.write_data(val),
            0x0061 => self.port61 = val & 0x0F,
            0x0064 => {
                self.ps2.write_cmd(val);
                if self.ps2.take_reset_request() {
                    self.pending_reset = Some(WarmResetSource::Ps2Fe);
                }
            }
            0x0092 => {
                let rising_reset = (self.a20_port92 & 0x01) == 0 && (val & 0x01) != 0;
                self.a20_port92 = val | 0x02;
                if rising_reset {
                    self.pending_reset = Some(WarmResetSource::Port92);
                }
            }
            p if p == ACPI_RESET_PORT => {
                let v = val & 0x0E;
                self.cf9 = v;
                if (v & 0x04) != 0 {
                    self.pending_reset = Some(WarmResetSource::PciCf9);
                }
            }
            0x03C2 => self.vga_misc = val,
            0x03C4 => self.vga_seq_idx = val,
            0x03D4 => self.vga_crtc_idx = val,
            _ => {}
        }
    }
}
