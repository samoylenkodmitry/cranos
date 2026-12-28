use alloc::vec::Vec;

use cranos_runtime::guest::Window;
use cranos_runtime::win_platform::VirtualRtc;

use super::super::hypercalls::MAX_SERIAL_BYTES;

#[derive(Default)]
pub(crate) struct Uart16550 {
    ier: u8,
    lcr: u8,
    mcr: u8,
    scr: u8,
    port61_toggle: u8,
    rtc: VirtualRtc,
    builder_job_id: u64,
}

impl Uart16550 {
    pub(crate) fn for_window(window: Option<Window>) -> Self {
        let builder_job_id = match window {
            Some(Window::Application(binding, _, _)) => {
                crate::app_installer::builder_job_for_session(binding.instance)
            }
            _ => 0,
        };
        Self {
            builder_job_id,
            ..Self::default()
        }
    }

    pub(crate) fn read_port(&mut self, port: u16) -> u64 {
        let dlab = (self.lcr & 0x80) != 0;
        match port {
            0x3F8 => 0,
            0x3F9 => {
                if dlab {
                    0
                } else {
                    self.ier as u64
                }
            }
            0x3FA => 0x01, // no pending interrupt
            0x3FB => self.lcr as u64,
            0x3FC => self.mcr as u64,
            0x3FD => 0x60, // THRE | TEMT
            0x3FE => 0xB0, // DCD | DSR | CTS
            0x3FF => self.scr as u64,
            0x060 | 0x064 => 0xFF, // No legacy i8042 PS/2 controller present
            0x061 => {
                // Toggle both PIT refresh detect (bit 4) and channel 2 output (bit 5) for legacy TSC calibration loops.
                self.port61_toggle ^= 0x30;
                self.port61_toggle as u64
            }
            // Linux takes its first time from here.
            0x071 => u64::from(self.rtc.answer(crate::local_time::unix_now())),
            0xCFC..=0xCFF => 0xFFFF_FFFF,
            _ => 0,
        }
    }

    pub(crate) fn write_port(&mut self, port: u16, val: u8, out: &mut Vec<u8>) {
        let _ = self.write_port_tx(port, val, out);
    }

    pub(crate) fn write_port_tx(&mut self, port: u16, val: u8, out: &mut Vec<u8>) -> Option<u8> {
        let dlab = (self.lcr & 0x80) != 0;
        match port {
            0x3F8 if !dlab => {
                if out.len() >= MAX_SERIAL_BYTES {
                    out.drain(..4096);
                }
                out.push(val);
                if val == b'\n' {
                    crate::card_test::note_line(out);
                }
                if self.builder_job_id != 0 && val == b'\n' {
                    let end = out.len().saturating_sub(1);
                    let start = out[..end]
                        .iter()
                        .rposition(|&b| b == b'\n')
                        .map_or(0, |idx| idx + 1);
                    crate::app_installer::observe_builder_serial_line(
                        self.builder_job_id,
                        &out[start..end],
                    );
                }
                Some(val)
            }
            0x3F9 if !dlab => {
                self.ier = val;
                None
            }
            0x3FB => {
                self.lcr = val;
                None
            }
            0x3FC => {
                self.mcr = val;
                None
            }
            0x3FF => {
                self.scr = val;
                None
            }
            0x070 => {
                self.rtc.write_index(val);
                None
            }
            0x071 => {
                self.rtc.write_data(val);
                None
            }
            _ => None,
        }
    }

    pub(crate) fn snapshot_state(&self) -> (u8, u8, u8, u8) {
        (self.ier, self.lcr, self.mcr, self.scr)
    }

    pub(crate) fn restore_state(&mut self, ier: u8, lcr: u8, mcr: u8, scr: u8) {
        self.ier = ier;
        self.lcr = lcr;
        self.mcr = mcr;
        self.scr = scr;
    }
}
