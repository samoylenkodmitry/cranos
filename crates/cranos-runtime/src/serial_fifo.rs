//! 16550A UART TX FIFO batching and CRLF/ring-log framing.
//!
//! Only grants a 16-byte TX FIFO burst when LSR bit 5 (THRE) confirms the TX
//! FIFO is empty; polling timeouts and floating `0xFF` reads stay at 1 byte so
//! the next byte re-checks LSR.

use core::fmt;

/// Hardware TX FIFO depth on a 16550A-compatible UART.
pub const UART_16550_FIFO_BYTES: u8 = 16;

/// Returns the safe TX burst size from the Interrupt Identification Register
/// (`COM1 + 2`) read after writing `FCR = 0xC7`. Bits `7:6 == 0b11` confirm an
/// active 16550A 16-byte FIFO; legacy 8250/16450 UARTs stay at 1 byte.
pub const fn fifo_burst_from_iir(iir: u8) -> u8 {
    if (iir & 0xC0) == 0xC0 {
        UART_16550_FIFO_BYTES
    } else {
        1
    }
}

/// Stateful per-call TX FIFO writer backed by hardware or mock LSR/THR closures.
pub struct FifoTx<F, G> {
    present: bool,
    burst: u8,
    fifo_space: u8,
    max_polls: u32,
    read_lsr: F,
    write_thr: G,
}

impl<F, G> FifoTx<F, G>
where
    F: FnMut() -> u8,
    G: FnMut(u8),
{
    pub fn new(present: bool, burst: u8, max_polls: u32, read_lsr: F, write_thr: G) -> Self {
        Self {
            present,
            burst: burst.max(1),
            fifo_space: 0,
            max_polls: max_polls.max(1),
            read_lsr,
            write_thr,
        }
    }

    #[inline]
    pub fn write_raw_byte(&mut self, b: u8) {
        if !self.present {
            return;
        }
        if self.fifo_space == 0 {
            let mut thre = false;
            for _ in 0..self.max_polls {
                let lsr = (self.read_lsr)();
                if lsr == 0xFF {
                    break;
                }
                if (lsr & 0x20) != 0 {
                    thre = true;
                    break;
                }
                core::hint::spin_loop();
            }
            // Only grant a multi-byte burst when THRE confirmed the TX FIFO is empty;
            // timeout or floating 0xFF bus stays at 1 byte so the next byte re-checks LSR.
            self.fifo_space = if thre { self.burst } else { 1 };
        }
        (self.write_thr)(b);
        self.fifo_space -= 1;
    }

    /// Writes `bytes` to `push_ring` unchanged while sending LF as CRLF to COM1.
    pub fn write_console_bytes(&mut self, bytes: &[u8], mut push_ring: impl FnMut(u8)) {
        for &b in bytes {
            push_ring(b);
            if b == b'\n' {
                self.write_raw_byte(b'\r');
            }
            self.write_raw_byte(b);
        }
    }
}

/// `core::fmt::Write` adapter sharing one [`FifoTx`] across all fragments of a formatted write.
pub struct ConsoleFmtWriter<F, G, R> {
    tx: FifoTx<F, G>,
    push_ring: R,
}

impl<F, G, R> ConsoleFmtWriter<F, G, R>
where
    F: FnMut() -> u8,
    G: FnMut(u8),
    R: FnMut(u8),
{
    pub fn new(tx: FifoTx<F, G>, push_ring: R) -> Self {
        Self { tx, push_ring }
    }
}

impl<F, G, R> fmt::Write for ConsoleFmtWriter<F, G, R>
where
    F: FnMut() -> u8,
    G: FnMut(u8),
    R: FnMut(u8),
{
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.tx.write_console_bytes(s.as_bytes(), &mut self.push_ring);
        Ok(())
    }
}

#[cfg(test)]
#[path = "tests/serial_fifo_tests.rs"]
mod tests;
