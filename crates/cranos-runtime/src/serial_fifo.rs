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
mod tests {
    use super::*;
    use alloc::vec::Vec;
    use core::cell::RefCell;
    use core::fmt::Write as _;

    #[test]
    fn fifteen_bytes_plus_lf_across_fifo_boundary_via_bytes_and_fmt() {
        // 15 data bytes + LF -> 15 bytes + CR fills 16-byte FIFO, then LF triggers the 2nd LSR poll.
        let payload = b"0123456789abcde\n";
        assert_eq!(payload.len(), 16);

        // 1. Raw `write_console_bytes` path
        let lsr_reads = RefCell::new(0usize);
        let com1 = RefCell::new(Vec::new());
        let mut ring = Vec::new();
        {
            let mut tx = FifoTx::new(
                true,
                fifo_burst_from_iir(0xC1),
                100,
                || {
                    *lsr_reads.borrow_mut() += 1;
                    0x20
                },
                |b| com1.borrow_mut().push(b),
            );
            tx.write_console_bytes(payload, |b| ring.push(b));
        }
        assert_eq!(*lsr_reads.borrow(), 2);
        assert_eq!(com1.borrow().as_slice(), b"0123456789abcde\r\n");
        assert_eq!(ring.as_slice(), b"0123456789abcde\n");

        // 2. Formatted `fmt::Write` path across multiple format fragments
        let lsr_reads_fmt = RefCell::new(0usize);
        let com1_fmt = RefCell::new(Vec::new());
        let ring_fmt = RefCell::new(Vec::new());
        {
            let tx = FifoTx::new(
                true,
                fifo_burst_from_iir(0xC1),
                100,
                || {
                    *lsr_reads_fmt.borrow_mut() += 1;
                    0x20
                },
                |b| com1_fmt.borrow_mut().push(b),
            );
            let mut w = ConsoleFmtWriter::new(tx, |b| ring_fmt.borrow_mut().push(b));
            write!(w, "{}abcde\n", "0123456789").unwrap();
        }
        assert_eq!(*lsr_reads_fmt.borrow(), 2);
        assert_eq!(com1_fmt.borrow().as_slice(), b"0123456789abcde\r\n");
        assert_eq!(ring_fmt.borrow().as_slice(), b"0123456789abcde\n");
    }

    #[test]
    fn timeout_and_floating_bus_never_grant_fifo_burst() {
        // Polling timeout (LSR never sets THRE bit 0x20): must re-poll on every byte.
        let timeout_polls = RefCell::new(0usize);
        let timeout_out = RefCell::new(Vec::new());
        {
            let mut tx = FifoTx::new(
                true,
                UART_16550_FIFO_BYTES,
                4,
                || {
                    *timeout_polls.borrow_mut() += 1;
                    0x00
                },
                |b| timeout_out.borrow_mut().push(b),
            );
            tx.write_console_bytes(b"abc", |_| {});
        }
        assert_eq!(*timeout_polls.borrow(), 12);
        assert_eq!(timeout_out.borrow().as_slice(), b"abc");

        // Floating 0xFF bus: exits loop immediately without granting a 16-byte burst.
        let float_polls = RefCell::new(0usize);
        let float_out = RefCell::new(Vec::new());
        {
            let mut tx = FifoTx::new(
                true,
                UART_16550_FIFO_BYTES,
                100,
                || {
                    *float_polls.borrow_mut() += 1;
                    0xFF
                },
                |b| float_out.borrow_mut().push(b),
            );
            tx.write_console_bytes(b"xyz", |_| {});
        }
        assert_eq!(*float_polls.borrow(), 3);
        assert_eq!(float_out.borrow().as_slice(), b"xyz");
    }

    #[test]
    fn legacy_uart_without_fifo_polls_every_byte() {
        assert_eq!(fifo_burst_from_iir(0x01), 1);
        assert_eq!(fifo_burst_from_iir(0x41), 1);
        assert_eq!(fifo_burst_from_iir(0xC1), 16);

        let polls = RefCell::new(0usize);
        let out = RefCell::new(Vec::new());
        {
            let mut tx = FifoTx::new(
                true,
                fifo_burst_from_iir(0x01),
                10,
                || {
                    *polls.borrow_mut() += 1;
                    0x20
                },
                |b| out.borrow_mut().push(b),
            );
            tx.write_console_bytes(b"abcd", |_| {});
        }
        assert_eq!(*polls.borrow(), 4);
        assert_eq!(out.borrow().as_slice(), b"abcd");
    }
}
