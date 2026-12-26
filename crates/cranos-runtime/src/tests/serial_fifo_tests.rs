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
