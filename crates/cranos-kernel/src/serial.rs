use alloc::string::String;
use core::arch::asm;
use core::fmt::{self, Write};
use core::sync::atomic::{AtomicBool, Ordering};

const COM1: u16 = 0x3F8;
const LOG_RING_CAP: usize = 65536;

static SERIAL_LOCK: AtomicBool = AtomicBool::new(false);
static SERIAL_PRESENT: AtomicBool = AtomicBool::new(false);
static mut LOG_RING: [u8; LOG_RING_CAP] = [0; LOG_RING_CAP];
static mut LOG_WRITE_POS: usize = 0;
static mut LOG_WRAPPED: bool = false;

fn push_log_byte(b: u8) {
    unsafe {
        let pos = *(&raw const LOG_WRITE_POS);
        (*(&raw mut LOG_RING))[pos] = b;
        let next = pos + 1;
        if next >= LOG_RING_CAP {
            *(&raw mut LOG_WRITE_POS) = 0;
            *(&raw mut LOG_WRAPPED) = true;
        } else {
            *(&raw mut LOG_WRITE_POS) = next;
        }
    }
}

/// Returns up to `max_bytes` of recent kernel console logs captured from `kprint!`/`kprintln!`.
/// Works even on laptops without a physical COM1 UART port.
pub fn recent_logs(max_bytes: usize) -> String {
    // Reserve the snapshot buffer before acquiring `SERIAL_LOCK` and perform UTF-8
    // conversion after releasing it so `SERIAL_LOCK` never wraps heap allocation.
    let mut bytes = alloc::vec::Vec::with_capacity(max_bytes.min(LOG_RING_CAP));
    while SERIAL_LOCK
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        core::hint::spin_loop();
    }
    unsafe {
        let pos = *(&raw const LOG_WRITE_POS);
        let wrapped = *(&raw const LOG_WRAPPED);
        let ring = &*(&raw const LOG_RING);
        let total = if wrapped { LOG_RING_CAP } else { pos };
        let take = total.min(bytes.capacity());
        if wrapped {
            let start = (pos + LOG_RING_CAP - take) % LOG_RING_CAP;
            if start < pos {
                bytes.extend_from_slice(&ring[start..pos]);
            } else {
                bytes.extend_from_slice(&ring[start..LOG_RING_CAP]);
                bytes.extend_from_slice(&ring[..pos]);
            }
        } else {
            bytes.extend_from_slice(&ring[pos - take..pos]);
        }
    }
    SERIAL_LOCK.store(false, Ordering::Release);
    String::from_utf8_lossy(&bytes).into_owned()
}

#[inline]
pub unsafe fn outb(port: u16, val: u8) {
    unsafe { asm!("out dx, al", in("dx") port, in("al") val, options(nomem, nostack, preserves_flags)) };
}

#[inline]
pub unsafe fn inb(port: u16) -> u8 {
    let val: u8;
    unsafe { asm!("in al, dx", in("dx") port, out("al") val, options(nomem, nostack, preserves_flags)) };
    val
}

pub fn init() {
    unsafe {
        // Probe 16550 UART via Scratch Register (COM1 + 7) so laptops without a
        // physical COM1 port (floating 0xFF bus) never hang in poll_serial().
        outb(COM1 + 7, 0x5A);
        let r1 = inb(COM1 + 7);
        outb(COM1 + 7, 0xA5);
        let r2 = inb(COM1 + 7);
        if r1 != 0x5A || r2 != 0xA5 {
            SERIAL_PRESENT.store(false, Ordering::Relaxed);
            return;
        }

        outb(COM1 + 1, 0x00); // Disable interrupts
        outb(COM1 + 3, 0x80); // Enable DLAB
        outb(COM1 + 0, 0x01); // 115200 baud divisor low
        outb(COM1 + 1, 0x00); // divisor high
        outb(COM1 + 3, 0x03); // 8N1
        outb(COM1 + 2, 0xC7); // Enable FIFO
        outb(COM1 + 4, 0x0B); // IRQs enabled, RTS/DSR set

        let lsr = inb(COM1 + 5);
        SERIAL_PRESENT.store(lsr != 0xFF, Ordering::Relaxed);
    }
}

fn write_byte_raw(b: u8) {
    if !SERIAL_PRESENT.load(Ordering::Relaxed) {
        return;
    }
    unsafe {
        for _ in 0..100_000 {
            let lsr = inb(COM1 + 5);
            if lsr == 0xFF || (lsr & 0x20) != 0 {
                break;
            }
            core::hint::spin_loop();
        }
        outb(COM1, b);
    }
}

pub fn try_read_byte() -> Option<u8> {
    if !SERIAL_PRESENT.load(Ordering::Relaxed) {
        return None;
    }
    unsafe {
        let lsr = inb(COM1 + 5);
        if lsr != 0xFF && (lsr & 0x01) != 0 {
            Some(inb(COM1))
        } else {
            None
        }
    }
}

pub struct SerialWriter;

impl Write for SerialWriter {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for b in s.bytes() {
            push_log_byte(b);
            if b == b'\n' {
                write_byte_raw(b'\r');
            }
            write_byte_raw(b);
        }
        Ok(())
    }
}

pub fn write_bytes(bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    while SERIAL_LOCK
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        core::hint::spin_loop();
    }
    for &b in bytes {
        push_log_byte(b);
        if b == b'\n' {
            write_byte_raw(b'\r');
        }
        write_byte_raw(b);
    }
    SERIAL_LOCK.store(false, Ordering::Release);
}

pub fn print_fmt(args: fmt::Arguments<'_>) {
    while SERIAL_LOCK
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        core::hint::spin_loop();
    }
    let _ = SerialWriter.write_fmt(args);
    SERIAL_LOCK.store(false, Ordering::Release);
}

#[macro_export]
macro_rules! kprint {
    ($($arg:tt)*) => {
        $crate::serial::print_fmt(format_args!($($arg)*))
    };
}

#[macro_export]
macro_rules! kprintln {
    () => {
        $crate::kprint!("\n")
    };
    ($($arg:tt)*) => {
        $crate::serial::print_fmt(format_args!("{}\n", format_args!($($arg)*)))
    };
}
