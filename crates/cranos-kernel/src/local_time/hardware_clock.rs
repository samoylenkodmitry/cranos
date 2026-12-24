//! The clock of the computer that goes on without power. It has the UTC time. Another system on this
//! computer can use it too, so CranOS only reads it. Everything else takes the time from
//! [`super::unix_now`]. A host test finds any other reader.

use cranos_runtime::unix_clock::{Registers, hardware_time};

use crate::serial::{inb, outb};

/// Second, minute, hour, day, month, year and mode.
const REGISTERS: [u8; 7] = [0x00, 0x02, 0x04, 0x07, 0x08, 0x09, 0x0B];
const STATUS: u8 = 0x0A;
const CHANGES_NOW: u8 = 0x80;
/// Bit 7 of the index keeps the non-maskable interrupt off.
const NO_NMI: u8 = 0x80;

fn register(index: u8) -> u8 {
    unsafe {
        outb(0x70, index | NO_NMI);
        inb(0x71)
    }
}

fn registers() -> Registers {
    for _ in 0..10_000 {
        if register(STATUS) & CHANGES_NOW == 0 {
            break;
        }
        core::hint::spin_loop();
    }
    REGISTERS.map(register)
}

/// Unix time in seconds. A clock without a valid date gives `None`. Only the first core may read it.
pub fn read() -> Option<i64> {
    // The clock can count between two registers. Then the next reading differs.
    let mut last = registers();
    for _ in 0..4 {
        let next = registers();
        if next == last {
            break;
        }
        last = next;
    }
    hardware_time(last)
}
