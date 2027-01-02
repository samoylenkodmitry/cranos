use crate::serial::{inb, outb};

// Standard ACPI Embedded Controller I/O ports (Clevo NH5xAx DSDT/SSDT4 _CRS)
const EC_DATA_PORT: u16 = 0x62;
pub(in crate::power) const EC_CMD_PORT: u16 = 0x66;
const EC_CMD_READ: u8 = 0x80;
const EC_CMD_WRITE: u8 = 0x81;
const EC_STAT_OBF: u8 = 0x01;
const EC_STAT_IBF: u8 = 0x02;

fn ec_wait_ibf_clear() -> bool {
    for _ in 0..40_000 {
        if (unsafe { inb(EC_CMD_PORT) } & EC_STAT_IBF) == 0 {
            return true;
        }
        core::hint::spin_loop();
    }
    false
}

fn ec_wait_obf_set() -> bool {
    for _ in 0..40_000 {
        if (unsafe { inb(EC_CMD_PORT) } & EC_STAT_OBF) != 0 {
            return true;
        }
        core::hint::spin_loop();
    }
    false
}

pub(super) fn ec_write_ram(offset: u8, val: u8) -> bool {
    if !ec_wait_ibf_clear() {
        return false;
    }
    unsafe { outb(EC_CMD_PORT, EC_CMD_WRITE) };
    if !ec_wait_ibf_clear() {
        return false;
    }
    unsafe { outb(EC_DATA_PORT, offset) };
    if !ec_wait_ibf_clear() {
        return false;
    }
    unsafe { outb(EC_DATA_PORT, val) };
    ec_wait_ibf_clear()
}

pub(super) fn ec_read_ram(offset: u8) -> Option<u8> {
    if !ec_wait_ibf_clear() {
        return None;
    }
    unsafe { outb(EC_CMD_PORT, EC_CMD_READ) };
    if !ec_wait_ibf_clear() {
        return None;
    }
    unsafe { outb(EC_DATA_PORT, offset) };
    if !ec_wait_obf_set() {
        return None;
    }
    Some(unsafe { inb(EC_DATA_PORT) })
}

/// Asks the controller for its next event. The ACPI standard defines both the bit and the command.
/// Zero means no event.
pub fn controller_event() -> Option<u8> {
    const EVENT_WAITS: u8 = 1 << 5;
    const QUERY: u8 = 0x84;
    let status = unsafe { inb(EC_CMD_PORT) };
    // A port without a device reads as ones.
    if status == 0xFF || status & EVENT_WAITS == 0 || !ec_wait_ibf_clear() {
        return None;
    }
    unsafe { outb(EC_CMD_PORT, QUERY) };
    if !ec_wait_ibf_clear() || !ec_wait_obf_set() {
        return None;
    }
    Some(unsafe { inb(EC_DATA_PORT) }).filter(|event| *event != 0)
}
