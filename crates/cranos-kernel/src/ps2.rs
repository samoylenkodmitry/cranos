use cranos_runtime::keyboard::{Ps2Light, ps2_usage};

use crate::serial::{inb, outb};
use crate::{cpu, input};

const DATA_PORT: u16 = 0x60;
const STATUS_PORT: u16 = 0x64;
const CMD_READ_CTR: u8 = 0x20;
const CMD_WRITE_CTR: u8 = 0x60;
const CTR_KBDDIS: u8 = 0x10;
const CTR_XLATE: u8 = 0x40;
const CTRL_WAIT_SPINS: usize = 4096;

static mut PRESENT: bool = false;
/// The held modifier keys, as in the first byte of a USB keyboard report.
static mut MODIFIERS: u8 = 0;
static mut EXTENDED: bool = false;
static mut LIGHT: Ps2Light = Ps2Light::new();

unsafe fn wait_ibf_clear() -> bool {
    for _ in 0..CTRL_WAIT_SPINS {
        if (unsafe { inb(STATUS_PORT) } & 0x02) == 0 {
            return true;
        }
        core::hint::spin_loop();
    }
    false
}

unsafe fn wait_obf_full() -> bool {
    for _ in 0..CTRL_WAIT_SPINS {
        if (unsafe { inb(STATUS_PORT) } & 0x01) != 0 {
            return true;
        }
        core::hint::spin_loop();
    }
    false
}

unsafe fn drain_output() {
    for _ in 0..32 {
        if (unsafe { inb(STATUS_PORT) } & 0x01) == 0 {
            break;
        }
        let _ = unsafe { inb(DATA_PORT) };
    }
}

pub fn init() {
    let status = unsafe { inb(STATUS_PORT) };
    // No i8042 controller on USB-only systems (returns floating bus 0xFF).
    if status == 0xFF {
        unsafe { PRESENT = false };
        return;
    }

    // Drain any stale bytes without probing the AUX/MUX port (Clevo/TUXEDO
    // laptop ECs such as samarch require i8042.noaux / i8042.nomux and can
    // lock up if AUX commands 0xA8/0xD4 are written).
    unsafe {
        PRESENT = true;
        drain_output();
    }
}

// Restores PS/2 keyboard state after ACPI S3 resume: clears held modifiers/prefix/repeat
// and re-enables Set-2-to-Set-1 scancode translation if firmware reset the i8042 command byte
// (without touching AUX/MUX commands).
pub fn resume_after_s3() {
    init();
    unsafe {
        MODIFIERS = 0;
        EXTENDED = false;
        LIGHT = Ps2Light::new();
    }
    input::push_modifiers(0);
    input::keys_lost();

    unsafe {
        if !PRESENT {
            return;
        }
        if !wait_ibf_clear() {
            return;
        }
        outb(STATUS_PORT, CMD_READ_CTR);
        if !wait_obf_full() {
            return;
        }
        let cmd = inb(DATA_PORT);
        let desired = (cmd | CTR_XLATE) & !CTR_KBDDIS;
        if desired != cmd && wait_ibf_clear() {
            outb(STATUS_PORT, CMD_WRITE_CTR);
            if wait_ibf_clear() {
                outb(DATA_PORT, desired);
            }
        }
        drain_output();
    }
}

pub fn poll() {
    unsafe {
        if !PRESENT {
            return;
        }
        for _ in 0..32 {
            let st = inb(STATUS_PORT);
            if (st & 0x01) == 0 {
                break;
            }
            let byte = inb(DATA_PORT);
            if (st & 0x20) != 0 {
                // Ignore any stray AUX byte (mouse input comes over USB xHCI).
                continue;
            }

            if (*(&raw mut LIGHT)).answer(byte) {
                continue;
            }
            // The keyboard had no more room for its codes.
            if byte == 0x00 || byte == 0xFF {
                EXTENDED = false;
                input::keys_lost();
                continue;
            }
            if byte == 0xE0 {
                EXTENDED = true;
                continue;
            }
            let ext = EXTENDED;
            EXTENDED = false;

            let released = (byte & 0x80) != 0;
            let code = byte & 0x7F;
            match ps2_usage(code, ext) {
                Some(usage @ 0xE0..=0xE7) => {
                    let bit = 1 << (usage - 0xE0);
                    let next = if released { MODIFIERS & !bit } else { MODIFIERS | bit };
                    if next != MODIFIERS {
                        MODIFIERS = next;
                        input::push_modifiers(next);
                    }
                }
                Some(usage) => input::push_key(usage, !released),
                None => {}
            }
        }
        // The controller takes a byte when it passed on the last one.
        if (inb(STATUS_PORT) & 0x02) == 0
            && let Some(byte) = (*(&raw mut LIGHT)).next(input::caps_lock(), cpu::now_nanos())
        {
            outb(DATA_PORT, byte);
        }
    }
}
