use cranos_runtime::keyboard::ps2_usage;

use crate::input;
use crate::serial::inb;

const DATA_PORT: u16 = 0x60;
const STATUS_PORT: u16 = 0x64;

static mut PRESENT: bool = false;
/// The held modifier keys, as in the first byte of a USB keyboard report.
static mut MODIFIERS: u8 = 0;
static mut EXTENDED: bool = false;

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
        for _ in 0..32 {
            if (inb(STATUS_PORT) & 0x01) == 0 {
                break;
            }
            let _ = inb(DATA_PORT);
        }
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
    }
}
