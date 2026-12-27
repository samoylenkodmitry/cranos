use core::sync::atomic::{AtomicBool, Ordering};
use cranos_runtime::kernel_tail_apps_pol_hotpath::{
    Ps2ControllerDecoder, Ps2DecodeEvent, ps2_resume_ctrl_byte,
};

use crate::serial::{inb, outb};
use crate::{cpu, input};

const DATA_PORT: u16 = 0x60;
const STATUS_PORT: u16 = 0x64;
const CMD_READ_CTR: u8 = 0x20;
const CMD_WRITE_CTR: u8 = 0x60;
const CTRL_WAIT_SPINS: usize = 4096;

static PRESENT: AtomicBool = AtomicBool::new(false);
static mut DECODER: Ps2ControllerDecoder = Ps2ControllerDecoder::new();

fn wait_ibf_clear() -> bool {
    for _ in 0..CTRL_WAIT_SPINS {
        if (unsafe { inb(STATUS_PORT) } & 0x02) == 0 {
            return true;
        }
        core::hint::spin_loop();
    }
    false
}

fn wait_obf_full() -> bool {
    for _ in 0..CTRL_WAIT_SPINS {
        if (unsafe { inb(STATUS_PORT) } & 0x01) != 0 {
            return true;
        }
        core::hint::spin_loop();
    }
    false
}

fn drain_output() {
    unsafe {
        for _ in 0..32 {
            if (inb(STATUS_PORT) & 0x01) == 0 {
                break;
            }
            let _ = inb(DATA_PORT);
        }
    }
}

pub fn init() {
    let status = unsafe { inb(STATUS_PORT) };
    // No i8042 controller on USB-only systems (returns floating bus 0xFF).
    if status == 0xFF {
        PRESENT.store(false, Ordering::Release);
        return;
    }

    // Drain any stale bytes without probing the AUX/MUX port (Clevo/TUXEDO
    // laptop ECs such as samarch require i8042.noaux / i8042.nomux and can
    // lock up if AUX commands 0xA8/0xD4 are written).
    PRESENT.store(true, Ordering::Release);
    drain_output();
}

// Restores PS/2 keyboard state after ACPI S3 resume: clears held modifiers/prefix/repeat
// and re-enables Set-2-to-Set-1 scancode translation if firmware reset the i8042 command byte
// (without touching AUX/MUX commands).
pub fn resume_after_s3() {
    init();
    unsafe {
        let decoder = &raw mut DECODER;
        (*decoder).reset();
    }
    input::push_modifiers(0);
    input::keys_lost();

    if !PRESENT.load(Ordering::Acquire) {
        return;
    }
    if !wait_ibf_clear() {
        return;
    }
    unsafe {
        outb(STATUS_PORT, CMD_READ_CTR);
        if !wait_obf_full() {
            return;
        }
        let cmd = inb(DATA_PORT);
        if let Some(desired) = ps2_resume_ctrl_byte(cmd)
            && wait_ibf_clear()
        {
            outb(STATUS_PORT, CMD_WRITE_CTR);
            if wait_ibf_clear() {
                outb(DATA_PORT, desired);
            }
        }
    }
    drain_output();
}

pub fn poll() {
    if !PRESENT.load(Ordering::Relaxed) {
        return;
    }
    unsafe {
        let decoder_ptr = &raw mut DECODER;
        let decoder = &mut *decoder_ptr;
        for _ in 0..32 {
            let st = inb(STATUS_PORT);
            if (st & 0x01) == 0 {
                break;
            }
            let byte = inb(DATA_PORT);
            match decoder.process_byte((st & 0x20) != 0, byte) {
                Ps2DecodeEvent::Ignored | Ps2DecodeEvent::LightAck => {}
                Ps2DecodeEvent::KeysLost => input::keys_lost(),
                Ps2DecodeEvent::Modifiers(next) => input::push_modifiers(next),
                Ps2DecodeEvent::Key { usage, pressed } => input::push_key(usage, pressed),
            }
        }
        // The controller takes a byte when it passed on the last one.
        if (inb(STATUS_PORT) & 0x02) == 0
            && let Some(byte) = decoder.next_led_byte(input::caps_lock(), cpu::now_nanos())
        {
            outb(DATA_PORT, byte);
        }
    }
}
