//! Polled HID over DesignWare I2C. Restrict the first binding to a complete
//! firmware resource match. No bus scans, interrupt routing or pin changes.
use core::ptr::{read_volatile, write_volatile};
use cranos_runtime::touchpad::{Pointer, Tracker};
use std::sync::Mutex;

use crate::{
    acpi, cpu,
    input::{self, InputEvent},
    kprintln,
};

const BASE: u64 = 0xfedc5000;
const GPIO: u64 = 0xfed81500;
const PIN: u64 = 16;
const ADDRESS: u32 = 0x2c;
const STATUS: u64 = 0x70;
const DATA: u64 = 0x10;
const RAW: u64 = 0x34;
const ABORT: u32 = 1 << 6;
const STOP: u32 = 1 << 9;

struct Device {
    len: usize,
    tracker: Tracker,
    buttons: u8,
    errors: u8,
    next: u64,
    reports: u64,
}
static PAD: Mutex<Option<Device>> = Mutex::new(None);

fn resources() -> bool {
    for index in 0..32 {
        let Some(table) = acpi::find_table_bytes_nth(b"SSDT", index) else {
            break;
        };
        let has = |v: &[u8]| table.windows(v.len()).any(|s| s == v);
        // The SSDT gives I2CD's Memory32Fixed resource, the GPIO bank,
        // the 100 kHz serial resource and its level-low interrupt pin.
        if has(b"I2CD\x08_HID\x0dAMDI0010\0\x08_UID\x0a\x03")
            && has(b"\x86\x09\x00\x01\x00\x50\xdc\xfe\x00\x10\x00\x00")
            && has(b"\x86\x09\x00\x01\x00\x15\xd8\xfe\x00\x04\x00\x00")
            && has(b"SYNA1202\0\x08_CID\x0dPNP0C50\0")
            && has(b"\xa0\x86\x01\x00\x2c\x00\\_SB.I2CD\0\x8c\x20\0\x01\x00\x01\x00\x12")
            && has(b"\x10\x00\\_SB.GPIO\0")
            && has(b"\x70\x0a\x20HID2")
        {
            return true;
        }
    }
    false
}

fn rd(reg: u64) -> u32 {
    unsafe { read_volatile((BASE + reg) as *const u32) }
}
fn wr(reg: u64, value: u32) {
    unsafe { write_volatile((BASE + reg) as *mut u32, value) }
}
fn pending() -> bool {
    unsafe { read_volatile((GPIO + PIN * 4) as *const u32) & (1 << 16) == 0 }
}

fn wait(us: u64, mut ready: impl FnMut() -> bool) -> bool {
    let end = cpu::now_nanos() + us * 1000;
    while !ready() {
        if cpu::now_nanos() >= end {
            return false;
        }
        core::hint::spin_loop();
    }
    true
}

fn transfer(prefix: &[u8], response: &mut [u8]) -> bool {
    if !wait(2000, || rd(STATUS) & 1 == 0) {
        return false;
    }
    let _ = rd(0x40); // clear pending status before the new transaction
    let (mut sent, mut recv) = (0, 0);
    let total = prefix.len() + response.len();
    let mut aborted = false;
    let complete = wait(15_000, || {
        let flags = rd(RAW);
        if flags & ABORT != 0 {
            aborted = true;
            return true;
        }
        while recv < response.len() && rd(STATUS) & 8 != 0 {
            response[recv] = rd(DATA) as u8;
            recv += 1;
        }
        if sent < total && rd(STATUS) & 2 != 0 && sent < prefix.len() + recv + 4 {
            let mut word = if sent < prefix.len() {
                u32::from(prefix[sent])
            } else {
                1 << 8 // read
            };
            if sent != 0 && sent == prefix.len() {
                word |= 1 << 10;
            }
            if sent + 1 == total {
                word |= 1 << 9;
            }
            wr(DATA, word);
            sent += 1;
        }
        sent == total && recv == response.len() && flags & STOP != 0
    });
    let _ = rd(0x40);
    complete && !aborted
}

fn connect() -> Result<usize, &'static str> {
    if rd(0xfc) != 0x4457_0140 {
        return Err("unavailable controller");
    }
    if !wait(5000, || rd(STATUS) & 1 == 0) {
        return Err("controller busy");
    }
    wr(0x6c, 0);
    if !wait(2000, || rd(0x9c) & 1 == 0) {
        return Err("disable timeout");
    }
    wr(0x30, 0);
    // Standard speed, controller mode, repeated start. Retain firmware SCL counts.
    wr(0x00, 0x63);
    wr(0x04, ADDRESS);
    wr(0x6c, 1);
    if !wait(2000, || rd(0x9c) & 1 != 0) {
        return Err("enable timeout");
    }
    let mut desc = [0; 30];
    if !transfer(&[0x20, 0], &mut desc) {
        return Err("descriptor read");
    }
    let word = |i: usize| u16::from_le_bytes([desc[i], desc[i + 1]]);
    let len = word(10) as usize;
    if word(0) != 30
        || word(2) != 0x0100
        || word(20) != 0x06cb
        || word(22) != 0xcd64
        || !(32..=128).contains(&len)
        || word(16) == 0
        || word(18) == 0
    {
        return Err("unsupported HID descriptor");
    }
    let [lo, hi] = word(16).to_le_bytes();
    let [dl, dh] = word(18).to_le_bytes();
    if !transfer(&[lo, hi, 0, 8], &mut []) {
        return Err("power on");
    }
    cpu::busy_wait_us(2000);
    if !transfer(&[lo, hi, 0, 1], &mut []) {
        return Err("reset");
    }
    if !wait(400_000, pending) {
        return Err("reset interrupt");
    }
    let mut ack = [0xff; 2];
    if !transfer(&[], &mut ack) || ack != [0, 0] {
        return Err("reset acknowledgment");
    }
    // SET_REPORT, Feature 4, two data bytes: report ID and precision mode.
    if !transfer(&[lo, hi, 0x34, 3, dl, dh, 4, 0, 4, 3], &mut []) {
        return Err("precision mode");
    }
    Ok(len)
}

pub fn init(pml4: u64) {
    if !resources() {
        return;
    }
    cpu::set_identity_range_cache_attr(pml4, BASE, 4096, cpu::PAT_UC_BITS);
    match connect() {
        Ok(len) => {
            *PAD.lock().unwrap_or_else(|e| e.into_inner()) = Some(Device {
                len,
                tracker: Tracker::default(),
                buttons: 0,
                errors: 0,
                next: 0,
                reports: 0,
            });
            kprintln!("[i2c-hid] Synaptics precision touchpad ready, input bytes={len}");
        }
        Err(err) => kprintln!("[i2c-hid] {err}"),
    }
}

fn emit(previous: u8, e: Pointer) {
    if e.dx != 0 || e.dy != 0 {
        input::push(InputEvent::MouseMove { dx: e.dx, dy: e.dy });
    }
    if e.wheel != 0 {
        input::push(InputEvent::MouseWheel { delta: e.wheel });
    }
    for button in 0..2 {
        if (previous ^ e.buttons) & (1 << button) != 0 {
            input::push(InputEvent::MouseButton {
                button,
                pressed: e.buttons & (1 << button) != 0,
            });
        }
    }
    if e.tap && previous == 0 && e.buttons == 0 {
        for pressed in [true, false] {
            input::push(InputEvent::MouseButton { button: 0, pressed });
        }
    }
}

pub fn poll() {
    let Ok(mut slot) = PAD.try_lock() else { return };
    let Some(device) = slot.as_mut() else { return };
    let now = cpu::now_nanos();
    if now < device.next {
        return;
    }
    device.next = now + 1_000_000;
    if !pending() {
        return;
    }
    let mut bytes = [0; 128];
    if transfer(&[], &mut bytes[..device.len]) {
        let used = u16::from_le_bytes([bytes[0], bytes[1]]) as usize;
        if let Some(report) = bytes[..device.len].get(2..used)
            && let Some(event) = device.tracker.update(report, now / 1_000_000)
        {
            device.errors = 0;
            device.reports += 1;
            if device.reports == 1 {
                kprintln!("[i2c-hid] received pointer report");
            }
            let buttons = event.buttons;
            emit(device.buttons, event);
            device.buttons = buttons;
            return;
        }
    }
    device.errors += 1;
    if device.errors >= 4 {
        emit(device.buttons, Pointer::default());
        *slot = None;
        kprintln!("[i2c-hid] stopped after invalid reports");
    }
}
