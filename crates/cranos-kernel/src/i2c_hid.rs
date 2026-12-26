//! Polled HID over DesignWare I2C. Restrict the first binding to a complete
//! firmware resource match. No bus scans, interrupt routing or pin changes.
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicBool, Ordering};
use cranos_runtime::kernel_hda_i2c_pci_boot_hotpath::{
    TouchpadAction, encode_dw_i2c_cmd_word, i2c_hid_report_slice, plan_touchpad_emit,
    ssdt_matches_synaptics_i2c_hid,
};
use cranos_runtime::touchpad::{Bringup, BringupIo, BringupStep, Pointer, Tracker};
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
    usable_inputs: u64,
}

enum State {
    Off,
    Connecting(Bringup),
    Ready(Device),
}

static ACTIVE: AtomicBool = AtomicBool::new(false);
static PAD: Mutex<State> = Mutex::new(State::Off);

fn resources() -> bool {
    for index in 0..32 {
        let Some(table) = acpi::find_table_bytes_nth(b"SSDT", index) else {
            break;
        };
        if ssdt_matches_synaptics_i2c_hid(&table) {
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
            let write_byte = prefix.get(sent).copied().unwrap_or(0);
            wr(DATA, encode_dw_i2c_cmd_word(sent, prefix.len(), total, write_byte));
            sent += 1;
        }
        sent == total && recv == response.len() && flags & STOP != 0
    });
    let _ = rd(0x40);
    complete && !aborted
}

fn enable_controller() -> Result<(), &'static str> {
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
    Ok(())
}

struct HardwareIo;

impl BringupIo for HardwareIo {
    fn now_ns(&mut self) -> u64 {
        cpu::now_nanos()
    }

    fn enable_controller(&mut self) -> Result<(), &'static str> {
        enable_controller()
    }

    fn transfer(&mut self, prefix: &[u8], response: &mut [u8]) -> bool {
        transfer(prefix, response)
    }

    fn pending(&mut self) -> bool {
        pending()
    }
}

pub fn init(pml4: u64) {
    if !resources() {
        return;
    }
    cpu::set_identity_range_cache_attr(pml4, BASE, 4096, cpu::PAT_UC_BITS);
    // Defer controller setup, the 100 kHz descriptor read, and the asynchronous 2 ms
    // power-on settle and up-to-400 ms Synaptics reset waits out of the boot-to-first-frame
    // path; `poll()` advances the state machine after the first frame (individual I2C bus
    // transfers remain synchronously polled).
    *PAD.lock().unwrap_or_else(|e| e.into_inner()) = State::Connecting(Bringup::new());
    ACTIVE.store(true, Ordering::Release);
}

/// Re-triggers non-blocking I2C-HID touchpad bringup after ACPI S3 resume when active.
pub fn resume_after_s3(pml4: u64) {
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }
    cpu::set_identity_range_cache_attr(pml4, BASE, 4096, cpu::PAT_UC_BITS);
    *PAD.lock().unwrap_or_else(|e| e.into_inner()) = State::Connecting(Bringup::new());
}

fn emit(previous: u8, e: Pointer) -> bool {
    let batch = plan_touchpad_emit(previous, e);
    for &action in batch.as_slice() {
        match action {
            TouchpadAction::Move { dx, dy } => input::push(InputEvent::MouseMove { dx, dy }),
            TouchpadAction::Wheel { delta } => input::push(InputEvent::MouseWheel { delta }),
            TouchpadAction::Button { button, pressed } => {
                input::push(InputEvent::MouseButton { button, pressed });
            }
        }
    }
    batch.emitted()
}

pub fn poll() {
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let Ok(mut slot) = PAD.try_lock() else { return };
    let now = cpu::now_nanos();
    match &mut *slot {
        State::Off => {
            ACTIVE.store(false, Ordering::Release);
        }
        State::Connecting(bringup) => {
            let mut io = HardwareIo;
            match bringup.step(&mut io) {
                BringupStep::Pending => {}
                BringupStep::Ready(len) => {
                    let done_ns = cpu::now_nanos();
                    let bringup_us = bringup
                        .started_ns()
                        .map_or(0, |start| done_ns.saturating_sub(start) / 1000);
                    *slot = State::Ready(Device {
                        len,
                        tracker: Tracker::default(),
                        buttons: 0,
                        errors: 0,
                        next: 0,
                        reports: 0,
                        usable_inputs: 0,
                    });
                    kprintln!(
                        "[i2c-hid] Synaptics precision touchpad ready, input bytes={len} boot_us={} bringup_us={bringup_us}",
                        done_ns / 1000
                    );
                }
                BringupStep::Failed(err) => {
                    *slot = State::Off;
                    ACTIVE.store(false, Ordering::Release);
                    kprintln!("[i2c-hid] {err}");
                }
            }
        }
        State::Ready(device) => {
            if now < device.next {
                return;
            }
            device.next = now + 1_000_000;
            if !pending() {
                return;
            }
            let mut bytes = [0; 128];
            if transfer(&[], &mut bytes[..device.len]) {
                let read_ns = cpu::now_nanos();
                if let Some(report) = i2c_hid_report_slice(&bytes[..device.len])
                    && let Some(event) = device.tracker.update(report, read_ns / 1_000_000)
                {
                    device.errors = 0;
                    device.reports += 1;
                    let first_report = device.reports == 1;
                    let buttons = event.buttons;
                    let emitted = emit(device.buttons, event);
                    let emit_ns = if emitted { cpu::now_nanos() } else { 0 };
                    device.buttons = buttons;
                    if first_report {
                        kprintln!(
                            "[i2c-hid] received pointer report boot_us={}",
                            read_ns / 1000
                        );
                    }
                    if emitted {
                        device.usable_inputs += 1;
                        if device.usable_inputs == 1 {
                            kprintln!(
                                "[i2c-hid] first usable input boot_us={}",
                                emit_ns / 1000
                            );
                        }
                    }
                    return;
                }
            }
            device.errors += 1;
            if device.errors >= 4 {
                let _ = emit(device.buttons, Pointer::default());
                *slot = State::Off;
                ACTIVE.store(false, Ordering::Release);
                kprintln!("[i2c-hid] stopped after invalid reports");
            }
        }
    }
}
