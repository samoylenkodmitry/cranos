//! Sets the brightness of a laptop display. See [`cranos_runtime::brightness`].

use alloc::vec::Vec;
use core::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use cranos_runtime::brightness::{Mailbox, Registers, Work};
use cranos_runtime::kernel_tail_apps_pol_hotpath::{
    BrightnessTickOutcome, apply_brightness_answer, clamp_brightness_percent,
    next_brightness_poll_ns, sync_brightness_dark_mode,
};

use crate::pci::{pci_read8, pci_write8};
use crate::sync::SpinMutex;

#[derive(Clone, Copy)]
struct Gpu {
    bus: u8,
    dev: u8,
    func: u8,
}

impl Registers for Gpu {
    fn read(&mut self, offset: u8) -> u8 {
        pci_read8(self.bus, self.dev, self.func, offset)
    }

    fn write(&mut self, offset: u8, value: u8) {
        pci_write8(self.bus, self.dev, self.func, offset, value);
    }
}

struct Display {
    mailbox: Mailbox,
    gpu: Gpu,
    work: Option<Work>,
    next_ns: u64,
    percent: Option<u8>,
    target: Option<u8>,
    rests: bool,
}

enum State {
    Unknown,
    None,
    Found(Display),
}

const KIND_UNKNOWN: u8 = 0;
const KIND_NONE: u8 = 1;
const KIND_FOUND: u8 = 2;
const NO_PERCENT: u8 = u8::MAX;

static STATE: SpinMutex<State> = SpinMutex::new(State::Unknown);
static STATE_KIND: AtomicU8 = AtomicU8::new(KIND_UNKNOWN);
static NEXT_POLL_NS: AtomicU64 = AtomicU64::new(0);
static CACHED_PERCENT: AtomicU8 = AtomicU8::new(NO_PERCENT);

/// `None` when CranOS cannot change the brightness.
pub fn percent() -> Option<u8> {
    let pct = CACHED_PERCENT.load(Ordering::Acquire);
    (pct != NO_PERCENT).then_some(pct)
}

pub fn set(percent: u8) {
    if STATE_KIND.load(Ordering::Acquire) != KIND_FOUND {
        return;
    }
    if let State::Found(display) = &mut *STATE.lock()
        && display.percent.is_some()
    {
        let percent = clamp_brightness_percent(percent);
        display.percent = Some(percent);
        display.target = Some(percent);
        CACHED_PERCENT.store(percent, Ordering::Release);
    }
}

/// A brightness key. Returns the new value.
pub fn step(brighter: bool) -> Option<u8> {
    let next = cranos_runtime::brightness::step(percent()?, brighter);
    set(next);
    Some(next)
}

/// Works on the last order. `wanted`: a person looks at the brightness. The first look asks the GPU, so
/// a start of the computer does not touch the mailbox. `dark`: nobody uses the computer. The light goes
/// down to its lowest value above zero, so a GPU that misses the order back leaves a picture that a person
/// can see. Returns true when the desktop shows a new value.
pub fn poll(now_ns: u64, wanted: bool, dark: bool) -> bool {
    match STATE_KIND.load(Ordering::Acquire) {
        KIND_NONE => return false,
        KIND_UNKNOWN if !wanted && !dark => return false,
        KIND_FOUND if now_ns < NEXT_POLL_NS.load(Ordering::Relaxed) => return false,
        _ => {}
    }
    let mut state = STATE.lock();
    if matches!(*state, State::Unknown) && (wanted || dark) {
        match find() {
            Some(display) => {
                NEXT_POLL_NS.store(display.next_ns, Ordering::Relaxed);
                CACHED_PERCENT.store(display.percent.unwrap_or(NO_PERCENT), Ordering::Release);
                *state = State::Found(display);
                STATE_KIND.store(KIND_FOUND, Ordering::Release);
            }
            None => {
                *state = State::None;
                CACHED_PERCENT.store(NO_PERCENT, Ordering::Release);
                STATE_KIND.store(KIND_NONE, Ordering::Release);
            }
        }
    }
    let State::Found(display) = &mut *state else {
        return false;
    };
    if now_ns < display.next_ns {
        return false;
    }
    display.next_ns = next_brightness_poll_ns(now_ns);
    NEXT_POLL_NS.store(display.next_ns, Ordering::Relaxed);
    // An unknown brightness first needs the answer of the GPU.
    sync_brightness_dark_mode(
        &mut display.rests,
        dark,
        display.percent,
        &mut display.target,
    );
    let Some(work) = &mut display.work else {
        if let Some(target) = display.target.take() {
            display.work = Some(Work::set(display.mailbox, &mut display.gpu, target));
        }
        return false;
    };
    let Some(answer) = work.poll(&mut display.gpu) else {
        return false;
    };
    display.work = None;
    match apply_brightness_answer(
        answer,
        display.rests,
        &mut display.percent,
        &mut display.target,
    ) {
        BrightnessTickOutcome::Updated => {
            CACHED_PERCENT.store(display.percent.unwrap_or(NO_PERCENT), Ordering::Release);
            true
        }
        BrightnessTickOutcome::NoUiChange => {
            CACHED_PERCENT.store(display.percent.unwrap_or(NO_PERCENT), Ordering::Release);
            false
        }
        BrightnessTickOutcome::GpuSilent => {
            crate::kprintln!("[brightness] the GPU does not answer");
            *state = State::None;
            CACHED_PERCENT.store(NO_PERCENT, Ordering::Release);
            STATE_KIND.store(KIND_NONE, Ordering::Release);
            true
        }
    }
}

fn find() -> Option<Display> {
    let tables = crate::acpi::code_tables();
    let mailbox = Mailbox::find(tables.iter().map(Vec::as_slice))?;
    const DISPLAY: u8 = 0x03;
    let mut gpus = crate::pci::devices()
        .iter()
        .filter(|device| device.class == DISPLAY);
    let mut gpu = gpus.find_map(|device| {
        let mut gpu = Gpu {
            bus: device.bus,
            dev: device.dev,
            func: device.func,
        };
        (device.vendor == 0x10DE && mailbox.is_at(&mut gpu)).then_some(gpu)
    })?;
    crate::kprintln!(
        "[brightness] mailbox at {:02x}:{:02x}.{}",
        gpu.bus,
        gpu.dev,
        gpu.func
    );
    let work = Some(Work::get(mailbox, &mut gpu));
    Some(Display {
        mailbox,
        gpu,
        work,
        next_ns: 0,
        percent: None,
        target: None,
        rests: false,
    })
}
