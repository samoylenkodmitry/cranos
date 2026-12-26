//! Sets the brightness of a laptop display. See [`cranos_runtime::brightness`].

use alloc::vec::Vec;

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
    /// The value for the person. It is `None` before the first answer of the GPU.
    percent: Option<u8>,
    /// A value that the GPU does not have yet.
    target: Option<u8>,
    /// Nobody looks at the display, so it has its lowest brightness.
    rests: bool,
}

enum State {
    Unknown,
    None,
    Found(Display),
}

static STATE: SpinMutex<State> = SpinMutex::new(State::Unknown);

/// `None` when CranOS cannot change the brightness.
pub fn percent() -> Option<u8> {
    match &*STATE.lock() {
        State::Found(display) => display.percent,
        _ => None,
    }
}

pub fn set(percent: u8) {
    if let State::Found(display) = &mut *STATE.lock()
        && display.percent.is_some()
    {
        let percent = clamp_brightness_percent(percent);
        display.percent = Some(percent);
        display.target = Some(percent);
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
    let mut state = STATE.lock();
    if matches!(*state, State::Unknown) && (wanted || dark) {
        *state = find().map_or(State::None, State::Found);
    }
    let State::Found(display) = &mut *state else {
        return false;
    };
    if now_ns < display.next_ns {
        return false;
    }
    display.next_ns = next_brightness_poll_ns(now_ns);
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
        BrightnessTickOutcome::Updated => true,
        BrightnessTickOutcome::NoUiChange => false,
        BrightnessTickOutcome::GpuSilent => {
            crate::kprintln!("[brightness] the GPU does not answer");
            *state = State::None;
            true
        }
    }
}

fn find() -> Option<Display> {
    let tables = crate::acpi::code_tables();
    let mailbox = Mailbox::find(tables.iter().map(Vec::as_slice))?;
    const DISPLAY: u8 = 0x03;
    let mut gpus = crate::pci::devices()
        .into_iter()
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
