//! The keys and the buttons of a computer that come from the firmware and not from the keyboard.

use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::acpi_events::{Event, Events};
use cranos_runtime::acpi_sleep::{
    POWER_BUTTON_STATUS, PowerPorts, SLEEP_BUTTON_STATUS, WAKE_STATUS,
};

use crate::pci::{inw, outw};
use crate::sync::SpinMutex;

const EVERY_NS: u64 = 50_000_000;

struct Buttons {
    ports: PowerPorts,
    events: Events,
    next_ns: u64,
}

static BUTTONS: SpinMutex<Option<Buttons>> = SpinMutex::new(None);
static NEXT_POLL_NS: AtomicU64 = AtomicU64::new(u64::MAX);

fn fixed_button_mask(ports: &PowerPorts) -> u16 {
    let mut mask = 0u16;
    if ports.fixed_button {
        mask |= POWER_BUTTON_STATUS;
    }
    if ports.fixed_sleep_button {
        mask |= SLEEP_BUTTON_STATUS;
    }
    mask
}

/// Takes the power button and the events of the controller from the firmware. The firmware turns the
/// computer off at once when it keeps the button.
pub fn init() {
    let Some(ports) = crate::acpi::power_ports() else {
        return;
    };
    if !crate::acpi::enter_acpi_mode(ports) {
        crate::kprintln!("[buttons] the firmware keeps the power button");
        return;
    }
    let tables = crate::acpi::code_tables();
    let mut slices = Vec::with_capacity(tables.len());
    for table in &tables {
        slices.push(table.as_slice());
    }
    let events = Events::find(&slices);
    if let Some(status) = ports.status_a {
        let mask = fixed_button_mask(&ports);
        if mask != 0 {
            // The register behind the status chooses the events. No interrupt handler uses them.
            unsafe {
                outw(status, mask);
                outw(status + 2, inw(status + 2) | mask);
            }
        }
    }
    crate::kprintln!(
        "[buttons] fixed power button: {}, fixed sleep button: {}, controller: {events:?}",
        ports.fixed_button,
        ports.fixed_sleep_button
    );
    let mut guard = BUTTONS.lock();
    *guard = Some(Buttons {
        ports,
        events,
        next_ns: 0,
    });
    NEXT_POLL_NS.store(0, Ordering::Release);
}

/// Returns the last press.
pub fn poll(now_ns: u64) -> Option<Event> {
    if now_ns < NEXT_POLL_NS.load(Ordering::Acquire) {
        return None;
    }
    let mut guard = BUTTONS.lock();
    let buttons = guard.as_mut().filter(|buttons| now_ns >= buttons.next_ns)?;
    let next = now_ns.saturating_add(EVERY_NS);
    buttons.next_ns = next;
    NEXT_POLL_NS.store(next, Ordering::Release);
    if let Some(status) = buttons.ports.status_a {
        let cur = unsafe { inw(status) };
        let fired = if buttons.ports.fixed_button && (cur & POWER_BUTTON_STATUS) != 0 {
            Some((POWER_BUTTON_STATUS, Event::PowerButton))
        } else if buttons.ports.fixed_sleep_button && (cur & SLEEP_BUTTON_STATUS) != 0 {
            Some((SLEEP_BUTTON_STATUS, Event::SleepButton))
        } else {
            None
        };
        if let Some((bit, event)) = fired {
            unsafe { outw(status, bit) };
            return Some(event);
        }
    }
    if buttons.events.is_empty() {
        return None;
    }
    buttons.events.of(crate::power::controller_event()?)
}

/// Clears wake/button status latches and re-arms fixed power-button enable bits after S3 resume.
pub fn resume_after_s3() {
    let mut guard = BUTTONS.lock();
    let Some(buttons) = guard.as_mut() else {
        return;
    };
    buttons.next_ns = 0;
    NEXT_POLL_NS.store(0, Ordering::Release);
    for status in [buttons.ports.status_a, buttons.ports.status_b]
        .into_iter()
        .flatten()
    {
        unsafe {
            outw(
                status,
                WAKE_STATUS | POWER_BUTTON_STATUS | SLEEP_BUTTON_STATUS,
            )
        };
    }
    if let Some(status) = buttons.ports.status_a {
        let mask = fixed_button_mask(&buttons.ports);
        if mask != 0 {
            unsafe {
                outw(status + 2, inw(status + 2) | mask);
            }
        }
    }
}
