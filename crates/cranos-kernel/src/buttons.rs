//! The keys and the buttons of a computer that come from the firmware and not from the keyboard.

use alloc::vec::Vec;

use cranos_runtime::acpi_events::{Event, Events};
use cranos_runtime::acpi_sleep::{POWER_BUTTON_STATUS, PowerPorts, WAKE_STATUS};

use crate::pci::{inw, outw};
use crate::sync::SpinMutex;

const EVERY_NS: u64 = 50_000_000;

struct Buttons {
    ports: PowerPorts,
    events: Events,
    next_ns: u64,
}

static BUTTONS: SpinMutex<Option<Buttons>> = SpinMutex::new(None);

/// Takes the power button and the events of the controller from the firmware. The firmware turns the
/// computer off at once when it keeps the button.
pub fn init() {
    let Some(ports) = crate::acpi::power_ports() else { return };
    if !crate::acpi::enter_acpi_mode(ports) {
        crate::kprintln!("[buttons] the firmware keeps the power button");
        return;
    }
    let tables = crate::acpi::code_tables();
    let events = Events::find(&tables.iter().map(Vec::as_slice).collect::<Vec<_>>());
    if let Some(status) = ports.status_a.filter(|_| ports.fixed_button) {
        // The register behind the status chooses the events. No interrupt handler uses them.
        unsafe {
            outw(status, POWER_BUTTON_STATUS);
            outw(status + 2, inw(status + 2) | POWER_BUTTON_STATUS);
        }
    }
    crate::kprintln!("[buttons] fixed power button: {}, controller: {events:?}", ports.fixed_button);
    *BUTTONS.lock() = Some(Buttons { ports, events, next_ns: 0 });
}

/// Returns the last press.
pub fn poll(now_ns: u64) -> Option<Event> {
    let mut guard = BUTTONS.lock();
    let buttons = guard.as_mut().filter(|buttons| now_ns >= buttons.next_ns)?;
    buttons.next_ns = now_ns.saturating_add(EVERY_NS);
    if let Some(status) = buttons.ports.status_a.filter(|_| buttons.ports.fixed_button)
        && unsafe { inw(status) } & POWER_BUTTON_STATUS != 0
    {
        unsafe { outw(status, POWER_BUTTON_STATUS) };
        return Some(Event::PowerButton);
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
    for status in [buttons.ports.status_a, buttons.ports.status_b].into_iter().flatten() {
        unsafe { outw(status, WAKE_STATUS | POWER_BUTTON_STATUS) };
    }
    if let Some(status) = buttons.ports.status_a.filter(|_| buttons.ports.fixed_button) {
        unsafe {
            outw(status + 2, inw(status + 2) | POWER_BUTTON_STATUS);
        }
    }
}
