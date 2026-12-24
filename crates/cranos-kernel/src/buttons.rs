//! The keys and the buttons of a computer that come from the firmware and not from the keyboard.

use alloc::vec::Vec;

use cranos_runtime::acpi_events::{Event, Events};
use cranos_runtime::acpi_sleep::{POWER_BUTTON_STATUS, PowerPorts};
use cranos_runtime::lid::{Change, Lid, Sensor};

use crate::pci::{inw, outw};
use crate::sync::SpinMutex;

const EVERY_NS: u64 = 50_000_000;
const LID_EVERY_NS: u64 = 500_000_000;

struct Buttons {
    ports: PowerPorts,
    events: Events,
    next_ns: u64,
}

struct LidState {
    sensor: Option<Sensor>,
    lid: Lid,
    next_ns: u64,
}

static BUTTONS: SpinMutex<Option<Buttons>> = SpinMutex::new(None);
static LID: SpinMutex<LidState> = SpinMutex::new(LidState { sensor: None, lid: Lid::new(), next_ns: 0 });

/// Takes the power button and the events of the controller from the firmware. The firmware turns the
/// computer off at once when it keeps the button.
pub fn init() {
    let tables = crate::acpi::code_tables();
    let tables: Vec<&[u8]> = tables.iter().map(Vec::as_slice).collect();
    LID.lock().sensor = Sensor::find(&tables).filter(|sensor| {
        let mapped = crate::ring0::map_mmio_uc(sensor.address(), 1);
        crate::kprintln!("[buttons] lid {sensor:?}, mapped: {}", mapped.is_ok());
        mapped.is_ok()
    });
    let Some(ports) = crate::acpi::power_ports() else { return };
    if !crate::acpi::enter_acpi_mode(ports) {
        crate::kprintln!("[buttons] the firmware keeps the power button");
        return;
    }
    let events = Events::find(&tables);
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

/// Returns what the lid did. `event`: the controller told something about it. CranOS only reads the
/// register of the firmware.
pub fn lid(event: bool, dark: bool, now_ns: u64) -> Option<Change> {
    let mut state = LID.lock();
    let Some(sensor) = state.sensor else {
        return event.then(|| Lid::event(dark));
    };
    if !event && now_ns < state.next_ns {
        return None;
    }
    state.next_ns = now_ns.saturating_add(LID_EVERY_NS);
    let byte = unsafe { (sensor.address() as *const u8).read_volatile() };
    state.lid.read(sensor.is_open(byte))
}
