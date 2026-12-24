//! Reads the battery and the power supply of a laptop. This file writes nothing to the controller.
//! The names in the ACPI tables give the places of the registers, see [`cranos_runtime::battery`].

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::battery::{Registers, Supply, Watch};

use crate::sync::SpinMutex;

const EVERY_NS: u64 = 2_000_000_000;

enum Source {
    Unknown,
    None,
    Found(Registers),
}

struct State {
    source: Source,
    watch: Watch,
    next_ns: u64,
}

static STATE: SpinMutex<State> =
    SpinMutex::new(State { source: Source::Unknown, watch: Watch::new(), next_ns: 0 });

pub struct Change {
    pub warning: Option<String>,
}

/// The last reading. `None` without the registers.
pub fn supply() -> Option<Supply> {
    STATE.lock().watch.supply()
}

/// Reads the registers from time to time. Returns something when the desktop shows new values.
pub fn poll(now_ns: u64) -> Option<Change> {
    let mut state = STATE.lock();
    if now_ns < state.next_ns {
        return None;
    }
    state.next_ns = now_ns.saturating_add(EVERY_NS);
    if matches!(state.source, Source::Unknown) {
        state.source = find();
    }
    let Source::Found(registers) = state.source else {
        state.next_ns = u64::MAX;
        return None;
    };
    let next = registers.read(&copy(&registers)?)?;
    let before = state.watch.supply();
    let warning = state.watch.update(next);
    (warning.is_some() || before != state.watch.supply()).then_some(Change { warning })
}

fn find() -> Source {
    let tables = crate::acpi::code_tables();
    let Some(registers) = Registers::find(tables.iter().map(Vec::as_slice)) else {
        return Source::None;
    };
    let (address, len) = (registers.address(), registers.window());
    if let Err(why) = crate::ring0::map_mmio_uc(address, len as u64) {
        crate::kprintln!("[battery] the registers at {address:#x} have no use: {why}");
        return Source::None;
    }
    crate::kprintln!("[battery] registers at {address:#x}, {len} bytes");
    Source::Found(registers)
}

/// Copies the registers. The controller can change a number between two bytes, so two copies must
/// have the same content.
fn copy(registers: &Registers) -> Option<Vec<u8>> {
    let read = || -> Vec<u8> {
        (0..registers.window() as u64)
            .map(|at| unsafe { ((registers.address() + at) as *const u8).read_volatile() })
            .collect()
    };
    let mut last = read();
    for _ in 0..3 {
        let next = read();
        if next == last {
            return Some(next);
        }
        last = next;
    }
    None
}
