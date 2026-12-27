//! Reads the battery and the power supply of a laptop. This file writes nothing to the controller.
//! The names in the ACPI tables give the places of the registers, see [`cranos_runtime::battery`].

use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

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
    scratch_a: Vec<u8>,
    scratch_b: Vec<u8>,
}

static STATE: SpinMutex<State> = SpinMutex::new(State {
    source: Source::Unknown,
    watch: Watch::new(),
    next_ns: 0,
    scratch_a: Vec::new(),
    scratch_b: Vec::new(),
});
static NEXT_POLL_NS: AtomicU64 = AtomicU64::new(0);
static HAS_SUPPLY: AtomicBool = AtomicBool::new(false);

pub struct Change {
    pub warning: Option<String>,
}

/// The last reading. `None` without the registers.
pub fn supply() -> Option<Supply> {
    if !HAS_SUPPLY.load(Ordering::Acquire) {
        return None;
    }
    STATE.lock().watch.supply()
}

/// Reads the registers from time to time. Returns something when the desktop shows new values.
pub fn poll(now_ns: u64) -> Option<Change> {
    if now_ns < NEXT_POLL_NS.load(Ordering::Relaxed) {
        return None;
    }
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
        NEXT_POLL_NS.store(u64::MAX, Ordering::Relaxed);
        return None;
    };
    NEXT_POLL_NS.store(state.next_ns, Ordering::Relaxed);
    let State {
        watch,
        scratch_a,
        scratch_b,
        ..
    } = &mut *state;
    if !copy_into(&registers, scratch_a, scratch_b) {
        return None;
    }
    let next = registers.read(scratch_a)?;
    let before = watch.supply();
    let warning = watch.update(next);
    let after = watch.supply();
    HAS_SUPPLY.store(after.is_some(), Ordering::Release);
    (warning.is_some() || before != after).then_some(Change { warning })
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

fn read_window(registers: &Registers, dst: &mut Vec<u8>) {
    let len = registers.window();
    dst.resize(len, 0);
    let base = registers.address();
    for (at, byte) in dst.iter_mut().enumerate() {
        *byte = unsafe { ((base + at as u64) as *const u8).read_volatile() };
    }
}

fn copy_into(registers: &Registers, last: &mut Vec<u8>, next: &mut Vec<u8>) -> bool {
    read_window(registers, last);
    for _ in 0..3 {
        read_window(registers, next);
        if next == last {
            return true;
        }
        core::mem::swap(last, next);
    }
    false
}
