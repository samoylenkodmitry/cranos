use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use cranos_runtime::stick::Volume;
use cranos_runtime::sticks::{Row, Sticks};

use crate::storage_bridge as bridge;
use crate::sync::SpinMutex;

pub(super) type Job<T> = Pin<Box<dyn Future<Output = T> + Send>>;

pub(super) struct Look {
    pub(super) number: usize,
    pub(super) product: String,
    pub(super) work: Job<Option<Vec<Volume>>>,
}

pub(super) struct Work {
    pub(super) sticks: Sticks,
    pub(super) known: Vec<usize>,
    pub(super) looks: Vec<Look>,
    pub(super) quiet: Vec<usize>,
    pub(super) started: bool,
    pub(super) shown: Vec<Row>,
    // Reused buffers for steady-state zero-alloc polling and departure sweeps.
    pub(super) scratch_rows: Vec<Row>,
    pub(super) scratch_gone: Vec<usize>,
    pub(super) scratch_done: Vec<(usize, String, Option<Vec<Volume>>)>,
}

pub(super) static WORK: SpinMutex<Work> = SpinMutex::new(Work {
    sticks: Sticks::new(),
    known: Vec::new(),
    looks: Vec::new(),
    quiet: Vec::new(),
    started: false,
    shown: Vec::new(),
    scratch_rows: Vec::new(),
    scratch_gone: Vec::new(),
    scratch_done: Vec::new(),
});
pub(super) static REVISION: AtomicU32 = AtomicU32::new(0);
pub(super) static HAS_JOBS: AtomicBool = AtomicBool::new(false);
pub(super) static HAS_LOOKS: AtomicBool = AtomicBool::new(false);
pub(super) static JOBS: SpinMutex<Vec<Job<()>>> = SpinMutex::new(Vec::new());

pub(super) fn say(text: String) {
    crate::kprintln!("[sticks] {text}");
    crate::zygote_bridge::set_notice(text);
}

/// A window shows other rows when this number changes.
pub fn revision() -> u32 {
    REVISION.load(Ordering::Relaxed)
}

/// Returns true while CranOS looks at a new stick or does a job of a person.
pub fn is_busy() -> bool {
    HAS_JOBS.load(Ordering::Acquire) || HAS_LOOKS.load(Ordering::Acquire)
}

/// The volumes of the sticks for a person.
pub fn rows() -> Vec<Row> {
    WORK.lock().sticks.rows()
}

/// The names of the volumes that a guest has open.
pub fn open_volumes() -> Vec<String> {
    let mut vols = {
        let mut work = WORK.lock();
        let Work {
            sticks,
            scratch_rows,
            ..
        } = &mut *work;
        sticks.write_rows_into(scratch_rows);
        let mut out = Vec::new();
        for row in scratch_rows.iter() {
            if row.open {
                out.push(row.vol.clone());
            }
        }
        out
    };
    vols.retain(|vol| bridge::active_service_vol(vol).is_some());
    vols
}

/// Reason why nobody can change files on this volume of a stick.
pub fn read_only(vol: &str) -> Option<String> {
    WORK.lock().sticks.find(vol)?.read_only(vol)
}

/// Returns the place of the storage guest that has this volume.
pub fn place(vol: &str) -> Option<usize> {
    WORK.lock().sticks.place(vol).ok()
}

/// Says why this volume has no storage guest. `None` means that it has one.
pub fn why_gone(vol: &str) -> Option<String> {
    WORK.lock().sticks.place(vol).err()
}
