use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::AtomicBool;

use cranos_runtime::file_ops::{Change, Done, Place, Progress, Survey};

use crate::build_job::{Receipt, Slot};
use crate::ext4::FsDirEntry;
use crate::sync::SpinMutex;

pub(super) const MAX_WAITING: usize = 32;
pub(super) const MAX_REPORTS: usize = 32;

pub(super) type Outcome = Result<Done, String>;

/// A change that ended.
#[derive(Clone, Debug)]
pub struct Report {
    pub id: u64,
    pub change: Change,
    pub result: Result<Done, String>,
}

/// The running change.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Running {
    pub id: u64,
    pub doing: &'static str,
    pub progress: Progress,
}

/// What the service read for the window.
#[derive(Clone)]
pub struct Look {
    pub folder: Place,
    /// Entries of the folder, when the window asked for them.
    pub entries: Option<Result<Vec<FsDirEntry>, String>>,
}

/// One step of the work. The main loop calls it in every pass.
pub struct Step {
    pub busy: bool,
    pub ended: Option<Report>,
    pub look: Option<Look>,
}

pub(super) struct Known {
    pub(super) vol: String,
    pub(super) generation: u64,
    pub(super) survey: Result<Survey, String>,
}

pub(super) struct Work {
    pub(super) waiting: VecDeque<(u64, Change)>,
    pub(super) stopped: VecDeque<(u64, Change)>,
    pub(super) running: Option<(u64, Change, Receipt<Outcome>)>,
    pub(super) reports: VecDeque<Report>,
    pub(super) look_next: Option<(Place, bool)>,
    pub(super) looking: Option<Receipt<Option<Look>>>,
    pub(super) known: Vec<Known>,
}

pub(super) static WORK: SpinMutex<Work> = SpinMutex::new(Work {
    waiting: VecDeque::new(),
    stopped: VecDeque::new(),
    running: None,
    reports: VecDeque::new(),
    look_next: None,
    looking: None,
    known: Vec::new(),
});
pub(super) static CHANGE_JOB: SpinMutex<Slot<Outcome>> = SpinMutex::new(Slot::new());
pub(super) static LOOK_JOB: SpinMutex<Slot<Option<Look>>> = SpinMutex::new(Slot::new());
pub(super) static ACTIVE: AtomicBool = AtomicBool::new(false);
pub(super) static STOP: AtomicBool = AtomicBool::new(false);
pub(super) static PROGRESS: SpinMutex<Progress> = SpinMutex::new(Progress {
    done: 0,
    name: String::new(),
    bytes: 0,
    all: 0,
});

pub(super) fn known(vol: &str) -> Option<Survey> {
    WORK.lock()
        .known
        .iter()
        .find(|known| known.vol == vol)?
        .survey
        .clone()
        .ok()
}

pub(super) fn has_known_survey(vol: &str) -> bool {
    WORK.lock()
        .known
        .iter()
        .find(|known| known.vol == vol)
        .is_some_and(|known| known.survey.is_ok())
}
