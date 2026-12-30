use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::ended_program::Panels;
use cranos_runtime::linux_app::Entry;
use cranos_runtime::surface::Binding;

use crate::sync::SpinMutex;
use crate::{live_window, storage_bridge};

pub(super) static PANELS: SpinMutex<Panels<Entry>> = SpinMutex::new(Panels::new());
pub(super) static HAS_PANELS: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum WaitingKind {
    Uefi,
    Linux { is_app: bool },
}

pub(super) struct Waiting {
    pub(super) guest: Binding,
    pub(super) name: String,
    pub(super) seen: bool,
    pub(super) kind: WaitingKind,
}

pub(super) static WAITING: SpinMutex<Vec<Waiting>> = SpinMutex::new(Vec::new());
pub(super) static HAS_WAITING: AtomicBool = AtomicBool::new(false);
pub(super) const WAITING_ID: u64 = 1 << 63;
pub(super) static ENDED_BY_MEMORY: SpinMutex<Vec<Binding>> = SpinMutex::new(Vec::new());
pub(super) static HAS_ENDED_BY_MEMORY: AtomicBool = AtomicBool::new(false);

pub(super) static REFUSED: SpinMutex<Option<Shown>> = SpinMutex::new(None);
pub(super) static HAS_REFUSED: AtomicBool = AtomicBool::new(false);
pub(super) const REFUSED_ID: u64 = 1 << 62;

/// What the desktop shows for a program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shown {
    pub id: u64,
    pub title: String,
    pub text: String,
    /// The button that starts the program, or that helps in another way.
    pub button: Option<&'static str>,
}

pub(super) fn waiting_id(guest: Binding) -> u64 {
    WAITING_ID | guest.instance
}

pub(super) fn place_of(entry: &Entry) -> Option<usize> {
    live_window::catalog().iter().position(|other| {
        other.image() == entry.image()
            && other.program() == entry.program()
            && other.home_dir == entry.home_dir
    })
}

pub(super) fn add(name: String, entry: Option<Entry>) {
    let entry = entry.filter(|entry| place_of(entry).is_some());
    let mut panels = PANELS.lock();
    panels.add(name, entry, None);
    HAS_PANELS.store(true, Ordering::Release);
}

pub(super) fn add_closed_home(name: &str, entry: &Entry) -> bool {
    let Some(why) = entry
        .home_dir
        .as_deref()
        .and_then(storage_bridge::why_home_is_closed)
    else {
        return false;
    };
    let mut panels = PANELS.lock();
    panels.add(name.into(), Some(entry.clone()), Some(why));
    HAS_PANELS.store(true, Ordering::Release);
    true
}
