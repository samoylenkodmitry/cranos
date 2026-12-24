//! Looks for the models on the disks while the desktop goes on.
use alloc::rc::Rc;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::ext4::{self, DiscoveredModel};
use crate::net::{self, PendingHttpAction};
use crate::read_later::Look;
use crate::sync::SpinMutex;
use crate::ui::UiShared;

static LOOK: SpinMutex<Look<Vec<DiscoveredModel>>> = SpinMutex::new(Look::new());
/// The Models window shows the result.
static FOR_WINDOW: AtomicBool = AtomicBool::new(false);
/// Connections that wait for the list.
static LISTS: SpinMutex<Vec<usize>> = SpinMutex::new(Vec::new());
/// Requests that load a model. They wait for the first list.
static LOADS: SpinMutex<Vec<PendingHttpAction>> = SpinMutex::new(Vec::new());

fn start() {
    let mut look = LOOK.lock();
    if !look.is_running() {
        look.start(ext4::discover_models_later());
    }
}

pub fn start_for_window() {
    FOR_WINDOW.store(true, Ordering::Relaxed);
    start();
}

pub fn start_for_list(conn_idx: usize) {
    LISTS.lock().push(conn_idx);
    start();
}

/// Runs `load` again when the list of the Models window is there.
pub fn start_for_load(load: PendingHttpAction) {
    LOADS.lock().push(load);
    start_for_window();
}

/// Returns true while the Models window waits for a new list.
pub fn is_searching() -> bool {
    FOR_WINDOW.load(Ordering::Relaxed)
}

/// Does one short step. Returns true while a look runs.
pub fn poll(shared: &Rc<RefCell<UiShared>>) -> bool {
    let found = LOOK.lock().poll();
    let Some(models) = found else { return LOOK.lock().is_running() };
    for conn_idx in core::mem::take(&mut *LISTS.lock()) {
        net::finish_model_list(conn_idx, &models);
    }
    if FOR_WINDOW.swap(false, Ordering::Relaxed) {
        let mut s = shared.borrow_mut();
        s.discovered_models = models;
        s.models_scanned = true;
        s.notify();
    }
    for load in core::mem::take(&mut *LOADS.lock()) {
        net::put_back_http_action(load);
    }
    false
}
