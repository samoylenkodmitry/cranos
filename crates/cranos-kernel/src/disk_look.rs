//! What the settings and the launcher show of the disks. The look at the disks runs beside the desktop.
use alloc::format;
use alloc::rc::Rc;
use core::cell::RefCell;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::read_later::{Look, read_later};
use crate::sync::SpinMutex;
use crate::system_config::{self, StorageSnapshot};
use crate::ui::UiShared;
use crate::ui_kit::counted;
use crate::vr_games::{self, DiscoveredVrGame};
use crate::{app_registry, cpu, fat32};

static LOOK: SpinMutex<Look<(app_registry::Found, Vec<DiscoveredVrGame>, StorageSnapshot)>> = SpinMutex::new(Look::new());
/// The person asked for the programs and gets their number.
static TELL: AtomicBool = AtomicBool::new(false);

/// Looks at the disks again. The windows show the last look until this one ends.
pub fn start() {
    LOOK.lock().start(async {
        let found = read_later(app_registry::find).await;
        let games = read_later(vr_games::find).await;
        let sizes = fat32::sizes_later().await;
        let images = found.all_images();
        let storage = read_later(|| system_config::storage_snapshot(images.clone(), sizes.clone())).await;
        (found, games, storage)
    });
}

pub fn is_running() -> bool {
    LOOK.lock().is_running()
}

/// Looks for programs because the person asked for it.
pub fn find_programs() {
    TELL.store(true, Ordering::Relaxed);
    start();
}

/// One step of the look. Returns true while it runs.
pub fn poll(shared: &Rc<RefCell<UiShared>>) -> bool {
    let mut look = LOOK.lock();
    if let Some((found, games, storage)) = look.poll() {
        vr_games::show(games);
        crate::vr_captures::set_storage_root(storage.captures_root.clone());
        let programs = app_registry::show(found);
        let mut s = shared.borrow_mut();
        s.storage_snapshot = storage;
        if TELL.swap(false, Ordering::Relaxed) {
            s.desktop.show_toast(format!("Found {}", counted(programs, "program", "programs")), cpu::now_nanos());
        }
        s.notify();
    }
    look.is_running()
}
