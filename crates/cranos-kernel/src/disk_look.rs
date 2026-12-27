//! What the settings and the launcher show of the disks. The look at the disks runs beside the desktop.
use alloc::rc::Rc;
use alloc::string::String;
use core::cell::RefCell;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::storage_fs_hotpath::write_found_programs_toast_into;

use crate::read_later::{Look, read_later};
use crate::sync::SpinMutex;
use crate::system_config::{self, StorageSnapshot};
use crate::ui::UiShared;
use crate::vr_games::{self, DiscoveredVrGame};
use crate::{app_registry, cpu, desktop, fat32, lock_screen, system_ui};

static LOOK: SpinMutex<Look<(app_registry::Found, Vec<DiscoveredVrGame>, StorageSnapshot)>> =
    SpinMutex::new(Look::new());
static RUNNING: AtomicBool = AtomicBool::new(false);
static TELL: AtomicBool = AtomicBool::new(false);
static NO_PROGRAM: AtomicBool = AtomicBool::new(false);
static LED: AtomicBool = AtomicBool::new(false);

/// Looks at the disks again. The windows show the last look until this one ends.
pub fn start() {
    let mut look = LOOK.lock();
    look.start(async {
        let found = read_later(app_registry::find).await;
        let games = read_later(vr_games::find).await;
        let sizes = fat32::sizes_later().await;
        let images = found.all_images();
        let storage =
            read_later(|| system_config::storage_snapshot(images.clone(), sizes.clone())).await;
        (found, games, storage)
    });
    RUNNING.store(true, Ordering::Release);
}

pub fn is_running() -> bool {
    RUNNING.load(Ordering::Acquire)
}

/// Looks for programs because the person asked for it. This look trusts no earlier one.
pub fn find_programs() {
    crate::ext4::forget_images();
    TELL.store(true, Ordering::Relaxed);
    start();
}

/// One step of the look. Returns true while it runs.
pub fn poll(shared: &Rc<RefCell<UiShared>>) -> bool {
    if !RUNNING.load(Ordering::Acquire) {
        lead_to_first_program(shared);
        return false;
    }
    let (finished, running) = {
        let mut look = LOOK.lock();
        let finished = look.poll();
        let running = look.is_running();
        RUNNING.store(running, Ordering::Release);
        (finished, running)
    };
    if let Some((found, games, storage)) = finished {
        vr_games::show(games);
        crate::vr_captures::set_storage_root(storage.captures_root.clone());
        let programs = app_registry::show(found);
        NO_PROGRAM.store(!app_registry::has_installed_programs(), Ordering::Relaxed);
        let mut s = shared.borrow_mut();
        s.storage_snapshot = storage;
        if TELL.swap(false, Ordering::Relaxed) {
            let mut msg = String::with_capacity(24);
            write_found_programs_toast_into(programs, &mut msg);
            s.desktop.show_toast(msg, cpu::now_nanos());
        }
        if !NO_PROGRAM.load(Ordering::Relaxed) {
            s.desktop.notices.list.answered(system_ui::INSTALLER);
        }
        s.notify();
    }
    lead_to_first_program(shared);
    running
}

fn lead_to_first_program(shared: &Rc<RefCell<UiShared>>) {
    if !NO_PROGRAM.load(Ordering::Relaxed) || lock_screen::is_shown() {
        return;
    }
    let mut s = shared.borrow_mut();
    let at_installer = s.desktop.is_visible(desktop::AppId::Triage)
        && s.system_tab == system_ui::SystemTab::Installer;
    let first = !LED.swap(true, Ordering::Relaxed);
    if at_installer {
        if s.desktop.notices.list.answered(system_ui::INSTALLER) {
            s.notify();
        }
    } else if first {
        let text = "Choose your first program in App Installer.";
        s.desktop
            .notices
            .list
            .ask(text, system_ui::INSTALLER, cpu::now_nanos());
        s.notify();
    }
}
