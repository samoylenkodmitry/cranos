use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use cranos_runtime::application::{Package, Session};
use cranos_runtime::lifecycle::Lifecycle;
use cranos_runtime::saved_apps::{Disk, Journal, SLOTS};

use crate::{build_service, cpu, elf_loader};

use super::app::{App, Revision};

pub(super) struct Esp;

impl Disk for Esp {
    fn read(&self, path: &str, limit: usize) -> Result<Option<Vec<u8>>, &'static str> {
        match crate::fat32::read_file(path, limit) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(crate::fat32::NOT_FOUND) => Ok(None),
            Err(e) => Err(e),
        }
    }

    fn write(&mut self, path: &str, bytes: &[u8]) -> Result<(), &'static str> {
        crate::fat32::save(path, bytes)
    }
}

static FREE: Mutex<Vec<Journal>> = Mutex::new(Vec::new());
static APPS: Mutex<Vec<App>> = Mutex::new(Vec::new());
static HAS_ANY: AtomicBool = AtomicBool::new(false);
static HAS_VISIBLE: AtomicBool = AtomicBool::new(false);
static DIRTY: AtomicBool = AtomicBool::new(false);
static REV: AtomicU64 = AtomicU64::new(0);
static LAST: AtomicU64 = AtomicU64::new(0);

pub(super) fn free() -> MutexGuard<'static, Vec<Journal>> {
    FREE.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn apps() -> MutexGuard<'static, Vec<App>> {
    APPS.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn sync_visible(list: &[App]) {
    HAS_ANY.store(!list.is_empty(), Ordering::Release);
    HAS_VISIBLE.store(
        list.iter().any(|a| a.life.status().surface.is_some()),
        Ordering::Release,
    );
}

pub(super) fn has_any() -> bool {
    HAS_ANY.load(Ordering::Acquire)
}

pub(super) fn has_visible() -> bool {
    HAS_VISIBLE.load(Ordering::Acquire)
}

pub(super) fn now() -> u64 {
    cpu::now_nanos() / 1_000_000
}

pub(super) fn dirty() {
    DIRTY.store(true, Ordering::Release);
}

pub fn revision() -> u64 {
    REV.load(Ordering::Acquire)
}

pub fn poll() -> bool {
    let t = now();
    let mut changed = DIRTY.swap(false, Ordering::AcqRel);
    if has_visible() && t.saturating_sub(LAST.load(Ordering::Relaxed)) >= 50 {
        LAST.store(t, Ordering::Relaxed);
        changed |= apps()
            .iter()
            .any(|a| a.life.status().surface.is_some() && a.session.ticking(t));
    }
    if changed {
        REV.fetch_add(1, Ordering::Release);
    }
    changed
}

/// Validate the file format at boot. Run restored code only on explicit use.
pub fn restore() {
    let mut list = apps();
    for slot in (0..SLOTS).rev() {
        let loaded = Journal::recover(&Esp, slot, Session::restore, |name, image, session| {
            let program = Package::parse(name, image.source, image.metadata)?;
            program.check(session)?;
            let build = image.build;
            let bytes = image.elf.to_vec();
            let plan =
                elf_loader::parse_and_validate(&bytes).map_err(|_| "invalid app executable")?;
            let labels = Arc::<[String]>::from(program.labels());
            Ok(Revision {
                build,
                program,
                labels,
                bytes,
                plan,
                needs_preview: true,
            })
        });
        match loaded {
            Ok((journal, None)) => free().push(journal),
            Ok((journal, Some(app))) => {
                if list
                    .iter()
                    .any(|a| a.name == app.name || a.instance == app.instance)
                {
                    crate::kprintln!("[rust_app] duplicate identity in slot {}", slot);
                    continue;
                }
                let high = app
                    .current
                    .build
                    .max(app.previous.as_ref().map_or(0, |p| p.build));
                build_service::reserve_build_ids(high);
                crate::kprintln!(
                    "[rust_app] restored {} build={} schema={}",
                    app.name,
                    app.current.build,
                    app.state.schema()
                );
                list.push(App {
                    name: app.name,
                    instance: app.instance,
                    current: app.current,
                    previous: app.previous,
                    session: app.state,
                    previous_state: app.previous_state,
                    draft: None,
                    life: Lifecycle::register(),
                    fault: false,
                    saved: Some(journal),
                    window: None,
                });
            }
            Err(e) => crate::kprintln!("[rust_app] skipped slot {}: {}", slot, e),
        }
    }
    if !list.is_empty() {
        HAS_ANY.store(true, Ordering::Release);
        dirty();
    }
}

pub fn checkpoint() {
    // A remote reboot can be requested during an I/O pump.
    if let Ok(mut list) = APPS.try_lock() {
        for app in list.iter_mut() {
            if let Err(e) = app.checkpoint() {
                crate::kprintln!("[rust_app] could not checkpoint {}: {}", app.name, e);
            }
        }
    }
}
