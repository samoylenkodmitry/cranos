use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use core::cell::RefCell;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::file_ops::downloads;
use cranos_runtime::file_ops::{Change, Way};

use crate::desktop::{AppId, InputTarget};
use crate::file_ops;
use crate::ui::UiShared;

use super::super::menus::start_rename;
use super::super::state::{Bar, DOWNLOADS_CACHE, SETTLE_NS, SHOW_WORK_NS, programs_from_catalog};
use super::async_read::poll_request;
use super::input::reveal;

static SETTLED: AtomicU64 = AtomicU64::new(0);

/// Runs the changes of files and shows what they did. Returns true while a change runs.
pub fn poll(shared: &Rc<RefCell<UiShared>>) -> bool {
    let step = file_ops::poll();
    let now = crate::cpu::now_nanos();
    let mut s = shared.borrow_mut();
    if let Some(report) = step.ended {
        let mine = s.files.waits == Some(report.id);
        let shown = s.desktop.is_visible(AppId::Files);
        let here = s.files.place();
        // The cut items are at their new place, so nobody can paste them again.
        if let (
            Ok(done),
            Change::Transfer {
                way: Way::Move,
                items,
                ..
            },
        ) = (&report.result, &report.change)
            && done.asks.is_empty()
            && s.files
                .clip
                .as_ref()
                .is_some_and(|(way, clip)| *way == Way::Move && clip == items)
        {
            s.files.clip = None;
        }
        let touches_here = here
            .as_ref()
            .is_some_and(|here| report.change.touches(here.vol()));
        if mine {
            s.files.waits = None;
            if let (Ok(done), Some(here)) = (&report.result, &here) {
                let names = done
                    .places
                    .iter()
                    .filter(|place| place.parent() == *here)
                    .map(|place| String::from(place.name()))
                    .collect();
                s.files.next = Some((
                    names,
                    matches!(report.change, Change::NewFolder { name: None, .. }),
                ));
            }
        }
        let toast = match report.result {
            Ok(done) => {
                if mine {
                    let toast = (!shown).then(|| done.message.clone());
                    if !done.asks.is_empty() {
                        s.files.bar = Some(Bar::Taken(Box::new(report.change), done.message));
                    } else {
                        s.files.status = done.message;
                    }
                    toast
                } else {
                    None
                }
            }
            Err(why) => {
                if mine {
                    let toast = (!shown).then(|| why.clone());
                    s.files.bar = Some(Bar::Said(why));
                    toast
                } else {
                    None
                }
            }
        };
        if let Some(text) = toast {
            s.desktop.show_toast(text, now);
        }
        if touches_here && let Some(here) = here {
            file_ops::ask_look(here, true);
        }
        s.notify();
    }
    if let Some(look) = step.look {
        take_look(&mut s, look);
    }
    let reads = poll_request(&mut s);
    show_work(&mut s, now);
    // Another window has the keyboard now, so the name is ready.
    if s.files.rename.is_some() && s.desktop.active_input != InputTarget::FilesName {
        s.files.finish_name();
        s.notify();
    }
    if s.desktop.is_visible(AppId::Files)
        && now.saturating_sub(SETTLED.load(Ordering::Relaxed)) >= SETTLE_NS
    {
        SETTLED.store(now, Ordering::Relaxed);
        settle(&mut s);
    }
    step.busy || reads
}

fn settle(s: &mut UiShared) {
    let before_level = s.files.level;
    let before_live = s.files.live;
    let before_closed = core::mem::take(&mut s.files.closed);
    let live = s.files.live;
    s.files.locate();
    // The list on the screen does not change here, so its reader stays the same.
    s.files.live = live;
    let mut downloads_changed = false;
    let catalog = crate::live_window::catalog();
    {
        let mut cache = DOWNLOADS_CACHE.lock();
        let same_catalog = cache
            .catalog
            .as_ref()
            .is_some_and(|cached| Arc::ptr_eq(cached, &catalog));
        if !same_catalog {
            let progs = programs_from_catalog(&catalog);
            downloads::rows_into(&progs, &mut cache.rows);
            cache.catalog = Some(catalog);
            cache.generation = cache.generation.wrapping_add(1).max(1);
        }
        if s.files.downloads_gen != cache.generation {
            s.files.downloads_gen = cache.generation;
            if s.files.downloads != cache.rows {
                s.files.downloads.clone_from(&cache.rows);
                downloads_changed = true;
            }
        }
    }
    if before_level != s.files.level
        || before_live != live
        || before_closed != s.files.closed
        || downloads_changed
    {
        s.notify();
    }
    if let Some(here) = s
        .files
        .place()
        .filter(|here| file_ops::wants_look(here.vol()))
    {
        // The first list can come from the reader of CranOS. The service knows more.
        file_ops::ask_look(here, !live);
    }
}

fn take_look(s: &mut UiShared, look: file_ops::Look) {
    if s.files.place().as_ref() != Some(&look.folder) {
        return;
    }
    s.files.locate();
    match look.entries {
        Some(Ok(entries)) => {
            if let Some((row, rename)) = s.files.refresh(entries) {
                reveal(s, row);
                let front = s.desktop.is_focused(AppId::Files) && !s.desktop.has_popover();
                if rename && front {
                    start_rename(s);
                } else {
                    let action = s.files.follow_selection();
                    s.actions.extend(action.filter(|_| front));
                }
            }
        }
        // The folder is gone, or the service is. The old list stays on the screen.
        Some(Err(why)) => s.files.status = why,
        None => {}
    }
    s.notify();
}

fn show_work(s: &mut UiShared, now: u64) {
    let running = file_ops::running().filter(|running| {
        if s.files.work_since.0 != running.id {
            s.files.work_since = (running.id, now);
        }
        now.saturating_sub(s.files.work_since.1) >= SHOW_WORK_NS
    });
    if running != s.files.work {
        s.files.work = running;
        s.notify();
    }
}
