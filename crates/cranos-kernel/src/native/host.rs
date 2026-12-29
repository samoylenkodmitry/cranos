use core::sync::atomic::Ordering;

use cranos_runtime::{
    kernel_wifi_pci_naga_tls_hotpath::SmallItemList,
    lifecycle::{Command, Lifecycle},
    scheduler::FrameClock,
    surface::Binding,
    xapian_hwid_hotpath::{NativeMetricsJson, write_native_metrics_json},
};
use cranpose::prelude::WindowState;

use super::app::{App, CURSOR, DRAWN, SAMPLED, apps, revision};
use super::documents;
use crate::{applications::Entry, cpu, fat32, process::Process};

pub fn restore() {
    let Ok(data) = fat32::read_file("/esp/EFI/cranos/APPS.TXT", 4097) else {
        return;
    };
    if data.len() > 4096 {
        return;
    }
    let Ok(text) = core::str::from_utf8(&data) else {
        return;
    };
    let mut list = apps();
    for line in text.lines() {
        let Some((file, name)) = line.trim().split_once(' ') else {
            continue;
        };
        if !cranos_runtime::files::valid_filename(file)
            || name.is_empty()
            || name.len() > 32
            || name.chars().any(char::is_control)
            || list.iter().any(|app| app.file == file)
        {
            continue;
        }
        list.push(App {
            name: name.into(),
            file: file.into(),
            life: Lifecycle::register(),
            loading: None,
            load_start: 0,
            load_ns: 0,
            load_polls: 0,
            process: None,
            view: None,
            panel: None,
            redraw: false,
            selection_changed: false,
            target: None,
            discarded: 0,
        });
        if list.len() == 4 {
            break;
        }
    }
    crate::kprintln!("[process] registered {} applications", list.len());
}

pub fn entries() -> Vec<Entry> {
    let list = apps();
    let mut out = Vec::with_capacity(list.len());
    for app in list.iter() {
        out.push(app.entry());
    }
    out
}

pub fn metrics(handle: u64, run: u64) -> Result<String, String> {
    let list = apps();
    let app = list
        .iter()
        .find(|app| app.life.status().handle == handle)
        .ok_or("unknown process handle")?;
    if app.life.status().run != Some(run) {
        return Err("retired process".into());
    }
    let empty_stats = crate::process::Stats::default();
    let s = app.process.as_ref().map_or(&empty_stats, |p| &p.stats);
    let published = app.view.as_ref().map_or(0, |v| v.channel.frames);
    let open_to_frame_ns = app.view.as_ref().and_then(|v| v.open_to_frame_ns);
    let empty = FrameClock::default();
    let clock = app.view.as_ref().map_or(&empty, |v| &v.clock);
    let (width, height) = app.view.as_ref().map_or((0, 0), |v| (v.width, v.height));
    let mut out = String::with_capacity(384);
    write_native_metrics_json(
        &mut out,
        &NativeMetricsJson {
            width,
            height,
            turns: s.turns,
            first_turn_ns: s.first_turn_ns,
            last_turn_ns: s.last_turn_ns,
            yields: s.yields,
            frames: s.frames,
            published,
            presented: clock.presented,
            missed: clock.missed,
            max_gap_ns: clock.max_gap_ns,
            replaced: clock.replaced,
            discarded: app.discarded,
            pending: app.ready(),
            cpu_ns: s.cpu_ns,
            longest_ns: s.longest_ns,
            service_ns: s.service_ns,
            io_ns: s.io_ns,
            io_polls: s.io_polls,
            waiting_for_io: app.process.as_ref().is_some_and(Process::waiting_for_io),
            loading: app.loading.is_some(),
            load_ns: app.load_ns,
            open_to_frame_ns,
            load_polls: app.load_polls,
        },
    );
    Ok(out)
}

pub fn dispatch(handle: u64, cmd: Command<'_>) -> Option<Result<Entry, String>> {
    let mut list = apps();
    let app = list.iter_mut().find(|a| a.life.status().handle == handle)?;
    Some(app.control(cmd))
}

pub fn window_state(handle: u64) -> Option<WindowState> {
    apps()
        .iter()
        .find(|a| a.life.status().handle == handle)
        .and_then(|a| a.view.as_ref())
        .and_then(|v| v.window)
}

/// Surface ID of the app window with this state.
pub fn surface_of(state: WindowState) -> Option<u64> {
    apps()
        .iter()
        .filter_map(|a| a.view.as_ref())
        .find(|v| v.window == Some(state))
        .map(|v| v.channel.id.surface)
}

pub(super) fn bind_window(id: Binding, window: WindowState) {
    if let Some(v) = apps()
        .iter_mut()
        .filter_map(|a| a.view.as_mut())
        .find(|v| v.channel.id == id)
        && v.window != Some(window)
    {
        v.window = Some(window);
    }
}

// Give the compositor a turn between user slices, including on startup.
pub fn poll() -> bool {
    let mut list = apps();
    documents::poll(&mut list);
    for process in list.iter_mut().filter_map(|app| app.process.as_mut()) {
        process.save.step();
    }
    let next = CURSOR
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .next(list.len(), |i| list[i].ready());
    if let Some(index) = next {
        let app = &mut list[index];
        if let Err(err) = app.advance() {
            crate::kprintln!("[process] {} {}", app.file, err);
            app.stop();
        }
    }
    let rev = revision();
    DRAWN.swap(rev, Ordering::AcqRel) != rev
}

// Only a draw of this exact image in this view can acknowledge the frame.
// Another window can have the same title or cause unrelated desktop damage.
pub(super) fn sampled(id: Binding, window: WindowState, seq: u64) {
    if let Some(v) = apps()
        .iter_mut()
        .filter_map(|a| a.view.as_mut())
        .find(|v| v.channel.id == id)
    {
        v.sampled = Some((window, seq));
        SAMPLED.store(true, Ordering::Release);
    }
}

/// Counts the sampled frames of the windows in `visible` as presented. The caller has put the
/// pixels of each visible window on the screen. A frame with the pixels of the frame before it
/// needs no new composition, so it is on the screen too.
pub fn shown(visible: impl Iterator<Item = WindowState>) {
    if !SAMPLED.swap(false, Ordering::AcqRel) {
        return;
    }
    let now = cpu::now_nanos();
    let mut visible_windows: SmallItemList<WindowState, 16> = SmallItemList::new();
    for w in visible {
        visible_windows.push(w);
    }
    for v in apps().iter_mut().filter_map(|a| a.view.as_mut()) {
        let Some((window, seq)) = v.sampled else {
            continue;
        };
        if !visible_windows.iter().any(|&w| w == window) {
            // The window is minimized or on another workspace.
            SAMPLED.store(true, Ordering::Release);
            continue;
        }
        v.sampled = None;
        v.clock.present(seq, now);
        if v.open_to_frame_ns.is_none() && v.clock.presented > 0 {
            v.open_to_frame_ns = now.checked_sub(v.opened_ns);
            crate::boot_trace::record_first_app_pixel();
        }
    }
}
