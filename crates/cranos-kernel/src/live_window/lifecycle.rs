use super::*;
use crate::cpu;
use crate::desktop::{AppId, DesktopState};
use crate::sync::SpinMutex;
use cranos_runtime::close_wait::{CloseWait, Step};
use cranos_runtime::focus_contract::{HostWindowId, PointerButtonCode};
use cranos_runtime::guest_keyboard::{Event, GuestKey, GuestKeyboard, GuestLayouts};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::small_batch_contains;
use cranos_runtime::linux_app;
use cranos_runtime::live_surface_batch::SmallCopyBatch;
use cranos_runtime::render::{Backend, Stats};
use cranos_runtime::session_end::View;
use cranos_runtime::silence::{self, Next, Questions, Seen, Why};
use cranos_runtime::surface::{BUTTON, Binding, CLOSE, CTL, MOTION, WHEEL};
use cranos_runtime::vr_livewin_gpucomp_hotpath::write_still_saving_notice_into;
use cranos_runtime::window_protocol_v2::{PING, SCALE_1X_MILLI};
use cranpose::prelude::*;

pub(super) struct PendingClose {
    pub(super) id: Binding,
    pub(super) wait: CloseWait,
    pub(super) again: Option<usize>,
}

pub(super) static PENDING_CLOSES: crate::sync::SpinMutex<Vec<PendingClose>> =
    crate::sync::SpinMutex::new(Vec::new());

pub(super) static QUESTIONS: SpinMutex<Questions<Binding>> = SpinMutex::new(Questions::new());

/// The panels about programs that do not answer, with the surfaces of their guests.
pub fn silent_programs() -> Vec<(u64, View)> {
    let silent: Vec<(Binding, Why)> = QUESTIONS.lock().silent().collect();
    silent
        .into_iter()
        .map(|(id, why)| (id.surface, silence::view(guest_label(id), why)))
        .collect()
}

/// The person has decided about a program that does not answer. Returns the reason of the question and
/// the entry of the program in the catalog.
pub fn decide_silent(surface: u64) -> Option<(Why, Option<usize>)> {
    let (id, app) = windows()
        .items
        .iter()
        .find(|w| w.channel.id.surface == surface)
        .map(|w| (w.channel.id, w.app))?;
    QUESTIONS.lock().decide(id).map(|why| (why, app))
}

pub(super) fn poll_questions(now_ns: u64) {
    let look = |id| match windows().find(id) {
        None => Seen::Gone,
        Some(w) if w.answered => Seen::Answered,
        Some(w) if w.is_open() => Seen::Silent,
        Some(_) => Seen::NoWindow,
    };
    let steps = QUESTIONS.lock().update(now_ns, look);
    for (id, step) in steps {
        match step {
            Next::Ask => ping(id),
            Next::Close => close_and_show_next(id.surface, close_now),
        }
    }
}

pub(super) fn ping(id: Binding) {
    let mut slot = windows();
    let Some(w) = slot.find(id) else { return };
    w.answered = false;
    let window = w.asked_windows().next();
    if let Asks::AllAtOnce { .. } = w.asks {
        w.channel.push(id, CLOSE, 2, 0, cpu::now_nanos());
    } else if let Some(window) = window {
        w.v2.push_event(window, PING, 0, 0, SCALE_1X_MILLI, 0);
    }
    drop(slot);
    wake_guests();
}

/// Returns true after a person closed the window of this guest.
pub fn is_closing(id: Binding) -> bool {
    QUESTIONS.lock().closes(id)
        || PENDING_CLOSES.lock().iter().any(|close| close.id == id)
        || windows().find(id).is_some_and(|w| w.leaves)
}

/// A person starts a program that still saves its memory after a close. It starts again after its end
/// and continues. After a Quit it starts new, because its kept memory goes first. Returns false when the
/// program is not in this state, and for a temporary session beside the saved home of the program.
pub fn open_after_close(app: usize, temporary: bool, profile_id: Option<&str>) -> bool {
    let has_home = catalog()
        .get(app)
        .is_some_and(linux_app::Entry::has_persistent_home);
    if temporary && has_home {
        return false;
    }
    let want_saved = !temporary && has_home;
    let last = windows()
        .items
        .iter()
        .rev()
        .find(|w| {
            w.app == Some(app)
                && w.saved == want_saved
                && profile_id.is_none_or(|pid| w.profile_id.as_deref().is_none_or(|p| p == pid))
        })
        .map(|w| (w.channel.id, w.leaves, w.is_open()));
    let Some((id, leaves, open)) = last else {
        return false;
    };
    if !leaves {
        return !open && crate::session_end::start_after_quit(id.surface, app);
    }
    let mut closes = PENDING_CLOSES.lock();
    let Some(close) = closes.iter_mut().find(|close| close.id == id) else {
        return false;
    };
    close.again = Some(app);
    true
}

/// Returns true when a program of this guest, or this launch in it, had a window. The common picture
/// of an X11 display does not name its launch, so it counts for each of them.
pub fn has_shown(id: Binding, launch: Option<u32>) -> bool {
    windows().find(id).is_some_and(|w| match launch {
        Some(launch) if !w.shown_launches.is_empty() => w.shown_launches.contains(&launch),
        _ => w.channel.frames > 0 || !w.shown_launches.is_empty(),
    })
}

pub(super) struct PendingCloseScratch {
    pub(super) steps: Vec<(Binding, Step, String)>,
    pub(super) starts: Vec<usize>,
}

impl PendingCloseScratch {
    const fn new() -> Self {
        Self {
            steps: Vec::new(),
            starts: Vec::new(),
        }
    }
}

pub(super) static PENDING_CLOSE_SCRATCH: SpinMutex<PendingCloseScratch> =
    SpinMutex::new(PendingCloseScratch::new());

/// Works on the windows that a person closed. See [`cranos_runtime::close_wait`]. Returns the surfaces
/// of programs without a copy. Such a program needs its window again, because it can show a question.
pub fn poll_pending_closes(now_ns: u64) -> Vec<u64> {
    poll_questions(now_ns);
    let cannot_save = crate::home_mark::poll(now_ns);
    if PENDING_CLOSES.lock().is_empty() {
        return Vec::new();
    }
    let cat = catalog();
    let mut scratch = core::mem::replace(
        &mut *PENDING_CLOSE_SCRATCH.lock(),
        PendingCloseScratch::new(),
    );
    scratch.steps.clear();
    scratch.starts.clear();
    PENDING_CLOSES
        .lock()
        .retain_mut(|PendingClose { id, wait, again }| {
            let Some(label) = windows().find(*id).map(|w| w.label(&cat)) else {
                scratch.starts.extend(*again);
                return false;
            };
            if cannot_save.contains(&id.surface) {
                wait.cannot_save(now_ns);
            }
            let step = wait.update(now_ns, crate::home_mark::save_order(id.surface));
            if step != Step::Wait {
                scratch.steps.push((*id, step, label));
            }
            step != Step::Quit
        });
    let mut stay = Vec::new();
    for (id, step, label) in scratch.steps.drain(..) {
        crate::kprintln!("[close] {label}: {step:?}");
        match step {
            Step::TellSlow => {
                let mut msg = String::with_capacity(label.len() + 24);
                write_still_saving_notice_into(&mut msg, &label);
                crate::zygote_bridge::set_notice(msg);
            }
            Step::Quit => {
                crate::session_end::quit(id.surface);
                stay.push(id.surface);
            }
            Step::Wait => {}
        }
    }
    for app in scratch.starts.drain(..) {
        let temporary = cat
            .get(app)
            .is_some_and(crate::system_config::default_temporary);
        let answer = crate::tools::start_guest(Some(app), temporary);
        if let Some(why) = answer.strip_prefix("error:") {
            crate::zygote_bridge::set_notice(why.trim().into());
        }
    }
    if scratch.steps.capacity() <= 32 && scratch.starts.capacity() <= 32 {
        let mut slot = PENDING_CLOSE_SCRATCH.lock();
        if slot.steps.capacity() <= scratch.steps.capacity() {
            *slot = scratch;
        }
    }
    stay
}

/// Closes a guest. CranOS keeps a copy of its memory, so the program comes back where it was. A program
/// without a copy quits. Returns true when the window can go away now. A program has to show first that it
/// still answers, see [`cranos_runtime::silence`].
pub fn close(surface: u64) -> bool {
    let asks = windows()
        .items
        .iter()
        .find(|w| w.channel.id.surface == surface && w.pings && w.is_app_window() && w.has_shown())
        .map(|w| w.channel.id);
    match asks {
        Some(id) if crate::home_mark::can_keep(surface) => {
            if !is_closing(id) {
                QUESTIONS.lock().ask(id, Why::Close);
            }
            false
        }
        _ => close_now(surface),
    }
}

pub(super) fn close_now(surface: u64) -> bool {
    end_guest(surface, |id| {
        // The next program of a shared container starts in its memory, also without a window.
        let is_empty = !crate::zygote_bridge::is_zygote_host(id)
            && windows().find(id).is_some_and(|w| w.sight().is_empty());
        let mut why = is_empty
            .then_some("it has no window")
            .or_else(|| crate::home_mark::why_not(surface));
        let save = why.is_none() && crate::home_mark::save(surface, true);
        if !save {
            let why = why.get_or_insert("the order did not reach it");
            crate::kprintln!(
                "[close] {}: CranOS keeps no memory, because {why}",
                guest_label(id)
            );
        }
        if save {
            let wait = CloseWait::new(crate::cpu::now_nanos(), crate::home_mark::wait_ns());
            let mut closes = PENDING_CLOSES.lock();
            if closes.iter().all(|old| old.id != id) {
                closes.push(PendingClose {
                    id,
                    wait,
                    again: None,
                });
            }
        }
        save
    })
}

/// See [`crate::session_end::quit`]. Returns true when the window can go away now.
pub fn quit(surface: u64) -> bool {
    end_guest(surface, |id| {
        crate::kprintln!(
            "[close] {}: CranOS keeps no memory after Quit",
            guest_label(id)
        );
        false
    })
}

/// The name of the program or of the container in the log.
pub fn guest_label(id: Binding) -> String {
    windows()
        .find(id)
        .map_or_else(String::new, |w| w.label(&catalog()))
}

/// Quits the programs of these windows in order. The other programs of a shared guest go on.
pub fn quit_programs(hosts: &[HostWindowId]) {
    let mut programs: SmallCopyBatch<(Binding, u32), 16> = SmallCopyBatch::new();
    for window in V2_HOST_WINDOWS
        .lock()
        .windows
        .iter()
        .filter(|w| hosts.contains(&w.host_id))
    {
        let program = (window.binding, window.launch_id);
        if !small_batch_contains(&programs, &program) {
            programs.push(program);
        }
    }
    let catalog = catalog();
    programs.for_each(|(id, launch)| {
        if windows().find(id).is_none_or(|w| w.fixed_mode) {
            // A program of Windows.
            ask_program_to_close(id, launch);
        } else if crate::zygote_bridge::programs_of(&catalog, id)
            .iter()
            .any(|other| other.0 != launch)
        {
            crate::session_end::quit_one_of(id, launch);
        } else {
            quit(id.surface);
        }
    });
}

/// Asks the windows of one program to close. The program can show a question and stay.
pub fn ask_program_to_close(id: Binding, launch: u32) {
    let mut own: SmallCopyBatch<HostWindowId, 32> = SmallCopyBatch::new();
    for w in windows_of(&V2_HOST_WINDOWS.lock(), id, Some(launch)) {
        own.push(w.host_id);
    }
    own.for_each(request_v2_window_close);
}

pub(super) fn end_guest(surface: u64, closes: impl FnOnce(Binding) -> bool) -> bool {
    let target = windows()
        .items
        .iter()
        .find(|w| w.channel.id.surface == surface)
        .map(|w| (w.channel.id, w.is_app_window(), w.has_shown(), w.fixed_mode));
    let Some((id, app, shown, fixed_mode)) = target else {
        return true;
    };
    if id.instance == 0 {
        crate::remote_window::close_active(true);
    } else if fixed_mode {
        crate::session_end::quit_windows();
        return false;
    } else if !app || !shown && crate::zygote_bridge::cancel_before_ready(id) {
        // A build, or a program without any work yet.
        crate::tools::close_guest(id.instance, app);
    } else if !closes(id) {
        crate::session_end::quit(surface);
        return false;
    }
    true
}

/// Closes a guest with [`close`] or [`quit`]. The common window shows the next one, or it closes at
/// the next [`sync`]. A guest can need seconds for its end, so it leaves the window first. It stays
/// while its program can still show a question.
pub fn close_and_show_next(surface: u64, close: fn(u64) -> bool) {
    if !close(surface) {
        return;
    }
    let mut slot = windows();
    if let Some(at) = slot
        .items
        .iter()
        .position(|w| w.channel.id.surface == surface)
    {
        let mut closed = slot.items.remove(at);
        closed.leaves = true;
        closed.focus(false, cpu::now_nanos());
        slot.items.insert(0, closed);
    }
}

/// Makes the guest of `binding` the last used one. A person asked for the common window that shows
/// it.
pub fn use_guest(binding: Binding) {
    windows().use_guest(binding);
}

/// Closes a live guest surface only if its generation-checked [`Binding`] is still active.
pub fn close_binding(binding: Binding) -> bool {
    windows().find(binding).is_some() && close(binding.surface)
}

pub fn record_render(owner: Binding, backend: Backend, stats: Stats) {
    if let Some(w) = windows().find(owner) {
        w.render = Some((backend, stats));
    }
}

/// This is surface format conversion only. The application owns rendering.
pub fn import_xrgb(id: Binding, width: u32, height: u32, pixels: &mut [u8]) {
    let Some(first_gpu) = windows().find(id).map(|w| w.gpu_imports == 0) else {
        return;
    };
    let start = cpu::now_nanos();
    let gpu = crate::nvgpu_ui::is_ready()
        && crate::vram_arbiter::can_submit_ui_gpu()
        && crate::nvgpu_exec::with_compute(|st| st.import_xrgb(pixels, width, height, first_gpu))
            .unwrap_or_else(|err| {
                crate::kprintln!("[surface] {err}, switching to CPU conversion");
                false
            });
    if !gpu {
        cranos_runtime::surface::convert_xrgb(pixels);
    }
    let elapsed_us = cpu::now_nanos().saturating_sub(start) / 1000;
    let mut slot = windows();
    if let Some(w) = slot.find(id) {
        if gpu {
            w.gpu_imports += 1;
        } else {
            w.cpu_imports += 1;
        }
        w.import_us = elapsed_us;
    }
}

pub(super) fn publish_imported(
    id: Binding,
    width: u32,
    height: u32,
    pixels: &mut Vec<u8>,
    start: u64,
    venus: bool,
) -> bool {
    let mut slot = windows();
    let Some(w) = slot.find(id) else { return false };
    let now = cpu::now_nanos();
    if !w.channel.publish(id, width, height, pixels, now) {
        return false;
    }
    w.cpu_imports += 1;
    if venus {
        w.venus_imports += 1;
    }
    w.import_us = now.saturating_sub(start) / 1000;
    true
}

/// A direct Venus import still uses the CPU to snapshot the GPU output.
pub fn publish_venus(
    id: Binding,
    width: u32,
    height: u32,
    pixels: &mut Vec<u8>,
    start: u64,
) -> bool {
    publish_imported(id, width, height, pixels, start, true)
}

/// Publishes an XRGB frame already converted to RGBA on a dedicated SMP AP core.
pub fn publish_cpu_xrgb(
    id: Binding,
    width: u32,
    height: u32,
    pixels: &mut Vec<u8>,
    start: u64,
) -> bool {
    publish_imported(id, width, height, pixels, start, false)
}

pub fn publish(id: Binding, width: u32, height: u32, pixels: &mut Vec<u8>) -> bool {
    windows().find(id).is_some_and(|w| {
        w.channel
            .publish(id, width, height, pixels, cpu::now_nanos())
    })
}

pub fn mark(id: Binding, words: [u64; 3]) -> bool {
    windows()
        .find(id)
        .is_some_and(|w| w.channel.mark(id, words, cpu::now_nanos()))
}

pub fn rejected(id: Binding) {
    if let Some(w) = windows().find(id) {
        w.channel.reject();
    }
}

pub fn poll(id: Binding) -> Option<u64> {
    let mut slot = windows();
    let w = slot.find(id)?;
    let now = cpu::now_nanos();
    w.alive_ns = now;
    // A program can bring its own display program. The one of the session ends too.
    if w.ending && w.channel.queued() == 0 {
        if w.bridge_closes {
            w.channel.push(id, CLOSE, 1, 0, now);
        } else {
            // It cannot tell how many windows it has. Without a picture it has none.
            w.ignores_end = w.channel.frames == 0;
        }
    }
    let ev = w.channel.poll(id, now);
    // Polling an empty input queue only means the bridge is idle. Give
    // the X server and client time to handle a delivered event on this
    // single vCPU. A normal scheduler checkpoint still occurs every poll.
    w.idle_until =
        cranos_runtime::surface::poll_deadline(&mut w.active_until, now, w.channel.frames, ev);
    Some(ev)
}

pub fn sleeping(instance: u64, app: bool) -> bool {
    let id = {
        let slots = windows();
        let Some(w) = slots
            .items
            .iter()
            .chain(&slots.hidden)
            .find(|w| w.channel.id.instance == instance && w.is_app_window() == app)
        else {
            return false;
        };
        if w.channel.queued() != 0
            || w.v2.has_pending_events()
            || !w.open_inbox.is_empty()
            || cpu::now_nanos() >= w.idle_until
        {
            return false;
        }
        w.channel.id
    };
    !crate::net::guest::readable(id)
        && !crate::net::usb::readable(id)
        && !crate::gpu_bridge::guest_needs_wakeup(id)
}

pub(super) fn focused(d: &DesktopState) -> bool {
    d.is_focused(AppId::Guest) && !d.has_popover()
}

pub(super) fn in_front(ui: &crate::cranpose_host::CranposeHost) -> bool {
    let top = ui.top_normal_window().and_then(|(_, state)| state);
    top.is_some_and(is_dedicated_guest_window) && V2_HOST_WINDOWS.lock().pending_raise.is_none()
}

/// Sends an in-container control event (`CTL = 8`) to relaunch an app (`app_idx_1based = 0` for
/// primary or `1..=N` for sorted `/mnt/apps/*.sh`) or cycle windows (`cycle_window = true`).
pub fn send_container_ctl(binding: Binding, app_idx_1based: u32, cycle_window: bool) {
    let mut slot = windows();
    let Some(w) = slot.find(binding) else {
        return;
    };
    let now = cpu::now_nanos();
    w.channel
        .push(binding, CTL, app_idx_1based, u32::from(cycle_window), now);
    drop(slot);
    wake_guests();
}

/// Sends the press of a key to the guest in front.
pub fn press_guest_key(d: &DesktopState, key: &GuestKey) -> bool {
    focused(d) && guest_key(true, |keys| keys.press(key))
}

/// Sends the release of a key to the guest in front. The number is from [`GuestKey::id`].
pub fn release_guest_key(key: u32) -> bool {
    guest_key(false, |keys| keys.release(key))
}

pub(super) fn guest_key(
    pressed: bool,
    change: impl FnOnce(&mut GuestKeyboard) -> Vec<Event>,
) -> bool {
    let mut slot = windows();
    if slot.menu {
        return false;
    }
    // CRNW input requires an explicit /remote/input command.
    let Some(w) = slot.common_mut().filter(|w| w.channel.id.instance != 0) else {
        return false;
    };
    if pressed {
        w.note_person(None);
    }
    let (id, now) = (w.channel.id, cpu::now_nanos());
    for (kind, a, b) in change(&mut w.keys) {
        w.channel.push(id, kind, a, b, now);
    }
    drop(slot);
    wake_guests();
    true
}

/// An open guest takes its keys in this way.
pub fn has_guest(layouts: GuestLayouts) -> bool {
    windows().items.iter().any(|w| {
        let shown = w.front.is_some() || !w.v2.windows().is_empty();
        shown && w.channel.id.instance != 0 && w.keys.kind() == layouts
    })
}

pub(super) fn pointer(id: Binding, kind: PointerEventKind, pos: Point, scroll: Point) {
    let mut slot = windows();
    if slot.menu {
        return;
    }
    let Some(w) = slot.common_mut().filter(|w| w.channel.id == id) else {
        return;
    };
    if id.instance == 0 {
        return;
    }
    let (vw, vh) = w.viewport;
    let (fw, fh) = w.size;
    if vw == 0 || vh == 0 || fw == 0 || fh == 0 {
        return;
    }
    let (x, y) = if w.fixed_mode {
        let Some(mapped) =
            cranos_runtime::win_platform::map_viewport_to_guest(pos.x, pos.y, vw, vh, fw, fh)
        else {
            return;
        };
        mapped
    } else {
        (
            ((pos.x * fw as f32 / vw as f32) as u32).min(fw - 1),
            ((pos.y * fh as f32 / vh as f32) as u32).min(fh - 1),
        )
    };
    let now = cpu::now_nanos();
    const TRACKED_BUTTONS: [u32; 5] = [
        PointerButtonCode::Primary.linux_code(),
        PointerButtonCode::Secondary.linux_code(),
        PointerButtonCode::Middle.linux_code(),
        PointerButtonCode::Back.linux_code(),
        PointerButtonCode::Forward.linux_code(),
    ];
    let mut release_all_mask = 0u8;
    let button = match kind {
        PointerEventKind::Down => {
            w.pressed_buttons |= 1 << 0;
            Some((PointerButtonCode::Primary.linux_code(), 1))
        }
        PointerEventKind::Up => {
            w.pressed_buttons &= !(1 << 0);
            Some((PointerButtonCode::Primary.linux_code(), 0))
        }
        PointerEventKind::Cancel => {
            release_all_mask = if w.pressed_buttons != 0 {
                core::mem::take(&mut w.pressed_buttons)
            } else {
                1 << 0
            };
            None
        }
        PointerEventKind::ButtonDown(btn) => {
            let code = pointer_button_linux_code(btn);
            if let Some(bit) = TRACKED_BUTTONS.iter().position(|&c| c == code) {
                w.pressed_buttons |= 1 << bit;
            }
            Some((code, 1))
        }
        PointerEventKind::ButtonUp(btn) => {
            let code = pointer_button_linux_code(btn);
            if let Some(bit) = TRACKED_BUTTONS.iter().position(|&c| c == code) {
                w.pressed_buttons &= !(1 << bit);
            }
            Some((code, 0))
        }
        PointerEventKind::Move | PointerEventKind::Scroll => None,
        _ => return,
    };
    if kind == PointerEventKind::Scroll || matches!(button, Some((_, 1))) {
        w.hold_modifiers(true);
    }
    w.channel.push(id, MOTION, x, y, now);
    if kind == PointerEventKind::Scroll {
        // X11 uses discrete up/down/left/right wheel button pairs.
        for (delta, positive, negative) in [(scroll.y, 4, 5), (scroll.x, 6, 7)] {
            if delta != 0.0 && delta.is_finite() {
                let count = (delta.abs() / crate::cranpose_host::WHEEL_PX_PER_NOTCH).round() as u32;
                let code = if delta > 0.0 { positive } else { negative };
                w.channel.push(id, WHEEL, code, count.clamp(1, 32), now);
            }
        }
    }
    if release_all_mask != 0 {
        for (bit, &code) in TRACKED_BUTTONS.iter().enumerate() {
            if (release_all_mask & (1 << bit)) != 0 {
                w.channel.push(id, BUTTON, code, 0, now);
            }
        }
    } else if let Some((btn_code, pressed)) = button {
        if pressed != 0 {
            w.note_person(None);
        }
        w.channel.push(id, BUTTON, btn_code, pressed, now);
    }
    drop(slot);
    wake_guests();
}

pub(super) fn pointer_button_linux_code(btn: cranpose_foundation::PointerButton) -> u32 {
    match btn {
        cranpose_foundation::PointerButton::Primary => PointerButtonCode::Primary.linux_code(),
        cranpose_foundation::PointerButton::Secondary => PointerButtonCode::Secondary.linux_code(),
        cranpose_foundation::PointerButton::Middle => PointerButtonCode::Middle.linux_code(),
        cranpose_foundation::PointerButton::Back => PointerButtonCode::Back.linux_code(),
        cranpose_foundation::PointerButton::Forward => PointerButtonCode::Forward.linux_code(),
    }
}
