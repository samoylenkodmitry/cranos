//! The closed programs that wait with their graphics card. See [`crate::gpu_bridge::parking`]. CranOS ends
//! one of them when a person wants it, when another program needs the place, or before a restart. The
//! program can have unsaved work, so it wakes first and closes by itself.
//!
//! A program that CranOS prepared waits in the same way. Nobody used it yet, so it ends at once and without
//! a message, and it always ends before a program of a person. See [`crate::prepare`].

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kept_close::{Guest, KeptClose, Refusals, Step};
use cranos_runtime::kernel_tail_apps_pol_hotpath::{
    parse_wake_surface_id, write_kept_cards_text_into,
};
use cranos_runtime::venus_bridge::ParkedCard;

use crate::cpu::now_nanos;
use crate::gpu_bridge::parking;
use crate::live_window;
use crate::session_end::{self, memory_name};
use crate::sync::SpinMutex;
use crate::vm_snapshot_host::program_label;

/// The most cards of prepared programs. The other places of the graphics service stay free for a person.
const PREPARED: usize = 3;

static CLOSES: SpinMutex<Vec<(String, KeptClose)>> = SpinMutex::new(Vec::new());
static WOKEN: SpinMutex<Vec<(String, Option<u64>)>> = SpinMutex::new(Vec::new());
static REFUSALS: SpinMutex<Refusals> = SpinMutex::new(Refusals::new());

fn is_prepared(card: &ParkedCard) -> bool {
    crate::vm_snapshot_host::is_prepared(&card.program)
}

/// The keys of the prepared programs with a card.
pub fn prepared() -> Vec<String> {
    let parked = parking::parked().into_iter();
    parked.filter(is_prepared).map(|card| card.program).collect()
}

/// A program needs the whole card now.
fn is_wanted_whole() -> bool {
    parking::has_model()
        || live_window::has_fullscreen_v2_window()
        || crate::svm::has_active_vr_guest()
        || crate::vr_host::is_busy()
}

/// Returns true when one more prepared program can wait with its card.
pub fn takes_prepared() -> bool {
    !session_end::is_active()
        && !is_wanted_whole()
        && prepared().len() < PREPARED
}

/// Ends the prepared program that a person needs the least. Returns false when none waits with a card.
fn end_one_prepared() -> bool {
    let Some(card) = parking::parked().into_iter().rfind(is_prepared) else {
        return false;
    };
    crate::vm_snapshot_host::forget_prepared(&card.program);
    parking::end(&card.program);
    crate::prepare::try_again(&card.program);
    true
}

/// Gives the places and the memory of all prepared programs back to the graphics card.
pub fn end_prepared() {
    while end_one_prepared() {}
}

/// The name for a person and the key of each waiting program, the longest wait first.
pub fn list() -> Vec<(String, String)> {
    let parked = parking::parked();
    let mut out = Vec::with_capacity(parked.len());
    for card in parked {
        if is_prepared(&card) {
            continue;
        }
        if let Some(label) = program_label(&card.program) {
            out.push((label, card.program));
        }
    }
    out
}

/// Explains to a person why the graphics card is not free, although no program with it is open.
pub fn text() -> Option<String> {
    let items = list();
    let mut out = String::new();
    write_kept_cards_text_into(items.iter().map(|(name, _)| name.as_str()), &mut out).then_some(out)
}

/// Wakes the program and asks it to close. [`poll`] does the work.
pub fn close(program: &str) {
    let mut closes = CLOSES.lock();
    if closes.iter().all(|(own, _)| own != program) {
        closes.push((program.into(), KeptClose::new(now_nanos())));
        REFUSALS.lock().forget(program);
    }
}

fn wake(program: &str) -> Option<u64> {
    if !REFUSALS.lock().may_try(now_nanos(), program) {
        return None;
    }
    let Some(app) = live_window::catalog()
        .iter()
        .position(|entry| memory_name(entry) == program)
    else {
        // Nobody can start this program any more.
        parking::end(program);
        return None;
    };
    let answer = crate::tools::wake_guest(app);
    let surface = parse_wake_surface_id(&answer);
    let is_new = {
        let mut refusals = REFUSALS.lock();
        if surface.is_some() {
            refusals.forget(program);
            true
        } else {
            refusals.refused(now_nanos(), program, &answer)
        }
    };
    if is_new {
        crate::kprintln!("[kept-card] wake '{program}': {answer}");
    }
    surface
}

fn state_of(surface: u64) -> Guest {
    match live_window::running()
        .iter()
        .find(|guest| guest.id.surface == surface)
    {
        // The request goes to each window, so all of them must be there.
        Some(guest) if guest.open && !guest.adds_windows => Guest::Open,
        Some(_) => Guest::Starting,
        None => Guest::Gone,
    }
}

/// Works on the programs that CranOS ends. The main loop calls it outside of all guests.
pub fn poll() {
    if parking::has_parked() && is_wanted_whole() {
        end_prepared();
    }
    let mut closes = core::mem::take(&mut *CLOSES.lock());
    if closes.is_empty() {
        return;
    }
    if session_end::is_active() {
        // The session asks all programs from now on.
        let waking = closes
            .into_iter()
            .filter_map(|(program, close)| Some((program, Some(close.waking()?))));
        WOKEN.lock().extend(waking);
        return;
    }
    closes.retain_mut(|(program, close)| {
        match close.update(now_nanos(), state_of) {
            Step::Wait => {}
            Step::Wake if !parking::waits_for(program) => return false,
            Step::Wake => {
                if let Some(surface) = wake(program) {
                    close.woke(now_nanos(), surface);
                }
            }
            Step::Ask(surface) => session_end::quit(surface),
            Step::Done => return false,
        }
        true
    });
    CLOSES.lock().extend(closes);
}

/// Ends waiting programs until `is_full` is false. A program with a question stays, and the next one
/// follows. Returns also when no program is left.
pub async fn make_place(is_full: impl Fn() -> bool) {
    let mut asked: Vec<String> = Vec::new();
    while is_full() {
        if end_one_prepared() {
            continue;
        }
        let Some(card) = parking::parked()
            .into_iter()
            .find(|card| !asked.contains(&card.program))
        else {
            return;
        };
        close(&card.program);
        while is_full() && CLOSES.lock().iter().any(|(own, _)| *own == card.program) {
            cranos_runtime::checkpoint().await;
        }
        asked.push(card.program);
    }
}

/// Wakes each waiting program one time for the end of the session. The session asks it to close. A
/// program that cannot wake stays on the panel, and the person decides about it.
pub fn wake_all() {
    end_prepared();
    for card in parking::parked() {
        if WOKEN
            .lock()
            .iter()
            .any(|(program, _)| *program == card.program)
        {
            continue;
        }
        // A program without a guest tries again later. The others wake now.
        if let Some(surface) = wake(&card.program) {
            WOKEN.lock().push((card.program, Some(surface)));
        }
    }
    for (_, surface) in WOKEN.lock().iter_mut() {
        surface.take_if(|surface| state_of(*surface) != Guest::Starting);
    }
}

/// The session goes on, or a new end begins.
pub fn forget_woken() {
    WOKEN.lock().clear();
    REFUSALS.lock().clear();
}

/// The waiting programs without a guest: the number of the close and the name for a person.
pub fn asleep() -> Vec<(u64, String)> {
    let woken = WOKEN.lock();
    let has_guest = |program: &String| {
        woken
            .iter()
            .any(|(own, surface)| own == program && surface.is_some())
    };
    let parked = parking::parked();
    let mut out = Vec::with_capacity(parked.len());
    for card in parked {
        if !has_guest(&card.program) {
            let label = program_label(&card.program).unwrap_or(card.program);
            out.push((card.since_ns, label));
        }
    }
    out
}

/// Returns true for a program that wakes and has no window yet.
pub fn is_waking(surface: u64) -> bool {
    WOKEN.lock().iter().any(|(_, own)| *own == Some(surface))
}
