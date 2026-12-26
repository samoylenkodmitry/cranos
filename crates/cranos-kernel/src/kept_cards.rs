//! The closed programs that wait with their graphics card. See [`crate::gpu_bridge::parking`]. CranOS ends
//! one of them when a person wants it, when another program needs the place, or before a restart. The
//! program can have unsaved work, so it wakes first and closes by itself.

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kept_close::{Guest, KeptClose, Step};
use cranos_runtime::kernel_tail_apps_pol_hotpath::{
    parse_wake_surface_id, write_kept_cards_text_into,
};

use crate::cpu::now_nanos;
use crate::gpu_bridge::parking;
use crate::live_window;
use crate::session_end::{self, memory_name};
use crate::sync::SpinMutex;
use crate::vm_snapshot_host::program_label;

static CLOSES: SpinMutex<Vec<(String, KeptClose)>> = SpinMutex::new(Vec::new());
/// The programs that woke for the end of the session. The surface stays until the first window.
static WOKEN: SpinMutex<Vec<(String, Option<u64>)>> = SpinMutex::new(Vec::new());

/// The name for a person and the key of each waiting program, the longest wait first.
pub fn list() -> Vec<(String, String)> {
    let named = |card: cranos_runtime::venus_bridge::ParkedCard| {
        Some((program_label(&card.program)?, card.program))
    };
    parking::parked().into_iter().filter_map(named).collect()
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
    }
}

/// Starts a waiting program and returns the surface of its guest.
fn wake(program: &str) -> Option<u64> {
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
    crate::kprintln!("[kept-card] wake '{program}': {answer}");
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
    for card in parking::parked() {
        if WOKEN
            .lock()
            .iter()
            .any(|(program, _)| *program == card.program)
        {
            continue;
        }
        // Without a surface all places have a guest. One of them ends soon.
        let Some(surface) = wake(&card.program) else {
            break;
        };
        WOKEN.lock().push((card.program, Some(surface)));
    }
    for (_, surface) in WOKEN.lock().iter_mut() {
        surface.take_if(|surface| state_of(*surface) != Guest::Starting);
    }
}

/// The session goes on, or a new end begins.
pub fn forget_woken() {
    WOKEN.lock().clear();
}

/// The waiting programs without a guest: the number of the close and the name for a person.
pub fn asleep() -> Vec<(u64, String)> {
    let woken = WOKEN.lock();
    let has_guest = |program: &String| {
        woken
            .iter()
            .any(|(own, surface)| own == program && surface.is_some())
    };
    let cards = parking::parked()
        .into_iter()
        .filter(|card| !has_guest(&card.program));
    cards
        .map(|card| {
            (
                card.since_ns,
                program_label(&card.program).unwrap_or(card.program),
            )
        })
        .collect()
}

/// Returns true for a program that wakes and has no window yet.
pub fn is_waking(surface: u64) -> bool {
    WOKEN.lock().iter().any(|(_, own)| *own == Some(surface))
}
