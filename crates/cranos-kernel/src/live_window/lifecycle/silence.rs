use crate::cpu;
use crate::live_window::{Asks, wake_guests, windows};
use crate::sync::SpinMutex;
use cranos_runtime::session_end::View;
use cranos_runtime::silence::{self, Next, Questions, Seen, Why};
use cranos_runtime::surface::{Binding, CLOSE};
use cranos_runtime::window_protocol_v2::{PING, SCALE_1X_MILLI};

use super::close::{close_and_show_next, close_now, guest_label};

pub(in crate::live_window) static QUESTIONS: SpinMutex<Questions<Binding>> =
    SpinMutex::new(Questions::new());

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

fn ping(id: Binding) {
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
