use alloc::string::String;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::guest_request::{AnswerGate, LinkRequest, must_ask};
use cranos_runtime::intent::{IntentResolution, IntentTarget, MediaType, resolve_media};
use cranos_runtime::kernel_audio_acpi_native_hotpath::link_missing_handler_note;
use cranos_runtime::linux_app::Entry;
use cranos_runtime::system_config::container_key_eq;

use crate::shell_ui::Shared;
use crate::{app_registry, guest_requests, live_window, system_config};

use super::open::open;

static PRESSED_NS: AtomicU64 = AtomicU64::new(0);

/// The desktop calls this before a press of the pointer reaches a panel.
pub fn note_press() {
    PRESSED_NS.store(crate::cpu::now_nanos(), Ordering::Relaxed);
}

/// The gate takes the last press of the pointer.
pub fn takes_press(gate: &AnswerGate) -> bool {
    gate.takes(PRESSED_NS.load(Ordering::Relaxed))
}

/// A link that waits for the answer of the person.
#[derive(Clone, Debug)]
pub struct Question {
    pub(super) gate: AnswerGate,
    pub(super) request: LinkRequest,
    pub(super) target: IntentTarget,
    pub(super) sender: String,
    pub(super) program: String,
}

/// The program for this kind of address, with the others that can open it.
pub fn resolve(media: MediaType) -> IntentResolution {
    let programs = app_registry::program_types();
    let cfg = system_config::snapshot();
    resolve_media(
        media,
        None,
        &cfg.intents,
        &live_window::catalog(),
        &programs,
    )
}

pub(super) fn find_installed(catalog: &[Entry], key: &str) -> Option<usize> {
    catalog.iter().position(|e| container_key_eq(e, key))
}

fn has_network(target: &IntentTarget) -> bool {
    match target {
        IntentTarget::Native(_) => true,
        IntentTarget::Container { key } => live_window::catalog()
            .iter()
            .find(|e| container_key_eq(e, key))
            .is_some_and(|entry| entry.web),
    }
}

/// Takes the next link of a guest. It opens the link or asks the person about it. A link waits while
/// a menu or a dialog is open, because the next click of the person belongs there. Returns `true` when
/// the desktop changed.
pub fn poll(shared: &Shared) -> bool {
    if shared.borrow().desktop.has_popover() {
        return turn_gate(shared);
    }
    let Some(request) = guest_requests::take_link() else {
        return false;
    };
    let found = resolve(request.link.media);
    let Some(chosen) = found
        .candidates
        .into_iter()
        .find(|c| c.target == found.default)
    else {
        say(
            shared,
            String::from(link_missing_handler_note(request.link.media)),
        );
        return true;
    };
    let sender = live_window::trusted_label(request.sender, request.launch_id);
    let ask = must_ask(
        crate::net::guest::has_web(request.sender),
        has_network(&chosen.target),
        guest_requests::is_allowed(request.sender, &chosen.target),
    );
    let gate = AnswerGate::default();
    let question = Question {
        gate,
        request,
        target: chosen.target,
        sender,
        program: chosen.label,
    };
    if ask {
        guest_requests::asked(question.request.sender);
        let mut s = shared.borrow_mut();
        s.desktop.link_question = Some(question);
        s.notify();
    } else {
        open(shared, &question, false);
    }
    true
}

fn turn_gate(shared: &Shared) -> bool {
    if shared
        .borrow()
        .desktop
        .link_question
        .as_ref()
        .is_none_or(|question| question.gate.is_open())
    {
        return false;
    }
    let mut s = shared.borrow_mut();
    let now = crate::cpu::now_nanos();
    let free = s
        .desktop
        .link_question
        .as_mut()
        .is_some_and(|question| question.gate.turn(now));
    if free {
        s.notify();
    }
    free
}

pub(super) fn say(shared: &Shared, note: String) {
    let mut s = shared.borrow_mut();
    s.desktop.show_toast(note, crate::cpu::now_nanos());
    s.notify();
}
