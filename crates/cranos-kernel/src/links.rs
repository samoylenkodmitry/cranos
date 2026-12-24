//! Opens the web and mail addresses that programs send. The person chooses the program for them in
//! the same way as the program for a type of file.

use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::guest_request::{AnswerGate, LinkRequest, link_page, must_ask};
use cranos_runtime::intent::{IntentResolution, IntentTarget, MediaType, NativeHandler, resolve_media};
use cranos_runtime::linux_app::Entry;
use cranos_runtime::program_types::opens_of;
use cranos_runtime::system_config::container_key;
use cranos_shell::controls::Action;
use cranos_shell::link::{HEIGHT, LinkAnswers, LinkText, WIDTH};
use cranpose::prelude::*;

use crate::desktop::AppId;
use crate::open_wait::{self, Open};
use crate::shell_ui::{Popover, Shared, act, change};
use crate::ui::UiAction;
use crate::{app_registry, guest_requests, intents, live_window, system_config, tools};

/// The time at which the person pressed a button of the pointer.
static PRESSED_NS: AtomicU64 = AtomicU64::new(0);

/// The desktop calls this before a press of the pointer reaches a panel.
pub fn note_press() {
    PRESSED_NS.store(crate::cpu::now_nanos(), Ordering::Relaxed);
}

/// A link that waits for the answer of the person.
#[derive(Clone, Debug)]
pub struct Question {
    gate: AnswerGate,
    request: LinkRequest,
    target: IntentTarget,
    sender: String,
    program: String,
}

/// The program for this kind of address, with the others that can open it.
pub fn resolve(media: MediaType) -> IntentResolution {
    let programs = app_registry::program_types();
    let cfg = system_config::snapshot();
    resolve_media(media, None, &cfg.intents, &live_window::catalog(), &programs)
}

fn installed(key: &str) -> Option<(usize, Entry)> {
    let catalog = live_window::catalog();
    catalog.iter().enumerate().find(|(_, e)| container_key(e) == key).map(|(at, e)| (at, e.clone()))
}

fn has_network(target: &IntentTarget) -> bool {
    match target {
        IntentTarget::Native(_) => true,
        IntentTarget::Container { key } => installed(key).is_some_and(|(_, entry)| entry.web),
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
    let Some(chosen) = found.candidates.into_iter().find(|c| c.target == found.default) else {
        let note = match request.link.media {
            MediaType::MailLink => "No program here opens mail addresses. App Installer has mail programs.",
            _ => "No program here opens web addresses. App Installer has browsers.",
        };
        say(shared, note.into());
        return true;
    };
    let sender = live_window::trusted_label(request.sender, request.launch_id);
    let ask = must_ask(
        crate::net::guest::has_web(request.sender),
        has_network(&chosen.target),
        guest_requests::is_allowed(request.sender, &chosen.target),
    );
    let gate = AnswerGate::default();
    let question = Question { gate, request, target: chosen.target, sender, program: chosen.label };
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

/// Opens a link that waited for the storage service.
pub fn open_after_wait(shared: &Shared, question: &Question) {
    if let IntentTarget::Container { key } = &question.target
        && let Some((index, entry)) = installed(key)
        && must_wait(index, &entry)
    {
        return say(shared, open_wait::unread_image(&entry));
    }
    open(shared, question, false);
}

/// The desktop cannot read the image of the program, so it does not know if the program takes links.
fn must_wait(index: usize, entry: &Entry) -> bool {
    !live_window::is_in_use(index) && !open_wait::can_read_image(entry)
}

/// Frees the answers of an open question after its first second.
fn turn_gate(shared: &Shared) -> bool {
    if shared.borrow().desktop.link_question.as_ref().is_none_or(|question| question.gate.is_open()) {
        return false;
    }
    let mut s = shared.borrow_mut();
    let now = crate::cpu::now_nanos();
    let free = s.desktop.link_question.as_mut().is_some_and(|question| question.gate.turn(now));
    if free {
        s.notify();
    }
    free
}

fn say(shared: &Shared, note: String) {
    let mut s = shared.borrow_mut();
    s.desktop.show_toast(note, crate::cpu::now_nanos());
    s.notify();
}

/// Opens the address of a question. `allow` means that the person wants no more questions about
/// this pair of programs in this session.
pub fn open(shared: &Shared, question: &Question, allow: bool) {
    let Question { request, target, program, .. } = question;
    if allow {
        guest_requests::allow(request.sender, target.clone());
    }
    let window = match target {
        IntentTarget::Native(NativeHandler::WebReader) => {
            shared.borrow_mut().actions.push(UiAction::WebFetch(request.link.address.clone()));
            AppId::Web
        }
        IntentTarget::Native(_) => return,
        IntentTarget::Container { key } => {
            if let Some((index, entry)) = installed(key)
                && must_wait(index, &entry)
            {
                let note = match open_wait::hold(Open::Link(question.clone())) {
                    Ok(()) => format!("The disk with {program} starts. The address opens in a moment."),
                    Err(reason) => format!("{program} did not open the address: {reason}"),
                };
                return say(shared, note);
            }
            if let Err(reason) = open_in_container(key, request) {
                return say(shared, format!("{program} did not open the address: {reason}"));
            }
            live_window::raise_program(program);
            AppId::Guest
        }
    };
    let mut s = shared.borrow_mut();
    s.desktop.open_or_focus(window);
    s.actions.push(UiAction::WinOpen(window));
    s.notify();
}

fn open_in_container(key: &str, request: &LinkRequest) -> Result<(), String> {
    let (index, entry) = installed(key).ok_or("it is not installed")?;
    let address = &request.link.address;
    if live_window::deliver_link_to_running(index, address) {
        return Ok(());
    }
    let temporary = system_config::default_temporary(&entry);
    let started = if opens_of(&app_registry::program_types(), &entry).is_some() {
        intents::check_not_running(index, &entry)?;
        tools::start_guest_with_link(index, temporary, address.clone())
    } else {
        // An image from an older builder takes files and no links.
        let rel = format!("open/link-{}.html", cranos_runtime::lifecycle::allocate_id());
        let page = Vec::from(link_page(&request.link));
        match live_window::deliver_open_file_to_running(index, &rel, page) {
            Ok(_) => return Ok(()),
            Err(page) => {
                intents::check_not_running(index, &entry)?;
                tools::start_guest_with_file(Some(index), temporary, Some((rel, page)))
            }
        }
    };
    started.strip_prefix("error: ").map_or(Ok(()), |reason| Err(reason.into()))
}

/// The panel with the question.
#[composable(no_skip)]
pub fn QuestionPanel(shared: &Shared, question: &Question, screen: Size) {
    let place = Rect {
        x: libm::roundf((screen.width - WIDTH) * 0.5),
        y: libm::roundf((screen.height - HEIGHT) * 0.38),
        width: WIDTH,
        height: HEIGHT,
    };
    let text = LinkText {
        sender: question.sender.clone(),
        program: question.program.clone(),
        place: question.request.link.place.clone(),
        address: question.request.link.address.clone(),
    };
    let answer = |allow: bool| {
        let run = act(shared, UiAction::OpenLink { question: question.clone(), allow });
        let shared = Rc::clone(shared);
        Action::new(move || {
            let pressed = PRESSED_NS.load(Ordering::Relaxed);
            let takes = shared.borrow().desktop.link_question.as_ref().is_some_and(|q| q.gate.takes(pressed));
            if takes {
                run();
            }
        })
    };
    let answers = LinkAnswers {
        ready: question.gate.is_open(),
        cancel: Action::new(change(shared, |_| {})),
        open: answer(false),
        allow: answer(true),
    };
    Popover("__link", place, move || cranos_shell::link::LinkQuestion(text.clone(), answers.clone()));
}
