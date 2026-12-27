//! Opens the web and mail addresses that programs send. The person chooses the program for them in
//! the same way as the program for a type of file.

use alloc::rc::Rc;
use alloc::string::String;
use core::cell::RefCell;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::guest_request::{AnswerGate, LinkRequest, link_page, must_ask};
use cranos_runtime::intent::{
    IntentResolution, IntentTarget, MediaType, NativeHandler, resolve_media,
};
use cranos_runtime::kernel_apps_bridge_hotpath::{
    write_link_open_error_into, write_link_page_rel_into,
};
use cranos_runtime::kernel_audio_acpi_native_hotpath::link_missing_handler_note;
use cranos_runtime::kernel_dock_native_vr_storage_pass2_hotpath::{
    LinkDialogMeta, compute_link_dialog_rect, link_dialog_cache_matches,
};
use cranos_runtime::linux_app::Entry;
use cranos_runtime::program_types::{Opens, opens_of};
use cranos_runtime::system_config::container_key_eq;
use cranos_shell::controls::Action;
use cranos_shell::link::{HEIGHT, LinkAnswers, LinkText, WIDTH};
use cranpose::prelude::*;

use crate::desktop::AppId;
use crate::open_wait::{self, Image, Open};
use crate::shell_ui::{Popover, Shared, change};
use crate::ui::UiAction;
use crate::{app_registry, guest_requests, intents, live_window, system_config, tools};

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
    resolve_media(
        media,
        None,
        &cfg.intents,
        &live_window::catalog(),
        &programs,
    )
}

fn find_installed(catalog: &[Entry], key: &str) -> Option<usize> {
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

/// Opens a link that waited for the storage service.
pub fn open_after_wait(shared: &Shared, question: &Question) {
    start(shared, question, true);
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

fn say(shared: &Shared, note: String) {
    let mut s = shared.borrow_mut();
    s.desktop.show_toast(note, crate::cpu::now_nanos());
    s.notify();
}

/// Opens the address of a question. `allow` means that the person wants no more questions about
/// this pair of programs in this session.
pub fn open(shared: &Shared, question: &Question, allow: bool) {
    if allow {
        guest_requests::allow(question.request.sender, question.target.clone());
    }
    start(shared, question, false);
}

fn start(shared: &Shared, question: &Question, waited: bool) {
    let Question {
        request,
        target,
        program,
        ..
    } = question;
    let window = match target {
        IntentTarget::Native(NativeHandler::WebReader) => {
            shared
                .borrow_mut()
                .actions
                .push(UiAction::WebFetch(request.link.address.clone()));
            AppId::Web
        }
        IntentTarget::Native(_) => return,
        IntentTarget::Container { key } => {
            // Before a look at the image, the desktop does not know if the program takes links.
            let catalog = live_window::catalog();
            let opened = find_installed(&catalog, key)
                .ok_or_else(|| String::from("it is not installed"))
                .and_then(|index| {
                    let entry = &catalog[index];
                    let image = open_wait::image(index, entry, waited);
                    if image == Image::Later {
                        return open_wait::hold(entry, Open::Link(question.clone()), "The address")
                            .map(Some);
                    }
                    open_in_container(index, entry, image, request).map(|()| None)
                });
            match opened {
                Ok(None) => {}
                Ok(Some(note)) => return say(shared, note),
                Err(reason) => {
                    let mut msg = String::with_capacity(program.len() + reason.len() + 26);
                    write_link_open_error_into(&mut msg, program, &reason);
                    return say(shared, msg);
                }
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

fn open_in_container(
    index: usize,
    entry: &Entry,
    image: Image,
    request: &LinkRequest,
) -> Result<(), String> {
    let address = &request.link.address;
    if live_window::deliver_link_to_running(index, address) {
        return Ok(());
    }
    let temporary = system_config::default_temporary(entry);
    let takes_links = image == Image::Unreadable
        || opens_of(&app_registry::program_types(), entry).is_some_and(Opens::is_told);
    let started = if takes_links {
        intents::check_not_running(index, entry)?;
        tools::start_guest_with_link(index, temporary, address.clone())
    } else {
        // An image from an older builder takes files and no links.
        let mut rel = String::with_capacity(36);
        write_link_page_rel_into(&mut rel, cranos_runtime::lifecycle::allocate_id());
        let page = link_page(&request.link).into_bytes();
        match live_window::deliver_open_file_to_running(index, &rel, page) {
            Ok(_) => return Ok(()),
            Err(page) => {
                intents::check_not_running(index, entry)?;
                tools::start_guest_with_file(Some(index), temporary, Some((rel, page)))
            }
        }
    };
    started
        .strip_prefix("error: ")
        .map_or(Ok(()), |reason| Err(reason.into()))
}

struct CachedQuestionView {
    sender_surface: u64,
    launch_id: u32,
    text: LinkText,
    answers: LinkAnswers,
}

/// The panel with the question.
#[composable(no_skip)]
pub fn QuestionPanel(shared: &Shared, question: &Question, screen: Size) {
    let (px, py, pw, ph) = compute_link_dialog_rect(screen.width, screen.height, WIDTH, HEIGHT);
    let place = Rect {
        x: px,
        y: py,
        width: pw,
        height: ph,
    };
    let ready = question.gate.is_open();
    let meta = LinkDialogMeta {
        sender_surface: question.request.sender.surface,
        launch_id: question.request.launch_id,
        sender_name: &question.sender,
        program: &question.program,
        place: &question.request.link.place,
        address: &question.request.link.address,
        ready,
    };
    let cache = remember(|| Rc::new(RefCell::new(None::<Rc<CachedQuestionView>>))).with(Rc::clone);
    let view = {
        let mut slot = cache.borrow_mut();
        let reuse = slot.as_ref().is_some_and(|c| {
            link_dialog_cache_matches(
                (c.sender_surface, c.launch_id, c.answers.ready),
                (
                    &c.text.sender,
                    &c.text.program,
                    &c.text.place,
                    &c.text.address,
                ),
                &meta,
            )
        });
        if !reuse {
            let existing_strings = slot.as_ref().is_some_and(|c| {
                (c.sender_surface, c.launch_id) == (meta.sender_surface, meta.launch_id)
                    && (
                        &*c.text.sender,
                        &*c.text.program,
                        &*c.text.place,
                        &*c.text.address,
                    ) == (meta.sender_name, meta.program, meta.place, meta.address)
            });
            if existing_strings && let Some(c) = slot.as_ref() {
                let mut answers = c.answers.clone();
                answers.ready = ready;
                *slot = Some(Rc::new(CachedQuestionView {
                    sender_surface: c.sender_surface,
                    launch_id: c.launch_id,
                    text: c.text.clone(),
                    answers,
                }));
            } else {
                let make_answer = |allow: bool| {
                    let shared = Rc::clone(shared);
                    Action::new(move || {
                        let mut s = shared.borrow_mut();
                        if !s
                            .desktop
                            .link_question
                            .as_ref()
                            .is_some_and(|q| takes_press(&q.gate))
                        {
                            return;
                        }
                        let Some(question) = s.desktop.link_question.take() else {
                            return;
                        };
                        s.desktop.close_popovers();
                        s.actions.push(UiAction::OpenLink { question, allow });
                        s.notify();
                    })
                };
                *slot = Some(Rc::new(CachedQuestionView {
                    sender_surface: meta.sender_surface,
                    launch_id: meta.launch_id,
                    text: LinkText {
                        sender: question.sender.clone(),
                        program: question.program.clone(),
                        place: question.request.link.place.clone(),
                        address: question.request.link.address.clone(),
                    },
                    answers: LinkAnswers {
                        ready,
                        cancel: Action::new(change(shared, |_| {})),
                        open: make_answer(false),
                        allow: make_answer(true),
                    },
                }));
            }
        }
        Rc::clone(slot.as_ref().expect("populated above"))
    };
    Popover("__link", place, move || {
        cranos_shell::link::LinkQuestion(view.text.clone(), view.answers.clone())
    });
}
