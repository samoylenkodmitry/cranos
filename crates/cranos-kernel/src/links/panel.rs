use alloc::rc::Rc;
use core::cell::RefCell;

use cranos_runtime::kernel_dock_native_vr_storage_pass2_hotpath::{
    LinkDialogMeta, compute_link_dialog_rect, link_dialog_cache_matches,
};
use cranos_shell::controls::Action;
use cranos_shell::link::{HEIGHT, LinkAnswers, LinkText, WIDTH};
use cranpose::prelude::*;

use crate::shell_ui::{Popover, Shared, change};
use crate::ui::UiAction;

use super::poll::{Question, takes_press};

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
