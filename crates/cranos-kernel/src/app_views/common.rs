use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::ui_apps_drvhost_hotpath::write_prefixed_str_into;
use cranos_shell::controls::Sidebar;
use cranos_shell::document::{CodeActions, Document, Snippet};
use cranos_shell::theme::{metric, size, space};
use cranpose::prelude::*;

use crate::ui::UiAction;
use crate::ui_kit::{Shared, edit};

pub(super) const PAGE: usize = 6000;
const EXCERPT: usize = 2400;

fn excerpt(value: &str) -> String {
    String::from(cranos_runtime::app_config_bridge_hotpath::excerpt_str(
        value, EXCERPT,
    ))
}

pub(super) fn ask_ai_lazy<T: 'static>(
    shared: &Shared,
    state: &Rc<T>,
    fields: impl Fn(&T) -> (&str, &str) + 'static,
) -> impl Fn() + 'static {
    let st = Rc::clone(state);
    edit(shared, move |s| {
        let (title, body) = fields(&st);
        s.actions.push(UiAction::AskAiAbout {
            title: String::from(title),
            excerpt: excerpt(body),
        });
    })
}

pub(super) fn window(content: impl Fn() + 'static) {
    Column(
        Modifier::empty().fill_max_size(),
        ColumnSpec::default(),
        content,
    );
}

pub(super) fn page(
    modifier: Modifier,
    fill: Color,
    scroll: ScrollState,
    gap: f32,
    content: impl Fn() + 'static,
) {
    Column(
        modifier
            .background(fill)
            .vertical_scroll(scroll, false)
            .padding(space::L),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(gap)),
        content,
    );
}

pub(super) fn document(source: String, shared: &Shared) {
    let (run, open) = (Rc::clone(shared), Rc::clone(shared));
    let actions = CodeActions {
        run: Rc::new(move |snippet: &Snippet| {
            let mut s = run.borrow_mut();
            s.actions.push(UiAction::RunCodeSnippet {
                code: snippet.code.clone(),
                is_asm: snippet.is_asm,
            });
            s.notify();
        }),
        open: Rc::new(move |snippet: &Snippet| {
            let mut name = String::with_capacity(8 + snippet.ending.len());
            write_prefixed_str_into(&mut name, "snippet.", snippet.ending);
            let mut s = open.borrow_mut();
            s.actions.push(UiAction::OpenSnippetInEditor {
                name,
                code: snippet.code.clone(),
                is_asm: snippet.is_asm,
            });
            s.notify();
        }),
    };
    Document(source, size::BODY + 1.0, actions);
}

pub(super) fn split_window<T: 'static>(
    state: Rc<T>,
    shared: Shared,
    left: impl Fn(&Rc<T>, &Shared) + 'static,
    right: impl Fn(&Rc<T>, &Shared) + 'static,
) {
    let (left, right) = (Rc::new(left), Rc::new(right));
    Row(
        Modifier::empty().fill_max_size(),
        RowSpec::default(),
        move || {
            let (left, st, sh) = (Rc::clone(&left), Rc::clone(&state), Rc::clone(&shared));
            Sidebar(metric::SIDEBAR_W, move || left(&st, &sh));
            let (right, st, sh) = (Rc::clone(&right), Rc::clone(&state), Rc::clone(&shared));
            Column(
                Modifier::empty().weight(1.0).fill_max_height(),
                ColumnSpec::default(),
                move || right(&st, &sh),
            );
        },
    );
}
