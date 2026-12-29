use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::kernel_fb_comp_vram_dbridge_hotpath::lock_screen_enter_enabled;
use cranos_runtime::kernel_session_docs_hotpath::{
    format_lock_end_line_into, format_lock_keyboard_label_into, format_password_dots_into,
};
use cranos_runtime::session_end::Goal;
use cranos_runtime::text_edit::TextEdit;
use cranos_shell::controls::{ButtonKind, Label, PushButton, TextField};
use cranos_shell::icons::{Symbol, SymbolView};
use cranos_shell::theme::{size, space, strong, text};
use cranpose::prelude::*;

use crate::shell_ui;

use super::cover::{Click, End, Picture, State};

const WHITE: Color = Color(1.0, 1.0, 1.0, 1.0);
const GRAY: Color = Color(1.0, 1.0, 1.0, 0.72);
const SHADE: Color = Color(0.0, 0.0, 0.0, 0.42);
const FIELD_W: f32 = 240.0;

#[composable(no_skip)]
pub(super) fn LockApp(state: &Rc<State>, (width, height): (f32, f32)) {
    let changes = rememberMutableStateOf(|| 0u64);
    state.changes.borrow_mut().get_or_insert(changes);
    let _ = changes.get();
    let shown = Rc::clone(&*state.picture.borrow());
    let state = Rc::clone(state);
    Box(
        Modifier::empty().fill_max_size(),
        BoxSpec::default(),
        move || {
            shell_ui::Wallpaper(width, height);
            let (shown, state) = (Rc::clone(&shown), Rc::clone(&state));
            if shown.dark {
                Box(
                    Modifier::empty()
                        .fill_max_size()
                        .background(Color::BLACK)
                        .test_tag("display:off"),
                    BoxSpec::default(),
                    || {},
                );
                return;
            }
            Column(
                Modifier::empty()
                    .fill_max_size()
                    .background(SHADE)
                    .padding(space::XL),
                ColumnSpec::default().horizontal_alignment(HorizontalAlignment::CenterHorizontally),
                move || {
                    Spacer(Modifier::empty().height(height * 0.1));
                    Label(
                        String::from(shown.date.as_ref()),
                        strong(GRAY, size::TITLE),
                        Modifier::empty(),
                    );
                    Label(
                        String::from(shown.time.as_ref()),
                        strong(WHITE, 72.0),
                        Modifier::empty().test_tag("lock:time"),
                    );
                    Spacer(Modifier::empty().weight(1.0));
                    Entry(&shown, &state);
                    Spacer(Modifier::empty().height(height * 0.08));
                    Ends(&shown, &state);
                },
            );
        },
    );
}

fn click(state: &Rc<State>, click: Click) -> impl Fn() + 'static {
    let state = Rc::clone(state);
    move || state.clicks.borrow_mut().push(click)
}

#[composable(no_skip)]
fn Entry(shown: &Rc<Picture>, state: &Rc<State>) {
    let (shown, state) = (Rc::clone(shown), Rc::clone(state));
    Column(
        Modifier::empty(),
        ColumnSpec::default()
            .vertical_arrangement(LinearArrangement::spaced_by(space::M))
            .horizontal_alignment(HorizontalAlignment::CenterHorizontally),
        move || {
            let view = &shown.screen;
            SymbolView(Symbol::Lock, 36.0, WHITE);
            if !view.title.is_empty() {
                Label(
                    view.title.into(),
                    strong(WHITE, size::HEADING),
                    Modifier::empty().test_tag("lock:title"),
                );
            }
            if let Some(name) = view.field {
                let mut dots = String::with_capacity(view.letters.saturating_mul(3));
                format_password_dots_into(view.letters, &mut dots);
                let cursor = Some(TextEdit::at_end(&dots));
                let nothing = cranos_shell::text_mouse::OnEdit::new(|_| {});
                TextField(
                    "lock:password".into(),
                    None,
                    dots,
                    name.into(),
                    cursor,
                    Modifier::empty().width(FIELD_W),
                    nothing,
                );
            }
            // The line keeps its place, so nothing moves when a message appears.
            let message = if view.busy && view.message.is_empty() {
                "Checking…".into()
            } else {
                view.message.clone()
            };
            Label(
                message,
                text(WHITE, size::BODY),
                Modifier::empty().height(20.0).test_tag("lock:message"),
            );
            let (enter, cancel) = (
                lock_screen_enter_enabled(view.field.is_some(), view.busy, view.letters),
                view.cancel,
            );
            if view.field.is_some() {
                Keys(shown.layout, shown.caps_lock, &state);
            }
            let state = Rc::clone(&state);
            Row(
                Modifier::empty(),
                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(space::M)),
                move || {
                    if cancel {
                        PushButton(
                            "lock:cancel".into(),
                            "Cancel".into(),
                            ButtonKind::Normal,
                            true,
                            click(&state, Click::Cancel),
                        );
                    }
                    let name = if cancel { "Continue" } else { "Unlock" };
                    PushButton(
                        "lock:enter".into(),
                        name.into(),
                        ButtonKind::Primary,
                        enter,
                        click(&state, Click::Enter),
                    );
                },
            );
        },
    );
}

#[composable(no_skip)]
fn Keys(layout: Option<&'static str>, caps_lock: bool, state: &Rc<State>) {
    let state = Rc::clone(state);
    Row(
        Modifier::empty().height(28.0),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::M))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            if let Some(name) = layout {
                let mut label = String::with_capacity(12 + name.len());
                format_lock_keyboard_label_into(name, &mut label);
                PushButton(
                    "lock:keyboard".into(),
                    label,
                    ButtonKind::Normal,
                    true,
                    click(&state, Click::NextLayout),
                );
            }
            if caps_lock {
                Label(
                    "Caps Lock is on.".into(),
                    text(WHITE, size::BODY),
                    Modifier::empty().test_tag("lock:caps"),
                );
            }
        },
    );
}

#[composable(no_skip)]
fn Ends(shown: &Rc<Picture>, state: &Rc<State>) {
    if shown.screen.cancel {
        return;
    }
    let (shown, state) = (Rc::clone(shown), Rc::clone(state));
    Row(
        Modifier::empty().height(28.0),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::M))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || match &shown.ends {
            Some(End {
                title,
                programs,
                cancel,
            }) => {
                let mut line = String::with_capacity(title.len() + 48);
                format_lock_end_line_into(title, *programs, &mut line);
                Label(
                    line,
                    text(WHITE, size::BODY),
                    Modifier::empty().test_tag("lock:ends"),
                );
                if *cancel {
                    PushButton(
                        "lock:keep".into(),
                        "Cancel".into(),
                        ButtonKind::Normal,
                        true,
                        click(&state, Click::KeepRunning),
                    );
                }
            }
            None => {
                if crate::s3_sleep::is_supported() {
                    PushButton(
                        "lock:sleep".into(),
                        "Sleep".into(),
                        ButtonKind::Normal,
                        true,
                        click(&state, Click::Sleep),
                    );
                }
                let restart = Goal::Restart { entry: None };
                for (tag, goal) in [("lock:restart", restart), ("lock:shutdown", Goal::PowerOff)] {
                    PushButton(
                        tag.into(),
                        goal.verb().into(),
                        ButtonKind::Normal,
                        true,
                        click(&state, Click::End(goal)),
                    );
                }
            }
        },
    );
}
