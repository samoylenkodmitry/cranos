//! Asks the person about saved memory that this computer cannot open. The rules and the texts are in
//! [`cranos_runtime::old_memory`].

use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::guest_request::AnswerGate;
use cranos_runtime::kernel_audio_acpi_native_hotpath::old_memory_text_height;
use cranos_runtime::linux_app::Entry;
use cranos_runtime::old_memory::{Act, Answer, Kept, Next, OldMemory, Question, Start};
use cranos_runtime::system_config::{container_key, container_key_eq};
use cranos_runtime::user_message::{MEMORY_NO_KEY, app_launch_failure};
use cranos_shell::controls::{ButtonKind, PushButton};
use cranos_shell::icons::{Symbol, SymbolView};
use cranos_shell::theme::{palette, size, space, strong, text};
use cranpose::prelude::*;

use crate::shell_ui::{Popover, Shared, act, change};
use crate::sync::SpinMutex;
use crate::ui::UiAction;
use crate::{links, live_window, lock_screen, session_end, store_key, tools, vm_snapshot_host, vm_snapshot_store};

const WIDTH: f32 = 440.0;

static STATE: SpinMutex<OldMemory> = SpinMutex::new(OldMemory::new());

/// The question on the desktop.
#[derive(Clone, Debug)]
pub struct Shown {
    question: Question,
    /// The question can come at any time. A click that a person made for something else gives no answer.
    gate: AnswerGate,
}

/// A program did not start for the reason `why`. The question comes when its copy has no key here.
pub fn start_waits(program: &Entry, name: &str, why: &str) {
    if why == MEMORY_NO_KEY {
        STATE.lock().start_waits(Start { name: name.into(), program: container_key(program) });
    }
}

/// The programs whose copy has no key here. `None`: CranOS does not know them yet.
pub fn programs() -> Option<Vec<Kept>> {
    let copies = vm_snapshot_store::without_key()?;
    if copies.is_empty() {
        return Some(Vec::new());
    }
    let catalog = live_window::catalog();
    let kept = copies.into_iter().map(|(name, has_password)| Kept {
        label: vm_snapshot_host::program_label(&name),
        has_files: catalog
            .iter()
            .any(|one| one.has_persistent_home() && session_end::memory_name(one) == name),
        has_password,
        name,
    });
    Some(kept.collect())
}

/// Shows the question when nothing else is open. Returns `true` when the desktop changed.
pub fn poll(shared: &Shared) -> bool {
    if shared.borrow().desktop.has_popover() {
        return turn(shared);
    }
    if !STATE.lock().is_due() || lock_screen::is_shown() || session_end::is_active() {
        return false;
    }
    let Some(kept) = programs() else { return false };
    let next = STATE.lock().next(kept);
    match next {
        None => return false,
        Some(Next::Ask(question)) => show(shared, question),
        Some(Next::Start(programs)) => programs.iter().for_each(|program| start(shared, program)),
    }
    true
}

/// The answers become free, and a late start joins the question.
fn turn(shared: &Shared) -> bool {
    let mut s = shared.borrow_mut();
    let Some(shown) = s.desktop.memory_question.as_mut() else { return false };
    let is_free = shown.gate.turn(crate::cpu::now_nanos());
    let mut state = STATE.lock();
    if is_free {
        state.was_seen();
    }
    let is_new = is_free | state.join(&mut shown.question);
    if is_new {
        s.notify();
    }
    is_new
}

fn show(shared: &Shared, question: Question) {
    let mut s = shared.borrow_mut();
    s.desktop.close_popovers();
    s.desktop.memory_question = Some(Shown { question, gate: AnswerGate::default() });
    s.notify();
}

/// Starts a program that waited for the answer.
fn start(shared: &Shared, program: &str) {
    let catalog = live_window::catalog();
    let Some(app) = catalog.iter().position(|entry| container_key_eq(entry, program)) else { return };
    let answer = tools::start_guest(Some(app), false);
    if let Some(reason) = answer.strip_prefix("error:") {
        let mut s = shared.borrow_mut();
        s.desktop.show_toast(app_launch_failure(&catalog[app].label, reason), crate::cpu::now_nanos());
        s.notify();
    }
}

/// Does what the person wants.
pub fn answer(shared: &Shared, question: Question, answer: Answer) {
    shared.borrow_mut().desktop.close_popovers();
    let copies = match (vm_snapshot_store::without_key(), answer) {
        (Some(copies), _) => copies,
        // The store closed for a moment. The person answers again.
        (None, Answer::Sure) => return show(shared, question),
        (None, _) => Vec::new(),
    };
    let act = STATE.lock().answer(question, answer, |name| copies.iter().any(|copy| copy.0 == name));
    match act {
        Act::ShowPassword => lock_screen::open(cranos_runtime::lock::Task::Old),
        Act::Ask(question) => show(shared, question),
        Act::Delete { names, starts } => {
            names.iter().for_each(|name| session_end::delete_memory(name));
            store_key::forget_old();
            starts.iter().for_each(|program| start(shared, program));
        }
    }
    shared.borrow_mut().notify();
}

/// The height of a text in a field of this width.
fn height(line: &str, size: f32) -> f32 {
    old_memory_text_height(cranos_shell::shell::text_width(line, size), WIDTH, space::L, size)
}

/// The panel with the question. No key gives an answer. Escape and a click beside the panel mean "Later".
#[composable(no_skip)]
pub fn QuestionPanel(shared: &Shared, shown: &Shown, screen: Size) {
    let Shown { question, gate } = shown;
    let mut title = String::with_capacity(64);
    question.write_title_into(&mut title);
    let mut about = String::with_capacity(128);
    question.write_text_into(&mut about);
    let height = 132.0 + height(&title, size::BODY) + height(&about, size::CAPTION);
    let place = Rect {
        x: libm::roundf((screen.width - WIDTH) * 0.5),
        y: libm::roundf((screen.height - height) * 0.38),
        width: WIDTH,
        height,
    };
    let button = {
        let (shared, question, ready) = (Rc::clone(shared), question.clone(), gate.is_open());
        Rc::new(move |tag: &str, name: &str, kind: ButtonKind, answer: Answer| {
            let run = act(&shared, UiAction::OldMemory { question: question.clone(), answer });
            let shared = Rc::clone(&shared);
            PushButton(String::from(tag), String::from(name), kind, ready, move || {
                let is_open = shared.borrow().desktop.memory_question.as_ref().is_some_and(|s| links::takes_press(&s.gate));
                if is_open {
                    run();
                }
            });
        })
    };
    let (is_second, delete, has_password) = (question.is_second, question.delete_button(), question.has_password());
    let later = Rc::new(change(shared, |_| {}));
    Popover("__old_memory", place, move || {
        let (title, about, button, later) = (title.clone(), about.clone(), Rc::clone(&button), Rc::clone(&later));
        Column(
            Modifier::empty().fill_max_size().padding(space::L),
            ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(space::S)),
            move || {
                let p = palette();
                SymbolView(Symbol::Lock, 28.0, p.label);
                Text(title.clone(), Modifier::empty().test_tag("old-memory:title"), strong(p.label, size::BODY));
                Text(about.clone(), Modifier::empty().test_tag("old-memory:text"), text(p.label_secondary, size::CAPTION));
                Box(Modifier::empty().weight(1.0), BoxSpec::default(), || {});
                let (button, later) = (Rc::clone(&button), Rc::clone(&later));
                Row(
                    Modifier::empty().fill_max_width(),
                    RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(space::S)),
                    move || {
                        let later = Rc::clone(&later);
                        let name = if is_second { "Cancel" } else { "Later" };
                        PushButton("old-memory:later".into(), name.into(), ButtonKind::Normal, true, move || later());
                        Box(Modifier::empty().weight(1.0), BoxSpec::default(), || {});
                        if is_second {
                            button("old-memory:sure", delete, ButtonKind::Destructive, Answer::Sure);
                            return;
                        }
                        button("old-memory:delete", delete, ButtonKind::Normal, Answer::Delete);
                        if has_password {
                            button("old-memory:password", "Type Old Password…", ButtonKind::Primary, Answer::TypePassword);
                        }
                    },
                );
            },
        );
    });
}
