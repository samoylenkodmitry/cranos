//! The lock screen: its files, its picture and its keys.
//!
//! [`cranos_runtime::lock`] holds the rules. The screen is a second user interface over the whole
//! picture, so the desktop draws nothing while it is open. Keys and clicks from the network stop before
//! the input queue.

use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::hotkeys::{HotkeyAction, HotkeyModifiers};
use cranos_runtime::kernel_fb_comp_vram_dbridge_hotpath::{
    lock_screen_enter_enabled, lock_screen_logical_area, lock_screen_next_clock_deadline,
    lock_screen_should_poll_clock,
};
use cranos_runtime::kernel_session_docs_hotpath::{
    format_lock_end_line_into, format_lock_keyboard_label_into, format_password_dots_into,
};
use cranos_runtime::lock::{self, Derive, Disk, Key, Press, Screen, Typed, View};
use cranos_runtime::session_end::{Goal, Origin};
use cranos_runtime::store_keys::Older;
use cranos_runtime::text_edit::TextEdit;
use cranos_shell::controls::{ButtonKind, Label, PushButton, TextField};
use cranos_shell::icons::{Symbol, SymbolView};
use cranos_shell::theme::{OtherInterface, size, space, strong, text};
use cranpose::prelude::*;

pub use cranos_runtime::lock::Task;

use crate::cranpose_host::CranposeHost;
use crate::input::{self, InputEvent, KeyCode, KeyedEvent};
use crate::store_key::{self, file};
use crate::sync::SpinMutex;
use crate::{cpu, fat32, kprintln, local_time, session_end, shell_ui, system_config};

const KEY_PATH: &str = "/esp/EFI/cranos/LOCK.KEY";
const COPY_PATH: &str = "/esp/EFI/cranos/LOCK.BAK";
const ATTEMPTS_PATH: &str = "/esp/EFI/cranos/LOCKTRY.DAT";
const MAX_FILE: usize = 256;
const WORK_NS: u64 = 4_000_000;

static SCREEN: SpinMutex<Screen> = SpinMutex::new(Screen::new());
static SHOWN: AtomicBool = AtomicBool::new(false);
static LOCKED: AtomicBool = AtomicBool::new(false);
static COVERS: AtomicBool = AtomicBool::new(false);

struct Files;

impl Disk for Files {
    fn write_attempts(&mut self, count: u32) -> Result<(), String> {
        fat32::write_file_safe(ATTEMPTS_PATH, &lock::encode_attempts(count))
            .map(|_| ())
            .map_err(|error| {
                kprintln!("[lock] {ATTEMPTS_PATH}: {error}");
                String::from(error)
            })
    }

    fn write_key(&mut self, key: Option<&Key>) -> Result<(), String> {
        store_key::write(key)
    }

    fn typed(&mut self, typed: &Typed, key: &Key) {
        store_key::typed(typed, key);
    }

    fn checked(&mut self, right: bool) {
        store_key::checked(right);
    }

    fn typed_new(&mut self, typed: &Typed, rounds: u32) {
        store_key::typed_new(typed, rounds);
    }

    fn is_ready(&mut self) -> bool {
        store_key::is_ready()
    }

    fn typed_old(&mut self, typed: &Typed) {
        store_key::typed_old(typed);
    }

    fn old_end(&mut self) -> Option<Older> {
        store_key::old_end()
    }
}

fn read(path: &str) -> Result<Vec<u8>, &'static str> {
    fat32::read_complete(path, MAX_FILE)
}

/// Reads the password before the first picture of the desktop.
pub fn restore() {
    let (key, copy, attempts) = (read(KEY_PATH), read(COPY_PATH), read(ATTEMPTS_PATH));
    let protection = lock::protection(file(&key), file(&copy));
    store_key::restore(&protection);
    with(|screen| {
        *screen = Screen::at_start(
            protection,
            lock::decode_attempts(file(&attempts)),
            cpu::now_nanos(),
        )
    });
}

fn with<T>(run: impl FnOnce(&mut Screen) -> T) -> T {
    let mut screen = SCREEN.lock();
    let result = run(&mut screen);
    LOCKED.store(screen.is_locked(), Ordering::Release);
    if SHOWN.swap(screen.is_shown(), Ordering::AcqRel) && !screen.is_shown() {
        // A person can leave the page before the answer.
        store_key::drop_old();
    }
    result
}

/// The screen covers the desktop, for the lock or for a change of the password.
pub fn is_shown() -> bool {
    SHOWN.load(Ordering::Acquire)
}

pub fn is_locked() -> bool {
    LOCKED.load(Ordering::Acquire)
}

pub fn has_password() -> bool {
    SCREEN.lock().has_password()
}

/// Locks the desktop. A computer without a password stays open and gives `false`.
pub fn lock() -> bool {
    with(Screen::lock)
}

/// Opens the page that sets, changes or removes the password.
pub fn open(task: Task) {
    const SAMPLE: u32 = 20_000;
    let began = cpu::now_nanos();
    core::hint::black_box(Derive::new(b"sample", b"salt", SAMPLE).step(SAMPLE));
    let rounds = lock::rounds_for(SAMPLE, cpu::now_nanos().saturating_sub(began));
    let salt = crate::pal::random();
    store_key::drop_new();
    with(|screen| screen.open(task, salt, rounds));
}

/// Does a part of a running check, and of the work on the keys behind the password. Returns `true` while more is
/// to do.
pub fn work() -> bool {
    let checks = is_shown()
        && with(|screen| {
            let until = cpu::now_nanos() + WORK_NS;
            let mut now = cpu::now_nanos();
            while screen.has_work(now) && now < until {
                screen.work(2_000, now, &mut Files);
                now = cpu::now_nanos();
                if screen.waits_for_keys() {
                    // Another processor or a later pass has to end its part first.
                    break;
                }
            }
            screen.has_work(now)
        });
    store_key::step() | checks
}

#[derive(Clone, Default, PartialEq)]
struct Picture {
    dark: bool,
    screen: View,
    layout: Option<&'static str>,
    caps_lock: bool,
    time: Rc<str>,
    date: Rc<str>,
    ends: Option<End>,
}

#[derive(Clone, PartialEq)]
struct End {
    title: String,
    programs: usize,
    cancel: bool,
}

fn clock() -> (String, String) {
    local_time::now().map_or_else(Default::default, |now| {
        (system_config::time().clock.time(&now), now.long_date())
    })
}

fn picture((time, date): (String, String), dark: bool) -> Picture {
    if dark {
        return Picture {
            dark,
            ..Picture::default()
        };
    }
    let keyboard = input::keyboard_status();
    Picture {
        dark,
        layout: keyboard.can_switch.then(|| keyboard.layout.name()),
        caps_lock: keyboard.caps_lock,
        screen: SCREEN.lock().view(cpu::now_nanos()),
        time: Rc::from(time),
        date: Rc::from(date),
        ends: session_end::session_view().map(|view| End {
            title: view.title,
            programs: session_end::open_programs(),
            cancel: view.cancel.is_some(),
        }),
    }
}

#[derive(Clone, Copy)]
enum Click {
    Enter,
    Cancel,
    NextLayout,
    Sleep,
    End(Goal),
    KeepRunning,
}

struct State {
    picture: RefCell<Rc<Picture>>,
    clicks: RefCell<Vec<Click>>,
    changes: RefCell<Option<MutableState<u64>>>,
}

/// The user interface of the lock screen, or the black picture while nobody uses the computer.
pub struct Cover {
    host: CranposeHost,
    state: Rc<State>,
    clicks_drain: Vec<Click>,
    clock_ns: u64,
    _look: OtherInterface,
}

/// Nobody can see the desktop. The lock screen is open or the display is off.
pub fn covers_desktop() -> bool {
    COVERS.load(Ordering::Acquire)
}

impl Drop for Cover {
    fn drop(&mut self) {
        COVERS.store(false, Ordering::Release);
    }
}

impl Cover {
    pub fn new(
        (width, height): (u32, u32),
        scale: f32,
        fonts: &[&'static [u8]],
        dark: bool,
    ) -> Self {
        let state = Rc::new(State {
            picture: RefCell::new(Rc::new(picture(clock(), dark))),
            clicks: RefCell::default(),
            changes: RefCell::default(),
        });
        let shown = Rc::clone(&state);
        let look = OtherInterface::begin();
        let area = lock_screen_logical_area(width, height, scale);
        let host = CranposeHost::new(width, height, scale, SystemTheme::Dark, fonts, move || {
            LockApp(&shown, area);
        });
        COVERS.store(true, Ordering::Release);
        Self {
            host,
            state,
            clicks_drain: Vec::new(),
            clock_ns: 0,
            _look: look,
        }
    }

    pub fn host(&mut self) -> &mut CranposeHost {
        &mut self.host
    }

    /// Takes a key. The other events go to the user interface.
    pub fn takes(&mut self, keyed: &KeyedEvent) -> bool {
        let press = match keyed.event {
            InputEvent::KeyDown {
                key,
                ctrl,
                shift,
                alt,
            } if switches_layout(key, ctrl, shift, alt) => {
                if !keyed.repeat {
                    input::next_layout();
                }
                return true;
            }
            InputEvent::KeyDown { ctrl: true, .. } | InputEvent::KeyDown { alt: true, .. } => {
                return true;
            }
            InputEvent::KeyDown { key, .. } => match key {
                KeyCode::Char(letter) => Press::Char(letter),
                KeyCode::Backspace => Press::Backspace,
                KeyCode::Enter if !keyed.repeat => Press::Enter,
                KeyCode::Escape => Press::Escape,
                _ => return true,
            },
            InputEvent::KeyUp { .. } | InputEvent::ModifiersChanged { .. } => return true,
            _ => return false,
        };
        with(|screen| screen.press(press, cpu::now_nanos(), &mut Files));
        true
    }

    /// Does the clicks and takes the new state into the picture.
    pub fn poll(&mut self, dark: bool) {
        self.clicks_drain.clear();
        {
            let mut clicks = self.state.clicks.borrow_mut();
            if !clicks.is_empty() {
                core::mem::swap(&mut *clicks, &mut self.clicks_drain);
            }
        }
        if !self.clicks_drain.is_empty() {
            for click in self.clicks_drain.drain(..) {
                match click {
                    Click::Enter => with(|screen| screen.enter(cpu::now_nanos(), &mut Files)),
                    Click::Cancel => with(Screen::cancel),
                    Click::NextLayout => input::next_layout(),
                    Click::Sleep => {
                        if let Err(why) = crate::s3_sleep::enter_s3() {
                            kprintln!("[lock] S3 sleep refused: {}", why);
                        }
                    }
                    // The panel of the desktop names the programs. This screen shows only their number, so a
                    // person who comes by learns no name and ends no program by force.
                    Click::End(goal) => {
                        let _ = session_end::request(goal, Origin::Person);
                    }
                    Click::KeepRunning => session_end::cancel(session_end::SESSION),
                }
            }
        }
        if dark {
            let changed = {
                let mut cur = self.state.picture.borrow_mut();
                if cur.dark {
                    false
                } else {
                    self.clock_ns = 0;
                    *cur = Rc::new(Picture {
                        dark: true,
                        ..Picture::default()
                    });
                    true
                }
            };
            if changed && let Some(changes) = &*self.state.changes.borrow() {
                changes.set(changes.get_non_reactive() + 1);
            }
            return;
        }
        let now = cpu::now_nanos();
        let next_clock = if lock_screen_should_poll_clock(
            now,
            self.clock_ns,
            self.state.picture.borrow().dark,
        ) {
            self.clock_ns = lock_screen_next_clock_deadline(now);
            Some(clock())
        } else {
            None
        };
        let keyboard = input::keyboard_status();
        let layout = keyboard.can_switch.then(|| keyboard.layout.name());
        let caps_lock = keyboard.caps_lock;
        let screen = SCREEN.lock().view(now);
        let ends = session_end::session_view().map(|view| End {
            title: view.title,
            programs: session_end::open_programs(),
            cancel: view.cancel.is_some(),
        });
        let changed = {
            let mut cur = self.state.picture.borrow_mut();
            let clock_changed = next_clock.as_ref().is_some_and(|(t, d)| {
                t.as_str() != cur.time.as_ref() || d.as_str() != cur.date.as_ref()
            });
            if cur.dark
                || cur.layout != layout
                || cur.caps_lock != caps_lock
                || cur.screen != screen
                || cur.ends != ends
                || clock_changed
            {
                let (time, date) = match next_clock {
                    Some((t, d)) => (Rc::from(t), Rc::from(d)),
                    None => (Rc::clone(&cur.time), Rc::clone(&cur.date)),
                };
                *cur = Rc::new(Picture {
                    dark: false,
                    layout,
                    caps_lock,
                    screen,
                    time,
                    date,
                    ends,
                });
                true
            } else {
                false
            }
        };
        if changed && let Some(changes) = &*self.state.changes.borrow() {
            changes.set(changes.get_non_reactive() + 1);
        }
    }
}

fn switches_layout(key: KeyCode, ctrl: bool, shift: bool, alt: bool) -> bool {
    let mods = HotkeyModifiers {
        ctrl,
        alt,
        shift,
        meta: input::meta_pressed(),
    };
    key.hotkey_name_str().is_some_and(|key| {
        let bindings = system_config::effective_hotkeys();
        bindings.iter().any(|binding| {
            binding.action == HotkeyAction::SwitchKeyboard && binding.chord.matches(mods, key)
        })
    })
}

const WHITE: Color = Color(1.0, 1.0, 1.0, 1.0);
const GRAY: Color = Color(1.0, 1.0, 1.0, 0.72);
const SHADE: Color = Color(0.0, 0.0, 0.0, 0.42);
const FIELD_W: f32 = 240.0;

#[composable(no_skip)]
fn LockApp(state: &Rc<State>, (width, height): (f32, f32)) {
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
