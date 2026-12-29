use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::hotkeys::{HotkeyAction, HotkeyModifiers};
use cranos_runtime::kernel_fb_comp_vram_dbridge_hotpath::{
    lock_screen_logical_area, lock_screen_next_clock_deadline, lock_screen_should_poll_clock,
};
use cranos_runtime::lock::{Press, Screen, View};
use cranos_runtime::session_end::{Goal, Origin};
use cranos_shell::theme::OtherInterface;
use cranpose::prelude::*;

use crate::cranpose_host::CranposeHost;
use crate::input::{self, InputEvent, KeyCode, KeyedEvent};
use crate::{cpu, kprintln, local_time, session_end, system_config};

use super::state::{Files, SCREEN, with};
use super::ui::LockApp;

static COVERS: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Default, PartialEq)]
pub(super) struct Picture {
    pub(super) dark: bool,
    pub(super) screen: View,
    pub(super) layout: Option<&'static str>,
    pub(super) caps_lock: bool,
    pub(super) time: Rc<str>,
    pub(super) date: Rc<str>,
    pub(super) ends: Option<End>,
}

#[derive(Clone, PartialEq)]
pub(super) struct End {
    pub(super) title: String,
    pub(super) programs: usize,
    pub(super) cancel: bool,
}

#[derive(Clone, Copy)]
pub(super) enum Click {
    Enter,
    Cancel,
    NextLayout,
    Sleep,
    End(Goal),
    KeepRunning,
}

pub(super) struct State {
    pub(super) picture: RefCell<Rc<Picture>>,
    pub(super) clicks: RefCell<Vec<Click>>,
    pub(super) changes: RefCell<Option<MutableState<u64>>>,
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
