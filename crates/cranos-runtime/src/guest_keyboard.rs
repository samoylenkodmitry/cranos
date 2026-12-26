//! Keys for the window of a guest.
//!
//! A guest that knows the event [`KEYBOARD`] gets the keys as the person presses them and the layouts of
//! the desktop. A guest from an older image has only the US layout. It gets the US key of each character.

use crate::keyboard::{LEFT_DEAD_KEY, Layout, MAX_LAYOUTS, Modifiers};
use crate::surface::{KEY, KEYBOARD};
use alloc::vec::Vec;

/// Number of an event and its two words.
pub type Event = (u16, u32, u32);

// Linux codes of Shift, Ctrl, Alt, AltGr and Super.
const MODIFIERS: [u32; 5] = [42, 29, 56, 100, 125];

/// Layouts of the desktop, as a guest gets them.
#[derive(Clone, Copy, Debug, Eq)]
pub struct Layouts {
    list: [Option<Layout>; MAX_LAYOUTS],
    len: u8,
    active: u8,
    caps_lock: bool,
}

impl PartialEq for Layouts {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
            && self.active == other.active
            && self.caps_lock == other.caps_lock
    }
}

impl Layouts {
    /// Shortcuts need Latin letters. A list without them gets the US layout at its end.
    pub fn new(list: &[Layout], active: Layout, caps_lock: bool) -> Self {
        let mut slots = [None; MAX_LAYOUTS];
        let mut len = 0usize;
        if list.iter().take(MAX_LAYOUTS).any(|&l| l == active) {
            for &layout in list.iter().take(MAX_LAYOUTS) {
                slots[len] = Some(layout);
                len += 1;
            }
        } else {
            slots[0] = Some(active);
            len = 1;
        }
        if !slots[..len]
            .iter()
            .flatten()
            .any(|layout| layout.is_latin())
            && len < MAX_LAYOUTS
        {
            slots[len] = Some(Layout::us());
            len += 1;
        }
        let at = slots[..len]
            .iter()
            .position(|&layout| layout == Some(active))
            .unwrap_or(0);
        Self {
            list: slots,
            len: len as u8,
            active: at as u8,
            caps_lock,
        }
    }

    fn as_slice(&self) -> &[Option<Layout>] {
        &self.list[..usize::from(self.len)]
    }

    fn get(&self, index: usize) -> Option<Layout> {
        self.as_slice().get(index).copied().flatten()
    }

    fn active(&self) -> Layout {
        self.get(usize::from(self.active))
            .unwrap_or_else(Layout::us)
    }

    // The same list with another active layout and without Caps Lock.
    fn with(&self, layout: Layout) -> Self {
        match self
            .as_slice()
            .iter()
            .position(|&other| other == Some(layout))
        {
            Some(active) => Self {
                active: active as u8,
                caps_lock: false,
                ..*self
            },
            None => Self::new(&[], layout, false),
        }
    }

    // Layout for a shortcut: the active one, or the first one with Latin letters.
    fn for_shortcut(&self) -> Self {
        let first = core::iter::once(self.active());
        let rest = self.as_slice().iter().flatten().copied();
        let chosen = first
            .chain(rest)
            .find(|layout| layout.is_latin())
            .unwrap_or_else(Layout::us);
        self.with(chosen)
    }

    // Finds the key of a character: first in the active layout, then in the others.
    fn find(&self, c: char) -> Option<(Self, u8, bool, bool)> {
        let choices = core::iter::once(self.active())
            .chain(self.as_slice().iter().flatten().copied())
            .chain(core::iter::once(Layout::us()));
        choices.into_iter().find_map(|layout| {
            let (usage, shift, alt_gr) = layout.find_char(c)?;
            Some((self.with(layout), usage, shift, alt_gr))
        })
    }

    /// The words of the event [`KEYBOARD`]. A layout has the two letters of its xkb name, with five
    /// bits each. The first word has two layouts, then the number of the active one from bit 20 and
    /// Caps Lock in bit 22. The second word has the other two layouts.
    pub fn words(&self) -> (u32, u32) {
        let name = |index: usize| {
            let id = self.get(index).map_or("", Layout::id);
            id.bytes()
                .fold(0, |code, letter| code << 5 | u32::from(letter & 0x1F))
        };
        let state = u32::from(self.active) | u32::from(self.caps_lock) << 2;
        (
            name(0) | name(1) << 10 | state << 20,
            name(2) | name(3) << 10,
        )
    }
}

/// One key for a guest.
#[derive(Clone, Debug)]
pub struct GuestKey {
    /// USB usage of a key of a real keyboard. Text from another source has the number zero.
    pub usage: u8,
    /// A repeat of a held key.
    pub repeat: bool,
    pub modifiers: Modifiers,
    /// Character of text from another source.
    pub text: Option<char>,
    /// Linux code of the US key with this character.
    pub us_code: Option<u32>,
    /// Shift, Ctrl and Alt for the US key.
    pub us_modifiers: [bool; 3],
    pub layouts: Layouts,
}

impl GuestKey {
    /// Number of the key in the desktop. A press and its release have the same number. The number is
    /// zero for a key that no guest can get.
    pub fn id(&self) -> u32 {
        if self.usage > LEFT_DEAD_KEY {
            return linux_code(self.usage).unwrap_or(0);
        }
        let letter = self.text.and_then(|c| c.to_lowercase().next());
        self.us_code
            .or(letter.map(|c| 0x1000 + u32::from(c)))
            .unwrap_or(0)
    }
}

/// What a guest knows about layouts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GuestLayouts {
    /// Only the US layout.
    #[default]
    Us,
    /// Its own setting, like Windows.
    Own,
    /// The layouts of the desktop.
    Desktop,
}

struct Held {
    id: u32,
    code: u32,
    layouts: Layouts,
}

/// Keyboard of one guest window.
#[derive(Default)]
pub struct GuestKeyboard {
    kind: GuestLayouts,
    // Layouts that the guest has.
    sent: Option<Layouts>,
    modifiers: [bool; 5],
    held: Vec<Held>,
}

impl GuestKeyboard {
    pub fn new(kind: GuestLayouts) -> Self {
        Self {
            kind,
            ..Self::default()
        }
    }

    pub fn kind(&self) -> GuestLayouts {
        self.kind
    }

    /// The guest says that it knows the event. A guest that comes back from its saved memory says it
    /// again, because it has the layouts of an earlier time.
    pub fn share(&mut self) {
        if self.kind == GuestLayouts::Us {
            self.kind = GuestLayouts::Desktop;
        }
        self.sent = None;
    }

    /// Event for a new focus. The guest must get it before its first key. It goes to each Linux
    /// guest: one that comes back from its saved memory can still have a layout without Latin
    /// letters. It gets US keys until it calls [`Self::share`].
    pub fn focus(&mut self, layouts: &Layouts) -> Option<Event> {
        self.sent = None;
        match self.kind {
            GuestLayouts::Us => self.show(&layouts.with(Layout::us())),
            GuestLayouts::Own => None,
            GuestLayouts::Desktop => self.show(layouts),
        }
    }

    /// The guest releases its keys by itself. An event that still waits for the guest can get lost.
    pub fn blur(&mut self) {
        self.sent = None;
        self.modifiers = [false; 5];
        self.held.clear();
    }

    /// Translates one key press into `out`, clearing `out` first with zero heap allocations once warm.
    pub fn press_into(&mut self, key: &GuestKey, out: &mut Vec<Event>) {
        out.clear();
        let id = key.id();
        if key.repeat
            && (self.kind != GuestLayouts::Own || !self.held.iter().any(|held| held.id == id))
        {
            return;
        }
        let Some((mut code, modifiers, mut layouts)) = self.translate(key) else {
            return;
        };
        // The repeats of a held key belong to its press, also after a change of the layout.
        if let Some(held) = self.held.last().filter(|held| held.id == id) {
            (code, layouts) = (held.code, held.layouts);
        }
        self.held.retain(|held| held.id != id);
        out.reserve(7);
        if let Some(ev) = self.show(&layouts) {
            out.push(ev);
        }
        self.set_modifiers(modifiers, out);
        out.push((KEY, code, 1));
        self.held.push(Held { id, code, layouts });
    }

    /// A Linux guest repeats a held key by itself. The keyboard of a Windows guest is a PS/2 one, so its
    /// repeats come from here.
    pub fn press(&mut self, key: &GuestKey) -> Vec<Event> {
        let mut events = Vec::new();
        self.press_into(key, &mut events);
        events
    }

    /// Releases a key into `out`, clearing `out` first with zero heap allocations once warm.
    pub fn release_into(&mut self, id: u32, out: &mut Vec<Event>) {
        out.clear();
        if let Some(at) = self.held.iter().position(|held| held.id == id) {
            out.reserve(6);
            out.push((KEY, self.held.remove(at).code, 0));
            self.set_modifiers([false; 5], out);
        }
    }

    /// Releases a key by its number from [`GuestKey::id`]. A remote tap sends no separate release of
    /// Shift, Ctrl or Alt, so these keys go up with the key. The next press brings the layout of a
    /// plain letter back after a shortcut.
    pub fn release(&mut self, id: u32) -> Vec<Event> {
        let mut events = Vec::new();
        self.release_into(id, &mut events);
        events
    }

    /// Updates pointer modifiers into `out`, clearing `out` first with zero heap allocations once warm.
    pub fn hold_into(&mut self, held: Modifiers, pointer: bool, out: &mut Vec<Event>) {
        out.clear();
        let mut next = [
            held.shift(),
            held.ctrl(),
            held.left_alt(),
            held.right_alt(),
            false,
        ];
        if !pointer {
            for (next, old) in next.iter_mut().zip(self.modifiers) {
                *next &= old;
            }
        }
        if next != self.modifiers {
            out.reserve(5);
            self.set_modifiers(next, out);
        }
    }

    /// Shift, Ctrl and Alt of the keyboard for the pointer. A guest gets them before a click, before a turn
    /// of the wheel and during a drag. At other times (`pointer` is false) it gets only their release,
    /// so Alt alone opens no menu in a guest. Super belongs to the desktop.
    pub fn hold(&mut self, held: Modifiers, pointer: bool) -> Vec<Event> {
        let mut events = Vec::new();
        self.hold_into(held, pointer, &mut events);
        events
    }

    fn show(&mut self, layouts: &Layouts) -> Option<Event> {
        if self.kind == GuestLayouts::Own || self.sent.as_ref() == Some(layouts) {
            return None;
        }
        self.sent = Some(*layouts);
        let (a, b) = layouts.words();
        Some((KEYBOARD, a, b))
    }

    fn set_modifiers(&mut self, modifiers: [bool; 5], events: &mut Vec<Event>) {
        for ((code, old), new) in MODIFIERS.into_iter().zip(self.modifiers).zip(modifiers) {
            if old != new {
                events.push((KEY, code, new.into()));
            }
        }
        self.modifiers = modifiers;
    }

    // Code, modifiers and layouts for one press.
    fn translate(&self, key: &GuestKey) -> Option<(u32, [bool; 5], Layouts)> {
        let [shift, ctrl, alt] = key.us_modifiers;
        let meta = key.modifiers.meta();
        let us = || {
            Some((
                key.us_code?,
                [shift, ctrl, alt, false, meta],
                key.layouts.with(Layout::us()),
            ))
        };
        let keypad = (0x54..=0x63).contains(&key.usage);
        match (self.kind, key.usage) {
            (GuestLayouts::Us, _) => us(),
            // The guest gets the dead key and the letter. It joins them by itself.
            (_, LEFT_DEAD_KEY) => None,
            (GuestLayouts::Own, 0) => us(),
            // The desktop has no Num Lock. The guest may have it off, so the digits come from the letter keys.
            (GuestLayouts::Own, _) if keypad => us(),
            (GuestLayouts::Desktop, 0) => {
                let Some(c) = key.text else { return us() };
                let (layouts, usage, level, alt_gr) = key.layouts.find(c)?;
                let shift = level || shift && (ctrl || alt);
                Some((
                    linux_code(usage)?,
                    [shift, ctrl, alt, alt_gr, meta],
                    layouts,
                ))
            }
            (kind, usage) => {
                let held = key.modifiers;
                let (alt, alt_gr) = (held.left_alt(), held.right_alt());
                // Ctrl with AltGr gives a character in some layouts.
                let shortcut = !alt_gr && (held.ctrl() || alt || meta);
                let layouts = if shortcut {
                    key.layouts.for_shortcut()
                } else {
                    key.layouts
                };
                // Caps Lock of Windows could differ from the desktop, so Windows gets Shift for a letter.
                let turn = kind == GuestLayouts::Own
                    && layouts.caps_lock
                    && layouts.active().caps_turns_shift(usage, alt_gr);
                Some((
                    linux_code(usage)?,
                    [held.shift() != turn, held.ctrl(), alt, alt_gr, meta],
                    layouts,
                ))
            }
        }
    }
}

/// Linux code of a key by its USB usage, as in the HID driver of Linux. Caps Lock and Num Lock have
/// no code here: the state of Caps Lock goes with the layouts.
pub fn linux_code(usage: u8) -> Option<u32> {
    const CODES: [u8; 0x74] = [
        0, 0, 0, 0, 30, 48, 46, 32, 18, 33, 34, 35, 23, 36, 37, 38, // 00
        50, 49, 24, 25, 16, 19, 31, 20, 22, 47, 17, 45, 21, 44, 2, 3, // 10
        4, 5, 6, 7, 8, 9, 10, 11, 28, 1, 14, 15, 57, 12, 13, 26, // 20
        27, 43, 43, 39, 40, 41, 51, 52, 53, 0, 59, 60, 61, 62, 63, 64, // 30
        65, 66, 67, 68, 87, 88, 99, 70, 119, 110, 102, 104, 111, 107, 109, 106, // 40
        105, 108, 103, 0, 98, 55, 74, 78, 96, 79, 80, 81, 75, 76, 77, 71, // 50
        72, 73, 82, 83, 86, 127, 116, 117, 183, 184, 185, 186, 187, 188, 189, 190, // 60
        191, 192, 193, 194, // 70
    ];
    // The power key of a keyboard belongs to the desktop.
    CODES
        .get(usize::from(usage))
        .copied()
        .filter(|&code| !matches!(code, 0 | 116))
        .map(u32::from)
}
