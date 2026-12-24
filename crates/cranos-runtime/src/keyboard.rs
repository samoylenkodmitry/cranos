//! Keyboard layouts: from a key of a keyboard to its character.
//!
//! A key has its USB usage number. A PS/2 keyboard gets the same numbers from [`ps2_usage`]. A dead
//! key is a combining mark in the table. It waits for the next letter.

use alloc::vec::Vec;

const TABLE: &str = include_str!("keyboard_layouts.txt");

/// Highest number of layouts in use. xkb in a Linux guest has four groups.
pub const MAX_LAYOUTS: usize = 4;

pub const CAPS_LOCK: u8 = 0x39;

/// Usage number for the character of an earlier dead key that does not join the next letter. No key of
/// a USB keyboard has this number.
pub const LEFT_DEAD_KEY: u8 = 1;

/// One layout of the table.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    head: &'static str,
    rows: &'static str,
}

impl PartialEq for Layout {
    fn eq(&self, other: &Self) -> bool {
        self.id() == other.id()
    }
}

impl Eq for Layout {}

impl Layout {
    pub fn all() -> impl Iterator<Item = Self> {
        TABLE.split("\nlayout ").skip(1).filter_map(|text| text.split_once('\n')).map(|(head, rows)| Self { head, rows })
    }

    pub fn find(id: &str) -> Option<Self> {
        Self::all().find(|layout| layout.id() == id)
    }

    /// The first layout of the table.
    pub fn us() -> Self {
        Self::all().next().unwrap_or(Self { head: "us US alt English (US)", rows: "" })
    }

    fn word(self, index: usize) -> &'static str {
        self.head.splitn(4, ' ').nth(index).unwrap_or_default()
    }

    /// Name in xkb and in the settings file.
    pub fn id(self) -> &'static str {
        self.word(0)
    }

    /// Name in the menu bar.
    pub fn short(self) -> &'static str {
        self.word(1)
    }

    pub fn name(self) -> &'static str {
        self.word(3)
    }

    /// The right Alt key selects the third character of a key.
    pub fn alt_gr(self) -> bool {
        self.word(2) == "altgr"
    }

    pub fn is_latin(self) -> bool {
        self.key(0x04, false, false).is_some_and(|c| c.is_ascii_alphabetic())
    }

    /// Character of a key, or the combining mark of a dead key.
    pub fn key(self, usage: u8, shift: bool, alt_gr: bool) -> Option<char> {
        if let Some(c) = keypad(usage) {
            return Some(c);
        }
        let row = self.row(usage)?;
        // A row of two characters ignores AltGr.
        let level = usize::from(shift) + 2 * usize::from(alt_gr && row.split(' ').count() > 2);
        character(row.split(' ').nth(level)?)
    }

    fn row(self, usage: u8) -> Option<&'static str> {
        self.rows.lines().find_map(|line| {
            let (number, row) = line.split_once(' ')?;
            (u8::from_str_radix(number, 16) == Ok(usage)).then_some(row)
        })
    }

    /// Character of a key with the state of Caps Lock.
    pub fn typed(self, usage: u8, shift: bool, alt_gr: bool, caps: bool) -> Option<char> {
        if caps && alt_gr && let Some(row) = self.row(usage).filter(|row| row.split(' ').count() > 2) {
            // The table has these characters, because the layouts have no common rule for them.
            let level = usize::from(shift) + if row.split(' ').count() > 4 { 4 } else { 2 };
            return character(row.split(' ').nth(level)?);
        }
        let (small, large) = (self.key(usage, false, false), self.key(usage, true, false));
        if caps && small != large && small.map(upper) == large {
            return self.key(usage, !shift, false);
        }
        self.key(usage, shift, alt_gr).map(|c| if caps { upper(c) } else { c })
    }

    /// Caps Lock gives this key the character of the other Shift state.
    pub fn caps_turns_shift(self, usage: u8, alt_gr: bool) -> bool {
        let key = |shift| self.key(usage, shift, alt_gr);
        key(false) != key(true) && [false, true].iter().all(|&shift| self.typed(usage, shift, alt_gr, true) == key(!shift))
    }

    /// Key of a character with its Shift and AltGr.
    pub fn find_char(self, c: char) -> Option<(u8, bool, bool)> {
        self.rows.lines().find_map(|line| {
            let (number, row) = line.split_once(' ')?;
            // The characters after the first four need Caps Lock.
            let level = row.split(' ').take(4).position(|token| character(token) == Some(c))?;
            Some((u8::from_str_radix(number, 16).ok()?, level & 1 != 0, level & 2 != 0))
        })
    }

    /// Layouts in the keyboard settings of a Linux system: `/etc/vconsole.conf`,
    /// `/etc/default/keyboard` and the keyboard file of xorg. The layouts of the desktop come before
    /// the one of the console. The US layout goes in front when no layout has Latin letters.
    pub fn guess(files: &[&str]) -> Vec<Self> {
        let lines = || files.iter().flat_map(|file| file.lines()).map(str::trim);
        let desktop = lines().find_map(|line| {
            let value = line.strip_prefix("XKBLAYOUT=").or_else(|| {
                let words = line.strip_prefix("Option")?.trim_start();
                words.strip_prefix("\"XkbLayout\"")
            })?;
            Some(Self::list(value.trim().trim_matches('"'))).filter(|found| !found.is_empty())
        });
        let mut found = desktop
            .or_else(|| {
                let name = lines().find_map(|line| line.strip_prefix("KEYMAP="))?.trim_matches('"');
                Self::all().find(|layout| layout.is_console_map(name)).map(|layout| alloc::vec![layout])
            })
            .unwrap_or_default();
        if !found.is_empty() && !found.iter().any(|layout| layout.is_latin()) {
            found.insert(0, Self::us());
            found.truncate(MAX_LAYOUTS);
        }
        found
    }

    /// Place of the layout that is active after a start. A list of the person starts with its first
    /// layout. Nobody chose a `found` list, so it starts with its first layout that has Latin letters. A
    /// person who does not know about the list can type a file name, an address and a password then.
    pub fn first(list: &[Self], found: bool) -> usize {
        list.iter().position(|layout| !found || layout.is_latin()).unwrap_or(0)
    }

    /// `de-latin1`, `pl2` and `ruwin_alt-UTF-8` are names of console maps. `de_CH` and `fr-bepo` are
    /// other layouts.
    fn is_console_map(self, name: &str) -> bool {
        let id = if self.id() == "gb" { "uk" } else { self.id() };
        name.strip_prefix(id).is_some_and(|rest| {
            rest.is_empty()
                || rest.starts_with(|c: char| c.is_ascii_digit())
                || ["win", "-latin", "-cp", "-utf", "-UTF", "-ms", "-nodeadkeys"].iter().any(|kind| rest.starts_with(kind))
        })
    }

    /// Reads `us,de`. Unknown and repeated names fall out.
    fn list(text: &str) -> Vec<Self> {
        let mut list = Vec::new();
        for layout in text.split(',').filter_map(|id| Self::find(id.trim())) {
            if !list.contains(&layout) && list.len() < MAX_LAYOUTS {
                list.push(layout);
            }
        }
        list
    }

    /// Reads the list of the settings file. One unknown name makes it invalid, so the file keeps a
    /// list from a later version.
    pub fn parse_list(text: &str) -> Option<Vec<Self>> {
        let list = Self::list(text);
        (!list.is_empty() && list.len() == text.split(',').count()).then_some(list)
    }
}

/// Reads one character of the table: `a`, `u00a0` for a space, `+0301` for a dead key, `no` for none.
fn character(token: &str) -> Option<char> {
    let mut chars = token.chars();
    match (chars.next()?, chars.as_str()) {
        (c, "") => Some(c),
        ('u' | '+', code) => char::from_u32(u32::from_str_radix(code, 16).ok()?),
        _ => None,
    }
}

/// The number block. CranOS has no Num Lock, so the keys give their digits.
fn keypad(usage: u8) -> Option<char> {
    let index = usage.checked_sub(0x54)?;
    b"/*-+\n1234567890.".get(usize::from(index)).map(|&c| char::from(c)).filter(|&c| c != '\n')
}

fn upper(c: char) -> char {
    if c == 'ß' {
        return 'ẞ';
    }
    let mut upper = c.to_uppercase();
    match (upper.next(), upper.next()) {
        (Some(one), None) => one,
        _ => c,
    }
}

fn is_dead(c: char) -> bool {
    ('\u{300}'..='\u{36f}').contains(&c)
}

/// Line of a dead key: the character that it gives alone, then pairs of a letter and the result.
fn dead_line(mark: char) -> Option<(char, &'static str)> {
    TABLE.lines().filter_map(|line| line.strip_prefix("dead ")).find_map(|line| {
        let (code, rest) = line.split_once(' ')?;
        let (alone, pairs) = rest.split_once(' ')?;
        (u32::from_str_radix(code, 16) == Ok(u32::from(mark))).then_some((alone.chars().next()?, pairs))
    })
}

fn alone(mark: char) -> Option<char> {
    dead_line(mark).map(|(alone, _)| alone)
}

fn join(mark: char, letter: char) -> Option<char> {
    if letter == ' ' {
        return alone(mark);
    }
    dead_line(mark)?.1.split(' ').find_map(|pair| pair.strip_prefix(letter)?.chars().next())
}

/// The modifier keys, as in the first byte of a USB keyboard report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Modifiers(pub u8);

impl Modifiers {
    const SHIFT: u8 = 0x22;

    /// The left keys.
    pub fn new(shift: bool, ctrl: bool, alt: bool, meta: bool) -> Self {
        Self(u8::from(ctrl) | u8::from(shift) << 1 | u8::from(alt) << 2 | u8::from(meta) << 3)
    }

    pub fn ctrl(self) -> bool {
        self.0 & 0x11 != 0
    }

    pub fn shift(self) -> bool {
        self.0 & Self::SHIFT != 0
    }

    pub fn meta(self) -> bool {
        self.0 & 0x88 != 0
    }

    pub fn left_alt(self) -> bool {
        self.0 & 0x04 != 0
    }

    pub fn right_alt(self) -> bool {
        self.0 & 0x40 != 0
    }

    /// Alt for shortcuts: the left key, or the right one in a layout without AltGr.
    pub fn alt(self, layout: Layout) -> bool {
        self.left_alt() || self.right_alt() && !layout.alt_gr()
    }
}

/// Characters of one press.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Typed {
    /// Character of an earlier dead key that does not join the letter.
    pub before: Option<char>,
    pub key: Option<char>,
}

/// State of the keyboards of the computer.
pub struct Keyboard {
    layouts: Vec<Layout>,
    active: usize,
    caps: bool,
    caps_held: bool,
    dead: Option<char>,
    /// Character of each held key. The repeats and the release of a key belong to its press, also
    /// after a change of the layout or of Shift.
    held: [Option<char>; 256],
}

impl Default for Keyboard {
    fn default() -> Self {
        Self::new()
    }
}

impl Keyboard {
    pub const fn new() -> Self {
        Self { layouts: Vec::new(), active: 0, caps: false, caps_held: false, dead: None, held: [None; 256] }
    }

    /// Starts with a list, see [`Layout::first`].
    pub fn start(&mut self, layouts: Vec<Layout>, found: bool) {
        self.active = Layout::first(&layouts, found);
        self.layouts = layouts;
        self.dead = None;
    }

    /// Changes the list. The active layout stays when the new list has it.
    pub fn set_layouts(&mut self, layouts: Vec<Layout>) {
        let active = self.layout();
        self.active = layouts.iter().position(|&layout| layout == active).unwrap_or(0);
        self.layouts = layouts;
        self.dead = None;
    }

    pub fn layout(&self) -> Layout {
        self.layouts.get(self.active).copied().unwrap_or_else(Layout::us)
    }

    /// The list of the person. It can be empty.
    pub fn layouts(&self) -> &[Layout] {
        &self.layouts
    }

    pub fn next_layout(&mut self) {
        self.active = (self.active + 1) % self.layouts.len().max(1);
        self.dead = None;
    }

    pub fn caps_lock(&self) -> bool {
        self.caps
    }

    /// Character for a shortcut: the letter that the active layout has on the key. A layout without
    /// Latin letters takes the letter of the first Latin layout in the list, or of the US layout.
    pub fn shortcut(&self, usage: u8, shift: bool) -> Option<char> {
        let latin = self.layouts.iter().copied().find(|layout| layout.is_latin()).unwrap_or_else(Layout::us);
        let own = [self.layout(), latin].map(|layout| layout.key(usage, shift, false));
        let us = Layout::us().key(usage, shift, false);
        let first = |test: fn(&char) -> bool| own.into_iter().flatten().find(test);
        // The digits of a French keyboard need Shift, so the US layout supplies them.
        first(char::is_ascii_alphanumeric)
            .or(us.filter(char::is_ascii_digit))
            .or_else(|| first(char::is_ascii))
            .or(us)
    }

    pub fn press(&mut self, usage: u8, modifiers: Modifiers) -> Typed {
        let held = usize::from(usage);
        if usage == CAPS_LOCK {
            self.caps ^= !self.caps_held;
            self.caps_held = true;
            return Typed::default();
        }
        // A held key of a PS/2 keyboard repeats its press.
        if let Some(c) = self.held[held] {
            return Typed { before: None, key: Some(c).filter(|&c| !is_dead(c)) };
        }
        let typed = self.first_press(usage, modifiers);
        if self.held[held].is_none() {
            self.held[held] = typed.key;
        }
        typed
    }

    fn first_press(&mut self, usage: u8, modifiers: Modifiers) -> Typed {
        let (layout, shift) = (self.layout(), modifiers.shift());
        let dead = self.dead.take();
        if modifiers.ctrl() || modifiers.meta() || modifiers.alt(layout) {
            return Typed { before: None, key: self.shortcut(usage, shift) };
        }
        let Some(c) = layout.typed(usage, shift, modifiers.right_alt(), self.caps) else {
            return Typed::default();
        };
        if is_dead(c) {
            if dead == Some(c) {
                return Typed { before: None, key: alone(c) };
            }
            self.held[usize::from(usage)] = Some(c);
            self.dead = Some(c);
            return Typed { before: dead.and_then(alone), key: None };
        }
        match dead.map(|mark| (mark, join(mark, c))) {
            None => Typed { before: None, key: Some(c) },
            Some((_, Some(joined))) => Typed { before: None, key: Some(joined) },
            Some((mark, None)) => Typed { before: alone(mark), key: Some(c) },
        }
    }

    /// Character that the press of this key gave.
    pub fn release(&mut self, usage: u8) -> Option<char> {
        if usage == CAPS_LOCK {
            self.caps_held = false;
        }
        self.held[usize::from(usage)].take().filter(|&c| !is_dead(c))
    }
}

/// The key that a person holds, for the readers in CranOS.
///
/// A USB keyboard reports only the press and the release, so CranOS makes the repeats. The repeats of
/// a PS/2 keyboard count as nothing, so both keyboards have the same speed. It is the speed of
/// `wl_keyboard_send_repeat_info` in `wl_headless.c`, where the Linux programs repeat by themselves.
#[derive(Default)]
pub struct Repeat {
    held: [u32; 8],
    key: Option<u8>,
    next_ns: u64,
}

impl Repeat {
    pub const DELAY_NS: u64 = 400_000_000;
    pub const STEP_NS: u64 = 40_000_000;

    pub const fn new() -> Self {
        Self { held: [0; 8], key: None, next_ns: 0 }
    }

    /// Takes a press. Returns false when the key is down already.
    pub fn press(&mut self, usage: u8, now_ns: u64) -> bool {
        let (word, bit) = Self::place(usage);
        if self.held[word] & bit != 0 {
            return false;
        }
        self.held[word] |= bit;
        self.key = Some(usage).filter(|&usage| repeats(usage));
        self.next_ns = now_ns.saturating_add(Self::DELAY_NS);
        true
    }

    pub fn release(&mut self, usage: u8) {
        let (word, bit) = Self::place(usage);
        self.held[word] &= !bit;
        if self.key == Some(usage) {
            self.key = None;
        }
    }

    /// The held key gives no event until its next press.
    pub fn stop(&mut self) {
        self.key = None;
    }

    /// Ctrl, Alt or Super turn a letter into a shortcut and back, so their change ends the repeat.
    /// With Shift an arrow key goes on and selects.
    pub fn change_modifiers(&mut self, old: Modifiers, new: Modifiers) {
        if (old.0 ^ new.0) & !Modifiers::SHIFT != 0 {
            self.key = None;
        }
    }

    /// The key whose next repeat is due. A late reader gets one repeat and not all that it missed.
    pub fn due(&mut self, now_ns: u64) -> Option<u8> {
        let key = self.key.filter(|_| now_ns >= self.next_ns)?;
        self.next_ns = now_ns.saturating_add(Self::STEP_NS);
        Some(key)
    }

    fn place(usage: u8) -> (usize, u32) {
        (usize::from(usage / 32), 1 << (usage % 32))
    }
}

/// Keys that type, delete or move. Escape, the function keys and Print Screen do their work once.
fn repeats(usage: u8) -> bool {
    matches!(usage, 0x04..=0x28 | 0x2A..=0x38 | 0x4A..=0x52 | 0x54..=0x64)
}

/// Lights of a keyboard for the state of Caps Lock, as in the report of a USB keyboard.
pub fn usb_lights(caps_lock: bool) -> u8 {
    u8::from(caps_lock) << 1
}

/// Light of Caps Lock on a PS/2 keyboard. The keyboard answers a command byte before it takes the state,
/// so [`Self::next`] never waits. A keyboard that gives no answer gets no more bytes.
#[derive(Default)]
pub struct Ps2Light {
    shown: bool,
    step: LightStep,
    since_ns: u64,
    tries: u8,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum LightStep {
    #[default]
    Idle,
    Asked,
    Ready,
    Sent(bool),
}

impl Ps2Light {
    const COMMAND: u8 = 0xED;
    const TAKEN: u8 = 0xFA;
    const AGAIN: u8 = 0xFE;
    const WAIT_NS: u64 = 500_000_000;
    const TRIES: u8 = 3;

    pub const fn new() -> Self {
        Self { shown: false, step: LightStep::Idle, since_ns: 0, tries: 0 }
    }

    /// The next byte for the keyboard. The controller must have room for it.
    pub fn next(&mut self, caps_lock: bool, now_ns: u64) -> Option<u8> {
        let (step, byte) = match self.step {
            LightStep::Idle if self.tries < Self::TRIES && caps_lock != self.shown => (LightStep::Asked, Self::COMMAND),
            LightStep::Ready => (LightStep::Sent(caps_lock), u8::from(caps_lock) << 2),
            LightStep::Asked | LightStep::Sent(_) if now_ns >= self.since_ns.saturating_add(Self::WAIT_NS) => {
                (self.step, self.tries) = (LightStep::Idle, Self::TRIES);
                return None;
            }
            _ => return None,
        };
        (self.step, self.since_ns) = (step, now_ns);
        Some(byte)
    }

    /// Takes a byte from the keyboard. Returns false for the byte of a key.
    pub fn answer(&mut self, byte: u8) -> bool {
        self.step = match (self.step, byte) {
            (LightStep::Asked, Self::TAKEN) => LightStep::Ready,
            (LightStep::Sent(state), Self::TAKEN) => {
                (self.shown, self.tries) = (state, 0);
                LightStep::Idle
            }
            (LightStep::Asked | LightStep::Sent(_), Self::AGAIN) => {
                self.tries += 1;
                LightStep::Idle
            }
            _ => return false,
        };
        true
    }
}

/// Key for a guest that has only the US layout: its character and Shift. The guest gets an ASCII
/// character as it is, and the US character of the same key for every other letter.
pub fn us_key(usage: u8, typed: char, shift: bool) -> Option<(char, bool)> {
    let c = if typed.is_ascii() {
        typed
    } else {
        Layout::us().key(usage, if typed.is_alphabetic() { typed.is_uppercase() } else { shift }, false)?
    };
    let shifted = c.is_ascii_uppercase() || "~!@#$%^&*()_+{}|:\"<>?".contains(c);
    Some((c, if c == ' ' { shift } else { shifted }))
}

/// USB usage of a key of a PS/2 keyboard with scan code set 1. The modifier keys are 0xE0 to 0xE7.
pub fn ps2_usage(code: u8, extended: bool) -> Option<u8> {
    const PLAIN: [u8; 0x59] = [
        0, 0x29, 0x1E, 0x1F, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x2D, 0x2E, 0x2A, 0x2B, // 00
        0x14, 0x1A, 0x08, 0x15, 0x17, 0x1C, 0x18, 0x0C, 0x12, 0x13, 0x2F, 0x30, 0x28, 0xE0, 0x04, 0x16, // 10
        0x07, 0x09, 0x0A, 0x0B, 0x0D, 0x0E, 0x0F, 0x33, 0x34, 0x35, 0xE1, 0x31, 0x1D, 0x1B, 0x06, 0x19, // 20
        0x05, 0x11, 0x10, 0x36, 0x37, 0x38, 0xE5, 0x55, 0xE2, 0x2C, 0x39, 0x3A, 0x3B, 0x3C, 0x3D, 0x3E, // 30
        0x3F, 0x40, 0x41, 0x42, 0x43, 0x53, 0x47, 0x5F, 0x60, 0x61, 0x56, 0x5C, 0x5D, 0x5E, 0x57, 0x59, // 40
        0x5A, 0x5B, 0x62, 0x63, 0x46, 0, 0x64, 0x44, 0x45, // 50
    ];
    if !extended {
        return PLAIN.get(usize::from(code)).copied().filter(|&usage| usage != 0);
    }
    Some(match code {
        0x1C => 0x58,
        0x1D => 0xE4,
        0x35 => 0x54,
        0x37 => 0x46,
        0x38 => 0xE6,
        0x47 => 0x4A,
        0x48 => 0x52,
        0x49 => 0x4B,
        0x4B => 0x50,
        0x4D => 0x4F,
        0x4F => 0x4D,
        0x50 => 0x51,
        0x51 => 0x4E,
        0x52 => 0x49,
        0x53 => 0x4C,
        0x5B => 0xE3,
        0x5C => 0xE7,
        0x5D => 0x65,
        _ => return None,
    })
}
