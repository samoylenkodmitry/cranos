//! Menus of the menu bar, of tray icons and of the desktop.

use std::cell::RefCell;
use std::rc::Rc;

use cranpose::prelude::*;
use cranpose::text::AnnotatedString;

use crate::controls::{Action, CachedText, LabelAnnotated, hover};
use crate::icons::{Symbol, SymbolView};
use crate::shell::text_width;
use crate::theme::{metric, palette, radius, size, space, strong, text};

/// One line of a menu.
#[derive(Clone, PartialEq)]
pub enum MenuItem {
    Command(Command),
    /// Gray name above a block of commands.
    Title(String),
    /// Text that says why commands are gray. A long text gets more lines.
    Note(String),
    Separator,
}

#[derive(Clone, PartialEq)]
pub struct Command {
    tag: String,
    symbol: Option<Symbol>,
    label: String,
    hint: String,
    checked: bool,
    enabled: bool,
    run: Action,
}

impl Command {
    pub fn new(label: impl Into<String>, run: impl Fn() + 'static) -> Self {
        Self {
            tag: String::new(),
            symbol: None,
            label: label.into(),
            hint: String::new(),
            checked: false,
            enabled: true,
            run: Action::new(run),
        }
    }

    /// Name of the row for tests.
    pub fn tag(mut self, tag: impl Into<String>) -> Self {
        self.tag = tag.into();
        self
    }

    pub fn symbol(mut self, symbol: Symbol) -> Self {
        self.symbol = Some(symbol);
        self
    }

    /// Short text at the right: a shortcut or a state.
    pub fn hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = hint.into();
        self
    }

    pub fn checked(mut self, checked: bool) -> Self {
        self.checked = checked;
        self
    }

    pub fn enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }
}

impl From<Command> for MenuItem {
    fn from(command: Command) -> Self {
        Self::Command(command)
    }
}

const SEPARATOR_H: f32 = 11.0;
const PAD: f32 = 5.0;
// Side of the check mark or the symbol.
const MARK: f32 = 14.0;
// A menu does not grow wider than this for a note.
const NOTE_W: f32 = 260.0;
const NOTE_LINE_H: f32 = 16.0;

std::thread_local! {
    static NOTE_SCRATCH: RefCell<String> = const { RefCell::new(String::new()) };
}

fn is_single_line_normalized(note: &str) -> bool {
    if note.is_empty() {
        return false;
    }
    let bytes = note.as_bytes();
    if note.is_ascii() {
        let mut prev_space = true;
        for &b in bytes {
            if b == b' ' {
                if prev_space {
                    return false;
                }
                prev_space = true;
            } else if b.is_ascii_whitespace() {
                return false;
            } else {
                prev_space = false;
            }
        }
        return !prev_space;
    }
    let mut prev_space = true;
    for ch in note.chars() {
        if ch == ' ' {
            if prev_space {
                return false;
            }
            prev_space = true;
        } else if ch.is_whitespace() {
            return false;
        } else {
            prev_space = false;
        }
    }
    !prev_space
}

/// Wraps `note` into `out` within `room` using `width`, reusing inner `String` capacities
/// with zero steady-state heap allocations.
pub fn split_lines_into(note: &str, room: f32, width: impl Fn(&str) -> f32, out: &mut Vec<String>) {
    if is_single_line_normalized(note) && width(note) <= room {
        if let Some(first) = out.get_mut(0) {
            first.clear();
            first.push_str(note);
        } else {
            out.push(String::from(note));
        }
        out.truncate(1);
        return;
    }
    let mut count = 0usize;
    for word in note.split_whitespace() {
        if count > 0 {
            let line = &mut out[count - 1];
            let prev_len = line.len();
            line.push(' ');
            line.push_str(word);
            if width(line) <= room {
                continue;
            }
            line.truncate(prev_len);
        }
        if let Some(slot) = out.get_mut(count) {
            slot.clear();
            slot.push_str(word);
        } else {
            let mut s = String::with_capacity(word.len().max(48));
            s.push_str(word);
            out.push(s);
        }
        count += 1;
    }
    out.truncate(count);
}

/// Counts wrapped lines for `note` within `room` using reusable `scratch` with zero `Vec` allocations.
pub fn split_lines_count(
    note: &str,
    room: f32,
    width: impl Fn(&str) -> f32,
    scratch: &mut String,
) -> usize {
    if is_single_line_normalized(note) && width(note) <= room {
        return 1;
    }
    scratch.clear();
    let mut count = 0usize;
    for word in note.split_whitespace() {
        if count > 0 {
            scratch.push(' ');
            scratch.push_str(word);
            if width(scratch) <= room {
                continue;
            }
        }
        scratch.clear();
        scratch.push_str(word);
        count += 1;
    }
    count
}

#[cfg(test)]
fn split_lines(note: &str, room: f32, width: impl Fn(&str) -> f32) -> Vec<String> {
    let mut out = Vec::new();
    split_lines_into(note, room, width, &mut out);
    out
}

impl MenuItem {
    #[cfg(test)]
    fn marked(&self) -> bool {
        matches!(self, Self::Command(c) if c.checked || c.symbol.is_some())
    }
}

fn scan_menu_layout(items: &[MenuItem]) -> (f32, f32, bool, bool) {
    const MAX_WIDEST: f32 = 380.0 - (2.0 * (PAD + space::S) + space::S);
    let mut has_note = false;
    let mut marked = false;
    let mut widest = 0.0f32;
    let mut base_height = 2.0 * PAD;
    for item in items {
        match item {
            MenuItem::Command(c) => {
                if c.checked || c.symbol.is_some() {
                    marked = true;
                }
                if widest < MAX_WIDEST {
                    let hint = if c.hint.is_empty() {
                        0.0
                    } else {
                        text_width(&c.hint, size::CAPTION) + space::XL
                    };
                    widest = widest.max(text_width(&c.label, size::BODY) + hint);
                }
                base_height += metric::CONTROL_H;
            }
            MenuItem::Title(label) => {
                if widest < MAX_WIDEST {
                    widest = widest.max(text_width(label, size::BODY));
                }
                base_height += metric::CONTROL_H;
            }
            MenuItem::Note(note) => {
                has_note = true;
                if widest < NOTE_W {
                    widest = widest.max(text_width(note, size::SMALL).min(NOTE_W));
                }
            }
            MenuItem::Separator => {
                base_height += SEPARATOR_H;
            }
        }
    }
    let gutter = if marked { MARK + space::S } else { 0.0 };
    let width =
        libm::ceilf(widest + gutter + 2.0 * (PAD + space::S) + space::S).clamp(180.0, 380.0);
    (width, base_height, has_note, marked)
}

fn note_height_sum(items: &[MenuItem], menu: f32, scratch: &mut String) -> f32 {
    let room = menu - 2.0 * (PAD + space::S);
    let mut extra = 0.0f32;
    for item in items {
        if let MenuItem::Note(note) = item {
            let count =
                split_lines_count(note, room, |line| text_width(line, size::SMALL), scratch);
            extra += count as f32 * NOTE_LINE_H + 2.0 * space::XS;
        }
    }
    extra
}

/// Width and height `(width, height)` of `items`, computing menu width and base height in one pass.
pub fn menu_bounds(items: &[MenuItem]) -> (f32, f32) {
    let (width, base_height, has_note, _) = scan_menu_layout(items);
    if !has_note {
        return (width, base_height);
    }
    let extra = NOTE_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            note_height_sum(items, width, &mut scratch)
        } else {
            let mut scratch = String::with_capacity(64);
            note_height_sum(items, width, &mut scratch)
        }
    });
    (width, base_height + extra)
}

/// Height of a menu with these lines. The window of a menu needs it before the layout.
pub fn menu_height(items: &[MenuItem]) -> f32 {
    let mut height = 2.0 * PAD;
    for item in items {
        match item {
            MenuItem::Command(_) | MenuItem::Title(_) => height += metric::CONTROL_H,
            MenuItem::Separator => height += SEPARATOR_H,
            MenuItem::Note(_) => return menu_bounds(items).1,
        }
    }
    height
}

/// Width that shows each label and its hint in full, within limits.
pub fn menu_width(items: &[MenuItem]) -> f32 {
    scan_menu_layout(items).0
}

/// Lines of a menu. The caller gives the panel. A list that is too long for its window scrolls.
#[composable]
pub fn Menu(items: Vec<MenuItem>) {
    let scroll = remember(|| ScrollState::new(0.0)).with(|s| *s);
    // Check marks and symbols stand in one column, so all labels start at one line.
    let mut gutter = false;
    let mut has_note = false;
    for item in &items {
        match item {
            MenuItem::Command(c) if c.checked || c.symbol.is_some() => gutter = true,
            MenuItem::Note(_) => has_note = true,
            _ => {}
        }
        if gutter && has_note {
            break;
        }
    }
    let width = if has_note { menu_width(&items) } else { 0.0 };
    let items: Rc<[MenuItem]> = Rc::from(items);
    Column(
        Modifier::empty()
            .fill_max_size()
            .padding(PAD)
            .vertical_scroll(scroll, false),
        ColumnSpec::default(),
        move || {
            for index in 0..items.len() {
                match &items[index] {
                    // A menu can open in the place of another one. Its rows must not take over the pointer mark.
                    MenuItem::Command(command) => {
                        let rows = Rc::clone(&items);
                        cranpose::key((index, command.tag.as_str()), move || {
                            MenuRow(Rc::clone(&rows), index, gutter);
                        });
                    }
                    MenuItem::Title(_) => MenuTitle(Rc::clone(&items), index),
                    MenuItem::Note(_) => MenuNote(Rc::clone(&items), index, width),
                    MenuItem::Separator => MenuSeparator(),
                }
            }
        },
    );
}

// One command of a menu. The row under the pointer has the accent color.
#[composable]
fn MenuRow(items: Rc<[MenuItem]>, index: usize, gutter: bool) {
    let MenuItem::Command(command) = &items[index] else {
        return;
    };
    let p = palette();
    let over = cranpose::rememberMutableStateOf(|| false);
    let enabled = command.enabled;
    let hot = enabled && over.get();
    let ink = match (enabled, hot) {
        (false, _) => p.label_tertiary,
        (true, true) => p.on_accent,
        (true, false) => p.label,
    };
    let hint_ink = if hot { p.on_accent } else { p.label_secondary };
    let text_cache = remember(|| RefCell::new((CachedText::new(), CachedText::new())));
    let (label_text, hint_text) = text_cache.with(|cell| {
        let mut slot = cell.borrow_mut();
        (
            slot.0.update_str(&command.label),
            slot.1.update_str(&command.hint),
        )
    });
    let run = command.run.clone();
    let place = if command.tag.is_empty() {
        Modifier::empty()
    } else {
        Modifier::empty().test_tag(command.tag.as_str())
    };
    Row(
        place
            .fill_max_width()
            .height(metric::CONTROL_H)
            .background(if hot { p.accent } else { Color::TRANSPARENT })
            .rounded_corners(radius::CONTROL)
            .pointer_input((), move |scope| hover(scope, move |on| over.set(on)))
            .clickable_with_indication(Indication::NONE, move |_| {
                if enabled {
                    run.run();
                }
            })
            .semantics(move |c| c.enabled = enabled)
            .padding_symmetric(space::S, 0.0),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let MenuItem::Command(command) = &items[index] else {
                return;
            };
            if gutter {
                let mark = if command.checked {
                    Some(Symbol::Check)
                } else {
                    command.symbol
                };
                if let Some(symbol) = mark {
                    SymbolView(symbol, MARK, ink);
                } else {
                    Box(
                        Modifier::empty().size_points(MARK, 1.0),
                        BoxSpec::default(),
                        || {},
                    );
                }
            }
            LabelAnnotated(
                label_text.clone(),
                text(ink, size::BODY),
                Modifier::empty().weight(1.0),
            );
            if !hint_text.text().is_empty() {
                Text(
                    hint_text.clone(),
                    Modifier::empty(),
                    text(hint_ink, size::CAPTION),
                );
            }
        },
    );
}

#[composable]
fn MenuTitle(items: Rc<[MenuItem]>, index: usize) {
    let title_cache = remember(|| RefCell::new(CachedText::new()));
    let title_text = title_cache.with(|cell| {
        if let MenuItem::Title(label) = &items[index] {
            cell.borrow_mut().update_str(label)
        } else {
            AnnotatedString::default()
        }
    });
    Row(
        Modifier::empty()
            .fill_max_width()
            .height(metric::CONTROL_H)
            .padding_symmetric(space::S, 0.0),
        RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            if !title_text.text().is_empty() {
                LabelAnnotated(
                    title_text.clone(),
                    strong(palette().label_secondary, size::SMALL),
                    Modifier::empty(),
                );
            }
        },
    );
}

struct NoteCache {
    note: String,
    width_bits: u32,
    scratch_lines: Vec<String>,
    lines: Rc<Vec<AnnotatedString>>,
}

#[composable]
fn MenuNote(items: Rc<[MenuItem]>, index: usize, menu_width: f32) {
    let MenuItem::Note(note) = &items[index] else {
        return;
    };
    let cache = remember(|| {
        RefCell::new(NoteCache {
            note: String::new(),
            width_bits: u32::MAX,
            scratch_lines: Vec::new(),
            lines: Rc::new(Vec::new()),
        })
    });
    let lines = cache.with(|cell| {
        let entry = &mut *cell.borrow_mut();
        let width_bits = menu_width.to_bits();
        if entry.width_bits != width_bits || entry.note != *note {
            entry.note.clear();
            entry.note.push_str(note);
            entry.width_bits = width_bits;
            split_lines_into(
                note,
                menu_width - 2.0 * (PAD + space::S),
                |line| text_width(line, size::SMALL),
                &mut entry.scratch_lines,
            );
            let mut built = Vec::with_capacity(entry.scratch_lines.len());
            for line in &entry.scratch_lines {
                built.push(AnnotatedString::from(line.as_str()));
            }
            entry.lines = Rc::new(built);
        }
        Rc::clone(&entry.lines)
    });
    Column(
        Modifier::empty()
            .fill_max_width()
            .padding_symmetric(space::S, space::XS),
        ColumnSpec::default(),
        move || {
            let style = text(palette().label_secondary, size::SMALL);
            for line in lines.iter() {
                LabelAnnotated(
                    line.clone(),
                    style.clone(),
                    Modifier::empty().height(NOTE_LINE_H),
                );
            }
        },
    );
}

// Space and line between two blocks of a menu.
#[composable]
fn MenuSeparator() {
    Box(
        Modifier::empty()
            .fill_max_width()
            .height(SEPARATOR_H)
            .draw_behind(|scope| {
                let w = scope.size().width;
                let line = Rect {
                    x: space::S,
                    y: 5.0,
                    width: (w - 2.0 * space::S).max(0.0),
                    height: 1.0,
                };
                scope.draw_rect_at(line, Brush::solid(palette().separator));
            }),
        BoxSpec::default(),
        || {},
    );
}

#[cfg(test)]
#[path = "tests/menu_tests.rs"]
mod tests;
