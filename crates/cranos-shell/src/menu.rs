//! Menus of the menu bar, of tray icons and of the desktop.

use cranpose::prelude::*;

use crate::controls::{Action, Label, hover};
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

// Splits a note into the lines of a menu with this width.
fn note_lines(note: &str, menu: f32) -> Vec<String> {
    let mut out = Vec::new();
    split_lines_into(note, menu - 2.0 * (PAD + space::S), |line| text_width(line, size::SMALL), &mut out);
    out
}

/// Wraps `note` into `out` within `room` using `width`, avoiding per-word temporary allocations.
pub fn split_lines_into(note: &str, room: f32, width: impl Fn(&str) -> f32, out: &mut Vec<String>) {
    out.clear();
    for word in note.split_whitespace() {
        if let Some(line) = out.last_mut() {
            let prev_len = line.len();
            line.push(' ');
            line.push_str(word);
            if width(line) <= room {
                continue;
            }
            line.truncate(prev_len);
        }
        out.push(String::from(word));
    }
}

/// Counts wrapped lines for `note` within `room` using reusable `scratch` with zero `Vec` allocations.
pub fn split_lines_count(note: &str, room: f32, width: impl Fn(&str) -> f32, scratch: &mut String) -> usize {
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
    fn height(&self, menu: f32, scratch: &mut String) -> f32 {
        match self {
            Self::Command(_) | Self::Title(_) => metric::CONTROL_H,
            Self::Note(note) => {
                let count = split_lines_count(note, menu - 2.0 * (PAD + space::S), |line| text_width(line, size::SMALL), scratch);
                count as f32 * NOTE_LINE_H + 2.0 * space::XS
            }
            Self::Separator => SEPARATOR_H,
        }
    }

    fn marked(&self) -> bool {
        matches!(self, Self::Command(c) if c.checked || c.symbol.is_some())
    }
}

/// Height of a menu with these lines. The window of a menu needs it before the layout.
pub fn menu_height(items: &[MenuItem]) -> f32 {
    let width = if items.iter().any(|item| matches!(item, MenuItem::Note(_))) { menu_width(items) } else { 0.0 };
    let mut scratch = String::new();
    items.iter().map(|item| item.height(width, &mut scratch)).sum::<f32>() + 2.0 * PAD
}

/// Width that shows each label and its hint in full, within limits.
pub fn menu_width(items: &[MenuItem]) -> f32 {
    let widest = items.iter().fold(0.0f32, |w, item| match item {
        MenuItem::Command(c) => {
            let hint = if c.hint.is_empty() { 0.0 } else { text_width(&c.hint, size::CAPTION) + space::XL };
            w.max(text_width(&c.label, size::BODY) + hint)
        }
        MenuItem::Title(label) => w.max(text_width(label, size::BODY)),
        MenuItem::Note(note) => w.max(text_width(note, size::SMALL).min(NOTE_W)),
        MenuItem::Separator => w,
    });
    let gutter = if items.iter().any(MenuItem::marked) { MARK + space::S } else { 0.0 };
    libm::ceilf(widest + gutter + 2.0 * (PAD + space::S) + space::S).clamp(180.0, 380.0)
}

/// Lines of a menu. The caller gives the panel. A list that is too long for its window scrolls.
#[composable]
pub fn Menu(items: Vec<MenuItem>) {
    let scroll = remember(|| ScrollState::new(0.0)).with(|s| *s);
    // Check marks and symbols stand in one column, so all labels start at one line.
    let gutter = items.iter().any(MenuItem::marked);
    let width = if items.iter().any(|item| matches!(item, MenuItem::Note(_))) { menu_width(&items) } else { 0.0 };
    Column(
        Modifier::empty().fill_max_size().padding(PAD).vertical_scroll(scroll, false),
        ColumnSpec::default(),
        move || {
            for item in &items {
                match item {
                    MenuItem::Command(command) => MenuRow(command.clone(), gutter),
                    MenuItem::Title(label) => MenuTitle(label.clone()),
                    MenuItem::Note(note) => MenuNote(note_lines(note, width)),
                    MenuItem::Separator => MenuSeparator(),
                }
            }
        },
    );
}

// One command of a menu. The row under the pointer has the accent color.
#[composable]
fn MenuRow(command: Command, gutter: bool) {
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
    let run = command.run.clone();
    let place = if command.tag.is_empty() {
        Modifier::empty()
    } else {
        Modifier::empty().test_tag(command.tag.clone())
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
            if gutter {
                let mark = if command.checked { Some(Symbol::Check) } else { command.symbol };
                if let Some(symbol) = mark {
                    SymbolView(symbol, MARK, ink);
                } else {
                    Box(Modifier::empty().size_points(MARK, 1.0), BoxSpec::default(), || {});
                }
            }
            Label(command.label.clone(), text(ink, size::BODY), Modifier::empty().weight(1.0));
            if !command.hint.is_empty() {
                Text(command.hint.clone(), Modifier::empty(), text(hint_ink, size::CAPTION));
            }
        },
    );
}

#[composable]
fn MenuTitle(label: String) {
    Row(
        Modifier::empty().fill_max_width().height(metric::CONTROL_H).padding_symmetric(space::S, 0.0),
        RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
        move || Label(label.clone(), strong(palette().label_secondary, size::SMALL), Modifier::empty()),
    );
}

#[composable]
fn MenuNote(lines: Vec<String>) {
    Column(
        Modifier::empty().fill_max_width().padding_symmetric(space::S, space::XS),
        ColumnSpec::default(),
        move || {
            for line in &lines {
                Label(line.clone(), text(palette().label_secondary, size::SMALL), Modifier::empty().height(NOTE_LINE_H));
            }
        },
    );
}

// Space and line between two blocks of a menu.
#[composable]
fn MenuSeparator() {
    Box(
        Modifier::empty().fill_max_width().height(SEPARATOR_H).draw_behind(|scope| {
            let w = scope.size().width;
            let line = Rect { x: space::S, y: 5.0, width: (w - 2.0 * space::S).max(0.0), height: 1.0 };
            scope.draw_rect_at(line, Brush::solid(palette().separator));
        }),
        BoxSpec::default(),
        || {},
    );
}

#[cfg(test)]
#[path = "tests/menu_tests.rs"]
mod tests;
