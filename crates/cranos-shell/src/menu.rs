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
/// Side of the check mark or the symbol.
const MARK: f32 = 14.0;

impl MenuItem {
    const fn height(&self) -> f32 {
        match self {
            Self::Command(_) | Self::Title(_) => metric::CONTROL_H,
            Self::Separator => SEPARATOR_H,
        }
    }

    fn marked(&self) -> bool {
        matches!(self, Self::Command(c) if c.checked || c.symbol.is_some())
    }
}

/// Height of a menu with these lines. The window of a menu needs it before the layout.
pub fn menu_height(items: &[MenuItem]) -> f32 {
    items.iter().map(MenuItem::height).sum::<f32>() + 2.0 * PAD
}

/// Width that shows each label and its hint in full, within limits.
pub fn menu_width(items: &[MenuItem]) -> f32 {
    let widest = items.iter().fold(0.0f32, |w, item| match item {
        MenuItem::Command(c) => {
            let hint = if c.hint.is_empty() { 0.0 } else { text_width(&c.hint, size::CAPTION) + space::XL };
            w.max(text_width(&c.label, size::BODY) + hint)
        }
        MenuItem::Title(label) => w.max(text_width(label, size::BODY)),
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
    Column(
        Modifier::empty().fill_max_size().padding(PAD).vertical_scroll(scroll, false),
        ColumnSpec::default(),
        move || {
            for item in &items {
                match item {
                    MenuItem::Command(command) => MenuRow(command.clone(), gutter),
                    MenuItem::Title(label) => MenuTitle(label.clone()),
                    MenuItem::Separator => MenuSeparator(),
                }
            }
        },
    );
}

/// One command of a menu. The row under the pointer has the accent color.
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

/// Space and line between two blocks of a menu.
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
mod tests {
    use super::*;

    #[test]
    fn the_height_counts_every_line() {
        let items = [
            MenuItem::Title("Windows".into()),
            Command::new("Minimize", || {}).into(),
            MenuItem::Separator,
            Command::new("Zoom", || {}).checked(true).into(),
        ];
        assert_eq!(menu_height(&items), 3.0 * metric::CONTROL_H + SEPARATOR_H + 2.0 * PAD);
        assert!(!items[1].marked() && items[3].marked());
    }
}
