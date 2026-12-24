//! Search panel with the applications of the desktop.
//!
//! Without a query the panel shows a grid of icons in sections. With a query it shows a list
//! with the best match first. The kernel keeps the query and the selected place.

use std::ops::Range;
use std::rc::Rc;

use cranos_runtime::text_edit::TextEdit;
use cranpose::prelude::*;
use cranpose::text::TextAlign;

use crate::controls::{Action, FieldText, Label, hover};
use crate::icons::{AppIcon, AppIconView, Symbol, SymbolView};
use crate::text_mouse::OnEdit;
use crate::theme::{palette, radius, size, space, strong, text};

pub const COLUMNS: usize = 6;
const TILE_W: f32 = 108.0;
/// Room for the icon and two lines of the name.
const TILE_H: f32 = 110.0;
const RESULT_H: f32 = 44.0;
const SECTION_H: f32 = 30.0;
const SEARCH_H: f32 = 56.0;
const PAD: f32 = space::M;
/// Width of the panel.
pub const WIDTH: f32 = COLUMNS as f32 * TILE_W + 2.0 * PAD;

/// One application, page or command that the launcher finds.
#[derive(Clone, PartialEq)]
pub struct LaunchItem {
    pub tag: String,
    pub name: String,
    /// Short second line, as in `Linux app`.
    pub detail: String,
    pub icon: AppIcon,
    pub running: bool,
    /// Part of the grid. An item without a section shows up in a search only.
    pub section: Option<&'static str>,
    /// Other words that find the item.
    pub words: &'static str,
    pub open: Action,
}

/// How well `query` matches. A higher value is a better match.
fn score(query: &str, name: &str, words: &str) -> Option<u32> {
    let (query, name, words) = (query.trim().to_lowercase(), name.to_lowercase(), words.to_lowercase());
    if query.is_empty() {
        return None;
    }
    let starts = |text: &str| {
        text.split(|c: char| !c.is_alphanumeric()).any(|word| !word.is_empty() && word.starts_with(&query))
    };
    // A shorter name is the closer match for one query.
    let short = 100u32.saturating_sub(name.chars().count() as u32);
    if name.starts_with(&query) {
        return Some(500 + short);
    }
    if starts(&name) {
        return Some(400 + short);
    }
    if starts(&words) {
        return Some(300 + short);
    }
    if name.contains(&query) {
        return Some(200 + short);
    }
    // The letters in order, as `sset` for System Settings.
    let mut rest = name.chars();
    (query.chars().count() > 1 && query.chars().all(|q| rest.any(|c| c == q))).then_some(short)
}

/// Items that match `query`, the best first. Equal matches keep their order.
pub fn search(items: &[LaunchItem], query: &str) -> Vec<LaunchItem> {
    let mut found: Vec<(u32, &LaunchItem)> =
        items.iter().filter_map(|item| Some((score(query, &item.name, item.words)?, item))).collect();
    found.sort_by_key(|(value, _)| core::cmp::Reverse(*value));
    found.into_iter().map(|(_, item)| item.clone()).collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Left,
    Right,
    Up,
    Down,
}

#[derive(Clone, Debug, PartialEq)]
enum Line {
    Section(&'static str),
    Tiles(Range<usize>),
    Result(usize),
}

impl Line {
    fn height(&self) -> f32 {
        match self {
            Self::Section(_) => SECTION_H,
            Self::Tiles(_) => TILE_H,
            Self::Result(_) => RESULT_H,
        }
    }

    fn items(&self) -> Range<usize> {
        match self {
            Self::Section(_) => 0..0,
            Self::Tiles(range) => range.clone(),
            Self::Result(index) => *index..index + 1,
        }
    }
}

/// Places of the items in the panel.
#[derive(Clone, Debug, PartialEq)]
pub struct Board {
    lines: Vec<Line>,
}

impl Board {
    /// Rows of icons. Items of one section stand next to each other in `items`.
    pub fn grid(items: &[LaunchItem]) -> Self {
        let mut lines = Vec::new();
        let mut from = 0;
        while from < items.len() {
            let section = items[from].section;
            let to = from + items[from..].iter().take_while(|item| item.section == section).count();
            lines.push(Line::Section(section.unwrap_or_default()));
            for start in (from..to).step_by(COLUMNS) {
                lines.push(Line::Tiles(start..to.min(start + COLUMNS)));
            }
            from = to;
        }
        Self { lines }
    }

    /// One row for each result.
    pub fn list(count: usize) -> Self {
        Self { lines: (0..count).map(Line::Result).collect() }
    }

    /// Height of the whole panel. A panel that is too high for its window scrolls.
    pub fn height(&self) -> f32 {
        let lines: f32 = self.lines.iter().map(Line::height).sum();
        SEARCH_H + if lines > 0.0 { lines + 2.0 * space::S } else { 0.0 }
    }

    /// Top and bottom of the line with an item, from the top of the lines.
    fn reach(&self, index: usize) -> Option<(f32, f32)> {
        let mut top = 0.0;
        for line in &self.lines {
            if line.items().contains(&index) {
                return Some((top, top + line.height()));
            }
            top += line.height();
        }
        None
    }

    /// Item that an arrow key selects. The first key selects the first item.
    pub fn step(&self, from: Option<usize>, step: Step) -> Option<usize> {
        let rows: Vec<Range<usize>> =
            self.lines.iter().map(Line::items).filter(|items| !items.is_empty()).collect();
        let last = rows.last()?.end - 1;
        let Some(at) = from else {
            return Some(0);
        };
        let row = rows.iter().position(|items| items.contains(&at))?;
        let column = at - rows[row].start;
        let in_row = |items: &Range<usize>| (items.start + column).min(items.end - 1);
        Some(match step {
            Step::Left => at.saturating_sub(1),
            Step::Right => (at + 1).min(last),
            Step::Up => row.checked_sub(1).map_or(at, |up| in_row(&rows[up])),
            Step::Down => rows.get(row + 1).map_or(at, in_row),
        })
    }
}

/// Receives the item under the pointer and the pointer position after a press of the
/// secondary button.
#[derive(Clone)]
pub struct MenuSink(Rc<dyn Fn(usize, Point)>);

impl MenuSink {
    pub fn new(run: impl Fn(usize, Point) + 'static) -> Self {
        Self(Rc::new(run))
    }
}

impl PartialEq for MenuSink {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

/// Everything that the panel shows.
#[derive(Clone, PartialEq)]
pub struct Launcher {
    pub query: String,
    pub edit: TextEdit,
    pub items: Vec<LaunchItem>,
    pub board: Board,
    pub selected: Option<usize>,
    /// Keys that open the panel, as in `Alt+Space`.
    pub keys: String,
    /// Height of the window.
    pub height: f32,
    pub on_menu: MenuSink,
    pub on_edit: OnEdit,
}

#[composable]
pub fn LauncherPanel(state: Launcher) {
    let Launcher { query, edit, items, board, selected, keys, height, on_menu, on_edit } = state;
    let scroll = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let seen = remember(|| std::cell::Cell::new(None::<usize>));
    seen.with(|seen| {
        if seen.replace(selected) == selected {
            return;
        }
        let Some((top, bottom)) = selected.and_then(|index| board.reach(index)) else {
            scroll.scroll_to(0.0);
            return;
        };
        let (now, view) = (scroll.value_non_reactive(), height - SEARCH_H - 2.0 * space::S);
        if top < now {
            scroll.scroll_to(if top <= SECTION_H { 0.0 } else { top });
        } else if bottom > now + view {
            scroll.scroll_to(bottom - view);
        }
    });
    Column(Modifier::empty().fill_max_size(), ColumnSpec::default(), move || {
        SearchField(query.clone(), edit, keys.clone(), on_edit.clone());
        let (items, lines, on_menu) = (items.clone(), board.lines.clone(), on_menu.clone());
        if lines.is_empty() {
            return;
        }
        Column(
            Modifier::empty()
                .fill_max_width()
                .weight(1.0)
                .draw_behind(|scope| {
                    let line = Rect { x: 0.0, y: 0.0, width: scope.size().width, height: 1.0 };
                    scope.draw_rect_at(line, Brush::solid(palette().separator));
                })
                .padding_symmetric(PAD, space::S),
            ColumnSpec::default(),
            move || {
                let (items, lines, on_menu) = (items.clone(), lines.clone(), on_menu.clone());
                Column(
                    Modifier::empty().fill_max_size().vertical_scroll(scroll, false),
                    ColumnSpec::default(),
                    move || {
                        for line in &lines {
                            match line {
                                Line::Section(name) => Section(name),
                                Line::Tiles(range) => {
                                    TileRow(items[range.clone()].to_vec(), range.start, selected, on_menu.clone());
                                }
                                Line::Result(index) => {
                                    let on = selected == Some(*index);
                                    ResultRow(items[*index].clone(), *index, on, on_menu.clone());
                                }
                            }
                        }
                    },
                );
            },
        );
    });
}

/// The typed text with its cursor. The keyboard belongs to the panel while it is open,
/// so the field needs no focus and no blinking caret.
#[composable]
fn SearchField(query: String, edit: TextEdit, keys: String, on_edit: OnEdit) {
    let p = palette();
    Row(
        Modifier::empty()
            .test_tag("launcher:search")
            .fill_max_width()
            .height(SEARCH_H)
            .padding_symmetric(space::L, 0.0),
        RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            SymbolView(Symbol::Search, 22.0, p.label_secondary);
            Box(Modifier::empty().size_points(space::M, 1.0), BoxSpec::default(), || {});
            if query.is_empty() {
                Box(
                    Modifier::empty().size_points(2.0, 24.0).background(palette().accent).rounded_corners(1.0),
                    BoxSpec::default(),
                    || {},
                );
                Box(Modifier::empty().size_points(3.0, 1.0), BoxSpec::default(), || {});
                let hint = text(p.label_tertiary, size::TITLE);
                Label("Search".into(), hint, Modifier::empty().weight(1.0));
                Text(keys.clone(), Modifier::empty(), text(p.label_tertiary, size::CAPTION));
            } else {
                let place = Modifier::empty().weight(1.0);
                FieldText(query.clone(), String::new(), Some(edit), size::TITLE, on_edit.clone(), place);
            }
        },
    );
}

#[composable]
fn Section(name: &'static str) {
    Row(
        Modifier::empty().fill_max_width().height(SECTION_H).padding_symmetric(space::S, 0.0),
        RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
        move || Label(name.into(), strong(palette().label_secondary, size::CAPTION), Modifier::empty()),
    );
}

#[composable]
fn TileRow(items: Vec<LaunchItem>, first: usize, selected: Option<usize>, on_menu: MenuSink) {
    Row(Modifier::empty().height(TILE_H), RowSpec::default(), move || {
        for (at, item) in items.iter().enumerate() {
            Tile(item.clone(), first + at, selected == Some(first + at), on_menu.clone());
        }
    });
}

/// Adds the click, the hover state and the menu to the place of an item.
fn pressable(item: &LaunchItem, index: usize, over: MutableState<bool>, on_menu: MenuSink) -> Modifier {
    let open = item.open.clone();
    Modifier::empty()
        .test_tag(item.tag.clone())
        .content_description(item.name.clone())
        .pointer_input((), move |scope| hover(scope, move |on| over.set(on)))
        .pointer_input(index as u64, move |scope| {
            let on_menu = on_menu.clone();
            async move {
                scope
                    .await_pointer_event_scope(|events| async move {
                        loop {
                            let event = events.await_pointer_event().await;
                            if event.kind == PointerEventKind::ButtonDown(PointerButton::Secondary) {
                                event.consume();
                                (on_menu.0)(index, event.global_position);
                            }
                        }
                    })
                    .await;
            }
        })
        .clickable_with_indication(Indication::NONE, move |_| open.run())
}

/// Icon with a name under it.
#[composable]
fn Tile(item: LaunchItem, index: usize, selected: bool, on_menu: MenuSink) {
    let p = palette();
    let over = cranpose::rememberMutableStateOf(|| false);
    let fill = match (selected, over.get()) {
        (true, _) => p.control_pressed,
        (false, true) => p.control_hover,
        (false, false) => Color::TRANSPARENT,
    };
    Column(
        pressable(&item, index, over, on_menu)
            .size_points(TILE_W, TILE_H)
            .background(fill)
            .rounded_corners(radius::PANEL)
            .padding_symmetric(space::XS, space::S),
        ColumnSpec::default()
            .horizontal_alignment(HorizontalAlignment::CenterHorizontally)
            .vertical_arrangement(LinearArrangement::spaced_by(5.0)),
        move || {
            AppIconView(item.icon.clone(), 58.0, String::new());
            let (name, running) = (item.name.clone(), item.running);
            Row(
                Modifier::empty(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::spaced_by(5.0))
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    if running {
                        RunningDot();
                    }
                    let mut style = text(p.label, size::CAPTION);
                    style.paragraph_style.text_align = TextAlign::Center;
                    BasicText(name.clone(), Modifier::empty(), style, TextOverflow::Ellipsis, true, 2, 1);
                },
            );
        },
    );
}

#[composable]
fn RunningDot() {
    Box(
        Modifier::empty().size_points(5.0, 5.0).background(palette().green).rounded_corners(2.5),
        BoxSpec::default(),
        || {},
    );
}

/// Match of a search: icon, name and kind.
#[composable]
fn ResultRow(item: LaunchItem, index: usize, selected: bool, on_menu: MenuSink) {
    let p = palette();
    let over = cranpose::rememberMutableStateOf(|| false);
    let fill = match (selected, over.get()) {
        (true, _) => p.accent,
        (false, true) => p.control_hover,
        (false, false) => Color::TRANSPARENT,
    };
    let (ink, soft) = if selected { (p.on_accent, p.on_accent) } else { (p.label, p.label_secondary) };
    Row(
        pressable(&item, index, over, on_menu)
            .fill_max_width()
            .height(RESULT_H)
            .background(fill)
            .rounded_corners(radius::ROW)
            .padding_symmetric(space::S, 0.0),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::M))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            AppIconView(item.icon.clone(), 32.0, String::new());
            Label(item.name.clone(), text(ink, size::HEADING), Modifier::empty().weight(1.0));
            if item.running {
                RunningDot();
            }
            Text(item.detail.clone(), Modifier::empty(), text(soft, size::CAPTION));
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(name: &str, section: Option<&'static str>, words: &'static str) -> LaunchItem {
        LaunchItem {
            tag: String::new(),
            name: name.into(),
            detail: String::new(),
            icon: AppIcon::Program,
            running: false,
            section,
            words,
            open: Action::new(|| {}),
        }
    }

    fn names(found: &[LaunchItem]) -> Vec<&str> {
        found.iter().map(|item| item.name.as_str()).collect()
    }

    #[test]
    fn the_start_of_a_name_wins() {
        let items = [
            item("System Settings", None, "preferences"),
            item("Files", None, "folder disk"),
            item("Profiles", None, ""),
            item("Web Search", None, "browser internet"),
            item("Settings", None, ""),
        ];
        assert_eq!(names(&search(&items, "set")), ["Settings", "System Settings"]);
        assert_eq!(names(&search(&items, " FILES ")), ["Files", "Profiles"]);
        assert_eq!(names(&search(&items, "brow")), ["Web Search"]);
        assert_eq!(names(&search(&items, "sset")), ["System Settings"]);
        assert!(search(&items, "xyz").is_empty() && search(&items, "  ").is_empty());
    }

    #[test]
    fn arrows_move_through_sections_of_unequal_rows() {
        let mut items: Vec<_> = (0..8).map(|i| item(&i.to_string(), Some("A"), "")).collect();
        items.extend((8..10).map(|i| item(&i.to_string(), Some("B"), "")));
        let board = Board::grid(&items);
        // A: 0 to 5, 6 to 7. B: 8 to 9.
        assert_eq!(board.step(None, Step::Down), Some(0));
        assert_eq!(board.step(Some(5), Step::Down), Some(7));
        assert_eq!(board.step(Some(6), Step::Down), Some(8));
        assert_eq!(board.step(Some(9), Step::Down), Some(9));
        assert_eq!(board.step(Some(9), Step::Right), Some(9));
        assert_eq!(board.step(Some(8), Step::Left), Some(7));
        assert_eq!(board.step(Some(3), Step::Up), Some(3));
        assert_eq!(board.reach(8), Some((2.0 * SECTION_H + 2.0 * TILE_H, 2.0 * SECTION_H + 3.0 * TILE_H)));
        assert_eq!(board.height(), SEARCH_H + 2.0 * space::S + 2.0 * SECTION_H + 3.0 * TILE_H);
        assert_eq!(Board::list(0).step(None, Step::Down), None);
        assert_eq!(Board::list(3).step(Some(1), Step::Down), Some(2));
        assert_eq!(Board::list(0).height(), SEARCH_H);
    }
}
