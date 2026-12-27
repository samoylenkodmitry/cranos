//! Search panel with the applications of the desktop.
//!
//! Without a query the panel shows a grid of icons in sections. With a query it shows a list
//! with the best match first. The kernel keeps the query and the selected place.

use std::cell::RefCell;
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
// Room for the icon and two lines of the name.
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

fn starts_ascii_ci(hay: &[u8], needle: &[u8]) -> bool {
    hay.len() >= needle.len() && hay[..needle.len()].eq_ignore_ascii_case(needle)
}

fn word_starts_ascii_ci(text: &[u8], needle: &[u8], needle_alnum: bool) -> bool {
    if !needle_alnum || text.len() < needle.len() {
        return false;
    }
    let q0_lo = needle[0].to_ascii_lowercase();
    let q0_hi = needle[0].to_ascii_uppercase();
    let limit = text.len() - needle.len();
    let mut i = 0;
    while let Some(rel) = text[i..=limit]
        .iter()
        .position(|&b| b == q0_lo || b == q0_hi)
    {
        let pos = i + rel;
        if (pos == 0 || !text[pos - 1].is_ascii_alphanumeric())
            && text[pos..pos + needle.len()].eq_ignore_ascii_case(needle)
        {
            // Since `needle_alnum` is true, match bytes stay inside this word's alphanumeric span.
            return true;
        }
        i = pos + 1;
    }
    false
}

fn subsequence_ascii_ci(hay: &[u8], needle: &[u8]) -> bool {
    let mut i = 0;
    for &q in needle {
        let q_lo = q.to_ascii_lowercase();
        let q_hi = q.to_ascii_uppercase();
        while i < hay.len() && hay[i] != q_lo && hay[i] != q_hi {
            i += 1;
        }
        if i >= hay.len() {
            return false;
        }
        i += 1;
    }
    true
}

fn to_lower_into<'a>(s: &'a str, buf: &'a mut String) -> &'a str {
    if s.is_ascii() {
        if !s.bytes().any(|b| b.is_ascii_uppercase()) {
            return s;
        }
        buf.clear();
        buf.push_str(s);
        buf.make_ascii_lowercase();
        return buf.as_str();
    }
    for (idx, ch) in s.char_indices() {
        if ch.is_ascii() {
            if !ch.is_ascii_uppercase() {
                continue;
            }
        } else if ch != '\u{03A3}' {
            let mut it = ch.to_lowercase();
            if it.next() == Some(ch) && it.next().is_none() {
                continue;
            }
        }
        buf.clear();
        buf.reserve(s.len());
        buf.push_str(&s[..idx]);
        if !s[idx..].contains('\u{03A3}') {
            for c in s[idx..].chars() {
                if c.is_ascii() {
                    buf.push((c as u8).to_ascii_lowercase() as char);
                } else {
                    for lo in c.to_lowercase() {
                        buf.push(lo);
                    }
                }
            }
        } else {
            buf.push_str(&s[idx..].to_lowercase());
        }
        return buf.as_str();
    }
    s
}

fn score_with_query(
    trimmed_query: &str,
    needle_alnum: bool,
    query_lower: &mut Option<(String, bool, bool)>,
    name_buf: &mut String,
    words_buf: &mut String,
    name: &str,
    words: &str,
) -> Option<u32> {
    if trimmed_query.is_ascii() && name.is_ascii() && words.is_ascii() {
        let (qb, nb, wb) = (trimmed_query.as_bytes(), name.as_bytes(), words.as_bytes());
        let short = 100u32.saturating_sub(nb.len() as u32);
        let q0_lo = qb[0].to_ascii_lowercase();
        let q0_hi = qb[0].to_ascii_uppercase();
        if nb.len() >= qb.len() {
            let limit = nb.len() - qb.len();
            if let Some(first_pos) = nb[..=limit].iter().position(|&b| b == q0_lo || b == q0_hi) {
                if first_pos == 0 && starts_ascii_ci(nb, qb) {
                    return Some(500 + short);
                }
                let mut found_contains = false;
                let mut i = if first_pos == 0 { 1 } else { first_pos };
                while let Some(rel) = nb[i..=limit].iter().position(|&b| b == q0_lo || b == q0_hi) {
                    let pos = i + rel;
                    if nb[pos..pos + qb.len()].eq_ignore_ascii_case(qb) {
                        if needle_alnum && !nb[pos - 1].is_ascii_alphanumeric() {
                            return Some(400 + short);
                        }
                        found_contains = true;
                    }
                    i = pos + 1;
                }
                if word_starts_ascii_ci(wb, qb, needle_alnum) {
                    return Some(300 + short);
                }
                if found_contains {
                    return Some(200 + short);
                }
                if qb.len() > 1 && subsequence_ascii_ci(&nb[first_pos..], qb) {
                    return Some(short);
                }
                return None;
            }
        }
        if word_starts_ascii_ci(wb, qb, needle_alnum) {
            return Some(300 + short);
        }
        return None;
    }
    let (query, query_is_ascii, query_multi) = query_lower.get_or_insert_with(|| {
        let lowered = trimmed_query.to_lowercase();
        let is_ascii = lowered.is_ascii();
        let multi = lowered.chars().nth(1).is_some();
        (lowered, is_ascii, multi)
    });
    score_unicode(
        query,
        *query_is_ascii,
        *query_multi,
        name,
        words,
        name_buf,
        words_buf,
    )
}

fn word_starts_unicode(text: &str, query_lower: &str) -> bool {
    text.split(|c: char| !c.is_alphanumeric())
        .any(|word| !word.is_empty() && word.starts_with(query_lower))
}

fn score_unicode(
    query_lower: &str,
    query_is_ascii: bool,
    query_multi: bool,
    name: &str,
    words: &str,
    name_buf: &mut String,
    words_buf: &mut String,
) -> Option<u32> {
    // A query containing a non-ASCII char can never match a pure-ASCII string after lowercasing.
    let name_can_match = query_is_ascii || !name.is_ascii();
    let words_can_match = !words.is_empty() && (query_is_ascii || !words.is_ascii());
    if !name_can_match && !words_can_match {
        return None;
    }
    if !name_can_match {
        if word_starts_unicode(to_lower_into(words, words_buf), query_lower) {
            return Some(300 + 100u32.saturating_sub(name.len() as u32));
        }
        return None;
    }
    let name = to_lower_into(name, name_buf);
    let short = || 100u32.saturating_sub(name.chars().count() as u32);
    if let Some(pos) = name.find(query_lower) {
        if pos == 0 {
            return Some(500 + short());
        }
        if word_starts_unicode(name, query_lower) {
            return Some(400 + short());
        }
        if words_can_match && word_starts_unicode(to_lower_into(words, words_buf), query_lower) {
            return Some(300 + short());
        }
        return Some(200 + short());
    }
    if words_can_match && word_starts_unicode(to_lower_into(words, words_buf), query_lower) {
        return Some(300 + short());
    }
    if !query_multi {
        return None;
    }
    let mut rest = name.chars();
    query_lower
        .chars()
        .all(|q| rest.any(|c| c == q))
        .then(short)
}

/// Indices into `items` that match `query`, best first, reusing caller buffers with zero heap churn.
pub fn search_indices_into(
    items: &[LaunchItem],
    query: &str,
    scored: &mut Vec<(u32, usize)>,
    out: &mut Vec<usize>,
) {
    scored.clear();
    out.clear();
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return;
    }
    let needle_alnum = trimmed.bytes().all(|b| b.is_ascii_alphanumeric());
    let mut query_lower = None;
    let mut name_buf = String::new();
    let mut words_buf = String::new();
    for (index, item) in items.iter().enumerate() {
        if let Some(value) = score_with_query(
            trimmed,
            needle_alnum,
            &mut query_lower,
            &mut name_buf,
            &mut words_buf,
            &item.name,
            item.words,
        ) {
            scored.push((value, index));
        }
    }
    if scored.len() > 1 {
        scored.sort_by_key(|&(value, _)| core::cmp::Reverse(value));
    }
    out.extend(scored.iter().map(|&(_, index)| index));
}

/// Items that match `query`, the best first. Equal matches keep their order.
pub fn search(items: &[LaunchItem], query: &str) -> Vec<LaunchItem> {
    let mut scored = Vec::new();
    let mut indices = Vec::new();
    search_indices_into(items, query, &mut scored, &mut indices);
    indices
        .into_iter()
        .map(|index| items[index].clone())
        .collect()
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
}

impl Line {
    fn height(&self) -> f32 {
        match self {
            Self::Section(_) => SECTION_H,
            Self::Tiles(_) => TILE_H,
        }
    }

    fn items(&self) -> Range<usize> {
        match self {
            Self::Section(_) => 0..0,
            Self::Tiles(range) => range.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum BoardKind {
    Grid { lines: Rc<[Line]>, height: f32 },
    List(usize),
}

/// Places of the items in the panel.
#[derive(Clone, Debug, PartialEq)]
pub struct Board {
    kind: BoardKind,
}

impl Board {
    /// Rows of icons. Items of one section stand next to each other in `items`.
    pub fn grid(items: &[LaunchItem]) -> Self {
        let mut lines = Vec::with_capacity(items.len() / COLUMNS + 6);
        let mut line_height = 0.0f32;
        let mut from = 0;
        while from < items.len() {
            let section = items[from].section;
            let to = from
                + items[from..]
                    .iter()
                    .take_while(|item| item.section == section)
                    .count();
            lines.push(Line::Section(section.unwrap_or_default()));
            line_height += SECTION_H;
            for start in (from..to).step_by(COLUMNS) {
                lines.push(Line::Tiles(start..to.min(start + COLUMNS)));
                line_height += TILE_H;
            }
            from = to;
        }
        let height = SEARCH_H
            + if line_height > 0.0 {
                line_height + 2.0 * space::S
            } else {
                0.0
            };
        Self {
            kind: BoardKind::Grid {
                lines: Rc::from(lines),
                height,
            },
        }
    }

    /// One row for each result with zero heap allocation.
    #[inline]
    pub fn list(count: usize) -> Self {
        Self {
            kind: BoardKind::List(count),
        }
    }

    /// Height of the whole panel. A panel that is too high for its window scrolls.
    #[inline]
    pub fn height(&self) -> f32 {
        match &self.kind {
            BoardKind::Grid { height, .. } => *height,
            BoardKind::List(count) => {
                let lines = *count as f32 * RESULT_H;
                SEARCH_H
                    + if lines > 0.0 {
                        lines + 2.0 * space::S
                    } else {
                        0.0
                    }
            }
        }
    }

    // Top and bottom of the line with an item, from the top of the lines.
    fn reach(&self, index: usize) -> Option<(f32, f32)> {
        match &self.kind {
            BoardKind::List(count) => (index < *count).then(|| {
                let top = index as f32 * RESULT_H;
                (top, top + RESULT_H)
            }),
            BoardKind::Grid { lines, .. } => {
                let mut top = 0.0;
                for line in lines.iter() {
                    if line.items().contains(&index) {
                        return Some((top, top + line.height()));
                    }
                    top += line.height();
                }
                None
            }
        }
    }

    /// Item that an arrow key selects. The first key selects the first item.
    pub fn step(&self, from: Option<usize>, step: Step) -> Option<usize> {
        match &self.kind {
            BoardKind::List(0) => None,
            BoardKind::List(count) => {
                let last = count - 1;
                let Some(at) = from else {
                    return Some(0);
                };
                if at >= *count {
                    return None;
                }
                Some(match step {
                    Step::Left | Step::Up => at.saturating_sub(1),
                    Step::Right | Step::Down => (at + 1).min(last),
                })
            }
            BoardKind::Grid { lines, .. } => {
                let last = lines
                    .iter()
                    .rev()
                    .map(Line::items)
                    .find(|r| !r.is_empty())?
                    .end
                    - 1;
                let Some(at) = from else {
                    return Some(0);
                };
                let mut prev_row: Option<Range<usize>> = None;
                let mut found: Option<(usize, Range<usize>)> = None;
                for (idx, line) in lines.iter().enumerate() {
                    let items = line.items();
                    if items.is_empty() {
                        continue;
                    }
                    if items.contains(&at) {
                        found = Some((idx, items));
                        break;
                    }
                    prev_row = Some(items);
                }
                let (row_idx, cur_row) = found?;
                let column = at - cur_row.start;
                let in_row = |items: Range<usize>| (items.start + column).min(items.end - 1);
                Some(match step {
                    Step::Left => at.saturating_sub(1),
                    Step::Right => (at + 1).min(last),
                    Step::Up => prev_row.map_or(at, in_row),
                    Step::Down => lines[row_idx + 1..]
                        .iter()
                        .map(Line::items)
                        .find(|r| !r.is_empty())
                        .map_or(at, in_row),
                })
            }
        }
    }

    fn is_empty(&self) -> bool {
        match &self.kind {
            BoardKind::Grid { lines, .. } => lines.is_empty(),
            BoardKind::List(count) => *count == 0,
        }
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
    let Launcher {
        query,
        edit,
        items,
        board,
        selected,
        keys,
        height,
        on_menu,
        on_edit,
    } = state;
    let items: Rc<[LaunchItem]> = Rc::from(items);
    let search_cache = remember(|| RefCell::new((Rc::<str>::from(""), Rc::<str>::from(""))));
    let (query_rc, keys_rc) = search_cache.with(|cell| {
        let mut slot = cell.borrow_mut();
        if &*slot.0 != query.as_str() {
            slot.0 = Rc::from(query.as_str());
        }
        if &*slot.1 != keys.as_str() {
            slot.1 = Rc::from(keys.as_str());
        }
        (Rc::clone(&slot.0), Rc::clone(&slot.1))
    });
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
        let (now, view) = (
            scroll.value_non_reactive(),
            height - SEARCH_H - 2.0 * space::S,
        );
        if top < now {
            scroll.scroll_to(if top <= SECTION_H { 0.0 } else { top });
        } else if bottom > now + view {
            scroll.scroll_to(bottom - view);
        }
    });
    Column(
        Modifier::empty().fill_max_size(),
        ColumnSpec::default(),
        move || {
            SearchField(
                Rc::clone(&query_rc),
                edit,
                Rc::clone(&keys_rc),
                on_edit.clone(),
            );
            if board.is_empty() {
                return;
            }
            let (items, kind, on_menu) = (Rc::clone(&items), board.kind.clone(), on_menu.clone());
            Column(
                Modifier::empty()
                    .fill_max_width()
                    .weight(1.0)
                    .draw_behind(|scope| {
                        let line = Rect {
                            x: 0.0,
                            y: 0.0,
                            width: scope.size().width,
                            height: 1.0,
                        };
                        scope.draw_rect_at(line, Brush::solid(palette().separator));
                    })
                    .padding_symmetric(PAD, space::S),
                ColumnSpec::default(),
                move || {
                    let (items, kind, on_menu) = (Rc::clone(&items), kind.clone(), on_menu.clone());
                    Column(
                        Modifier::empty()
                            .fill_max_size()
                            .vertical_scroll(scroll, false),
                        ColumnSpec::default(),
                        move || match &kind {
                            BoardKind::List(count) => {
                                for index in 0..(*count).min(items.len()) {
                                    let on = selected == Some(index);
                                    ResultRow(Rc::clone(&items), index, on, on_menu.clone());
                                }
                            }
                            BoardKind::Grid { lines, .. } => {
                                for line in lines.iter() {
                                    match line {
                                        Line::Section(name) => Section(name),
                                        Line::Tiles(range) => {
                                            TileRow(
                                                Rc::clone(&items),
                                                range.clone(),
                                                selected,
                                                on_menu.clone(),
                                            );
                                        }
                                    }
                                }
                            }
                        },
                    );
                },
            );
        },
    );
}

// The typed text with its cursor. The keyboard belongs to the panel while it is open,
// so the field needs no focus and no blinking caret.
#[composable]
fn SearchField(query: Rc<str>, edit: TextEdit, keys: Rc<str>, on_edit: OnEdit) {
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
            Box(
                Modifier::empty().size_points(space::M, 1.0),
                BoxSpec::default(),
                || {},
            );
            if query.is_empty() {
                Box(
                    Modifier::empty()
                        .size_points(2.0, 24.0)
                        .background(palette().accent)
                        .rounded_corners(1.0),
                    BoxSpec::default(),
                    || {},
                );
                Box(
                    Modifier::empty().size_points(3.0, 1.0),
                    BoxSpec::default(),
                    || {},
                );
                let hint = text(p.label_tertiary, size::TITLE);
                Label("Search".into(), hint, Modifier::empty().weight(1.0));
                Text(
                    String::from(&*keys),
                    Modifier::empty(),
                    text(p.label_tertiary, size::CAPTION),
                );
            } else {
                let place = Modifier::empty().weight(1.0);
                FieldText(
                    String::from(&*query),
                    String::new(),
                    Some(edit),
                    size::TITLE,
                    on_edit.clone(),
                    place,
                );
            }
        },
    );
}

#[composable]
fn Section(name: &'static str) {
    Row(
        Modifier::empty()
            .fill_max_width()
            .height(SECTION_H)
            .padding_symmetric(space::S, 0.0),
        RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            Label(
                name.into(),
                strong(palette().label_secondary, size::CAPTION),
                Modifier::empty(),
            )
        },
    );
}

#[composable]
fn TileRow(
    items: Rc<[LaunchItem]>,
    range: Range<usize>,
    selected: Option<usize>,
    on_menu: MenuSink,
) {
    Row(
        Modifier::empty().height(TILE_H),
        RowSpec::default(),
        move || {
            for index in range.clone() {
                Tile(
                    Rc::clone(&items),
                    index,
                    selected == Some(index),
                    on_menu.clone(),
                );
            }
        },
    );
}

// Adds the click, the hover state and the menu to the place of an item.
fn pressable(
    item: &LaunchItem,
    index: usize,
    over: MutableState<bool>,
    on_menu: MenuSink,
) -> Modifier {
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
                            if event.kind == PointerEventKind::ButtonDown(PointerButton::Secondary)
                            {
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

// Icon with a name under it.
#[composable]
fn Tile(items: Rc<[LaunchItem]>, index: usize, selected: bool, on_menu: MenuSink) {
    let item = &items[index];
    let p = palette();
    let over = cranpose::rememberMutableStateOf(|| false);
    let fill = match (selected, over.get()) {
        (true, _) => p.control_pressed,
        (false, true) => p.control_hover,
        (false, false) => Color::TRANSPARENT,
    };
    let child_items = Rc::clone(&items);
    Column(
        pressable(item, index, over, on_menu)
            .size_points(TILE_W, TILE_H)
            .background(fill)
            .rounded_corners(radius::PANEL)
            .padding_symmetric(space::XS, space::S),
        ColumnSpec::default()
            .horizontal_alignment(HorizontalAlignment::CenterHorizontally)
            .vertical_arrangement(LinearArrangement::spaced_by(5.0)),
        move || {
            let item = &child_items[index];
            AppIconView(item.icon.clone(), 58.0, String::new());
            let label_items = Rc::clone(&child_items);
            let running = item.running;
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
                    BasicText(
                        label_items[index].name.clone(),
                        Modifier::empty(),
                        style,
                        TextOverflow::Ellipsis,
                        true,
                        2,
                        1,
                    );
                },
            );
        },
    );
}

#[composable]
fn RunningDot() {
    Box(
        Modifier::empty()
            .size_points(5.0, 5.0)
            .background(palette().green)
            .rounded_corners(2.5),
        BoxSpec::default(),
        || {},
    );
}

// Match of a search: icon, name and kind.
#[composable]
fn ResultRow(items: Rc<[LaunchItem]>, index: usize, selected: bool, on_menu: MenuSink) {
    let item = &items[index];
    let p = palette();
    let over = cranpose::rememberMutableStateOf(|| false);
    let fill = match (selected, over.get()) {
        (true, _) => p.accent,
        (false, true) => p.control_hover,
        (false, false) => Color::TRANSPARENT,
    };
    let (ink, soft) = if selected {
        (p.on_accent, p.on_accent)
    } else {
        (p.label, p.label_secondary)
    };
    let child_items = Rc::clone(&items);
    Row(
        pressable(item, index, over, on_menu)
            .fill_max_width()
            .height(RESULT_H)
            .background(fill)
            .rounded_corners(radius::ROW)
            .padding_symmetric(space::S, 0.0),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::M))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let item = &child_items[index];
            AppIconView(item.icon.clone(), 32.0, String::new());
            Label(
                item.name.clone(),
                text(ink, size::HEADING),
                Modifier::empty().weight(1.0),
            );
            if item.running {
                RunningDot();
            }
            Text(
                item.detail.clone(),
                Modifier::empty(),
                text(soft, size::CAPTION),
            );
        },
    );
}

#[cfg(test)]
#[path = "tests/launcher_tests.rs"]
mod tests;
