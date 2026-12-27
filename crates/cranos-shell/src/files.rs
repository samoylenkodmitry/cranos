//! Window of the Files app: places, toolbar, list, preview and path.
//!
//! The kernel reads the disks. This module only draws what it gets.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use cranos_runtime::file_ops::select::Pick;
use cranos_runtime::text_edit::TextEdit;
use cranpose::prelude::*;

use crate::controls::{
    Action, ButtonKind, ContentBar, FieldText, IconButton, Label, PopUpButton, PushButton,
    ResultRow, RowButton, Separator, Sidebar, SidebarHeader, SidebarRow, SidebarRowWithButton,
    TextField, Toolbar,
};
use crate::icons::{FileIconView, FileKind, Symbol, SymbolView};
use crate::text_mouse::OnEdit;
use crate::theme::{metric, palette, radius, size, space, strong, text};

/// Row of the list.
#[derive(Clone, PartialEq)]
pub struct Item {
    pub name: String,
    pub kind: FileKind,
    /// Text of the kind column.
    pub kind_name: &'static str,
    pub bytes: Option<u64>,
    pub selected: bool,
    /// The person types a new name.
    pub edit: Option<(String, Option<TextEdit>, OnEdit)>,
}

/// Disk or folder in the sidebar.
#[derive(Clone, PartialEq)]
pub struct Place {
    pub tag: String,
    pub name: String,
    pub symbol: Symbol,
    pub selected: bool,
    pub open: Action,
    /// Closes a disk that a person can take away.
    pub eject: Option<Action>,
}

/// Selected file at the right of the list.
#[derive(Clone, PartialEq)]
pub struct Preview {
    pub name: String,
    pub kind: FileKind,
    /// Kind and size.
    pub detail: String,
    /// Start of a text file, or facts about another file.
    pub text: String,
    /// Name of the app that opens the file.
    pub app: String,
    pub open: Action,
    /// Opens the menu with the other apps.
    pub other_apps: Action,
}

/// Match of a search in the index.
#[derive(Clone, PartialEq)]
pub struct Hit {
    pub name: String,
    pub place: String,
    pub text: String,
    pub open: Action,
}

/// Result of the last search.
#[derive(Clone, PartialEq)]
pub enum Search {
    Hits(Rc<[Hit]>),
    /// No folder has an index. The action builds one for this folder and searches again.
    NoIndex(Action),
}

/// Bar above the list: a question, the state of a job or an error.
#[derive(Clone, PartialEq)]
pub struct Notice {
    pub text: String,
    /// Name of the item in work.
    pub detail: String,
    /// Part of the work that is done, from 0 to 1.
    pub part: Option<f32>,
    /// Test tag, label, kind and effect of each button.
    pub buttons: Vec<(&'static str, String, ButtonKind, Action)>,
}

/// Everything that the window shows.
#[derive(Clone, PartialEq)]
pub struct Browser {
    pub places: Vec<(&'static str, Vec<Place>)>,
    pub title: String,
    pub back: Option<Action>,
    pub forward: Option<Action>,
    pub up: Option<Action>,
    pub query: String,
    pub cursor: Option<TextEdit>,
    pub edit_query: OnEdit,
    /// Menu with the actions of the folder.
    pub more: Action,
    pub items: Rc<[Item]>,
    pub on_row: OnRow,
    /// Right click beside the rows.
    pub on_space: Action,
    pub notice: Option<Notice>,
    pub preview: Option<Preview>,
    /// The preview takes the place of the list.
    pub reading: bool,
    pub stop_reading: Action,
    /// Matches replace the list while the search has a result.
    pub search: Option<Search>,
    pub stop_search: Action,
    /// Folders from the disk down to this one.
    pub path: Vec<(String, Action)>,
    pub status: String,
}

/// What a person does with a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Press {
    /// Click. Ctrl and Shift change its meaning.
    Pick(Pick),
    /// Right click.
    Menu,
}

type RowCallback = Rc<dyn Fn(&str, Press)>;

/// Callback with the name of the row. The list can change between the last frame and the press, so
/// the number of the row would not be safe.
#[derive(Clone)]
pub struct OnRow(RowCallback);

impl OnRow {
    pub fn new(run: impl Fn(&str, Press) + 'static) -> Self {
        Self(Rc::new(run))
    }
}

impl PartialEq for OnRow {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

// Calls `on_menu` for a right click that no element inside took. Other presses go to `on_press`
// with the state of Ctrl and Shift.
async fn presses(scope: PointerInputScope, on_menu: impl Fn(), on_press: impl Fn(Pick)) {
    scope
        .await_pointer_event_scope(|events| async move {
            loop {
                let event = events.await_pointer_event().await;
                match event.kind {
                    _ if event.is_consumed() => {}
                    PointerEventKind::ButtonDown(PointerButton::Secondary) => {
                        event.consume();
                        on_menu();
                    }
                    PointerEventKind::Down => {
                        let held = event.modifiers.unwrap_or_default();
                        on_press(Pick::of(held.ctrl, held.shift));
                    }
                    _ => {}
                }
            }
        })
        .await;
}

const ROW_H: f32 = 24.0;
const SIZE_W: f32 = 84.0;
const KIND_W: f32 = 110.0;
const PREVIEW_W: f32 = 264.0;
// Below this width the preview leaves the window to the list.
const WIDE: f32 = 720.0;
// A narrower list leaves the space of the kinds to the names.
const KIND_FROM: f32 = 420.0;

pub(crate) fn push_u64(out: &mut String, mut n: u64) {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

/// Folders of `path` below the disk with the name `root`, each with its own path, reusing `out`.
#[inline]
pub fn crumbs_into(path: &str, root: &str, out: &mut Vec<(String, String)>) {
    let trimmed_root = root.trim_end_matches('/');
    let tail = path.strip_prefix(trimmed_root).unwrap_or("");
    if let Some(first) = out.get_mut(0) {
        first.0.clear();
        first.1.clear();
        first.1.push_str(root);
    } else {
        out.push((String::new(), String::from(root)));
    }
    let mut count = 1usize;
    for name in tail.split('/').filter(|n| !n.is_empty()) {
        if count < out.len() {
            let (prev_slice, cur_slice) = out.split_at_mut(count);
            let prev = if count == 1 {
                trimmed_root
            } else {
                &prev_slice[count - 1].1
            };
            let cur = &mut cur_slice[0];
            cur.0.clear();
            cur.0.push_str(name);
            cur.1.clear();
            cur.1.reserve(prev.len() + 1 + name.len());
            cur.1.push_str(prev);
            cur.1.push('/');
            cur.1.push_str(name);
        } else {
            let prev = if count == 1 {
                trimmed_root
            } else {
                &out[count - 1].1
            };
            let mut full = String::with_capacity(prev.len() + 1 + name.len());
            full.push_str(prev);
            full.push('/');
            full.push_str(name);
            out.push((String::from(name), full));
        }
        count += 1;
    }
    out.truncate(count);
}

/// Folders of `path` below the disk with the name `root`, each with its own path.
///
/// The first entry is the disk itself. Its name stays empty because the caller knows it.
pub fn crumbs(path: &str, root: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    crumbs_into(path, root, &mut out);
    out
}

/// Formats `bytes` into `out` as a human-readable file size without intermediate allocations.
#[inline]
pub fn bytes_text_into(bytes: u64, out: &mut String) {
    const UNITS: [&str; 5] = ["bytes", "KB", "MB", "GB", "TB"];
    out.clear();
    let (mut value, mut unit) = (bytes, 0);
    let mut tenths = 0;
    while value >= 1000 && unit + 1 < UNITS.len() {
        let next = (value / 100) + u64::from(value % 100 >= 50);
        (value, tenths) = (next / 10, next % 10);
        unit += 1;
    }
    push_u64(out, value);
    if !(unit < 2 || value >= 100 || tenths == 0) {
        out.push('.');
        out.push((b'0' + tenths as u8) as char);
    }
    out.push(' ');
    out.push_str(UNITS[unit]);
}

/// Size of a file as people read it.
pub fn bytes_text(bytes: u64) -> String {
    let mut out = String::with_capacity(16);
    bytes_text_into(bytes, &mut out);
    out
}

/// Files window. `width` is the width of its content.
#[composable]
pub fn BrowserView(
    state: Browser,
    width: f32,
    list_scroll: LazyListState,
    preview_scroll: ScrollState,
) {
    let title_key_cache = remember(|| RefCell::new(Rc::<str>::from("")));
    let title_key: Rc<str> = title_key_cache.with(|cell| {
        let mut slot = cell.borrow_mut();
        if &**slot != state.title.as_str() {
            *slot = Rc::from(state.title.as_str());
        }
        Rc::clone(&slot)
    });
    let state = Rc::new(state);
    Row(
        Modifier::empty().fill_max_size(),
        RowSpec::default(),
        move || {
            let sidebar_state = Rc::clone(&state);
            Sidebar(metric::SIDEBAR_W, move || {
                for (gi, (header, places)) in sidebar_state.places.iter().enumerate() {
                    if places.is_empty() {
                        continue;
                    }
                    SidebarHeader((*header).into());
                    for pi in 0..places.len() {
                        PlaceRow(Rc::clone(&sidebar_state), gi, pi);
                    }
                }
            });
            let main_state = Rc::clone(&state);
            let title_key = Rc::clone(&title_key);
            Column(
                Modifier::empty().weight(1.0).fill_max_height(),
                ColumnSpec::default(),
                move || {
                    let bar = Rc::clone(&main_state);
                    let query_w = if width < WIDE { 150.0 } else { 200.0 };
                    Toolbar(move || Tools(Rc::clone(&bar), query_w));
                    if main_state.notice.is_some() {
                        NoticeBar(Rc::clone(&main_state));
                    }
                    let body = Rc::clone(&main_state);
                    let title_key = Rc::clone(&title_key);
                    Row(
                        Modifier::empty().fill_max_width().weight(1.0),
                        RowSpec::default(),
                        move || {
                            let list = Modifier::empty()
                                .weight(1.0)
                                .fill_max_height()
                                .background(palette().content);
                            match (&body.search, &body.preview) {
                                (_, Some(_)) if body.reading => {
                                    Reader(Rc::clone(&body), list, preview_scroll);
                                    return;
                                }
                                (Some(_), _) => SearchResult(Rc::clone(&body), list),
                                (None, preview) => {
                                    let show_preview = preview.is_some() && width >= WIDE;
                                    let taken = metric::SIDEBAR_W
                                        + if show_preview { PREVIEW_W } else { 0.0 };
                                    let kinds = width - taken >= KIND_FROM;
                                    let on_space = body.on_space.clone();
                                    let list =
                                        list.pointer_input(Rc::clone(&title_key), move |scope| {
                                            let on_space = on_space.clone();
                                            presses(scope, move || on_space.run(), |_| {})
                                        });
                                    ItemList(
                                        Rc::clone(&body.items),
                                        kinds,
                                        body.on_row.clone(),
                                        list,
                                        list_scroll,
                                    );
                                    if show_preview {
                                        PreviewPane(Rc::clone(&body), preview_scroll);
                                    }
                                }
                            }
                        },
                    );
                    Separator(0.0);
                    PathBar(Rc::clone(&main_state));
                },
            );
        },
    );
}

#[composable]
fn PlaceRow(state: Rc<Browser>, group_index: usize, place_index: usize) {
    let place = &state.places[group_index].1[place_index];
    let open = place.open.clone();
    match &place.eject {
        Some(run) => {
            let mut tag = String::with_capacity(place.tag.len() + 6);
            tag.push_str(&place.tag);
            tag.push_str(":eject");
            let mut name = String::with_capacity(place.name.len() + 6);
            name.push_str("Eject ");
            name.push_str(&place.name);
            let button = RowButton {
                tag,
                name,
                symbol: Symbol::Eject,
                run: run.clone(),
            };
            SidebarRowWithButton(
                place.tag.clone(),
                place.symbol,
                place.name.clone(),
                place.selected,
                open,
                button,
            );
        }
        None => SidebarRow(
            place.tag.clone(),
            place.symbol,
            None,
            place.name.clone(),
            place.selected,
            move || open.run(),
        ),
    }
}

#[composable]
fn NoticeBar(state: Rc<Browser>) {
    let Some(notice) = state.notice.as_ref() else {
        return;
    };
    let p = palette();
    let desc = notice.text.clone();
    Row(
        Modifier::empty()
            .test_tag("files:notice")
            .content_description(desc)
            .fill_max_width()
            .background(p.group)
            .padding_symmetric(space::M, space::S),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let col_state = Rc::clone(&state);
            Column(
                Modifier::empty().weight(1.0),
                ColumnSpec::default(),
                move || {
                    let Some(notice) = col_state.notice.as_ref() else {
                        return;
                    };
                    Text(
                        notice.text.clone(),
                        Modifier::empty(),
                        text(p.label, size::BODY),
                    );
                    if !notice.detail.is_empty() {
                        Label(
                            notice.detail.clone(),
                            text(p.label_secondary, size::CAPTION),
                            Modifier::empty(),
                        );
                    }
                    if let Some(part) = notice.part {
                        PartBar(part);
                    }
                },
            );
            if let Some(notice) = state.notice.as_ref() {
                for (tag, label, kind, run) in &notice.buttons {
                    let run = run.clone();
                    PushButton((*tag).into(), label.clone(), *kind, true, move || run.run());
                }
            }
        },
    );
    Separator(0.0);
}

// Bar that fills from the left.
#[composable]
fn PartBar(part: f32) {
    let track = Modifier::empty()
        .test_tag("files:part")
        .fill_max_width()
        .height(4.0)
        .rounded_corners(radius::PILL);
    Spacer(Modifier::empty().height(space::XS));
    Row(
        track
            .background(palette().control)
            .draw_behind(move |scope| {
                let extent = scope.size();
                let done = Rect {
                    x: 0.0,
                    y: 0.0,
                    width: extent.width * part.clamp(0.0, 1.0),
                    height: extent.height,
                };
                scope.draw_round_rect_at(
                    done,
                    Brush::solid(palette().accent),
                    CornerRadii::uniform(extent.height * 0.5),
                );
            }),
        RowSpec::default(),
        || {},
    );
}

// Controls in the toolbar. They stand in the row of the caller.
#[composable]
fn Tools(state: Rc<Browser>, query_w: f32) {
    let step = |tag: &str, name: &str, symbol, action: &Option<Action>| {
        let run = action.clone();
        IconButton(
            tag.into(),
            name.into(),
            symbol,
            false,
            run.is_some(),
            move || {
                if let Some(run) = &run {
                    run.run();
                }
            },
        );
    };
    step("files:back", "Back", Symbol::Left, &state.back);
    step("files:forward", "Forward", Symbol::Right, &state.forward);
    step("files:up", "Enclosing folder", Symbol::Up, &state.up);
    Label(
        state.title.clone(),
        strong(palette().label, size::HEADING),
        Modifier::empty()
            .weight(1.0)
            .padding_symmetric(space::S, 0.0),
    );
    let more = state.more.clone();
    IconButton(
        "files:more".into(),
        "Actions".into(),
        Symbol::More,
        false,
        true,
        move || more.run(),
    );
    TextField(
        "files:query".into(),
        Some(Symbol::Search),
        state.query.clone(),
        "Search".into(),
        state.cursor,
        Modifier::empty().width(query_w),
        state.edit_query.clone(),
    );
}

// Names above the columns of the list.
#[composable]
fn ListHeader(kinds: bool) {
    let p = palette();
    Row(
        Modifier::empty()
            .fill_max_width()
            .height(ROW_H)
            .padding_symmetric(space::M + space::S, 0.0),
        RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let style = || strong(p.label_secondary, size::SMALL);
            Label("Name".into(), style(), Modifier::empty().weight(1.0));
            Label("Size".into(), style(), Modifier::empty().width(SIZE_W));
            if kinds {
                Label("Kind".into(), style(), Modifier::empty().width(KIND_W));
            }
        },
    );
}

#[composable]
fn ItemList(
    items: Rc<[Item]>,
    kinds: bool,
    on_row: OnRow,
    modifier: Modifier,
    scroll: LazyListState,
) {
    Column(modifier, ColumnSpec::default(), move || {
        ListHeader(kinds);
        Separator(space::M);
        if items.is_empty() {
            Empty("This folder shows no items.");
            return;
        }
        let (items, on_row) = (Rc::clone(&items), on_row.clone());
        LazyColumn(
            Modifier::empty()
                .fill_max_width()
                .weight(1.0)
                .padding_symmetric(space::S, space::XS),
            scroll,
            LazyColumnSpec::default(),
            move |list| {
                let rows = Rc::clone(&items);
                list.items(LazyItems::new(items.len()), move |index| {
                    if index < rows.len() {
                        ItemRow(
                            Rc::clone(&rows),
                            index,
                            kinds,
                            index % 2 == 1,
                            on_row.clone(),
                        );
                    }
                });
            },
        );
    });
}

#[composable]
fn ItemRow(rows: Rc<[Item]>, index: usize, kinds: bool, odd: bool, on_row: OnRow) {
    let item = &rows[index];
    let p = palette();
    let held = remember(|| Rc::new(Cell::new(Pick::One))).with(Rc::clone);
    let name_key_cache = remember(|| RefCell::new(Rc::<str>::from("")));
    let name_key: Rc<str> = name_key_cache.with(|cell| {
        let mut slot = cell.borrow_mut();
        if &**slot != item.name.as_str() {
            *slot = Rc::from(item.name.as_str());
        }
        Rc::clone(&slot)
    });
    let fill = match (item.selected, odd) {
        (true, _) => p.accent,
        (false, true) => p.group,
        (false, false) => Color::TRANSPARENT,
    };
    let (ink, faint) = if item.selected {
        (p.on_accent, p.on_accent)
    } else {
        (p.label, p.label_secondary)
    };
    let selected = item.selected;
    let mut item_tag = String::with_capacity(11 + item.name.len());
    item_tag.push_str("files:item:");
    item_tag.push_str(&item.name);
    let click = on_row.clone();
    let click_rows = Rc::clone(&rows);
    let menu_rows = Rc::clone(&rows);
    let body_rows = Rc::clone(&rows);
    let click_held = Rc::clone(&held);
    Button(
        Modifier::empty()
            .test_tag(item_tag)
            .semantics(move |c| c.selected = Some(selected))
            .fill_max_width()
            .height(ROW_H)
            .background(fill)
            .rounded_corners(radius::CONTROL)
            .pointer_input(name_key, move |scope| {
                let (on_row, menu_rows, last) =
                    (on_row.clone(), Rc::clone(&menu_rows), Rc::clone(&held));
                presses(
                    scope,
                    move || (on_row.0)(&menu_rows[index].name, Press::Menu),
                    move |how| last.set(how),
                )
            })
            .padding_symmetric(space::M, 0.0),
        ButtonSpec::default(),
        // The keyboard presses a row without Ctrl and Shift.
        move || (click.0)(&click_rows[index].name, Press::Pick(click_held.take())),
        move || {
            let row_items = Rc::clone(&body_rows);
            Row(
                Modifier::empty().fill_max_size(),
                RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    let item = &row_items[index];
                    FileIconView(item.kind, 17.0);
                    let place =
                        Modifier::empty()
                            .weight(1.0)
                            .padding_each(space::S, 0.0, space::S, 0.0);
                    if item.edit.is_some() {
                        NameField(Rc::clone(&row_items), index, place);
                    } else {
                        Label(item.name.clone(), text(ink, size::BODY), place);
                    }
                    let bytes = item.bytes.map_or_else(|| String::from("--"), bytes_text);
                    Label(
                        bytes,
                        text(faint, size::CAPTION),
                        Modifier::empty().width(SIZE_W),
                    );
                    if kinds {
                        Label(
                            item.kind_name.into(),
                            text(faint, size::CAPTION),
                            Modifier::empty().width(KIND_W),
                        );
                    }
                },
            );
        },
    );
}

// Name of a row while the person types it.
#[composable]
fn NameField(rows: Rc<[Item]>, index: usize, modifier: Modifier) {
    let Some((value, _, _)) = rows[index].edit.as_ref() else {
        return;
    };
    let p = palette();
    let desc = value.clone();
    Row(
        modifier
            .test_tag("files:name")
            .content_description(desc)
            .height(ROW_H - 4.0)
            .background(p.content)
            .rounded_corners(radius::CONTROL)
            .border(1.0, p.accent, RoundedCornerShape::uniform(radius::CONTROL))
            .clip_to_bounds()
            .padding_symmetric(space::XS, 0.0),
        RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let Some((value, cursor, on_edit)) = rows[index].edit.as_ref() else {
                return;
            };
            let place = Modifier::empty().weight(1.0);
            FieldText(
                value.clone(),
                String::new(),
                *cursor,
                size::BODY,
                on_edit.clone(),
                place,
            );
        },
    );
}

#[composable]
fn Empty(message: &'static str) {
    Box(
        Modifier::empty().fill_max_size(),
        BoxSpec::default().content_alignment(Alignment::CENTER),
        move || {
            Text(
                message,
                Modifier::empty(),
                text(palette().label_secondary, size::BODY),
            );
        },
    );
}

#[composable]
fn SearchResult(state: Rc<Browser>, modifier: Modifier) {
    Column(modifier, ColumnSpec::default(), move || {
        let Some(search) = state.search.as_ref() else {
            return;
        };
        let title = match search {
            Search::Hits(hits) if hits.len() == 1 => String::from("1 match"),
            Search::Hits(hits) => {
                let mut s = String::with_capacity(16);
                push_count(&mut s, hits.len(), "match", "matches");
                s
            }
            Search::NoIndex(_) => String::from("Search"),
        };
        let leave = state.stop_search.clone();
        ContentBar(title, move || LeaveButton(leave.clone()));
        Separator(space::M);
        match search {
            Search::NoIndex(build) => NoIndex(build.clone()),
            Search::Hits(hits) if hits.is_empty() => Empty("No indexed file contains these words."),
            Search::Hits(hits) => {
                let hits = Rc::clone(hits);
                LazyColumn(
                    Modifier::empty()
                        .fill_max_width()
                        .weight(1.0)
                        .padding_symmetric(space::S, space::XS),
                    rememberLazyListState(),
                    LazyColumnSpec::default(),
                    move |list| {
                        let rows = Rc::clone(&hits);
                        list.items(LazyItems::new(hits.len()), move |index| {
                            if let Some(hit) = rows.get(index) {
                                let open = hit.open.clone();
                                let mut tag = String::with_capacity(16);
                                tag.push_str("files:hit:");
                                push_u64(&mut tag, index as u64);
                                ResultRow(
                                    tag,
                                    hit.name.clone(),
                                    hit.place.clone(),
                                    hit.text.clone(),
                                    index % 2 == 1,
                                    move || open.run(),
                                );
                            }
                        });
                    },
                );
            }
        }
    });
}

#[composable]
fn NoIndex(build: Action) {
    Column(
        Modifier::empty().fill_max_size().padding(space::XL),
        ColumnSpec::default()
            .horizontal_alignment(HorizontalAlignment::CenterHorizontally)
            .vertical_arrangement(LinearArrangement::spaced_by(space::M)),
        move || {
            let p = palette();
            Text(
                "The search reads an index in memory.",
                Modifier::empty(),
                text(p.label, size::BODY),
            );
            Text(
                "No folder has an index yet.",
                Modifier::empty(),
                text(p.label_secondary, size::CAPTION),
            );
            let build = build.clone();
            PushButton(
                "files:index".into(),
                "Index This Folder".into(),
                ButtonKind::Primary,
                true,
                move || build.run(),
            );
        },
    );
}

// Button that brings the list back.
#[composable]
fn LeaveButton(leave: Action) {
    PushButton(
        "files:list".into(),
        "Show Folder".into(),
        ButtonKind::Normal,
        true,
        move || leave.run(),
    );
}

// Buttons that open the file.
#[composable]
fn OpenButtons(state: Rc<Browser>) {
    Row(
        Modifier::empty(),
        RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(space::S)),
        move || {
            let Some(preview) = state.preview.as_ref() else {
                return;
            };
            let (open, other) = (preview.open.clone(), preview.other_apps.clone());
            PushButton(
                "files:open".into(),
                "Open".into(),
                ButtonKind::Primary,
                true,
                move || open.run(),
            );
            PopUpButton(
                "files:open-with".into(),
                "Open with".into(),
                preview.app.clone(),
                move || other.run(),
            );
        },
    );
}

// A file over the full width of the window.
#[composable]
fn Reader(state: Rc<Browser>, modifier: Modifier, scroll: ScrollState) {
    Column(modifier, ColumnSpec::default(), move || {
        let Some(preview) = state.preview.as_ref() else {
            return;
        };
        let file = Rc::clone(&state);
        ContentBar(preview.name.clone(), move || {
            OpenButtons(Rc::clone(&file));
            LeaveButton(file.stop_reading.clone());
        });
        Separator(0.0);
        let body = Rc::clone(&state);
        Column(
            Modifier::empty()
                .fill_max_width()
                .weight(1.0)
                .vertical_scroll(scroll, false)
                .padding(space::L),
            ColumnSpec::default(),
            move || {
                if let Some(preview) = body.preview.as_ref() {
                    Text(
                        preview.text.clone(),
                        Modifier::empty(),
                        text(palette().label, size::BODY),
                    );
                }
            },
        );
    });
}

#[composable]
fn PreviewPane(state: Rc<Browser>, scroll: ScrollState) {
    let p = palette();
    Column(
        Modifier::empty()
            .width(PREVIEW_W)
            .fill_max_height()
            .background(p.window)
            .draw_behind(move |scope| {
                let edge = Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 1.0,
                    height: scope.size().height,
                };
                scope.draw_rect_at(edge, Brush::solid(p.separator));
            })
            .vertical_scroll(scroll, false)
            .padding(space::L),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(space::S)),
        move || {
            let Some(preview) = state.preview.as_ref() else {
                return;
            };
            let kind = preview.kind;
            Box(
                Modifier::empty().fill_max_width().height(104.0),
                BoxSpec::default().content_alignment(Alignment::CENTER),
                move || FileIconView(kind, 88.0),
            );
            Text(
                preview.name.clone(),
                Modifier::empty(),
                strong(p.label, size::HEADING),
            );
            Text(
                preview.detail.clone(),
                Modifier::empty(),
                text(p.label_secondary, size::CAPTION),
            );
            OpenButtons(Rc::clone(&state));
            if !preview.text.is_empty() {
                Separator(0.0);
                Text(
                    preview.text.clone(),
                    Modifier::empty(),
                    text(p.label_secondary, size::CAPTION),
                );
            }
        },
    );
}

fn push_count(out: &mut String, number: usize, one: &str, many: &str) {
    push_u64(out, number as u64);
    out.push(' ');
    out.push_str(if number == 1 { one } else { many });
}

/// Formats the bottom status bar text into `out` without intermediate heap allocations.
#[inline]
pub fn footer_into(
    rows: usize,
    hidden: usize,
    selected: usize,
    matches: Option<usize>,
    out: &mut String,
) {
    out.clear();
    if let Some(matches) = matches {
        push_count(out, matches, "match", "matches");
        return;
    }
    if selected >= 2 {
        push_u64(out, selected as u64);
        out.push_str(" of ");
        push_count(out, rows, "item", "items");
        out.push_str(" selected");
        return;
    }
    push_count(out, rows, "item", "items");
    if hidden != 0 {
        out.push_str(", ");
        push_u64(out, hidden as u64);
        out.push_str(" hidden");
    }
}

/// Text at the bottom of the window. It counts what the window shows: the matches of a search, or the rows.
pub fn footer(rows: usize, hidden: usize, selected: usize, matches: Option<usize>) -> String {
    let mut out = String::with_capacity(32);
    footer_into(rows, hidden, selected, matches, &mut out);
    out
}

// Folders of the path at the bottom of the window, and the number of items.
#[composable]
fn PathBar(state: Rc<Browser>) {
    let p = palette();
    let tag_buf = remember(|| Rc::new(RefCell::new(String::with_capacity(24)))).with(Rc::clone);
    Row(
        Modifier::empty()
            .fill_max_width()
            .height(metric::ROW_H)
            .background(p.window)
            .padding_symmetric(space::M, 0.0),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::XS))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let path_state = Rc::clone(&state);
            let tag_buf = Rc::clone(&tag_buf);
            Row(
                Modifier::empty().weight(1.0).clip_to_bounds(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::spaced_by(space::XS))
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    for (index, (_, open)) in path_state.path.iter().enumerate() {
                        if index > 0 {
                            SymbolView(Symbol::Right, 9.0, p.label_tertiary);
                        }
                        let (crumb_state, open) = (Rc::clone(&path_state), open.clone());
                        let place = {
                            let mut buf = tag_buf.borrow_mut();
                            buf.clear();
                            buf.push_str("files:path:");
                            push_u64(&mut buf, index as u64);
                            Modifier::empty().test_tag(&**buf)
                        };
                        Button(
                            place,
                            ButtonSpec::default(),
                            move || open.run(),
                            move || {
                                Text(
                                    crumb_state.path[index].0.clone(),
                                    Modifier::empty(),
                                    text(p.label_secondary, size::CAPTION),
                                );
                            },
                        );
                    }
                },
            );
            Text(
                state.status.clone(),
                Modifier::empty(),
                text(p.label_secondary, size::CAPTION),
            );
        },
    );
}

#[cfg(test)]
#[path = "tests/files_tests.rs"]
mod tests;
