//! Window of the Files app: places, toolbar, list, preview and path.
//!
//! The kernel reads the disks. This module only draws what it gets.

use std::rc::Rc;

use cranpose::prelude::*;

use crate::controls::{Action, ButtonKind, IconButton, Label, PopUpButton, PushButton, Separator, Sidebar, SidebarHeader, SidebarRow, TextField};
use crate::icons::{FileKind, FileIconView, Symbol, SymbolView};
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
}

/// Disk or folder in the sidebar.
#[derive(Clone, PartialEq)]
pub struct Place {
    pub tag: String,
    pub name: String,
    pub symbol: Symbol,
    pub selected: bool,
    pub open: Action,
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

/// Everything that the window shows.
#[derive(Clone, PartialEq)]
pub struct Browser {
    pub places: Vec<(&'static str, Vec<Place>)>,
    pub title: String,
    pub back: Option<Action>,
    pub forward: Option<Action>,
    pub up: Option<Action>,
    pub query: String,
    pub typing: bool,
    pub focus_query: Action,
    /// Menu with the actions of the folder.
    pub more: Action,
    pub items: Rc<[Item]>,
    /// Click on a row.
    pub pick: Pick,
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

/// Callback with the number of the row.
#[derive(Clone)]
pub struct Pick(Rc<dyn Fn(usize)>);

impl Pick {
    pub fn new(run: impl Fn(usize) + 'static) -> Self {
        Self(Rc::new(run))
    }
}

impl PartialEq for Pick {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

const ROW_H: f32 = 24.0;
const SIZE_W: f32 = 84.0;
const KIND_W: f32 = 110.0;
const PREVIEW_W: f32 = 264.0;
/// Below this width the preview leaves the window to the list.
const WIDE: f32 = 720.0;
/// A narrower list leaves the space of the kinds to the names.
const KIND_FROM: f32 = 420.0;

/// Folders of `path` below the disk with the name `root`, each with its own path.
///
/// The first entry is the disk itself. Its name stays empty because the caller knows it.
pub fn crumbs(path: &str, root: &str) -> Vec<(String, String)> {
    let mut out = vec![(String::new(), String::from(root))];
    let mut full = String::from(root.trim_end_matches('/'));
    for name in path.strip_prefix(root.trim_end_matches('/')).unwrap_or("").split('/').filter(|n| !n.is_empty()) {
        full.push('/');
        full.push_str(name);
        out.push((name.into(), full.clone()));
    }
    out
}

/// Size of a file as people read it.
pub fn bytes_text(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["bytes", "KB", "MB", "GB", "TB"];
    let (mut value, mut unit) = (bytes, 0);
    let mut tenths = 0;
    while value >= 1000 && unit + 1 < UNITS.len() {
        let next = (value * 10 + 500) / 1000;
        (value, tenths) = (next / 10, next % 10);
        unit += 1;
    }
    if unit < 2 || value >= 100 || tenths == 0 { format!("{value} {}", UNITS[unit]) } else { format!("{value}.{tenths} {}", UNITS[unit]) }
}

/// Files window. `width` is the width of its content.
#[composable]
pub fn BrowserView(state: Browser, width: f32, list_scroll: LazyListState, preview_scroll: ScrollState) {
    Row(Modifier::empty().fill_max_size(), RowSpec::default(), move || {
        let places = state.places.clone();
        Sidebar(metric::SIDEBAR_W, move || {
            for (header, places) in &places {
                if places.is_empty() {
                    continue;
                }
                SidebarHeader((*header).into());
                for place in places {
                    let open = place.open.clone();
                    SidebarRow(place.tag.clone(), place.symbol, None, place.name.clone(), place.selected, move || open.run());
                }
            }
        });
        let state = state.clone();
        Column(Modifier::empty().weight(1.0).fill_max_height(), ColumnSpec::default(), move || {
            Toolbar(state.clone(), if width < WIDE { 150.0 } else { 200.0 });
            Separator(0.0);
            let body = state.clone();
            Row(Modifier::empty().fill_max_width().weight(1.0), RowSpec::default(), move || {
                let list = Modifier::empty().weight(1.0).fill_max_height().background(palette().content);
                let preview = body.preview.clone();
                match (&body.search, preview) {
                    (_, Some(preview)) if body.reading => {
                        Reader(preview, body.stop_reading.clone(), list, preview_scroll);
                        return;
                    }
                    (Some(search), _) => SearchResult(search.clone(), body.stop_search.clone(), list),
                    (None, preview) => {
                        let preview = preview.filter(|_| width >= WIDE);
                        let taken = metric::SIDEBAR_W + if preview.is_some() { PREVIEW_W } else { 0.0 };
                        let kinds = width - taken >= KIND_FROM;
                        ItemList(Rc::clone(&body.items), kinds, body.pick.clone(), list, list_scroll);
                        if let Some(preview) = preview {
                            PreviewPane(preview, preview_scroll);
                        }
                    }
                }
            });
            Separator(0.0);
            PathBar(state.path.clone(), state.status.clone());
        });
    });
}

#[composable]
fn Toolbar(state: Browser, query_w: f32) {
    Row(
        Modifier::empty().fill_max_width().height(metric::TOOLBAR_H).background(palette().window).padding_symmetric(space::M, 0.0),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::XS))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let step = |tag: &str, name: &str, symbol, action: &Option<Action>| {
                let run = action.clone();
                IconButton(tag.into(), name.into(), symbol, false, run.is_some(), move || {
                    if let Some(run) = &run {
                        run.run();
                    }
                });
            };
            step("files:back", "Back", Symbol::Left, &state.back);
            step("files:forward", "Forward", Symbol::Right, &state.forward);
            step("files:up", "Enclosing folder", Symbol::Up, &state.up);
            Label(
                state.title.clone(),
                strong(palette().label, size::HEADING),
                Modifier::empty().weight(1.0).padding_symmetric(space::S, 0.0),
            );
            let more = state.more.clone();
            IconButton("files:more".into(), "Actions".into(), Symbol::More, false, true, move || more.run());
            let focus = state.focus_query.clone();
            TextField(
                "files:query".into(),
                Some(Symbol::Search),
                state.query.clone(),
                "Search".into(),
                state.typing,
                Modifier::empty().width(query_w),
                move || focus.run(),
            );
        },
    );
}

/// Names above the columns of the list.
#[composable]
fn ListHeader(kinds: bool) {
    let p = palette();
    Row(
        Modifier::empty().fill_max_width().height(ROW_H).padding_symmetric(space::M + space::S, 0.0),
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
fn ItemList(items: Rc<[Item]>, kinds: bool, pick: Pick, modifier: Modifier, scroll: LazyListState) {
    Column(modifier, ColumnSpec::default(), move || {
        ListHeader(kinds);
        Separator(space::M);
        if items.is_empty() {
            Empty("This folder shows no items.");
            return;
        }
        let (items, pick) = (Rc::clone(&items), pick.clone());
        LazyColumn(
            Modifier::empty().fill_max_width().weight(1.0).padding_symmetric(space::S, space::XS),
            scroll,
            LazyColumnSpec::default(),
            move |list| {
                let rows = Rc::clone(&items);
                list.items(LazyItems::new(items.len()), move |index| {
                    let pick = pick.clone();
                    if let Some(item) = rows.get(index) {
                        ItemRow(item.clone(), kinds, index % 2 == 1, move || (pick.0)(index));
                    }
                });
            },
        );
    });
}

#[composable]
fn ItemRow(item: Item, kinds: bool, odd: bool, on_click: impl Fn() + 'static) {
    let p = palette();
    let fill = match (item.selected, odd) {
        (true, _) => p.accent,
        (false, true) => p.group,
        (false, false) => Color::TRANSPARENT,
    };
    let (ink, faint) = if item.selected { (p.on_accent, p.on_accent) } else { (p.label, p.label_secondary) };
    let selected = item.selected;
    Button(
        Modifier::empty()
            .test_tag(format!("files:item:{}", item.name))
            .semantics(move |c| c.selected = Some(selected))
            .fill_max_width()
            .height(ROW_H)
            .background(fill)
            .rounded_corners(radius::CONTROL)
            .padding_symmetric(space::M, 0.0),
        ButtonSpec::default(),
        move || on_click(),
        move || {
            let item = item.clone();
            Row(
                Modifier::empty().fill_max_size(),
                RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    FileIconView(item.kind, 17.0);
                    Label(
                        item.name.clone(),
                        text(ink, size::BODY),
                        Modifier::empty().weight(1.0).padding_each(space::S, 0.0, space::S, 0.0),
                    );
                    let bytes = item.bytes.map_or_else(|| "--".into(), bytes_text);
                    Label(bytes, text(faint, size::CAPTION), Modifier::empty().width(SIZE_W));
                    if kinds {
                        Label(item.kind_name.into(), text(faint, size::CAPTION), Modifier::empty().width(KIND_W));
                    }
                },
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
            Text(message, Modifier::empty(), text(palette().label_secondary, size::BODY));
        },
    );
}

/// Bar above a search result or a file, with the button that brings the list back.
#[composable]
fn ContentBar(title: String, tag: &'static str, button: &'static str, leave: Action, trailing: impl Fn() + 'static) {
    let trailing = Rc::new(trailing);
    Row(
        Modifier::empty().fill_max_width().padding_symmetric(space::M, space::S),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            Label(title.clone(), strong(palette().label, size::BODY), Modifier::empty().weight(1.0));
            trailing();
            let leave = leave.clone();
            PushButton(tag.into(), button.into(), ButtonKind::Normal, true, move || leave.run());
        },
    );
}

#[composable]
fn SearchResult(search: Search, leave: Action, modifier: Modifier) {
    Column(modifier, ColumnSpec::default(), move || {
        let title = match &search {
            Search::Hits(hits) if hits.len() == 1 => "1 match".into(),
            Search::Hits(hits) => format!("{} matches", hits.len()),
            Search::NoIndex(_) => "Search".into(),
        };
        ContentBar(title, "files:list", "Show Folder", leave.clone(), || {});
        Separator(space::M);
        match &search {
            Search::NoIndex(build) => NoIndex(build.clone()),
            Search::Hits(hits) if hits.is_empty() => Empty("No indexed file contains these words."),
            Search::Hits(hits) => {
                let hits = Rc::clone(hits);
                LazyColumn(
                    Modifier::empty().fill_max_width().weight(1.0).padding_symmetric(space::S, space::XS),
                    rememberLazyListState(),
                    LazyColumnSpec::default(),
                    move |list| {
                        let rows = Rc::clone(&hits);
                        list.items(LazyItems::new(hits.len()), move |index| {
                            if let Some(hit) = rows.get(index) {
                                HitRow(hit.clone(), index);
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
            Text("The search reads an index in memory.", Modifier::empty(), text(p.label, size::BODY));
            Text("No folder has an index yet.", Modifier::empty(), text(p.label_secondary, size::CAPTION));
            let build = build.clone();
            PushButton("files:index".into(), "Index This Folder".into(), ButtonKind::Primary, true, move || build.run());
        },
    );
}

#[composable]
fn HitRow(hit: Hit, index: usize) {
    let p = palette();
    let open = hit.open.clone();
    Button(
        Modifier::empty()
            .test_tag(format!("files:hit:{index}"))
            .fill_max_width()
            .background(if index % 2 == 1 { p.group } else { Color::TRANSPARENT })
            .rounded_corners(radius::CONTROL)
            .padding_symmetric(space::M, space::S),
        ButtonSpec::default(),
        move || open.run(),
        move || {
            let hit = hit.clone();
            Column(
                Modifier::empty().fill_max_width(),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(2.0)),
                move || {
                    Label(hit.name.clone(), strong(p.label, size::BODY), Modifier::empty());
                    Label(hit.text.clone(), text(p.label, size::CAPTION), Modifier::empty());
                    Label(hit.place.clone(), text(p.label_secondary, size::SMALL), Modifier::empty());
                },
            );
        },
    );
}

/// Buttons that open the file.
#[composable]
fn OpenButtons(preview: Preview) {
    Row(
        Modifier::empty(),
        RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(space::S)),
        move || {
            let (open, other) = (preview.open.clone(), preview.other_apps.clone());
            PushButton("files:open".into(), "Open".into(), ButtonKind::Primary, true, move || open.run());
            PopUpButton("files:open-with".into(), "Open with".into(), preview.app.clone(), move || other.run());
        },
    );
}

/// A file over the full width of the window.
#[composable]
fn Reader(preview: Preview, leave: Action, modifier: Modifier, scroll: ScrollState) {
    Column(modifier, ColumnSpec::default(), move || {
        let file = preview.clone();
        ContentBar(preview.name.clone(), "files:list", "Show Folder", leave.clone(), move || {
            OpenButtons(file.clone());
        });
        Separator(0.0);
        let body = preview.text.clone();
        Column(
            Modifier::empty().fill_max_width().weight(1.0).vertical_scroll(scroll, false).padding(space::L),
            ColumnSpec::default(),
            move || {
                Text(body.clone(), Modifier::empty(), text(palette().label, size::BODY));
            },
        );
    });
}

#[composable]
fn PreviewPane(preview: Preview, scroll: ScrollState) {
    let p = palette();
    Column(
        Modifier::empty()
            .width(PREVIEW_W)
            .fill_max_height()
            .background(p.window)
            .draw_behind(move |scope| {
                let edge = Rect { x: 0.0, y: 0.0, width: 1.0, height: scope.size().height };
                scope.draw_rect_at(edge, Brush::solid(p.separator));
            })
            .vertical_scroll(scroll, false)
            .padding(space::L),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(space::S)),
        move || {
            let kind = preview.kind;
            Box(
                Modifier::empty().fill_max_width().height(104.0),
                BoxSpec::default().content_alignment(Alignment::CENTER),
                move || FileIconView(kind, 88.0),
            );
            Text(preview.name.clone(), Modifier::empty(), strong(p.label, size::HEADING));
            Text(preview.detail.clone(), Modifier::empty(), text(p.label_secondary, size::CAPTION));
            OpenButtons(preview.clone());
            if !preview.text.is_empty() {
                Separator(0.0);
                Text(preview.text.clone(), Modifier::empty(), text(p.label_secondary, size::CAPTION));
            }
        },
    );
}

/// Folders of the path at the bottom of the window, and the number of items.
#[composable]
fn PathBar(path: Vec<(String, Action)>, status: String) {
    let p = palette();
    Row(
        Modifier::empty().fill_max_width().height(metric::ROW_H).background(p.window).padding_symmetric(space::M, 0.0),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::XS))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let path = path.clone();
            Row(
                Modifier::empty().weight(1.0).clip_to_bounds(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::spaced_by(space::XS))
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    for (index, (name, open)) in path.iter().enumerate() {
                        if index > 0 {
                            SymbolView(Symbol::Right, 9.0, p.label_tertiary);
                        }
                        let (name, open) = (name.clone(), open.clone());
                        Button(
                            Modifier::empty().test_tag(format!("files:path:{index}")),
                            ButtonSpec::default(),
                            move || open.run(),
                            move || {
                                Text(name.clone(), Modifier::empty(), text(p.label_secondary, size::CAPTION));
                            },
                        );
                    }
                },
            );
            Text(status.clone(), Modifier::empty(), text(p.label_secondary, size::CAPTION));
        },
    );
}

#[cfg(test)]
mod tests {
    use super::{bytes_text, crumbs};

    #[test]
    fn a_path_splits_into_folders_that_open() {
        let of = |path, root| crumbs(path, root).into_iter().map(|(_, full)| full).collect::<Vec<_>>();
        assert_eq!(of("vol0:/", "vol0:/"), ["vol0:/"]);
        assert_eq!(of("vol0:/home/me", "vol0:/"), ["vol0:/", "vol0:/home", "vol0:/home/me"]);
        assert_eq!(of("/ntfs1/Users/", "/ntfs1/"), ["/ntfs1/", "/ntfs1/Users"]);
        assert_eq!(of("/ram", "/ram"), ["/ram"]);
        assert_eq!(crumbs("/data0/apps", "/data0/")[1].0, "apps");
    }

    #[test]
    fn sizes_read_like_a_file_list() {
        for (bytes, shown) in [
            (0, "0 bytes"), (999, "999 bytes"), (1000, "1 KB"), (1_499, "1 KB"), (524_288, "524 KB"),
            (999_999, "1 MB"), (26_330_624, "26.3 MB"), (4_000_000_000, "4 GB"), (1_500_000_000_000, "1.5 TB"),
        ] {
            assert_eq!(bytes_text(bytes), shown, "{bytes}");
        }
    }
}
