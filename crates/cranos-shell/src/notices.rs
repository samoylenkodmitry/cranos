//! Messages of programs and of the desktop: the list of the last ones and the banner of a new one.

use std::rc::Rc;

use cranpose::prelude::*;

use crate::controls::{Action, ButtonKind, EmptyState, IconButton, Label, PushButton, Separator};
use crate::icons::{AppIcon, AppIconView, Symbol};
use crate::shell::{RoundSymbol, text_width};
use crate::theme::{metric, palette, radius, size, space, strong, text};

pub const WIDTH: f32 = 380.0;
const ICON: f32 = 32.0;
const PICTURE: f32 = 44.0;
const BANNER_LINES: usize = 3;
const LIST_LINES: usize = 8;

// A banner of the desktop shows its whole text. A program cannot cover the screen with a long one.
fn banner_lines(notice: &NoticeText) -> usize {
    if notice.own { LIST_LINES } else { BANNER_LINES }
}

/// One message. The name and the icon come from the desktop. The title, the text and the picture
/// come from the program.
#[derive(Clone, PartialEq)]
pub struct NoticeText {
    pub id: u64,
    pub name: String,
    /// `true` for a message of the desktop itself.
    pub own: bool,
    pub time: String,
    pub title: String,
    pub text: String,
    pub picture: Option<ImageBitmap>,
    /// Brings the program to the front. `None` when it ended.
    pub open: Option<Action>,
    /// Opens Files at the disk that the message names.
    pub show_files: Option<Action>,
}

#[composable]
fn NoticeBody(notice: Rc<NoticeText>, lines: usize) {
    Row(
        Modifier::empty().fill_max_width().padding_symmetric(space::M, 10.0),
        RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(space::M)),
        move || {
            let notice = Rc::clone(&notice);
            if notice.own {
                RoundSymbol(Symbol::Info, true, ICON);
            } else {
                AppIconView(AppIcon::Letter(notice.name.clone()), ICON, String::new());
            }
            let col_notice = Rc::clone(&notice);
            Column(
                Modifier::empty().weight(1.0),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(2.0)),
                move || {
                    let p = palette();
                    let row_notice = Rc::clone(&col_notice);
                    Row(Modifier::empty().fill_max_width(), RowSpec::default(), move || {
                        Label(row_notice.name.clone(), text(p.label_secondary, size::CAPTION), Modifier::empty().weight(1.0));
                        Label(row_notice.time.clone(), text(p.label_secondary, size::CAPTION), Modifier::empty());
                    });
                    if !col_notice.title.is_empty() {
                        Label(col_notice.title.clone(), strong(p.label, size::BODY), Modifier::empty());
                    }
                    if !col_notice.text.is_empty() {
                        BasicText(
                            col_notice.text.clone(),
                            Modifier::empty(),
                            text(p.label, size::BODY),
                            TextOverflow::Ellipsis,
                            true,
                            lines,
                            1,
                        );
                    }
                    if let Some(show) = col_notice.show_files.clone() {
                        let id = col_notice.id;
                        Spacer(Modifier::empty().height(space::XS));
                        PushButton(format!("notice:files:{id}"), "Show in Files".into(), ButtonKind::Normal, true, move || show.run());
                    }
                },
            );
            if let Some(picture) = notice.picture.clone() {
                Image(
                    Painter::from_bitmap(picture),
                    None,
                    Modifier::empty().size_points(PICTURE, PICTURE).rounded_corners(radius::ROW).clip_to_bounds(),
                    Alignment::CENTER,
                    ContentScale::Fit,
                    1.0,
                    None,
                );
            }
        },
    );
}

// A message that a click can open.
#[composable]
fn NoticeButton(tag: String, notice: Rc<NoticeText>, lines: usize, modifier: Modifier) {
    let modifier = modifier.fill_max_width().test_tag(tag);
    match notice.open.clone() {
        Some(open) => {
            Button(modifier, ButtonSpec::default(), move || open.run(), move || NoticeBody(Rc::clone(&notice), lines));
        }
        None => {
            Box(modifier, BoxSpec::default(), move || NoticeBody(Rc::clone(&notice), lines));
        }
    }
}

/// Height of the banner for this message. The banner is `WIDTH` wide.
pub fn banner_height(notice: &NoticeText) -> f32 {
    let picture = if notice.picture.is_some() { PICTURE + space::M } else { 0.0 };
    let width = WIDTH - 2.0 * space::M - ICON - space::M - picture - metric::CONTROL_H;
    let wrapped: usize = notice
        .text
        .lines()
        .map(|line| (text_width(line, size::BODY) / width) as usize + 1)
        .sum();
    let lines = wrapped.min(banner_lines(notice)) + usize::from(!notice.title.is_empty());
    let button = if notice.show_files.is_some() { metric::CONTROL_H + space::XS + 4.0 } else { 0.0 };
    let text = 38.0 + 18.0 * lines as f32 + button;
    text.max(20.0 + picture)
}

/// Content of the banner of a new message.
#[composable]
pub fn NoticeBanner(notice: NoticeText, hide: Action) {
    let notice = Rc::new(notice);
    Row(Modifier::empty().fill_max_size(), RowSpec::default(), move || {
        let id = notice.id;
        let hide = hide.clone();
        NoticeButton(format!("notice:banner:{id}"), Rc::clone(&notice), banner_lines(&notice), Modifier::empty().weight(1.0));
        IconButton(format!("notice:hide:{id}"), "Hide".into(), Symbol::Close, false, true, move || hide.run());
    });
}

/// Content of the panel with the last messages. The newest one is the first.
#[composable]
pub fn NoticePanel(notices: Vec<NoticeText>, clear: Action) {
    let scroll = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let notices: Rc<[Rc<NoticeText>]> = notices.into_iter().map(Rc::new).collect();
    Column(Modifier::empty().fill_max_size(), ColumnSpec::default(), move || {
        let clear = clear.clone();
        let any = !notices.is_empty();
        Row(
            Modifier::empty().fill_max_width().height(48.0).padding_symmetric(space::M, 0.0),
            RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
            move || {
                Label("Messages".into(), strong(palette().label, size::HEADING), Modifier::empty().weight(1.0));
                let clear = clear.clone();
                if any {
                    PushButton("notices:clear".into(), "Clear".into(), ButtonKind::Normal, true, move || clear.run());
                }
            },
        );
        Separator(0.0);
        if any {
            let notices = Rc::clone(&notices);
            Column(
                Modifier::empty().fill_max_width().weight(1.0).vertical_scroll(scroll, false),
                ColumnSpec::default(),
                move || {
                    for (at, notice) in notices.iter().enumerate() {
                        if at > 0 {
                            Separator(space::M);
                        }
                        let tag = format!("notice:{}", notice.id);
                        NoticeButton(tag, Rc::clone(notice), LIST_LINES, Modifier::empty());
                    }
                },
            );
        } else {
            let detail = "The last messages of programs and of CranOS stay here.";
            EmptyState(Symbol::Bell, "No Messages".into(), detail.into(), || {});
        }
    });
}
