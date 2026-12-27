//! Messages of programs and of the desktop: the list of the last ones and the banner of a new one.

use std::cell::RefCell;
use std::rc::Rc;

use cranpose::prelude::*;

use crate::controls::{
    Action, ButtonKind, CachedText, EmptyStateStr, IconButtonWithMod, LabelAnnotated,
    PushButtonStr, PushButtonWithMod, RcAppIconView, Separator,
};
use crate::files::push_u64;
use crate::icons::{AppIcon, Symbol};
use crate::shell::{RoundSymbol, text_width};
use crate::theme::{metric, palette, radius, size, space, strong, text};

pub const WIDTH: f32 = 380.0;
const ICON: f32 = 32.0;
const PICTURE: f32 = 44.0;
const BANNER_LINES: usize = 3;
const LIST_LINES: usize = 8;

/// Appends `<prefix><id>` directly into `out` without clearing existing content or invoking `std::fmt`.
pub fn append_notice_tag_into(prefix: &str, id: u64, out: &mut String) {
    out.reserve(prefix.len() + 20);
    out.push_str(prefix);
    push_u64(out, id);
}

/// Formats `<prefix><id>` into `out` reusing `out`'s buffer without `std::fmt`.
pub fn notice_tag_into(prefix: &str, id: u64, out: &mut String) {
    out.clear();
    append_notice_tag_into(prefix, id, out);
}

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

#[derive(Clone)]
enum NoticeRef {
    Single(Rc<NoticeText>),
    Panel(Rc<[NoticeText]>, usize),
}

impl PartialEq for NoticeRef {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Single(a), Self::Single(b)) if Rc::ptr_eq(a, b) => true,
            (Self::Panel(a, i), Self::Panel(b, j)) if i == j && Rc::ptr_eq(a, b) => true,
            _ => self.get() == other.get(),
        }
    }
}

impl NoticeRef {
    fn get(&self) -> &NoticeText {
        match self {
            Self::Single(n) => n,
            Self::Panel(list, i) => &list[*i],
        }
    }
}

#[composable]
fn NoticeBody(notice_ref: NoticeRef, lines: usize) {
    let text_cache = remember(|| {
        RefCell::new((
            CachedText::new(),
            CachedText::new(),
            CachedText::new(),
            CachedText::new(),
        ))
    });
    let (name_text, time_text, title_text, body_text) = text_cache.with(|cell| {
        let n = notice_ref.get();
        let mut slot = cell.borrow_mut();
        (
            slot.0.update_str(&n.name),
            slot.1.update_str(&n.time),
            slot.2.update_str(&n.title),
            slot.3.update_str(&n.text),
        )
    });
    let icon_cache = remember(|| RefCell::new(Option::<Rc<AppIcon>>::None));
    let letter_icon = {
        let n = notice_ref.get();
        if n.own {
            None
        } else {
            Some(icon_cache.with(|cell| {
                let mut slot = cell.borrow_mut();
                match slot.as_ref() {
                    Some(cached)
                        if matches!(cached.as_ref(), AppIcon::Letter(prev) if prev == &n.name) =>
                    {
                        Rc::clone(cached)
                    }
                    _ => {
                        let rc = Rc::new(AppIcon::Letter(n.name.clone()));
                        *slot = Some(Rc::clone(&rc));
                        rc
                    }
                }
            }))
        }
    };
    let files_tag_buf =
        remember(|| Rc::new(RefCell::new(String::with_capacity(32)))).with(Rc::clone);
    let files_label = remember(|| RefCell::new(CachedText::new()))
        .with(|cell| cell.borrow_mut().update_str("Show in Files"));
    Row(
        Modifier::empty()
            .fill_max_width()
            .padding_symmetric(space::M, 10.0),
        RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(space::M)),
        move || {
            let notice = notice_ref.get();
            if notice.own {
                RoundSymbol(Symbol::Info, true, ICON);
            } else if let Some(icon) = letter_icon.as_ref() {
                RcAppIconView(Rc::clone(icon), ICON, None);
            }
            let col_ref = notice_ref.clone();
            let (name_text, time_text, title_text, body_text, files_tag_buf, files_label) = (
                name_text.clone(),
                time_text.clone(),
                title_text.clone(),
                body_text.clone(),
                Rc::clone(&files_tag_buf),
                files_label.clone(),
            );
            Column(
                Modifier::empty().weight(1.0),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(2.0)),
                move || {
                    let p = palette();
                    let col_notice = col_ref.get();
                    let (name_text, time_text) = (name_text.clone(), time_text.clone());
                    Row(
                        Modifier::empty().fill_max_width(),
                        RowSpec::default(),
                        move || {
                            LabelAnnotated(
                                name_text.clone(),
                                text(p.label_secondary, size::CAPTION),
                                Modifier::empty().weight(1.0),
                            );
                            LabelAnnotated(
                                time_text.clone(),
                                text(p.label_secondary, size::CAPTION),
                                Modifier::empty(),
                            );
                        },
                    );
                    if !title_text.text().is_empty() {
                        LabelAnnotated(
                            title_text.clone(),
                            strong(p.label, size::BODY),
                            Modifier::empty(),
                        );
                    }
                    if !body_text.text().is_empty() {
                        BasicText(
                            body_text.clone(),
                            Modifier::empty(),
                            text(p.label, size::BODY),
                            TextOverflow::Ellipsis,
                            true,
                            lines,
                            1,
                        );
                    }
                    if let Some(show) = col_notice.show_files.clone() {
                        let tag_mod = {
                            let mut buf = files_tag_buf.borrow_mut();
                            notice_tag_into("notice:files:", col_notice.id, &mut buf);
                            Modifier::empty().test_tag(buf.as_str())
                        };
                        Spacer(Modifier::empty().height(space::XS));
                        PushButtonWithMod(
                            tag_mod,
                            files_label.clone(),
                            ButtonKind::Normal,
                            true,
                            move || show.run(),
                        );
                    }
                },
            );
            if let Some(picture) = notice.picture.clone() {
                Image(
                    Painter::from_bitmap(picture),
                    None,
                    Modifier::empty()
                        .size_points(PICTURE, PICTURE)
                        .rounded_corners(radius::ROW)
                        .clip_to_bounds(),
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
fn NoticeButton(prefix: &'static str, notice_ref: NoticeRef, lines: usize, modifier: Modifier) {
    let tag_buf = remember(|| RefCell::new(String::with_capacity(32)));
    let id = notice_ref.get().id;
    let modifier = tag_buf.with(|cell| {
        let mut buf = cell.borrow_mut();
        notice_tag_into(prefix, id, &mut buf);
        modifier.fill_max_width().test_tag(buf.as_str())
    });
    match notice_ref.get().open.clone() {
        Some(open) => {
            Button(
                modifier,
                ButtonSpec::default(),
                move || open.run(),
                move || NoticeBody(notice_ref.clone(), lines),
            );
        }
        None => {
            Box(modifier, BoxSpec::default(), move || {
                NoticeBody(notice_ref.clone(), lines)
            });
        }
    }
}

/// Height of the banner for this message. The banner is `WIDTH` wide.
pub fn banner_height(notice: &NoticeText) -> f32 {
    let picture = if notice.picture.is_some() {
        PICTURE + space::M
    } else {
        0.0
    };
    let width = WIDTH - 2.0 * space::M - ICON - space::M - picture - metric::CONTROL_H;
    let cap = banner_lines(notice);
    let mut wrapped = 0usize;
    for line in notice.text.lines() {
        wrapped += (text_width(line, size::BODY) / width) as usize + 1;
        if wrapped >= cap {
            wrapped = cap;
            break;
        }
    }
    let lines = wrapped + usize::from(!notice.title.is_empty());
    let button = if notice.show_files.is_some() {
        metric::CONTROL_H + space::XS + 4.0
    } else {
        0.0
    };
    let text = 38.0 + 18.0 * lines as f32 + button;
    text.max(20.0 + picture)
}

/// Content of the banner of a new message.
#[composable]
pub fn NoticeBanner(notice: NoticeText, hide: Action) {
    let notice = Rc::new(notice);
    let hide_tag_buf =
        remember(|| Rc::new(RefCell::new(String::with_capacity(32)))).with(Rc::clone);
    Row(
        Modifier::empty().fill_max_size(),
        RowSpec::default(),
        move || {
            let id = notice.id;
            let hide = hide.clone();
            NoticeButton(
                "notice:banner:",
                NoticeRef::Single(Rc::clone(&notice)),
                banner_lines(&notice),
                Modifier::empty().weight(1.0),
            );
            let hide_mod = {
                let mut buf = hide_tag_buf.borrow_mut();
                notice_tag_into("notice:hide:", id, &mut buf);
                Modifier::empty()
                    .test_tag(buf.as_str())
                    .content_description("Hide")
            };
            IconButtonWithMod(hide_mod, Symbol::Close, false, true, move || hide.run());
        },
    );
}

/// Content of the panel with the last messages. The newest one is the first.
#[composable]
pub fn NoticePanel(notices: Vec<NoticeText>, clear: Action) {
    let scroll = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let notices: Rc<[NoticeText]> = Rc::from(notices);
    Column(
        Modifier::empty().fill_max_size(),
        ColumnSpec::default(),
        move || {
            let clear = clear.clone();
            let any = !notices.is_empty();
            Row(
                Modifier::empty()
                    .fill_max_width()
                    .height(48.0)
                    .padding_symmetric(space::M, 0.0),
                RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    BasicText(
                        "Messages",
                        Modifier::empty().weight(1.0),
                        strong(palette().label, size::HEADING),
                        TextOverflow::Ellipsis,
                        false,
                        1,
                        1,
                    );
                    let clear = clear.clone();
                    if any {
                        PushButtonStr(
                            "notices:clear",
                            "Clear",
                            ButtonKind::Normal,
                            true,
                            move || clear.run(),
                        );
                    }
                },
            );
            Separator(0.0);
            if any {
                let notices = Rc::clone(&notices);
                Column(
                    Modifier::empty()
                        .fill_max_width()
                        .weight(1.0)
                        .vertical_scroll(scroll, false),
                    ColumnSpec::default(),
                    move || {
                        for at in 0..notices.len() {
                            if at > 0 {
                                Separator(space::M);
                            }
                            NoticeButton(
                                "notice:",
                                NoticeRef::Panel(Rc::clone(&notices), at),
                                LIST_LINES,
                                Modifier::empty(),
                            );
                        }
                    },
                );
            } else {
                let detail = "The last messages of programs and of CranOS stay here.";
                EmptyStateStr(Symbol::Bell, "No Messages", detail, || {});
            }
        },
    );
}
