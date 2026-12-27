//! Calendar of the menu bar: the date, the time zone and one month.

use std::cell::RefCell;
use std::rc::Rc;

use cranos_runtime::time_zone::{DateTime, Month};
use cranpose::prelude::*;

use crate::controls::{ButtonKind, CachedText, IconButton, LabelAnnotated, PushButton};
use crate::icons::Symbol;
use crate::theme::{metric, palette, radius, size, space, strong, text};

const CELL_W: f32 = 34.0;
const CELL_H: f32 = 26.0;
const WEEKS: u8 = 6;
const LINE_H: f32 = 18.0;
/// Size of the calendar with its padding. Each month has the same size, so the arrows stay in
/// their place.
pub const WIDTH: f32 = 7.0 * CELL_W + 2.0 * space::M;
pub const HEIGHT: f32 = 2.0 * space::M
    + 2.0 * LINE_H
    + 2.0 * metric::CONTROL_H
    + (WEEKS as f32 + 1.0) * CELL_H
    + 4.0 * space::S;

const DAY_LABELS: [&str; 32] = [
    "", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16",
    "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31",
];

/// Static label for an optional calendar day (`1..=31`), or `""` when empty.
pub fn day_label(day: Option<u8>) -> &'static str {
    day.and_then(|d| DAY_LABELS.get(usize::from(d)).copied())
        .unwrap_or("")
}

/// Computes the 6x7 day grid for `page` with zero heap allocations.
pub fn month_grid(page: Month) -> [Option<u8>; 42] {
    let lead = page.lead();
    let days = page.days();
    core::array::from_fn(|place| {
        ((place as u8) + 1)
            .checked_sub(lead)
            .filter(|day| (1..=days).contains(day))
    })
}

/// Formats `now.long_date()` and `page.title()` into caller-reused buffers with zero allocations.
pub fn format_calendar_header_into(
    now: DateTime,
    page: Month,
    date_out: &mut String,
    title_out: &mut String,
) {
    now.write_long_date(date_out);
    page.write_title(title_out);
}

#[composable]
fn Cell(value: &'static str, ink: Color, fill: Color, bold: bool, tag: &'static str) {
    let place = Modifier::empty().size_points(CELL_W, CELL_H);
    Box(
        place,
        BoxSpec::default().content_alignment(Alignment::CENTER),
        move || {
            let mark = Modifier::empty()
                .size_points(CELL_H, CELL_H)
                .background(fill)
                .rounded_corners(radius::PILL);
            let mark = if tag.is_empty() {
                mark
            } else {
                mark.test_tag(tag)
            };
            Box(
                mark,
                BoxSpec::default().content_alignment(Alignment::CENTER),
                move || {
                    let style = if bold {
                        strong(ink, size::BODY)
                    } else {
                        text(ink, size::BODY)
                    };
                    Text(value, Modifier::empty(), style);
                },
            );
        },
    );
}

#[derive(Default)]
struct CalendarHeaderCache {
    last_key: Option<(DateTime, Month)>,
    date_buf: String,
    title_buf: String,
    date: CachedText,
    title: CachedText,
    zone: CachedText,
}

/// One month. `now` marks the present day. `zone` names the time zone.
#[composable]
pub fn Calendar(
    now: DateTime,
    zone: String,
    page: Month,
    on_page: impl Fn(Month) + 'static,
    on_settings: impl Fn() + 'static,
) {
    let on_page: Rc<dyn Fn(Month)> = Rc::new(on_page);
    let on_settings = Rc::new(on_settings);
    let header_cache = remember(|| RefCell::new(CalendarHeaderCache::default()));
    let (date_text, title_text, zone_text) = header_cache.with(|cell| {
        let c = &mut *cell.borrow_mut();
        if c.last_key != Some((now, page)) {
            format_calendar_header_into(now, page, &mut c.date_buf, &mut c.title_buf);
            let _ = c.date.update_str(&c.date_buf);
            let _ = c.title.update_str(&c.title_buf);
            c.last_key = Some((now, page));
        }
        let zone_text = c.zone.update_owned(zone);
        (c.date.clone_shared(), c.title.clone_shared(), zone_text)
    });
    let grid = month_grid(page);
    Column(
        Modifier::empty().fill_max_size().padding(space::M),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(space::S)),
        move || {
            let p = palette();
            let (date_text, zone_text) = (date_text.clone(), zone_text.clone());
            Column(
                Modifier::empty().fill_max_width(),
                ColumnSpec::default(),
                move || {
                    let line = Modifier::empty().fill_max_width().height(LINE_H);
                    LabelAnnotated(date_text.clone(), strong(p.label, size::BODY), line.clone());
                    LabelAnnotated(
                        zone_text.clone(),
                        text(p.label_secondary, size::CAPTION),
                        line,
                    );
                },
            );
            let (on_page, title_text) = (Rc::clone(&on_page), title_text.clone());
            Row(
                Modifier::empty().fill_max_width().height(metric::CONTROL_H),
                RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    LabelAnnotated(
                        title_text.clone(),
                        strong(p.label, size::BODY),
                        Modifier::empty().weight(1.0),
                    );
                    for (tag, name, symbol, to) in [
                        (
                            "calendar:previous",
                            "Previous Month",
                            Symbol::Left,
                            page.previous(),
                        ),
                        ("calendar:next", "Next Month", Symbol::Right, page.next()),
                    ] {
                        let on_page = Rc::clone(&on_page);
                        IconButton(tag.into(), name.into(), symbol, false, true, move || {
                            on_page(to)
                        });
                    }
                },
            );
            Column(
                Modifier::empty().fill_max_width(),
                ColumnSpec::default(),
                move || {
                    Row(Modifier::empty(), RowSpec::default(), move || {
                        for day in ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"] {
                            Cell(day, p.label_tertiary, Color::TRANSPARENT, false, "");
                        }
                    });
                    let same_month = page == now.month();
                    for week in 0..usize::from(WEEKS) {
                        Row(
                            Modifier::empty().height(CELL_H),
                            RowSpec::default(),
                            move || {
                                for &day in &grid[week * 7..week * 7 + 7] {
                                    let today = same_month && day == Some(now.day);
                                    let (ink, fill) = if today {
                                        (p.on_accent, p.accent)
                                    } else {
                                        (p.label, Color::TRANSPARENT)
                                    };
                                    Cell(
                                        day_label(day),
                                        ink,
                                        fill,
                                        today,
                                        if today { "calendar:today" } else { "" },
                                    );
                                }
                            },
                        );
                    }
                },
            );
            let on_settings = Rc::clone(&on_settings);
            PushButton(
                "calendar:settings".into(),
                "Date and Time Settings…".into(),
                ButtonKind::Normal,
                true,
                move || on_settings(),
            );
        },
    );
}
