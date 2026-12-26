//! Choice of the look: the light and the dark appearance and the accent color.

use std::rc::Rc;

use cranpose::prelude::*;

use crate::controls::{Group, GroupRow, Separator};
use crate::theme::{
    Accent, Appearance, DesktopLook, accent_color, palette, palette_of, radius, size, space, strong, text,
};
use crate::wallpaper;

const PICTURE: (f32, f32) = (112.0, 72.0);
const RING: f32 = 3.0;
const DOT: f32 = 18.0;

fn appearance_meta(appearance: Appearance) -> (&'static str, &'static str) {
    match appearance {
        Appearance::Dark => ("Dark", "look:dark"),
        Appearance::Light => ("Light", "look:light"),
    }
}

fn accent_meta(accent: Accent) -> (&'static str, &'static str) {
    match accent {
        Accent::Blue => ("Blue", "accent:blue"),
        Accent::Purple => ("Purple", "accent:purple"),
        Accent::Pink => ("Pink", "accent:pink"),
        Accent::Red => ("Red", "accent:red"),
        Accent::Orange => ("Orange", "accent:orange"),
        Accent::Yellow => ("Yellow", "accent:yellow"),
        Accent::Green => ("Green", "accent:green"),
        Accent::Graphite => ("Graphite", "accent:graphite"),
    }
}

/// Static display label and test tag for a desktop appearance mode.
pub fn appearance_labels(appearance: Appearance) -> (&'static str, &'static str) {
    appearance_meta(appearance)
}

/// Static display label and test tag for a desktop accent color.
pub fn accent_labels(accent: Accent) -> (&'static str, &'static str) {
    accent_meta(accent)
}

// Small desktop with one window in the colors of `appearance`.
fn draw_desktop(scope: &mut dyn DrawScope, appearance: Appearance, accent: Accent) {
    let p = palette_of(DesktopLook { appearance, accent });
    let area = |x: f32, y: f32, width: f32, height: f32| Rect { x, y, width, height };
    let mut fill = |rect: Rect, color: Color, corner: f32| {
        scope.draw_round_rect_at(rect, Brush::solid(color), CornerRadii::uniform(corner));
    };
    fill(area(0.0, 0.0, PICTURE.0, 6.0), p.menu_bar, 0.0);
    fill(area(17.0, 15.0, 82.0, 46.0), p.outline, 5.0);
    fill(area(18.0, 16.0, 80.0, 44.0), p.window, 4.0);
    fill(area(18.0, 24.0, 22.0, 32.0), p.sidebar, 0.0);
    for (at, color) in [p.light_close, p.light_minimize, p.light_zoom].into_iter().enumerate() {
        fill(area(22.0 + at as f32 * 6.0, 19.0, 3.5, 3.5), color, 1.75);
    }
    fill(area(45.0, 28.0, 48.0, 6.0), p.accent, 2.0);
    for (at, width) in [40.0, 46.0, 30.0].into_iter().enumerate() {
        fill(area(45.0, 38.0 + at as f32 * 6.0, width, 2.5), p.label_tertiary, 1.0);
    }
}

#[composable]
fn LookCard(appearance: Appearance, accent: Accent, selected: bool, on_select: impl Fn() + 'static) {
    let p = palette();
    let (name, tag) = appearance_meta(appearance);
    let picture = remember(|| {
        let (width, height) = (PICTURE.0 as u32 * 2, PICTURE.1 as u32 * 2);
        Rc::new(ImageBitmap::from_rgba8(width, height, wallpaper::render(appearance, width, height)).ok())
    })
    .with(Rc::clone);
    let on_select = Rc::new(on_select);
    Column(
        Modifier::empty(),
        ColumnSpec::default()
            .vertical_arrangement(LinearArrangement::spaced_by(space::XS))
            .horizontal_alignment(HorizontalAlignment::CenterHorizontally),
        move || {
            let on_select = Rc::clone(&on_select);
            let picture = Rc::clone(&picture);
            let ring = if selected { p.accent } else { Color::TRANSPARENT };
            Button(
                Modifier::empty()
                    .test_tag(tag)
                    .content_description(name)
                    .semantics(move |c| c.selected = Some(selected))
                    .size_points(PICTURE.0 + 2.0 * RING, PICTURE.1 + 2.0 * RING)
                    .border(RING, ring, RoundedCornerShape::uniform(radius::GROUP))
                    .padding(RING),
                ButtonSpec::default(),
                move || on_select(),
                move || {
                    let picture = Rc::clone(&picture);
                    Box(
                        Modifier::empty()
                            .size_points(PICTURE.0, PICTURE.1)
                            .rounded_corners(radius::GROUP - RING)
                            .clip_to_bounds()
                            .draw_behind(move |scope| {
                                if let Some(picture) = picture.as_ref().clone() {
                                    let area = Rect { x: 0.0, y: 0.0, width: PICTURE.0, height: PICTURE.1 };
                                    scope.draw_image_at(area, picture, 1.0, None);
                                }
                                draw_desktop(scope, appearance, accent);
                            }),
                        BoxSpec::default(),
                        || {},
                    );
                },
            );
            let style = if selected { strong(p.label, size::CAPTION) } else { text(p.label_secondary, size::CAPTION) };
            Text(name, Modifier::empty(), style);
        },
    );
}

#[composable]
fn AccentDot(
    accent: Accent,
    current_appearance: Appearance,
    outline: Color,
    selected: bool,
    on_select: impl Fn() + 'static,
) {
    let (name, tag) = accent_meta(accent);
    let color = accent_color(accent, current_appearance);
    let mark = palette_of(DesktopLook { appearance: current_appearance, accent }).on_accent;
    Button(
        Modifier::empty()
            .test_tag(tag)
            .content_description(name)
            .semantics(move |c| c.selected = Some(selected))
            .size_points(DOT + 6.0, DOT + 6.0)
            .rounded_corners(radius::PILL)
            .draw_behind(move |scope| {
                let center = Point::new(DOT * 0.5 + 3.0, DOT * 0.5 + 3.0);
                scope.draw_circle(Brush::solid(outline), center, DOT * 0.5 + 0.75);
                scope.draw_circle(Brush::solid(color), center, DOT * 0.5);
                if selected {
                    scope.draw_circle(Brush::solid(mark), center, 3.5);
                }
            }),
        ButtonSpec::default(),
        move || on_select(),
        || {},
    );
}

/// Page of System Settings with the appearance and the accent color.
#[composable]
pub fn LookPicker(look: DesktopLook, on_change: impl Fn(DesktopLook) + 'static) {
    let on_change: Rc<dyn Fn(DesktopLook)> = Rc::new(on_change);
    let current_appearance = crate::theme::appearance();
    let outline = palette().outline;
    Group(move || {
        let change = Rc::clone(&on_change);
        GroupRow("Appearance".into(), "The wallpaper follows it.".into(), move || {
            for appearance in Appearance::ALL {
                let change = Rc::clone(&change);
                LookCard(appearance, look.accent, look.appearance == appearance, move || {
                    change(DesktopLook { appearance, ..look });
                });
            }
        });
        Separator(0.0);
        let change = Rc::clone(&on_change);
        GroupRow("Accent Color".into(), accent_meta(look.accent).0.into(), move || {
            Row(Modifier::empty(), RowSpec::default(), {
                let change = Rc::clone(&change);
                move || {
                    for accent in Accent::ALL {
                        let change = Rc::clone(&change);
                        AccentDot(accent, current_appearance, outline, look.accent == accent, move || {
                            change(DesktopLook { accent, ..look });
                        });
                    }
                }
            });
        });
    });
}
