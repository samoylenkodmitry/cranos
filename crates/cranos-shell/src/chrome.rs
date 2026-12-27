//! Surface and title bar of every window, for built-in apps, native apps and guest windows.

use std::cell::RefCell;
use std::rc::Rc;

use cranpose::prelude::*;
use cranpose::{WindowConfig, WindowModifierExt, WindowResizeDirection, WindowState};

use crate::controls::{Action, CachedText, LabelAnnotated, hover};
use crate::theme::{metric, palette, radius, size, space, strong, text};

std::thread_local! {
    static ZOOM_PATH: RefCell<Path> = RefCell::new(Path::new());
}

fn draw_zoom_triangles(
    scope: &mut dyn DrawScope,
    cx: f32,
    cy: f32,
    corner: f32,
    reach: f32,
    ink_color: Color,
) {
    let at = |dx: f32, dy: f32| Point::new(cx + dx, cy + dy);
    let mut draw_with = |path: &mut Path| {
        for sign in [-1.0f32, 1.0] {
            path.reset();
            path.move_to(at(sign * corner, sign * corner));
            path.line_to(at(sign * reach, sign * corner));
            path.line_to(at(sign * corner, sign * reach));
            path.close();
            scope.draw_path(path, Brush::solid(ink_color), DrawStyle::Fill);
        }
    };
    ZOOM_PATH.with(|cell| {
        if let Ok(mut path) = cell.try_borrow_mut() {
            draw_with(&mut path);
        } else {
            let mut path = Path::new();
            draw_with(&mut path);
        }
    });
}

/// What the three round buttons do. A button without an action is gray.
#[derive(Clone, Default, PartialEq)]
pub struct LightActions {
    pub close: Option<Action>,
    pub minimize: Option<Action>,
    pub zoom: Option<Action>,
}

#[derive(Clone, Copy, PartialEq)]
enum Light {
    Close,
    Minimize,
    Zoom { maximized: bool },
}

impl Light {
    fn draw(self, scope: &mut dyn DrawScope, fill: Color, sign: bool) {
        let s = scope.size();
        let (cx, cy, r) = (s.width * 0.5, s.height * 0.5, metric::TRAFFIC_LIGHT * 0.5);
        let center = Point::new(cx, cy);
        scope.draw_circle(Brush::solid(fill), center, r);
        scope.draw_circle_stroked(
            Brush::solid(Color::from_rgb_u8(0, 0, 0).with_alpha(0.18)),
            center,
            r - 0.25,
            Stroke::new(0.5),
        );
        if !sign {
            return;
        }
        let ink_color = Color::from_rgb_u8(0, 0, 0).with_alpha(0.62);
        let stroke = Stroke::new(1.25).with_cap(StrokeCap::Round);
        let at = |dx: f32, dy: f32| Point::new(cx + dx, cy + dy);
        match self {
            Self::Close => {
                scope.draw_line(
                    Brush::solid(ink_color),
                    at(-2.3, -2.3),
                    at(2.3, 2.3),
                    stroke,
                );
                scope.draw_line(
                    Brush::solid(ink_color),
                    at(2.3, -2.3),
                    at(-2.3, 2.3),
                    stroke,
                );
            }
            Self::Minimize => {
                scope.draw_line(Brush::solid(ink_color), at(-3.0, 0.0), at(3.0, 0.0), stroke)
            }
            Self::Zoom { maximized } => {
                // Two triangles point to the corners, or to the center of a maximized window.
                let (corner, reach) = if maximized { (0.5, 3.6) } else { (2.9, -1.0) };
                draw_zoom_triangles(scope, cx, cy, corner, reach, ink_color);
            }
        }
    }
}

/// Close, minimize and zoom at the left edge of a title bar.
///
/// The signs appear while the pointer is over the group. The hover state is local, so the
/// window content keeps its composition.
#[composable]
pub fn TrafficLights(active: bool, maximized: bool, actions: LightActions) {
    let over = cranpose::rememberMutableStateOf(|| false);
    let shown = over.get();
    let p = palette();
    Row(
        Modifier::empty()
            .fill_max_height()
            .padding_each(space::S, 0.0, space::S, 0.0)
            .pointer_input((), move |scope| hover(scope, move |on| over.set(on))),
        RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            for (light, name, tag, color, run) in [
                (
                    Light::Close,
                    "Close",
                    "window:close",
                    p.light_close,
                    &actions.close,
                ),
                (
                    Light::Minimize,
                    "Minimize",
                    "window:minimize",
                    p.light_minimize,
                    &actions.minimize,
                ),
                (
                    Light::Zoom { maximized },
                    "Zoom",
                    "window:zoom",
                    p.light_zoom,
                    &actions.zoom,
                ),
            ] {
                let lit = run.is_some() && (active || shown);
                let fill = if lit { color } else { p.light_idle };
                let sign = shown && run.is_some();
                let mut spot = Modifier::empty()
                    .size_points(metric::TRAFFIC_PITCH, metric::TRAFFIC_PITCH)
                    .draw_behind(move |scope| light.draw(scope, fill, sign));
                if let Some(run) = run.clone() {
                    spot = spot
                        .test_tag(tag)
                        .content_description(name)
                        .clickable_with_indication(Indication::NONE, move |_| run.run());
                }
                Box(spot, BoxSpec::default(), || {});
            }
        },
    );
}

/// Adds position, limits and callbacks to the configuration of a window.
#[derive(Clone)]
pub struct WindowSetup(Rc<dyn Fn(WindowConfig) -> WindowConfig>);

impl WindowSetup {
    pub fn new(setup: impl Fn(WindowConfig) -> WindowConfig + 'static) -> Self {
        Self(Rc::new(setup))
    }
}

impl PartialEq for WindowSetup {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

/// Window of the desktop. The host draws its shadow and cuts its corners.
///
/// The configuration reads the position and the size of `state`. This composable is the only
/// reader. A moved window therefore composes its frame again and keeps its content.
#[composable]
pub fn WindowSurface(title: String, state: WindowState, setup: WindowSetup, content: Action) {
    let size = state.size();
    let config = (setup.0)(WindowConfig::borderless_for_state(title, state).with_shadow(true));
    Box(
        Modifier::empty()
            .window(config)
            .size_points(size.width, size.height),
        BoxSpec::default(),
        move || WindowBody(content.clone()),
    );
}

#[composable]
fn WindowBody(content: Action) {
    content.run();
}

/// State of a title bar.
#[derive(Clone)]
pub struct Bar {
    pub title: String,
    /// Gray text beside the title, for example a path.
    pub detail: String,
    pub active: bool,
    pub maximized: bool,
    pub actions: LightActions,
    /// Makes the free part of the bar move the window.
    pub drag: Modifier,
    /// Keeps the centered title clear of the controls on both sides.
    pub inset: f32,
}

/// Title bar with lights, a centered title and the window's own controls at the right.
#[composable(no_skip)]
pub fn TitleBar(height: f32, bar: Bar, trailing: impl Fn() + 'static) {
    let bundle = Rc::new((bar, trailing));
    TitleBarWith(height, bundle, |b| Some(&b.0), |b| (b.1)());
}

#[composable(no_skip)]
fn TitleBarWith<B: 'static>(
    height: f32,
    bundle: Rc<B>,
    bar_of: fn(&B) -> Option<&Bar>,
    run_trailing: fn(&B),
) {
    let p = palette();
    let Some(bar) = bar_of(&bundle) else {
        return;
    };
    let active = bar.active;
    let inset = bar.inset;
    let text_cache = remember(|| RefCell::new((CachedText::new(), CachedText::new())));
    let (title_text, detail_text) = text_cache.with(|cell| {
        let mut slot = cell.borrow_mut();
        let title = slot.0.update_str(&bar.title);
        let detail = if bar.detail.is_empty() {
            None
        } else {
            Some(slot.1.update_str(&bar.detail))
        };
        (title, detail)
    });
    Box(
        Modifier::empty()
            .fill_max_width()
            .height(height)
            .background(if active {
                p.title_bar
            } else {
                p.title_bar_inactive
            }),
        BoxSpec::default(),
        move || {
            let (title_text, detail_text) = (title_text.clone(), detail_text.clone());
            Row(
                Modifier::empty()
                    .fill_max_size()
                    .padding_symmetric(inset, 0.0),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::Center)
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    let ink = if active { p.label } else { p.label_tertiary };
                    LabelAnnotated(
                        title_text.clone(),
                        strong(ink, size::BODY),
                        Modifier::empty(),
                    );
                    if let Some(detail_text) = detail_text.as_ref() {
                        LabelAnnotated(
                            detail_text.clone(),
                            text(
                                if active {
                                    p.label_secondary
                                } else {
                                    p.label_tertiary
                                },
                                size::CAPTION,
                            ),
                            Modifier::empty().padding_each(space::S, 0.0, 0.0, 0.0),
                        );
                    }
                },
            );
            let bar_ctl = Rc::clone(&bundle);
            Row(
                Modifier::empty().fill_max_size(),
                RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    let Some(bar) = bar_of(&bar_ctl) else {
                        return;
                    };
                    TrafficLights(active, bar.maximized, bar.actions.clone());
                    Box(
                        Modifier::empty()
                            .test_tag("window:title")
                            .weight(1.0)
                            .fill_max_height()
                            .then(bar.drag.clone()),
                        BoxSpec::default(),
                        || {},
                    );
                    let trailing = Rc::clone(&bar_ctl);
                    Row(
                        Modifier::empty().padding_each(0.0, 0.0, space::S, 0.0),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::spaced_by(6.0))
                            .vertical_alignment(VerticalAlignment::CenterVertically),
                        move || run_trailing(&trailing),
                    );
                },
            );
        },
    );
}

/// Body of a window: title bar, a line below it and the content.
///
/// `body` belongs to the whole window. It takes the focus when the user presses a button.
#[composable(no_skip)]
pub fn FramedBody(
    height: f32,
    bar: Option<Bar>,
    fill: Color,
    body: Modifier,
    trailing: impl Fn() + 'static,
    content: impl Fn() + 'static,
) {
    let corner = corner(bar.as_ref().is_some_and(|bar| bar.maximized));
    let has_bar = bar.is_some();
    let bundle = Rc::new((bar, trailing, content));
    Box(
        body.fill_max_size().background(fill),
        BoxSpec::default(),
        move || {
            let bundle = Rc::clone(&bundle);
            Column(
                Modifier::empty().fill_max_size(),
                ColumnSpec::default(),
                move || {
                    if has_bar {
                        TitleBarWith(height, Rc::clone(&bundle), |b| b.0.as_ref(), |b| (b.1)());
                        Box(
                            Modifier::empty()
                                .fill_max_width()
                                .height(1.0)
                                .background(palette().separator),
                            BoxSpec::default(),
                            || {},
                        );
                    }
                    let content = Rc::clone(&bundle);
                    Box(
                        Modifier::empty()
                            .fill_max_width()
                            .weight(1.0)
                            .clip_to_bounds(),
                        BoxSpec::default(),
                        move || (content.2)(),
                    );
                },
            );
            WindowEdge(corner);
        },
    );
}

/// Line around a window, over its content. The host cuts the corners outside the line.
#[composable]
pub fn WindowEdge(corner: f32) {
    Box(
        Modifier::empty().fill_max_size().border(
            1.0,
            palette().outline,
            RoundedCornerShape::uniform(corner),
        ),
        BoxSpec::default(),
        || {},
    );
}

/// Computes the 8 resize handle rectangles `(x, y, width, height, direction)` for a window of
/// size `(w, h)` with zero heap allocations.
#[inline]
pub const fn resize_edge_rects(w: f32, h: f32) -> [(f32, f32, f32, f32, WindowResizeDirection); 8] {
    const EDGE: f32 = 4.0;
    const CORNER: f32 = 10.0;
    const GRIP: f32 = 18.0;
    [
        (
            CORNER,
            0.0,
            w - 2.0 * CORNER,
            EDGE,
            WindowResizeDirection::North,
        ),
        (
            CORNER,
            h - EDGE,
            w - CORNER - GRIP,
            EDGE,
            WindowResizeDirection::South,
        ),
        (
            0.0,
            CORNER,
            EDGE,
            h - 2.0 * CORNER,
            WindowResizeDirection::West,
        ),
        (
            w - EDGE,
            CORNER,
            EDGE,
            h - CORNER - GRIP,
            WindowResizeDirection::East,
        ),
        (0.0, 0.0, CORNER, CORNER, WindowResizeDirection::NorthWest),
        (w - 8.0, 0.0, 8.0, 8.0, WindowResizeDirection::NorthEast),
        (
            0.0,
            h - CORNER,
            CORNER,
            CORNER,
            WindowResizeDirection::SouthWest,
        ),
        (
            w - GRIP,
            h - GRIP,
            GRIP,
            GRIP,
            WindowResizeDirection::SouthEast,
        ),
    ]
}

/// Places at the edges of a window that change its size. It is the only reader of the size
/// besides `WindowSurface`.
#[composable]
pub fn ResizeEdges(state: WindowState) {
    let Size {
        width: w,
        height: h,
    } = state.size();
    for (x, y, width, height, direction) in resize_edge_rects(w, h) {
        if width > 0.0 && height > 0.0 {
            Box(
                Modifier::empty()
                    .absolute_offset(x, y)
                    .size_points(width, height)
                    .window_resize_area(direction),
                BoxSpec::default(),
                || {},
            );
        }
    }
}

/// Corner radius of a window. A maximized window fills its space.
#[inline]
pub fn corner(maximized: bool) -> f32 {
    if maximized { 0.0 } else { radius::WINDOW }
}
