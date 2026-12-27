//! Frame of the windows that show a separate program: native apps, tasks and dialogs.

use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::kernel_policy_tail_hotpath::{compute_first_window_place, is_double_press_hit};
use cranos_shell::chrome::{
    Bar, FramedBody, LightActions, ResizeEdges, WindowSetup, WindowSurface,
};
use cranos_shell::controls::Action;
use cranos_shell::theme::palette;
use cranpose::{WindowModifierExt, WindowState, prelude::*};
use cranpose_foundation::PointerButton;
use cranpose_ui::{Point, Size};

use crate::desktop::{DOCK_AREA_H, TITLE_BAR_H, TOP_BAR_H};

/// Height of the title bar and the line below it.
pub const HEADER_H: f32 = TITLE_BAR_H + 1.0;

/// Smallest and largest size of a window, with its header.
#[derive(Clone, Copy, PartialEq)]
pub struct Limits {
    pub min: Size,
    pub max: Size,
}

pub struct AppWindow {
    /// Name of the surface. The window list and the tests use it.
    pub id: String,
    pub title: String,
    pub detail: String,
    pub state: WindowState,
    pub active: bool,
    /// A window without limits keeps its size.
    pub limits: Option<Limits>,
    pub on_close: Action,
    pub on_resized: Rc<dyn Fn(f32, f32)>,
    /// Half of the title bar width that its controls need.
    pub inset: f32,
}

fn work_area() -> Size {
    let (w, h) = crate::cranpose_services_host::screen_size();
    Size::new(w, h - TOP_BAR_H - DOCK_AREA_H)
}

/// First place of a window that wants to open at `step` from both screen edges. It stays
/// clear of the menu bar and the dock when it fits between them.
pub fn first_place(step: f32, width: f32, height: f32) -> Point {
    let area = work_area();
    let (x, y) =
        compute_first_window_place(step, width, height, area.width, area.height, TOP_BAR_H);
    Point::new(x, y)
}

/// Runs an action after two presses of the primary button within 400 ms. Both are at one place of the
/// screen, so a click after a pull of the window does not count.
pub fn on_double_press(modifier: Modifier, key: u64, run: Rc<dyn Fn()>) -> Modifier {
    modifier.pointer_input(key, move |scope| {
        let run = Rc::clone(&run);
        async move {
            scope
                .await_pointer_event_scope(|events| async move {
                    let mut last = None;
                    loop {
                        let ev = events.await_pointer_event().await;
                        if ev.kind == PointerEventKind::Down
                            && ev.buttons.contains(PointerButton::Primary)
                        {
                            let (now, pos) =
                                (crate::cpu::now_nanos(), crate::fb::live_cursor_pos());
                            let double = is_double_press_hit(last, now, pos);
                            last = (!double).then_some((now, pos));
                            if double {
                                run();
                            }
                        }
                    }
                })
                .await;
        }
    })
}

/// Window with a title bar. `body` belongs to the whole window, `trailing` to its title bar.
#[composable(no_skip)]
pub fn AppWindow(
    window: AppWindow,
    body: Modifier,
    trailing: impl Fn() + 'static,
    content: impl Fn() + 'static,
) {
    let AppWindow {
        id,
        title,
        detail,
        state,
        active,
        limits,
        on_close,
        on_resized,
        inset,
    } = window;
    // Place of the window before the zoom.
    let before = cranpose::rememberMutableStateOf(|| None::<(Option<Point>, Size)>);
    let maximized = before.get().is_some();

    let resized = Rc::clone(&on_resized);
    let close = on_close.clone();
    let setup = WindowSetup::new(move |config| {
        let (resized, close) = (Rc::clone(&resized), close.clone());
        let config = config
            .with_shadow(!maximized)
            .with_resizable(limits.is_some() && !maximized)
            .on_close_requested(move || close.run());
        match limits {
            Some(Limits { min, max }) => config
                .with_min_size(min.width, min.height)
                .with_max_size(max.width, max.height)
                .on_resized(move |w, h| resized(w, h)),
            None => config,
        }
    });
    let zoom = limits.map(|Limits { max, .. }| {
        Action::new(move || {
            let (position, size) = match before.get_non_reactive() {
                Some(place) => {
                    before.set(None);
                    place
                }
                None => {
                    before.set(Some((state.position(), state.size())));
                    let area = work_area();
                    let size = Size::new(area.width.min(max.width), area.height.min(max.height));
                    (
                        Some(Point::new((area.width - size.width) * 0.5, TOP_BAR_H)),
                        size,
                    )
                }
            };
            state.set_position(position);
            state.set_size(size);
            on_resized(size.width, size.height);
        })
    });
    let mut drag = Modifier::empty();
    if !maximized {
        drag = drag.window_drag_area(|| {}, || {});
    }
    if let Some(zoom) = zoom.clone() {
        drag = on_double_press(drag, u64::from(maximized), Rc::new(move || zoom.run()));
    }
    let bar = Bar {
        title,
        detail,
        active,
        maximized,
        actions: LightActions {
            close: Some(on_close),
            minimize: None,
            zoom,
        },
        drag,
        inset,
    };
    let (trailing, content) = (Rc::new(trailing), Rc::new(content));
    let body = Action::new(move || {
        let (trailing, content) = (Rc::clone(&trailing), Rc::clone(&content));
        FramedBody(
            TITLE_BAR_H,
            Some(bar.clone()),
            palette().window,
            body.clone(),
            move || trailing(),
            move || content(),
        );
        if limits.is_some() && !maximized {
            ResizeEdges(state);
        }
    });
    WindowSurface(id, state, setup, body);
}
