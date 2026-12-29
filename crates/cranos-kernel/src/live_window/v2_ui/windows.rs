use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::focus_contract::HostWindowId;
use cranos_runtime::kernel_60hz_livewin_gpu_hotpath::resolve_v2_display_title_into;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::is_dock_eligible_node;
use cranos_shell::chrome::{
    Bar, FramedBody, LightActions, ResizeEdges, WindowSetup, WindowSurface,
};
use cranos_shell::controls::Action;
use cranos_shell::theme::palette;
use cranpose::prelude::*;
use cranpose_ui::ImageBitmap;

use crate::app_window::on_double_press;
use crate::desktop::TITLE_BAR_H;
use crate::live_window::{
    V2_HOST_WINDOWS, bind_v2_window_state, close_v2_window, minimize_v2_windows,
    sync_v2_window_moved, sync_v2_window_resized, toggle_v2_window_maximize,
};
use crate::sync::SpinMutex;
use crate::ui::UiShared;

use super::picture::GuestPicture;

struct V2FrameSnapshot {
    host_id: HostWindowId,
    is_overlay: bool,
    is_dock_eligible: bool,
    resizable: bool,
    maximized: bool,
    fullscreen: bool,
    has_bar: bool,
    pos_x: f32,
    pos_y: f32,
    rect_w: f32,
    rect_h: f32,
    least_w: f32,
    least_h: f32,
    display_title: Arc<str>,
    bitmap: Option<ImageBitmap>,
}

static V2_VISIBLE_SCRATCH: SpinMutex<Vec<V2FrameSnapshot>> = SpinMutex::new(Vec::new());

/// Renders every mapped Wire ABI v2 guest window as an independent CranOS floating/CSD/popup window.
#[allow(non_snake_case)]
#[composable(no_skip)]
pub fn V2Windows(revision: u64, shared: Rc<RefCell<UiShared>>) {
    let _ = revision;
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let (mut wins, focused_id, layout_rev) = {
        let st = V2_HOST_WINDOWS.lock();
        if st.windows.iter().all(|w| w.is_hidden(rec_binding)) {
            return;
        }
        let mut wins = core::mem::take(&mut *V2_VISIBLE_SCRATCH.lock());
        wins.clear();
        wins.reserve(st.windows.len());
        for w in &st.windows {
            if !w.is_hidden(rec_binding) {
                let (pos_x, pos_y) = w.screen_pos();
                let (least_w, least_h) = w.least();
                let display_title = if !w.cached_display_title_arc.is_empty() {
                    Arc::clone(&w.cached_display_title_arc)
                } else if !w.cached_display_title.is_empty() {
                    Arc::from(w.cached_display_title.as_str())
                } else {
                    let mut dt = String::new();
                    resolve_v2_display_title_into(&w.title, &w.app_id, w.local_win_id, &mut dt);
                    Arc::from(dt.as_str())
                };
                wins.push(V2FrameSnapshot {
                    host_id: w.host_id,
                    is_overlay: w.is_overlay(),
                    is_dock_eligible: is_dock_eligible_node(&w.focus_node(None)),
                    resizable: w.resizable,
                    maximized: w.maximized,
                    fullscreen: w.fullscreen,
                    has_bar: w.bar() > 0.0,
                    pos_x,
                    pos_y,
                    rect_w: w.rect.w,
                    rect_h: w.rect.h,
                    least_w,
                    least_h,
                    display_title,
                    bitmap: w.bitmap.clone(),
                });
            }
        }
        (wins, st.focused, st.layout_rev)
    };
    for win in wins.drain(..) {
        let hid = win.host_id;
        let is_foc = focused_id == Some(hid);
        let sh = Rc::clone(&shared);
        key(hid.0, move || {
            V2GuestWindowFrame(win, is_foc, layout_rev, sh);
        });
    }
    if wins.capacity() <= 64 {
        let mut scratch = V2_VISIBLE_SCRATCH.lock();
        if scratch.capacity() < wins.capacity() {
            *scratch = wins;
        }
    }
}

#[allow(non_snake_case)]
#[composable(no_skip)]
fn V2GuestWindowFrame(
    win: V2FrameSnapshot,
    focused: bool,
    layout_rev: u64,
    shared: Rc<RefCell<UiShared>>,
) {
    let hid = win.host_id;
    let is_overlay = win.is_overlay;
    let win_state = rememberWindowStateAt(win.pos_x, win.pos_y, win.rect_w, win.rect_h);
    bind_v2_window_state(hid, win_state);
    let applied_rev = cranpose::rememberMutableStateOf(|| layout_rev);
    if applied_rev.get_non_reactive() != layout_rev {
        applied_rev.set(layout_rev);
        win_state.set_position(Some(Point::new(win.pos_x, win.pos_y)));
        win_state.set_size(Size::new(win.rect_w, win.rect_h));
    }

    let maximized = win.maximized;
    let fullscreen = win.fullscreen;
    let can_resize = !is_overlay && win.resizable && !maximized && !fullscreen;
    let least = (win.least_w, win.least_h);
    let sh_res = Rc::clone(&shared);
    let setup = WindowSetup::new(move |config| {
        let sh_res = Rc::clone(&sh_res);
        let config = config
            // The shadow that a program draws around its menu is outside of the picture.
            .with_shadow(!maximized && !fullscreen)
            .with_resizable(can_resize)
            .with_min_size(least.0, least.1)
            .on_moved(move |sx, sy| {
                sync_v2_window_moved(hid, sx, sy);
            })
            .on_resized(move |w, h| {
                if sync_v2_window_resized(hid, w, h) {
                    sh_res.borrow_mut().notify();
                }
            })
            .on_close_requested(move || {
                close_v2_window(hid);
            });
        if is_overlay {
            // A menu can have clear corners.
            config
                .with_transparent(true)
                .with_level(WindowLevel::AlwaysOnTop)
        } else {
            config
        }
    });

    let need_bar = !is_overlay && !fullscreen && win.has_bar;
    let bar = need_bar.then(|| {
        let sh_max = Rc::clone(&shared);
        let zoom = Action::new(move || {
            let (w, h) = {
                let s = sh_max.borrow();
                (s.desktop.workspace_w(), s.desktop.workspace_h())
            };
            toggle_v2_window_maximize(hid, w, h);
            sh_max.borrow_mut().notify();
        });
        let active = shared.borrow().desktop.shows_active(win_state, focused);
        let sh_min = Rc::clone(&shared);
        let minimize = win.is_dock_eligible.then(|| {
            Action::new(move || {
                minimize_v2_windows(Some(hid));
                sh_min.borrow_mut().notify();
            })
        });
        let mut drag = Modifier::empty();
        if !maximized {
            drag = drag.window_drag_area(|| {}, || {});
        }
        let zoom_opt = win.resizable.then(|| zoom.clone());
        let sh_close = Rc::clone(&shared);
        Bar {
            title: String::from(win.display_title.as_ref()),
            detail: String::new(),
            active,
            maximized,
            actions: LightActions {
                close: Some(Action::new(move || {
                    close_v2_window(hid);
                    sh_close.borrow_mut().notify();
                })),
                minimize,
                zoom: zoom_opt,
            },
            drag: on_double_press(drag, hid.0, Rc::new(move || zoom.run())),
            inset: 80.0,
        }
    });
    let bitmap = win.bitmap;
    let body = Action::new(move || {
        if is_overlay || fullscreen {
            GuestPicture(hid, bitmap.clone());
            return;
        }
        let bitmap = bitmap.clone();
        FramedBody(
            TITLE_BAR_H,
            bar.clone(),
            palette().content,
            Modifier::empty(),
            || {},
            move || GuestPicture(hid, bitmap.clone()),
        );
        if can_resize {
            ResizeEdges(win_state);
        }
    });
    WindowSurface(
        String::from(win.display_title.as_ref()),
        win_state,
        setup,
        body,
    );
}
