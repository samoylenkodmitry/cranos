use core::sync::atomic::Ordering;

use cranos_runtime::surface::RESIZE;
use cranpose_ui::ImageBitmap;

use crate::desktop::{AppId, MIN_WIN_H, MIN_WIN_W, TITLE_BAR_H};
use crate::{cpu, ui::UiShared};

use super::super::{
    ACTIVE_STRIP_H, PENDING_GUEST_RAISE, capture_live_surface, dedicated_guest_window_state,
    focused, in_front, reconcile_recovery_desktop_transition, sync_v2_windows,
    take_pending_guest_raise, windows,
};

const FOLLOW_NS: u64 = 700_000_000;

fn guest_workspace(
    d: &crate::desktop::DesktopState,
    top_chrome: f32,
) -> cranos_runtime::win_platform::FixedGuestWorkspace {
    let host = d.windows[AppId::Guest.index()];
    cranos_runtime::win_platform::FixedGuestWorkspace {
        cur: cranos_runtime::win_platform::FixedGuestRect {
            x: host.rect.x,
            y: host.rect.y,
            w: host.rect.w,
            h: host.rect.h,
        },
        top_chrome,
        ws_w: d.workspace_w(),
        ws_h: d.workspace_h(),
        min_w: MIN_WIN_W,
        min_h: MIN_WIN_H,
        floating_unmaximized: d.layout == crate::desktop::LayoutMode::Floating
            && !host.maximized
            && d.is_visible(AppId::Guest),
    }
}

/// Apply lifecycle transitions and consume only the latest complete frame.
/// When the active 1:1 Guest viewport is unobstructed and already mounted in Cranpose,
/// fast-blits the frame directly into the window cache and GOP framebuffer (~0.4 ms),
/// bypassing `ImageBitmap` hashing and Cranpose recomposition.
pub fn sync(
    s: &mut UiShared,
    hw_fb: &mut crate::fb::Framebuffer,
    ui: &mut crate::cranpose_host::CranposeHost,
    show_cursor: bool,
    allow_fast_blit: bool,
) -> bool {
    let recovery_changed = reconcile_recovery_desktop_transition(s);
    let mut slot = windows();
    let now = cpu::now_nanos();
    let since_tick = now.saturating_sub(core::mem::replace(&mut slot.last_tick, now));
    let closed = slot.closed.take();
    let has_closed = closed.is_some();
    if let Some(message) = closed.filter(|s| !s.is_empty()) {
        s.desktop.show_toast(message, now);
    }
    let menu = slot.menu;
    let shown = slot.shown_guest().map(|w| w.channel.id);
    let switched = slot.shown != shown;
    slot.shown = shown;
    let mut changed = has_closed || recovery_changed || switched;
    let mut open = false;
    for w in &mut slot.items {
        let is_shown = Some(w.channel.id) == shown;
        if core::mem::take(&mut w.opening) {
            changed = true;
            open |= is_shown;
        }
        if switched && is_shown {
            w.drawn = 0;
        }
    }
    let left = has_closed && slot.items.is_empty();
    let Some(id) = shown else {
        slot.blur();
        drop(slot);
        PENDING_GUEST_RAISE.store(false, Ordering::Relaxed);
        if !menu && (switched || left) {
            s.desktop.close(AppId::Guest);
        }
        let v2_changed = sync_v2_windows(s, hw_fb, ui, show_cursor, allow_fast_blit);
        if changed || v2_changed {
            s.notify();
        }
        return changed || v2_changed;
    };
    if open {
        slot.use_guest(id);
    }
    drop(slot);
    let d = &mut s.desktop;
    if open {
        d.open_or_focus(AppId::Guest);
        PENDING_GUEST_RAISE.store(true, Ordering::Relaxed);
    }
    let keys = focused(d) && (open || in_front(ui));
    let mut slot = windows();
    slot.focus_only(keys.then_some(id));
    if keys {
        slot.use_guest(id);
    }
    let guests = slot.commons().count();
    let now = cpu::now_nanos();
    let mut pending_frame = None;
    let mut can_fast_blit = false;
    let mut prev_size = (0, 0);
    let mut top_chrome_px = TITLE_BAR_H + 1.0;
    if let Some(w) = slot.find(id) {
        w.max_tick_us = w.max_tick_us.max(since_tick / 1000);
        prev_size = w.size;
    }
    if let Some(w) = slot.find(id)
        && d.is_visible(AppId::Guest)
    {
        let host = d.windows[AppId::Guest.index()];
        let rect = if d.layout == crate::desktop::LayoutMode::Floating && !host.maximized {
            host.rect
        } else {
            d.visible_rects()
                .into_iter()
                .find(|(app, _)| *app == AppId::Guest)
                .map_or(host.rect, |(_, rect)| rect)
        };
        if w.meta_dirty {
            w.meta_dirty = false;
            changed = true;
        }
        let show_strip = w.active_windows >= 2 || guests >= 2;
        let strip_h = if show_strip { ACTIVE_STRIP_H } else { 0.0 };
        top_chrome_px = TITLE_BAR_H + 1.0 + strip_h;
        let size = (rect.w as u32, (rect.h - top_chrome_px).max(64.0) as u32);
        if size != w.viewport {
            w.viewport = size;
            w.viewport_ns = now;
            if id.instance != 0 && !w.fixed_mode {
                w.channel.push(id, RESIZE, size.0, size.1, now);
            }
        }
        can_fast_blit = allow_fast_blit
            && !changed
            && w.front.is_some()
            && w.drawn > 0
            && w.origin.is_none()
            && w.focused
            && d.is_focused(AppId::Guest)
            && !d.has_popover();
        pending_frame = w.channel.take();
    }
    drop(slot);
    let window = dedicated_guest_window_state();
    let again = window.is_some_and(|state| ui.wants_picture(state));
    if again
        && pending_frame.is_none()
        && let Some(state) = window
    {
        // It also puts the newest picture into the window.
        let _ = capture_live_surface(id, 0);
        ui.use_scene(state);
        changed = true;
    }
    if let Some(frame) = pending_frame {
        if can_fast_blit
            && !again
            && prev_size == (frame.width, frame.height)
            && let Some(ws) = dedicated_guest_window_state()
            && ui.fast_blit_window_body_by_state(
                ws,
                top_chrome_px as u32,
                frame.width,
                frame.height,
                &frame.pixels,
                hw_fb,
                show_cursor,
            )
        {
            {
                let mut slot = windows();
                if let Some(w) = slot.find(id) {
                    w.raw_rgba = Some(frame.pixels);
                    w.seq = frame.seq;
                    w.drawn = frame.seq;
                    w.fast_blits = w.fast_blits.saturating_add(1);
                    w.input_ns = w.input_ns.or(frame.input_ns);
                }
            }
            presented();
            return false;
        }
        // Hash and scan the RGBA buffer outside the `WINDOWS` spinlock so AP vCPUs
        // calling `poll`/`publish_*` never contend with bitmap construction on BSP.
        // Move `frame.pixels` directly into `ImageBitmap` (avoiding a redundant ~8 MiB clone):
        // once `w.front = Some(image)` and `w.front_seq == w.seq`, `w.raw_rgba` is unused until
        // a later `fast_blit` leaves `front_seq < seq`.
        let built = ImageBitmap::from_rgba8(frame.width, frame.height, frame.pixels);
        if let Some(state) = window {
            ui.use_scene(state);
        }
        let mut slot = windows();
        if let Some(w) = slot.find(id) {
            if let Ok(image) = built {
                if let Some((x, y)) = w.origin.take() {
                    s.desktop.set_rect(
                        AppId::Guest,
                        x as f32,
                        y as f32,
                        frame.width as f32,
                        frame.height as f32 + top_chrome_px,
                    );
                } else if w.fixed_mode {
                    let fit_ws = guest_workspace(&s.desktop, top_chrome_px);
                    if let Some(fit) = w.fixed_fit.on_frame(frame.width, frame.height, fit_ws) {
                        s.desktop.set_rect(AppId::Guest, fit.x, fit.y, fit.w, fit.h);
                    }
                }
                w.size = (frame.width, frame.height);
                w.raw_rgba = None;
                w.front = Some(image);
                w.front_seq = frame.seq;
                w.seq = frame.seq;
                w.input_ns = w.input_ns.or(frame.input_ns);
                changed = true;
            } else {
                w.channel.reject();
            }
        }
    }
    if s.desktop.is_visible(AppId::Guest) {
        let mut slot = windows();
        if let Some(w) = slot.find(id).filter(|w| !w.fixed_mode && w.front.is_some()) {
            let fit_ws = guest_workspace(&s.desktop, top_chrome_px);
            if w.size == w.viewport {
                w.fixed_fit.settled(w.size.0, w.size.1, fit_ws);
            } else if now.saturating_sub(w.viewport_ns) > FOLLOW_NS
                && let Some(fit) = w.fixed_fit.on_frame(w.size.0, w.size.1, fit_ws)
            {
                s.desktop.set_rect(AppId::Guest, fit.x, fit.y, fit.w, fit.h);
                changed = true;
            }
        }
    }
    let v2_changed = sync_v2_windows(s, hw_fb, ui, show_cursor, allow_fast_blit);
    if let Some(ws) = take_pending_guest_raise()
        && ui.raise_window_by_state(ws)
    {
        changed = true;
    }
    if changed || v2_changed {
        s.notify();
    }
    changed || v2_changed
}

pub fn presented() {
    if let Some(w) = windows().common_mut()
        && w.seq != w.presented
        && w.drawn == w.seq
        && w.focused
    {
        w.presented = w.seq;
        w.channel.presented(w.seq, cpu::now_nanos());
        if let Some(t) = w.input_ns.take() {
            w.latency_us = cpu::now_nanos().saturating_sub(t) / 1000;
            w.input_frames += 1;
        }
    }
}
