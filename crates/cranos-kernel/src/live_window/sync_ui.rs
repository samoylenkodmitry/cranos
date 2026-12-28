use super::*;
use crate::app_views::{Container, ContainersState, ContainersView, Session};
use crate::desktop::{AppId, MIN_WIN_H, MIN_WIN_W, TITLE_BAR_H};
use crate::ui_kit::Shared;
use crate::{cpu, ui::UiShared};
use alloc::rc::Rc;
use core::sync::atomic::Ordering;
use cranos_runtime::kernel_60hz_livewin_gpu_hotpath::{
    LiveWindowStatusTailView, write_live_window_status_tail_into,
};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::join_comma_strs_into;
use cranos_runtime::linux_app;
use cranos_runtime::live_surface_batch::{
    LiveRenderJson, LiveSessionJsonRow, LiveTimingJson, V2WindowJsonRow, write_live_session_json,
    write_v2_window_json,
};
use cranos_runtime::render::Backend;
use cranos_runtime::surface::RESIZE;
use cranos_runtime::system_config::{BootApp, container_key};
use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    write_guest_session_tag_into, write_guest_subtitle_into, write_next_window_label_into,
};
use cranos_shell::controls::{ButtonKind, PushButton, ToggleButton};
use cranos_shell::theme::palette;
use cranos_shell::theme::space;
use cranpose::prelude::*;
use cranpose_ui::ImageBitmap;

pub(super) const FOLLOW_NS: u64 = 700_000_000;

pub(super) fn guest_workspace(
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
            && !d.has_popover()
            && !d.has_banner();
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

pub fn status_json() -> String {
    let mut out = String::with_capacity(1024);
    let (
        id,
        menu,
        saved,
        focused,
        size,
        viewport,
        frames,
        rejected,
        presented,
        pending,
        queued,
        consumed,
        dropped,
        gpu_imports,
        cpu_imports,
        venus_imports,
        fast_blits,
        inbox_supported,
        import_us,
        render,
        input_frames,
        latency_us,
        max_tick_us,
        timing,
    ) = {
        let slot = windows();
        let Some(w) = slot.items.last() else {
            return String::from(r#"{"active":false,"pending":false,"queued":0,"frame_bytes":0}"#);
        };
        out.push_str(r#"{"active":true,"sessions":["#);
        for (i, item) in slot.items.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_live_session_json(
                &mut out,
                &LiveSessionJsonRow {
                    surface_id: item.channel.id.surface,
                    instance: item.channel.id.instance,
                    saved: item.saved,
                    frames: item.channel.frames,
                    consumed: item.channel.consumed,
                    focused: item.focused,
                },
            );
        }
        let c = &w.channel;
        let timing = c.frame_timing().map(|t| {
            let us = |time: u64| time.saturating_sub(t.queued) / 1000;
            (
                t.event,
                t.frame,
                us(t.delivered),
                t.stages_us,
                us(t.marked),
                us(t.published),
                us(t.presented),
            )
        });
        let render = w.render.map(|(backend, stats)| LiveRenderJson {
            backend: match backend {
                Backend::Hardware => "gpu",
                Backend::Reference => "cpu",
                Backend::Venus => "venus",
                Backend::DirectGpu => "direct",
            },
            clears: stats.clears,
            readbacks: stats.readbacks,
            fences: stats.fences,
            errors: stats.errors,
        });
        (
            c.id,
            slot.menu,
            w.saved,
            w.focused,
            w.size,
            w.viewport,
            c.frames,
            c.rejected,
            w.presented,
            c.pending(),
            c.queued(),
            c.consumed,
            c.dropped,
            w.gpu_imports,
            w.cpu_imports,
            w.venus_imports,
            w.fast_blits,
            w.inbox_supported,
            w.import_us,
            render,
            w.input_frames,
            w.latency_us,
            w.max_tick_us,
            timing,
        )
    };
    out.push_str(r#"],"v2_windows":["#);
    {
        let st = V2_HOST_WINDOWS.lock();
        for (i, w) in st.windows.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_v2_window_json(
                &mut out,
                &V2WindowJsonRow {
                    host_id: w.host_id.0,
                    local_win_id: w.local_win_id,
                    launch_id: w.launch_id,
                    has_frame: w.has_frame,
                    title: &w.title,
                    app_id: &w.app_id,
                    x: w.rect.x,
                    y: w.rect.y,
                    w: w.rect.w,
                    h: w.rect.h,
                    picture_w: w.bitmap.as_ref().map_or(0, |picture| picture.width()),
                    picture_h: w.bitmap.as_ref().map_or(0, |picture| picture.height()),
                    commit_seq: w.bitmap_seq,
                    scene_seq: w.scene_seq,
                    focused: st.focused == Some(w.host_id),
                    minimized: w.minimized,
                    maximized: w.maximized,
                    fullscreen: w.fullscreen,
                },
            );
        }
    }
    let web = crate::net::guest::status(id);
    let timing_view = timing.as_ref().map(|t| LiveTimingJson {
        event: t.0,
        frame: t.1,
        delivered_us: t.2,
        guest_us: &t.3,
        marked_us: t.4,
        published_us: t.5,
        presented_us: t.6,
    });
    write_live_window_status_tail_into(
        &mut out,
        &LiveWindowStatusTailView {
            menu,
            saved,
            instance: id.instance,
            surface_id: id.surface,
            focused,
            width: size.0,
            height: size.1,
            viewport_w: viewport.0,
            viewport_h: viewport.1,
            frames,
            rejected,
            presented,
            pending,
            frame_bytes: size.0.wrapping_mul(size.1).wrapping_mul(4),
            queued,
            consumed,
            dropped,
            gpu_imports,
            cpu_imports,
            venus_imports,
            fast_blits,
            inbox_supported,
            import_us,
            render,
            web_json: &web,
            input_frames,
            input_to_present_us: latency_us,
            max_tick_us,
            timing: timing_view,
        },
    );
    out
}

/// Detail next to the name of the program in the title bar of the common window.
pub fn subtitle() -> String {
    let slot = windows();
    match slot.shown_guest() {
        None => "Linux applications".into(),
        Some(w) if w.channel.id.instance == 0 => String::new(),
        Some(w) if w.front.is_none() => "Starting Linux".into(),
        Some(w) => {
            let mut out = String::with_capacity(32);
            write_guest_subtitle_into(&mut out, w.saved, w.size.0, w.size.1);
            out
        }
    }
}

#[allow(non_snake_case)]
#[composable(no_skip)]
pub fn GuestView(revision: u64, scroll: ScrollState, shared: Shared) {
    let _ = revision;
    let (mut view, from, stale_raw) = {
        let slot = windows();
        let from = slot.common().map_or(0, |w| w.channel.id.surface);
        let shown = slot.shown_guest();
        let view = shown.map(|w| (w.channel.id, w.seq, w.front.clone()));
        let stale_raw = shown
            .filter(|w| w.seq > w.front_seq && w.size.0 > 0 && w.size.1 > 0)
            .and_then(|w| {
                w.raw_rgba
                    .as_ref()
                    .map(|r| (w.channel.id, w.seq, w.size, r.clone()))
            });
        (view, from, stale_raw)
    };
    if let Some((id, seq, (fw, fh), raw)) = stale_raw
        && let Ok(image) = ImageBitmap::from_rgba8(fw, fh, raw)
    {
        let mut slot = windows();
        if let Some(w) = slot.find(id).filter(|w| w.seq == seq) {
            w.front = Some(image.clone());
            w.front_seq = seq;
        }
        view = Some((id, seq, Some(image)));
    }
    if let Some((id, seq, Some(image))) = view {
        let (active_wins, show_active_strip, active_sessions) = {
            let mut slot = windows();
            let active_wins = slot.find(id).map_or(1, |w| w.active_windows);
            let common_count = slot.commons().count();
            let show = active_wins >= 2 || common_count >= 2;
            let guests = if show {
                let catalog = catalog();
                let mut g = Vec::with_capacity(common_count);
                for w in slot.commons() {
                    g.push((w.channel.id.surface, w.label(&catalog)));
                }
                Some(Rc::new(g))
            } else {
                None
            };
            (active_wins, show, guests)
        };
        Column(
            Modifier::empty().fill_max_size(),
            ColumnSpec::default(),
            move || {
                // Show an active-only window/session strip ONLY when 2+ windows or sessions are
                // actually running — never list unlaunched installed apps inside container chrome.
                if show_active_strip && let Some(ref sessions_rc) = active_sessions {
                    let sessions = Rc::clone(sessions_rc);
                    Row(
                        Modifier::empty()
                            .fill_max_width()
                            .height(ACTIVE_STRIP_H)
                            .background(palette().window)
                            .padding_symmetric(space::S, 0.0),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
                            .vertical_alignment(VerticalAlignment::CenterVertically),
                        move || {
                            for (surface, name) in sessions.iter() {
                                let surface = *surface;
                                let active = surface == from;
                                let mut tag = String::with_capacity(24);
                                write_guest_session_tag_into(&mut tag, surface);
                                ToggleButton(tag, name.clone(), active, move || {
                                    select(from, surface);
                                });
                            }
                            Spacer(Modifier::empty().weight(1.0));
                            if active_wins >= 2 {
                                let mut next = String::with_capacity(24);
                                write_next_window_label_into(&mut next, active_wins);
                                PushButton(
                                    "guest:next".into(),
                                    next,
                                    ButtonKind::Normal,
                                    true,
                                    move || {
                                        send_container_ctl(id, 0, true);
                                    },
                                );
                            }
                        },
                    );
                }
                let img = image.clone();
                Box(
                    Modifier::empty()
                        .test_tag("guest:view")
                        .fill_max_width()
                        .weight(1.0)
                        .draw_behind(move |scope| {
                            scope.draw_image(img.clone());
                            if let Some(w) = windows().find(id) {
                                w.drawn = seq;
                            }
                        })
                        .pointer_input(id.surface, move |scope| async move {
                            scope
                                .await_pointer_event_scope(|events| async move {
                                    loop {
                                        let ev = events.await_pointer_event().await;
                                        pointer(id, ev.kind, ev.position, ev.scroll_delta);
                                    }
                                })
                                .await;
                        }),
                    BoxSpec::default(),
                    || {},
                );
            },
        );
        return;
    }
    let busy = view.is_some();
    let running: Vec<_> = windows()
        .items
        .iter()
        .filter_map(|w| Some((w.app?, w.channel.id, w.saved)))
        .collect();
    let entries = catalog();
    let sessions = running
        .iter()
        .map(|&(index, id, saved)| {
            let surface = id.surface;
            let programs = crate::zygote_bridge::programs_of(&entries, id);
            let name = if programs.is_empty() {
                entries
                    .get(index)
                    .map_or_else(|| "Linux".into(), |entry| entry.label.clone())
            } else {
                let mut joined = String::new();
                join_comma_strs_into(
                    &mut joined,
                    programs.iter().map(|(_, pname, _)| pname.as_str()),
                );
                joined
            };
            Session {
                index,
                name,
                surface,
                saved,
                from,
            }
        })
        .collect();
    let free = running.len() < crate::tools::APP_SLOTS;
    let containers = entries
        .iter()
        .enumerate()
        .filter(|(_, entry)| free && !cranos_runtime::app_model::is_own_tool(entry.program()))
        .map(|(index, entry)| {
            let saved = entry.has_persistent_home();
            let key = container_key(entry);
            Container {
                index,
                name: entry.label.clone(),
                at_start: crate::system_config::boot_on_start(&BootApp::Container(key.clone())),
                key,
                saved,
                prefer_temporary: saved && crate::system_config::default_temporary(entry),
                // A running session owns the saved home, also for the other GPU modes of the same
                // installation. The list offers a fresh session until its writer closes.
                home_taken: saved
                    && running.iter().any(|&(app, _, owns)| {
                        owns && linux_app::saved_home_conflict(&entries, app, index)
                    }),
            }
        })
        .collect();
    let names = entries.iter().map(|entry| entry.label.clone()).collect();
    let loaded_percent = crate::vm_snapshot_store::load_percent();
    let closed = crate::vm_snapshot_host::closed_in_ram();
    ContainersView(
        ContainersState {
            busy,
            loaded_percent,
            free,
            names,
            sessions,
            closed,
            containers,
        },
        scroll,
        shared,
    );
}
