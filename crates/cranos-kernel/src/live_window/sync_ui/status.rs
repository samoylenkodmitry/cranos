use alloc::string::String;

use cranos_runtime::kernel_60hz_livewin_gpu_hotpath::{
    LiveWindowStatusTailView, write_live_window_status_tail_into,
};
use cranos_runtime::live_surface_batch::{
    LiveRenderJson, LiveSessionJsonRow, LiveTimingJson, V2WindowJsonRow, write_live_session_json,
    write_v2_window_json,
};
use cranos_runtime::render::Backend;
use cranos_runtime::vr_livewin_gpucomp_hotpath::write_guest_subtitle_into;

use super::super::{V2_HOST_WINDOWS, windows};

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
