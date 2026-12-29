use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use core::cell::RefCell;

use cranos_runtime::kernel_apps_bridge_hotpath::write_crandesk_hud_line_into;
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::{
    crandesk_canvas_size, crandesk_normalize_cursor,
};
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::UiFingerprintHasher;
use cranpose::prelude::*;
use cranpose_ui::{
    Alignment, BoxSpec, Color, ColumnSpec, FocusRequester, HorizontalAlignment, LinearArrangement,
    Modifier, RowSpec, VerticalAlignment,
};

use crate::app_window::HEADER_H;

use super::super::state::{PendingAction, VIEWER_HEADER_H, disconnect, queue_action};
use super::canvas::{Props as CanvasProps, render_canvas};
use super::theme::{BTN_BG, MountCache, RED, ViewerSnapshot, style};

pub(super) struct Context<'a> {
    pub(super) win_w: f32,
    pub(super) win_h: f32,
    pub(super) focus: &'a FocusRequester,
    pub(super) cache: &'a Rc<RefCell<MountCache>>,
    pub(super) status: Option<&'a Arc<str>>,
}

pub(super) fn render_viewer(v: &ViewerSnapshot, ctx: Context<'_>) {
    let (canvas_w, canvas_h) =
        crandesk_canvas_size(ctx.win_w, ctx.win_h, HEADER_H, VIEWER_HEADER_H);
    let fw = if v.frame_w > 0 {
        v.frame_w
    } else {
        v.display_w
    };
    let fh = if v.frame_h > 0 {
        v.frame_h
    } else {
        v.display_h
    };
    let hud_cache = Rc::clone(ctx.cache);
    {
        let mut c = hud_cache.borrow_mut();
        let hname = v.host_name.as_deref().unwrap_or("");
        let mut h = UiFingerprintHasher::new();
        h.write_str(hname);
        h.write_u64(u64::from(fw));
        h.write_u64(u64::from(fh));
        h.write_u64(u64::from(v.fps));
        h.write_opt_u64(v.rtt_us.map(u64::from));
        c.hud_line.get_or_write(h.finish(), |buf| {
            write_crandesk_hud_line_into(buf, hname, fw, fh, v.fps, v.rtt_us);
        });
    }
    let bmp_outer = v.bitmap.clone();
    let waiting = bmp_outer.is_none();
    let cur_vis = v.cursor_visible;
    let cur_nx = crandesk_normalize_cursor(v.cursor_x, v.display_w);
    let cur_ny = crandesk_normalize_cursor(v.cursor_y, v.display_h);
    let focus_outer = ctx.focus.clone();
    let status_outer = if waiting {
        ctx.status.map(Arc::clone)
    } else {
        None
    };

    Column(
        Modifier::empty()
            .fill_max_size()
            .background(Color::rgba(0.04, 0.05, 0.07, 1.0)),
        ColumnSpec::new()
            .vertical_arrangement(LinearArrangement::spaced_by(0.0))
            .horizontal_alignment(HorizontalAlignment::Start),
        move || {
            let hud_cache = Rc::clone(&hud_cache);
            Row(
                Modifier::empty()
                    .fill_max_width()
                    .height(VIEWER_HEADER_H)
                    .background(Color::rgba(0.09, 0.10, 0.13, 1.0))
                    .padding_symmetric(10.0, 4.0),
                RowSpec::new()
                    .horizontal_arrangement(LinearArrangement::SpaceBetween)
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    Text(
                        String::from(hud_cache.borrow().hud_line.as_str()),
                        Modifier::empty(),
                        style(12.0, Color::WHITE, false),
                    );
                    Row(
                        Modifier::empty(),
                        RowSpec::new()
                            .horizontal_arrangement(LinearArrangement::spaced_by(6.0))
                            .vertical_alignment(VerticalAlignment::CenterVertically),
                        move || {
                            Box(
                                Modifier::empty()
                                    .background(BTN_BG)
                                    .rounded_corners(5.0)
                                    .padding_symmetric(8.0, 4.0)
                                    .clickable(|_| queue_action(PendingAction::RequestKeyframe)),
                                BoxSpec::new().content_alignment(Alignment::CENTER),
                                || {
                                    Text(
                                        "Refresh",
                                        Modifier::empty(),
                                        style(11.0, Color::WHITE, false),
                                    );
                                },
                            );
                            Box(
                                Modifier::empty()
                                    .background(RED)
                                    .rounded_corners(5.0)
                                    .padding_symmetric(8.0, 4.0)
                                    .clickable(|_| disconnect()),
                                BoxSpec::new().content_alignment(Alignment::CENTER),
                                || {
                                    Text(
                                        "Disconnect",
                                        Modifier::empty(),
                                        style(11.0, Color::WHITE, true),
                                    );
                                },
                            );
                        },
                    );
                },
            );

            render_canvas(CanvasProps {
                canvas_w,
                canvas_h,
                fw,
                fh,
                bmp: bmp_outer.clone(),
                waiting,
                cur_vis,
                cur_nx,
                cur_ny,
                focus: &focus_outer,
                status_wait: status_outer.as_ref().map(Arc::clone),
            });
        },
    );
}
