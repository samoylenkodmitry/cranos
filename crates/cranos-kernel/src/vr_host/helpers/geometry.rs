use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::host_desktop::{TrackedWindow, WindowIdentity};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::write_vr_window_title_into;
use cranos_runtime::vr_host_hotpath::downsample_32bpp_into;
use cranvr_host_core::{DisplayRect, Rect as CoreRect, WindowInfo};
use cranvr_proto::message::{DESKTOP_STREAM, LiftedWindow, window_stream};

use crate::desktop_bridge::DesktopStateView;

use super::super::state::LiftedEntry;

pub(in crate::vr_host) fn tracked_window_flags(
    windows: &[TrackedWindow],
    window_id: u32,
) -> (bool, bool) {
    windows
        .iter()
        .find(|w| w.window_id == window_id)
        .map_or((false, false), |w| {
            (
                matches!(w.identity, WindowIdentity::HostWindow(_)),
                w.isolated_surface,
            )
        })
}

pub(in crate::vr_host) fn target_desktop_dims(
    src_w: u32,
    src_h: u32,
    max_width: u32,
) -> (u32, u32) {
    let base_w = src_w.max(64) & !1;
    let base_h = src_h.max(64) & !1;
    if max_width == 0 || max_width >= base_w {
        return (base_w, base_h);
    }
    let w = max_width.clamp(64, base_w) & !1;
    let h = (((u64::from(w) * u64::from(base_h)) / u64::from(base_w.max(1))) as u32)
        .clamp(64, base_h)
        & !1;
    (w, h)
}

pub(in crate::vr_host) fn downsample_32bpp(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    src_stride: usize,
    dst_w: u32,
    dst_h: u32,
    dst: &mut Vec<u8>,
) {
    downsample_32bpp_into(src, src_w, src_h, src_stride, dst_w, dst_h, dst);
}

pub(in crate::vr_host) fn primary_display_rect(state: &DesktopStateView) -> DisplayRect {
    DisplayRect {
        stream: DESKTOP_STREAM,
        display_id: 0,
        bounds: CoreRect {
            x: 0.0,
            y: 0.0,
            w: f64::from(state.width.max(1)),
            h: f64::from(state.height.max(1)),
        },
        pixels: [state.width.max(2), state.height.max(2)],
    }
}

pub(in crate::vr_host) fn populate_window_infos_into(
    windows: &[TrackedWindow],
    out: &mut Vec<WindowInfo>,
) {
    if out.len() < windows.len() {
        out.resize_with(windows.len(), || WindowInfo {
            id: 0,
            pid: 1,
            layer: 0,
            alpha: 1.0,
            bounds: CoreRect {
                x: 0.0,
                y: 0.0,
                w: 0.0,
                h: 0.0,
            },
            title: String::with_capacity(64),
        });
    } else if out.len() > windows.len() {
        out.truncate(windows.len());
    }
    for (dst, w) in out.iter_mut().zip(windows.iter()) {
        dst.id = w.window_id;
        dst.pid = 1;
        dst.layer = 0;
        dst.alpha = 1.0;
        dst.bounds = CoreRect {
            x: f64::from(w.bounds.x),
            y: f64::from(w.bounds.y),
            w: f64::from(w.bounds.width),
            h: f64::from(w.bounds.height),
        };
        write_vr_window_title_into(&mut dst.title, Some(&w.title), Some(&w.owner), w.window_id);
    }
}

pub(in crate::vr_host) fn lifted_wire_list(entries: &[LiftedEntry]) -> Vec<LiftedWindow> {
    entries
        .iter()
        .map(|e| LiftedWindow {
            window_id: e.window_id,
            parent_stream: DESKTOP_STREAM,
            crop_stream: window_stream(e.slot as u8),
            title: e.title.clone(),
            bounds_uv: e.bounds_uv,
            size_px: e.size_px,
            points: e.points,
        })
        .collect()
}
