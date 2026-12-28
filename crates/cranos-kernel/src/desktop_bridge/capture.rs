use cranos_runtime::host_desktop::{
    BridgeStatus, DesktopPixelFormat, MAX_SNAPSHOT_BYTES, WindowIdentity,
};
use cranos_runtime::kernel_fb_comp_vram_dbridge_hotpath::{
    desktop_bridge_validate_display_capture, desktop_bridge_validate_native_crop,
};

use crate::fb::{self, SnapshotRead};
use crate::live_window::{self, LiveSurfaceCapture};

use super::state::{BRIDGE, CapturedFrameMeta};

/// Streams a completed tear-free CranOS desktop snapshot directly via `write_chunk(offset, bytes)`
/// with zero heap allocation on the hot path, returning `Err(Unchanged)` when pixels did not move.
pub fn capture_display(
    grant_id: u64,
    after_content_seq: u64,
    dst_cap: usize,
    mut write_chunk: impl FnMut(usize, &[u8]) -> bool,
) -> Result<CapturedFrameMeta, BridgeStatus> {
    {
        let mut st = BRIDGE.lock();
        if !st.policy.is_grant_valid(grant_id) {
            st.denied_calls = st.denied_calls.wrapping_add(1);
            return Err(BridgeStatus::Denied);
        }
    }
    let dst_cap = dst_cap.min(MAX_SNAPSHOT_BYTES);
    let res = fb::read_published_snapshot(after_content_seq, |seq, w, h, fmt, pixels| {
        let byte_len = desktop_bridge_validate_display_capture(w, h, dst_cap, MAX_SNAPSHOT_BYTES)?;
        let raw = unsafe { core::slice::from_raw_parts(pixels.as_ptr().cast::<u8>(), byte_len) };
        if !write_chunk(0, raw) {
            return Err(BridgeStatus::Invalid);
        }
        Ok(CapturedFrameMeta {
            content_seq: seq,
            width: w,
            height: h,
            stride_bytes: w * 4,
            pixel_format: fmt,
            cursor_in_video: false,
            byte_len,
        })
    });
    match res {
        SnapshotRead::Unchanged | SnapshotRead::Unavailable => {
            let mut st = BRIDGE.lock();
            st.snapshots_unchanged = st.snapshots_unchanged.wrapping_add(1);
            Err(BridgeStatus::Unchanged)
        }
        SnapshotRead::Ready(Ok(meta)) => {
            let mut st = BRIDGE.lock();
            st.snapshots_served = st.snapshots_served.wrapping_add(1);
            Ok(meta)
        }
        SnapshotRead::Ready(Err(err)) => Err(err),
    }
}

/// Streams an isolated window surface (`LiveSurface` directly from `ImageBitmap`, or unoccluded
/// native CranOS window row-by-row) with zero occlusion leaks and zero heap allocation.
pub fn capture_window(
    grant_id: u64,
    window_id: u32,
    after_content_seq: u64,
    dst_cap: usize,
    mut write_chunk: impl FnMut(usize, &[u8]) -> bool,
) -> Result<CapturedFrameMeta, BridgeStatus> {
    let (identity, bounds, occluded) = {
        let mut st = BRIDGE.lock();
        if !st.grants(grant_id) {
            st.denied_calls = st.denied_calls.wrapping_add(1);
            return Err(BridgeStatus::Denied);
        }
        let w = st
            .policy
            .resolve_window(window_id)
            .ok_or(BridgeStatus::StaleWindow)?;
        (w.identity, w.bounds, w.occluded)
    };
    let dst_cap = dst_cap.min(MAX_SNAPSHOT_BYTES);

    match identity {
        WindowIdentity::LiveSurface(binding) => {
            match live_window::capture_live_surface(binding, after_content_seq) {
                LiveSurfaceCapture::Missing => Err(BridgeStatus::StaleWindow),
                LiveSurfaceCapture::Unchanged => {
                    let mut st = BRIDGE.lock();
                    st.snapshots_unchanged = st.snapshots_unchanged.wrapping_add(1);
                    Err(BridgeStatus::Unchanged)
                }
                LiveSurfaceCapture::Ready {
                    seq,
                    width,
                    height,
                    bitmap,
                } => {
                    let bytes = bitmap.pixels();
                    let expected = desktop_bridge_validate_display_capture(
                        width,
                        height,
                        dst_cap,
                        MAX_SNAPSHOT_BYTES,
                    )?;
                    if bytes.len() < expected {
                        return Err(BridgeStatus::Invalid);
                    }
                    if !write_chunk(0, &bytes[..expected]) {
                        return Err(BridgeStatus::Invalid);
                    }
                    let mut st = BRIDGE.lock();
                    st.snapshots_served = st.snapshots_served.wrapping_add(1);
                    Ok(CapturedFrameMeta {
                        content_seq: seq,
                        width,
                        height,
                        stride_bytes: width * 4,
                        pixel_format: DesktopPixelFormat::Rgbx8,
                        cursor_in_video: false,
                        byte_len: expected,
                    })
                }
            }
        }
        WindowIdentity::HostWindow(host_id) => {
            match live_window::capture_v2_window(host_id, after_content_seq) {
                Err(()) => Err(BridgeStatus::StaleWindow),
                Ok(None) => {
                    let mut st = BRIDGE.lock();
                    st.snapshots_unchanged = st.snapshots_unchanged.wrapping_add(1);
                    Err(BridgeStatus::Unchanged)
                }
                Ok(Some(frame)) => {
                    let Some(cropped) = frame.crop_visible_geometry() else {
                        return Err(BridgeStatus::Invalid);
                    };
                    let expected = cropped.pixels.len();
                    if expected == 0 || expected > MAX_SNAPSHOT_BYTES {
                        return Err(BridgeStatus::Invalid);
                    }
                    if expected > dst_cap {
                        return Err(BridgeStatus::BufferTooSmall);
                    }
                    if !write_chunk(0, &cropped.pixels) {
                        return Err(BridgeStatus::Invalid);
                    }
                    let mut st = BRIDGE.lock();
                    st.snapshots_served = st.snapshots_served.wrapping_add(1);
                    Ok(CapturedFrameMeta {
                        content_seq: frame.commit_seq,
                        width: cropped.width,
                        height: cropped.height,
                        stride_bytes: cropped.width * 4,
                        pixel_format: DesktopPixelFormat::Rgbx8,
                        cursor_in_video: false,
                        byte_len: expected,
                    })
                }
            }
        }
        WindowIdentity::Native { .. } => {
            if occluded {
                return Err(BridgeStatus::Occluded);
            }
            let res = fb::read_published_snapshot(after_content_seq, |seq, w, h, fmt, pixels| {
                let (row_bytes, byte_len) = desktop_bridge_validate_native_crop(
                    bounds,
                    w,
                    h,
                    pixels.len(),
                    dst_cap,
                    MAX_SNAPSHOT_BYTES,
                )?;
                for row in 0..bounds.height as usize {
                    let src_start = (bounds.y as usize + row) * (w as usize) + (bounds.x as usize);
                    let row_px = &pixels[src_start..src_start + bounds.width as usize];
                    let row_raw = unsafe {
                        core::slice::from_raw_parts(row_px.as_ptr().cast::<u8>(), row_bytes)
                    };
                    if !write_chunk(row * row_bytes, row_raw) {
                        return Err(BridgeStatus::Invalid);
                    }
                }
                Ok(CapturedFrameMeta {
                    content_seq: seq,
                    width: bounds.width,
                    height: bounds.height,
                    stride_bytes: row_bytes as u32,
                    pixel_format: fmt,
                    cursor_in_video: false,
                    byte_len,
                })
            });
            match res {
                SnapshotRead::Unchanged | SnapshotRead::Unavailable => {
                    let mut st = BRIDGE.lock();
                    st.snapshots_unchanged = st.snapshots_unchanged.wrapping_add(1);
                    Err(BridgeStatus::Unchanged)
                }
                SnapshotRead::Ready(Ok(meta)) => {
                    let mut st = BRIDGE.lock();
                    st.snapshots_served = st.snapshots_served.wrapping_add(1);
                    Ok(meta)
                }
                SnapshotRead::Ready(Err(err)) => Err(err),
            }
        }
    }
}
