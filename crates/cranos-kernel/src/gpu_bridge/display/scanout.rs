use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::host_nvenc::write_scatter_gather_rows;
use cranos_runtime::live_surface_batch::{MAX_RETAINED_SG_RANGES, ScatterGatherIndex};

use super::super::state::{
    HOST_SLOT_ACTIVE_WRITERS, ServiceState, lock_state, lock_state_ro, notify_service_tx_ready,
};
use super::super::vr_bus::DRM_SCANOUT_SG_SCRATCH;

static DRM_SCANOUT_ACTIVE: AtomicBool = AtomicBool::new(false);
static LAST_DRM_BLIT_NS: AtomicU64 = AtomicU64::new(0);
static LAST_DRM_CONTENT_SEQ: AtomicU64 = AtomicU64::new(u64::MAX);
static LAST_DRM_CURSOR_SEQ: AtomicU64 = AtomicU64::new(u64::MAX);

pub(in crate::gpu_bridge) fn reset_drm_scanout_state() {
    DRM_SCANOUT_ACTIVE.store(false, Ordering::Release);
    LAST_DRM_BLIT_NS.store(0, Ordering::Release);
    LAST_DRM_CONTENT_SEQ.store(u64::MAX, Ordering::Release);
    LAST_DRM_CURSOR_SEQ.store(u64::MAX, Ordering::Release);
}

pub(super) fn apply_modeset_scanout_state(any_active: bool) {
    DRM_SCANOUT_ACTIVE.store(any_active, Ordering::Release);
    LAST_DRM_CONTENT_SEQ.store(u64::MAX, Ordering::Release);
    LAST_DRM_CURSOR_SEQ.store(u64::MAX, Ordering::Release);
    if any_active {
        LAST_DRM_BLIT_NS.store(0, Ordering::Release);
        present_drm_displays_if_active(0);
    }
}

fn write_scatter_gather_pixel_indexed(sg: &ScatterGatherIndex, byte_offset: usize, px: u32) {
    if let Some(phys) = sg.resolve_span(byte_offset, 4) {
        let dst = phys as *mut u8;
        // SAFETY: `sg` ranges were validated by `validate_host_slot_pfn_runs` as WB
        // GPU-service RAM and `HOST_SLOT_ACTIVE_WRITERS` pins VM RAM across the write.
        unsafe {
            core::ptr::copy_nonoverlapping(px.to_le_bytes().as_ptr(), dst, 4);
        }
    }
}

/// Streams the live CranOS desktop shadow framebuffer into the pinned GPU-service DRM scanout
/// buffer and triggers a non-blocking `OP_DISPLAY_SCANOUT_BLIT` to every active CRTC (`eDP-1` +
/// external HDMI/DP outputs). Zero-cost atomic early-out when DRM KMS scanout is inactive or
/// when neither desktop pixels nor cursor state changed since the last scanout blit.
pub fn present_drm_displays_if_active(now_ns: u64) {
    if !DRM_SCANOUT_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let content_seq = crate::fb::content_seq();
    let cursor_seq = crate::fb::cursor_snapshot().seq;
    if now_ns != 0 {
        if content_seq == LAST_DRM_CONTENT_SEQ.load(Ordering::Acquire)
            && cursor_seq == LAST_DRM_CURSOR_SEQ.load(Ordering::Acquire)
        {
            return;
        }
        let prev = LAST_DRM_BLIT_NS.load(Ordering::Acquire);
        if now_ns.saturating_sub(prev) < 16_000_000 {
            return;
        }
    }
    let mut sg = core::mem::take(&mut *DRM_SCANOUT_SG_SCRATCH.lock());
    let dims = {
        let guard = lock_state_ro();
        match &*guard {
            ServiceState::Active(svc) if svc.service_vm_alive && !svc.stopping => {
                if let Some(bridge) = svc.bridge.as_ref()
                    && !bridge.display_scanout_blit_inflight()
                    && let Some(((w, h, pitch), ranges)) = bridge.display_scanout_ready()
                    && sg.rebuild_from(ranges)
                {
                    HOST_SLOT_ACTIVE_WRITERS.fetch_add(1, Ordering::SeqCst);
                    Some((w, h, pitch))
                } else {
                    None
                }
            }
            _ => None,
        }
    };
    let Some((dst_w, dst_h, dst_pitch)) = dims else {
        sg.clear_and_trim(MAX_RETAINED_SG_RANGES);
        *DRM_SCANOUT_SG_SCRATCH.lock() = sg;
        return;
    };
    struct ScanoutWriterGuard;
    impl Drop for ScanoutWriterGuard {
        fn drop(&mut self) {
            HOST_SLOT_ACTIVE_WRITERS.fetch_sub(1, Ordering::SeqCst);
        }
    }
    let _writer_guard = ScanoutWriterGuard;
    let copied = crate::fb::with_shadow_bytes(|sw, sh, sstride, sbytes| {
        if sw != dst_w || sh != dst_h {
            return false;
        }
        write_scatter_gather_rows(
            sg.ranges(),
            dst_pitch,
            dst_h,
            (sw as usize) * 4,
            sstride,
            sbytes,
            |phys_addr, chunk| {
                // SAFETY: `validate_host_slot_pfn_runs` verified every range lies in WB
                // GPU-service RAM and `_writer_guard` prevents VM RAM reclamation during copy.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        chunk.as_ptr(),
                        phys_addr as *mut u8,
                        chunk.len(),
                    );
                }
            },
        )
        .is_ok()
    })
    .unwrap_or(false);
    if copied {
        let pitch_usize = dst_pitch as usize;
        crate::fb::for_each_cursor_pixel(|px, py, color| {
            if px < dst_w && py < dst_h {
                let off = (py as usize)
                    .saturating_mul(pitch_usize)
                    .saturating_add((px as usize).saturating_mul(4));
                write_scatter_gather_pixel_indexed(&sg, off, color);
            }
        });
    }
    drop(_writer_guard);
    sg.clear_and_trim(MAX_RETAINED_SG_RANGES);
    *DRM_SCANOUT_SG_SCRATCH.lock() = sg;
    if !copied {
        return;
    }
    let mut wake = false;
    {
        let mut guard = lock_state();
        if let ServiceState::Active(svc) = &mut *guard
            && svc.service_vm_alive
            && !svc.stopping
            && let Some(bridge) = svc.bridge.as_mut()
        {
            let before = bridge.service_tx_len();
            if bridge.request_display_scanout_blit().is_ok() && bridge.service_tx_len() > before {
                svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                wake = true;
            }
        }
    }
    if wake {
        LAST_DRM_CONTENT_SEQ.store(content_seq, Ordering::Release);
        LAST_DRM_CURSOR_SEQ.store(cursor_seq, Ordering::Release);
        LAST_DRM_BLIT_NS.store(
            if now_ns != 0 {
                now_ns
            } else {
                crate::cpu::now_nanos()
            },
            Ordering::Release,
        );
        notify_service_tx_ready();
    }
}
