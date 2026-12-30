use cranos_runtime::host_desktop::BridgeStatus;

use crate::desktop_bridge::{self, CapturedFrameMeta};
use crate::fb;

use super::super::state::VrHostState;

fn copy_capture_chunk(dst: &mut [u8], off: usize, chunk: &[u8]) -> bool {
    let Some(end) = off.checked_add(chunk.len()) else {
        return false;
    };
    if end > dst.len() {
        return false;
    }
    dst[off..end].copy_from_slice(chunk);
    true
}

impl VrHostState {
    pub(in crate::vr_host) fn snapshot_display_into_scratch(
        &mut self,
        grant_id: u64,
        after_content_seq: u64,
    ) -> Result<CapturedFrameMeta, BridgeStatus> {
        let (w, h) = fb::screen_dims();
        let need = (w as usize).saturating_mul(h as usize).saturating_mul(4);
        if need == 0 {
            return Err(BridgeStatus::Unchanged);
        }
        if self.capture_scratch.len() < need {
            self.capture_scratch.resize(need, 0);
        }
        let dst = &mut self.capture_scratch[..need];
        desktop_bridge::capture_display(grant_id, after_content_seq, need, |off, chunk| {
            copy_capture_chunk(dst, off, chunk)
        })
    }

    pub(in crate::vr_host) fn snapshot_window_into_scratch(
        &mut self,
        grant_id: u64,
        window_id: u32,
        after_content_seq: u64,
    ) -> Result<CapturedFrameMeta, BridgeStatus> {
        let (w, h) = fb::screen_dims();
        let cap = (w as usize)
            .saturating_mul(h as usize)
            .saturating_mul(4)
            .max(4 * 1024 * 1024);
        if self.capture_scratch.len() < cap {
            self.capture_scratch.resize(cap, 0);
        }
        let dst = &mut self.capture_scratch[..cap];
        desktop_bridge::capture_window(grant_id, window_id, after_content_seq, cap, |off, chunk| {
            copy_capture_chunk(dst, off, chunk)
        })
    }
}
