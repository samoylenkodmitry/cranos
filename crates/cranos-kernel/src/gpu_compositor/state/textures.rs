use alloc::vec::Vec;

use crate::vram_arbiter::UiVramSlice;
use cranos_runtime::focus_contract::HostWindowId;
use cranos_runtime::wgpu_batch::{MAX_SCRATCH_RETAIN_BYTES, trim_scratch_if_oversized};

/// One visible desktop layer supplied by `CranposeHost` in authoritative back-to-front z-order.
pub struct DesktopLayerInput<'a> {
    pub host_id: HostWindowId,
    pub node_id: u64,
    pub dst_x: i32,
    pub dst_y: i32,
    pub width: u32,
    pub height: u32,
    pub content_rev: u64,
    pub visible: bool,
    pub translucent: bool,
    pub opacity: u8,
    pub backdrop_blur_radius: u8,
    pub rgba: &'a [u8],
}

/// Result of attempting one daily-desktop GPU compositor pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuComposeOutcome {
    /// GPU compositor rendered and presented (or deferred `skipped_busy` keeping damage).
    Presented { skipped_busy: bool },
    /// No pending damage to paint on GPU.
    Idle,
    /// GPU unavailable, busy with LLM compute, forced to CPU, or allocation failed cleanly;
    /// caller should run the `CpuReference` path for this frame.
    UseCpuFallback,
}

pub(in super::super) struct RetainedVramTexture {
    pub(in super::super) width: u32,
    pub(in super::super) height: u32,
    pub(in super::super) pitch_bytes: u32,
    pub(in super::super) slice: UiVramSlice,
    pub(in super::super) uploaded_rev: u64,
}

pub(in super::super) struct RetainedWindowTexture {
    pub(in super::super) host_id: HostWindowId,
    pub(in super::super) backing_gen: u64,
    pub(in super::super) width: u32,
    pub(in super::super) height: u32,
    pub(in super::super) pitch_bytes: u32,
    pub(in super::super) slice: UiVramSlice,
    pub(in super::super) last_seen_content_rev: u64,
}

pub(in super::super) struct PreparedLayerBacking {
    pub(in super::super) host_id: HostWindowId,
    pub(in super::super) width: u32,
    pub(in super::super) height: u32,
    pub(in super::super) pitch_bytes: u32,
    pub(in super::super) slice: UiVramSlice,
    pub(in super::super) content_rev: u64,
    pub(in super::super) uploaded_bytes: u64,
}

#[inline]
pub(in super::super) fn find_window_tex_idx(
    textures: &[RetainedWindowTexture],
    host_id: HostWindowId,
    backing_gen: u64,
) -> Option<usize> {
    textures
        .binary_search_by_key(&(host_id.0, backing_gen), |wt| {
            (wt.host_id.0, wt.backing_gen)
        })
        .ok()
}

pub(in super::super) fn insert_window_tex_sorted(
    textures: &mut Vec<RetainedWindowTexture>,
    wt: RetainedWindowTexture,
) {
    match textures.binary_search_by_key(&(wt.host_id.0, wt.backing_gen), |e| {
        (e.host_id.0, e.backing_gen)
    }) {
        Ok(idx) => textures[idx] = wt,
        Err(idx) => textures.insert(idx, wt),
    }
}

pub(in super::super) fn retire_window_tex_for(
    textures: &mut Vec<RetainedWindowTexture>,
    retire_out: &mut Vec<(UiVramSlice, u64)>,
    host_id: HostWindowId,
    keep_gen: Option<u64>,
    retire_fence: u64,
) {
    let start = textures.partition_point(|wt| wt.host_id.0 < host_id.0);
    let mut end = start;
    while end < textures.len() && textures[end].host_id == host_id {
        end += 1;
    }
    if start == end {
        return;
    }
    let mut kept: Option<RetainedWindowTexture> = None;
    for wt in textures.drain(start..end) {
        if keep_gen == Some(wt.backing_gen) {
            kept = Some(wt);
        } else {
            retire_out.push((wt.slice, retire_fence));
        }
    }
    if let Some(wt) = kept {
        textures.insert(start, wt);
    }
}

pub(in super::super) struct CaptureScratch {
    pub(in super::super) raw: Vec<u8>,
    pub(in super::super) packed: Vec<u32>,
}

impl CaptureScratch {
    pub(super) const fn new() -> Self {
        Self {
            raw: Vec::new(),
            packed: Vec::new(),
        }
    }

    pub(in super::super) fn take(&mut self) -> (Vec<u8>, Vec<u32>) {
        (
            core::mem::take(&mut self.raw),
            core::mem::take(&mut self.packed),
        )
    }

    pub(in super::super) fn put(&mut self, mut raw: Vec<u8>, mut packed: Vec<u32>) {
        if raw.capacity() > MAX_SCRATCH_RETAIN_BYTES {
            trim_scratch_if_oversized(&mut raw, MAX_SCRATCH_RETAIN_BYTES);
        }
        if raw.capacity() > self.raw.capacity() {
            self.raw = raw;
        }
        let max_packed = MAX_SCRATCH_RETAIN_BYTES / 4;
        if packed.capacity() > max_packed {
            trim_scratch_if_oversized(&mut packed, max_packed);
        }
        if packed.capacity() > self.packed.capacity() {
            self.packed = packed;
        }
    }

    pub(in super::super) fn release(&mut self) {
        self.raw = Vec::new();
        self.packed = Vec::new();
    }
}
