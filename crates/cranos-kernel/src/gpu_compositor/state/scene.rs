use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use crate::vram_arbiter::{self, UiVramSlice};
use cranos_runtime::backdrop_effect::BackdropGrantTable;
use cranos_runtime::compositor::{
    CompositorBackendKind, CompositorScene, PlannedLayer, SWAPCHAIN_SLOTS,
};
use cranos_runtime::focus_contract::HostWindowId;
use cranos_runtime::vram_layout::TextureFootprint;

use super::globals::{GPU_VISIBLE_SEQ, INJECT_ALLOC_FAIL, SHADOW_SYNCED_SEQ};
use super::telemetry::FrameTimingRing;
use super::textures::{PreparedLayerBacking, RetainedVramTexture, RetainedWindowTexture};

pub(in super::super) struct RetiredScene {
    pub(in super::super) scene: CompositorScene,
    pub(in super::super) swap_slots: [Option<UiVramSlice>; SWAPCHAIN_SLOTS],
    pub(in super::super) primary_tex: Option<RetainedVramTexture>,
    pub(in super::super) window_textures: Vec<RetainedWindowTexture>,
}

impl RetiredScene {
    pub(in super::super) fn can_reclaim(&self) -> bool {
        self.scene.active_capture_lease_count() == 0
            && self.scene.gpu_completed_fence() >= self.scene.last_queued_fence()
    }

    pub(in super::super) fn retire_all_into_pool(&mut self) {
        let completed = self.scene.gpu_completed_fence();
        let last_q = self.scene.last_queued_fence();
        for (idx, slot) in self.swap_slots.iter_mut().enumerate() {
            if let Some(s) = slot.take() {
                let f = self.scene.slot_last_gpu_fence(idx).unwrap_or(last_q);
                vram_arbiter::retire_persistent_ui(s, f, None);
            }
        }
        if let Some(p) = self.primary_tex.take() {
            vram_arbiter::retire_persistent_ui(p.slice, last_q, None);
        }
        for wt in self.window_textures.drain(..) {
            vram_arbiter::retire_persistent_ui(wt.slice, last_q, None);
        }
        let pins = self.scene.slot_capture_pins();
        vram_arbiter::reclaim_persistent_ui(completed, &pins);
    }
}

pub(in super::super) struct GpuCompositorState {
    pub(in super::super) preferred_backend: CompositorBackendKind,
    pub(in super::super) active_backend: CompositorBackendKind,
    pub(in super::super) active_scene_gen: u64,
    pub(in super::super) width: u32,
    pub(in super::super) height: u32,
    pub(in super::super) swap_pitch_bytes: u32,
    pub(in super::super) scene: Option<CompositorScene>,
    pub(in super::super) swap_slots: [Option<UiVramSlice>; SWAPCHAIN_SLOTS],
    pub(in super::super) primary_tex: Option<RetainedVramTexture>,
    pub(in super::super) window_textures: Vec<RetainedWindowTexture>,
    pub(in super::super) retired_scenes: Vec<RetiredScene>,
    pub(in super::super) needs_full_gop_sync: bool,
    pub(in super::super) cpu_needs_full_redraw: bool,
    pub(in super::super) has_pending_retry: bool,
    pub(in super::super) logged_gpu_active: bool,
    pub(in super::super) gpu_timing: FrameTimingRing,
    pub(in super::super) cpu_timing: FrameTimingRing,
    pub(in super::super) ui_timing: FrameTimingRing,
    pub(in super::super) uploads: u64,
    pub(in super::super) zero_upload_frames: u64,
    pub(in super::super) upload_bytes: u64,
    pub(in super::super) alloc_failures: u64,
    pub(in super::super) fallback_frames: u64,
    pub(in super::super) backdrop_grants: BackdropGrantTable,
    pub(in super::super) protected_windows: Vec<HostWindowId>,
    pub(in super::super) backdrop_denied_requests: u64,
    pub(in super::super) protected_substitutions: u64,
    pub(in super::super) backdrop_client_reclaims: u64,
    pub(in super::super) planned_scratch: Vec<PlannedLayer>,
    pub(in super::super) ordered_ids_scratch: Vec<HostWindowId>,
    pub(in super::super) stale_ids_scratch: Vec<HostWindowId>,
    pub(in super::super) prepared_backings_scratch: Vec<PreparedLayerBacking>,
    pub(in super::super) retire_slices_scratch: Vec<(UiVramSlice, u64)>,
    pub(in super::super) upload_stage_scratch: Vec<u8>,
}

impl GpuCompositorState {
    pub(super) const fn new() -> Self {
        Self {
            preferred_backend: CompositorBackendKind::GpuTexturedQuad,
            active_backend: CompositorBackendKind::CpuReference,
            active_scene_gen: 0,
            width: 0,
            height: 0,
            swap_pitch_bytes: 0,
            scene: None,
            swap_slots: [None; SWAPCHAIN_SLOTS],
            primary_tex: None,
            window_textures: Vec::new(),
            retired_scenes: Vec::new(),
            needs_full_gop_sync: true,
            cpu_needs_full_redraw: false,
            has_pending_retry: false,
            logged_gpu_active: false,
            gpu_timing: FrameTimingRing::new(),
            cpu_timing: FrameTimingRing::new(),
            ui_timing: FrameTimingRing::new(),
            uploads: 0,
            zero_upload_frames: 0,
            upload_bytes: 0,
            alloc_failures: 0,
            fallback_frames: 0,
            backdrop_grants: BackdropGrantTable::new(),
            protected_windows: Vec::new(),
            backdrop_denied_requests: 0,
            protected_substitutions: 0,
            backdrop_client_reclaims: 0,
            planned_scratch: Vec::new(),
            ordered_ids_scratch: Vec::new(),
            stale_ids_scratch: Vec::new(),
            prepared_backings_scratch: Vec::new(),
            retire_slices_scratch: Vec::new(),
            upload_stage_scratch: Vec::new(),
        }
    }

    pub(in super::super) fn drain_retired_scenes(&mut self) {
        let mut i = 0;
        while i < self.retired_scenes.len() {
            if self.retired_scenes[i].can_reclaim() {
                let mut dead = self.retired_scenes.swap_remove(i);
                dead.retire_all_into_pool();
            } else {
                i += 1;
            }
        }
    }

    pub(in super::super) fn retire_active_scene(&mut self) {
        if let Some(scene) = self.scene.take() {
            let mut retired = RetiredScene {
                scene,
                swap_slots: [
                    self.swap_slots[0].take(),
                    self.swap_slots[1].take(),
                    self.swap_slots[2].take(),
                ],
                primary_tex: self.primary_tex.take(),
                window_textures: core::mem::take(&mut self.window_textures),
            };
            if retired.can_reclaim() {
                retired.retire_all_into_pool();
            } else {
                self.retired_scenes.push(retired);
            }
        }
        self.width = 0;
        self.height = 0;
        self.swap_pitch_bytes = 0;
        self.needs_full_gop_sync = true;
        self.has_pending_retry = false;
        if self.active_backend == CompositorBackendKind::GpuTexturedQuad {
            self.cpu_needs_full_redraw = true;
        }
        self.active_backend = CompositorBackendKind::CpuReference;
        GPU_VISIBLE_SEQ.store(0, Ordering::Release);
        SHADOW_SYNCED_SEQ.store(0, Ordering::Release);
    }

    pub(in super::super) fn force_detach_all(&mut self) {
        self.retire_active_scene();
        for mut dead in self.retired_scenes.drain(..) {
            dead.retire_all_into_pool();
        }
        self.planned_scratch.clear();
        self.planned_scratch.shrink_to_fit();
        self.ordered_ids_scratch.clear();
        self.ordered_ids_scratch.shrink_to_fit();
        self.stale_ids_scratch.clear();
        self.stale_ids_scratch.shrink_to_fit();
        self.prepared_backings_scratch.clear();
        self.prepared_backings_scratch.shrink_to_fit();
        self.retire_slices_scratch.clear();
        self.retire_slices_scratch.shrink_to_fit();
        self.upload_stage_scratch.clear();
        self.upload_stage_scratch.shrink_to_fit();
        self.active_scene_gen = self.active_scene_gen.wrapping_add(1);
    }

    pub(in super::super) fn ensure_initialized(
        &mut self,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        self.drain_retired_scenes();
        if self.scene.is_some()
            && self.width == width
            && self.height == height
            && self.swap_slots.iter().all(Option::is_some)
            && self.primary_tex.is_some()
        {
            return Ok(());
        }
        if INJECT_ALLOC_FAIL.swap(false, Ordering::AcqRel) {
            return Err(String::from("injected transactional allocation failure"));
        }
        let fp = TextureFootprint::compute(width, height, 4, false)
            .ok_or_else(|| String::from("invalid desktop swapchain dimensions"))?;
        // Transactional atomic bundle allocation: 3 swapchain slots + 1 primary background texture.
        // If this fails, any previously active scene/mode remains 100% untouched!
        let reqs = [
            (fp.pitch_size, 4096),
            (fp.pitch_size, 4096),
            (fp.pitch_size, 4096),
            (fp.pitch_size, 4096),
        ];
        let bundle = vram_arbiter::alloc_persistent_ui_bundle_fixed(&reqs, false, 1)?;
        // Bundle succeeded -> move old scene to deferred retirement (never reclaiming while
        // any CaptureLease or GPU fence is still live!).
        self.retire_active_scene();
        self.active_scene_gen = self.active_scene_gen.wrapping_add(1).max(1);
        self.swap_slots = [Some(bundle[0]), Some(bundle[1]), Some(bundle[2])];
        self.primary_tex = Some(RetainedVramTexture {
            width,
            height,
            pitch_bytes: fp.pitch_bytes as u32,
            slice: bundle[3],
            uploaded_rev: 0,
        });
        self.width = width;
        self.height = height;
        self.swap_pitch_bytes = fp.pitch_bytes as u32;
        let mut scene = CompositorScene::new(width, height);
        for &grant in self.backdrop_grants.grants() {
            scene.grant_backdrop(grant);
        }
        self.scene = Some(scene);
        self.needs_full_gop_sync = true;
        Ok(())
    }
}
