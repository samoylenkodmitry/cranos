//! Shared backend-independent compositor plan, window surface registry, per-buffer damage
//! tracking, atomic swapchain presentation, backdrop frost reference, and premultiplied SrcOver
//! pixel blender.
//!
//! Consumed identically by both the CPU reference backend (`CranposeHost`) and the GPU
//! textured-quad backend (`CranposeWgpuHost` / daily desktop GPU presenter):
//! - Focus, pointer capture, and menu identity key strictly on the authoritative shell
//!   [`HostWindowId`] for the mapped lifetime of a window (never on title strings). Resizing
//!   bumps only the backing's `backing_gen`, preserving drag capture and menu ownership.
//! - Unmap cancels any active grab and retires the [`HostWindowId`]; retired IDs are rejected
//!   if re-submitted so every remap uses a fresh authoritative ID.
//! - `content_rev` increments only when pixels change (pure move/raise/reorder reuses the
//!   retained surface/texture with zero rerenders and zero uploads).
//! - Unqueued/aborted plans (`abort_frame`) are cleanly separated from queued GPU submissions
//!   (`mark_queued` -> `on_gpu_fence_complete` -> `commit_present`). A queued slot requires
//!   `last_gpu_fence <= gpu_completed_fence` before reuse or publication; an aborted plan
//!   preserves damage and clamps retirements without retaining a fence that will never signal.
//! - Capture readers hold an opaque, single-use, non-`Copy` [`CaptureLease`] verified against
//!   scene identity, live reader ID, and slot generation.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::backdrop_effect::{
    BackdropClientId, BackdropEffectSpec, BackdropGrant, BackdropGrantTable, BackdropRejectReason,
    BackdropScratchPool, BackdropScratchStats, DEFAULT_PROTECTED_REDACTION_RGBA,
    MAX_CUMULATIVE_MARGIN_PX, ValidatedBackdropEffect,
};
use crate::focus_contract::{HostWindowId, MenuOwnerId, RunId};
use crate::openai_sse::push_u64_dec;

static NEXT_SCENE_ID: AtomicU64 = AtomicU64::new(1);

/// Axis-aligned pixel rectangle in screen or surface-local coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PixelRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl PixelRect {
    #[inline]
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }

    #[inline]
    pub const fn right(self) -> u32 {
        self.x.saturating_add(self.width)
    }

    #[inline]
    pub const fn bottom(self) -> u32 {
        self.y.saturating_add(self.height)
    }

    /// Clips signed rectangle `[x0..x1) x [y0..y1)` into `[0..max_w) x [0..max_h)`.
    pub fn clip_signed(x0: i32, y0: i32, x1: i32, y1: i32, max_w: u32, max_h: u32) -> Option<Self> {
        let cx0 = x0.max(0).min(max_w as i32);
        let cy0 = y0.max(0).min(max_h as i32);
        let cx1 = x1.max(0).min(max_w as i32);
        let cy1 = y1.max(0).min(max_h as i32);
        if cx1 <= cx0 || cy1 <= cy0 {
            None
        } else {
            Some(Self {
                x: cx0 as u32,
                y: cy0 as u32,
                width: (cx1 - cx0) as u32,
                height: (cy1 - cy0) as u32,
            })
        }
    }

    pub fn union(self, other: Self) -> Self {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        let x0 = self.x.min(other.x);
        let y0 = self.y.min(other.y);
        let x1 = self.right().max(other.right());
        let y1 = self.bottom().max(other.bottom());
        Self {
            x: x0,
            y: y0,
            width: x1 - x0,
            height: y1 - y0,
        }
    }

    pub fn intersect(self, other: Self) -> Option<Self> {
        let x0 = self.x.max(other.x);
        let y0 = self.y.max(other.y);
        let x1 = self.right().min(other.right());
        let y1 = self.bottom().min(other.bottom());
        if x1 <= x0 || y1 <= y0 {
            None
        } else {
            Some(Self {
                x: x0,
                y: y0,
                width: x1 - x0,
                height: y1 - y0,
            })
        }
    }

    /// Returns `true` when `self` completely covers `inner` (both non-empty).
    #[inline]
    pub const fn contains_rect(self, inner: Self) -> bool {
        !self.is_empty()
            && !inner.is_empty()
            && self.x <= inner.x
            && self.y <= inner.y
            && self.right() >= inner.right()
            && self.bottom() >= inner.bottom()
    }

    /// Number of pixels covered by this rectangle.
    #[inline]
    pub const fn area_px(self) -> u64 {
        (self.width as u64).saturating_mul(self.height as u64)
    }

    pub fn expand_clamped(self, pad: u32, max_w: u32, max_h: u32) -> Option<Self> {
        if self.is_empty() {
            return None;
        }
        Self::clip_signed(
            self.x as i32 - pad as i32,
            self.y as i32 - pad as i32,
            self.right() as i32 + pad as i32,
            self.bottom() as i32 + pad as i32,
            max_w,
            max_h,
        )
    }
}

#[inline]
pub fn union_opt_rect(acc: Option<PixelRect>, next: Option<PixelRect>) -> Option<PixelRect> {
    match (acc, next) {
        (None, b) => b.filter(|r| !r.is_empty()),
        (a, None) => a.filter(|r| !r.is_empty()),
        (Some(a), Some(b)) => {
            let u = a.union(b);
            (!u.is_empty()).then_some(u)
        }
    }
}

/// Active compositor backend reported by the running kernel image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompositorBackendKind {
    CpuReference,
    GpuTexturedQuad,
}

impl CompositorBackendKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CpuReference => "cpu_reference",
            Self::GpuTexturedQuad => "gpu_textured_quad",
        }
    }
}

/// Typed provider ownership binding (replaces string-title heuristics).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WindowProvider {
    /// Native Cranpose declarative surface owned by a host router `node_id`.
    Native { node_id: u64 },
    /// Multi-window protocol v2 guest surface (`(vm_binding_id, guest_window_id)`).
    GuestV2 {
        vm_binding_id: u64,
        guest_window_id: u64,
    },
    /// Dedicated single-window legacy VM surface.
    GuestDedicated { vm_binding_id: u64 },
}

/// Replaceable texture/pixel source descriptor (ready for zero-copy `#252` DMA-BUF import).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceImportKind {
    NativeRerender,
    GuestCpuUpload { commit_seq: u64 },
    ExternalVramImport { handle_id: u64, commit_seq: u64 },
}

/// Descriptor passed to [`CompositorScene::map_window`] carrying the authoritative shell
/// [`HostWindowId`] allocated by `ShellFocusState` / `live_window` / `WindowRouter`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowMapSpec {
    pub id: HostWindowId,
    pub run_id: RunId,
    pub menu_owner: Option<MenuOwnerId>,
    pub provider: WindowProvider,
    pub title: String,
    pub dst_x: i32,
    pub dst_y: i32,
    pub width: u32,
    pub height: u32,
    pub translucent: bool,
    pub opacity: u8,
    pub backdrop_blur_radius: u8,
}

/// One mapped desktop window tracked by [`CompositorScene`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowSurfaceEntry {
    pub id: HostWindowId,
    pub run_id: RunId,
    pub menu_owner: Option<MenuOwnerId>,
    pub provider: WindowProvider,
    pub title: String,
    /// Monotonic backing resource generation (increments ONLY on texture reallocation/resize).
    pub backing_gen: u64,
    /// Monotonic pixel content revision (increments ONLY when pixels change, never on move/raise).
    pub content_rev: u64,
    /// Last uploaded/rendered content revision consumed by the compositor backend.
    pub uploaded_rev: u64,
    /// Signed screen-space top-left X coordinate.
    pub dst_x: i32,
    /// Signed screen-space top-left Y coordinate.
    pub dst_y: i32,
    /// Surface backing width/height in pixels.
    pub surface_w: u32,
    pub surface_h: u32,
    /// Source crop rectangle inside `[0..surface_w) x [0..surface_h)`.
    pub src_crop: PixelRect,
    /// Layer opacity (`0..=255`).
    pub opacity: u8,
    /// Premultiplied alpha flag (false = opaque blit, true = premultiplied SrcOver).
    pub translucent: bool,
    /// Backdrop frosted-glass blur radius in pixels (`0` = disabled).
    pub backdrop_blur_radius: u8,
    /// Whether this surface carries protected content (e.g. lock screen, credentials, DRM)
    /// that must be redacted whenever an overlapping backdrop effect samples beneath it.
    pub protected: bool,
    /// Proof-carrying validated scoped backdrop effect attached via
    /// [`CompositorScene::set_window_backdrop_effect`].
    pub backdrop_effect: Option<ValidatedBackdropEffect>,
    pub visible: bool,
    /// Screen-space bounds as of the previous frame plan (for move/hide damage).
    pub prev_screen_bounds: Option<PixelRect>,
}

impl WindowSurfaceEntry {
    /// Returns `true` when this window requests any scoped backdrop sampling (validated
    /// effect chain or legacy box-frost radius).
    #[inline]
    pub const fn has_backdrop_effect(&self) -> bool {
        self.backdrop_effect.is_some() || self.backdrop_blur_radius > 0
    }

    /// Returns the validated cumulative sampling margin in pixels (always `<= MAX_CUMULATIVE_MARGIN_PX`).
    #[inline]
    pub fn effective_backdrop_margin_px(&self) -> u32 {
        if let Some(eff) = self.backdrop_effect {
            eff.cumulative_margin_px().min(MAX_CUMULATIVE_MARGIN_PX)
        } else {
            u32::from(self.backdrop_blur_radius).min(MAX_CUMULATIVE_MARGIN_PX)
        }
    }

    /// Returns the opaque substitution color used when this layer samples over protected surfaces.
    #[inline]
    pub fn protected_fallback_rgba(&self) -> [u8; 4] {
        self.backdrop_effect
            .map_or(DEFAULT_PROTECTED_REDACTION_RGBA, |eff| {
                eff.protected_fallback_rgba()
            })
    }

    pub fn screen_bounds(&self, screen_w: u32, screen_h: u32) -> Option<PixelRect> {
        if !self.visible || self.src_crop.is_empty() {
            return None;
        }
        PixelRect::clip_signed(
            self.dst_x,
            self.dst_y,
            self.dst_x.saturating_add(self.src_crop.width as i32),
            self.dst_y.saturating_add(self.src_crop.height as i32),
            screen_w,
            screen_h,
        )
    }

    pub fn contains_point(&self, px: i32, py: i32) -> bool {
        self.visible
            && px >= self.dst_x
            && py >= self.dst_y
            && px < self.dst_x.saturating_add(self.src_crop.width as i32)
            && py < self.dst_y.saturating_add(self.src_crop.height as i32)
    }
}

/// Ordered draw layer emitted in a [`CompositorScene::begin_frame`] plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedLayer {
    pub window_id: HostWindowId,
    pub backing_gen: u64,
    pub content_rev: u64,
    pub needs_upload: bool,
    pub dst_x: i32,
    pub dst_y: i32,
    pub src_crop: PixelRect,
    pub opacity: u8,
    pub translucent: bool,
    pub backdrop_blur_radius: u8,
    /// `true` when this surface carries protected content that backdrop samplers must redact.
    pub protected: bool,
    /// `true` when a scoped backdrop effect (even 0-px radius) is active on this layer.
    pub has_backdrop_effect: bool,
    /// Validated cumulative sampling margin in pixels (`<= MAX_CUMULATIVE_MARGIN_PX`).
    pub backdrop_margin_px: u32,
    /// Opaque redaction color substituted when sampling over protected surfaces below.
    pub protected_fallback_rgba: [u8; 4],
    /// `true` when at least one protected surface lies within this layer's backdrop sampling
    /// neighborhood in the current frame plan.
    pub substitutes_protected: bool,
}

/// Active multi-button pointer capture bound strictly to [`HostWindowId`] until the last
/// pressed button releases, the window unmaps, or capture is explicitly cancelled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PointerCapture {
    pub window_id: HostWindowId,
    pub pressed_buttons: u16,
    pub grab_dx: i32,
    pub grab_dy: i32,
}

/// Explicit swapchain submission handle separating GPU completion fence from visible present.
/// Carries private `scene_id` and per-plan `plan_serial` so stale plans from aborted retries
/// or prior scenes (e.g. across a mode switch) can never queue, abort, or present on a live scene.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameSubmission {
    scene_id: u64,
    plan_serial: u64,
    pub back_slot: usize,
    pub gpu_fence: u64,
    /// Exact screen pixels that must be written into `back_slot`.
    pub damage: PixelRect,
    /// Clean pre-frost backdrop region required to evaluate `damage` without edge seams
    /// (equals `damage` when no frosted glass window intersects).
    pub read_bounds: PixelRect,
    pub submitted_damage_epoch: u64,
}

impl FrameSubmission {
    #[inline]
    pub const fn plan_serial(&self) -> u64 {
        self.plan_serial
    }
}

/// Opaque single-use capture lease pinning a completed front buffer slot against both
/// swapchain reuse and VRAM deletion across subsequent flips.
///
/// Deliberately NOT `Copy` or `Clone` and validated against scene identity, unique live
/// reader ID, and slot generation upon [`CompositorScene::release_capture_lease`].
#[derive(Debug, PartialEq, Eq)]
pub struct CaptureLease {
    scene_id: u64,
    reader_id: u64,
    slot: usize,
    slot_gen: u64,
    visible_seq: u64,
}

impl CaptureLease {
    #[inline]
    pub const fn slot(&self) -> usize {
        self.slot
    }

    #[inline]
    pub const fn visible_seq(&self) -> u64 {
        self.visible_seq
    }

    #[inline]
    pub const fn reader_id(&self) -> u64 {
        self.reader_id
    }

    #[inline]
    pub const fn slot_gen(&self) -> u64 {
        self.slot_gen
    }
}

/// Number of swapchain buffer slots (front + back + 1 spare slot when capture pins front).
pub const SWAPCHAIN_SLOTS: usize = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SlotDamageState {
    // Accumulated screen damage not yet composited onto this buffer.
    pending_damage: Option<PixelRect>,
    // Damage accumulated strictly AFTER the current in-flight submit started on this slot.
    post_submit_damage: Option<PixelRect>,
    // Active capture readers holding this slot immutable.
    capture_pins: u32,
    // Monotonic generation bumped on every queued write or front promotion of this slot.
    slot_gen: u64,
    // Last GPU fence actually queued onto this slot (`0` initially).
    last_gpu_fence: u64,
    // Last visible present sequence published from this slot.
    visible_seq: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InFlightFrame {
    submission: FrameSubmission,
    queued: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ActiveCaptureLease {
    reader_id: u64,
    slot: usize,
    slot_gen: u64,
}

/// Retired texture backing awaiting GPU fence completion and capture unpin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetiredBacking {
    pub window_id: HostWindowId,
    pub backing_gen: u64,
    pub retire_after_gpu_fence: u64,
}

/// Outcome returned when aborting an unsubmitted frame plan via [`CompositorScene::abort_frame`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AbortedFrame {
    pub aborted_fence: u64,
    pub fallback_fence: u64,
    pub freed_backings: Vec<RetiredBacking>,
}

/// Backend-independent multi-window compositor state machine.
pub struct CompositorScene {
    scene_id: u64,
    screen_w: u32,
    screen_h: u32,
    next_backing_gen: u64,
    windows: Vec<WindowSurfaceEntry>,
    retired_window_ids: Vec<HostWindowId>,
    focused_window: Option<HostWindowId>,
    pointer_capture: Option<PointerCapture>,
    // Pending damage accumulated since the previous `begin_frame()` sync.
    unflushed_damage: Option<PixelRect>,
    damage_epoch: u64,
    presented_damage_epoch: u64,
    slots: [SlotDamageState; SWAPCHAIN_SLOTS],
    front_slot: usize,
    in_flight: Option<InFlightFrame>,
    next_plan_serial: u64,
    last_queued_fence: u64,
    gpu_completed_fence: u64,
    visible_seq: u64,
    next_capture_reader_id: u64,
    active_capture_leases: Vec<ActiveCaptureLease>,
    retired_backings: Vec<RetiredBacking>,
    stale_completions_rejected: u64,
    skipped_presents: u64,
    aborted_frames: u64,
    backdrop_grants: BackdropGrantTable,
    backdrop_scratch: BackdropScratchPool,
    backdrop_denied_requests: u64,
    protected_substitutions: u64,
    protected_rects_scratch: Vec<PixelRect>,
    z_order_scratch: Vec<usize>,
}

impl CompositorScene {
    pub fn new(screen_w: u32, screen_h: u32) -> Self {
        Self::with_backdrop_pool(screen_w, screen_h, BackdropScratchPool::with_defaults())
    }

    /// Creates a compositor scene with an explicit size-classed backdrop VRAM scratch pool.
    pub fn with_backdrop_pool(
        screen_w: u32,
        screen_h: u32,
        backdrop_scratch: BackdropScratchPool,
    ) -> Self {
        let full = PixelRect::new(0, 0, screen_w, screen_h);
        let mut slots = [SlotDamageState::default(); SWAPCHAIN_SLOTS];
        for s in &mut slots {
            s.pending_damage = Some(full);
            s.slot_gen = 1;
        }
        Self {
            scene_id: NEXT_SCENE_ID.fetch_add(1, Ordering::Relaxed),
            screen_w,
            screen_h,
            next_backing_gen: 1,
            windows: Vec::new(),
            retired_window_ids: Vec::new(),
            focused_window: None,
            pointer_capture: None,
            unflushed_damage: Some(full),
            damage_epoch: 1,
            presented_damage_epoch: 0,
            slots,
            front_slot: 0,
            in_flight: None,
            next_plan_serial: 1,
            last_queued_fence: 0,
            gpu_completed_fence: 0,
            visible_seq: 0,
            next_capture_reader_id: 1,
            active_capture_leases: Vec::new(),
            retired_backings: Vec::new(),
            stale_completions_rejected: 0,
            skipped_presents: 0,
            aborted_frames: 0,
            backdrop_grants: BackdropGrantTable::new(),
            backdrop_scratch,
            backdrop_denied_requests: 0,
            protected_substitutions: 0,
            protected_rects_scratch: Vec::new(),
            z_order_scratch: Vec::new(),
        }
    }

    pub const fn screen_size(&self) -> (u32, u32) {
        (self.screen_w, self.screen_h)
    }

    pub const fn front_slot(&self) -> usize {
        self.front_slot
    }

    pub const fn visible_seq(&self) -> u64 {
        self.visible_seq
    }

    pub const fn last_queued_fence(&self) -> u64 {
        self.last_queued_fence
    }

    pub const fn gpu_completed_fence(&self) -> u64 {
        self.gpu_completed_fence
    }

    pub const fn focused_window(&self) -> Option<HostWindowId> {
        self.focused_window
    }

    pub const fn pointer_capture(&self) -> Option<PointerCapture> {
        self.pointer_capture
    }

    pub const fn stale_completions_rejected(&self) -> u64 {
        self.stale_completions_rejected
    }

    pub const fn skipped_presents(&self) -> u64 {
        self.skipped_presents
    }

    pub const fn aborted_frames(&self) -> u64 {
        self.aborted_frames
    }

    pub const fn next_backing_gen(&self) -> u64 {
        self.next_backing_gen
    }

    pub fn backdrop_grants(&self) -> &BackdropGrantTable {
        &self.backdrop_grants
    }

    pub fn backdrop_scratch_stats(&self) -> BackdropScratchStats {
        self.backdrop_scratch.stats()
    }

    pub const fn backdrop_denied_requests(&self) -> u64 {
        self.backdrop_denied_requests
    }

    pub const fn protected_substitutions(&self) -> u64 {
        self.protected_substitutions
    }

    /// Grants a client application bounded scoped-backdrop sampling capability.
    pub fn grant_backdrop(&mut self, grant: BackdropGrant) {
        self.backdrop_grants.grant(grant);
    }

    /// Revokes a client application's backdrop capability, strips active backdrop effects from
    /// all of its windows, damages their bounds, and reclaims all of its scratch VRAM bytes.
    pub fn revoke_backdrop(&mut self, client_id: BackdropClientId) -> u64 {
        let _ = self.backdrop_grants.revoke(client_id);
        let run_id = RunId(client_id.0);
        let mut dmg = None;
        for win in &mut self.windows {
            if win.run_id == run_id && win.has_backdrop_effect() {
                win.backdrop_effect = None;
                win.backdrop_blur_radius = 0;
                dmg = union_opt_rect(dmg, win.screen_bounds(self.screen_w, self.screen_h));
            }
        }
        self.add_damage(dmg);
        self.backdrop_scratch.reclaim_client(client_id)
    }

    /// Marks or clears protected-content isolation on a mapped window (damaging its screen
    /// bounds so any overlapping backdrop samplers immediately switch to redaction).
    pub fn set_window_protected(&mut self, id: HostWindowId, protected: bool) -> bool {
        let Some(win) = self.windows.iter_mut().find(|w| w.id == id) else {
            return false;
        };
        if win.protected == protected {
            return false;
        }
        win.protected = protected;
        let bounds = win.screen_bounds(self.screen_w, self.screen_h);
        self.add_damage(bounds);
        true
    }

    /// Validates and attaches a scoped backdrop effect to `id` fail-closed:
    /// checks the window's owning client grant, hard pass/margin/uniform/read-only ceilings,
    /// and reserves size-classed scratch memory. On any failure, increments
    /// `backdrop_denied_requests` and leaves the window untouched.
    pub fn set_window_backdrop_effect(
        &mut self,
        id: HostWindowId,
        spec: BackdropEffectSpec,
    ) -> Result<ValidatedBackdropEffect, BackdropRejectReason> {
        let Some(idx) = self.windows.iter().position(|w| w.id == id) else {
            self.backdrop_denied_requests += 1;
            return Err(BackdropRejectReason::UnknownWindow);
        };
        let client_id = BackdropClientId(self.windows[idx].run_id.0);
        let (surface_w, surface_h) = (self.windows[idx].surface_w, self.windows[idx].surface_h);
        let (validated, grant) = match self.backdrop_grants.validate_for_client(client_id, &spec) {
            Ok(pair) => pair,
            Err(reason) => {
                self.backdrop_denied_requests += 1;
                return Err(reason);
            }
        };
        let Some(req_bytes) = validated.required_scratch_bytes(surface_w, surface_h) else {
            self.backdrop_denied_requests += 1;
            return Err(BackdropRejectReason::InvalidScratchExtent);
        };
        if let Err(reason) = self.backdrop_scratch.replace_window_reservation(
            client_id,
            id,
            req_bytes,
            grant.max_scratch_bytes,
        ) {
            self.backdrop_denied_requests += 1;
            return Err(reason);
        }
        let win = &mut self.windows[idx];
        win.backdrop_effect = Some(validated);
        win.backdrop_blur_radius = validated
            .cumulative_margin_px()
            .min(MAX_CUMULATIVE_MARGIN_PX) as u8;
        let bounds = win.screen_bounds(self.screen_w, self.screen_h);
        self.add_damage(bounds);
        Ok(validated)
    }

    /// Removes any scoped backdrop effect from `id` and reclaims its scratch reservation.
    pub fn clear_window_backdrop_effect(&mut self, id: HostWindowId) -> bool {
        let Some(idx) = self.windows.iter().position(|w| w.id == id) else {
            return false;
        };
        let had = self.windows[idx].has_backdrop_effect();
        self.windows[idx].backdrop_effect = None;
        self.windows[idx].backdrop_blur_radius = 0;
        let _ = self.backdrop_scratch.reclaim_window(id);
        if had {
            let bounds = self.windows[idx].screen_bounds(self.screen_w, self.screen_h);
            self.add_damage(bounds);
        }
        had
    }

    /// Handles client death/termination: unmaps all windows belonging to `client_id`, revokes
    /// its backdrop grant, and reclaims 100% of its VRAM scratch bytes.
    pub fn on_client_died(&mut self, client_id: BackdropClientId) -> u64 {
        let run_id = RunId(client_id.0);
        let mut reclaimed = self.backdrop_scratch.reclaim_client(client_id);
        while let Some(pos) = self.windows.iter().position(|w| w.run_id == run_id) {
            let wid = self.windows[pos].id;
            let _ = self.unmap_window(wid);
        }
        let _ = self.backdrop_grants.revoke(client_id);
        reclaimed = reclaimed.saturating_add(self.backdrop_scratch.reclaim_client(client_id));
        reclaimed
    }

    /// Formats compact compositor scene diagnostics as JSON into `out` with zero allocations
    /// once `out` has capacity.
    pub fn write_status_json_into(&self, out: &mut String) {
        out.clear();
        out.push_str("{\"scene_id\":");
        push_u64_dec(out, self.scene_id);
        out.push_str(",\"screen_w\":");
        push_u64_dec(out, u64::from(self.screen_w));
        out.push_str(",\"screen_h\":");
        push_u64_dec(out, u64::from(self.screen_h));
        out.push_str(",\"windows\":");
        push_u64_dec(out, self.windows.len() as u64);
        out.push_str(",\"focused_window\":");
        match self.focused_window {
            Some(id) => push_u64_dec(out, id.0),
            None => out.push_str("null"),
        }
        out.push_str(",\"front_slot\":");
        push_u64_dec(out, self.front_slot as u64);
        out.push_str(",\"visible_seq\":");
        push_u64_dec(out, self.visible_seq);
        out.push_str(",\"last_queued_fence\":");
        push_u64_dec(out, self.last_queued_fence);
        out.push_str(",\"gpu_completed_fence\":");
        push_u64_dec(out, self.gpu_completed_fence);
        out.push_str(",\"has_unpresented_damage\":");
        out.push_str(if self.has_unpresented_damage() {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"aborted_frames\":");
        push_u64_dec(out, self.aborted_frames);
        out.push_str(",\"skipped_presents\":");
        push_u64_dec(out, self.skipped_presents);
        out.push_str(",\"stale_completions_rejected\":");
        push_u64_dec(out, self.stale_completions_rejected);
        out.push_str(",\"protected_substitutions\":");
        push_u64_dec(out, self.protected_substitutions);
        out.push('}');
    }

    /// Returns `true` when scene mutations exist that have not yet been committed to the live
    /// visible front buffer (distinguishes swapchain/capture back-pressure from genuinely idle).
    pub const fn has_unpresented_damage(&self) -> bool {
        self.presented_damage_epoch < self.damage_epoch
    }

    pub fn active_capture_lease_count(&self) -> usize {
        self.active_capture_leases.len()
    }

    pub fn slot_capture_pins(&self) -> [u32; SWAPCHAIN_SLOTS] {
        [
            self.slots[0].capture_pins,
            self.slots[1].capture_pins,
            self.slots[2].capture_pins,
        ]
    }

    pub fn slot_last_gpu_fence(&self, slot: usize) -> Option<u64> {
        self.slots.get(slot).map(|s| s.last_gpu_fence)
    }

    pub fn retired_backings(&self) -> &[RetiredBacking] {
        &self.retired_backings
    }

    pub fn windows(&self) -> &[WindowSurfaceEntry] {
        &self.windows
    }

    pub fn window(&self, id: HostWindowId) -> Option<&WindowSurfaceEntry> {
        self.windows.iter().find(|w| w.id == id)
    }

    /// Typed lookup by provider (replaces string-title parsing).
    pub fn find_by_provider(&self, provider: WindowProvider) -> Option<&WindowSurfaceEntry> {
        self.windows.iter().find(|w| w.provider == provider)
    }

    /// Returns the menu owner bound to the currently focused [`HostWindowId`].
    pub fn focused_menu_owner(&self) -> Option<MenuOwnerId> {
        let id = self.focused_window?;
        self.window(id).and_then(|w| w.menu_owner)
    }

    /// Maps a window using the authoritative [`HostWindowId`] assigned by the shell/router
    /// (e.g. `ShellFocusState` or `live_window`). Rejects duplicate live IDs or retired IDs.
    pub fn map_window(&mut self, spec: WindowMapSpec) -> bool {
        if self.windows.iter().any(|w| w.id == spec.id)
            || self.retired_window_ids.contains(&spec.id)
        {
            return false;
        }
        let backing_gen = self.next_backing_gen;
        self.next_backing_gen += 1;
        let w = spec.width.max(1);
        let h = spec.height.max(1);
        let entry = WindowSurfaceEntry {
            id: spec.id,
            run_id: spec.run_id,
            menu_owner: spec.menu_owner,
            provider: spec.provider,
            title: spec.title,
            backing_gen,
            content_rev: 1,
            uploaded_rev: 0,
            dst_x: spec.dst_x,
            dst_y: spec.dst_y,
            surface_w: w,
            surface_h: h,
            src_crop: PixelRect::new(0, 0, w, h),
            opacity: spec.opacity,
            translucent: spec.translucent,
            backdrop_blur_radius: spec
                .backdrop_blur_radius
                .min(MAX_CUMULATIVE_MARGIN_PX as u8),
            protected: false,
            backdrop_effect: None,
            visible: true,
            prev_screen_bounds: None,
        };
        let bounds = entry.screen_bounds(self.screen_w, self.screen_h);
        self.windows.push(entry);
        self.focused_window = Some(spec.id);
        self.add_damage(bounds);
        true
    }

    /// Consumes the authoritative back-to-front z-order resolved by the shell/router
    /// (including modal and popup policy), damaging only windows whose stacking position changed
    /// without bumping `content_rev`.
    pub fn sync_z_order(&mut self, ordered_ids: &[HostWindowId], focused: Option<HostWindowId>) {
        let n = self.windows.len();
        let exact_match = ordered_ids.len() == n
            && self
                .windows
                .iter()
                .zip(ordered_ids.iter())
                .all(|(w, &id)| w.id == id);

        if !exact_match {
            self.z_order_scratch.clear();
            if n <= 64 {
                let mut listed_mask: u64 = 0;
                let mut listed_indices = [0usize; 64];
                let mut listed_len = 0usize;
                for &id in ordered_ids {
                    if let Some(old_idx) = self.windows.iter().position(|w| w.id == id) {
                        let bit = 1u64 << old_idx;
                        if (listed_mask & bit) == 0 {
                            listed_mask |= bit;
                            listed_indices[listed_len] = old_idx;
                            listed_len += 1;
                        }
                    }
                }
                let full_mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
                let mut unlisted_mask = (!listed_mask) & full_mask;
                while unlisted_mask != 0 {
                    let old_idx = unlisted_mask.trailing_zeros() as usize;
                    unlisted_mask &= unlisted_mask - 1;
                    self.z_order_scratch.push(old_idx);
                }
                self.z_order_scratch
                    .extend_from_slice(&listed_indices[..listed_len]);
            } else {
                for (old_idx, w) in self.windows.iter().enumerate() {
                    if !ordered_ids.contains(&w.id) {
                        self.z_order_scratch.push(old_idx);
                    }
                }
                for &id in ordered_ids {
                    if let Some(old_idx) = self.windows.iter().position(|w| w.id == id)
                        && !self.z_order_scratch.contains(&old_idx)
                    {
                        self.z_order_scratch.push(old_idx);
                    }
                }
            }

            let mut damage = None;
            let mut moved = false;
            if self.z_order_scratch.len() == n {
                for (new_idx, &old_idx) in self.z_order_scratch.iter().enumerate() {
                    if new_idx != old_idx {
                        moved = true;
                        damage = union_opt_rect(
                            damage,
                            self.windows[old_idx].screen_bounds(self.screen_w, self.screen_h),
                        );
                    }
                }
            }
            if moved {
                for i in 0..n {
                    let target0 = self.z_order_scratch[i];
                    if target0 == usize::MAX || target0 == i {
                        continue;
                    }
                    let mut cur = i;
                    loop {
                        let target = self.z_order_scratch[cur];
                        self.z_order_scratch[cur] = usize::MAX;
                        if target == i || target >= n {
                            break;
                        }
                        self.windows.swap(cur, target);
                        cur = target;
                    }
                }
                self.add_damage(damage);
            }
        }

        if let Some(fid) = focused
            && self.windows.iter().any(|w| w.id == fid && w.visible)
        {
            self.focused_window = Some(fid);
        } else if focused.is_none() {
            self.focused_window = None;
        }
    }

    /// Unmaps a window, immediately cancelling any pointer grab on it, retiring its
    /// [`HostWindowId`] and backing texture after the active GPU fence, and damaging its area.
    pub fn unmap_window(&mut self, id: HostWindowId) -> bool {
        let Some(idx) = self.windows.iter().position(|w| w.id == id) else {
            return false;
        };
        let removed = self.windows.remove(idx);
        let _ = self.backdrop_scratch.reclaim_window(removed.id);
        self.retired_window_ids.push(removed.id);
        let cur = removed.screen_bounds(self.screen_w, self.screen_h);
        let prev = removed.prev_screen_bounds;
        self.add_damage(union_opt_rect(cur, prev));
        if self.pointer_capture.is_some_and(|c| c.window_id == id) {
            self.pointer_capture = None;
        }
        if self.focused_window == Some(id) {
            self.focused_window = self.windows.iter().rev().find(|w| w.visible).map(|w| w.id);
        }
        let retire_fence = self.active_retire_fence();
        self.retired_backings.push(RetiredBacking {
            window_id: removed.id,
            backing_gen: removed.backing_gen,
            retire_after_gpu_fence: retire_fence,
        });
        true
    }

    /// Moves a window without modifying `content_rev` or `backing_gen` (zero rerender/upload).
    pub fn move_window(&mut self, id: HostWindowId, new_x: i32, new_y: i32) -> bool {
        let Some(win) = self.windows.iter_mut().find(|w| w.id == id) else {
            return false;
        };
        if win.dst_x == new_x && win.dst_y == new_y {
            return false;
        }
        let old_bounds = win.screen_bounds(self.screen_w, self.screen_h);
        win.dst_x = new_x;
        win.dst_y = new_y;
        let new_bounds = win.screen_bounds(self.screen_w, self.screen_h);
        let dmg = union_opt_rect(old_bounds, new_bounds);
        self.add_damage(dmg);
        true
    }

    /// Raises a window to top of stacking order and focuses it without modifying `content_rev`.
    pub fn raise_and_focus(&mut self, id: HostWindowId) -> bool {
        let Some(idx) = self.windows.iter().position(|w| w.id == id) else {
            return false;
        };
        if !self.windows[idx].visible {
            return false;
        }
        let moved = idx + 1 != self.windows.len();
        if moved {
            let win = self.windows.remove(idx);
            let bounds = win.screen_bounds(self.screen_w, self.screen_h);
            self.windows.push(win);
            self.add_damage(bounds);
        }
        self.focused_window = Some(id);
        true
    }

    /// Toggles window visibility, damaging the exposed/covered area cleanly.
    pub fn set_visible(&mut self, id: HostWindowId, visible: bool) -> bool {
        let Some(win) = self.windows.iter_mut().find(|w| w.id == id) else {
            return false;
        };
        if win.visible == visible {
            return false;
        }
        let old_bounds = win.screen_bounds(self.screen_w, self.screen_h);
        win.visible = visible;
        let new_bounds = win.screen_bounds(self.screen_w, self.screen_h);
        if !visible {
            if self.pointer_capture.is_some_and(|c| c.window_id == id) {
                self.pointer_capture = None;
            }
            if self.focused_window == Some(id) {
                self.focused_window = self.windows.iter().rev().find(|w| w.visible).map(|w| w.id);
            }
        }
        self.add_damage(union_opt_rect(old_bounds, new_bounds));
        true
    }

    /// Changes the opacity of a layer without an upload.
    pub fn set_opacity(&mut self, id: HostWindowId, opacity: u8) -> bool {
        let Some(win) = self
            .windows
            .iter_mut()
            .find(|w| w.id == id && w.opacity != opacity)
        else {
            return false;
        };
        win.opacity = opacity;
        let bounds = win
            .visible
            .then(|| win.screen_bounds(self.screen_w, self.screen_h))
            .flatten();
        self.add_damage(bounds);
        true
    }

    /// Resizes a window's backing texture: bumps `backing_gen` and `content_rev`, retires the
    /// old backing after the active GPU fence, and preserves `HostWindowId`, focus, menu owner,
    /// and any active pointer capture.
    pub fn resize_window(&mut self, id: HostWindowId, new_w: u32, new_h: u32) -> Option<u64> {
        let new_w = new_w.max(1);
        let new_h = new_h.max(1);
        let idx = self.windows.iter().position(|w| w.id == id)?;
        let old_bounds = self.windows[idx].screen_bounds(self.screen_w, self.screen_h);
        let old_gen = self.windows[idx].backing_gen;
        let new_gen = self.next_backing_gen;
        self.next_backing_gen += 1;
        let retire_fence = self.active_retire_fence();

        let win = &mut self.windows[idx];
        win.surface_w = new_w;
        win.surface_h = new_h;
        win.src_crop = PixelRect::new(0, 0, new_w, new_h);
        win.backing_gen = new_gen;
        win.content_rev += 1;
        let run_id = win.run_id;
        let active_effect = win.backdrop_effect;
        let new_bounds = win.screen_bounds(self.screen_w, self.screen_h);

        if let Some(eff) = active_effect {
            let client_id = BackdropClientId(run_id.0);
            let keep = self
                .backdrop_grants
                .get(client_id)
                .and_then(|grant| {
                    let req = eff.required_scratch_bytes(new_w, new_h)?;
                    self.backdrop_scratch
                        .replace_window_reservation(client_id, id, req, grant.max_scratch_bytes)
                        .ok()
                })
                .is_some();
            if !keep {
                self.windows[idx].backdrop_effect = None;
                self.windows[idx].backdrop_blur_radius = 0;
                let _ = self.backdrop_scratch.reclaim_window(id);
                self.backdrop_denied_requests += 1;
            }
        }

        self.retired_backings.push(RetiredBacking {
            window_id: id,
            backing_gen: old_gen,
            retire_after_gpu_fence: retire_fence,
        });
        self.add_damage(union_opt_rect(old_bounds, new_bounds));
        Some(new_gen)
    }

    /// Marks window content pixels dirty (e.g. Cranpose dirty area or new guest commit_seq).
    /// Rejects stale completions whose `expected_backing_gen` no longer matches the live backing.
    pub fn mark_content_dirty(
        &mut self,
        id: HostWindowId,
        expected_backing_gen: u64,
        local_dirty: Option<PixelRect>,
    ) -> bool {
        let Some(idx) = self.windows.iter().position(|w| w.id == id) else {
            self.stale_completions_rejected += 1;
            return false;
        };
        if self.windows[idx].backing_gen != expected_backing_gen {
            self.stale_completions_rejected += 1;
            return false;
        }
        let win = &mut self.windows[idx];
        win.content_rev += 1;
        let screen_dirty = if !win.visible {
            None
        } else if let Some(ld) = local_dirty {
            PixelRect::clip_signed(
                win.dst_x.saturating_add(ld.x as i32),
                win.dst_y.saturating_add(ld.y as i32),
                win.dst_x.saturating_add(ld.right() as i32),
                win.dst_y.saturating_add(ld.bottom() as i32),
                self.screen_w,
                self.screen_h,
            )
        } else {
            win.screen_bounds(self.screen_w, self.screen_h)
        };
        self.add_damage(screen_dirty);
        true
    }

    /// Damages the primary desktop background region (e.g. wallpaper/bar/dock update).
    pub fn mark_background_dirty(&mut self, rect: PixelRect) {
        let clipped = PixelRect::clip_signed(
            rect.x as i32,
            rect.y as i32,
            rect.right() as i32,
            rect.bottom() as i32,
            self.screen_w,
            self.screen_h,
        );
        self.add_damage(clipped);
    }

    /// Pointer press hit-testing in top-to-bottom stacking order; if a pointer capture is
    /// already active on a live visible window, preserves the original capture and adds `button`
    /// to its `pressed_buttons` mask instead of overwriting capture with another window under
    /// the cursor.
    pub fn pointer_down(&mut self, px: i32, py: i32, button: u8) -> Option<HostWindowId> {
        let mask = 1u16.checked_shl(u32::from(button))?;
        if let Some(mut cap) = self.pointer_capture {
            if self
                .windows
                .iter()
                .any(|w| w.id == cap.window_id && w.visible)
            {
                cap.pressed_buttons |= mask;
                self.pointer_capture = Some(cap);
                return Some(cap.window_id);
            }
            self.pointer_capture = None;
        }
        let hit = self
            .windows
            .iter()
            .rev()
            .find(|w| w.contains_point(px, py))
            .map(|w| w.id)?;
        self.pointer_down_on(hit, px, py, button)
    }

    /// Pointer press routed to an explicit router-resolved `target` (respecting modal/popup
    /// policy resolved by `ShellFocusState` / `WindowRouter`). Preserves an active capture
    /// through the last pressed button unless explicitly cancelled.
    pub fn pointer_down_on(
        &mut self,
        target: HostWindowId,
        px: i32,
        py: i32,
        button: u8,
    ) -> Option<HostWindowId> {
        let mask = 1u16.checked_shl(u32::from(button))?;
        if let Some(mut cap) = self.pointer_capture {
            if self
                .windows
                .iter()
                .any(|w| w.id == cap.window_id && w.visible)
            {
                cap.pressed_buttons |= mask;
                self.pointer_capture = Some(cap);
                return Some(cap.window_id);
            }
            self.pointer_capture = None;
        }
        let (wx, wy) = self
            .windows
            .iter()
            .find(|w| w.id == target && w.visible)
            .map(|w| (w.dst_x, w.dst_y))?;
        self.raise_and_focus(target);
        self.pointer_capture = Some(PointerCapture {
            window_id: target,
            pressed_buttons: mask,
            grab_dx: px - wx,
            grab_dy: py - wy,
        });
        Some(target)
    }

    /// Pointer release delivers button-up to the original captured [`HostWindowId`] across
    /// multi-button chords and mid-drag resizes, clearing capture only when the last pressed
    /// button releases (or on unmap / explicit [`Self::cancel_pointer_capture`]).
    pub fn pointer_up(&mut self, button: u8) -> Option<HostWindowId> {
        let mask = 1u16.checked_shl(u32::from(button))?;
        let mut cap = self.pointer_capture?;
        if (cap.pressed_buttons & mask) == 0 {
            return None;
        }
        cap.pressed_buttons &= !mask;
        let owner = cap.window_id;
        if cap.pressed_buttons == 0 {
            self.pointer_capture = None;
        } else {
            self.pointer_capture = Some(cap);
        }
        Some(owner)
    }

    /// Explicitly cancels any active pointer capture (e.g. popup grab dismissal or Escape).
    pub fn cancel_pointer_capture(&mut self) -> Option<HostWindowId> {
        self.pointer_capture.take().map(|c| c.window_id)
    }

    // Records new screen damage into every swapchain slot (preserving post-submit damage on
    // an in-flight slot so a second change during submit is never lost).
    fn add_damage(&mut self, rect: Option<PixelRect>) {
        let Some(r) = rect.filter(|r| !r.is_empty()) else {
            return;
        };
        self.damage_epoch += 1;
        self.unflushed_damage = union_opt_rect(self.unflushed_damage, Some(r));
        let in_flight_slot = self.in_flight.map(|f| f.submission.back_slot);
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if Some(idx) == in_flight_slot {
                slot.post_submit_damage = union_opt_rect(slot.post_submit_damage, Some(r));
            } else {
                slot.pending_damage = union_opt_rect(slot.pending_damage, Some(r));
            }
        }
    }

    /// Fence that newly retired resources must wait for before reclamation.
    /// If an unqueued frame plan is later cancelled via [`Self::abort_frame`], retirements
    /// waiting on that tentative fence are clamped back down to `last_queued_fence`.
    pub fn active_retire_fence(&self) -> u64 {
        self.in_flight
            .map(|f| f.submission.gpu_fence)
            .unwrap_or(self.last_queued_fence)
    }

    /// Selects an eligible back buffer (`!= front_slot`, `capture_pins == 0`, AND
    /// `last_gpu_fence <= gpu_completed_fence`) and computes the ordered draw plan + damaged
    /// write rect + frost backdrop read rect.
    ///
    /// Does NOT advance `last_queued_fence`, `front_slot`, or `visible_seq`. The caller must
    /// follow up with either:
    /// - [`Self::mark_queued`] once submitted to the GPU queue, followed by
    ///   [`Self::on_gpu_fence_complete`] and [`Self::commit_present`], OR
    /// - [`Self::abort_frame`] if submission was rejected/cancelled before entering the GPU queue.
    pub fn begin_frame(&mut self) -> Option<(FrameSubmission, Vec<PlannedLayer>)> {
        let mut layers = Vec::with_capacity(self.windows.len());
        let sub = self.begin_frame_into(&mut layers)?;
        Some((sub, layers))
    }

    /// Allocation-free steady-state variant of [`Self::begin_frame`] writing planned layers into
    /// a caller-owned `layers_out` buffer.
    pub fn begin_frame_into(
        &mut self,
        layers_out: &mut Vec<PlannedLayer>,
    ) -> Option<FrameSubmission> {
        layers_out.clear();
        if self.in_flight.is_some() {
            return None;
        }
        // Round-robin past `front_slot` so all 3 swapchain slots cycle evenly and never
        // bounce immediately back onto a just-presented slot when a third slot is free.
        let back_slot = (1..SWAPCHAIN_SLOTS)
            .map(|off| (self.front_slot + off) % SWAPCHAIN_SLOTS)
            .find(|&i| {
                self.slots[i].capture_pins == 0
                    && self.slots[i].last_gpu_fence <= self.gpu_completed_fence
            })?;
        let raw_damage = self.slots[back_slot].pending_damage?;

        // Pass 1 (bottom-to-top): propagate damage upward through every stacked backdrop window
        // whose validated sampling neighborhood intersects the changed pixels (including changes
        // outside the window edge within `effective_backdrop_margin_px()`).
        let mut damage = raw_damage;
        for win in &self.windows {
            let r = win.effective_backdrop_margin_px();
            if !win.visible || r == 0 {
                continue;
            }
            let Some(wb) = win.screen_bounds(self.screen_w, self.screen_h) else {
                continue;
            };
            let Some(influence) = wb.expand_clamped(r, self.screen_w, self.screen_h) else {
                continue;
            };
            if influence.intersect(damage).is_some()
                && let Some(affected) = damage
                    .expand_clamped(r, self.screen_w, self.screen_h)
                    .and_then(|e| e.intersect(wb))
            {
                damage = damage.union(affected);
            }
        }

        // Pass 2 (top-to-bottom): expand clean backdrop read bounds so every stacked backdrop
        // layer evaluates its sampling kernel from clean pre-layer backdrop pixels with zero seams.
        let mut read_bounds = damage;
        for win in self.windows.iter().rev() {
            let r = win.effective_backdrop_margin_px();
            if !win.visible || r == 0 {
                continue;
            }
            let Some(wb) = win.screen_bounds(self.screen_w, self.screen_h) else {
                continue;
            };
            if wb.intersect(read_bounds).is_some()
                && let Some(expanded) = read_bounds.expand_clamped(r, self.screen_w, self.screen_h)
            {
                read_bounds = expanded;
            }
        }

        let tentative_gpu_fence = self.last_queued_fence + 1;
        self.slots[back_slot].post_submit_damage = None;
        self.unflushed_damage = None;

        let subs = collect_planned_layers_into(
            &mut self.windows,
            self.screen_w,
            self.screen_h,
            read_bounds,
            &mut self.protected_rects_scratch,
            layers_out,
            true,
        );
        self.protected_substitutions += subs;

        let plan_serial = self.next_plan_serial;
        self.next_plan_serial = self.next_plan_serial.wrapping_add(1).max(1);
        let submission = FrameSubmission {
            scene_id: self.scene_id,
            plan_serial,
            back_slot,
            gpu_fence: tentative_gpu_fence,
            damage,
            read_bounds,
            submitted_damage_epoch: self.damage_epoch,
        };
        self.in_flight = Some(InFlightFrame {
            submission,
            queued: false,
        });
        Some(submission)
    }

    /// Zero-allocation steady-state variant of [`Self::replan_full_screen`] writing planned layers
    /// into caller-owned `layers_out`.
    pub fn replan_full_screen_into(
        &mut self,
        submission: FrameSubmission,
        layers_out: &mut Vec<PlannedLayer>,
    ) -> Option<FrameSubmission> {
        layers_out.clear();
        if submission.scene_id != self.scene_id {
            return None;
        }
        let inf = self.in_flight?;
        if inf.submission != submission || inf.queued {
            return None;
        }
        let full = PixelRect::new(0, 0, self.screen_w, self.screen_h);
        let _ = collect_planned_layers_into(
            &mut self.windows,
            self.screen_w,
            self.screen_h,
            full,
            &mut self.protected_rects_scratch,
            layers_out,
            false,
        );
        let plan_serial = self.next_plan_serial;
        self.next_plan_serial = self.next_plan_serial.wrapping_add(1).max(1);
        let upgraded = FrameSubmission {
            scene_id: self.scene_id,
            plan_serial,
            back_slot: submission.back_slot,
            gpu_fence: submission.gpu_fence,
            damage: full,
            read_bounds: full,
            submitted_damage_epoch: submission.submitted_damage_epoch,
        };
        self.in_flight = Some(InFlightFrame {
            submission: upgraded,
            queued: false,
        });
        Some(upgraded)
    }

    /// Upgrades an unqueued in-flight partial frame plan to full-screen damage and all visible
    /// layers (e.g. when a large partial frost `read_bounds` cannot fit two work buffers inside
    /// transient `gop_scratch`, avoiding clamped halo corruption outside `damage`).
    ///
    /// Invalidates the old partial `submission` serial so only the returned full-screen
    /// [`FrameSubmission`] can be queued, aborted, or committed.
    pub fn replan_full_screen(
        &mut self,
        submission: FrameSubmission,
    ) -> Option<(FrameSubmission, Vec<PlannedLayer>)> {
        let mut layers = Vec::with_capacity(self.windows.len());
        let upgraded = self.replan_full_screen_into(submission, &mut layers)?;
        Some((upgraded, layers))
    }

    /// Marks `submission` as actually submitted to the GPU queue, locking `submission.back_slot`
    /// against reuse until `on_gpu_fence_complete(submission.gpu_fence)` signals.
    pub fn mark_queued(&mut self, submission: FrameSubmission) -> bool {
        if submission.scene_id != self.scene_id {
            return false;
        }
        let Some(ref mut inf) = self.in_flight else {
            return false;
        };
        if inf.submission != submission || inf.queued {
            return false;
        }
        inf.queued = true;
        self.last_queued_fence = submission.gpu_fence;
        let slot = &mut self.slots[submission.back_slot];
        slot.last_gpu_fence = submission.gpu_fence;
        slot.slot_gen = slot.slot_gen.wrapping_add(1).max(1);
        true
    }

    /// Aborts a planned frame BEFORE GPU queue submission (e.g. submit error / allocation
    /// failure). Preserves `submission.damage ∪ post_submit_damage`, leaves `last_queued_fence`
    /// and `slot.last_gpu_fence` untouched, and clamps any retirements waiting on the cancelled
    /// tentative fence down to `last_queued_fence` (immediately returning any already-completed
    /// retired backings so cancellation never wedges reclamation).
    ///
    /// Returns `None` if `submission` belongs to another scene, is a stale retry handle, or was
    /// already queued (use `commit_present(sub, false)` for queued frames that miss presentation
    /// so the GPU slot remains protected until completion).
    /// Zero-allocation variant of [`Self::abort_frame`] draining newly freed retired backings into
    /// caller-owned `freed_out` (cleared first), returning `(aborted_fence, fallback_fence)`.
    pub fn abort_frame_into(
        &mut self,
        submission: FrameSubmission,
        freed_out: &mut Vec<RetiredBacking>,
    ) -> Option<(u64, u64)> {
        if submission.scene_id != self.scene_id {
            return None;
        }
        let inf = self.in_flight?;
        if inf.submission != submission || inf.queued {
            return None;
        }
        self.in_flight = None;
        let slot = &mut self.slots[submission.back_slot];
        let post = slot.post_submit_damage.take();
        slot.pending_damage = union_opt_rect(Some(submission.damage), post);
        self.aborted_frames += 1;

        let fallback = self.last_queued_fence;
        for r in &mut self.retired_backings {
            if r.retire_after_gpu_fence == submission.gpu_fence {
                r.retire_after_gpu_fence = fallback;
            }
        }
        self.drain_completed_retirements_into(freed_out);
        Some((submission.gpu_fence, fallback))
    }

    pub fn abort_frame(&mut self, submission: FrameSubmission) -> Option<AbortedFrame> {
        let mut freed_backings = Vec::new();
        let (aborted_fence, fallback_fence) =
            self.abort_frame_into(submission, &mut freed_backings)?;
        Some(AbortedFrame {
            aborted_fence,
            fallback_fence,
            freed_backings,
        })
    }

    /// Records that the backend uploaded/rendered `content_rev` for `(window_id, backing_gen)`.
    /// Rejects stale generations after a resize.
    pub fn mark_layer_uploaded(
        &mut self,
        window_id: HostWindowId,
        backing_gen: u64,
        content_rev: u64,
    ) -> bool {
        let Some(win) = self.windows.iter_mut().find(|w| w.id == window_id) else {
            self.stale_completions_rejected += 1;
            return false;
        };
        if win.backing_gen != backing_gen {
            self.stale_completions_rejected += 1;
            return false;
        }
        if content_rev > win.uploaded_rev {
            win.uploaded_rev = content_rev;
        }
        true
    }

    /// Zero-allocation variant of [`Self::on_gpu_fence_complete`] appending completed retired
    /// backings into caller-owned `out` (after clearing `out`).
    pub fn on_gpu_fence_complete_into(&mut self, gpu_fence: u64, out: &mut Vec<RetiredBacking>) {
        let effective = gpu_fence.min(self.last_queued_fence);
        if effective > self.gpu_completed_fence {
            self.gpu_completed_fence = effective;
        }
        self.drain_completed_retirements_into(out);
    }

    /// Signals GPU command completion up to `gpu_fence` (clamped to `last_queued_fence` so
    /// unsubmitted fences cannot falsely advance completion), freeing eligible retired backings
    /// and making completed swapchain slots eligible for reuse even if their present was dropped.
    pub fn on_gpu_fence_complete(&mut self, gpu_fence: u64) -> Vec<RetiredBacking> {
        let mut freed = Vec::new();
        self.on_gpu_fence_complete_into(gpu_fence, &mut freed);
        freed
    }

    fn drain_completed_retirements_into(&mut self, freed: &mut Vec<RetiredBacking>) {
        freed.clear();
        let mut i = 0;
        while i < self.retired_backings.len() {
            if self.gpu_completed_fence >= self.retired_backings[i].retire_after_gpu_fence {
                freed.push(self.retired_backings.swap_remove(i));
            } else {
                i += 1;
            }
        }
    }

    /// Atomically commits or drops presentation for a **queued** `submission`.
    /// - Requires [`Self::mark_queued`] to have succeeded for `submission`.
    /// - `present_ok == true`: REQUIRES `submission.gpu_fence <= self.gpu_completed_fence`!
    ///   Rejects premature publication (`false`, keeping `in_flight` intact) if GPU work is not
    ///   yet complete. On success, promotes `submission.back_slot` to `front_slot`, bumps
    ///   `visible_seq` and `slot_gen`, and retains only `post_submit_damage`.
    /// - `present_ok == false` (late busy / dropped present): clears `in_flight`, leaves
    ///   `front_slot` and `visible_seq` untouched, preserves `submission.damage ∪
    ///   post_submit_damage`, AND leaves `slot.last_gpu_fence == submission.gpu_fence` so
    ///   `begin_frame()` will NOT reuse `submission.back_slot` until GPU fence completion.
    pub fn commit_present(&mut self, submission: FrameSubmission, present_ok: bool) -> bool {
        if submission.scene_id != self.scene_id {
            return false;
        }
        let Some(inf) = self.in_flight else {
            return false;
        };
        if inf.submission != submission || !inf.queued {
            return false;
        }
        if present_ok {
            if submission.gpu_fence > self.gpu_completed_fence {
                return false;
            }
            self.in_flight = None;
            let slot = &mut self.slots[submission.back_slot];
            let post = slot.post_submit_damage.take();
            slot.pending_damage = post;
            self.front_slot = submission.back_slot;
            self.visible_seq += 1;
            if submission.submitted_damage_epoch > self.presented_damage_epoch {
                self.presented_damage_epoch = submission.submitted_damage_epoch;
            }
            let front = &mut self.slots[self.front_slot];
            front.visible_seq = self.visible_seq;
            front.slot_gen = front.slot_gen.wrapping_add(1).max(1);
            true
        } else {
            self.in_flight = None;
            let slot = &mut self.slots[submission.back_slot];
            let post = slot.post_submit_damage.take();
            slot.pending_damage = union_opt_rect(Some(submission.damage), post);
            self.skipped_presents += 1;
            false
        }
    }

    /// Acquires an opaque, single-use [`CaptureLease`] pinning the currently visible front
    /// buffer against both swapchain reuse and VRAM deletion across subsequent flips.
    pub fn acquire_capture_lease(&mut self) -> CaptureLease {
        let slot = self.front_slot;
        let slot_gen = self.slots[slot].slot_gen;
        let reader_id = self.next_capture_reader_id;
        self.next_capture_reader_id = self.next_capture_reader_id.wrapping_add(1).max(1);
        self.slots[slot].capture_pins = self.slots[slot].capture_pins.saturating_add(1);
        self.active_capture_leases.push(ActiveCaptureLease {
            reader_id,
            slot,
            slot_gen,
        });
        CaptureLease {
            scene_id: self.scene_id,
            reader_id,
            slot,
            slot_gen,
            visible_seq: self.visible_seq,
        }
    }

    /// Consumes and releases a previously acquired [`CaptureLease`], validating scene identity,
    /// live reader registration, and slot generation.
    ///
    /// Returns `Err(lease)` on rejection (e.g. foreign scene across a mode rebuild) so the caller
    /// retains ownership of the token and can still release it back to its owning scene without
    /// leaking a pin.
    pub fn release_capture_lease(&mut self, lease: CaptureLease) -> Result<(), CaptureLease> {
        if lease.scene_id != self.scene_id || lease.slot >= SWAPCHAIN_SLOTS {
            return Err(lease);
        }
        if self.slots[lease.slot].slot_gen != lease.slot_gen {
            return Err(lease);
        }
        let Some(pos) = self.active_capture_leases.iter().position(|a| {
            a.reader_id == lease.reader_id && a.slot == lease.slot && a.slot_gen == lease.slot_gen
        }) else {
            return Err(lease);
        };
        self.active_capture_leases.swap_remove(pos);
        self.slots[lease.slot].capture_pins = self.slots[lease.slot].capture_pins.saturating_sub(1);
        Ok(())
    }
}

#[inline(always)]
const fn div255_round(x: u32) -> u32 {
    // Bit-exact equivalent of `(x + 127) / 255` for every `x in 0..=65_025`.
    let t = x + 127;
    (t + 1 + (t >> 8)) >> 8
}

#[inline(always)]
const fn exact_recip_u24(d: u32) -> u32 {
    // Bit-exact for every `d in 1..=255` and every `n in 0..=255 * d + d / 2`
    // without overflowing `u32` (`n * recip < 2^32`, error `< 2^24`).
    (1u32 << 24).div_ceil(d)
}

#[inline(always)]
const fn fast_div_u24(n: u32, recip: u32) -> u8 {
    ((n.wrapping_mul(recip)) >> 24) as u8
}

#[inline(always)]
const fn exact_recip_u64(d: u32) -> u64 {
    (1u64 << 32).div_ceil(d as u64)
}

#[inline(always)]
const fn fast_div_u64(n: u32, recip: u64) -> u8 {
    (((n as u64) * recip) >> 32) as u8
}

#[derive(Clone, Debug, Default)]
struct FrostScratch {
    horiz: Vec<u8>,
    col_sums: Vec<u32>,
}

/// Reusable per-compositor scratch storage eliminating steady-state heap allocations during
/// Liquid Glass backdrop frosting and damaged-rect rebuilding.
#[derive(Clone, Debug, Default)]
pub struct CompositorScratch {
    work: Vec<u8>,
    sanitized: Vec<u8>,
    redacted_mask: Vec<u8>,
    frost: FrostScratch,
}

impl CompositorScratch {
    /// Creates an empty reusable scratch buffer set.
    pub const fn new() -> Self {
        Self {
            work: Vec::new(),
            sanitized: Vec::new(),
            redacted_mask: Vec::new(),
            frost: FrostScratch {
                horiz: Vec::new(),
                col_sums: Vec::new(),
            },
        }
    }

    /// Total heap capacity currently retained across all scratch buffers in bytes.
    pub fn allocated_bytes(&self) -> usize {
        self.work.capacity()
            + self.sanitized.capacity()
            + self.redacted_mask.capacity()
            + self.frost.horiz.capacity()
            + self.frost.col_sums.capacity() * core::mem::size_of::<u32>()
    }

    /// Releases retained capacity when buffers grow beyond `max_retained_bytes`.
    pub fn shrink_if_exceeds(&mut self, max_retained_bytes: usize) {
        if self.allocated_bytes() > max_retained_bytes {
            self.work.clear();
            self.work.shrink_to_fit();
            self.sanitized.clear();
            self.sanitized.shrink_to_fit();
            self.redacted_mask.clear();
            self.redacted_mask.shrink_to_fit();
            self.frost.horiz.clear();
            self.frost.horiz.shrink_to_fit();
            self.frost.col_sums.clear();
            self.frost.col_sums.shrink_to_fit();
        }
    }
}

/// Premultiplied RGBA8/BGRA8 SrcOver pixel composite of `src` cropped by `src_crop` placed at
/// `(dst_x, dst_y)` clipped to `clip` inside `dst` (`dst_w x dst_h`).
/// Matches both the CPU reference compositor and GPU shader blend formula byte-for-byte.
#[allow(clippy::too_many_arguments)]
pub fn composite_layer_rgba(
    dst: &mut [u8],
    dst_w: u32,
    dst_h: u32,
    clip: PixelRect,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    src_crop: PixelRect,
    dst_x: i32,
    dst_y: i32,
    opacity: u8,
    translucent: bool,
) {
    if opacity == 0 || clip.is_empty() || src_crop.is_empty() || dst_w == 0 || dst_h == 0 {
        return;
    }
    let Some(dst_bounds) = PixelRect::clip_signed(
        dst_x,
        dst_y,
        dst_x.saturating_add(src_crop.width as i32),
        dst_y.saturating_add(src_crop.height as i32),
        dst_w,
        dst_h,
    ) else {
        return;
    };
    let Some(vis) = dst_bounds.intersect(clip) else {
        return;
    };
    let sx0 = src_crop.x.saturating_add((vis.x as i32 - dst_x) as u32);
    if sx0 >= src_w {
        return;
    }
    let max_row_px = vis.width.min(src_w - sx0) as usize;
    if max_row_px == 0 {
        return;
    }

    let d_stride = dst_w as usize * 4;
    let s_stride = src_w as usize * 4;
    let sx0_bytes = sx0 as usize * 4;
    let dx0_bytes = vis.x as usize * 4;
    let blend = translucent || opacity < 255;

    if !blend {
        for y in vis.y..vis.bottom() {
            let sy = src_crop.y.saturating_add((y as i32 - dst_y) as u32);
            if sy >= src_h {
                continue;
            }
            let s_off = sy as usize * s_stride + sx0_bytes;
            let d_off = y as usize * d_stride + dx0_bytes;
            let avail_s = src.len().saturating_sub(s_off) / 4;
            let avail_d = dst.len().saturating_sub(d_off) / 4;
            let row_px = max_row_px.min(avail_s).min(avail_d);
            if row_px == 0 {
                continue;
            }
            let row_bytes = row_px * 4;
            dst[d_off..d_off + row_bytes].copy_from_slice(&src[s_off..s_off + row_bytes]);
        }
        return;
    }

    if opacity == 255 {
        for y in vis.y..vis.bottom() {
            let sy = src_crop.y.saturating_add((y as i32 - dst_y) as u32);
            if sy >= src_h {
                continue;
            }
            let s_off = sy as usize * s_stride + sx0_bytes;
            let d_off = y as usize * d_stride + dx0_bytes;
            let avail_s = src.len().saturating_sub(s_off) / 4;
            let avail_d = dst.len().saturating_sub(d_off) / 4;
            let row_px = max_row_px.min(avail_s).min(avail_d);
            if row_px == 0 {
                continue;
            }
            let row_bytes = row_px * 4;
            let src_px = src[s_off..s_off + row_bytes].as_chunks::<4>().0;
            let dst_px = dst[d_off..d_off + row_bytes].as_chunks_mut::<4>().0;
            for (sp, dp) in src_px.iter().zip(dst_px.iter_mut()) {
                let sa = sp[3];
                if sa == 0 {
                    continue;
                }
                if sa == 255 {
                    *dp = *sp;
                    continue;
                }
                let inv = u32::from(255 - sa);
                dp[0] = (u32::from(sp[0]) + div255_round(u32::from(dp[0]) * inv)).min(255) as u8;
                dp[1] = (u32::from(sp[1]) + div255_round(u32::from(dp[1]) * inv)).min(255) as u8;
                dp[2] = (u32::from(sp[2]) + div255_round(u32::from(dp[2]) * inv)).min(255) as u8;
                dp[3] = (u32::from(sa) + div255_round(u32::from(dp[3]) * inv)).min(255) as u8;
            }
        }
        return;
    }

    let op = u32::from(opacity);
    for y in vis.y..vis.bottom() {
        let sy = src_crop.y.saturating_add((y as i32 - dst_y) as u32);
        if sy >= src_h {
            continue;
        }
        let s_off = sy as usize * s_stride + sx0_bytes;
        let d_off = y as usize * d_stride + dx0_bytes;
        let avail_s = src.len().saturating_sub(s_off) / 4;
        let avail_d = dst.len().saturating_sub(d_off) / 4;
        let row_px = max_row_px.min(avail_s).min(avail_d);
        if row_px == 0 {
            continue;
        }
        let row_bytes = row_px * 4;
        let src_px = src[s_off..s_off + row_bytes].as_chunks::<4>().0;
        let dst_px = dst[d_off..d_off + row_bytes].as_chunks_mut::<4>().0;
        for (sp, dp) in src_px.iter().zip(dst_px.iter_mut()) {
            let raw_a = sp[3];
            if raw_a == 0 {
                continue;
            }
            let sa = div255_round(u32::from(raw_a) * op);
            if sa == 0 {
                continue;
            }
            let sr = div255_round(u32::from(sp[0]) * op);
            let sg = div255_round(u32::from(sp[1]) * op);
            let sb = div255_round(u32::from(sp[2]) * op);
            let inv = 255 - sa;
            dp[0] = (sr + div255_round(u32::from(dp[0]) * inv)).min(255) as u8;
            dp[1] = (sg + div255_round(u32::from(dp[1]) * inv)).min(255) as u8;
            dp[2] = (sb + div255_round(u32::from(dp[2]) * inv)).min(255) as u8;
            dp[3] = (sa + div255_round(u32::from(dp[3]) * inv)).min(255) as u8;
        }
    }
}

#[derive(Clone, Copy)]
struct FrostPassGeometry {
    bw: usize,
    bh: usize,
    hy0: usize,
    hy1: usize,
    vis: PixelRect,
    r: usize,
}

#[derive(Clone, Copy)]
struct FrostMaskSource<'a> {
    pixels: &'a [u8],
    width: u32,
    height: u32,
    crop: PixelRect,
    dst_x: i32,
    dst_y: i32,
    opacity: u8,
}

fn frost_horizontal_pass(backdrop_src: &[u8], geom: FrostPassGeometry, horiz_out: &mut Vec<u8>) {
    let bw = geom.bw;
    let hy0 = geom.hy0;
    let hy1 = geom.hy1;
    let vis_x = geom.vis.x as usize;
    let vw = geom.vis.width as usize;
    let r = geom.r;
    let hh = hy1 - hy0;
    let needed = vw * hh * 4;
    if horiz_out.len() < needed {
        horiz_out.resize(needed, 0);
    }
    let horiz = &mut horiz_out[..needed];
    let d_stride = bw * 4;

    // Interior columns where the window `[x - r .. x + r + 1)` never clamps to `[0..bw)`.
    let vis_end = vis_x + vw;
    let int_x0 = (vis_x + 1).max(r + 1).min(vis_end);
    let int_x1 = vis_end.min(bw.saturating_sub(r)).max(int_x0);
    let full_cnt = (2 * r + 1) as u32;
    let full_half = full_cnt / 2;
    let use_u24 = full_cnt <= 255;
    let full_recip_u24 = if use_u24 {
        exact_recip_u24(full_cnt)
    } else {
        0
    };
    let full_recip_u64 = exact_recip_u64(full_cnt);

    for (hrow, y) in (hy0..hy1).enumerate() {
        let row_off = y * d_stride;
        let src_row = backdrop_src[row_off..row_off + d_stride].as_chunks::<4>().0;
        let out_off = hrow * vw * 4;
        let out_row = horiz[out_off..out_off + vw * 4].as_chunks_mut::<4>().0;

        // Seed sliding window at column 0 (`x = vis_x`).
        let mut cur_x0 = vis_x.saturating_sub(r);
        let mut cur_x1 = (vis_x + r + 1).min(bw);
        let mut sr = 0u32;
        let mut sg = 0u32;
        let mut sb = 0u32;
        let mut sa = 0u32;
        for px in &src_row[cur_x0..cur_x1] {
            sr += u32::from(px[0]);
            sg += u32::from(px[1]);
            sb += u32::from(px[2]);
            sa += u32::from(px[3]);
        }
        let cnt0 = (cur_x1 - cur_x0) as u32;
        let half0 = cnt0 / 2;
        let recip0 = exact_recip_u64(cnt0);
        out_row[0] = [
            fast_div_u64(sr + half0, recip0),
            fast_div_u64(sg + half0, recip0),
            fast_div_u64(sb + half0, recip0),
            fast_div_u64(sa + half0, recip0),
        ];

        // Left border (`vis_x + 1 .. int_x0`).
        for x in (vis_x + 1)..int_x0 {
            let next_x0 = x.saturating_sub(r);
            let next_x1 = (x + r + 1).min(bw);
            if next_x0 > cur_x0 {
                let p = src_row[cur_x0];
                sr -= u32::from(p[0]);
                sg -= u32::from(p[1]);
                sb -= u32::from(p[2]);
                sa -= u32::from(p[3]);
                cur_x0 = next_x0;
            }
            if next_x1 > cur_x1 {
                let p = src_row[cur_x1];
                sr += u32::from(p[0]);
                sg += u32::from(p[1]);
                sb += u32::from(p[2]);
                sa += u32::from(p[3]);
                cur_x1 = next_x1;
            }
            let cnt = (cur_x1 - cur_x0) as u32;
            let half = cnt / 2;
            let recip = exact_recip_u64(cnt);
            out_row[x - vis_x] = [
                fast_div_u64(sr + half, recip),
                fast_div_u64(sg + half, recip),
                fast_div_u64(sb + half, recip),
                fast_div_u64(sa + half, recip),
            ];
        }

        // Branch-free, bounds-check-free interior (`int_x0 .. int_x1`).
        if int_x0 < int_x1 {
            let sub_slice = &src_row[int_x0 - r - 1..int_x1 - r - 1];
            let add_slice = &src_row[int_x0 + r..int_x1 + r];
            let out_slice = &mut out_row[int_x0 - vis_x..int_x1 - vis_x];
            if use_u24 {
                for ((sub_px, add_px), dst_px) in sub_slice
                    .iter()
                    .zip(add_slice.iter())
                    .zip(out_slice.iter_mut())
                {
                    sr = sr + u32::from(add_px[0]) - u32::from(sub_px[0]);
                    sg = sg + u32::from(add_px[1]) - u32::from(sub_px[1]);
                    sb = sb + u32::from(add_px[2]) - u32::from(sub_px[2]);
                    sa = sa + u32::from(add_px[3]) - u32::from(sub_px[3]);
                    *dst_px = [
                        fast_div_u24(sr + full_half, full_recip_u24),
                        fast_div_u24(sg + full_half, full_recip_u24),
                        fast_div_u24(sb + full_half, full_recip_u24),
                        fast_div_u24(sa + full_half, full_recip_u24),
                    ];
                }
            } else {
                for ((sub_px, add_px), dst_px) in sub_slice
                    .iter()
                    .zip(add_slice.iter())
                    .zip(out_slice.iter_mut())
                {
                    sr = sr + u32::from(add_px[0]) - u32::from(sub_px[0]);
                    sg = sg + u32::from(add_px[1]) - u32::from(sub_px[1]);
                    sb = sb + u32::from(add_px[2]) - u32::from(sub_px[2]);
                    sa = sa + u32::from(add_px[3]) - u32::from(sub_px[3]);
                    *dst_px = [
                        fast_div_u64(sr + full_half, full_recip_u64),
                        fast_div_u64(sg + full_half, full_recip_u64),
                        fast_div_u64(sb + full_half, full_recip_u64),
                        fast_div_u64(sa + full_half, full_recip_u64),
                    ];
                }
            }
            cur_x0 = int_x1 - 1 - r;
            cur_x1 = int_x1 + r;
        }

        // Right border (`int_x1 .. vis_end`).
        for x in int_x1..vis_end {
            let next_x0 = x.saturating_sub(r);
            let next_x1 = (x + r + 1).min(bw);
            if next_x0 > cur_x0 {
                let p = src_row[cur_x0];
                sr -= u32::from(p[0]);
                sg -= u32::from(p[1]);
                sb -= u32::from(p[2]);
                sa -= u32::from(p[3]);
                cur_x0 = next_x0;
            }
            if next_x1 > cur_x1 {
                let p = src_row[cur_x1];
                sr += u32::from(p[0]);
                sg += u32::from(p[1]);
                sb += u32::from(p[2]);
                sa += u32::from(p[3]);
                cur_x1 = next_x1;
            }
            let cnt = (cur_x1 - cur_x0) as u32;
            let half = cnt / 2;
            let recip = exact_recip_u64(cnt);
            out_row[x - vis_x] = [
                fast_div_u64(sr + half, recip),
                fast_div_u64(sg + half, recip),
                fast_div_u64(sb + half, recip),
                fast_div_u64(sa + half, recip),
            ];
        }
    }
}

fn frost_vertical_pass(
    horiz: &[u8],
    dst: &mut [u8],
    geom: FrostPassGeometry,
    mask: FrostMaskSource<'_>,
    col_sums_buf: &mut Vec<u32>,
) {
    let bw = geom.bw;
    let bh = geom.bh;
    let hy0 = geom.hy0;
    let vis = geom.vis;
    let r = geom.r;
    let src = mask.pixels;
    let src_w = mask.width;
    let src_h = mask.height;
    let src_crop = mask.crop;
    let dst_x = mask.dst_x;
    let dst_y = mask.dst_y;
    let opacity = mask.opacity;
    let vw = vis.width as usize;
    let row_elems = vw * 4;
    if col_sums_buf.len() < row_elems {
        col_sums_buf.resize(row_elems, 0);
    }
    let col_sums = &mut col_sums_buf[..row_elems];
    col_sums.fill(0);

    let sx0 = src_crop.x.saturating_add((vis.x as i32 - dst_x) as u32);
    if sx0 >= src_w {
        return;
    }
    let max_row_px = vis.width.min(src_w - sx0) as usize;
    if max_row_px == 0 {
        return;
    }

    let d_stride = bw * 4;
    let s_stride = src_w as usize * 4;
    let sx0_bytes = sx0 as usize * 4;
    let dx0_bytes = vis.x as usize * 4;
    let op = u32::from(opacity);

    let mut cur_vy0 = (vis.y as usize).saturating_sub(r) - hy0;
    let mut cur_vy1 = (vis.y as usize + r + 1).min(bh) - hy0;
    for hy in cur_vy0..cur_vy1 {
        let h_row = &horiz[hy * row_elems..(hy + 1) * row_elems];
        for (acc, &v) in col_sums.iter_mut().zip(h_row.iter()) {
            *acc += u32::from(v);
        }
    }

    for y in vis.y..vis.bottom() {
        if y > vis.y {
            let next_vy0 = (y as usize).saturating_sub(r) - hy0;
            let next_vy1 = (y as usize + r + 1).min(bh) - hy0;
            if next_vy0 > cur_vy0 {
                let sub_row = &horiz[cur_vy0 * row_elems..(cur_vy0 + 1) * row_elems];
                for (acc, &v) in col_sums.iter_mut().zip(sub_row.iter()) {
                    *acc -= u32::from(v);
                }
                cur_vy0 = next_vy0;
            }
            if next_vy1 > cur_vy1 {
                let add_row = &horiz[cur_vy1 * row_elems..(cur_vy1 + 1) * row_elems];
                for (acc, &v) in col_sums.iter_mut().zip(add_row.iter()) {
                    *acc += u32::from(v);
                }
                cur_vy1 = next_vy1;
            }
        }

        let sy = src_crop.y.saturating_add((y as i32 - dst_y) as u32);
        if sy >= src_h {
            continue;
        }
        let s_off = sy as usize * s_stride + sx0_bytes;
        let d_off = y as usize * d_stride + dx0_bytes;
        let avail_s = src.len().saturating_sub(s_off) / 4;
        let avail_d = dst.len().saturating_sub(d_off) / 4;
        let row_px = max_row_px.min(avail_s).min(avail_d);
        if row_px == 0 {
            continue;
        }
        let row_bytes = row_px * 4;
        let cnt = (cur_vy1 - cur_vy0) as u32;
        let half = cnt / 2;
        let src_px = src[s_off..s_off + row_bytes].as_chunks::<4>().0;
        let col_px = col_sums[..row_bytes].as_chunks::<4>().0;
        let dst_px = dst[d_off..d_off + row_bytes].as_chunks_mut::<4>().0;

        if cnt <= 255 {
            let recip = exact_recip_u24(cnt);
            if op == 255 {
                for ((sp, cs), dp) in src_px.iter().zip(col_px.iter()).zip(dst_px.iter_mut()) {
                    let a = sp[3];
                    let blurred = [
                        fast_div_u24(cs[0] + half, recip),
                        fast_div_u24(cs[1] + half, recip),
                        fast_div_u24(cs[2] + half, recip),
                        fast_div_u24(cs[3] + half, recip),
                    ];
                    if a > 0 && a < 255 {
                        *dp = blurred;
                    }
                }
            } else {
                for ((sp, cs), dp) in src_px.iter().zip(col_px.iter()).zip(dst_px.iter_mut()) {
                    let eff_a = div255_round(u32::from(sp[3]) * op);
                    let blurred = [
                        fast_div_u24(cs[0] + half, recip),
                        fast_div_u24(cs[1] + half, recip),
                        fast_div_u24(cs[2] + half, recip),
                        fast_div_u24(cs[3] + half, recip),
                    ];
                    if eff_a > 0 {
                        *dp = blurred;
                    }
                }
            }
        } else {
            let recip = exact_recip_u64(cnt);
            if op == 255 {
                for ((sp, cs), dp) in src_px.iter().zip(col_px.iter()).zip(dst_px.iter_mut()) {
                    let a = sp[3];
                    if a > 0 && a < 255 {
                        *dp = [
                            fast_div_u64(cs[0] + half, recip),
                            fast_div_u64(cs[1] + half, recip),
                            fast_div_u64(cs[2] + half, recip),
                            fast_div_u64(cs[3] + half, recip),
                        ];
                    }
                }
            } else {
                for ((sp, cs), dp) in src_px.iter().zip(col_px.iter()).zip(dst_px.iter_mut()) {
                    if div255_round(u32::from(sp[3]) * op) > 0 {
                        *dp = [
                            fast_div_u64(cs[0] + half, recip),
                            fast_div_u64(cs[1] + half, recip),
                            fast_div_u64(cs[2] + half, recip),
                            fast_div_u64(cs[3] + half, recip),
                        ];
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn frost_backdrop_from_rgba_inner(
    backdrop_src: &[u8],
    dst: &mut [u8],
    buf_w: u32,
    buf_h: u32,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    src_crop: PixelRect,
    dst_x: i32,
    dst_y: i32,
    opacity: u8,
    radius: u8,
    scratch: &mut FrostScratch,
) {
    if radius == 0 || opacity == 0 || src_crop.is_empty() || buf_w == 0 || buf_h == 0 {
        return;
    }
    let Some(vis) = PixelRect::clip_signed(
        dst_x,
        dst_y,
        dst_x.saturating_add(src_crop.width as i32),
        dst_y.saturating_add(src_crop.height as i32),
        buf_w,
        buf_h,
    ) else {
        return;
    };
    let r = usize::from(radius);
    let bw = buf_w as usize;
    let bh = buf_h as usize;
    let geom = FrostPassGeometry {
        bw,
        bh,
        hy0: (vis.y as usize).saturating_sub(r),
        hy1: (vis.bottom() as usize + r).min(bh),
        vis,
        r,
    };
    let mask = FrostMaskSource {
        pixels: src,
        width: src_w,
        height: src_h,
        crop: src_crop,
        dst_x,
        dst_y,
        opacity,
    };

    frost_horizontal_pass(backdrop_src, geom, &mut scratch.horiz);
    frost_vertical_pass(&scratch.horiz, dst, geom, mask, &mut scratch.col_sums);
}

#[allow(clippy::too_many_arguments)]
fn frost_backdrop_in_place_inner(
    buf: &mut [u8],
    buf_w: u32,
    buf_h: u32,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    src_crop: PixelRect,
    dst_x: i32,
    dst_y: i32,
    opacity: u8,
    radius: u8,
    scratch: &mut FrostScratch,
) {
    if radius == 0 || opacity == 0 || src_crop.is_empty() || buf_w == 0 || buf_h == 0 {
        return;
    }
    let Some(vis) = PixelRect::clip_signed(
        dst_x,
        dst_y,
        dst_x.saturating_add(src_crop.width as i32),
        dst_y.saturating_add(src_crop.height as i32),
        buf_w,
        buf_h,
    ) else {
        return;
    };
    let r = usize::from(radius);
    let bw = buf_w as usize;
    let bh = buf_h as usize;
    let geom = FrostPassGeometry {
        bw,
        bh,
        hy0: (vis.y as usize).saturating_sub(r),
        hy1: (vis.bottom() as usize + r).min(bh),
        vis,
        r,
    };
    let mask = FrostMaskSource {
        pixels: src,
        width: src_w,
        height: src_h,
        crop: src_crop,
        dst_x,
        dst_y,
        opacity,
    };

    // Pass 1 reads `buf` immutably into `scratch.horiz`; Pass 2 reads only `scratch.horiz`
    // and writes `buf` mutably — zero full-framebuffer snapshot clone required.
    frost_horizontal_pass(buf, geom, &mut scratch.horiz);
    frost_vertical_pass(&scratch.horiz, buf, geom, mask, &mut scratch.col_sums);
}

/// Applies a deterministic separable horizontal + vertical box blur of `radius` pixels,
/// sampling strictly from `backdrop_src` and writing blurred pixels into `dst` strictly
/// behind translucent pixels (`0 < effective_alpha < 255`) of `src`.
///
/// Separating `backdrop_src` from `dst` allows protected-surface redaction to substitute an
/// opaque fallback color over protected regions before sampling while keeping uncovered
/// protected pixels intact in `dst`.
#[allow(clippy::too_many_arguments)]
pub fn frost_backdrop_from_rgba(
    backdrop_src: &[u8],
    dst: &mut [u8],
    buf_w: u32,
    buf_h: u32,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    src_crop: PixelRect,
    dst_x: i32,
    dst_y: i32,
    opacity: u8,
    radius: u8,
) {
    let mut scratch = FrostScratch::default();
    frost_backdrop_from_rgba_inner(
        backdrop_src,
        dst,
        buf_w,
        buf_h,
        src,
        src_w,
        src_h,
        src_crop,
        dst_x,
        dst_y,
        opacity,
        radius,
        &mut scratch,
    );
}

/// Allocation-free steady-state variant of [`frost_backdrop_from_rgba`] reusing `scratch`.
#[allow(clippy::too_many_arguments)]
pub fn frost_backdrop_from_rgba_with_scratch(
    backdrop_src: &[u8],
    dst: &mut [u8],
    buf_w: u32,
    buf_h: u32,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    src_crop: PixelRect,
    dst_x: i32,
    dst_y: i32,
    opacity: u8,
    radius: u8,
    scratch: &mut CompositorScratch,
) {
    frost_backdrop_from_rgba_inner(
        backdrop_src,
        dst,
        buf_w,
        buf_h,
        src,
        src_w,
        src_h,
        src_crop,
        dst_x,
        dst_y,
        opacity,
        radius,
        &mut scratch.frost,
    );
}

/// Applies a deterministic separable horizontal + vertical box blur of `radius` pixels to `buf`
/// strictly behind translucent pixels (`0 < effective_alpha < 255`) of `src`.
///
/// Opaque pixels (`effective_alpha == 255`) and transparent pixels (`effective_alpha == 0`)
/// leave `buf` untouched, matching `fb::Framebuffer::frost_shadow_behind_rgba_rect` semantics.
#[allow(clippy::too_many_arguments)]
pub fn frost_backdrop_rgba(
    buf: &mut [u8],
    buf_w: u32,
    buf_h: u32,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    src_crop: PixelRect,
    dst_x: i32,
    dst_y: i32,
    opacity: u8,
    radius: u8,
) {
    let mut scratch = FrostScratch::default();
    frost_backdrop_in_place_inner(
        buf,
        buf_w,
        buf_h,
        src,
        src_w,
        src_h,
        src_crop,
        dst_x,
        dst_y,
        opacity,
        radius,
        &mut scratch,
    );
}

/// Allocation-free steady-state variant of [`frost_backdrop_rgba`] reusing `scratch`.
#[allow(clippy::too_many_arguments)]
pub fn frost_backdrop_rgba_with_scratch(
    buf: &mut [u8],
    buf_w: u32,
    buf_h: u32,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    src_crop: PixelRect,
    dst_x: i32,
    dst_y: i32,
    opacity: u8,
    radius: u8,
    scratch: &mut CompositorScratch,
) {
    frost_backdrop_in_place_inner(
        buf,
        buf_w,
        buf_h,
        src,
        src_w,
        src_h,
        src_crop,
        dst_x,
        dst_y,
        opacity,
        radius,
        &mut scratch.frost,
    );
}

#[allow(clippy::too_many_arguments)]
fn update_protected_mask(
    mask: &mut [u8],
    work_w: u32,
    work_h: u32,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    src_crop: PixelRect,
    dst_x: i32,
    dst_y: i32,
    opacity: u8,
    translucent: bool,
    is_protected: bool,
) {
    if opacity == 0 || src_crop.is_empty() {
        return;
    }
    let Some(vis) = PixelRect::clip_signed(
        dst_x,
        dst_y,
        dst_x.saturating_add(src_crop.width as i32),
        dst_y.saturating_add(src_crop.height as i32),
        work_w,
        work_h,
    ) else {
        return;
    };
    let sx0 = src_crop.x.saturating_add((vis.x as i32 - dst_x) as u32);
    if sx0 >= src_w {
        return;
    }
    let max_row_px = vis.width.min(src_w - sx0) as usize;
    if max_row_px == 0 {
        return;
    }

    let op = u32::from(opacity);
    let blend = translucent || opacity < 255;
    let ww = work_w as usize;
    let s_stride = src_w as usize * 4;
    let sx0_bytes = sx0 as usize * 4;
    let fill_val = u8::from(is_protected);

    for y in vis.y..vis.bottom() {
        let sy = src_crop.y.saturating_add((y as i32 - dst_y) as u32);
        if sy >= src_h {
            continue;
        }
        let s_off = sy as usize * s_stride + sx0_bytes;
        let avail_s = src.len().saturating_sub(s_off) / 4;
        let row_px = max_row_px.min(avail_s);
        if row_px == 0 {
            continue;
        }
        let m_off = y as usize * ww + vis.x as usize;
        let m_slice = &mut mask[m_off..m_off + row_px];
        if !blend {
            m_slice.fill(fill_val);
            continue;
        }
        let src_px = src[s_off..s_off + row_px * 4].as_chunks::<4>().0;
        if is_protected {
            if op == 255 {
                for (sp, m) in src_px.iter().zip(m_slice.iter_mut()) {
                    if sp[3] > 0 {
                        *m = 1;
                    }
                }
            } else {
                for (sp, m) in src_px.iter().zip(m_slice.iter_mut()) {
                    if sp[3] > 0 && div255_round(u32::from(sp[3]) * op) > 0 {
                        *m = 1;
                    }
                }
            }
        } else if op == 255 {
            for (sp, m) in src_px.iter().zip(m_slice.iter_mut()) {
                if sp[3] == 255 {
                    *m = 0;
                }
            }
        }
    }
}

/// Rebuilds `clip` inside `dst` cleanly back-to-front from `bg` through `layers`, using
/// `read_bounds` as the clean pre-backdrop evaluation window whenever any intersecting layer
/// requests a scoped backdrop effect, and substituting `protected_fallback_rgba` over any
/// protected pixels in a backdrop sampler's neighborhood.
#[allow(clippy::too_many_arguments)]
pub fn rebuild_damaged_rect<'a, F>(
    dst: &mut [u8],
    dst_w: u32,
    dst_h: u32,
    clip: PixelRect,
    read_bounds: PixelRect,
    bg: &[u8],
    layers: &[PlannedLayer],
    fetch_pixels: F,
) where
    F: FnMut(HostWindowId, u64) -> Option<(&'a [u8], u32, u32)>,
{
    let mut scratch = CompositorScratch::new();
    rebuild_damaged_rect_with_scratch(
        dst,
        dst_w,
        dst_h,
        clip,
        read_bounds,
        bg,
        layers,
        fetch_pixels,
        &mut scratch,
    );
}

/// Allocation-free steady-state variant of [`rebuild_damaged_rect`] reusing `scratch` across
/// frames.
#[allow(clippy::too_many_arguments)]
pub fn rebuild_damaged_rect_with_scratch<'a, F>(
    dst: &mut [u8],
    dst_w: u32,
    dst_h: u32,
    clip: PixelRect,
    read_bounds: PixelRect,
    bg: &[u8],
    layers: &[PlannedLayer],
    mut fetch_pixels: F,
    scratch: &mut CompositorScratch,
) where
    F: FnMut(HostWindowId, u64) -> Option<(&'a [u8], u32, u32)>,
{
    if clip.is_empty() || dst_w == 0 || dst_h == 0 {
        return;
    }
    let has_backdrop = layers
        .iter()
        .any(|l| l.has_backdrop_effect || l.backdrop_blur_radius > 0 || l.backdrop_margin_px > 0);
    let stride = dst_w as usize * 4;

    if !has_backdrop {
        let x0 = clip.x as usize * 4;
        let x1 = clip.right() as usize * 4;
        for y in clip.y..clip.bottom() {
            let row = y as usize * stride;
            dst[row + x0..row + x1].copy_from_slice(&bg[row + x0..row + x1]);
        }
        for layer in layers {
            if let Some((px, sw, sh)) = fetch_pixels(layer.window_id, layer.backing_gen) {
                composite_layer_rgba(
                    dst,
                    dst_w,
                    dst_h,
                    clip,
                    px,
                    sw,
                    sh,
                    layer.src_crop,
                    layer.dst_x,
                    layer.dst_y,
                    layer.opacity,
                    layer.translucent,
                );
            }
        }
        return;
    }

    // Evaluate into reusable scratch covering `read_bounds` so scoped backdrop effects sample
    // clean pre-layer backdrop pixels with zero seam bleed and full protected-surface redaction,
    // then commit strictly `clip` into `dst`.
    let rb = read_bounds.union(clip);
    let work_w = rb.width;
    let work_h = rb.height;
    let work_stride = work_w as usize * 4;
    let work_bytes = work_stride * work_h as usize;
    if scratch.work.len() < work_bytes {
        scratch.work.resize(work_bytes, 0);
    }
    let work = &mut scratch.work[..work_bytes];
    for wy in 0..work_h {
        let sy = (rb.y + wy) as usize * stride + rb.x as usize * 4;
        let dy = wy as usize * work_stride;
        work[dy..dy + work_stride].copy_from_slice(&bg[sy..sy + work_stride]);
    }
    let track_protected = layers.iter().any(|l| l.protected);
    let mask_len = if track_protected {
        (work_w as usize) * (work_h as usize)
    } else {
        0
    };
    if track_protected {
        if scratch.redacted_mask.len() < mask_len {
            scratch.redacted_mask.resize(mask_len, 0);
        }
        scratch.redacted_mask[..mask_len].fill(0);
    }
    let redacted_mask = &mut scratch.redacted_mask[..mask_len];
    let work_full = PixelRect::new(0, 0, work_w, work_h);
    let ox = rb.x as i32;
    let oy = rb.y as i32;

    for layer in layers {
        let Some((px, sw, sh)) = fetch_pixels(layer.window_id, layer.backing_gen) else {
            continue;
        };
        let lx = layer.dst_x - ox;
        let ly = layer.dst_y - oy;
        let radius = layer
            .backdrop_margin_px
            .max(u32::from(layer.backdrop_blur_radius))
            .min(MAX_CUMULATIVE_MARGIN_PX) as u8;
        let backdrop_active = (layer.has_backdrop_effect || radius > 0) && layer.opacity > 0;
        if backdrop_active
            && let Some(vis) = PixelRect::clip_signed(
                lx,
                ly,
                lx.saturating_add(layer.src_crop.width as i32),
                ly.saturating_add(layer.src_crop.height as i32),
                work_w,
                work_h,
            )
        {
            let scope = if radius > 0 {
                vis.expand_clamped(u32::from(radius), work_w, work_h)
                    .unwrap_or(vis)
            } else {
                vis
            };
            let has_protected_in_scope = track_protected
                && (scope.y..scope.bottom()).any(|y| {
                    let row = y as usize * work_w as usize;
                    redacted_mask[row + scope.x as usize..row + scope.right() as usize]
                        .iter()
                        .any(|&m| m != 0)
                });
            if has_protected_in_scope {
                let fallback = layer.protected_fallback_rgba;
                if radius > 0 {
                    if scratch.sanitized.len() < work_bytes {
                        scratch.sanitized.resize(work_bytes, 0);
                    }
                    let sanitized = &mut scratch.sanitized[..work_bytes];
                    // Copy and redact strictly the `scope` rows read by the blur kernel.
                    let row_start = scope.y as usize * work_stride;
                    let row_end = scope.bottom() as usize * work_stride;
                    sanitized[row_start..row_end].copy_from_slice(&work[row_start..row_end]);
                    for y in scope.y..scope.bottom() {
                        let m_off = y as usize * work_w as usize + scope.x as usize;
                        let p_off = y as usize * work_stride + scope.x as usize * 4;
                        let len = scope.width as usize;
                        let m_row = &redacted_mask[m_off..m_off + len];
                        let p_row = sanitized[p_off..p_off + len * 4].as_chunks_mut::<4>().0;
                        for (&m, dp) in m_row.iter().zip(p_row.iter_mut()) {
                            if m != 0 {
                                *dp = fallback;
                            }
                        }
                    }
                    frost_backdrop_from_rgba_inner(
                        sanitized,
                        work,
                        work_w,
                        work_h,
                        px,
                        sw,
                        sh,
                        layer.src_crop,
                        lx,
                        ly,
                        layer.opacity,
                        radius,
                        &mut scratch.frost,
                    );
                }

                // Clear taint on translucent pixels written by this backdrop layer (and apply
                // solid redaction fallback directly when `radius == 0`).
                let sx0 = layer.src_crop.x.saturating_add((vis.x as i32 - lx) as u32);
                if sx0 < sw {
                    let max_row_px = vis.width.min(sw - sx0) as usize;
                    let op = u32::from(layer.opacity);
                    let s_stride = sw as usize * 4;
                    let sx0_bytes = sx0 as usize * 4;
                    for y in vis.y..vis.bottom() {
                        let sy = layer.src_crop.y.saturating_add((y as i32 - ly) as u32);
                        if sy >= sh {
                            continue;
                        }
                        let s_off = sy as usize * s_stride + sx0_bytes;
                        let avail_s = px.len().saturating_sub(s_off) / 4;
                        let row_px = max_row_px.min(avail_s);
                        if row_px == 0 {
                            continue;
                        }
                        let m_off = y as usize * work_w as usize + vis.x as usize;
                        let p_off = y as usize * work_stride + vis.x as usize * 4;
                        let src_px = px[s_off..s_off + row_px * 4].as_chunks::<4>().0;
                        let m_row = &mut redacted_mask[m_off..m_off + row_px];
                        let w_row = work[p_off..p_off + row_px * 4].as_chunks_mut::<4>().0;
                        for ((sp, m), wp) in
                            src_px.iter().zip(m_row.iter_mut()).zip(w_row.iter_mut())
                        {
                            let raw_a = sp[3];
                            if raw_a == 0 {
                                continue;
                            }
                            let eff_a = if op == 255 {
                                u32::from(raw_a)
                            } else {
                                div255_round(u32::from(raw_a) * op)
                            };
                            if eff_a > 0 && eff_a < 255 {
                                if radius == 0 && *m != 0 {
                                    *wp = fallback;
                                }
                                *m = 0;
                            }
                        }
                    }
                }
            } else if radius > 0 {
                frost_backdrop_in_place_inner(
                    work,
                    work_w,
                    work_h,
                    px,
                    sw,
                    sh,
                    layer.src_crop,
                    lx,
                    ly,
                    layer.opacity,
                    radius,
                    &mut scratch.frost,
                );
            }
        }
        composite_layer_rgba(
            work,
            work_w,
            work_h,
            work_full,
            px,
            sw,
            sh,
            layer.src_crop,
            lx,
            ly,
            layer.opacity,
            layer.translucent,
        );
        if track_protected {
            update_protected_mask(
                redacted_mask,
                work_w,
                work_h,
                px,
                sw,
                sh,
                layer.src_crop,
                lx,
                ly,
                layer.opacity,
                layer.translucent,
                layer.protected,
            );
        }
    }

    // Commit strictly `clip` back into `dst`.
    let copy_x_off = (clip.x - rb.x) as usize * 4;
    let copy_bytes = clip.width as usize * 4;
    for y in clip.y..clip.bottom() {
        let wy = (y - rb.y) as usize;
        let src_off = wy * work_stride + copy_x_off;
        let dst_off = y as usize * stride + clip.x as usize * 4;
        dst[dst_off..dst_off + copy_bytes].copy_from_slice(&work[src_off..src_off + copy_bytes]);
    }
}

/// Pixel dirtiness reported for one composited surface on a frame sync.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceContentDirty {
    /// Surface pixels did not change (pure move, z-order change, or idle).
    Clean,
    /// The entire surface backing was redrawn.
    Full,
    /// Only a sub-rectangle in surface-local pixel coordinates changed.
    Rect(PixelRect),
}

/// Authoritative back-to-front surface snapshot passed to [`SurfaceDamageTracker::sync_surfaces`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceLayerInput {
    pub id: u64,
    pub dst_x: i32,
    pub dst_y: i32,
    pub width: u32,
    pub height: u32,
    pub transparent: bool,
    pub content_dirty: SurfaceContentDirty,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TrackedSurfaceEntry {
    id: u64,
    dst_x: i32,
    dst_y: i32,
    width: u32,
    height: u32,
    transparent: bool,
}

impl TrackedSurfaceEntry {
    fn screen_bounds(self, screen_w: u32, screen_h: u32) -> Option<PixelRect> {
        if self.width == 0 || self.height == 0 {
            return None;
        }
        PixelRect::clip_signed(
            self.dst_x,
            self.dst_y,
            self.dst_x.saturating_add(self.width as i32),
            self.dst_y.saturating_add(self.height as i32),
            screen_w,
            screen_h,
        )
    }
}

/// One surface layer that must be composited onto the backbuffer for a damaged frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceCompositeLayer {
    pub id: u64,
    pub dst_x: i32,
    pub dst_y: i32,
    pub width: u32,
    pub height: u32,
    pub transparent: bool,
    /// Clipped screen-space region to copy or blend (within both layer bounds and plan damage).
    pub clip: PixelRect,
    /// Matching top-left origin inside the source surface texture.
    pub src_x: u32,
    pub src_y: u32,
}

/// Damage-clipped backbuffer composition plan for one swapchain slot.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SurfaceCompositePlan {
    pub back_slot: usize,
    /// Screen-space region that must be rebuilt on `back_slot`.
    pub damage: PixelRect,
    /// `true` when primary background pixels inside `damage` are not occluded by an opaque layer.
    pub needs_primary: bool,
    /// Ordered back-to-front layers intersecting `damage`, omitting layers fully occluded below
    /// an opaque cover.
    pub layers: Vec<SurfaceCompositeLayer>,
    /// Damage epoch covered by this plan.
    pub damage_epoch: u64,
}

impl SurfaceCompositePlan {
    /// Number of pixels covered by `self.damage`.
    #[inline]
    pub const fn damaged_pixels(&self) -> u64 {
        self.damage.area_px()
    }
}

/// Backend-independent per-slot damage tracker and partial-region compositor planner for
/// multi-window hosts backed by an external ring swapchain (such as `CranposeWgpuHost`).
///
/// Tracks surface additions, removals, moves, resizes, transparency flips, z-order swaps,
/// and per-surface full or partial content dirtiness across all [`SWAPCHAIN_SLOTS`] buffers.
/// Returns `None` from [`Self::plan_slot`] when the live front buffer already reflects the
/// latest damage epoch (zero-damage skip).
pub struct SurfaceDamageTracker {
    screen_w: u32,
    screen_h: u32,
    surfaces: Vec<TrackedSurfaceEntry>,
    next_surfaces_scratch: Vec<TrackedSurfaceEntry>,
    prev_indices_scratch: Vec<Option<usize>>,
    slot_damage: [Option<PixelRect>; SWAPCHAIN_SLOTS],
    slot_rendered_epoch: [u64; SWAPCHAIN_SLOTS],
    damage_epoch: u64,
    presented_epoch: u64,
}

impl SurfaceDamageTracker {
    pub fn new(screen_w: u32, screen_h: u32) -> Self {
        let full = (screen_w > 0 && screen_h > 0).then(|| PixelRect::new(0, 0, screen_w, screen_h));
        let initial_epoch = u64::from(full.is_some());
        Self {
            screen_w,
            screen_h,
            surfaces: Vec::new(),
            next_surfaces_scratch: Vec::new(),
            prev_indices_scratch: Vec::new(),
            slot_damage: [full; SWAPCHAIN_SLOTS],
            slot_rendered_epoch: [0; SWAPCHAIN_SLOTS],
            damage_epoch: initial_epoch,
            presented_epoch: 0,
        }
    }

    pub const fn screen_size(&self) -> (u32, u32) {
        (self.screen_w, self.screen_h)
    }

    pub const fn damage_epoch(&self) -> u64 {
        self.damage_epoch
    }

    pub const fn presented_epoch(&self) -> u64 {
        self.presented_epoch
    }

    pub const fn has_unpresented_damage(&self) -> bool {
        self.presented_epoch < self.damage_epoch
    }

    pub fn slot_pending_damage(&self, slot: usize) -> Option<PixelRect> {
        self.slot_damage.get(slot).copied().flatten()
    }

    fn record_damage(&mut self, rect: Option<PixelRect>) {
        let Some(r) = rect.filter(|r| !r.is_empty()) else {
            return;
        };
        self.damage_epoch = self.damage_epoch.saturating_add(1);
        for slot in &mut self.slot_damage {
            *slot = union_opt_rect(*slot, Some(r));
        }
    }

    /// Marks the primary surface dirty (`None` for full screen, `Some(r)` for a sub-rectangle).
    pub fn mark_primary_dirty(&mut self, rect: Option<PixelRect>) {
        let clipped = match rect {
            None => PixelRect::clip_signed(
                0,
                0,
                self.screen_w as i32,
                self.screen_h as i32,
                self.screen_w,
                self.screen_h,
            ),
            Some(r) if r.is_empty() => None,
            Some(r) => PixelRect::clip_signed(
                r.x as i32,
                r.y as i32,
                r.right() as i32,
                r.bottom() as i32,
                self.screen_w,
                self.screen_h,
            ),
        };
        self.record_damage(clipped);
    }

    /// Forces full-screen damage across all swapchain slots.
    pub fn mark_full_damage(&mut self) {
        self.mark_primary_dirty(None);
    }

    /// Diffs the authoritative back-to-front `inputs` against the previous frame's tracked
    /// surfaces, propagating removal, addition, move, resize, transparency, z-order overlap,
    /// and local/full content damage into all swapchain slots.
    ///
    /// Returns the newly accumulated frame damage (`None` when nothing changed).
    pub fn sync_surfaces(&mut self, inputs: &[SurfaceLayerInput]) -> Option<PixelRect> {
        let (sw, sh) = (self.screen_w, self.screen_h);
        let mut frame_damage = None;
        let use_bitmask = self.surfaces.len() <= 64;
        let mut matched_mask = 0u64;

        // 1. Added, moved, resized, transparency-changed, or content-dirty surfaces.
        self.next_surfaces_scratch.clear();
        self.prev_indices_scratch.clear();
        let mut any_z_reorder = false;
        let mut max_seen_old: Option<usize> = None;

        for (in_idx, input) in inputs.iter().enumerate() {
            let entry = TrackedSurfaceEntry {
                id: input.id,
                dst_x: input.dst_x,
                dst_y: input.dst_y,
                width: input.width,
                height: input.height,
                transparent: input.transparent,
            };
            let new_bounds = entry.screen_bounds(sw, sh);
            // O(1) fast path when surface stays at the same z-index across frames (common 60 Hz case).
            let old_pos = if self.surfaces.get(in_idx).is_some_and(|s| s.id == input.id) {
                Some(in_idx)
            } else {
                self.surfaces.iter().position(|s| s.id == input.id)
            };
            self.prev_indices_scratch.push(old_pos);

            if let Some(oi) = old_pos {
                if use_bitmask {
                    matched_mask |= 1u64 << oi;
                }
                if let Some(prev_max) = max_seen_old {
                    if oi < prev_max {
                        any_z_reorder = true;
                    } else {
                        max_seen_old = Some(oi);
                    }
                } else {
                    max_seen_old = Some(oi);
                }

                let old = self.surfaces[oi];
                let old_bounds = old.screen_bounds(sw, sh);
                if old.dst_x != entry.dst_x
                    || old.dst_y != entry.dst_y
                    || old.width != entry.width
                    || old.height != entry.height
                    || old.transparent != entry.transparent
                {
                    frame_damage =
                        union_opt_rect(frame_damage, union_opt_rect(old_bounds, new_bounds));
                }
                match input.content_dirty {
                    SurfaceContentDirty::Clean => {}
                    SurfaceContentDirty::Full => {
                        frame_damage = union_opt_rect(frame_damage, new_bounds);
                    }
                    SurfaceContentDirty::Rect(local) => {
                        if !local.is_empty() && local.x < entry.width && local.y < entry.height {
                            let lx1 = local.right().min(entry.width);
                            let ly1 = local.bottom().min(entry.height);
                            let screen_dirty = PixelRect::clip_signed(
                                entry.dst_x.saturating_add(local.x as i32),
                                entry.dst_y.saturating_add(local.y as i32),
                                entry.dst_x.saturating_add(lx1 as i32),
                                entry.dst_y.saturating_add(ly1 as i32),
                                sw,
                                sh,
                            );
                            frame_damage = union_opt_rect(frame_damage, screen_dirty);
                        }
                    }
                }
            } else {
                frame_damage = union_opt_rect(frame_damage, new_bounds);
            }
            self.next_surfaces_scratch.push(entry);
        }

        // 2. Removed surfaces damage their previous screen bounds (O(N) via bitmask for <= 64 surfaces).
        if use_bitmask {
            let all_mask = if self.surfaces.len() == 64 {
                u64::MAX
            } else {
                (1u64 << self.surfaces.len()) - 1
            };
            let mut unmatched = all_mask & !matched_mask;
            while unmatched != 0 {
                let oi = unmatched.trailing_zeros() as usize;
                frame_damage =
                    union_opt_rect(frame_damage, self.surfaces[oi].screen_bounds(sw, sh));
                unmatched &= unmatched - 1;
            }
        } else {
            for old in &self.surfaces {
                if !inputs.iter().any(|n| n.id == old.id) {
                    frame_damage = union_opt_rect(frame_damage, old.screen_bounds(sw, sh));
                }
            }
        }

        // 3. Z-order swaps among surviving surfaces damage only their overlapping intersection
        // (skipped completely on steady-state frames when z-order did not change).
        if any_z_reorder {
            for i in 0..self.next_surfaces_scratch.len() {
                let Some(oi) = self.prev_indices_scratch[i] else {
                    continue;
                };
                let Some(bi) = self.next_surfaces_scratch[i].screen_bounds(sw, sh) else {
                    continue;
                };
                for j in (i + 1)..self.next_surfaces_scratch.len() {
                    let Some(oj) = self.prev_indices_scratch[j] else {
                        continue;
                    };
                    if oi > oj
                        && let Some(bj) = self.next_surfaces_scratch[j].screen_bounds(sw, sh)
                    {
                        frame_damage = union_opt_rect(frame_damage, bi.intersect(bj));
                    }
                }
            }
        }

        core::mem::swap(&mut self.surfaces, &mut self.next_surfaces_scratch);
        self.record_damage(frame_damage);
        frame_damage
    }

    /// Allocation-free steady-state variant of [`Self::plan_slot`] populating caller-owned `out`.
    /// Returns `true` when damage requires compositing and `false` when the frame can be skipped.
    pub fn plan_slot_into(
        &self,
        back_slot: usize,
        expand_transparent: bool,
        out: &mut SurfaceCompositePlan,
    ) -> bool {
        out.layers.clear();
        if back_slot >= SWAPCHAIN_SLOTS || self.presented_epoch >= self.damage_epoch {
            return false;
        }
        if self.slot_rendered_epoch[back_slot] >= self.damage_epoch
            && self.slot_damage[back_slot].is_none()
        {
            return false;
        }
        let Some(mut damage) = self.slot_damage[back_slot] else {
            return false;
        };
        let mut occ: Option<usize>;
        loop {
            occ = None;
            for (idx, s) in self.surfaces.iter().enumerate() {
                if !s.transparent
                    && let Some(sb) = s.screen_bounds(self.screen_w, self.screen_h)
                    && sb.contains_rect(damage)
                {
                    occ = Some(idx);
                }
            }
            if !expand_transparent {
                break;
            }
            let start = occ.map_or(0, |o| o + 1);
            let mut grew = false;
            for s in &self.surfaces[start..] {
                if !s.transparent {
                    continue;
                }
                if let Some(sb) = s.screen_bounds(self.screen_w, self.screen_h)
                    && sb.intersect(damage).is_some()
                {
                    let expanded = damage.union(sb);
                    if expanded != damage {
                        damage = expanded;
                        grew = true;
                    }
                }
            }
            if !grew {
                break;
            }
        }

        let start = occ.unwrap_or(0);
        for s in &self.surfaces[start..] {
            let Some(sb) = s.screen_bounds(self.screen_w, self.screen_h) else {
                continue;
            };
            let Some(clip) = sb.intersect(damage) else {
                continue;
            };
            let src_x = (clip.x as i32 - s.dst_x) as u32;
            let src_y = (clip.y as i32 - s.dst_y) as u32;
            out.layers.push(SurfaceCompositeLayer {
                id: s.id,
                dst_x: s.dst_x,
                dst_y: s.dst_y,
                width: s.width,
                height: s.height,
                transparent: s.transparent,
                clip,
                src_x,
                src_y,
            });
        }

        out.back_slot = back_slot;
        out.damage = damage;
        out.needs_primary = occ.is_none();
        out.damage_epoch = self.damage_epoch;
        true
    }

    /// Computes the minimal damage-clipped composition plan for `back_slot`, or `None` when
    /// zero damage requires compositing (the live front buffer or `back_slot` is already current).
    ///
    /// When `expand_transparent` is `true`, expands `damage` to cover any intersecting translucent
    /// layer above the highest full opaque occluder so backends that blend whole translucent
    /// surfaces never double-blend outside `damage`.
    pub fn plan_slot(
        &self,
        back_slot: usize,
        expand_transparent: bool,
    ) -> Option<SurfaceCompositePlan> {
        let mut plan = SurfaceCompositePlan::default();
        if self.plan_slot_into(back_slot, expand_transparent, &mut plan) {
            Some(plan)
        } else {
            None
        }
    }

    /// Marks `back_slot` as composited through `damage_epoch`, clearing its pending damage when
    /// no newer damage arrived in the meantime.
    pub fn commit_slot_rendered(&mut self, back_slot: usize, damage_epoch: u64) {
        if back_slot >= SWAPCHAIN_SLOTS {
            return;
        }
        self.slot_rendered_epoch[back_slot] = self.slot_rendered_epoch[back_slot].max(damage_epoch);
        if damage_epoch == self.damage_epoch {
            self.slot_damage[back_slot] = None;
        }
    }

    /// Marks `slot` as visibly presented, advancing the presented epoch so idle subsequent
    /// frames skip compositing until new damage arrives.
    pub fn commit_slot_presented(&mut self, slot: usize) {
        if slot >= SWAPCHAIN_SLOTS {
            return;
        }
        self.presented_epoch = self.presented_epoch.max(self.slot_rendered_epoch[slot]);
    }
}

/// Applies a [`SurfaceCompositePlan`] onto `dst` (`dst_w x dst_h`, RGBA8/BGRA8 premultiplied)
/// strictly inside `plan.damage` and each layer's `clip` rectangle.
pub fn apply_surface_plan_rgba<'a, F>(
    dst: &mut [u8],
    dst_w: u32,
    dst_h: u32,
    primary: &[u8],
    plan: &SurfaceCompositePlan,
    mut fetch_surface: F,
) where
    F: FnMut(u64) -> Option<(&'a [u8], u32, u32)>,
{
    if plan.damage.is_empty() || dst_w == 0 || dst_h == 0 {
        return;
    }
    if plan.needs_primary {
        let stride = dst_w as usize * 4;
        let x0 = plan.damage.x as usize * 4;
        let x1 = plan.damage.right() as usize * 4;
        for y in plan.damage.y..plan.damage.bottom() {
            let row = y as usize * stride;
            if row + x1 <= dst.len() && row + x1 <= primary.len() {
                dst[row + x0..row + x1].copy_from_slice(&primary[row + x0..row + x1]);
            }
        }
    }
    for layer in &plan.layers {
        let Some((px, sw, sh)) = fetch_surface(layer.id) else {
            continue;
        };
        composite_layer_rgba(
            dst,
            dst_w,
            dst_h,
            layer.clip,
            px,
            sw,
            sh,
            PixelRect::new(0, 0, layer.width, layer.height),
            layer.dst_x,
            layer.dst_y,
            255,
            layer.transparent,
        );
    }
}

/// Allocates a solid RGBA8 test buffer (helper for deterministic reference comparison).
pub fn solid_rgba(width: u32, height: u32, rgba: [u8; 4]) -> Vec<u8> {
    let mut buf = vec![0u8; (width as usize) * (height as usize) * 4];
    for px in buf.as_chunks_mut::<4>().0 {
        *px = rgba;
    }
    buf
}

fn collect_planned_layers_into(
    windows: &mut [WindowSurfaceEntry],
    screen_w: u32,
    screen_h: u32,
    filter_bounds: PixelRect,
    protected_rects_scratch: &mut Vec<PixelRect>,
    layers_out: &mut Vec<PlannedLayer>,
    update_prev_and_stats: bool,
) -> u64 {
    protected_rects_scratch.clear();
    let mut substitutions = 0u64;
    for win in windows {
        if !win.visible {
            if update_prev_and_stats {
                win.prev_screen_bounds = None;
            }
            continue;
        }
        let bounds = win.screen_bounds(screen_w, screen_h);
        if update_prev_and_stats {
            win.prev_screen_bounds = bounds;
        }
        if let Some(wb) = bounds
            && wb.intersect(filter_bounds).is_some()
        {
            let needs_upload = win.uploaded_rev != win.content_rev;
            let has_backdrop = win.has_backdrop_effect();
            let margin = win.effective_backdrop_margin_px();
            let substitutes_protected = if has_backdrop && !protected_rects_scratch.is_empty() {
                let scope = if margin > 0 {
                    wb.expand_clamped(margin, screen_w, screen_h).unwrap_or(wb)
                } else {
                    wb
                };
                protected_rects_scratch
                    .iter()
                    .any(|pr| pr.intersect(scope).is_some())
            } else {
                false
            };
            if update_prev_and_stats && substitutes_protected {
                substitutions += 1;
            }
            layers_out.push(PlannedLayer {
                window_id: win.id,
                backing_gen: win.backing_gen,
                content_rev: win.content_rev,
                needs_upload,
                dst_x: win.dst_x,
                dst_y: win.dst_y,
                src_crop: win.src_crop,
                opacity: win.opacity,
                translucent: win.translucent,
                backdrop_blur_radius: margin.min(MAX_CUMULATIVE_MARGIN_PX) as u8,
                protected: win.protected,
                has_backdrop_effect: has_backdrop,
                backdrop_margin_px: margin,
                protected_fallback_rgba: win.protected_fallback_rgba(),
                substitutes_protected,
            });
            if win.protected {
                protected_rects_scratch.push(wb);
            }
        }
    }
    substitutions
}
