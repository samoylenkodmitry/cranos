//! Shared backend-independent compositor plan, window surface registry, per-buffer damage
//! tracking, atomic swapchain presentation, and reference premultiplied SrcOver pixel blender.
//!
//! Consumed identically by both the CPU reference backend (`CranposeHost`) and the GPU
//! textured-quad backend (`CranposeWgpuHost` / daily desktop GPU presenter):
//! - Focus, pointer capture, and menu identity key strictly on [`HostWindowId`] for the
//!   mapped lifetime of a window (never on title strings). Resizing bumps only the backing's
//!   `backing_gen`, preserving drag capture and menu ownership.
//! - Unmap cancels any active grab and retires the [`HostWindowId`]; remap gets a fresh ID.
//! - `content_rev` increments only when pixels change (pure move/raise/reorder reuses the
//!   retained surface/texture with zero rerenders and zero uploads).
//! - GPU completion fence (`gpu_completed_fence`) and visible present sequence (`visible_seq`)
//!   are tracked separately. A skipped/busy present leaves the previous front readable and
//!   retains both the failed submission's damage and any newer damage accumulated mid-submit.
//! - Capture readers pin the live front buffer slot against both reuse and deletion across
//!   subsequent flips via a 3-slot swapchain.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::focus_contract::{HostWindowId, MenuOwnerId, RunId};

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
    pub visible: bool,
    /// Screen-space bounds as of the previous frame plan (for move/hide damage).
    pub prev_screen_bounds: Option<PixelRect>,
}

impl WindowSurfaceEntry {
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

/// Ordered draw layer emitted in a [`CompositorPlan`] for one frame.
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
}

/// Active pointer capture bound strictly to [`HostWindowId`] for the mapped lifetime of the window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PointerCapture {
    pub window_id: HostWindowId,
    pub button: u8,
    pub grab_dx: i32,
    pub grab_dy: i32,
}

/// Explicit swapchain submission handle separating GPU completion fence from visible present.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameSubmission {
    pub back_slot: usize,
    pub gpu_fence: u64,
    pub damage: PixelRect,
    pub submitted_damage_epoch: u64,
}

/// Capture pin keeping a completed front buffer immutable across subsequent flips.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapturePin {
    pub slot: usize,
    pub visible_seq: u64,
}

/// Number of swapchain buffer slots (front + back + 1 spare slot when capture pins front).
pub const SWAPCHAIN_SLOTS: usize = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SlotDamageState {
    /// Accumulated screen damage not yet composited onto this buffer.
    pending_damage: Option<PixelRect>,
    /// Damage accumulated strictly AFTER the current in-flight submit started on this slot.
    post_submit_damage: Option<PixelRect>,
    /// Active capture readers holding this slot immutable.
    capture_pins: u32,
    /// Last GPU fence that wrote to this slot.
    last_gpu_fence: u64,
    /// Last visible present sequence published from this slot.
    visible_seq: u64,
}

/// Retired texture backing awaiting GPU fence completion and capture unpin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetiredBacking {
    pub window_id: HostWindowId,
    pub backing_gen: u64,
    pub retire_after_gpu_fence: u64,
}

/// Backend-independent multi-window compositor state machine.
pub struct CompositorScene {
    screen_w: u32,
    screen_h: u32,
    next_window_id: u64,
    next_backing_gen: u64,
    windows: Vec<WindowSurfaceEntry>,
    focused_window: Option<HostWindowId>,
    pointer_capture: Option<PointerCapture>,
    /// Pending damage accumulated since the previous `prepare_damage()` sync.
    unflushed_damage: Option<PixelRect>,
    damage_epoch: u64,
    slots: [SlotDamageState; SWAPCHAIN_SLOTS],
    front_slot: usize,
    in_flight: Option<FrameSubmission>,
    next_gpu_fence: u64,
    gpu_completed_fence: u64,
    visible_seq: u64,
    retired_backings: Vec<RetiredBacking>,
    stale_completions_rejected: u64,
    skipped_presents: u64,
}

impl CompositorScene {
    pub fn new(screen_w: u32, screen_h: u32) -> Self {
        let full = PixelRect::new(0, 0, screen_w, screen_h);
        let mut slots = [SlotDamageState::default(); SWAPCHAIN_SLOTS];
        for s in &mut slots {
            s.pending_damage = Some(full);
        }
        Self {
            screen_w,
            screen_h,
            next_window_id: 1,
            next_backing_gen: 1,
            windows: Vec::new(),
            focused_window: None,
            pointer_capture: None,
            unflushed_damage: Some(full),
            damage_epoch: 1,
            slots,
            front_slot: 0,
            in_flight: None,
            next_gpu_fence: 1,
            gpu_completed_fence: 0,
            visible_seq: 0,
            retired_backings: Vec::new(),
            stale_completions_rejected: 0,
            skipped_presents: 0,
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

    pub fn slot_capture_pins(&self) -> [u32; SWAPCHAIN_SLOTS] {
        [
            self.slots[0].capture_pins,
            self.slots[1].capture_pins,
            self.slots[2].capture_pins,
        ]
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

    /// Maps a new window and allocates a fresh, never-reused [`HostWindowId`] and `backing_gen`.
    #[allow(clippy::too_many_arguments)]
    pub fn map_window(
        &mut self,
        run_id: RunId,
        menu_owner: Option<MenuOwnerId>,
        provider: WindowProvider,
        title: impl Into<String>,
        dst_x: i32,
        dst_y: i32,
        width: u32,
        height: u32,
        translucent: bool,
        opacity: u8,
    ) -> HostWindowId {
        let id = HostWindowId(self.next_window_id);
        self.next_window_id += 1;
        let backing_gen = self.next_backing_gen;
        self.next_backing_gen += 1;
        let w = width.max(1);
        let h = height.max(1);
        let entry = WindowSurfaceEntry {
            id,
            run_id,
            menu_owner,
            provider,
            title: title.into(),
            backing_gen,
            content_rev: 1,
            uploaded_rev: 0,
            dst_x,
            dst_y,
            surface_w: w,
            surface_h: h,
            src_crop: PixelRect::new(0, 0, w, h),
            opacity,
            translucent,
            visible: true,
            prev_screen_bounds: None,
        };
        let bounds = entry.screen_bounds(self.screen_w, self.screen_h);
        self.windows.push(entry);
        self.focused_window = Some(id);
        self.add_damage(bounds);
        id
    }

    /// Unmaps a window, immediately cancelling any pointer grab on it, retiring its
    /// [`HostWindowId`] and backing texture after the active GPU fence, and damaging its area.
    pub fn unmap_window(&mut self, id: HostWindowId) -> bool {
        let Some(idx) = self.windows.iter().position(|w| w.id == id) else {
            return false;
        };
        let removed = self.windows.remove(idx);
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

    /// Resizes a window's backing texture: bumps `backing_gen` and `content_rev`, retires the
    /// old backing after the active GPU fence, and preserves `HostWindowId`, focus, menu owner,
    /// and any active pointer capture!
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
        let new_bounds = win.screen_bounds(self.screen_w, self.screen_h);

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

    /// Pointer press hit-testing in top-to-bottom stacking order; establishes pointer capture
    /// strictly by [`HostWindowId`] and raises/focuses the hit window.
    pub fn pointer_down(&mut self, px: i32, py: i32, button: u8) -> Option<HostWindowId> {
        let hit = self
            .windows
            .iter()
            .rev()
            .find(|w| w.contains_point(px, py))
            .map(|w| (w.id, w.dst_x, w.dst_y))?;
        self.raise_and_focus(hit.0);
        self.pointer_capture = Some(PointerCapture {
            window_id: hit.0,
            button,
            grab_dx: px - hit.1,
            grab_dy: py - hit.2,
        });
        Some(hit.0)
    }

    /// Pointer release delivers button-up to the original captured [`HostWindowId`] even if
    /// the window was resized mid-drag (only unmap cancels the grab).
    pub fn pointer_up(&mut self, button: u8) -> Option<HostWindowId> {
        let cap = self.pointer_capture?;
        if cap.button != button {
            return None;
        }
        self.pointer_capture = None;
        Some(cap.window_id)
    }

    /// Records new screen damage into every swapchain slot (preserving post-submit damage on
    /// an in-flight slot so a second change during submit is never lost).
    fn add_damage(&mut self, rect: Option<PixelRect>) {
        let Some(r) = rect.filter(|r| !r.is_empty()) else {
            return;
        };
        self.damage_epoch += 1;
        self.unflushed_damage = union_opt_rect(self.unflushed_damage, Some(r));
        let in_flight_slot = self.in_flight.map(|s| s.back_slot);
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if Some(idx) == in_flight_slot {
                slot.post_submit_damage = union_opt_rect(slot.post_submit_damage, Some(r));
            } else {
                slot.pending_damage = union_opt_rect(slot.pending_damage, Some(r));
            }
        }
    }

    fn active_retire_fence(&self) -> u64 {
        self.in_flight
            .map(|s| s.gpu_fence)
            .unwrap_or_else(|| self.next_gpu_fence.saturating_sub(1))
    }

    /// Selects an unpinned back buffer and computes the ordered draw plan + damaged rect.
    /// Does NOT advance `front_slot` or `visible_seq`.
    pub fn begin_frame(&mut self) -> Option<(FrameSubmission, Vec<PlannedLayer>)> {
        if self.in_flight.is_some() {
            return None;
        }
        // Pick an unpinned non-front slot (with 3 slots, at least one is always free even
        // when one slot is front and another is pinned by a capture reader).
        let back_slot = (0..SWAPCHAIN_SLOTS)
            .find(|&i| i != self.front_slot && self.slots[i].capture_pins == 0)?;
        let raw_damage = self.slots[back_slot].pending_damage?;
        // Expand damage by backdrop halo if intersecting any translucent window.
        let damage = raw_damage;

        let gpu_fence = self.next_gpu_fence;
        self.next_gpu_fence += 1;
        self.slots[back_slot].last_gpu_fence = gpu_fence;
        self.slots[back_slot].post_submit_damage = None;
        self.unflushed_damage = None;

        let mut layers = Vec::with_capacity(self.windows.len());
        for win in &mut self.windows {
            if !win.visible {
                win.prev_screen_bounds = None;
                continue;
            }
            let bounds = win.screen_bounds(self.screen_w, self.screen_h);
            win.prev_screen_bounds = bounds;
            if let Some(wb) = bounds
                && wb.intersect(damage).is_some()
            {
                let needs_upload = win.uploaded_rev != win.content_rev;
                layers.push(PlannedLayer {
                    window_id: win.id,
                    backing_gen: win.backing_gen,
                    content_rev: win.content_rev,
                    needs_upload,
                    dst_x: win.dst_x,
                    dst_y: win.dst_y,
                    src_crop: win.src_crop,
                    opacity: win.opacity,
                    translucent: win.translucent,
                });
            }
        }

        let submission = FrameSubmission {
            back_slot,
            gpu_fence,
            damage,
            submitted_damage_epoch: self.damage_epoch,
        };
        self.in_flight = Some(submission);
        Some((submission, layers))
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

    /// Signals GPU command completion for `gpu_fence`, releasing retired backing holds even
    /// if the subsequent display present is dropped or skipped.
    pub fn on_gpu_fence_complete(&mut self, gpu_fence: u64) -> Vec<RetiredBacking> {
        if gpu_fence > self.gpu_completed_fence {
            self.gpu_completed_fence = gpu_fence;
        }
        let mut freed = Vec::new();
        let mut i = 0;
        while i < self.retired_backings.len() {
            if self.gpu_completed_fence >= self.retired_backings[i].retire_after_gpu_fence {
                freed.push(self.retired_backings.swap_remove(i));
            } else {
                i += 1;
            }
        }
        freed
    }

    /// Atomically commits or rolls back presentation for `submission`.
    /// - `present_ok == true`: promotes `submission.back_slot` to `front_slot`, increments
    ///   `visible_seq`, and replaces `back_slot.pending_damage` with any newer
    ///   `post_submit_damage` accumulated while the frame was in flight.
    /// - `present_ok == false` (late busy / submit error): leaves `front_slot` and
    ///   `visible_seq` untouched so the previous front remains readable, and retains
    ///   `submission.damage ∪ post_submit_damage` on `back_slot` so the next successful
    ///   frame renders both changes.
    pub fn commit_present(&mut self, submission: FrameSubmission, present_ok: bool) -> bool {
        if self.in_flight != Some(submission) {
            return false;
        }
        self.in_flight = None;
        let slot = &mut self.slots[submission.back_slot];
        let post = slot.post_submit_damage.take();
        if present_ok {
            slot.pending_damage = post;
            self.front_slot = submission.back_slot;
            self.visible_seq += 1;
            self.slots[self.front_slot].visible_seq = self.visible_seq;
            true
        } else {
            slot.pending_damage = union_opt_rect(Some(submission.damage), post);
            self.skipped_presents += 1;
            false
        }
    }

    /// Pins the currently visible front buffer against both reuse and deletion for a capture
    /// consumer (e.g. PNG screenshot, VNC, Cranshot, CranVR).
    pub fn acquire_capture_pin(&mut self) -> CapturePin {
        let slot = self.front_slot;
        self.slots[slot].capture_pins = self.slots[slot].capture_pins.saturating_add(1);
        CapturePin {
            slot,
            visible_seq: self.visible_seq,
        }
    }

    /// Releases a previously acquired capture pin.
    pub fn release_capture_pin(&mut self, pin: CapturePin) -> bool {
        if pin.slot >= SWAPCHAIN_SLOTS || self.slots[pin.slot].capture_pins == 0 {
            return false;
        }
        self.slots[pin.slot].capture_pins -= 1;
        true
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
    let d_stride = dst_w as usize * 4;
    let s_stride = src_w as usize * 4;
    let op = opacity as u32;
    let blend = translucent || opacity < 255;

    for y in vis.y..vis.bottom() {
        let sy = src_crop.y + (y as i32 - dst_y) as u32;
        if sy >= src_h {
            continue;
        }
        let s_row = sy as usize * s_stride;
        let d_row = y as usize * d_stride;
        for x in vis.x..vis.right() {
            let sx = src_crop.x + (x as i32 - dst_x) as u32;
            if sx >= src_w {
                continue;
            }
            let so = s_row + sx as usize * 4;
            let doff = d_row + x as usize * 4;
            if so + 4 > src.len() || doff + 4 > dst.len() {
                continue;
            }
            let sp = &src[so..so + 4];
            let dp = &mut dst[doff..doff + 4];
            if !blend {
                dp.copy_from_slice(sp);
                continue;
            }
            let (sr, sg, sb, sa) = if op == 255 {
                (sp[0] as u32, sp[1] as u32, sp[2] as u32, sp[3] as u32)
            } else {
                (
                    (sp[0] as u32 * op + 127) / 255,
                    (sp[1] as u32 * op + 127) / 255,
                    (sp[2] as u32 * op + 127) / 255,
                    (sp[3] as u32 * op + 127) / 255,
                )
            };
            if sa == 255 {
                dp[0] = sr as u8;
                dp[1] = sg as u8;
                dp[2] = sb as u8;
                dp[3] = 255;
            } else if sa > 0 {
                let inv = 255 - sa;
                dp[0] = (sr + (dp[0] as u32 * inv + 127) / 255).min(255) as u8;
                dp[1] = (sg + (dp[1] as u32 * inv + 127) / 255).min(255) as u8;
                dp[2] = (sb + (dp[2] as u32 * inv + 127) / 255).min(255) as u8;
                dp[3] = (sa + (dp[3] as u32 * inv + 127) / 255).min(255) as u8;
            }
        }
    }
}

/// Rebuilds `clip` inside `dst` cleanly back-to-front from `bg` through `layers`.
pub fn rebuild_damaged_rect<'a, F>(
    dst: &mut [u8],
    dst_w: u32,
    dst_h: u32,
    clip: PixelRect,
    bg: &[u8],
    layers: &[PlannedLayer],
    mut fetch_pixels: F,
) where
    F: FnMut(HostWindowId, u64) -> Option<(&'a [u8], u32, u32)>,
{
    if clip.is_empty() || dst_w == 0 || dst_h == 0 {
        return;
    }
    let stride = dst_w as usize * 4;
    for y in clip.y..clip.bottom() {
        let row = y as usize * stride;
        let x0 = clip.x as usize * 4;
        let x1 = clip.right() as usize * 4;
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
}

/// Allocates a solid RGBA8 test buffer (helper for deterministic reference comparison).
pub fn solid_rgba(width: u32, height: u32, rgba: [u8; 4]) -> Vec<u8> {
    let mut buf = vec![0u8; (width as usize) * (height as usize) * 4];
    for px in buf.chunks_exact_mut(4) {
        px.copy_from_slice(&rgba);
    }
    buf
}
