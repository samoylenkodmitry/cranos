//! Pure-safe `#![no_std]` 60 Hz UI and VR shared-snapshot caching helpers for
//! `system_ui`, `app_views`, `ui`, `crandesk_app`, `links`, and `vr_runtime` (Pass 4).

#![forbid(unsafe_code)]

use alloc::rc::Rc;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::kernel_ui_sys_appviews_crandesk_hotpath::UiFingerprint;

/// Cross-thread `Arc<str>` cache slot suitable for `const`-initialized static mutex state.
///
/// Avoids cloning `String`s under spinlocks on every 60 Hz UI mount frame by returning an O(1)
/// `Arc<str>` clone whenever the underlying text has not changed.
#[derive(Clone, Debug, Default)]
pub struct SharedArcStrSlot {
    cached: Option<Arc<str>>,
}

impl SharedArcStrSlot {
    /// Creates an empty slot with zero heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self { cached: None }
    }

    /// Returns the currently cached string slice, or `""` when empty.
    #[inline]
    pub fn as_str(&self) -> &str {
        self.cached.as_deref().unwrap_or("")
    }

    /// Updates the cached `Arc<str>` only if `value` differs from the stored text.
    /// Returns `None` without allocating when `value` is empty.
    #[inline]
    pub fn sync_from(&mut self, value: &str) -> Option<Arc<str>> {
        if value.is_empty() {
            self.cached = None;
            return None;
        }
        if let Some(ref existing) = self.cached
            && existing.as_ref() == value
        {
            return Some(Arc::clone(existing));
        }
        let arc: Arc<str> = Arc::from(value);
        self.cached = Some(Arc::clone(&arc));
        Some(arc)
    }

    /// Updates the slot in place only when `value` differs from the stored text.
    #[inline]
    pub fn set(&mut self, value: &str) {
        if value.is_empty() {
            self.cached = None;
        } else if self.as_str() != value {
            self.cached = Some(Arc::from(value));
        }
    }

    /// Clears the slot without allocating.
    #[inline]
    pub fn clear(&mut self) {
        self.cached = None;
    }

    /// Returns an O(1) cloned `Arc<str>` handle if non-empty.
    #[inline]
    pub fn snapshot(&self) -> Option<Arc<str>> {
        self.cached.as_ref().map(Arc::clone)
    }
}

/// Single-thread 60 Hz `Rc<str>` cache that avoids cloning unchanged UI strings across frames.
#[derive(Clone, Debug)]
pub struct CachedStrRc {
    empty: Rc<str>,
    cached: Option<Rc<str>>,
}

impl Default for CachedStrRc {
    fn default() -> Self {
        Self::new()
    }
}

impl CachedStrRc {
    /// Creates a new cache holding one shared empty `Rc<str>`.
    #[inline]
    pub fn new() -> Self {
        Self {
            empty: Rc::from(""),
            cached: None,
        }
    }

    /// Returns a cheap clone of the shared empty `Rc<str>`.
    #[inline]
    pub fn empty(&self) -> Rc<str> {
        Rc::clone(&self.empty)
    }

    /// Returns a cached `Rc<str>` equal to `value`, allocating only when `value` changes.
    #[inline]
    pub fn get_or_update(&mut self, value: &str) -> Rc<str> {
        if value.is_empty() {
            self.cached = None;
            return Rc::clone(&self.empty);
        }
        if let Some(ref existing) = self.cached
            && existing.as_ref() == value
        {
            return Rc::clone(existing);
        }
        let rc: Rc<str> = Rc::from(value);
        self.cached = Some(Rc::clone(&rc));
        rc
    }

    /// Returns `None` without allocating when `opt` is `None`, or a cached `Rc<str>` for `Some`.
    #[inline]
    pub fn get_or_update_opt(&mut self, opt: Option<&str>) -> Option<Rc<str>> {
        match opt {
            None => {
                self.cached = None;
                None
            }
            Some(s) => Some(self.get_or_update(s)),
        }
    }
}

/// Fingerprint-keyed `Rc<Vec<T>>` cache for 60 Hz UI snapshot collections (e.g. discovered models
/// and saved scripts) so progress ticks or keystrokes never re-clone unchanged lists.
#[derive(Clone, Debug)]
pub struct CachedRcSlice<T> {
    empty: Rc<Vec<T>>,
    cached: Option<(UiFingerprint, Rc<Vec<T>>)>,
}

impl<T> Default for CachedRcSlice<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> CachedRcSlice<T> {
    /// Creates a new cache sharing one pre-allocated empty `Rc<Vec<T>>`.
    #[inline]
    pub fn new() -> Self {
        Self {
            empty: Rc::new(Vec::new()),
            cached: None,
        }
    }

    /// Returns a cheap clone of the shared empty `Rc<Vec<T>>`.
    #[inline]
    pub fn empty(&self) -> Rc<Vec<T>> {
        Rc::clone(&self.empty)
    }

    /// Returns the cached `Rc<Vec<T>>` when `fp` matches (or the shared empty `Rc` when `src`
    /// is empty), cloning `src` only when the collection actually changes.
    #[inline]
    pub fn get_or_clone(&mut self, fp: UiFingerprint, src: &[T]) -> Rc<Vec<T>>
    where
        T: Clone,
    {
        if src.is_empty() {
            self.cached = None;
            return Rc::clone(&self.empty);
        }
        if let Some((cached_fp, ref rc)) = self.cached
            && cached_fp == fp
            && rc.len() == src.len()
        {
            return Rc::clone(rc);
        }
        let built = Rc::new(src.to_vec());
        self.cached = Some((fp, Rc::clone(&built)));
        built
    }
}

/// State-transition plan for `vr_runtime::update_base_stream`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VrBaseStreamDecision {
    /// Whether `session_epoch` must be bumped.
    pub bump_epoch: bool,
    /// Whether `base_stream_params` must be updated.
    pub update_base: bool,
    /// Whether `active_stream_params` must be replaced with the new base stream.
    pub replace_active: bool,
    /// Whether only `active_stream_params.bitrate_bps` must be updated while a game runs.
    pub sync_active_bitrate: bool,
    /// Whether `eye_stream_update_dirty` must be set.
    pub mark_eye_dirty: bool,
}

/// Computes the exact state update plan for `vr_runtime::update_base_stream` without redundant
/// clones or double comparisons.
#[inline]
pub const fn plan_vr_base_stream_update(
    game_runs: bool,
    base_changed: bool,
    active_changed: bool,
) -> VrBaseStreamDecision {
    if !game_runs {
        VrBaseStreamDecision {
            bump_epoch: base_changed,
            update_base: base_changed,
            replace_active: active_changed,
            sync_active_bitrate: false,
            mark_eye_dirty: active_changed,
        }
    } else {
        VrBaseStreamDecision {
            bump_epoch: base_changed,
            update_base: base_changed,
            replace_active: false,
            sync_active_bitrate: true,
            mark_eye_dirty: false,
        }
    }
}
