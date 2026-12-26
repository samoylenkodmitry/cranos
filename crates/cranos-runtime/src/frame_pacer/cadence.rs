use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{Display, Formatter};

use crate::display_topology::{MAX_REFRESH_MHZ, MIN_REFRESH_MHZ};

/// Maximum connected displays tracked simultaneously by [`FramePacer`].
pub const MAX_PACED_DISPLAYS: usize = 8;
/// Default display refresh rate in millihertz (`60.000 Hz`).
pub const DEFAULT_REFRESH_MHZ: u32 = 60_000;
/// Microseconds per second.
pub const US_PER_SEC: u64 = 1_000_000;
/// Default compositor safety margin before hardware vblank, in microseconds.
pub const DEFAULT_VBLANK_MARGIN_US: u64 = 500;

const NS_PER_SEC: u128 = 1_000_000_000_000;

/// Opaque display identifier matching connector / CRTC output slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DisplayId(pub u32);

/// Errors returned by [`FramePacer`] and display cadence validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisplayError {
    /// Invalid or unsupported connector name.
    InvalidConnector,
    /// Refresh rate or VRR range falls outside `MIN_REFRESH_MHZ..=MAX_REFRESH_MHZ`.
    InvalidRefreshRate,
    /// Active display quota (`MAX_PACED_DISPLAYS`) exceeded.
    DisplayLimitExceeded,
    /// Referenced [`DisplayId`] is not registered.
    UnknownDisplay(DisplayId),
    /// Non-finite or invalid input pointer sample.
    InvalidPointerSample,
}

impl Display for DisplayError {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidConnector => write!(f, "invalid display connector name"),
            Self::InvalidRefreshRate => write!(f, "refresh rate or VRR bounds invalid"),
            Self::DisplayLimitExceeded => write!(f, "maximum paced displays exceeded"),
            Self::UnknownDisplay(id) => write!(f, "unknown display {}", id.0),
            Self::InvalidPointerSample => write!(f, "non-finite pointer drag sample"),
        }
    }
}

/// Hardware timing configuration for one independent physical display head.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisplaySpec {
    /// Display identifier.
    pub id: DisplayId,
    /// Connector name (e.g. `"eDP-1"`, `"HDMI-A-1"`).
    pub connector: String,
    /// Active nominal vertical refresh rate in millihertz (e.g. `144_014` for 144.01 Hz).
    pub refresh_mhz: u32,
    /// Optional VRR `[min_mhz, max_mhz]` adaptive sync window.
    pub vrr_range_mhz: Option<[u32; 2]>,
    /// Initial hardware vblank phase offset in microseconds.
    pub vblank_phase_us: u64,
}

impl DisplaySpec {
    /// Validates connector name, refresh rate, and VRR range invariants.
    pub fn validate(&self) -> Result<(), DisplayError> {
        if self.connector.is_empty()
            || self.connector.len() > 64
            || !self
                .connector
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        {
            return Err(DisplayError::InvalidConnector);
        }
        if !(MIN_REFRESH_MHZ..=MAX_REFRESH_MHZ).contains(&self.refresh_mhz) {
            return Err(DisplayError::InvalidRefreshRate);
        }
        if let Some([min_mhz, max_mhz]) = self.vrr_range_mhz
            && (!(MIN_REFRESH_MHZ..=MAX_REFRESH_MHZ).contains(&min_mhz)
                || !(MIN_REFRESH_MHZ..=MAX_REFRESH_MHZ).contains(&max_mhz)
                || min_mhz > self.refresh_mhz
                || self.refresh_mhz > max_mhz)
        {
            return Err(DisplayError::InvalidRefreshRate);
        }
        Ok(())
    }

    /// Nominal frame period rounded to microseconds.
    pub const fn period_us(&self) -> u64 {
        (NS_PER_SEC / (self.refresh_mhz as u128)) as u64 / 1_000
    }
}

/// Borrowed zero-allocation scheduled frame present slot emitted by
/// [`FramePacer::poll_due_presents_with`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresentGrantRef<'a> {
    /// Target display identifier.
    pub display_id: DisplayId,
    /// Connector name of the target display.
    pub connector: &'a str,
    /// Sequential vblank counter for this display.
    pub vblank_seq: u64,
    /// Target hardware vblank timestamp in microseconds.
    pub target_vblank_us: u64,
    /// Latest compositor submit deadline (`target_vblank_us - margin`) in microseconds.
    pub present_deadline_us: u64,
    /// Nominal frame budget in microseconds for this display's active refresh mode.
    pub frame_budget_us: u64,
    /// Whether this frame already overran the target vblank.
    pub missed_deadline: bool,
    /// Earliest pending input timestamp driving this dirty frame, if any.
    pub input_ts_us: Option<u64>,
}

/// Scheduled frame present slot emitted for one specific display without blocking sibling heads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PresentGrant {
    /// Target display identifier.
    pub display_id: DisplayId,
    /// Connector name of the target display.
    pub connector: String,
    /// Sequential vblank counter for this display.
    pub vblank_seq: u64,
    /// Target hardware vblank timestamp in microseconds.
    pub target_vblank_us: u64,
    /// Latest compositor submit deadline (`target_vblank_us - margin`) in microseconds.
    pub present_deadline_us: u64,
    /// Nominal frame budget in microseconds for this display's active refresh mode.
    pub frame_budget_us: u64,
    /// Whether this frame already overran the target vblank.
    pub missed_deadline: bool,
    /// Earliest pending input timestamp driving this dirty frame, if any.
    pub input_ts_us: Option<u64>,
}

/// Per-display independent vblank cadence state tracked by [`FramePacer`].
#[derive(Clone, Debug)]
pub struct DisplayCadence {
    spec: DisplaySpec,
    vblank_index: u64,
    last_present_us: Option<u64>,
    presented_frames: u64,
    missed_vblanks: u64,
    pending_dirty: bool,
    oldest_dirty_input_us: Option<u64>,
}

impl DisplayCadence {
    /// Creates cadence state aligned to `spec.vblank_phase_us`.
    pub fn new(spec: DisplaySpec) -> Result<Self, DisplayError> {
        spec.validate()?;
        Ok(Self {
            spec,
            vblank_index: 1,
            last_present_us: None,
            presented_frames: 0,
            missed_vblanks: 0,
            pending_dirty: true,
            oldest_dirty_input_us: None,
        })
    }

    /// Returns the display's hardware timing specification.
    pub const fn spec(&self) -> &DisplaySpec {
        &self.spec
    }

    /// Total frames presented on this display independently of other displays.
    pub const fn presented_frames(&self) -> u64 {
        self.presented_frames
    }

    /// Total vblank deadlines missed on this display.
    pub const fn missed_vblanks(&self) -> u64 {
        self.missed_vblanks
    }

    /// Last present timestamp in microseconds, if any.
    pub const fn last_present_us(&self) -> Option<u64> {
        self.last_present_us
    }

    /// Nominal frame budget in microseconds.
    pub const fn frame_budget_us(&self) -> u64 {
        self.spec.period_us()
    }

    /// Computes exact drift-free vblank timestamp `k` in microseconds using `u128` rational arithmetic.
    pub const fn vblank_at_index_us(&self, k: u64) -> u64 {
        let elapsed_us = ((k as u128 * 1_000_000_000u128) + (self.spec.refresh_mhz as u128 / 2))
            / (self.spec.refresh_mhz as u128);
        self.spec.vblank_phase_us.saturating_add(elapsed_us as u64)
    }

    /// Next target hardware vblank timestamp in microseconds.
    pub const fn next_vblank_us(&self) -> u64 {
        self.vblank_at_index_us(self.vblank_index)
    }

    /// Next compositor submit deadline in microseconds (`next_vblank_us - margin`).
    pub const fn next_present_deadline_us(&self, margin_us: u64) -> u64 {
        self.next_vblank_us().saturating_sub(margin_us)
    }

    /// Marks this display dirty from an input/render timestamp `input_ts_us`.
    pub fn mark_dirty(&mut self, input_ts_us: Option<u64>) {
        self.pending_dirty = true;
        if let Some(ts) = input_ts_us {
            self.oldest_dirty_input_us = Some(match self.oldest_dirty_input_us {
                Some(prev) => prev.min(ts),
                None => ts,
            });
        }
    }

    /// Returns `true` when this display has reached its own vblank submit window at `now_us`.
    pub fn is_due(&self, now_us: u64, margin_us: u64) -> bool {
        if let Some([_, max_mhz]) = self.spec.vrr_range_mhz
            && self.pending_dirty
        {
            let min_period_us = ((NS_PER_SEC / (max_mhz as u128)) as u64) / 1_000;
            let earliest = self
                .last_present_us
                .map_or(self.spec.vblank_phase_us, |last| {
                    last.saturating_add(min_period_us)
                });
            return now_us >= earliest;
        }
        now_us >= self.next_present_deadline_us(margin_us)
    }

    fn take_due_grant_meta(
        &mut self,
        now_us: u64,
        margin_us: u64,
        only_when_dirty: bool,
    ) -> Option<DueGrantMeta> {
        if only_when_dirty && !self.pending_dirty {
            return None;
        }
        if !self.is_due(now_us, margin_us) {
            return None;
        }

        let target_vblank_us = if self.spec.vrr_range_mhz.is_some() {
            now_us.saturating_add(margin_us)
        } else {
            self.next_vblank_us()
        };
        let deadline_us = target_vblank_us.saturating_sub(margin_us);
        let missed_deadline = self.spec.vrr_range_mhz.is_none() && now_us > target_vblank_us;
        if missed_deadline {
            self.missed_vblanks = self.missed_vblanks.saturating_add(1);
        }

        let vblank_seq = self.vblank_index;
        if self.spec.vrr_range_mhz.is_some() {
            self.vblank_index = self.vblank_index.saturating_add(1);
        } else {
            // Jump directly past long idle/S3 gaps in O(1) before fine-stepping at most 1-2 vblanks.
            let mut next_k = self.vblank_index.saturating_add(1);
            if now_us > self.spec.vblank_phase_us {
                let elapsed = (now_us - self.spec.vblank_phase_us) as u128;
                let est_k = ((elapsed * self.spec.refresh_mhz as u128) / 1_000_000_000u128) as u64;
                next_k = next_k.max(est_k);
            }
            while self.vblank_at_index_us(next_k) <= now_us {
                next_k = next_k.saturating_add(1);
            }
            self.vblank_index = next_k;
        }

        self.last_present_us = Some(now_us);
        self.presented_frames = self.presented_frames.saturating_add(1);
        self.pending_dirty = false;
        let input_ts_us = self.oldest_dirty_input_us.take();

        Some(DueGrantMeta {
            display_id: self.spec.id,
            vblank_seq,
            target_vblank_us,
            present_deadline_us: deadline_us,
            frame_budget_us: self.frame_budget_us(),
            missed_deadline,
            input_ts_us,
        })
    }

    fn take_due_grant_ref(
        &mut self,
        now_us: u64,
        margin_us: u64,
        only_when_dirty: bool,
    ) -> Option<PresentGrantRef<'_>> {
        let meta = self.take_due_grant_meta(now_us, margin_us, only_when_dirty)?;
        Some(PresentGrantRef {
            display_id: meta.display_id,
            connector: &self.spec.connector,
            vblank_seq: meta.vblank_seq,
            target_vblank_us: meta.target_vblank_us,
            present_deadline_us: meta.present_deadline_us,
            frame_budget_us: meta.frame_budget_us,
            missed_deadline: meta.missed_deadline,
            input_ts_us: meta.input_ts_us,
        })
    }

    fn take_due_grant_into(
        &mut self,
        now_us: u64,
        margin_us: u64,
        only_when_dirty: bool,
        slot: &mut PresentGrant,
    ) -> bool {
        let Some(meta) = self.take_due_grant_meta(now_us, margin_us, only_when_dirty) else {
            return false;
        };
        slot.display_id = meta.display_id;
        if slot.connector != self.spec.connector {
            slot.connector.clear();
            slot.connector.push_str(&self.spec.connector);
        }
        slot.vblank_seq = meta.vblank_seq;
        slot.target_vblank_us = meta.target_vblank_us;
        slot.present_deadline_us = meta.present_deadline_us;
        slot.frame_budget_us = meta.frame_budget_us;
        slot.missed_deadline = meta.missed_deadline;
        slot.input_ts_us = meta.input_ts_us;
        true
    }
}

struct DueGrantMeta {
    display_id: DisplayId,
    vblank_seq: u64,
    target_vblank_us: u64,
    present_deadline_us: u64,
    frame_budget_us: u64,
    missed_deadline: bool,
    input_ts_us: Option<u64>,
}

/// Coordinates independent mixed-refresh present schedules across all active displays.
#[derive(Clone, Debug)]
pub struct FramePacer {
    margin_us: u64,
    displays: Vec<DisplayCadence>,
}

impl Default for FramePacer {
    fn default() -> Self {
        Self::new(DEFAULT_VBLANK_MARGIN_US)
    }
}

impl FramePacer {
    /// Creates an empty pacer using `margin_us` pre-vblank submit headroom.
    pub const fn new(margin_us: u64) -> Self {
        Self {
            margin_us,
            displays: Vec::new(),
        }
    }

    /// Returns the configured pre-vblank compositor safety margin in microseconds.
    pub const fn margin_us(&self) -> u64 {
        self.margin_us
    }

    /// Active per-display cadence records.
    pub fn displays(&self) -> &[DisplayCadence] {
        &self.displays
    }

    /// Looks up cadence state for `id`.
    pub fn display(&self, id: DisplayId) -> Option<&DisplayCadence> {
        self.displays.iter().find(|d| d.spec.id == id)
    }

    /// Adds a display or updates its refresh/VRR timing when `id` already exists.
    pub fn add_or_update_display(&mut self, spec: DisplaySpec) -> Result<(), DisplayError> {
        spec.validate()?;
        if let Some(pos) = self.displays.iter().position(|d| d.spec.id == spec.id) {
            self.displays[pos] = DisplayCadence::new(spec)?;
            return Ok(());
        }
        if self.displays.len() >= MAX_PACED_DISPLAYS {
            return Err(DisplayError::DisplayLimitExceeded);
        }
        self.displays.push(DisplayCadence::new(spec)?);
        Ok(())
    }

    /// Removes a disconnected display without disturbing sibling display cadences.
    pub fn remove_display(&mut self, id: DisplayId) -> bool {
        let before = self.displays.len();
        self.displays.retain(|d| d.spec.id != id);
        self.displays.len() != before
    }

    /// Marks `id` dirty with optional earliest driving input timestamp `input_ts_us`.
    pub fn mark_display_dirty(
        &mut self,
        id: DisplayId,
        input_ts_us: Option<u64>,
    ) -> Result<(), DisplayError> {
        let Some(d) = self.displays.iter_mut().find(|d| d.spec.id == id) else {
            return Err(DisplayError::UnknownDisplay(id));
        };
        d.mark_dirty(input_ts_us);
        Ok(())
    }

    /// Evaluates every display independently at `now_us` and streams due [`PresentGrantRef`]s
    /// straight to `on_grant` with zero heap allocations.
    pub fn poll_due_presents_with(
        &mut self,
        now_us: u64,
        only_when_dirty: bool,
        mut on_grant: impl FnMut(PresentGrantRef<'_>),
    ) {
        for d in &mut self.displays {
            if let Some(grant) = d.take_due_grant_ref(now_us, self.margin_us, only_when_dirty) {
                on_grant(grant);
            }
        }
    }

    /// Evaluates every display independently at `now_us` and updates `out` in place, reusing outer
    /// vector and connector `String` capacities across calls (`0` steady-state heap allocations).
    pub fn poll_due_presents_into(
        &mut self,
        now_us: u64,
        only_when_dirty: bool,
        out: &mut Vec<PresentGrant>,
    ) {
        let mut count = 0usize;
        for d in &mut self.displays {
            if count < out.len() {
                if d.take_due_grant_into(now_us, self.margin_us, only_when_dirty, &mut out[count]) {
                    count += 1;
                }
            } else if let Some(g) = d.take_due_grant_ref(now_us, self.margin_us, only_when_dirty) {
                out.push(PresentGrant {
                    display_id: g.display_id,
                    connector: String::from(g.connector),
                    vblank_seq: g.vblank_seq,
                    target_vblank_us: g.target_vblank_us,
                    present_deadline_us: g.present_deadline_us,
                    frame_budget_us: g.frame_budget_us,
                    missed_deadline: g.missed_deadline,
                    input_ts_us: g.input_ts_us,
                });
                count += 1;
            }
        }
        out.truncate(count);
    }

    /// Evaluates every display independently at `now_us` and emits due [`PresentGrant`]s.
    ///
    /// Slow external displays (e.g. `60 Hz`) never delay or throttle fast displays (`144 Hz`).
    pub fn poll_due_presents(&mut self, now_us: u64, only_when_dirty: bool) -> Vec<PresentGrant> {
        let mut grants = Vec::with_capacity(self.displays.len());
        self.poll_due_presents_into(now_us, only_when_dirty, &mut grants);
        grants
    }

    /// Returns the earliest next present deadline across all displays (`None` when empty).
    pub fn next_wakeup_us(&self) -> Option<u64> {
        self.displays
            .iter()
            .map(|d| d.next_present_deadline_us(self.margin_us))
            .min()
    }
}
