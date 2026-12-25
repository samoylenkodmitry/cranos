use super::cadence::DisplayError;

/// Default maximum drag lookahead horizon in microseconds (bounded well below one frame).
pub const DEFAULT_MAX_LOOKAHEAD_US: u64 = 4_000;
/// Idle timeout after which velocity decays to zero to guarantee zero overshoot on stop.
pub const DEFAULT_STOP_DECAY_US: u64 = 18_000;

/// One raw high-frequency pointer sample ingested from USB xHCI, I2C-HID, or VR controller.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointerSample {
    /// Horizontal desktop coordinate in logical pixels.
    pub x: f32,
    /// Vertical desktop coordinate in logical pixels.
    pub y: f32,
    /// Monotonic sample capture timestamp in microseconds.
    pub timestamp_us: u64,
}

/// Coalesced vblank-aligned window-drag motion step emitted once per display frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DragFrameSample {
    /// Coalesced (and overshoot-safely predicted) X coordinate for the frame.
    pub x: f32,
    /// Coalesced (and overshoot-safely predicted) Y coordinate for the frame.
    pub y: f32,
    /// Filtered X velocity in pixels per second.
    pub vx_px_per_s: f32,
    /// Filtered Y velocity in pixels per second.
    pub vy_px_per_s: f32,
    /// Number of raw pointer samples collapsed into this single display frame.
    pub raw_samples_coalesced: usize,
    /// Newest raw input timestamp included in this frame (for input-to-present latency).
    pub latest_input_ts_us: u64,
    /// Earliest raw input timestamp accumulated since the prior vblank flush.
    pub oldest_pending_input_ts_us: u64,
    /// Lookahead horizon actually applied in microseconds (`<= 1` frame period).
    pub lookahead_applied_us: u64,
}

/// Coalesces bursty 1000 Hz+ pointer motion into vblank-aligned per-frame drag steps
/// with bounded lookahead and strict zero-overshoot guards on stops and sharp reversals.
#[derive(Clone, Debug)]
pub struct DragMotionCoalescer {
    max_lookahead_us: u64,
    stop_decay_us: u64,
    prev_sample: Option<PointerSample>,
    latest_sample: Option<PointerSample>,
    oldest_pending_ts_us: Option<u64>,
    pending_count: usize,
    vx_ema: f32,
    vy_ema: f32,
    reversed_x: bool,
    reversed_y: bool,
    total_raw_samples: u64,
    total_coalesced_frames: u64,
}

impl Default for DragMotionCoalescer {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_LOOKAHEAD_US, DEFAULT_STOP_DECAY_US)
    }
}

impl DragMotionCoalescer {
    /// Creates a coalescer capping lookahead to `min(max_lookahead_us, frame_period_us)`.
    pub const fn new(max_lookahead_us: u64, stop_decay_us: u64) -> Self {
        Self {
            max_lookahead_us,
            stop_decay_us,
            prev_sample: None,
            latest_sample: None,
            oldest_pending_ts_us: None,
            pending_count: 0,
            vx_ema: 0.0,
            vy_ema: 0.0,
            reversed_x: false,
            reversed_y: false,
            total_raw_samples: 0,
            total_coalesced_frames: 0,
        }
    }

    /// Total raw pointer samples ingested across the lifetime of this coalescer.
    pub const fn total_raw_samples(&self) -> u64 {
        self.total_raw_samples
    }

    /// Total vblank-aligned frames emitted across the lifetime of this coalescer.
    pub const fn total_coalesced_frames(&self) -> u64 {
        self.total_coalesced_frames
    }

    /// Pending un-flushed raw sample count inside the current frame window.
    pub const fn pending_samples(&self) -> usize {
        self.pending_count
    }

    /// Clears state at drag start/end boundaries so prior drag inertia never leaks across drags.
    pub fn reset(&mut self) {
        self.prev_sample = None;
        self.latest_sample = None;
        self.oldest_pending_ts_us = None;
        self.pending_count = 0;
        self.vx_ema = 0.0;
        self.vy_ema = 0.0;
        self.reversed_x = false;
        self.reversed_y = false;
    }

    /// Ingests one raw pointer sample, updating filtered velocity and reversal suppression guards.
    pub fn push_sample(&mut self, sample: PointerSample) -> Result<(), DisplayError> {
        if !sample.x.is_finite() || !sample.y.is_finite() {
            return Err(DisplayError::InvalidPointerSample);
        }

        if let Some(prev) = self.latest_sample {
            if sample.timestamp_us < prev.timestamp_us {
                return Ok(());
            }
            let dt_us = sample.timestamp_us.saturating_sub(prev.timestamp_us);
            if dt_us >= self.stop_decay_us {
                self.vx_ema = 0.0;
                self.vy_ema = 0.0;
                self.reversed_x = false;
                self.reversed_y = false;
            } else if dt_us > 0 {
                let dt_s = (dt_us as f32) * 1e-6;
                let dx = sample.x - prev.x;
                let dy = sample.y - prev.y;
                let inst_vx = dx / dt_s;
                let inst_vy = dy / dt_s;

                if (dx < 0.0 && self.vx_ema > 1e-3) || (dx > 0.0 && self.vx_ema < -1e-3) {
                    // Immediate sign reversal kills opposite-direction overshoot cleanly.
                    self.vx_ema = 0.0;
                    self.reversed_x = true;
                } else if dx == 0.0 {
                    self.vx_ema *= 0.25;
                } else {
                    self.vx_ema = 0.5 * self.vx_ema + 0.5 * inst_vx;
                    self.reversed_x = false;
                }

                if (dy < 0.0 && self.vy_ema > 1e-3) || (dy > 0.0 && self.vy_ema < -1e-3) {
                    self.vy_ema = 0.0;
                    self.reversed_y = true;
                } else if dy == 0.0 {
                    self.vy_ema *= 0.25;
                } else {
                    self.vy_ema = 0.5 * self.vy_ema + 0.5 * inst_vy;
                    self.reversed_y = false;
                }
            }
            self.prev_sample = Some(prev);
        }

        if self.oldest_pending_ts_us.is_none() {
            self.oldest_pending_ts_us = Some(sample.timestamp_us);
        }
        self.latest_sample = Some(sample);
        self.pending_count = self.pending_count.saturating_add(1);
        self.total_raw_samples = self.total_raw_samples.saturating_add(1);
        Ok(())
    }

    /// Coalesces all pending samples into one vblank-aligned move step for `target_present_us`.
    pub fn flush_for_vblank(
        &mut self,
        target_present_us: u64,
        frame_period_us: u64,
    ) -> Option<DragFrameSample> {
        if self.pending_count == 0 {
            return None;
        }
        let latest = self.latest_sample?;
        let oldest = self.oldest_pending_ts_us.unwrap_or(latest.timestamp_us);
        let raw_samples_coalesced = self.pending_count;

        let gap_us = target_present_us.saturating_sub(latest.timestamp_us);
        let capped_budget = self.max_lookahead_us.min(frame_period_us);
        let lookahead_us = if gap_us >= self.stop_decay_us {
            self.vx_ema = 0.0;
            self.vy_ema = 0.0;
            0
        } else {
            gap_us.min(capped_budget)
        };

        let dt_s = (lookahead_us as f32) * 1e-6;
        let (bound_x, bound_y) = self.prev_sample.map_or((0.0, 0.0), |p| {
            ((latest.x - p.x).abs(), (latest.y - p.y).abs())
        });

        let pred_dx = if self.reversed_x || lookahead_us == 0 || bound_x == 0.0 {
            0.0
        } else {
            (self.vx_ema * dt_s).clamp(-bound_x, bound_x)
        };
        let pred_dy = if self.reversed_y || lookahead_us == 0 || bound_y == 0.0 {
            0.0
        } else {
            (self.vy_ema * dt_s).clamp(-bound_y, bound_y)
        };

        let out_x = if pred_dx.is_finite() {
            latest.x + pred_dx
        } else {
            latest.x
        };
        let out_y = if pred_dy.is_finite() {
            latest.y + pred_dy
        } else {
            latest.y
        };

        self.pending_count = 0;
        self.oldest_pending_ts_us = None;
        self.reversed_x = false;
        self.reversed_y = false;
        self.total_coalesced_frames = self.total_coalesced_frames.saturating_add(1);

        Some(DragFrameSample {
            x: out_x,
            y: out_y,
            vx_px_per_s: self.vx_ema,
            vy_px_per_s: self.vy_ema,
            raw_samples_coalesced,
            latest_input_ts_us: latest.timestamp_us,
            oldest_pending_input_ts_us: oldest,
            lookahead_applied_us: lookahead_us,
        })
    }
}
