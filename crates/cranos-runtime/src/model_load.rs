//! Stepped model disk-extent cursor and foreground/background GPU upload pacing (`#415`).
//!
//! Keeps model streaming, sparse-gap zeroing, and incremental GPU weight upload within bounded
//! main-loop budgets so the desktop stays responsive while multi-GiB models load or re-upload.

use alloc::vec::Vec;

/// Default maximum byte length zeroed in one desktop pass for sparse holes.
pub const DEFAULT_ZERO_STEP_BYTES: usize = 2 * 1024 * 1024;
/// Desktop pass budget while a user or API caller actively waits for a model load/upload.
pub const FOREGROUND_STEP_BUDGET_NS: u64 = 6_000_000;
/// Desktop pass budget for proactive background re-upload to the shared GPU service.
pub const BACKGROUND_STEP_BUDGET_NS: u64 = 3_000_000;
/// Quiet window required after the most recent Venus window presentation before background upload
/// issues new GPU work ("windows go first").
pub const WINDOW_QUIET_NS: u64 = 50_000_000;

/// One logical range of a model file mapped onto a block device or a zero-filled sparse hole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiskExtent {
    pub file_off: u64,
    pub disk_off: u64,
    pub len: u64,
    pub zero: bool,
}

/// One bounded unit of work produced by [`ExtentCursor::next_step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamStep {
    /// Sector-aligned disk read whose `[skip..skip + copy_len]` slice copies to `file_off`.
    Read {
        disk_off: u64,
        read_len: usize,
        skip: usize,
        file_off: u64,
        copy_len: usize,
    },
    /// Zero-fill `len` bytes starting at `file_off` in the physical model arena.
    Zero {
        file_off: u64,
        len: usize,
    },
}

/// Slices a sorted extent list (including implicit holes and unaligned tails) into bounded,
/// sector-aligned disk reads and bounded zero-fill chunks.
#[derive(Clone, Debug)]
pub struct ExtentCursor {
    extents: Vec<DiskExtent>,
    ext_idx: usize,
    file_pos: u64,
    total_bytes: u64,
    disk_bytes: u64,
    sector_bytes: usize,
    max_piece_bytes: usize,
    zero_step_bytes: usize,
}

impl ExtentCursor {
    /// Builds a cursor covering `0..total_bytes`.
    ///
    /// Returns `None` if `sector_bytes == 0`, `max_piece_bytes < sector_bytes`, or an extent
    /// lies out of order or past `disk_bytes`.
    pub fn new(
        mut extents: Vec<DiskExtent>,
        total_bytes: u64,
        disk_bytes: u64,
        sector_bytes: usize,
        max_piece_bytes: usize,
        zero_step_bytes: usize,
    ) -> Option<Self> {
        if sector_bytes == 0 || max_piece_bytes < sector_bytes {
            return None;
        }
        let aligned_piece = (max_piece_bytes / sector_bytes) * sector_bytes;
        if aligned_piece == 0 {
            return None;
        }
        extents.sort_by_key(|e| e.file_off);
        let mut prev_end = 0u64;
        let mut normalized = Vec::with_capacity(extents.len());
        for mut ext in extents {
            if ext.len == 0 || ext.file_off >= total_bytes {
                continue;
            }
            if ext.file_off < prev_end {
                return None;
            }
            ext.len = ext.len.min(total_bytes - ext.file_off);
            if !ext.zero {
                let end = ext.disk_off.checked_add(ext.len)?;
                if end > disk_bytes {
                    return None;
                }
            }
            prev_end = ext.file_off.checked_add(ext.len)?;
            normalized.push(ext);
        }
        Some(Self {
            extents: normalized,
            ext_idx: 0,
            file_pos: 0,
            total_bytes,
            disk_bytes,
            sector_bytes,
            max_piece_bytes: aligned_piece,
            zero_step_bytes: zero_step_bytes.max(4096),
        })
    }

    #[inline]
    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    #[inline]
    pub fn emitted_bytes(&self) -> u64 {
        self.file_pos
    }

    #[inline]
    pub fn is_finished(&self) -> bool {
        self.file_pos >= self.total_bytes
    }

    /// Emits the next bounded sector-aligned read or zero-fill slice, or `None` once all bytes
    /// up to `total_bytes` have been emitted.
    pub fn next_step(&mut self) -> Option<StreamStep> {
        while self.ext_idx < self.extents.len() {
            let ext = self.extents[self.ext_idx];
            let ext_end = ext.file_off + ext.len;
            if self.file_pos >= ext_end {
                self.ext_idx += 1;
                continue;
            }
            // Implicit sparse hole before this extent.
            if self.file_pos < ext.file_off {
                let take = (ext.file_off - self.file_pos).min(self.zero_step_bytes as u64) as usize;
                let file_off = self.file_pos;
                self.file_pos += take as u64;
                return Some(StreamStep::Zero { file_off, len: take });
            }
            let in_ext = self.file_pos - ext.file_off;
            let rem = ext.len - in_ext;
            if ext.zero {
                let take = rem.min(self.zero_step_bytes as u64) as usize;
                let file_off = self.file_pos;
                self.file_pos += take as u64;
                return Some(StreamStep::Zero { file_off, len: take });
            }
            let raw_disk = ext.disk_off + in_ext;
            let sec = self.sector_bytes as u64;
            let skip = (raw_disk % sec) as usize;
            let aligned_disk = raw_disk - skip as u64;
            let max_copy = self.max_piece_bytes - skip;
            let copy_len = (rem.min(max_copy as u64)) as usize;
            let mut read_len = (skip + copy_len).next_multiple_of(self.sector_bytes);
            if aligned_disk + read_len as u64 > self.disk_bytes {
                // Clamp to whole sectors remaining on the disk (valid because `raw_disk + copy_len <= disk_bytes`).
                read_len = ((self.disk_bytes - aligned_disk) as usize / self.sector_bytes) * self.sector_bytes;
                if read_len < skip + copy_len {
                    return None;
                }
            }
            let file_off = self.file_pos;
            self.file_pos += copy_len as u64;
            return Some(StreamStep::Read {
                disk_off: aligned_disk,
                read_len,
                skip,
                file_off,
                copy_len,
            });
        }
        // Trailing sparse gap up to `total_bytes`.
        if self.file_pos < self.total_bytes {
            let take = (self.total_bytes - self.file_pos).min(self.zero_step_bytes as u64) as usize;
            let file_off = self.file_pos;
            self.file_pos += take as u64;
            return Some(StreamStep::Zero { file_off, len: take });
        }
        None
    }
}

/// Delay after the first interactive desktop frame before auto-starting the native GSP driver
/// so idle hardware drops into cool P8 without slowing power-on or racing boot-autostart apps.
pub const GSP_AUTOSTART_DELAY_NS: u64 = 3_000_000_000;

/// Inputs evaluated by [`evaluate_gsp_autostart`] to decide whether delayed native GSP auto-start
/// should wait, begin, or permanently skip on this boot (`#415` point 128).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspAutoStartInputs {
    pub elapsed_since_interactive_ns: u64,
    pub startup_done: bool,
    pub has_supported_gpu: bool,
    pub is_hypervisor: bool,
    pub gsp_ready_or_initializing: bool,
    pub user_unloaded: bool,
    pub iommu_assigned_or_quarantined: bool,
    pub gpu_service_or_direct_active: bool,
    pub vr_active: bool,
    pub model_loading: bool,
    pub boot_autostart_gpu_pending: bool,
    pub crash_mark_present: bool,
}

/// Decision returned by [`evaluate_gsp_autostart`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GspAutoStartDecision {
    Wait,
    Start,
    Skip(&'static str),
}

/// Pure policy deciding whether to auto-start the native GSP driver at rest (`#415` point 128).
pub const fn evaluate_gsp_autostart(inputs: &GspAutoStartInputs) -> GspAutoStartDecision {
    if inputs.is_hypervisor || !inputs.has_supported_gpu {
        return GspAutoStartDecision::Skip("no_supported_gpu");
    }
    if inputs.crash_mark_present {
        return GspAutoStartDecision::Skip("previous_crash_mark");
    }
    if inputs.user_unloaded {
        return GspAutoStartDecision::Skip("user_unloaded");
    }
    if inputs.gsp_ready_or_initializing {
        return GspAutoStartDecision::Skip("already_active");
    }
    if inputs.iommu_assigned_or_quarantined
        || inputs.gpu_service_or_direct_active
        || inputs.vr_active
    {
        return GspAutoStartDecision::Skip("gpu_in_use");
    }
    if inputs.model_loading {
        return GspAutoStartDecision::Skip("model_loading");
    }
    if !inputs.startup_done
        || inputs.boot_autostart_gpu_pending
        || inputs.elapsed_since_interactive_ns < GSP_AUTOSTART_DELAY_NS
    {
        return GspAutoStartDecision::Wait;
    }
    GspAutoStartDecision::Start
}

/// Priority class controlling GPU upload pacing and window-draw yielding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UploadPriority {
    /// Interactive load or prompt waiting on weights: steady bounded slices without stalling desktop.
    Foreground,
    /// Proactive re-upload after GPU handoff: yields whenever windows are drawing or compute paused.
    Background,
}

impl UploadPriority {
    /// Maximum nanoseconds this upload should spend inside one desktop main-loop pass.
    #[inline]
    pub const fn step_budget_ns(self) -> u64 {
        match self {
            Self::Foreground => FOREGROUND_STEP_BUDGET_NS,
            Self::Background => BACKGROUND_STEP_BUDGET_NS,
        }
    }

    /// Returns `true` when this pass must yield the GPU to drawing windows or a pause request.
    #[inline]
    pub const fn should_yield(
        self,
        now_ns: u64,
        last_window_present_ns: u64,
        compute_paused: bool,
    ) -> bool {
        match self {
            Self::Foreground => false,
            Self::Background => {
                compute_paused
                    || (last_window_present_ns != 0
                        && now_ns.saturating_sub(last_window_present_ns) < WINDOW_QUIET_NS)
            }
        }
    }
}
