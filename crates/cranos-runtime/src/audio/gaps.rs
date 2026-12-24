//! The causes of the gaps in the output. The mixer counts them and keeps the last ones.
use super::mixer::{SLOTS, Source};

/// The mixer keeps this many gaps.
pub const KEPT: usize = 16;

/// The reason for an underrun of one source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cause {
    /// The source was late. No other source had samples, so the output became silent.
    LateAlone,
    /// The source was late and left the mix. Another source had samples.
    LateInMix,
    /// The source was in time. No step moved its samples before the device ran empty.
    DeviceEmpty,
}

impl Cause {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LateAlone => "late_alone",
            Self::LateInMix => "late_in_mix",
            Self::DeviceEmpty => "device_empty",
        }
    }
}

/// The underruns by cause.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Causes {
    pub late_alone: u64,
    pub late_in_mix: u64,
    pub device_empty: u64,
}

impl Causes {
    pub(super) const NONE: Self = Self {
        late_alone: 0,
        late_in_mix: 0,
        device_empty: 0,
    };

    pub(super) fn add(&mut self, cause: Cause) {
        *match cause {
            Cause::LateAlone => &mut self.late_alone,
            Cause::LateInMix => &mut self.late_in_mix,
            Cause::DeviceEmpty => &mut self.device_empty,
        } += 1;
    }

    pub const fn total(&self) -> u64 {
        self.late_alone + self.late_in_mix + self.device_empty
    }
}

/// The clocks of the player. A route without speakers has only the time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Moment {
    pub now: u64,
    /// The time since the previous step.
    pub since_step_ns: Option<u64>,
    /// The frames between the position of the device and the end of the sound.
    pub lead: Option<usize>,
    /// The frames that the device took since its start beyond the nominal rate.
    pub device_ahead: Option<i64>,
}

impl Moment {
    pub(super) const fn without_device(now: u64) -> Self {
        Self {
            now,
            since_step_ns: None,
            lead: None,
            device_ahead: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GapSource {
    pub owner: Source,
    /// None for a source without an underrun in this gap.
    pub cause: Option<Cause>,
    pub queued_frames: usize,
    pub since_packet_ns: Option<u64>,
    /// The pause before the packet that filled the empty queue after the previous step.
    pub pause_ns: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gap {
    /// The first gap since the boot has the number 1.
    pub number: u64,
    pub moment: Moment,
    pub sources: [Option<GapSource>; SLOTS],
}

/// The last gaps in fixed memory.
pub struct Gaps {
    kept: [Option<Gap>; KEPT],
    count: u64,
}

impl Gaps {
    pub(super) const fn new() -> Self {
        Self {
            kept: [None; KEPT],
            count: 0,
        }
    }

    pub(super) fn push(&mut self, moment: Moment, sources: [Option<GapSource>; SLOTS]) {
        let slot = (self.count % KEPT as u64) as usize;
        self.count += 1;
        self.kept[slot] = Some(Gap {
            number: self.count,
            moment,
            sources,
        });
    }

    /// The oldest one comes first.
    pub fn iter(&self) -> impl Iterator<Item = &Gap> {
        let (new, old) = self.kept.split_at((self.count % KEPT as u64) as usize);
        old.iter().chain(new).flatten()
    }
}
