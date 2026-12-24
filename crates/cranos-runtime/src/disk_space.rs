//! Decides when the person gets a message about a disk without free space.

use alloc::{string::String, vec::Vec};

use crate::surface::Binding;
use crate::vfs_bridge::{STATUS_EDQUOT, STATUS_ENOSPC};

const GIB: u64 = 1 << 30;
/// One program gives one message about failed saves in this time.
const AGAIN_NS: u64 = 60_000_000_000;

/// A disk with less free space is almost full. It is a smaller part of a small disk.
pub const fn limit(total: u64) -> u64 {
    let part = total / 20;
    if part < GIB { part } else { GIB }
}

pub const fn is_full(status: i16) -> bool {
    matches!(status, STATUS_ENOSPC | STATUS_EDQUOT)
}

/// The disks that are almost full and the last failed save of each program.
#[derive(Default)]
pub struct DiskSpace {
    /// The name of the volume and its size. Another disk can get the same name later.
    low: Vec<(String, u64)>,
    failed: Vec<(Binding, u64)>,
}

impl DiskSpace {
    pub const fn new() -> Self {
        Self { low: Vec::new(), failed: Vec::new() }
    }

    /// Returns `true` when the disk became almost full. The next message about this disk needs twice
    /// the free space in between.
    pub fn is_news(&mut self, vol: &str, free: u64, total: u64) -> bool {
        let known = self.low.iter().position(|(name, size)| name == vol && *size == total);
        match known {
            Some(at) if free > 2 * limit(total) => {
                self.low.remove(at);
            }
            None if free < limit(total) => {
                self.low.retain(|(name, _)| name != vol);
                self.low.push((vol.into(), total));
                return true;
            }
            _ => {}
        }
        false
    }

    /// Returns `true` when the person should hear that a save of this program failed.
    pub fn is_failure_news(&mut self, program: Binding, now_ns: u64) -> bool {
        self.failed.retain(|(_, at)| now_ns.saturating_sub(*at) < AGAIN_NS);
        let news = self.failed.iter().all(|(known, _)| *known != program);
        if news {
            self.failed.push((program, now_ns));
        }
        news
    }
}
