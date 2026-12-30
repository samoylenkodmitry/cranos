use cranos_runtime::virtio_balloon::{
    BALLOON_NUM_QUEUES, BalloonTracker, VIRTIO_BALLOON_FEATURES_LO, VIRTIO_DEV_BALLOON,
};

use super::super::device::VirtioMmioDev;
use super::MmioBus;

impl<'a> MmioBus<'a> {
    /// Attaches the `virtio-balloon` (`0xD000_7000`, IRQ 3) free-page reporting & reclaim device.
    pub fn enable_balloon(&mut self, ram_bytes: usize, protected_low_bytes: usize) {
        self.balloon = Some((
            VirtioMmioDev::new(
                VIRTIO_DEV_BALLOON,
                VIRTIO_BALLOON_FEATURES_LO,
                BALLOON_NUM_QUEUES,
            ),
            BalloonTracker::new(ram_bytes, protected_low_bytes),
        ));
    }

    pub fn balloon_irq_pending(&self) -> bool {
        self.balloon
            .as_ref()
            .is_some_and(|(dev, _)| (dev.irq_status & 1) != 0)
    }

    /// Returns whether `virtio-balloon` has queued 2 MiB GPA chunks ready for NPT reclaim.
    pub fn has_balloon_reclaims(&self) -> bool {
        !self.balloon_reclaims.is_empty()
    }

    /// Drains all newly-reported 2 MiB GPA chunks from `virtio-balloon` for NPT unmap & return.
    pub fn drain_balloon_reclaims(&mut self) -> alloc::vec::Drain<'_, u64> {
        self.balloon_reclaims.drain(..)
    }

    /// Total 2 MiB chunks reported/reclaimed by `virtio-balloon` over this VM's lifetime.
    pub fn balloon_reclaimed_2m_chunks(&self) -> u64 {
        self.balloon
            .as_ref()
            .map_or(0, |(_, t)| t.reclaimed_2m_chunks())
    }
}
