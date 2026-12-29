use alloc::sync::Arc;

use super::super::device::VirtioMmioDev;
use super::backing::BlkBacking;
use crate::blk_channel::ApBlkChannel;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::InlineBlkId;
use cranos_runtime::start_record::StartRecord;
use cranos_runtime::virtio_blk::{self, Pace};
use cranos_runtime::vm_snapshot::VirtioDevSnapshot;

const VIRTIO_DEV_BLK: u32 = 2;
const VIRTIO_BLK_F_SEG_MAX: u32 = 1 << 2;
const VIRTIO_BLK_F_RO: u32 = 1 << 5;
const VIRTIO_BLK_F_FLUSH: u32 = 1 << 9;
pub(super) const SEG_MAX: u32 = 62;
pub(super) const QUEUE_SIZE: u16 = 256;

#[derive(Default)]
pub(in super::super) struct Counters {
    pub reads: u32,
    pub writes: u32,
    pub rejected: u32,
}

pub(super) struct Active {
    pub(super) request: virtio_blk::Request,
    pub(super) sent: bool,
    pub(super) dropped: bool,
}

pub(in super::super) struct BlkDevice<'a> {
    pub dev: VirtioMmioDev,
    pub backing: BlkBacking<'a>,
    pub(super) id: InlineBlkId,
    pub(super) active: Option<Active>,
    pub(super) pace: Pace,
    pub(super) unread: bool,
    pub(in super::super) record: Option<Arc<StartRecord>>,
}

impl<'a> BlkDevice<'a> {
    pub fn new(backing: BlkBacking<'a>, id: &str) -> Self {
        // Linux sends no flush to a disk without this feature. An fsync would then end before the
        // data leaves the write cache of the drive.
        let feature = if backing.is_writable() {
            VIRTIO_BLK_F_FLUSH
        } else {
            VIRTIO_BLK_F_RO
        };
        let mut dev = VirtioMmioDev::new(VIRTIO_DEV_BLK, feature | VIRTIO_BLK_F_SEG_MAX, 1);
        dev.queue_size = QUEUE_SIZE;
        Self {
            dev,
            backing,
            id: InlineBlkId::new(id),
            active: None,
            pace: Pace::default(),
            unread: false,
            record: None,
        }
    }

    pub fn read32(&self, off: u32) -> u32 {
        match off {
            0x10C if self.dev.feat_lo & VIRTIO_BLK_F_SEG_MAX != 0 => SEG_MAX,
            _ => self.dev.read32(off, self.backing.len() / 512),
        }
    }

    pub fn irq_pending(&self) -> bool {
        self.dev.irq_status & 1 != 0
    }

    pub fn write32(
        &mut self,
        off: u32,
        val: u32,
        mem: &GuestMemTable,
        ensure_ram: &mut impl FnMut(u64, usize) -> bool,
        counters: &mut Counters,
    ) {
        let notified = self.dev.write32(off, val).is_some();
        // The disk still finishes the request. The volume must see the result of a write.
        if let Some(active) = &mut self.active
            && !self.dev.queues[0].ready
        {
            active.dropped = true;
        }
        if notified {
            self.unread = true;
            unsafe { self.pump(true, mem, ensure_ram, counters) };
        }
    }

    pub fn restore(&mut self, state: &VirtioDevSnapshot) {
        self.dev.restore(state);
        // The guest chose from these features at its start.
        self.dev.feat_lo = state.feat_lo;
        self.unread = true;
    }

    /// The device holds no request that it took from the queue.
    pub fn is_idle(&self) -> bool {
        self.active.is_none()
    }

    /// The way of the running request, when a guest CPU can wait for its reply for a short time.
    pub fn fast_reply(&self) -> Option<&'a ApBlkChannel> {
        let runs = self.active.as_ref().is_some_and(|active| !active.dropped);
        let fast = runs && self.pace.is_fast(crate::cpu::now_nanos());
        if fast { self.backing.channel() } else { None }
    }
}
