use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::gpu_service::{ClientGrant, ShmWindow, VENUS_GUEST_FEATURES};
use cranos_runtime::kernel_mmio_snap_tls_hotpath::VenusRespDescs;
use cranos_runtime::start_record::{Request, StartRecord};
use cranos_runtime::venus_bridge::VirtioGpuConfig;

use super::super::VirtioMmioDev;

const VIRTIO_DEV_GPU: u32 = 16;

pub(super) struct PendingResponse {
    pub(super) head: u16,
    pub(super) descs: VenusRespDescs,
    pub(super) request: Request,
    pub(super) asked_ns: u64,
}

pub(in super::super) struct VenusDevice {
    pub(in super::super) dev: VirtioMmioDev,
    pub(super) grant: ClientGrant,
    pub(super) shm: ShmWindow,
    pub(super) shm_sel: u32,
    pub(super) config: VirtioGpuConfig,
    pub(super) pending: Vec<PendingResponse>,
    pub(super) req_scratch: Vec<u8>,
    pub(super) reply_scratch: Vec<u8>,
    pub(super) local_only: bool,
    pub(in super::super) start: Option<Arc<StartRecord>>,
    // The time since which at least one request has no answer.
    pub(super) busy_since_ns: u64,
}

impl VenusDevice {
    pub(in super::super) fn new(grant: ClientGrant, shm: ShmWindow, local_only: bool) -> Self {
        Self {
            dev: VirtioMmioDev::new(VIRTIO_DEV_GPU, VENUS_GUEST_FEATURES, 2),
            grant,
            shm,
            shm_sel: 0,
            config: VirtioGpuConfig::for_venus_client(local_only, cfg!(feature = "venus-output")),
            pending: Vec::with_capacity(8),
            req_scratch: Vec::new(),
            reply_scratch: Vec::new(),
            local_only,
            start: None,
            busy_since_ns: 0,
        }
    }

    pub(in super::super) const fn grant(&self) -> ClientGrant {
        self.grant
    }

    pub(in super::super) const fn is_local_only(&self) -> bool {
        self.local_only
    }

    pub(in super::super) fn read32(&self, off: u32) -> u32 {
        match off {
            0x0B0 | 0x0B4 | 0x0B8 | 0x0BC => self.shm.read_mmio_reg(self.shm_sel, off),
            0x100..=0x110 => self.config.read_mmio_reg(off),
            _ => self.dev.read32(off, 0),
        }
    }
}
