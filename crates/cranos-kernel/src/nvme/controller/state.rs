use super::super::bulk::Bulk;
use super::super::queue::NvmeQueue;
use super::super::{background, pci_read32, pci_write32};
use cranos_runtime::nvme_recovery::Recovery;

pub(super) type Result<T> = core::result::Result<T, &'static str>;

pub(super) const COMMAND: u8 = 0x04;
pub(super) const BAR: u8 = 0x10;

pub(in super::super) struct NvmeController {
    pub(in super::super) pci_loc: (u8, u8, u8),
    pub(in super::super) bar0: u64,
    pub(in super::super) model: String,
    pub(in super::super) serial: String,
    pub(in super::super) firmware: String,
    pub(in super::super) max_xfer_bytes: usize,
    pub(in super::super) admin_q: NvmeQueue,
    pub(in super::super) admin_buf_phys: u64,
    pub(in super::super) io_q: NvmeQueue,
    pub(in super::super) background: background::Slot,
    pub(in super::super) bulk: Bulk,
    pub(in super::super) prp_list_phys: u64,
    pub(in super::super) bounce_phys: u64,
    pub(in super::super) namespaces: Vec<(u32, usize, u64)>,
    pub(in super::super) recovery: Recovery,
    ready_limit_ms: u64,
    pub(super) pci: PciState,
    pub(super) setup: SetupProgress,
    pub(super) next_check: u64,
    pub(super) used: u64,
    pub(super) waits_since: Option<u64>,
}

pub(super) struct PciState {
    pub(super) id: u32,
    pub(super) command: u32,
    pub(super) bar: [u32; 2],
    pub(super) device_control: Option<(u8, u32)>,
}

impl PciState {
    fn read((bus, dev, func): (u8, u8, u8)) -> Self {
        let read = |at| pci_read32(bus, dev, func, at);
        let mut device_control = None;
        let mut at = if read(COMMAND) & (1 << 20) != 0 {
            read(0x34) as u8 & !3
        } else {
            0
        };
        for _ in 0..48 {
            if at < 0x40 {
                break;
            }
            let header = read(at);
            if header as u8 == 0x10 {
                device_control = Some((at + 8, read(at + 8) & 0xFFFF));
                break;
            }
            at = (header >> 8) as u8 & !3;
        }
        Self {
            id: read(0),
            command: read(COMMAND) & 0xFFFF,
            bar: [read(BAR), read(BAR + 4)],
            device_control,
        }
    }
}

#[derive(Default)]
pub(super) struct SetupProgress {
    pub(super) step: usize,
    pub(super) cid: Option<u16>,
}

impl NvmeController {
    // Caller in `nvme/init.rs` passes the 8 hardware init arguments directly.
    #[expect(clippy::too_many_arguments)]
    pub(in super::super) fn new(
        pci_loc: (u8, u8, u8),
        bar0: u64,
        ready_limit_ms: u64,
        admin_q: NvmeQueue,
        io_q: NvmeQueue,
        bulk_q: NvmeQueue,
        admin_buf_phys: u64,
        prp_list_phys: u64,
    ) -> Self {
        Self {
            pci_loc,
            bar0,
            admin_q,
            io_q,
            admin_buf_phys,
            prp_list_phys,
            pci: PciState::read(pci_loc),
            recovery: Recovery::new(ready_limit_ms),
            ready_limit_ms,
            model: String::new(),
            serial: String::new(),
            firmware: String::new(),
            max_xfer_bytes: 0,
            bounce_phys: 0,
            namespaces: Vec::new(),
            background: background::Slot::default(),
            bulk: Bulk::new(bulk_q),
            setup: SetupProgress::default(),
            next_check: 0,
            used: 0,
            waits_since: None,
        }
    }

    pub(in super::super) fn admin_reply(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.admin_buf_phys as *const u8, 4096) }
    }

    pub(in super::super) fn ready_limit_ms(&self) -> u64 {
        self.ready_limit_ms
    }

    pub(super) fn config(&self, at: u8) -> u32 {
        pci_read32(self.pci_loc.0, self.pci_loc.1, self.pci_loc.2, at)
    }

    pub(super) fn set_config(&self, at: u8, value: u32) {
        pci_write32(self.pci_loc.0, self.pci_loc.1, self.pci_loc.2, at, value);
    }
}
