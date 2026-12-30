//! Pure bare-metal PCIe NVMe Express 1.4 driver for CranOS.
//!
//! Each NVMe controller uses polling mode for its admin and I/O queues.
//! Blocks stream through controller-owned DMA buffers. `bulk.rs` has a second
//! I/O queue for the large reads of the store.

pub(crate) mod background;
mod bulk;
mod controller;
mod disk;
mod health;
mod init;
mod io;
mod job;
mod partitions;
mod power;
mod queue;
mod state;

use crate::pci::{pci_read32, pci_write32};
use crate::{cpu, kprintln, mem, pass_time, read_later};

use state::{NVME_CTRLS, NVME_DISKS, log, rd32, wr32, wr64};

pub use background::WAIT as RECOVERY_WAIT;
pub use bulk::{PLACES, Piece, Stream, Ticket, has_lost_write};
pub use disk::{OpenDisk, is_recovering, is_silent, read_bytes, read_bytes_phys};
pub use health::{
    ControllerHealth, collect_health, error_log_report, format_error_log, format_smart_alerts,
    format_smart_and_gpt, health_later, run_device_self_test, self_test_log_report,
    smart_and_gpt_report,
};
pub use init::{add_late_disks, init, late_controllers};
pub use job::{Job, Work, poll_for};
pub use partitions::{gpt_partitions, gpt_report};
pub use power::{resume_after_s3, shutdown};
pub use state::{MOST_NAMESPACES, claimed_pci_bdfs, disk_count, disk_info};
