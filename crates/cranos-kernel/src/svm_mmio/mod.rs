//! Guest MMIO trap decoding (`VMEXIT_NPF = 0x400`) for AMD `SVM` micro-VMs.
//!
//! Provides a bounds-checked 4-level x86-64 guest page-table walker, minimal xAPIC,
//! I/O APIC, and AMD FCH PM stubs, and VirtIO 1.2 `virtio-mmio` v2 split-virtqueue devices:
//! - `0xD000_0000`: `virtio-console` (device ID `3`, RX queue `0`, TX queue `1`)
//! - `0xD000_1000`: read-only `virtio-blk` (device ID `2`, queue `0`, `VIRTIO_BLK_F_RO`)
//! - `0xD000_2000`: optional read-write `virtio-blk` workspace disk (device ID `2`, queue `0`)
//! - `0xD000_4000`: optional writable block volume (IRQ 3)

mod addr;
mod blk;
mod bus;
mod bus_io;
mod ctrl;
mod device;
mod emulate;
mod image;
mod render_queue;
mod venus_queue;

pub use crate::blk_channel::ApBlkChannel;
pub(crate) use addr::RENDER_BASE;
pub use addr::{VIRTIO_BLK_MMIO_BASE, VIRTIO_MMIO_BASE, is_disk};
pub use blk::BlkBacking;
pub use bus::MmioBus;
pub use emulate::{
    MmioOp, NpfInsnSite, emulate_npf_access, emulate_npf_with_ram, packet_page, translate_gva,
    user_read_gpa, user_write_gpa,
};
pub use image::{GuestDiskFile, ImageReplacement, ImageSource};

use device::{SplitQueue, VRING_DESC_F_NEXT, VRING_DESC_F_WRITE, VirtioMmioDev};
