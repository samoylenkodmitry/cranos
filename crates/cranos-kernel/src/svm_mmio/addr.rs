use cranos_runtime::storage_service::{
    MAX_STORAGE_PARTITIONS, STORAGE_PART_MMIO_BASE, STORAGE_PART_MMIO_STRIDE,
};

/// Base GPA of the `virtio-console` MMIO v2 register window.
pub const VIRTIO_MMIO_BASE: u64 = 0xD000_0000;
pub(super) const VIRTIO_CON_END: u64 = VIRTIO_MMIO_BASE + 0x200;
/// Base GPA of the read-only `virtio-blk` MMIO v2 register window.
pub const VIRTIO_BLK_MMIO_BASE: u64 = 0xD000_1000;
pub(super) const VIRTIO_BLK_END: u64 = VIRTIO_BLK_MMIO_BASE + 0x200;
// Base GPA of the read-write workspace `virtio-blk` MMIO v2 register window.
pub(super) const VIRTIO_BLK_RW_MMIO_BASE: u64 = 0xD000_2000;
pub(super) const VIRTIO_BLK_RW_END: u64 = VIRTIO_BLK_RW_MMIO_BASE + 0x200;
pub(super) const VOLUME_BASE: u64 = 0xD000_4000;
pub(super) const VOLUME_END: u64 = VOLUME_BASE + 0x200;

pub(crate) const RENDER_BASE: u64 = 0xD000_3000;
pub(super) const RENDER_END: u64 = RENDER_BASE + 0x200;
// Base GPA of the GPU-service micro-VM `virtio-console` control stream (`IRQ 3`).
pub(super) const GPU_CTRL_BASE: u64 = 0xD000_5000;
pub(super) const GPU_CTRL_END: u64 = GPU_CTRL_BASE + 0x200;
// Base GPA of the opt-in VR app-guest `virtio-console` `"CVRB"` VR session bus (`IRQ 3`).
pub(super) const VR_BUS_BASE: u64 = 0xD000_6000;
pub(super) const VR_BUS_END: u64 = VR_BUS_BASE + 0x200;
// Base GPA of the `virtio-balloon` MMIO v2 free-page reporting & reclaim device (`IRQ 3`).
pub(super) const BALLOON_BASE: u64 = 0xD000_7000;
pub(super) const BALLOON_END: u64 = BALLOON_BASE + 0x200;

/// The guest uses a register of one of its disks at `gpa`.
pub fn is_disk(gpa: u64) -> bool {
    [
        VIRTIO_BLK_MMIO_BASE..VIRTIO_BLK_END,
        VIRTIO_BLK_RW_MMIO_BASE..VIRTIO_BLK_RW_END,
        VOLUME_BASE..VOLUME_END,
    ]
    .iter()
    .any(|disk| disk.contains(&gpa))
}

pub(super) const STORAGE_PARTS_END: u64 =
    STORAGE_PART_MMIO_BASE + (MAX_STORAGE_PARTITIONS as u64) * STORAGE_PART_MMIO_STRIDE;

pub(super) const IOAPIC_BASE: u64 = 0xFEC0_0000;
pub(super) const IOAPIC_END: u64 = IOAPIC_BASE + 0x1000;
pub(super) const FCH_PM_BASE: u64 = 0xFED8_0000;
pub(super) const FCH_PM_END: u64 = FCH_PM_BASE + 0x1000;
pub(super) const LAPIC_BASE: u64 = 0xFEE0_0000;
pub(super) const LAPIC_END: u64 = LAPIC_BASE + 0x1000;

pub(super) const VIRTIO_DEV_CONSOLE: u32 = 3;
pub(super) const MAX_CONSOLE_BYTES: usize = 16 * 1024;
