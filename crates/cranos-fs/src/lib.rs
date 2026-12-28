//! Safe, `#![no_std]` (`alloc`) filesystem and offline archive drivers for CranOS.
//!
//! Extracted from `crates/cranos-kernel` behind narrow block-device I/O traits
//! ([`block::BlockReader`] and [`block::AsyncBlockIo`]) so FAT32, ext4, exFAT,
//! ISO 9660, NTFS, and OpenZIM drivers compile and run host integration tests
//! independently of bare-metal NVMe/AHCI/xHCI singletons.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod block;
pub mod exfat;
pub mod ext4;
pub mod fat32;
pub mod iso9660;
pub mod ntfs;
pub mod zim;
