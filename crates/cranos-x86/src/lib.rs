//! Pure, hardware-independent x86-64 architectural descriptors, ACPI table parsers,
//! AMD-Vi / Intel VT-d IOMMU codecs, PCI configuration-space helpers, and CPUID/MSR decoders.
//!
//! All MMIO accesses, port I/O, inline assembly, physical-memory DMA rings, and global kernel
//! singletons stay inside `crates/cranos-kernel`; this crate is `#![no_std]` (`alloc`),
//! `#![forbid(unsafe_code)]`, and host-testable.

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

pub mod acpi;
pub mod descriptors;
pub mod idt;
pub mod iommu;
pub mod pci;
pub mod regs;
