//! Bare-metal AMD-Vi (`IVRS`) IOMMU discovery, DMA ring allocation, v1 4-level I/O page-table
//! programming (2 MiB guest GPU & 4 KiB per-driver), and `IommuHardware` implementation.

mod hardware;
mod iopt;
mod ivrs;
mod rings;

pub(super) use hardware::{BareMetalIommu, IoptMapping};
pub use ivrs::probe_ivrs;
pub(super) use ivrs::probe_ivrs_validated;
pub(super) use rings::{IommuRings, get_or_alloc_rings};
