//! Bare-metal Intel VT-d (`DMAR`) discovery, SLPT 4 KiB per-driver root/context/page-table
//! programming, cache coherency (`CLFLUSH`), and `IommuHardware` implementation.

mod discovery;
mod hardware;
mod registers;
mod tables;

pub use discovery::probe_dmar;
pub(super) use discovery::{
    check_dmar_present, check_vtd_any_isolatable, resolve_vtd_unit_for_target,
};
pub(super) use registers::BareMetalVtd;
pub(super) use tables::{VtdTables, get_or_alloc_vtd_tables};
