//! Dynamic 4-level AMD `NPT` (Nested Page Table) page-table allocator and transition engine.
//!
//! Consumes validated [`cranos_runtime::npt_plan::NptDiff`] and [`cranos_runtime::npt_plan::NptSpan`]
//! plans from [`cranos_runtime::npt_plan`] to map guest RAM (2 MiB WB leaves), PCIe passthrough
//! BARs (2 MiB/4 KiB WC/UC/RO leaves with 4 KiB MSI-X trap holes), and future host-visible Venus
//! blobs while guaranteeing:
//! - Guest RAM `[0, ram_end)` is immutable after construction (no BAR or blob diff can clobber it).
//! - Unmaps execute and issue a full fence + TLB flush callback before any replacement mapping. When a
//!   `flush_tlb` callback returns, no processor of the guest uses an entry that left the table, see
//!   [`cranos_runtime::page_change`].
//! - Dynamically allocated PDPT/PD/PT pages live in CranOS's identity-mapped 4 KiB slab and are
//!   reclaimed automatically on [`Drop`] once `VMRUN` has exited.

mod bitmap;
mod construct;
mod cow;
mod demand;
mod diff;
mod pages;
mod query;
mod walk;

pub use bitmap::DemandRamBitmap;
pub use construct::{NptShootdown, NptTable};
pub use pages::copy_run_nt_unfenced;
pub(crate) use pages::{
    CopyRun, copy_page_2m, copy_page_2m_unfenced, nt_store_fence, zero_page_2m,
};
