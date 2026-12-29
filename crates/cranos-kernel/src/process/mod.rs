//! Private page tables for one native program. The CPU activates these
//! mappings only for one bounded entry. All allocations belong to the run.

mod dispatch;
mod pages;
mod runner;
mod space;
mod user_io;

pub(crate) use pages::{NX, PAGE, PagePool, WRITE, current_root};
pub use pages::{allocated, core_service_allocated, page_alloc_count};
pub use runner::{Process, Stats};
pub(crate) use space::Space;
