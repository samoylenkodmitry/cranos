//! Hardware Ring-3 (`CPL=3`) `W^X` + `NX` + guard-page user-mode sandbox for untrusted
//! LLM-generated native x86_64 code.
//!
//! Virtual address layout inside `PML4[1].PDPT[0]` (`0x0000_0080_0000_0000`, completely
//! disjoint from the supervisor-only `[0..512 GiB)` identity map and higher-half kernel):
//! - `0x80_0000_0000` (4 KiB):  UNMAPPED guard page
//! - `0x80_0000_1000` (64 KiB): CODE (`P | U`, `W=0`, `NX=0`) — hardware read+execute only (`W^X`)
//!   - `+0x000`: 16-byte Ring-3 exit stub (`int 0x80; ud2; int3...`)
//!   - `+0x010`: assembled user code entry (`SANDBOX_CODE_ENTRY_VA`)
//! - `0x80_0001_1000` (4 KiB):  UNMAPPED guard page
//! - `0x80_0001_2000` (64 KiB): SCRATCH/DATA (`P | W | U | NX`) — passed to user code in `r8`, len in `r9`
//! - `0x80_0002_2000` (4 KiB):  UNMAPPED guard page (stack overflow guard)
//! - `0x80_0002_3000` (32 KiB): USER STACK (`P | W | U | NX`), top at `0x80_0002_B000`
//! - `0x80_0002_B000` (4 KiB):  UNMAPPED guard page (stack underflow guard)
//!
//! Because `PML4[0]` and `PML4[511]` are supervisor-only (`U=0`), Ring-3 code can never read,
//! write, or jump to kernel RAM or MMIO, cannot execute Ring-0 instructions (`cli`/`hlt`/`rdmsr`/
//! `in`/`out`), and is preempted cleanly by the 250 Hz LAPIC timer if it enters an infinite loop.

mod exec;
mod format;
mod layout;
mod paging;
mod selftest;

pub(crate) use exec::exec_with_exchange;
pub use exec::{exec_loaded_elf_ring3, exec_x86_ring3};
pub use format::{clean_asm_source, format_result_json, summary_line, validate_x86_ring3};
pub use layout::{
    DEFAULT_TIMEOUT_MS, SANDBOX_CODE_ENTRY_VA, SANDBOX_CODE_SIZE, SANDBOX_DATA_SIZE,
    SANDBOX_DATA_VA, SANDBOX_EXIT_STUB_VA, SandboxError, SandboxRun, is_ready,
};
pub(crate) use layout::{Invocation, process_ready};
pub use paging::init;
