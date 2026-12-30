// Standalone Ring-3 trusted shader compiler host (`cranos-nak-compile.elf`).
//
// Runs the pinned Mesa 26.0.1 NAK compiler as an isolated `HeadlessProcess` (`INT 0x81`,
// strict `W^X` + `NX`, private PML4 page tables, LAPIC preemption timeout, bounded
// in-memory `Workspace`, zero host filesystem/network/device/child-spawn capabilities)
// behind the unchanged `/gpu/compile_wgsl` and `/gpu/compile_spirv` endpoints with zero
// Linux guest boots.

#![forbid(unsafe_code)]

mod cache;
#[cfg(feature = "wgpu-custom")]
mod compile;
mod runner;
mod selftest;

#[cfg(feature = "wgpu-custom")]
pub use cache::is_installed;
pub use cache::status_json;
#[cfg(feature = "wgpu-custom")]
pub use compile::compile_spirv_ring3;
pub use selftest::run_fault_recovery_selftest_json;
