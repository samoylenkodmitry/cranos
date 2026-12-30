//! Bare-metal Platform Abstraction Layer (PAL) hooks for Rust `std` (`hermit-abi-0.5.3`),
//! `cranos-web-time`, and `getrandom` without any host libc or Linux runtime.
//!
//! Every exported `sys_*` symbol matches the exact C ABI in rustup's vendored
//! `hermit-abi-0.5.3/src/lib.rs` and avoids allocator or logging recursion.

mod alloc;
mod entropy;
mod futex;
mod io;
mod runtime;

pub(crate) use entropy::{event_time, fill_random, random, seed_random, try_rdrand_u64};
pub(crate) use futex::{futex_active_waiters, futex_waiting_on, sys_futex_wait, sys_futex_wake};
#[cfg(target_os = "hermit")]
pub(crate) use runtime::enter_std_runtime;
