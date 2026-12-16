//! Rust entry point for a standalone hosted process. Reuse the same PAL and
//! syscall wrappers as the built-in worker without linking the desktop stack.
#![cfg(target_os = "zkvm")]

#[path = "../../cranos-user/src/mem.rs"]
mod mem;
#[path = "../../cranos-user/src/pal.rs"]
mod pal;
#[path = "../../cranos-user/src/worker_abi.rs"]
pub mod sys;

/// # Safety
/// The worker entry point must call this once before using the allocator.
pub unsafe fn run(version: u64, main: fn() -> i32) -> ! {
    if version != sys::WORKER_ABI_VERSION {
        sys::exit(2);
    }
    unsafe { mem::init() };
    pal::enable_headless();
    sys::exit(main())
}
