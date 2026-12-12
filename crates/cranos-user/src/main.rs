#![no_main]

mod mem;
mod pal;
mod shell;

// This root also runs in the desktop build of Cranpose. It has no kernel
// bindings. The shell owns the platform contract.
fn content() {
    desktop_app::app::composition_local_example()
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
unsafe extern "C" fn _start(
    version: u64,
    now: u64,
    event: u64,
    first: u64,
    pixels: *mut u8,
    capacity: usize,
) -> u64 {
    unsafe { shell::frame(version, now, event, first, pixels, capacity, content) }
}
