#![no_main]

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(boot_info_ptr: u64, tag: u64, loader: u64, exit: u64) -> ! {
    cranos_kernel::boot_desktop(boot_info_ptr, tag, loader, exit)
}
