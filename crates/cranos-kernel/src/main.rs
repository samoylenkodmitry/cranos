#![no_main]

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(boot_info_ptr: u64) -> ! {
    cranos_kernel::boot(boot_info_ptr, None)
}
