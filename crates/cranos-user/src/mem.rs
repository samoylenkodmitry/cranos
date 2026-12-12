use linked_list_allocator::LockedHeap;

#[global_allocator]
pub static ALLOCATOR: LockedHeap = LockedHeap::empty();

pub unsafe fn init() {
    const SIZE: usize = 16 << 20;
    static mut MEMORY: [u8; SIZE] = [0; SIZE];
    // The ELF loader gives each activation its own zeroed writable pages.
    unsafe { ALLOCATOR.lock().init((&raw mut MEMORY).cast(), SIZE) }
}
