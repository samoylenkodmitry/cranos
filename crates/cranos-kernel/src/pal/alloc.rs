use core::alloc::GlobalAlloc;

use cranos_runtime::kernel_naga_net_input_pal_hotpath::{PalAllocPlan, plan_pal_alloc};

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_malloc(size: usize, align: usize) -> *mut u8 {
    match plan_pal_alloc(size, align) {
        PalAllocPlan::ZeroSize(a) => a as *mut u8,
        PalAllocPlan::Valid(layout) => unsafe { crate::mem::ALLOCATOR.alloc(layout) },
        PalAllocPlan::Invalid => core::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_alloc(size: usize, align: usize) -> *mut u8 {
    unsafe { sys_malloc(size, align) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_alloc_zeroed(size: usize, align: usize) -> *mut u8 {
    match plan_pal_alloc(size, align) {
        PalAllocPlan::ZeroSize(a) => a as *mut u8,
        PalAllocPlan::Valid(layout) => unsafe { crate::mem::ALLOCATOR.alloc_zeroed(layout) },
        PalAllocPlan::Invalid => core::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_realloc(
    ptr: *mut u8,
    size: usize,
    align: usize,
    new_size: usize,
) -> *mut u8 {
    if new_size == 0 {
        if !ptr.is_null() && size > 0 {
            unsafe { sys_free(ptr, size, align) };
        }
        return align.max(1) as *mut u8;
    }
    if ptr.is_null() || size == 0 {
        return unsafe { sys_malloc(new_size, align) };
    }
    match plan_pal_alloc(size, align) {
        PalAllocPlan::Valid(old_layout) => unsafe {
            crate::mem::ALLOCATOR.realloc(ptr, old_layout, new_size)
        },
        PalAllocPlan::ZeroSize(_) | PalAllocPlan::Invalid => core::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_free(ptr: *mut u8, size: usize, align: usize) {
    if ptr.is_null() {
        return;
    }
    if let PalAllocPlan::Valid(layout) = plan_pal_alloc(size, align) {
        unsafe { crate::mem::ALLOCATOR.dealloc(ptr, layout) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_dealloc(ptr: *mut u8, size: usize, align: usize) {
    unsafe { sys_free(ptr, size, align) };
}
