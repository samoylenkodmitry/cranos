use crate::mem;
use alloc::alloc::{Layout, alloc_zeroed, dealloc};
use alloc::format;
use alloc::string::String;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vtx_ept::{EPT_ADDR_MASK_2M, VTX_PROBE_RAM_BYTES};

pub(in crate::vtx) struct GuestRam2M {
    pub(in crate::vtx) ptr: *mut u8,
    pub(in crate::vtx) layout: Layout,
}

impl GuestRam2M {
    pub(in crate::vtx) fn new() -> Result<Self, String> {
        let layout = Layout::from_size_align(VTX_PROBE_RAM_BYTES, PAGE_2M as usize)
            .map_err(|_| String::from("invalid 2 MiB guest RAM layout"))?;
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(String::from(
                "out of memory allocating 2 MiB VT-x guest RAM",
            ));
        }
        let pa = ptr as u64;
        if !pa.is_multiple_of(PAGE_2M) || (pa & !EPT_ADDR_MASK_2M) != 0 {
            unsafe { dealloc(ptr, layout) };
            return Err(format!(
                "VT-x guest RAM {pa:#x} is not a valid 2 MiB-aligned 52-bit physical address"
            ));
        }
        Ok(Self { ptr, layout })
    }

    pub(in crate::vtx) fn phys_addr(&self) -> u64 {
        self.ptr as u64
    }

    pub(in crate::vtx) fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr, VTX_PROBE_RAM_BYTES) }
    }
}

impl Drop for GuestRam2M {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

pub(in crate::vtx) struct VmArenaGuard {
    pub(in crate::vtx) base_hpa: u64,
    pub(in crate::vtx) size_bytes: usize,
    pub(in crate::vtx) lease: cranos_runtime::frame_pool::ContiguousLease,
}

impl VmArenaGuard {
    pub(in crate::vtx) fn acquire(size_bytes: usize) -> Result<Self, String> {
        let (base_hpa, lease) =
            mem::acquire_vm_arena(size_bytes).map_err(|err| format!("VM arena alloc: {err}"))?;
        Ok(Self {
            base_hpa,
            size_bytes,
            lease,
        })
    }

    pub(in crate::vtx) fn phys_addr(&self) -> u64 {
        self.base_hpa
    }

    pub(in crate::vtx) fn as_slice(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.base_hpa as *const u8, self.size_bytes) }
    }

    pub(in crate::vtx) fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.base_hpa as *mut u8, self.size_bytes) }
    }
}

impl Drop for VmArenaGuard {
    fn drop(&mut self) {
        let _ = mem::release_vm_arena(self.lease);
    }
}

pub(in crate::vtx) enum GuestRamBacking {
    #[expect(
        dead_code,
        reason = "RAII guard retaining 2 MiB probe RAM until VtxVcpu drops"
    )]
    Owned2M(GuestRam2M),
    #[expect(
        dead_code,
        reason = "RAII guard releasing VM arena lease when VtxVcpu drops"
    )]
    Arena(VmArenaGuard),
    ExternalBorrowed,
}
