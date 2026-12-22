//! Per-core x86-64 System V Variant II `%fs:` Thread-Local Storage (`local-exec`).
//!
//! Each CPU core owns a disjoint Thread Control Block (TCB) initialized from the
//! kernel ELF's `.tdata` / `.tbss` template:
//!
//! ```text
//!   [ copied .tdata ][ zeroed .tbss ][ padding ][ self_ptr @ %fs:0 ]
//!   ^                                           ^
//!   base (aligned to >= p_align)                tp = base + align_up(memsz, align)
//! ```
//!
//! `IA32_FS_BASE` (`0xC000_0100`) is loaded with `tp` immediately after `gdt::init()`
//! on BSP and `gdt::load_ap()` on every AP (because reloading `fs = 0` zeroes
//! `IA32_FS_BASE`).

use core::arch::asm;
use core::sync::atomic::{AtomicU64, Ordering};

const MSR_FS_BASE: u32 = 0xC000_0100;
const BSP_TLS_BUF_BYTES: usize = 64 * 1024;
const TCB_HEADER_BYTES: usize = 16;

static BSP_FS_BASE: AtomicU64 = AtomicU64::new(0);

#[repr(C)]
struct LinkerTlsMeta {
    tdata_vaddr: usize,
    filesz: usize,
    memsz: usize,
    align: usize,
}

unsafe extern "C" {
    static __cranos_tls_meta: LinkerTlsMeta;
}

#[repr(C, align(4096))]
struct BspTlsBacking([u8; BSP_TLS_BUF_BYTES]);

static mut BSP_TLS_BACKING: BspTlsBacking = BspTlsBacking([0; BSP_TLS_BUF_BYTES]);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TlsLayout {
    pub tdata_vaddr: usize,
    pub filesz: usize,
    pub memsz: usize,
    pub align: usize,
    pub tcb_offset: usize,
    pub total_bytes: usize,
}

#[inline]
const fn align_up(value: usize, align: usize) -> usize {
    (value + align - 1) & !(align - 1)
}

/// Returns the linked `PT_TLS` layout populated by `linker.ld`.
pub fn layout() -> TlsLayout {
    let meta = unsafe { &*(&raw const __cranos_tls_meta) };
    let align = meta.align.max(64).next_power_of_two();
    let memsz = meta.memsz.max(meta.filesz);
    let tcb_offset = align_up(memsz, align);
    let total_bytes = tcb_offset + TCB_HEADER_BYTES;
    TlsLayout {
        tdata_vaddr: meta.tdata_vaddr,
        filesz: meta.filesz,
        memsz,
        align,
        tcb_offset,
        total_bytes,
    }
}

/// Writes `IA32_FS_BASE` (`0xC000_0100`) on the calling CPU core.
#[inline]
pub unsafe fn load_fs_base(tp: u64) {
    let lo = tp as u32;
    let hi = (tp >> 32) as u32;
    unsafe {
        asm!(
            "wrmsr",
            in("ecx") MSR_FS_BASE,
            in("eax") lo,
            in("edx") hi,
            options(nostack, preserves_flags),
        );
    }
}

/// Reads `IA32_FS_BASE` (`0xC000_0100`) on the calling CPU core.
#[inline]
pub fn current_fs_base() -> u64 {
    let lo: u32;
    let hi: u32;
    unsafe {
        asm!(
            "rdmsr",
            in("ecx") MSR_FS_BASE,
            out("eax") lo,
            out("edx") hi,
            options(nostack, preserves_flags),
        );
    }
    ((hi as u64) << 32) | (lo as u64)
}

unsafe fn populate_tcb(base: *mut u8, layout: TlsLayout) -> u64 {
    unsafe {
        core::ptr::write_bytes(base, 0, layout.total_bytes);
        if layout.filesz > 0 && layout.tdata_vaddr != 0 {
            core::ptr::copy_nonoverlapping(
                layout.tdata_vaddr as *const u8,
                base,
                layout.filesz,
            );
        }
        let tp = base.add(layout.tcb_offset) as u64;
        (tp as *mut u64).write(tp);
        tp
    }
}

/// Initializes the BSP's static `%fs:` TCB and loads `IA32_FS_BASE`.
/// Must be called immediately after `gdt::init()` before any `std` / TLS code runs.
pub fn init_bsp() -> u64 {
    let l = layout();
    if l.total_bytes > BSP_TLS_BUF_BYTES || l.align > 4096 {
        // Cannot print or panic safely before TLS exists; halt deterministically.
        loop {
            unsafe { asm!("cli; hlt", options(nomem, nostack)) };
        }
    }
    unsafe {
        let base = (&raw mut BSP_TLS_BACKING.0).cast::<u8>();
        let tp = populate_tcb(base, l);
        BSP_FS_BASE.store(tp, Ordering::Release);
        load_fs_base(tp);
        tp
    }
}

/// Returns `true` when executing on the BSP with its kernel `%fs:` TCB active.
pub fn is_bsp() -> bool {
    let bsp = BSP_FS_BASE.load(Ordering::Acquire);
    bsp != 0 && current_fs_base() == bsp
}

/// Allocates and initializes a unique `%fs:` TCB for one AP (including SMT siblings).
pub fn alloc_ap_tcb() -> Option<u64> {
    let l = layout();
    let alloc_align = l.align.max(4096);
    let alloc_size = align_up(l.total_bytes, 4096);
    let phys = crate::mem::alloc_dma_zeroed(alloc_size, alloc_align)?;
    Some(unsafe { populate_tcb(phys as *mut u8, l) })
}
