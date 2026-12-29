use alloc::string::String;
use core::arch::asm;
use core::cell::Cell;

use cranos_runtime::kernel_wregs_gsp_nvbg_vrb_hotpath::{TlsCheckView, write_tls_check_json_into};

use crate::core_tls;
use crate::idt;
use crate::pal;

const TDATA_INIT_MAGIC: u64 = 0xCAFE_BABE_1234_5678;
pub(super) const BSP_TLS_DEFAULT_TAG: u64 = 0xB5B5_1234_5678_9ABC;

thread_local! {
    static TLS_INIT_SENTINEL: Cell<u64> = const { Cell::new(TDATA_INIT_MAGIC) };
    static TLS_ZERO_SENTINEL: Cell<u64> = const { Cell::new(0) };
    static TLS_SCRATCH: Cell<u64> = const { Cell::new(BSP_TLS_DEFAULT_TAG) };
}

pub(crate) fn set_bsp_tls_sentinel(val: u64) -> u64 {
    TLS_SCRATCH.with(|c| {
        c.set(val);
        c.get()
    })
}

pub(crate) fn read_bsp_tls_sentinel() -> u64 {
    TLS_SCRATCH.with(Cell::get)
}

pub(super) fn check_worker_tls(tcb_offset: usize) -> (u64, u64, bool) {
    let fs_base = core_tls::current_fs_base();
    let self_ptr = if fs_base != 0 {
        unsafe { (fs_base as *const u64).read() }
    } else {
        0
    };
    let init_val = TLS_INIT_SENTINEL.with(Cell::get);
    let zero_val = TLS_ZERO_SENTINEL.with(Cell::get);
    let scratch_addr = TLS_SCRATCH.with(|c| c as *const Cell<u64> as u64);
    let ok = fs_base != 0
        && self_ptr == fs_base
        && init_val == TDATA_INIT_MAGIC
        && zero_val == 0
        && scratch_addr < fs_base
        && fs_base - scratch_addr <= tcb_offset as u64;
    (fs_base, scratch_addr, ok)
}

extern "sysv64" fn trigger_ud2(_a0: u64, _a1: u64, _a2: u64, _a3: u64) -> u64 {
    unsafe { asm!("ud2", options(noreturn)) }
}

pub(super) fn check_fault_tls_preservation() -> bool {
    let bsp_fs_before = core_tls::current_fs_base();
    set_bsp_tls_sentinel(0x7269_6E67_305F_746C);
    let fault_res = unsafe { idt::try_call_u64(trigger_ud2, 0, 0, 0, 0) };
    let ud2_ok = fault_res.is_err()
        && core_tls::current_fs_base() == bsp_fs_before
        && read_bsp_tls_sentinel() == 0x7269_6E67_305F_746C;
    let iretq_gp_res = unsafe {
        idt::try_call_ring3(
            0x0000_8000_0000_0000,
            0x0000_7fff_0000_0000,
            0,
            0,
            0,
            0,
            0,
            0,
            50,
        )
    };
    let iretq_gp_ok = matches!(iretq_gp_res, Err(f) if f.vector == 13)
        && core_tls::current_fs_base() == bsp_fs_before
        && read_bsp_tls_sentinel() == 0x7269_6E67_305F_746C;
    set_bsp_tls_sentinel(BSP_TLS_DEFAULT_TAG);
    ud2_ok && iretq_gp_ok
}

/// Returns current BSP `%fs:` base and live TLS sentinel state (callable before/after Ring-3 apps).
pub fn tls_check_json() -> String {
    let fs_base = core_tls::current_fs_base();
    let self_ptr = if fs_base != 0 {
        unsafe { (fs_base as *const u64).read() }
    } else {
        0
    };
    let init_val = TLS_INIT_SENTINEL.with(Cell::get);
    let zero_val = TLS_ZERO_SENTINEL.with(Cell::get);
    let scratch_val = TLS_SCRATCH.with(Cell::get);
    let scratch_addr = TLS_SCRATCH.with(|c| c as *const Cell<u64> as u64);
    let layout = core_tls::layout();
    let ok = fs_base != 0
        && (fs_base & ((layout.align as u64) - 1)) == 0
        && self_ptr == fs_base
        && init_val == TDATA_INIT_MAGIC
        && zero_val == 0
        && scratch_addr < fs_base
        && fs_base - scratch_addr <= layout.tcb_offset as u64;
    let view = TlsCheckView {
        ok,
        fs_base,
        self_ptr,
        scratch_addr,
        scratch_val,
        tdata_ok: init_val == TDATA_INIT_MAGIC,
        tbss_ok: zero_val == 0,
        pt_tls_filesz: layout.filesz,
        pt_tls_memsz: layout.memsz,
        pt_tls_align: layout.align,
        tcb_offset: layout.tcb_offset,
        active_futex_waiters: pal::futex_active_waiters(),
    };
    let mut out = String::with_capacity(288);
    write_tls_check_json_into(&mut out, &view);
    out
}
