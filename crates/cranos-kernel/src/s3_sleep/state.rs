use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU64};

use cranos_runtime::acpi_sleep::{S3_WAKE_STATE_OFFSET, S3_WAKE_WOKE_FLAG_OFFSET};

use crate::sync::SpinMutex;

pub(super) static PML4_PHYS: AtomicU64 = AtomicU64::new(0);
pub(super) static RSDP_PHYS: AtomicU64 = AtomicU64::new(0);
pub(super) static S3_SUPPORTED: AtomicBool = AtomicBool::new(false);
pub(super) static SLEEP_IN_PROGRESS: AtomicBool = AtomicBool::new(false);
pub(super) static NEEDS_RESUME_REPAINT: AtomicBool = AtomicBool::new(false);

pub(super) struct SleepMetrics {
    pub(super) sleep_count: u64,
    pub(super) last_woke_via_trampoline: bool,
    pub(super) last_resume_ms: Option<u64>,
    pub(super) last_quiesce_ms: Option<u64>,
    pub(super) last_result: String,
}

impl SleepMetrics {
    const fn new() -> Self {
        Self {
            sleep_count: 0,
            last_woke_via_trampoline: false,
            last_resume_ms: None,
            last_quiesce_ms: None,
            last_result: String::new(),
        }
    }
}

pub(super) static METRICS: SpinMutex<SleepMetrics> = SpinMutex::new(SleepMetrics::new());

#[repr(C)]
#[allow(dead_code)]
pub(super) struct S3WakeState {
    pub(super) cr3: u64,            // +0x00
    pub(super) cr0: u64,            // +0x08
    pub(super) cr4: u64,            // +0x10
    pub(super) efer: u64,           // +0x18
    pub(super) resume_rip: u64,     // +0x20
    pub(super) rsp: u64,            // +0x28
    pub(super) rbp: u64,            // +0x30
    pub(super) rbx: u64,            // +0x38
    pub(super) r12: u64,            // +0x40
    pub(super) r13: u64,            // +0x48
    pub(super) r14: u64,            // +0x50
    pub(super) r15: u64,            // +0x58
    pub(super) rflags: u64,         // +0x60
    pub(super) fs_base: u64,        // +0x68
    pub(super) gs_base: u64,        // +0x70
    pub(super) kernel_gs_base: u64, // +0x78
    pub(super) pat: u64,            // +0x80
    pub(super) xcr0: u64,           // +0x88
    pub(super) gdtr: [u8; 10],      // +0x90 (limit: u16, base: u64)
    pub(super) _pad0: [u8; 6],      // +0x9A
    pub(super) idtr: [u8; 10],      // +0xA0 (limit: u16, base: u64)
    pub(super) _pad1: [u8; 6],      // +0xAA
    pub(super) mxcsr: u32,          // +0xB0
    pub(super) fcw: u16,            // +0xB4
    pub(super) cs: u16,             // +0xB6
    pub(super) ds: u16,             // +0xB8
    pub(super) _pad2: u16,          // +0xBA
    pub(super) woke_flag: u32,      // +0xBC (set to 1 by real-mode trampoline)
    pub(super) magic: u64,          // +0xC0
}

const _: () = {
    assert!(core::mem::offset_of!(S3WakeState, cr3) == 0x00);
    assert!(core::mem::offset_of!(S3WakeState, cr0) == 0x08);
    assert!(core::mem::offset_of!(S3WakeState, cr4) == 0x10);
    assert!(core::mem::offset_of!(S3WakeState, efer) == 0x18);
    assert!(core::mem::offset_of!(S3WakeState, resume_rip) == 0x20);
    assert!(core::mem::offset_of!(S3WakeState, rsp) == 0x28);
    assert!(core::mem::offset_of!(S3WakeState, rbp) == 0x30);
    assert!(core::mem::offset_of!(S3WakeState, rbx) == 0x38);
    assert!(core::mem::offset_of!(S3WakeState, r12) == 0x40);
    assert!(core::mem::offset_of!(S3WakeState, r13) == 0x48);
    assert!(core::mem::offset_of!(S3WakeState, r14) == 0x50);
    assert!(core::mem::offset_of!(S3WakeState, r15) == 0x58);
    assert!(core::mem::offset_of!(S3WakeState, rflags) == 0x60);
    assert!(core::mem::offset_of!(S3WakeState, fs_base) == 0x68);
    assert!(core::mem::offset_of!(S3WakeState, gs_base) == 0x70);
    assert!(core::mem::offset_of!(S3WakeState, kernel_gs_base) == 0x78);
    assert!(core::mem::offset_of!(S3WakeState, pat) == 0x80);
    assert!(core::mem::offset_of!(S3WakeState, xcr0) == 0x88);
    assert!(core::mem::offset_of!(S3WakeState, gdtr) == 0x90);
    assert!(core::mem::offset_of!(S3WakeState, idtr) == 0xA0);
    assert!(core::mem::offset_of!(S3WakeState, mxcsr) == 0xB0);
    assert!(core::mem::offset_of!(S3WakeState, fcw) == 0xB4);
    assert!(core::mem::offset_of!(S3WakeState, cs) == 0xB6);
    assert!(core::mem::offset_of!(S3WakeState, ds) == 0xB8);
    assert!(core::mem::offset_of!(S3WakeState, woke_flag) == 0xBC);
    assert!(core::mem::offset_of!(S3WakeState, magic) == 0xC0);
    assert!(S3_WAKE_STATE_OFFSET + 0xBC == S3_WAKE_WOKE_FLAG_OFFSET);
};

#[repr(C)]
#[allow(dead_code)]
pub(super) struct S3SleepIo {
    pub(super) status_a: u16,  // +0x00
    pub(super) status_b: u16,  // +0x02
    pub(super) pm1a_port: u16, // +0x04
    pub(super) pm1a_prep: u16, // +0x06
    pub(super) pm1a_trig: u16, // +0x08
    pub(super) pm1b_port: u16, // +0x0A
    pub(super) pm1b_prep: u16, // +0x0C
    pub(super) pm1b_trig: u16, // +0x0E
}

const _: () = {
    assert!(core::mem::offset_of!(S3SleepIo, status_a) == 0x00);
    assert!(core::mem::offset_of!(S3SleepIo, status_b) == 0x02);
    assert!(core::mem::offset_of!(S3SleepIo, pm1a_port) == 0x04);
    assert!(core::mem::offset_of!(S3SleepIo, pm1a_prep) == 0x06);
    assert!(core::mem::offset_of!(S3SleepIo, pm1a_trig) == 0x08);
    assert!(core::mem::offset_of!(S3SleepIo, pm1b_port) == 0x0A);
    assert!(core::mem::offset_of!(S3SleepIo, pm1b_prep) == 0x0C);
    assert!(core::mem::offset_of!(S3SleepIo, pm1b_trig) == 0x0E);
};
