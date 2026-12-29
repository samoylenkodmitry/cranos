use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::kernel_session_docs_hotpath as rt_sandbox;

use crate::idt::FaultInfo;

pub(super) const PAGE_SIZE: usize = 4096;
pub(super) const PTE_PRESENT: u64 = 1 << 0;
pub(super) const PTE_WRITABLE: u64 = 1 << 1;
pub(super) const PTE_USER: u64 = 1 << 2;
pub(super) const PTE_NX: u64 = 1 << 63;

pub(super) const SANDBOX_BASE_VA: u64 = 0x0000_0080_0000_0000; // PML4[1]
pub const SANDBOX_EXIT_STUB_VA: u64 = SANDBOX_BASE_VA + 0x1000;
pub const SANDBOX_CODE_ENTRY_VA: u64 = SANDBOX_EXIT_STUB_VA + 0x10;
pub(super) const SANDBOX_CODE_PAGES: usize = 16; // 64 KiB
pub const SANDBOX_CODE_SIZE: usize = SANDBOX_CODE_PAGES * PAGE_SIZE;

pub const SANDBOX_DATA_VA: u64 = SANDBOX_BASE_VA + 0x12000;
pub(super) const SANDBOX_DATA_PAGES: usize = 16; // 64 KiB
pub const SANDBOX_DATA_SIZE: usize = SANDBOX_DATA_PAGES * PAGE_SIZE;

pub(super) const SANDBOX_STACK_PAGES: usize = 8; // 32 KiB
pub(super) const SANDBOX_STACK_SIZE: usize = SANDBOX_STACK_PAGES * PAGE_SIZE;
pub(super) const SANDBOX_STACK_TOP_VA: u64 = SANDBOX_BASE_VA + 0x2B000;

const _: () = {
    assert!(SANDBOX_BASE_VA == rt_sandbox::SANDBOX_BASE_VA);
    assert!(SANDBOX_EXIT_STUB_VA == rt_sandbox::SANDBOX_EXIT_STUB_VA);
    assert!(SANDBOX_CODE_SIZE == rt_sandbox::SANDBOX_CODE_SIZE);
    assert!(SANDBOX_DATA_VA == rt_sandbox::SANDBOX_DATA_VA);
    assert!(SANDBOX_DATA_SIZE == rt_sandbox::SANDBOX_DATA_SIZE);
    assert!(SANDBOX_STACK_SIZE == rt_sandbox::SANDBOX_STACK_SIZE);
    assert!(SANDBOX_STACK_TOP_VA == rt_sandbox::SANDBOX_STACK_TOP_VA);
};

pub const DEFAULT_TIMEOUT_MS: u64 = 100;
pub(super) const MAX_TIMEOUT_MS: u64 = 2000;

pub(super) static SANDBOX_READY: AtomicBool = AtomicBool::new(false);
pub(super) static SANDBOX_NX_ENABLED: AtomicBool = AtomicBool::new(false);
pub(super) static CODE_PHYS: AtomicU64 = AtomicU64::new(0);
pub(super) static DATA_PHYS: AtomicU64 = AtomicU64::new(0);
pub(super) static STACK_PHYS: AtomicU64 = AtomicU64::new(0);
pub(super) static SANDBOX_RUNS: AtomicU64 = AtomicU64::new(0);
pub(super) static SANDBOX_FAULTS: AtomicU64 = AtomicU64::new(0);

// The bootstrap runner has one mapped code region and one stack. Acquire
// ownership before touching either, including preparation on the host side.
static IN_USE: AtomicBool = AtomicBool::new(false);

pub fn is_ready() -> bool {
    SANDBOX_READY.load(Ordering::Acquire)
}

pub(crate) fn process_ready() -> bool {
    is_ready() && SANDBOX_NX_ENABLED.load(Ordering::Acquire)
}

pub(crate) struct Invocation;

impl Invocation {
    pub(crate) fn acquire() -> Result<Self, SandboxError> {
        if !is_ready() {
            return Err(SandboxError::NotReady("Ring-3 sandbox not initialized"));
        }
        IN_USE
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .map_err(|_| SandboxError::NotReady("Ring-3 runner busy"))?;
        Ok(Self)
    }

    pub(super) fn regions(&self) -> [(u64, usize); 3] {
        [
            (CODE_PHYS.load(Ordering::Acquire), SANDBOX_CODE_SIZE),
            (DATA_PHYS.load(Ordering::Acquire), SANDBOX_DATA_SIZE),
            (STACK_PHYS.load(Ordering::Acquire), SANDBOX_STACK_SIZE),
        ]
    }
}

impl Drop for Invocation {
    fn drop(&mut self) {
        // The CPU has returned from user mode even on a fault or timeout.
        // No later caller can acquire these pages until after the release.
        for (base, len) in self.regions() {
            unsafe {
                core::ptr::write_bytes(base as *mut u8, 0, len);
            }
        }
        IN_USE.store(false, Ordering::Release);
    }
}

#[derive(Clone, Debug)]
pub struct SandboxRun {
    pub rax: u64,
    pub elapsed_ns: u64,
    pub code_bytes: usize,
    pub code_va: u64,
    pub scratch_va: u64,
    pub scratch_nonzero_qwords: Vec<(usize, u64)>,
}

#[derive(Clone, Debug)]
pub struct SandboxFault {
    pub fault: FaultInfo,
    pub elapsed_ns: u64,
    pub code_bytes: usize,
    pub code_offset: Option<usize>,
    pub faulting_bytes_hex: String,
    pub pf_reason: String,
    pub patch_hint: String,
}

#[derive(Clone, Debug)]
pub enum SandboxError {
    NotReady(&'static str),
    Assemble(String),
    Fault(Box<SandboxFault>),
}
