// Exercise the kernel's handoff with a fake driver. An attached job would
// block the desktop on drop. Each thread records its own cleanup actions.
use std::cell::Cell;

#[path = "../../../cranos-kernel/src/llm_session/failed_upload.rs"]
mod failed_upload;
use failed_upload::retire_failed_upload;

#[derive(Clone, Copy, PartialEq)]
enum Driver {
    Native,
    Shared,
    Lost,
}

thread_local! {
    static DRIVER: Cell<Driver> = const { Cell::new(Driver::Native) };
    static SYNC_DROPS: Cell<u32> = const { Cell::new(0) };
    static ARENA_CLOSE: Cell<bool> = const { Cell::new(false) };
}

struct GpuUploadJob {
    detached: bool,
}

impl GpuUploadJob {
    fn detach_for_async_reclaim(&mut self) {
        self.detached = true;
    }
}

impl Drop for GpuUploadJob {
    fn drop(&mut self) {
        if !self.detached {
            SYNC_DROPS.set(SYNC_DROPS.get() + 1);
        }
    }
}

pub(super) mod nvgpu_exec {
    use super::{DRIVER, Driver};

    pub fn is_shared_compute_ready() -> bool {
        DRIVER.get() == Driver::Shared
    }

    pub fn is_shared_compute_lost() -> bool {
        DRIVER.get() == Driver::Lost
    }

    pub fn begin_teardown_shared() -> Option<u32> {
        assert!(DRIVER.get() != Driver::Native);
        Some(17)
    }
}

pub(super) mod mem {
    pub fn adopt_pending_leave_job(leave: u32) {
        assert_eq!(leave, 17);
        assert!(!super::ARENA_CLOSE.replace(true));
    }
}

enum BgGpuReupload {
    LeavingLostCard(u32),
}

#[derive(Default)]
struct LlmSession {
    shared_gpu_faulted: bool,
    bg_gpu_reupload: Option<BgGpuReupload>,
}

#[test]
fn live_cpu_fallback_keeps_the_arena() {
    for driver in [Driver::Shared, Driver::Lost] {
        DRIVER.set(driver);
        let mut session = LlmSession::default();
        retire_failed_upload(GpuUploadJob { detached: false }, Some(&mut session));
        assert_eq!(SYNC_DROPS.get(), 0);
        assert!(!ARENA_CLOSE.get());
        assert!(session.shared_gpu_faulted);
        assert!(matches!(
            session.bg_gpu_reupload,
            Some(BgGpuReupload::LeavingLostCard(17))
        ));
    }
}

#[test]
fn rejected_fallback_transfers_the_close_to_the_arena() {
    DRIVER.set(Driver::Lost);
    retire_failed_upload(GpuUploadJob { detached: false }, None);
    assert!(ARENA_CLOSE.get());
    assert_eq!(SYNC_DROPS.get(), 0);
}

#[test]
fn native_upload_still_rewinds_vram() {
    DRIVER.set(Driver::Native);
    retire_failed_upload(GpuUploadJob { detached: false }, None);
    assert!(!ARENA_CLOSE.get());
    assert_eq!(SYNC_DROPS.get(), 1);
}
