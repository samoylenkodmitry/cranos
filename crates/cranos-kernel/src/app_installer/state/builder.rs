use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use cranos_runtime::installer::{InstallStage, pack_progress, parse_builder_progress_line};

pub(in crate::app_installer) static BUILDER_JOB: AtomicU64 = AtomicU64::new(0);
pub(in crate::app_installer) static BUILDER_SESSION: AtomicU64 = AtomicU64::new(0);
pub(in crate::app_installer) static BUILDER_PROGRESS: AtomicU32 = AtomicU32::new(0);
pub(in crate::app_installer) static BUILDER_ABORTED_JOB: AtomicU64 = AtomicU64::new(0);

/// The builder guest holds this value while it runs.
pub struct BuilderRun {
    job_id: u64,
    exited_naturally: bool,
}

impl BuilderRun {
    pub(in crate::app_installer) fn new(job_id: u64) -> Self {
        BUILDER_ABORTED_JOB.store(0, Ordering::Release);
        BUILDER_PROGRESS.store(pack_progress(InstallStage::Starting, 0), Ordering::Release);
        BUILDER_SESSION.store(0, Ordering::Release);
        BUILDER_JOB.store(job_id, Ordering::Release);
        Self {
            job_id,
            exited_naturally: false,
        }
    }

    /// Binds the builder guest's allocated session ID so Cancel and COM1 progress target only this guest.
    pub fn attach_session(&self, session_id: u64) {
        if BUILDER_JOB.load(Ordering::Acquire) == self.job_id {
            BUILDER_SESSION.store(session_id, Ordering::Release);
        }
    }

    /// Records that the builder guest exited on its own rather than being cancelled/dropped early.
    pub fn mark_exited(&mut self) {
        self.exited_naturally = true;
    }
}

impl Drop for BuilderRun {
    fn drop(&mut self) {
        if !self.exited_naturally {
            BUILDER_ABORTED_JOB.store(self.job_id, Ordering::Release);
        }
        let _ = BUILDER_JOB.compare_exchange(self.job_id, 0, Ordering::AcqRel, Ordering::Acquire);
        BUILDER_SESSION.store(0, Ordering::Release);
    }
}

/// Returns the active builder `job_id` when `session_id` belongs to the package builder guest.
pub fn builder_job_for_session(session_id: u64) -> u64 {
    if session_id == 0 {
        return 0;
    }
    let job = BUILDER_JOB.load(Ordering::Acquire);
    if job != 0 && BUILDER_SESSION.load(Ordering::Acquire) == session_id {
        job
    } else {
        0
    }
}

/// Lock-free, allocation-free COM1 progress hook called on newlines from the builder guest only.
pub fn observe_builder_serial_line(job_id: u64, line: &[u8]) {
    if job_id == 0 || BUILDER_JOB.load(Ordering::Acquire) != job_id {
        return;
    }
    if let Some((stage, count)) = parse_builder_progress_line(line) {
        BUILDER_PROGRESS.store(pack_progress(stage, count), Ordering::Release);
    }
}
