use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use cranos_runtime::model_load::ContiguousWatermark;

use crate::cpu;
use crate::nvme::Piece;
use crate::spare_work::{self, Work};
use crate::sync::SpinMutex;

pub(super) const MAX_INFLIGHT_COPIES: usize = 32;
pub(super) const FALLBACK_PIECE_BYTES: usize = 256 * 1024;
pub(super) const SPARE_HELP_NS: u64 = 1_500_000;

pub(super) struct CopyShared {
    pub(super) dst_phys: u64,
    pub(super) copied_bytes: AtomicU64,
    pub(super) contiguous_bytes: AtomicU64,
    pub(super) watermark: SpinMutex<ContiguousWatermark>,
    pub(super) inflight: AtomicUsize,
    pub(super) cancelled: AtomicBool,
}

struct CopyGuard(Arc<CopyShared>);

impl Drop for CopyGuard {
    fn drop(&mut self) {
        self.0.inflight.fetch_sub(1, Ordering::Release);
    }
}

pub(super) fn make_copy_work(
    shared: Arc<CopyShared>,
    answer: Piece,
    skip: usize,
    file_off: u64,
    copy_len: usize,
) -> Work {
    shared.inflight.fetch_add(1, Ordering::AcqRel);
    let guard = CopyGuard(shared);
    Work::new(move || {
        let _guard = guard;
        if !_guard.0.cancelled.load(Ordering::Acquire) {
            let bytes = answer.bytes();
            let src = &bytes[skip..skip + copy_len];
            // SAFETY: caller guarantees `dst_phys..dst_phys + total_bytes` stays exclusively owned
            // until `inflight` reaches 0; disjoint `ExtentCursor` slices never overlap.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    (_guard.0.dst_phys + file_off) as *mut u8,
                    copy_len,
                );
            }
            _guard
                .0
                .copied_bytes
                .fetch_add(copy_len as u64, Ordering::Release);
            let ready = _guard
                .0
                .watermark
                .lock()
                .mark_ready(file_off, copy_len as u64);
            _guard
                .0
                .contiguous_bytes
                .fetch_max(ready, Ordering::Release);
        }
        drop(answer);
        None
    })
}

pub(super) fn make_zero_work(shared: Arc<CopyShared>, file_off: u64, len: usize) -> Work {
    shared.inflight.fetch_add(1, Ordering::AcqRel);
    let guard = CopyGuard(shared);
    Work::new(move || {
        let _guard = guard;
        if !_guard.0.cancelled.load(Ordering::Acquire) {
            // SAFETY: disjoint extent slice exclusively owned until `inflight == 0`.
            unsafe {
                core::ptr::write_bytes((_guard.0.dst_phys + file_off) as *mut u8, 0, len);
            }
            _guard
                .0
                .copied_bytes
                .fetch_add(len as u64, Ordering::Release);
            let ready = _guard.0.watermark.lock().mark_ready(file_off, len as u64);
            _guard
                .0
                .contiguous_bytes
                .fetch_max(ready, Ordering::Release);
        }
        None
    })
}

pub(super) fn drain_inflight_copies(shared: &CopyShared) {
    while shared.inflight.load(Ordering::Acquire) > 0 {
        spare_work::help(cpu::now_nanos().saturating_add(250_000));
        core::hint::spin_loop();
    }
}
