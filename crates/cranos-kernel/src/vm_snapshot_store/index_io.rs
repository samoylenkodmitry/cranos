use alloc::vec::Vec;
use core::future::poll_fn;
use core::sync::atomic::{AtomicBool, Ordering};
use core::task::Poll;

use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::collect_removed_snapshot_offsets;

use super::backing::{NEXT_PROBE, STORE, ensure_store_open};
use crate::nvme;

static INDEX_BUSY: AtomicBool = AtomicBool::new(false);

struct IndexTurn;

impl IndexTurn {
    async fn begin() -> Self {
        poll_fn(|_| match INDEX_BUSY.swap(true, Ordering::AcqRel) {
            true => Poll::Pending,
            false => Poll::Ready(Self),
        })
        .await
    }
}

impl Drop for IndexTurn {
    fn drop(&mut self) {
        INDEX_BUSY.store(false, Ordering::Release);
    }
}

pub(super) async fn run(job: nvme::Job) -> (nvme::OpenDisk, Result<Vec<u8>, &'static str>) {
    let mut job = job.without_wait();
    poll_fn(|_| job.poll().map_or(Poll::Pending, Poll::Ready)).await
}

pub(super) async fn write_index(number: u64) -> Result<(), &'static str> {
    const REOPENED: &str = "the store opened again";
    let _turn = IndexTurn::begin().await;
    let (job, changes, named) = {
        let mut guard = STORE.lock();
        let store = ensure_store_open(&mut guard)
            .filter(|store| store.number == number)
            .ok_or(REOPENED)?;
        if store.saved == store.changes {
            return Ok(());
        }
        (store.write_index()?, store.changes, store.places())
    };
    let (disk, written) = run(job).await;
    written?;
    run(nvme::Job::flush(disk)).await.1?;
    let mut guard = STORE.lock();
    let store = guard
        .as_mut()
        .filter(|store| store.number == number)
        .ok_or(REOPENED)?;
    store.saved = changes;
    collect_removed_snapshot_offsets(&store.named, &named, &mut store.left);
    store.named = named;
    Ok(())
}

pub(super) async fn save_index(number: u64) -> bool {
    let saved = write_index(number).await.is_ok();
    if !saved
        && STORE
            .lock()
            .take_if(|store| store.number == number)
            .is_some()
    {
        NEXT_PROBE.store(0, Ordering::Release);
    }
    saved
}
