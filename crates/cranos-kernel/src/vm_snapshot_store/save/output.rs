use super::super::{
    NEVER, NEXT_PROBE, STORE, STORE_FILE_PATH, StoreBacking, ensure_store_open, run, write_index,
};
use super::head::{failed, prefixed_err};
use crate::cpu::now_nanos;
use crate::nvme;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;
use cranos_runtime::checkpoint;

pub(in crate::vm_snapshot_store) const PIECE: usize = 512 * 1024;
pub(in crate::vm_snapshot_store) const FLUSH_BYTES: usize = 256 << 20;
const OPEN_LIMIT_NS: u64 = 30_000_000_000;

pub(in crate::vm_snapshot_store) struct Output {
    pub(in crate::vm_snapshot_store) number: u64,
    pub(super) disk: nvme::OpenDisk,
}

impl Output {
    pub(in crate::vm_snapshot_store) async fn open() -> Result<Self, String> {
        let mut limit = now_nanos() + OPEN_LIMIT_NS;
        loop {
            if let Some(store) = ensure_store_open(&mut STORE.lock()) {
                return Ok(Self {
                    number: store.number,
                    disk: store.disk,
                });
            }
            if super::super::create::is_running() || super::super::grow::is_away() {
                limit = now_nanos() + OPEN_LIMIT_NS;
                checkpoint().await;
                continue;
            }
            if NEXT_PROBE.load(Ordering::Acquire) == NEVER {
                if super::super::NO_FILE.load(Ordering::Acquire) && super::super::create::start() {
                    limit = now_nanos() + OPEN_LIMIT_NS;
                    checkpoint().await;
                    continue;
                }
                return Err(super::super::create::unavailable_reason()
                    .unwrap_or_else(|| prefixed_err(STORE_FILE_PATH, " unavailable")));
            }
            if now_nanos() >= limit {
                return Err(prefixed_err(STORE_FILE_PATH, " unavailable"));
            }
            checkpoint().await;
        }
    }

    pub(in crate::vm_snapshot_store) fn store<T>(
        &self,
        act: impl FnOnce(&mut StoreBacking) -> T,
    ) -> Result<T, String> {
        let mut guard = STORE.lock();
        let store = ensure_store_open(&mut guard).filter(|store| store.number == self.number);
        store
            .map(act)
            .ok_or_else(|| prefixed_err(STORE_FILE_PATH, " opened again"))
    }

    pub(in crate::vm_snapshot_store) async fn change_index<T>(
        &self,
        change: impl FnOnce(&mut StoreBacking) -> T,
    ) -> Result<T, String> {
        let value = self.store(|store| {
            store.changes += 1;
            change(store)
        })?;
        write_index(self.number)
            .await
            .map_err(|error| prefixed_err("write CRANIDX1 bank: ", error))?;
        Ok(value)
    }

    pub(super) fn ranges(&self, at: u64, len: usize) -> Result<Vec<(u64, usize)>, String> {
        let ranges = self.store(|store| store.translate_slices(at, len))?;
        ranges.ok_or_else(|| String::from("snapshot store write out of extent bounds"))
    }

    pub(in crate::vm_snapshot_store) async fn read(
        &mut self,
        at: u64,
        len: usize,
    ) -> Result<Vec<u8>, String> {
        let ranges = self.ranges(at, len)?;
        let (disk, result) = run(nvme::Job::read(self.disk, ranges)).await;
        self.disk = disk;
        checkpoint().await;
        result.map_err(|error| prefixed_err("read a copy: ", error))
    }

    pub(in crate::vm_snapshot_store) async fn write(
        &mut self,
        at: u64,
        data: &[u8],
    ) -> Result<(), String> {
        while nvme::has_lost_write(self.disk).map_err(failed)? {
            checkpoint().await;
        }
        let ranges = self.ranges(at, data.len())?;
        self.command(nvme::Job::write(self.disk, ranges, data.to_vec()))
            .await
    }

    pub(in crate::vm_snapshot_store) async fn flush(&mut self) -> Result<(), String> {
        self.command(nvme::Job::flush(self.disk)).await
    }

    async fn command(&mut self, job: nvme::Job) -> Result<(), String> {
        let (disk, result) = run(job).await;
        self.disk = disk;
        // The drive takes one command at a time. In this pass the running programs can use it.
        checkpoint().await;
        result.map(drop).map_err(failed)
    }
}
