//! Makes a small `/cranos/snapshots.img` larger. An older CranOS can have left one.
//!
//! The storage service refuses each write to the file while the store is open. So the store closes for one
//! piece, the service writes zeros behind the end of the file, and the store opens again. The index and the
//! copies stay where they are. A power cut leaves a file with some more zeros.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use core::task::{Context, Waker};

use cranos_runtime::checkpoint;
use cranos_runtime::snapshot_store_init::{
    CreateActivity, CreatePacer, STORE_PATH, STORE_VOL, StoreInitError, WRITE_CHUNK_BYTES,
    plan_demand_growth, plan_growth,
};
use cranos_runtime::vfs_bridge::{OP_FSYNC, OP_WRITE, STATUS_OK};

use super::{
    LOADS, NEVER, NEXT_PROBE, OPEN_WAIT_NS, PREFETCH_DONE, STORE, STORE_COMES, create,
    ensure_store_open, wipe,
};
use crate::cpu::now_nanos;
use crate::storage_bridge;
use crate::sync::SpinMutex;

const PIECE: u64 = 128 << 20;
const FIRST_LOOK_NS: u64 = 60_000_000_000;
const LOOK_NS: u64 = 1_000_000_000;

type Piece = Pin<Box<dyn Future<Output = Result<bool, StoreInitError>> + Send>>;

static WORK: SpinMutex<Option<Piece>> = SpinMutex::new(None);
static PACER: SpinMutex<Option<CreatePacer>> = SpinMutex::new(None);
static NEXT_LOOK: AtomicU64 = AtomicU64::new(FIRST_LOOK_NS);
static TARGET: AtomicU64 = AtomicU64::new(0);
static DEMAND_NEED_BYTES: AtomicU64 = AtomicU64::new(0);
static AWAY: AtomicBool = AtomicBool::new(false);

pub(super) fn is_away() -> bool {
    AWAY.load(Ordering::Acquire)
}

pub(super) fn request_demand(needed_bytes: u64) {
    let need = needed_bytes.max(1);
    DEMAND_NEED_BYTES.fetch_max(need, Ordering::AcqRel);
    let now = now_nanos();
    let soon = now.saturating_add(LOOK_NS).max(FIRST_LOOK_NS);
    let mut cur = NEXT_LOOK.load(Ordering::Acquire);
    while cur > soon {
        match NEXT_LOOK.compare_exchange_weak(cur, soon, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
}

pub(super) fn reset() {
    abandon();
    *PACER.lock() = None;
    NEXT_LOOK.store(now_nanos().saturating_add(FIRST_LOOK_NS), Ordering::Relaxed);
    TARGET.store(0, Ordering::Relaxed);
    DEMAND_NEED_BYTES.store(0, Ordering::Release);
}

pub(super) fn abandon() {
    *WORK.lock() = None;
}

pub(super) fn step() -> bool {
    let piece = WORK.lock().take();
    let mut piece = match piece {
        Some(piece) => piece,
        None if is_time() => Box::pin(write_piece()),
        None => return false,
    };
    match piece.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
        core::task::Poll::Pending => *WORK.lock() = Some(piece),
        core::task::Poll::Ready(Ok(true)) => {}
        core::task::Poll::Ready(Ok(false)) => NEXT_LOOK.store(NEVER, Ordering::Relaxed),
        core::task::Poll::Ready(Err(why)) => {
            TARGET.store(0, Ordering::Relaxed);
            DEMAND_NEED_BYTES.store(0, Ordering::Release);
            NEXT_LOOK.store(NEVER, Ordering::Relaxed);
            crate::kprintln!(
                "[vm-snapshot-store] {STORE_PATH} keeps its size: {}",
                why.user_message()
            );
        }
    }
    true
}

fn is_time() -> bool {
    let now = now_nanos();
    if now < NEXT_LOOK.load(Ordering::Relaxed) {
        return false;
    }
    NEXT_LOOK.store(now.saturating_add(LOOK_NS), Ordering::Relaxed);
    let rests = PREFETCH_DONE.load(Ordering::Acquire)
        && LOADS.load(Ordering::Acquire) == 0
        && !STORE_COMES.load(Ordering::Acquire);
    rests
        && !create::is_ending()
        && !crate::prepare::is_running()
        && !wipe::is_due()
        && !starts(now)
        && storage_bridge::active_service_vol(STORE_VOL).is_some_and(|(_, writable)| writable)
        && crate::file_claim::service_protects_files()
}

fn starts(now: u64) -> bool {
    let mut pacer = PACER.lock();
    let guests = create::guest_samples();
    pacer
        .get_or_insert_with(|| CreatePacer::with_initial_guests(&guests, now))
        .classify(&guests, false, create::file_transfer_busy(), false, now)
        == CreateActivity::ProgramStarting
}

struct Away;

impl Away {
    fn begin() -> Option<(Self, u64)> {
        let mut guard = STORE.lock();
        if LOADS.load(Ordering::Acquire) > 0 {
            return None;
        }
        let store = guard.take_if(|store| store.saved == store.changes)?;
        wipe::stop();
        STORE_COMES.store(true, Ordering::Release);
        AWAY.store(true, Ordering::Release);
        NEXT_PROBE.store(NEVER, Ordering::Release);
        Some((Self, store.capacity))
    }
}

impl Drop for Away {
    fn drop(&mut self) {
        NEXT_PROBE.store(0, Ordering::Release);
        AWAY.store(false, Ordering::Release);
    }
}

async fn write_piece() -> Result<bool, StoreInitError> {
    let (size, used_bytes) = {
        let guard = STORE.lock();
        match guard.as_ref() {
            Some(store) => (store.capacity, store.index.usage_summary().total_bytes),
            None => (0, 0),
        }
    };
    if size == 0 {
        return Ok(true);
    }
    let mut target = TARGET.load(Ordering::Relaxed);
    let demand_need = DEMAND_NEED_BYTES.load(Ordering::Acquire);
    if target == 0 || (demand_need > 0 && target <= size) {
        let (free, total) = create::disk_space().await?;
        let ram = crate::mem::stats().total_bytes as u64;
        let planned = if demand_need > 0 {
            plan_demand_growth(size, used_bytes, demand_need, free, total, ram)
        } else {
            plan_growth(size, free, total, ram)
        };
        let Some(planned) = planned else {
            TARGET.store(0, Ordering::Relaxed);
            DEMAND_NEED_BYTES.store(0, Ordering::Release);
            return Ok(false);
        };
        crate::kprintln!(
            "[vm-snapshot-store] {STORE_PATH} grows from {} to {} MiB",
            size >> 20,
            planned >> 20
        );
        TARGET.store(planned, Ordering::Relaxed);
        target = planned;
    }
    let Some((away, size)) = Away::begin() else {
        return Ok(true);
    };
    let end = target.min(size + PIECE);
    let written = write_zeros(size, end).await;
    drop(away);
    let limit = now_nanos() + OPEN_WAIT_NS;
    let capacity = loop {
        if let Some(store) = ensure_store_open(&mut STORE.lock()) {
            break store.capacity;
        }
        if now_nanos() > limit {
            return Ok(false);
        }
        checkpoint().await;
    };
    // The programs that fit into the RAM are already there.
    PREFETCH_DONE.store(true, Ordering::Release);
    written?;
    if capacity < target {
        return Ok(true);
    }
    TARGET.store(0, Ordering::Relaxed);
    DEMAND_NEED_BYTES.store(0, Ordering::Release);
    crate::kprintln!(
        "[vm-snapshot-store] {STORE_PATH} has {} MiB now",
        capacity >> 20
    );
    crate::svm_uefi::save_stored_again();
    Ok(false)
}

async fn write_zeros(mut at: u64, end: u64) -> Result<(), StoreInitError> {
    let path = STORE_PATH.as_bytes();
    while at < end && !create::is_ending() && !starts(now_nanos()) {
        let len = (end - at).min(WRITE_CHUNK_BYTES as u64) as usize;
        let mut payload = Vec::with_capacity(path.len() + len);
        payload.extend_from_slice(path);
        payload.resize(path.len() + len, 0);
        let reply = storage_bridge::execute_vfs2_rpc_async(
            STORE_VOL,
            true,
            OP_WRITE,
            at,
            0,
            path.len() as u32,
            0,
            payload,
        )
        .await
        .map_err(create::map_write_status)?;
        if reply.status != STATUS_OK {
            return Err(create::map_write_status(reply.status));
        }
        if reply.arg0 == 0 || reply.arg0 > len as u64 {
            return Err(StoreInitError::IoFailed { status: -5 });
        }
        at += reply.arg0;
    }
    let reply = storage_bridge::execute_vfs2_rpc_async(
        STORE_VOL,
        true,
        OP_FSYNC,
        0,
        0,
        0,
        0,
        path.to_vec(),
    )
    .await;
    match reply.map_err(create::map_write_status)?.status {
        STATUS_OK => Ok(()),
        status => Err(create::map_write_status(status)),
    }
}
