//! Changes of small files in the background. The desktop core hands the contents over and goes on. It
//! polls the writer between its other work. No poll waits for the disk.
use super::{
    Fat32Volume, Io, MAX_SAFE_WRITE_BYTES, Ordering, REVISION, Result, full_path, now, resolve_esp,
    revision, split_name,
};
use crate::{cpu, kprintln, nvme};
use alloc::sync::Arc;
use core::future::{Future, poll_fn};
use core::pin::Pin;
use core::sync::atomic::AtomicBool;
use core::task::Poll;
use cranos_runtime::kernel_queues_rpc_svc_hotpath::{
    apply_fat32_queued_change, validate_fat32_write_len,
};
use cranos_runtime::write_queue::{Change, ChangeKind, QueuedFile, WriteQueue};
use std::sync::{Mutex, MutexGuard};

type Work = Pin<Box<dyn Future<Output = Result<()>> + Send>>;

static QUEUE: Mutex<WriteQueue> = Mutex::new(WriteQueue::new());
static WORK: Mutex<Option<Work>> = Mutex::new(None);
static HAS_WORK: AtomicBool = AtomicBool::new(false);
static FAILED: Mutex<Vec<(String, &'static str)>> = Mutex::new(Vec::new());
static HAS_FAILED: AtomicBool = AtomicBool::new(false);
const TURN_NS: u64 = 50_000;
const FAULT_NS: u64 = 3_000_000_000;

fn queue() -> MutexGuard<'static, WriteQueue> {
    QUEUE.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn save(path: &str, data: &[u8]) -> Result<()> {
    validate_fat32_write_len(
        data.len(),
        MAX_SAFE_WRITE_BYTES,
        "ESP write exceeds size limit",
    )?;
    let (volume, rel) = resolve_esp(path)?;
    split_name(&rel)?;
    let mut queue = queue();
    queue.push(Change {
        path: full_path(volume, &rel),
        data: Arc::new(data.into()),
        kind: ChangeKind::SmallReplace,
    })?;
    HAS_WORK.store(true, Ordering::Release);
    Ok(())
}

pub(crate) fn save_new(path: &str, data: Arc<Vec<u8>>, free: u64) -> Result<u64> {
    validate_fat32_write_len(
        data.len(),
        u32::MAX as usize,
        "FAT32 write exceeds size limit",
    )?;
    let (volume, rel) = resolve_esp(path)?;
    split_name(&rel)?;
    let mut queue = queue();
    queue.push(Change {
        path: full_path(volume, &rel),
        data,
        kind: ChangeKind::New { free },
    })?;
    HAS_WORK.store(true, Ordering::Release);
    Ok(queue.number())
}

pub(crate) fn replace_verified_later(path: &str, data: Arc<Vec<u8>>, limit: usize) -> Result<u64> {
    push(path, data, limit, ChangeKind::VerifiedReplace)
}

pub(crate) fn replace_only_later(path: &str, data: Arc<Vec<u8>>) -> Result<u64> {
    push(path, data, MAX_SAFE_WRITE_BYTES, ChangeKind::OnlyReplace)
}

fn push(path: &str, data: Arc<Vec<u8>>, limit: usize, kind: ChangeKind) -> Result<u64> {
    validate_fat32_write_len(data.len(), limit, "ESP write exceeds size limit")?;
    let (volume, rel) = resolve_esp(path)?;
    split_name(&rel)?;
    let mut queue = queue();
    queue.push(Change {
        path: full_path(volume, &rel),
        data,
        kind,
    })?;
    HAS_WORK.store(true, Ordering::Release);
    Ok(queue.number())
}

pub(crate) fn remove_later(path: &str) -> Result<u64> {
    let (volume, rel) = resolve_esp(path)?;
    split_name(&rel)?;
    let mut queue = queue();
    queue.push(Change {
        path: full_path(volume, &rel),
        data: Arc::new(Vec::new()),
        kind: ChangeKind::Remove,
    })?;
    HAS_WORK.store(true, Ordering::Release);
    Ok(queue.number())
}

pub(crate) async fn wait_result(number: u64) -> Result<()> {
    poll_fn(|_| match result(number) {
        Some(done) => Poll::Ready(done),
        None => Poll::Pending,
    })
    .await
}

pub(crate) fn poll() {
    if !HAS_WORK.load(Ordering::Acquire) {
        return;
    }
    let Ok(mut work) = WORK.try_lock() else {
        return;
    };
    if work.is_none() {
        let mut q = queue();
        let Some(change) = q.begin() else {
            if q.is_empty() {
                HAS_WORK.store(false, Ordering::Release);
            }
            return;
        };
        drop(q);
        // From here on the files of the disk change step by step.
        REVISION.fetch_add(1, Ordering::AcqRel);
        *work = Some(Box::pin(write(change)));
    }
    let Some(Poll::Ready(result)) = work.as_mut().map(|work| nvme::poll_for(work, TURN_NS)) else {
        return;
    };
    *work = None;
    REVISION.fetch_add(1, Ordering::AcqRel);
    let change = {
        let mut q = queue();
        let change = q.end(result);
        if q.is_empty() {
            HAS_WORK.store(false, Ordering::Release);
        }
        change
    };
    if let (Err(error), Some(change)) = (result, change) {
        kprintln!("[fat32] {} is not on the disk: {}", change.path, error);
        if change.kind == ChangeKind::SmallReplace {
            let mut failed = FAILED.lock().unwrap_or_else(|e| e.into_inner());
            failed.push((change.path, error));
            HAS_FAILED.store(true, Ordering::Release);
        }
    }
}

async fn write(change: Change) -> Result<()> {
    let (volume, rel) = resolve_esp(&change.path)?;
    match change.kind {
        ChangeKind::New { free } => {
            volume
                .write_new(&mut Io::new(volume, false)?, &rel, &change.data, free)
                .await
        }
        ChangeKind::VerifiedReplace => replace(volume, &rel, &change.data).await,
        ChangeKind::OnlyReplace => {
            volume
                .replace_only(&mut Io::new(volume, false)?, &rel, &change.data)
                .await
        }
        ChangeKind::Remove => volume.remove_file(&mut Io::new(volume, false)?, &rel).await,
        ChangeKind::SmallReplace => {
            if replace(volume, &rel, &change.data).await.is_err() {
                replace(volume, &rel, &change.data).await?;
            }
            Ok(())
        }
    }
}

async fn replace(volume: &Fat32Volume, rel: &str, data: &[u8]) -> Result<()> {
    volume
        .replace(&mut Io::new(volume, false)?, rel, data)
        .await
        .map(|_| ())
}

pub(crate) fn is_saving() -> bool {
    HAS_WORK.load(Ordering::Acquire) && !queue().is_empty()
}

pub(crate) fn finish(limit_ns: u64) -> bool {
    let end = cpu::now_nanos() + limit_ns;
    // A fault inside of the writer holds a lock forever.
    while WORK.try_lock().is_ok() && QUEUE.try_lock().is_ok() {
        if !is_saving() {
            return true;
        }
        if cpu::now_nanos() >= end {
            break;
        }
        nvme::background::poll();
        poll();
    }
    false
}

pub(crate) fn write_after_fault(path: &str, data: &[u8]) -> Result<()> {
    if !finish(FAULT_NS)
        && let (Ok(mut work), Ok(mut queue)) = (WORK.try_lock(), QUEUE.try_lock())
    {
        *work = None;
        queue.clear();
        HAS_WORK.store(false, Ordering::Release);
    }
    let (volume, rel) = resolve_esp(path)?;
    now(async {
        volume
            .replace(&mut Io::new(volume, true)?, &rel, data)
            .await
            .map(|_| ())
    })
}

pub(crate) fn take_failure() -> Option<(String, &'static str)> {
    if !HAS_FAILED.load(Ordering::Acquire) {
        return None;
    }
    let mut failed = FAILED.lock().unwrap_or_else(|e| e.into_inner());
    let item = failed.pop();
    if failed.is_empty() {
        HAS_FAILED.store(false, Ordering::Release);
    }
    item
}

pub(crate) fn number() -> u64 {
    queue().number_of_small()
}

pub(crate) fn result(number: u64) -> Option<Result<()>> {
    queue().result(number)
}

pub(crate) async fn settled() -> u64 {
    poll_fn(|_| {
        if is_saving() {
            Poll::Pending
        } else {
            Poll::Ready(revision())
        }
    })
    .await
}

pub(super) enum Queued {
    Data(Arc<Vec<u8>>),
    Removed,
}

pub(super) fn newest_state(path: &str) -> Option<Queued> {
    if !HAS_WORK.load(Ordering::Acquire) {
        return None;
    }
    match queue().newest_state(path) {
        Some(QueuedFile::Data(data)) => Some(Queued::Data(Arc::clone(data))),
        Some(QueuedFile::Removed) => Some(Queued::Removed),
        None => None,
    }
}

pub(super) fn show_changes(folder: &str, items: &mut Vec<(String, bool, u32)>) {
    if !HAS_WORK.load(Ordering::Acquire) {
        return;
    }
    for change in queue().files() {
        apply_fat32_queued_change(
            folder,
            &change.path,
            change.kind == ChangeKind::Remove,
            change.data.len(),
            items,
        );
    }
}
