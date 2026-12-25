//! Changes of small files in the background. The desktop core hands the contents over and goes on. It
//! polls the writer between its other work. No poll waits for the disk.
use super::{
    Fat32Volume, Io, MAX_SAFE_WRITE_BYTES, Ordering, REVISION, Result, full_path, now, resolve_esp, revision, split_name,
};
use crate::{cpu, kprintln, nvme};
use alloc::sync::Arc;
use core::future::{Future, poll_fn};
use core::pin::Pin;
use core::task::Poll;
use cranos_runtime::write_queue::{Change, ChangeKind, QueuedFile, WriteQueue};
use std::sync::{Mutex, MutexGuard};

type Work = Pin<Box<dyn Future<Output = Result<()>> + Send>>;

static QUEUE: Mutex<WriteQueue> = Mutex::new(WriteQueue::new());
static WORK: Mutex<Option<Work>> = Mutex::new(None);
/// The files that the disk did not take. A person gets a message for each one.
static FAILED: Mutex<Vec<(String, &'static str)>> = Mutex::new(Vec::new());
/// A request of a fast drive ends in this time. A slow one waits for a later turn.
const TURN_NS: u64 = 50_000;
const FAULT_NS: u64 = 3_000_000_000;

fn queue() -> MutexGuard<'static, WriteQueue> {
    QUEUE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Replaces a small file in the background. All readers get the new contents at once. They are on the disk
/// when [`is_saving`] is false. See [`take_failure`] for a disk that does not take them.
pub(crate) fn save(path: &str, data: &[u8]) -> Result<()> {
    if data.len() > MAX_SAFE_WRITE_BYTES {
        return Err("ESP write exceeds size limit");
    }
    let (volume, rel) = resolve_esp(path)?;
    split_name(&rel)?;
    queue().push(Change {
        path: full_path(volume, &rel),
        data: Arc::new(data.into()),
        kind: ChangeKind::SmallReplace,
    })
}

/// Writes a new file in the background, for example a picture. It makes missing folders. The volume keeps
/// `free` bytes free. An older file stays, and the result is then [`super::EXISTS`]. Returns the number for
/// [`result`]. The caller tells the person about a failure.
pub(crate) fn save_new(path: &str, data: Arc<Vec<u8>>, free: u64) -> Result<u64> {
    if data.len() > u32::MAX as usize {
        return Err("FAT32 write exceeds size limit");
    }
    let (volume, rel) = resolve_esp(path)?;
    split_name(&rel)?;
    let mut queue = queue();
    queue.push(Change {
        path: full_path(volume, &rel),
        data,
        kind: ChangeKind::New { free },
    })?;
    Ok(queue.number())
}

/// Replaces a file (up to `limit` bytes, e.g. a 128 MiB kernel image) in the background using the exact
/// copy-on-write, double-flush, readback-verified path. Does not silently retry; returns the change number
/// for [`result`] / [`wait_result`].
pub(crate) fn replace_verified_later(path: &str, data: Arc<Vec<u8>>, limit: usize) -> Result<u64> {
    push(path, data, limit, ChangeKind::VerifiedReplace)
}

/// Like [`super::replace_only`] in the background. See [`wait_result`].
pub(crate) fn replace_only_later(path: &str, data: Arc<Vec<u8>>) -> Result<u64> {
    push(path, data, MAX_SAFE_WRITE_BYTES, ChangeKind::OnlyReplace)
}

fn push(path: &str, data: Arc<Vec<u8>>, limit: usize, kind: ChangeKind) -> Result<u64> {
    if data.len() > limit || data.len() > u32::MAX as usize {
        return Err("ESP write exceeds size limit");
    }
    let (volume, rel) = resolve_esp(path)?;
    split_name(&rel)?;
    let mut queue = queue();
    queue.push(Change { path: full_path(volume, &rel), data, kind })?;
    Ok(queue.number())
}

/// Removes a small file on the boot partition in the background and returns the change number for
/// [`result`] / [`wait_result`]. Succeeds silently if the file is already absent.
pub(crate) fn remove_later(path: &str) -> Result<u64> {
    let (volume, rel) = resolve_esp(path)?;
    split_name(&rel)?;
    let mut queue = queue();
    queue.push(Change {
        path: full_path(volume, &rel),
        data: Arc::new(Vec::new()),
        kind: ChangeKind::Remove,
    })?;
    Ok(queue.number())
}

/// Yields until the queued change `number` finishes on disk and returns its result.
pub(crate) async fn wait_result(number: u64) -> Result<()> {
    poll_fn(|_| match result(number) {
        Some(done) => Poll::Ready(done),
        None => Poll::Pending,
    })
    .await
}

/// Works on the changes. Only the desktop core calls this function.
pub(crate) fn poll() {
    let Ok(mut work) = WORK.try_lock() else { return };
    if work.is_none() {
        let Some(change) = queue().begin() else { return };
        // From here on the files of the disk change step by step.
        REVISION.fetch_add(1, Ordering::AcqRel);
        *work = Some(Box::pin(write(change)));
    }
    let Some(Poll::Ready(result)) = work.as_mut().map(|work| nvme::poll_for(work, TURN_NS)) else { return };
    *work = None;
    REVISION.fetch_add(1, Ordering::AcqRel);
    let change = queue().end(result);
    if let (Err(error), Some(change)) = (result, change) {
        kprintln!("[fat32] {} is not on the disk: {}", change.path, error);
        if change.kind == ChangeKind::SmallReplace {
            FAILED.lock().unwrap_or_else(|e| e.into_inner()).push((change.path, error));
        }
    }
}

/// The second try starts again from the beginning. A disk that lost a request can take it after its
/// recovery.
async fn write(change: Change) -> Result<()> {
    let (volume, rel) = resolve_esp(&change.path)?;
    match change.kind {
        ChangeKind::New { free } => {
            volume.write_new(&mut Io::new(volume, false)?, &rel, &change.data, free).await
        }
        ChangeKind::VerifiedReplace => replace(volume, &rel, &change.data).await,
        ChangeKind::OnlyReplace => volume.replace_only(&mut Io::new(volume, false)?, &rel, &change.data).await,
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
    volume.replace(&mut Io::new(volume, false)?, rel, data).await.map(|_| ())
}

/// Some changes are not on the disk yet.
pub(crate) fn is_saving() -> bool {
    !queue().is_empty()
}

/// Waits for the changes. The desktop stands still for this time. Returns false when some of them are
/// still not on the disk.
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

/// Writes a file after a fault of the desktop core. The changes get a short time before it. The disk
/// keeps the old files of the other ones, as after a power loss.
pub(crate) fn write_after_fault(path: &str, data: &[u8]) -> Result<()> {
    if !finish(FAULT_NS) {
        if let (Ok(mut work), Ok(mut queue)) = (WORK.try_lock(), QUEUE.try_lock()) {
            *work = None;
            queue.clear();
        }
    }
    let (volume, rel) = resolve_esp(path)?;
    now(async { volume.replace(&mut Io::new(volume, true)?, &rel, data).await.map(|_| ()) })
}

/// The next file that the disk did not take, and the reason.
pub(crate) fn take_failure() -> Option<(String, &'static str)> {
    FAILED.lock().unwrap_or_else(|e| e.into_inner()).pop()
}

/// The number of the newest change of [`save`]. See [`result`].
pub(crate) fn number() -> u64 {
    queue().number_of_small()
}

/// The result of a change. `None`: it is not on the disk yet.
pub(crate) fn result(number: u64) -> Option<Result<()>> {
    queue().result(number)
}

/// Waits until no change is on its way and returns the revision of the files.
pub(crate) async fn settled() -> u64 {
    poll_fn(|_| if is_saving() { Poll::Pending } else { Poll::Ready(revision()) }).await
}

pub(super) enum Queued {
    Data(Arc<Vec<u8>>),
    Removed,
}

/// Latest queued visibility of `path` (contents or pending removal).
pub(super) fn newest_state(path: &str) -> Option<Queued> {
    match queue().newest_state(path) {
        Some(QueuedFile::Data(data)) => Some(Queued::Data(data.clone())),
        Some(QueuedFile::Removed) => Some(Queued::Removed),
        None => None,
    }
}

/// Adds the changes to the list of a folder. An entry has a name, a mark for a folder and a size.
pub(super) fn show_changes(folder: &str, items: &mut Vec<(String, bool, u32)>) {
    for change in queue().files() {
        let Some((_, name)) = change.path.rsplit_once('/').filter(|(parent, _)| parent.eq_ignore_ascii_case(folder)) else {
            continue;
        };
        if change.kind == ChangeKind::Remove {
            items.retain(|item| !item.0.eq_ignore_ascii_case(name));
            continue;
        }
        let size = change.data.len() as u32;
        match items.iter_mut().find(|item| item.0.eq_ignore_ascii_case(name)) {
            Some(item) => item.2 = size,
            None => items.push((name.into(), false, size)),
        }
    }
}
