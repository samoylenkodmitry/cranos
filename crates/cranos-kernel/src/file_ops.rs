//! Changes of files for the Files window and the desktop API.
//!
//! `cranos_runtime::file_ops` holds the rules and the steps. This module sends the requests to
//! `storage-service`. A change is a job of the main loop, so the desktop does not wait for a disk.
//! One change runs at a time. The others wait in a queue.

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::app_model::DEFAULT_WIN11_IMAGE_PATH;
use cranos_runtime::file_ops::rules::{self, Access, Hiberfile, Partition};
use cranos_runtime::file_ops::{
    self as ops, Ask, Change, Claim, Done, Fault, Place, Progress, Request, Storage, Survey, Volume,
};
use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    write_file_ops_service_start_err_into, write_file_ops_unknown_change_err_into,
    write_file_ops_vol_path_into,
};
use cranos_runtime::kernel_json_worker_fileops_vr_tasks_hotpath::{
    append_file_ops_access_json_into, append_file_ops_ok_json_into,
    append_file_ops_started_json_into, append_file_ops_status_done_json_into,
    append_file_ops_status_failed_json_into, append_file_ops_status_runs_json_into,
    append_file_ops_status_waits_json_into, scan_file_ops_api_json,
};
use cranos_runtime::sticks::is_stick;
use cranos_runtime::storage_rpc::VfsMessage;
use cranos_runtime::storage_service::FsKind;
use cranos_runtime::time_zone::DateTime;
use cranos_runtime::vfs_bridge::{STATUS_EIO, STATUS_EROFS, STATUS_OK};
use cranos_runtime::xapian_hwid_hotpath::write_iso_datetime_into;

use crate::build_job::{Receipt, Slot};
use crate::ext4::FsDirEntry;
use crate::storage_bridge as bridge;
use crate::sync::SpinMutex;

const PULL_NS: u64 = 1_000_000_000;
const MAX_WAITING: usize = 32;
const MAX_REPORTS: usize = 32;

type Outcome = Result<Done, String>;

/// A change that ended.
#[derive(Clone, Debug)]
pub struct Report {
    pub id: u64,
    pub change: Change,
    pub result: Outcome,
}

/// The running change.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Running {
    pub id: u64,
    pub doing: &'static str,
    pub progress: Progress,
}

/// What the service read for the window.
#[derive(Clone)]
pub struct Look {
    pub folder: Place,
    /// Entries of the folder, when the window asked for them.
    pub entries: Option<Result<Vec<FsDirEntry>, String>>,
}

struct Known {
    vol: String,
    generation: u64,
    survey: Result<Survey, String>,
}

struct Work {
    waiting: VecDeque<(u64, Change)>,
    stopped: VecDeque<(u64, Change)>,
    running: Option<(u64, Change, Receipt<Outcome>)>,
    reports: VecDeque<Report>,
    look_next: Option<(Place, bool)>,
    looking: Option<Receipt<Option<Look>>>,
    known: Vec<Known>,
}

static WORK: SpinMutex<Work> = SpinMutex::new(Work {
    waiting: VecDeque::new(),
    stopped: VecDeque::new(),
    running: None,
    reports: VecDeque::new(),
    look_next: None,
    looking: None,
    known: Vec::new(),
});
static CHANGE_JOB: SpinMutex<Slot<Outcome>> = SpinMutex::new(Slot::new());
static LOOK_JOB: SpinMutex<Slot<Option<Look>>> = SpinMutex::new(Slot::new());
static ACTIVE: AtomicBool = AtomicBool::new(false);
static STOP: AtomicBool = AtomicBool::new(false);
static PROGRESS: SpinMutex<Progress> = SpinMutex::new(Progress {
    done: 0,
    name: String::new(),
    bytes: 0,
    all: 0,
});

struct Live {
    runs: SpinMutex<Vec<(String, u64)>>,
    shown: bool,
}

impl Live {
    fn new(shown: bool) -> Self {
        Self {
            runs: SpinMutex::new(Vec::new()),
            shown,
        }
    }

    fn same_run(&self, vol: &str) -> bool {
        let Some((now, _)) = bridge::active_service_vol(vol) else {
            return false;
        };
        let mut runs = self.runs.lock();
        if let Some((_, first)) = runs.iter().find(|(known, _)| known == vol) {
            return *first == now;
        }
        runs.push((vol.into(), now));
        true
    }
}

fn gone(vol: &str) -> Option<Fault> {
    is_stick(vol)
        .then(|| crate::sticks::why_gone(vol))
        .flatten()
        .map(Fault::Refused)
}

impl Storage for Live {
    async fn call(&self, request: Request) -> Result<VfsMessage, Fault> {
        if !self.same_run(&request.vol) {
            return Err(gone(&request.vol).unwrap_or(Fault::Lost));
        }
        let Request {
            vol,
            write,
            op,
            arg0,
            arg1,
            aux0,
            aux1,
            payload,
        } = request;
        match bridge::execute_vfs2_rpc_async(&vol, write, op, arg0, arg1, aux0, aux1, payload).await
        {
            Ok(reply) if reply.status == STATUS_OK => Ok(reply),
            Ok(reply) => {
                // The last read of a stick can fail before CranOS sees that the port is empty.
                let end = crate::cpu::now_nanos() + PULL_NS;
                while reply.status == STATUS_EIO
                    && is_stick(&vol)
                    && gone(&vol).is_none()
                    && crate::cpu::now_nanos() < end
                {
                    cranos_runtime::checkpoint().await;
                }
                Err(gone(&vol).unwrap_or(Fault::Status(reply.status)))
            }
            // The bridge refuses a write to a read-only volume before it sends anything.
            Err(STATUS_EROFS) => Err(Fault::Status(STATUS_EROFS)),
            // Every other error of the bridge is no answer of the disk.
            Err(_) => Err(gone(&vol).unwrap_or(Fault::Lost)),
        }
    }

    fn volumes(&self) -> Vec<Volume> {
        volumes()
    }

    fn hiberfile(&self, vol: &str) -> impl Future<Output = Hiberfile> + Send {
        let part = bridge::partitions()
            .into_iter()
            .find(|part| part.vol == vol)
            .map(|part| (part.disk, part.part));
        async move {
            let Some((disk, part)) = part else {
                return Hiberfile::Unknown;
            };
            // The disk can still write for another program. The desktop goes on during this read.
            crate::read_later::read_later(|| crate::ntfs::hiberfile(disk, part)).await
        }
    }

    fn claims(&self) -> Vec<Claim> {
        claims()
    }

    fn cancelled(&self) -> bool {
        self.shown && STOP.load(Ordering::Acquire)
    }

    fn progress(&self, progress: Progress) {
        if self.shown {
            *PROGRESS.lock() = progress;
        }
    }
}

fn facts<'a>(part: &'a bridge::LivePartitionStatus, ready: bool) -> Partition<'a> {
    // One lock for both facts. A second `lock()` in the same expression would wait for the first one.
    let (closed, windows) = {
        let leases = bridge::LEASES.lock();
        (leases.closed.why(), leases.closed_by_windows(&part.vol))
    };
    Partition {
        fs: rules::kind_of(&part.fs),
        boot: part.esp,
        owner: part.owner,
        rw: part.rw,
        writable_disk: crate::block::is_writable(part.disk),
        service_runs: ready,
        service_can_run: ready || crate::svm::is_supported(),
        service_keeps_inside: bridge::requests_stay_inside(&part.vol),
        closed,
        windows,
    }
}

/// Reason why nobody can copy the files of a volume.
pub fn closed_source(vol: &str) -> Option<String> {
    let ready = bridge::is_ready_for(vol);
    let parts = bridge::partitions();
    let Some(part) = parts.iter().find(|part| part.vol == vol) else {
        return Some("Files cannot copy from this place.".into());
    };
    let mounted = ready && bridge::active_service_vol(vol).is_some();
    rules::closed_source(facts(part, ready), mounted).map(String::from)
}

fn volumes() -> Vec<Volume> {
    let parts = bridge::partitions();
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        let ready = bridge::is_ready_for(&part.vol);
        out.push(Volume {
            access: rules::access(facts(&part, ready)),
            mounted: ready && bridge::active_service_vol(&part.vol).is_some(),
            fs: rules::kind_of(&part.fs),
            name: part.vol,
        });
    }
    out
}

fn claims() -> Vec<Claim> {
    let parts = bridge::snapshot_status().partitions;
    let mut vols_stack = [""; 16];
    let mut vols_heap = Vec::new();
    let vols: &[&str] = if parts.len() <= vols_stack.len() {
        for (slot, part) in vols_stack.iter_mut().zip(parts.iter()) {
            *slot = part.vol.as_str();
        }
        &vols_stack[..parts.len()]
    } else {
        vols_heap.extend(parts.iter().map(|part| part.vol.as_str()));
        &vols_heap
    };
    let catalog = crate::live_window::catalog();
    let mut out = Vec::with_capacity(catalog.len().saturating_mul(2).saturating_add(8));
    for (index, entry) in catalog.iter().enumerate() {
        let folders = entry
            .home_dir
            .iter()
            .map(String::as_str)
            .chain(entry.mounts.iter().map(|mount| mount.host_path.as_str()));
        out.extend(rules::needs(
            &entry.label,
            crate::live_window::is_in_use(index),
            entry.image(),
            folders,
            vols,
        ));
    }
    for profile in crate::system_config::profiles() {
        let folders = profile
            .home_dir
            .iter()
            .map(String::as_str)
            .chain(profile.mounts.iter().map(|mount| mount.host_path.as_str()));
        out.extend(rules::needs(
            &profile.label,
            false,
            &profile.image,
            folders,
            vols,
        ));
    }
    // A program can also have a single file open that the person handed to it.
    let mut path_buf = String::new();
    for used in crate::vfs_ro::guest_paths()
        .into_iter()
        .filter(|used| used.writable)
    {
        let label = catalog
            .iter()
            .enumerate()
            .find(|(index, _)| crate::live_window::running_binding_for_app(*index) == Some(used.id))
            .map_or("A program", |(_, entry)| entry.label.as_str());
        let need = 1 + used.vol.len() + used.path.len();
        path_buf.clear();
        if path_buf.capacity() < need {
            path_buf.reserve(64.max(need));
        }
        write_file_ops_vol_path_into(&mut path_buf, &used.vol, &used.path);
        out.extend(rules::needs(label, true, "", [path_buf.as_str()], &[]));
    }
    let windows = "Windows";
    out.extend(rules::needs(
        windows,
        false,
        DEFAULT_WIN11_IMAGE_PATH,
        [],
        vols,
    ));
    match crate::svm_uefi::active_backing_mode() {
        Some(cranos_runtime::win_lifecycle::ActiveWindowsBacking::ManagedImage {
            image_path,
            ..
        }) => {
            out.extend(rules::needs(windows, true, &image_path, [], vols));
        }
        // This Windows reads the partitions of the computer itself.
        Some(_) => out.extend(
            parts
                .iter()
                .filter(|part| rules::kind_of(&part.fs) == FsKind::Ntfs)
                .map(|part| Claim {
                    place: Place::root(&part.vol),
                    label: windows.into(),
                    running: true,
                }),
        ),
        None => {}
    }
    out
}

async fn work(change: Change) -> Outcome {
    let live = Live::new(true);
    // An older look at the disk does not decide here. The change looks again.
    if let Access::Closed(why) = access(change.vol()) {
        return Err(closed_text(change.vol(), why));
    }
    for vol in change.volumes() {
        bridge::ensure_ready_for(vol).await.map_err(|why| {
            let mut msg = String::with_capacity(32 + why.len());
            write_file_ops_service_start_err_into(&mut msg, &why);
            msg
        })?;
    }
    // The first look at the volume in this change checks the running service again.
    ops::run(&live, &change).await
}

async fn look(folder: Place, entries: bool) -> Option<Look> {
    let vol = folder.vol();
    let (generation, _) = bridge::active_service_vol(vol)?;
    let live = Live::new(false);
    let survey = ops::look(&live, vol).await;
    if bridge::active_service_vol(vol).is_some_and(|(now, _)| now == generation) {
        let mut work = WORK.lock();
        work.known.retain(|known| known.vol != vol);
        work.known.push(Known {
            vol: vol.into(),
            generation,
            survey,
        });
    }
    let entries = if entries {
        let found = ops::list(&live, &folder).await.map(|found| {
            let mut entries = Vec::with_capacity(found.len());
            for entry in found {
                if !crate::wifi::is_restricted_secret_path(&entry.name) {
                    entries.push(FsDirEntry {
                        name: entry.name,
                        inode: 0,
                        is_dir: entry.is_dir,
                        size: entry.size,
                    });
                }
            }
            crate::desktop::sort_dir_entries(&mut entries);
            entries
        });
        Some(found)
    } else {
        None
    };
    Some(Look { folder, entries })
}

/// Puts a change into the queue. Returns its number.
pub fn start(change: Change) -> Result<u64, String> {
    crate::session_end::may_start()?;
    let mut work = WORK.lock();
    if work.waiting.len() >= MAX_WAITING {
        return Err("Wait for the other changes first.".into());
    }
    let id = cranos_runtime::lifecycle::allocate_id();
    work.waiting.push_back((id, change));
    ACTIVE.store(true, Ordering::Release);
    Ok(id)
}

/// Asks the running change to stop after its present step.
pub fn stop() {
    STOP.store(true, Ordering::Release);
}

/// Stops the running change and every change that waits.
pub fn stop_all() {
    let mut work = WORK.lock();
    let mut waiting = core::mem::take(&mut work.waiting);
    if !waiting.is_empty() {
        work.stopped.append(&mut waiting);
        ACTIVE.store(true, Ordering::Release);
    }
    drop(work);
    stop();
}

/// True while a change runs or waits. A stopped copy runs until its unfinished files are gone.
pub fn is_busy() -> bool {
    if !ACTIVE.load(Ordering::Acquire) {
        return false;
    }
    let work = WORK.lock();
    work.running.is_some() || !work.waiting.is_empty()
}

/// Asks for a look at a folder. The last question wins.
pub fn ask_look(folder: Place, entries: bool) {
    let mut work = WORK.lock();
    let entries = entries
        || work
            .look_next
            .as_ref()
            .is_some_and(|(next, entries)| *entries && *next == folder);
    work.look_next = Some((folder, entries));
    ACTIVE.store(true, Ordering::Release);
}

/// True when the service holds the volume and nobody looked at it yet.
pub fn wants_look(vol: &str) -> bool {
    let Some((generation, _)) = bridge::active_service_vol(vol) else {
        return false;
    };
    let work = WORK.lock();
    work.looking.is_none()
        && work.look_next.is_none()
        && !work
            .known
            .iter()
            .any(|known| known.vol == vol && known.generation == generation)
}

/// Forgets a look that failed or that closed the volume, so the next one can open it.
pub fn look_again(vol: &str) {
    WORK.lock()
        .known
        .retain(|known| known.vol != vol || known.survey.is_ok());
}

pub fn running() -> Option<Running> {
    if !ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    let work = WORK.lock();
    let (id, change, _) = work.running.as_ref()?;
    Some(Running {
        id: *id,
        doing: change.doing(),
        progress: PROGRESS.lock().clone(),
    })
}

/// One step of the work. The main loop calls it in every pass.
pub struct Step {
    pub busy: bool,
    pub ended: Option<Report>,
    pub look: Option<Look>,
}

pub fn poll() -> Step {
    if !ACTIVE.load(Ordering::Acquire) {
        return Step {
            busy: false,
            ended: None,
            look: None,
        };
    }
    let next = {
        let mut work = WORK.lock();
        if work.running.is_none() {
            work.waiting.pop_front()
        } else {
            None
        }
    };
    if let Some((id, change)) = next {
        STOP.store(false, Ordering::Release);
        *PROGRESS.lock() = Progress::default();
        let job = change.clone();
        let started = CHANGE_JOB.lock().start(|| (id, self::work(job)));
        if let Ok(receipt) = started {
            WORK.lock().running = Some((id, change, receipt));
        }
    }
    let next = {
        let mut work = WORK.lock();
        if work.looking.is_none() {
            work.look_next.take()
        } else {
            None
        }
    };
    if let Some((folder, entries)) = next {
        let id = cranos_runtime::lifecycle::allocate_id();
        let started = LOOK_JOB.lock().start(|| (id, look(folder, entries)));
        WORK.lock().looking = started.ok();
    }

    // The jobs lock WORK, so nothing holds it during their steps.
    CHANGE_JOB.lock().tick(crate::cpu::now_nanos);
    LOOK_JOB.lock().tick(crate::cpu::now_nanos);

    let mut work = WORK.lock();
    let result = work
        .running
        .as_ref()
        .and_then(|(_, _, receipt)| receipt.result().cloned());
    let ended = match result {
        Some(result) => work
            .running
            .take()
            .map(|(id, change, _)| Report { id, change, result }),
        None => work.stopped.pop_front().map(|(id, change)| Report {
            id,
            change,
            result: Err("Stopped".into()),
        }),
    };
    if let Some(report) = &ended {
        if work.reports.len() >= MAX_REPORTS {
            work.reports.pop_front();
        }
        work.reports.push_back(report.clone());
    }
    let look = work
        .looking
        .as_ref()
        .and_then(|receipt| receipt.result().cloned());
    if look.is_some() {
        work.looking = None;
    }
    let busy = work.running.is_some()
        || work.looking.is_some()
        || !work.waiting.is_empty()
        || !work.stopped.is_empty();
    ACTIVE.store(busy || work.look_next.is_some(), Ordering::Release);
    Step {
        busy,
        ended,
        look: look.flatten(),
    }
}

fn access(vol: &str) -> Access {
    let parts = bridge::partitions();
    let Some(part) = parts.iter().find(|part| part.vol == vol) else {
        return Access::Closed(rules::closed_place(vol));
    };
    let ready = bridge::is_ready_for(&part.vol);
    rules::access(facts(part, ready))
}

fn closed_text(vol: &str, why: &str) -> String {
    crate::sticks::read_only(vol).unwrap_or_else(|| why.into())
}

/// Reason why nobody can change files on a volume. `None` means that a change can start. The service
/// starts for it when it does not run.
pub fn closed(vol: &str) -> Option<String> {
    match access(vol) {
        Access::Closed(why) => Some(closed_text(vol, why)),
        Access::Later => None,
        Access::Write => {
            let (now, _) = bridge::active_service_vol(vol)?;
            let work = WORK.lock();
            let known = work
                .known
                .iter()
                .find(|known| known.vol == vol && known.generation == now)?;
            known.survey.as_ref().err().cloned()
        }
    }
}

/// Reason why nobody can rename or move one of these items, as far as CranOS knows it now. Before the
/// first look at a volume only an installed system on it is unknown.
pub fn refusal(places: &[Place]) -> Option<String> {
    let first = places.first()?;
    let survey = known(first.vol()).unwrap_or_default();
    let claims = claims();
    places
        .iter()
        .find_map(|place| rules::refusal(&survey, &claims, place))
}

/// Reason why nobody can make an entry in this folder.
pub fn refuses_new(folder: &Place) -> Option<String> {
    rules::refuses_new(&known(folder.vol()).unwrap_or_default(), folder)
}

fn known(vol: &str) -> Option<Survey> {
    WORK.lock()
        .known
        .iter()
        .find(|known| known.vol == vol)?
        .survey
        .clone()
        .ok()
}

fn has_known_survey(vol: &str) -> bool {
    WORK.lock()
        .known
        .iter()
        .find(|known| known.vol == vol)
        .is_some_and(|known| known.survey.is_ok())
}

/// Local time for the Trash, as other Linux desktops write it.
pub fn date() -> String {
    let now = crate::local_time::now().unwrap_or_else(|| DateTime::from_unix(0));
    let mut out = String::with_capacity(19);
    write_iso_datetime_into(now, &mut out);
    out
}

/// Runs a request of the desktop API with the checks of the window. `op` is a change, `status` with
/// the `id` of a change, `stop`, or `access` with a path. The answer to `access` has `checked: false`
/// until CranOS has looked at the volume. A change always looks first.
pub fn api(payload: &str) -> Result<String, String> {
    let json = scan_file_ops_api_json(payload)?;
    let op = json.op_cow();
    match op.as_ref() {
        "status" => {
            let id = json.id().ok_or("status needs the id of a change")?;
            status(id).ok_or_else(|| {
                let mut msg = String::with_capacity(52);
                write_file_ops_unknown_change_err_into(&mut msg, id);
                msg
            })
        }
        "stop" => {
            stop();
            let mut out = String::with_capacity(16);
            append_file_ops_ok_json_into(&mut out);
            Ok(out)
        }
        "access" => {
            let mut places = Vec::with_capacity(json.paths_capacity_hint());
            let mut parse_err: Option<String> = None;
            let saw_any = json.for_each_path(|path| match Place::parse(path.as_ref()) {
                Ok(place) => {
                    places.push(place);
                    true
                }
                Err(why) => {
                    parse_err = Some(why);
                    false
                }
            });
            if !saw_any {
                return Err("access needs a path".into());
            }
            let (why, checked) = match parse_err {
                None => {
                    let vol = places[0].vol();
                    if wants_look(vol) {
                        ask_look(Place::root(vol), false);
                    }
                    (
                        closed(vol).or_else(|| refusal(&places)),
                        has_known_survey(vol),
                    )
                }
                Some(why) => (Some(why), true),
            };
            let mut out = String::with_capacity(64 + why.as_deref().map_or(0, str::len));
            append_file_ops_access_json_into(
                &mut out,
                why.is_none(),
                why.as_deref(),
                checked || why.is_some(),
            );
            Ok(out)
        }
        _ => {
            let mut paths = Vec::new();
            json.collect_paths_into(&mut paths);
            let ask = Ask {
                op: op.into_owned(),
                paths,
                name: json.name_owned(),
                confirm: json.confirm(),
                to: json.to_owned(),
                clash: json.clash_owned(),
            };
            let change = ask.change(date())?;
            let id = start(change)?;
            let mut out = String::with_capacity(32);
            append_file_ops_started_json_into(&mut out, id);
            Ok(out)
        }
    }
}

fn status(id: u64) -> Option<String> {
    let work = WORK.lock();
    if let Some(report) = work.reports.iter().find(|report| report.id == id) {
        return Some(match &report.result {
            Ok(done) => {
                // With names in `asks` the change did nothing. A new one needs the answer in `clash`.
                let cap = 96
                    + done.message.len()
                    + done
                        .places
                        .iter()
                        .map(|p| p.vol().len() + p.path().len() + 4)
                        .sum::<usize>()
                    + done.asks.iter().map(|a| a.len() + 4).sum::<usize>();
                let mut out = String::with_capacity(cap);
                append_file_ops_status_done_json_into(
                    &mut out,
                    id,
                    &done.message,
                    &done.places,
                    &done.asks,
                );
                out
            }
            Err(why) => {
                let mut out = String::with_capacity(56 + why.len());
                append_file_ops_status_failed_json_into(&mut out, id, why);
                out
            }
        });
    }
    if work
        .running
        .as_ref()
        .is_some_and(|(running, ..)| *running == id)
    {
        let mut out = String::with_capacity(192);
        let progress = PROGRESS.lock();
        append_file_ops_status_runs_json_into(
            &mut out,
            id,
            progress.done,
            &progress.name,
            progress.bytes,
            progress.all,
        );
        return Some(out);
    }
    work.waiting
        .iter()
        .chain(&work.stopped)
        .any(|(waiting, _)| *waiting == id)
        .then(|| {
            let mut out = String::with_capacity(48);
            append_file_ops_status_waits_json_into(&mut out, id);
            out
        })
}
