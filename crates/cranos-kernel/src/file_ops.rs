//! Changes of files for the Files window and the desktop API.
//!
//! `cranos_runtime::file_ops` holds the rules and the steps. This module sends the requests to
//! `storage-service`. A change is a job of the main loop, so the desktop does not wait for a disk.
//! One change runs at a time. The others wait in a queue.

use alloc::collections::VecDeque;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::file_ops::rules::{self, Access, Hiberfile, Partition, Stick};
use cranos_runtime::file_ops::{self as ops, Ask, Change, Claim, Done, Fault, Place, Progress, Request, Storage, Survey, Volume};
use cranos_runtime::storage_rpc::VfsMessage;
use cranos_runtime::sticks::is_stick;
use cranos_runtime::storage_service::FsKind;
use cranos_runtime::time_zone::DateTime;
use cranos_runtime::app_model::DEFAULT_WIN11_IMAGE_PATH;
use cranos_runtime::vfs_bridge::{STATUS_EIO, STATUS_EROFS, STATUS_OK};

use crate::build_job::{Receipt, Slot};
use crate::ext4::FsDirEntry;
use crate::storage_bridge as bridge;
use crate::sync::SpinMutex;

/// The driver sees an empty port in this time.
const PULL_NS: u64 = 1_000_000_000;
/// Changes that wait for the running one.
const MAX_WAITING: usize = 32;
/// Results that a caller of the desktop API can still read.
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
    /// Changes that end without a start.
    stopped: VecDeque<(u64, Change)>,
    running: Option<(u64, Change, Receipt<Outcome>)>,
    reports: VecDeque<Report>,
    /// Folder that the window wants to see, and whether it needs the entries.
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
static STOP: AtomicBool = AtomicBool::new(false);
static PROGRESS: SpinMutex<Progress> = SpinMutex::new(Progress { done: 0, name: String::new(), bytes: 0, all: 0 });

/// The disks as `storage-service` holds them.
pub(crate) struct Live {
    /// The run of the service that answered first for each volume.
    runs: SpinMutex<Vec<(String, u64)>>,
    /// The person can stop this work, and its progress is on the screen.
    shown: bool,
}

impl Live {
    pub(crate) fn new(shown: bool) -> Self {
        Self { runs: SpinMutex::new(Vec::new()), shown }
    }

    /// The service can restart between two requests. The new run can name the disks in another
    /// order, so the work ends there.
    fn same_run(&self, vol: &str) -> bool {
        let Some((now, _)) = bridge::active_service_vol(vol) else { return false };
        let mut runs = self.runs.lock();
        if let Some((_, first)) = runs.iter().find(|(known, _)| known == vol) {
            return *first == now;
        }
        runs.push((vol.into(), now));
        true
    }
}

/// A stick that a person pulled out, or whose file service ended, has a text of its own. The disk
/// at the other end of a copy still answers then, so the copy can clean up there.
fn gone(vol: &str) -> Option<Fault> {
    is_stick(vol).then(|| crate::sticks::why_gone(vol)).flatten().map(Fault::Refused)
}

impl Storage for Live {
    fn call(&self, request: Request) -> impl Future<Output = Result<VfsMessage, Fault>> + Send {
        async move {
            if !self.same_run(&request.vol) {
                return Err(gone(&request.vol).unwrap_or(Fault::Lost));
            }
            let Request { vol, write, op, arg0, arg1, aux0, aux1, payload } = request;
            match bridge::execute_vfs2_rpc_async(&vol, write, op, arg0, arg1, aux0, aux1, payload).await {
                Ok(reply) if reply.status == STATUS_OK => Ok(reply),
                Ok(reply) => {
                    // The last read of a stick can fail before CranOS sees that the port is empty.
                    let end = crate::cpu::now_nanos() + PULL_NS;
                    while reply.status == STATUS_EIO && is_stick(&vol) && gone(&vol).is_none() && crate::cpu::now_nanos() < end {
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
    }

    fn volumes(&self) -> Vec<Volume> {
        volumes(true)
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

/// Facts for the rules about one partition.
fn facts<'a>(part: &'a bridge::LivePartitionStatus, ready: bool) -> Partition<'a> {
    let stick = is_stick(&part.vol);
    Partition {
        stick,
        fs: rules::kind_of(&part.fs),
        boot: part.esp,
        owner: part.owner,
        rw: part.rw,
        writable_disk: if stick { crate::sticks::closed(&part.vol).is_none() } else { crate::block::is_writable(part.disk) },
        service_runs: ready,
        service_can_run: ready || crate::svm::is_supported(),
        service_keeps_inside: bridge::requests_stay_inside(&part.vol),
        linux_sleeps: bridge::LEASES.lock().linux_is_asleep,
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

/// The partitions that the storage service can open. `sleep` reads the hibernation files of the NTFS
/// volumes that the service does not hold.
pub(crate) fn volumes(sleep: bool) -> Vec<Volume> {
    bridge::partitions()
        .into_iter()
        .map(|part| {
            let ready = bridge::is_ready_for(&part.vol);
            let fs = rules::kind_of(&part.fs);
            let mounted = ready && bridge::active_service_vol(&part.vol).is_some();
            let stick = is_stick(&part.vol).then(|| Stick {
                disk: part.disk,
                allowed: crate::sticks::is_allowed(&part.vol),
                linux_sleeps: bridge::linux_is_asleep(),
            });
            let hiberfile = match stick {
                Some(_) => Hiberfile::Later,
                None if sleep && fs == FsKind::Ntfs && !mounted => hiberfile(part.disk, part.part),
                None => Hiberfile::Unknown,
            };
            Volume {
                access: rules::access(facts(&part, ready)),
                mounted,
                hiberfile,
                stick,
                name: part.vol,
                fs,
            }
        })
        .collect()
}

/// Reads the start of the hibernation file with the reader of CranOS.
fn hiberfile(disk: usize, part: usize) -> Hiberfile {
    let Some(index) = crate::ntfs::volume_at(disk, part) else { return Hiberfile::Unknown };
    let root = format!("/ntfs{index}/");
    let Ok(entries) = crate::ntfs::list_dir(&root) else { return Hiberfile::Unknown };
    let Some(entry) = entries.iter().find(|entry| entry.name.eq_ignore_ascii_case(rules::HIBERFILE)) else {
        return Hiberfile::Missing;
    };
    match crate::ntfs::read_file_range(&format!("{root}{}", entry.name), 0, rules::HIBERFILE_BYTES) {
        Ok((start, size)) => Hiberfile::Found(size, start),
        Err(_) => Hiberfile::Unknown,
    }
}

/// The paths that running programs have, with the names of the programs.
fn used_paths() -> Vec<(String, crate::vfs_ro::GuestPath)> {
    let programs = crate::live_window::catalog();
    let labels: Vec<_> = programs
        .iter()
        .enumerate()
        .filter_map(|(index, entry)| Some((crate::live_window::running_binding_for_app(index)?, entry.label.as_str())))
        .collect();
    crate::vfs_ro::guest_paths()
        .into_iter()
        .map(|used| (labels.iter().find(|(id, _)| *id == used.id).map_or("A program", |(_, label)| label).into(), used))
        .collect()
}

/// The name of a running program that has a file or a folder on one of these volumes. `writes`: only
/// a program that can change it.
pub fn user_of(vols: &[String], writes: bool) -> Option<String> {
    let used = used_paths().into_iter().find(|(_, used)| vols.contains(&used.vol) && (used.writable || !writes));
    used.map(|(label, _)| label)
}

/// Files and folders that a setting names or a running program uses.
fn claims() -> Vec<Claim> {
    let parts = bridge::snapshot_status().partitions;
    let vols: Vec<&str> = parts.iter().map(|part| part.vol.as_str()).collect();
    let mut out = Vec::new();
    for (index, entry) in crate::live_window::catalog().iter().enumerate() {
        let folders = entry.home_dir.iter().map(String::as_str).chain(entry.mounts.iter().map(|mount| mount.host_path.as_str()));
        out.extend(rules::needs(&entry.label, crate::live_window::is_in_use(index), entry.image(), folders, &vols));
    }
    for profile in crate::system_config::profiles() {
        let folders = profile.home_dir.iter().map(String::as_str).chain(profile.mounts.iter().map(|mount| mount.host_path.as_str()));
        out.extend(rules::needs(&profile.label, false, &profile.image, folders, &vols));
    }
    // A program can also have a single file open that the person handed to it.
    for (label, used) in used_paths().into_iter().filter(|(_, used)| used.writable) {
        out.extend(rules::needs(&label, true, "", [format!("/{}{}", used.vol, used.path).as_str()], &[]));
    }
    let windows = "Windows";
    out.extend(rules::needs(windows, false, DEFAULT_WIN11_IMAGE_PATH, [], &vols));
    match crate::svm_uefi::active_backing_mode() {
        Some(cranos_runtime::win_lifecycle::ActiveWindowsBacking::ManagedImage { image_path, .. }) => {
            out.extend(rules::needs(windows, true, &image_path, [], &vols));
        }
        // This Windows reads the partitions of the computer itself.
        Some(_) => out.extend(
            parts
                .iter()
                .filter(|part| rules::kind_of(&part.fs) == FsKind::Ntfs)
                .map(|part| Claim { place: Place::root(&part.vol), label: windows.into(), running: true }),
        ),
        None => {}
    }
    out
}

async fn work(change: Change) -> Outcome {
    // An older look at the disk does not decide here. The change looks again.
    for vol in change.changed_volumes() {
        if let Access::Closed(why) = access(vol) {
            return Err(closed_text(vol, why));
        }
    }
    for vol in change.volumes() {
        bridge::ensure_ready_for(vol).await.map_err(|why| format!("The file service did not start: {why}"))?;
    }
    if let Some(asks) = open_sticks(&change).await? {
        return Ok(asks);
    }
    // The first look at the volume in this change checks the running service again.
    ops::run(&Live::new(true), &change).await
}

/// Opens the sticks of this change for writing. The answer has a question when a system on another
/// disk sleeps. The stick has no changed byte then.
async fn open_sticks(change: &Change) -> Result<Option<Done>, String> {
    let sticks: Vec<&str> = change.changed_volumes().into_iter().filter(|vol| is_stick(vol)).collect();
    if sticks.is_empty() {
        return Ok(None);
    }
    bridge::look_before_stick();
    // Windows can sleep on a stick too. Its hibernation file tells that after the volume is open.
    for part in bridge::partitions().into_iter().filter(|part| is_stick(&part.vol) && rules::kind_of(&part.fs) == FsKind::Ntfs) {
        if let Err(why) = crate::sticks::open(&part.vol).await {
            crate::kprintln!("[files] {} did not open for a look: {why}", part.vol);
        }
    }
    let asks = ops::question(&Live::new(true), change).await?;
    if asks.is_some() {
        return Ok(asks);
    }
    for vol in &sticks {
        crate::sticks::check_protection(vol).await?;
    }
    for vol in sticks {
        crate::sticks::open_for_changes(vol).await?;
    }
    Ok(None)
}

/// Reads a folder and the facts that decide which commands are free.
async fn look(folder: Place, entries: bool) -> Option<Look> {
    let vol = folder.vol();
    let (generation, _) = bridge::active_service_vol(vol)?;
    let live = Live::new(false);
    let survey = ops::look(&live, vol).await;
    if bridge::active_service_vol(vol).is_some_and(|(now, _)| now == generation) {
        let mut work = WORK.lock();
        work.known.retain(|known| known.vol != vol);
        work.known.push(Known { vol: vol.into(), generation, survey });
    }
    let entries = if entries {
        let found = ops::list(&live, &folder).await.map(|found| {
            let mut entries: Vec<FsDirEntry> = found
                .into_iter()
                .filter(|entry| !crate::wifi::is_restricted_secret_path(&entry.name))
                .map(|entry| FsDirEntry { name: entry.name, inode: 0, is_dir: entry.is_dir, size: entry.size })
                .collect();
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
    work.stopped.append(&mut waiting);
    drop(work);
    stop();
}

/// True while a change runs or waits. A stopped copy runs until its unfinished files are gone.
pub fn is_busy() -> bool {
    let work = WORK.lock();
    work.running.is_some() || !work.waiting.is_empty()
}

/// Asks for a look at a folder. The last question wins.
pub fn ask_look(folder: Place, entries: bool) {
    let mut work = WORK.lock();
    let entries = entries || work.look_next.as_ref().is_some_and(|(next, entries)| *entries && *next == folder);
    work.look_next = Some((folder, entries));
}

/// True when the service holds the volume and nobody looked at it yet.
pub fn wants_look(vol: &str) -> bool {
    let Some((generation, _)) = bridge::active_service_vol(vol) else { return false };
    let work = WORK.lock();
    work.looking.is_none()
        && work.look_next.is_none()
        && !work.known.iter().any(|known| known.vol == vol && known.generation == generation)
}

/// Forgets a look that failed or that closed the volume, so the next one can open it.
pub fn look_again(vol: &str) {
    WORK.lock().known.retain(|known| known.vol != vol || known.survey.is_ok());
}

/// True while a change works on one of these volumes or waits for it.
pub fn works_on(vols: &[String]) -> bool {
    let work = WORK.lock();
    let changes = work.running.iter().map(|(_, change, _)| change).chain(work.waiting.iter().map(|(_, change)| change));
    changes.into_iter().any(|change| change.volumes().iter().any(|vol| vols.iter().any(|other| other == vol)))
}

pub fn running() -> Option<Running> {
    let work = WORK.lock();
    let (id, change, _) = work.running.as_ref()?;
    Some(Running { id: *id, doing: change.doing(), progress: PROGRESS.lock().clone() })
}

/// One step of the work. The main loop calls it in every pass.
pub struct Step {
    pub busy: bool,
    pub ended: Option<Report>,
    pub look: Option<Look>,
}

pub fn poll() -> Step {
    let next = {
        let mut work = WORK.lock();
        if work.running.is_none() { work.waiting.pop_front() } else { None }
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
        if work.looking.is_none() { work.look_next.take() } else { None }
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
    let result = work.running.as_ref().and_then(|(_, _, receipt)| receipt.result().cloned());
    let ended = match result {
        Some(result) => work.running.take().map(|(id, change, _)| Report { id, change, result }),
        None => work.stopped.pop_front().map(|(id, change)| Report { id, change, result: Err("Stopped".into()) }),
    };
    if let Some(report) = &ended {
        if work.reports.len() >= MAX_REPORTS {
            work.reports.pop_front();
        }
        work.reports.push_back(report.clone());
    }
    let look = work.looking.as_ref().and_then(|receipt| receipt.result().cloned());
    if look.is_some() {
        work.looking = None;
    }
    let busy = work.running.is_some() || work.looking.is_some() || !work.waiting.is_empty() || !work.stopped.is_empty();
    Step { busy, ended, look: look.flatten() }
}

/// Who can write to a volume now.
fn access(vol: &str) -> Access {
    volumes(false).into_iter().find(|volume| volume.name == vol).map_or(Access::Closed(rules::closed_place(vol)), |volume| volume.access)
}

/// A person knows a stick by its name.
fn closed_text(vol: &str, why: &str) -> String {
    crate::sticks::closed(vol).unwrap_or_else(|| why.into())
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
            let known = work.known.iter().find(|known| known.vol == vol && known.generation == now)?;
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
    places.iter().find_map(|place| rules::refusal(&survey, &claims, place))
}

/// Reason why nobody can make an entry in this folder.
pub fn refuses_new(folder: &Place) -> Option<String> {
    rules::refuses_new(&known(folder.vol()).unwrap_or_default(), folder)
}

fn known(vol: &str) -> Option<Survey> {
    WORK.lock().known.iter().find(|known| known.vol == vol)?.survey.clone().ok()
}

/// Local time for the Trash, as other Linux desktops write it.
pub fn date() -> String {
    let now = crate::local_time::now().unwrap_or_else(|| DateTime::from_unix(0));
    format!("{:04}-{:02}-{:02}T{:02}:{:02}:{:02}", now.year, now.month, now.day, now.hour, now.minute, now.second)
}

/// Runs a request of the desktop API with the checks of the window. `op` is a change, `status` with
/// the `id` of a change, `stop`, or `access` with a path. The answer to `access` has `checked: false`
/// until CranOS has looked at the volume. A change always looks first.
pub fn api(payload: &str) -> Result<serde_json::Value, String> {
    let json: serde_json::Value = serde_json::from_str(payload).map_err(|_| "The request is not JSON")?;
    let text = |key: &str| json[key].as_str().map(String::from);
    let mut paths: Vec<String> = json["paths"].as_array().into_iter().flatten().filter_map(|path| path.as_str().map(String::from)).collect();
    paths.extend(text("path"));
    let op = text("op").unwrap_or_default();
    match op.as_str() {
        "status" => {
            let id = json["id"].as_u64().ok_or("status needs the id of a change")?;
            status(id).ok_or_else(|| format!("CranOS does not know the change {id}"))
        }
        "stop" => {
            stop();
            Ok(serde_json::json!({ "ok": true }))
        }
        "access" => {
            if paths.is_empty() {
                return Err("access needs a path".into());
            }
            let (why, checked) = match paths.iter().map(|path| Place::parse(path)).collect::<Result<Vec<_>, _>>() {
                Ok(places) => {
                    let vol = places[0].vol();
                    if wants_look(vol) {
                        ask_look(Place::root(vol), false);
                    }
                    (closed(vol).or_else(|| refusal(&places)), known(vol).is_some())
                }
                Err(why) => (Some(why), true),
            };
            Ok(serde_json::json!({ "ok": true, "writable": why.is_none(), "reason": why, "checked": checked || why.is_some() }))
        }
        _ => {
            let ask = Ask { op, paths, name: text("name"), confirm: json["confirm"] == true, to: text("to"), clash: text("clash") };
            let change = ask.change(date())?;
            Ok(serde_json::json!({ "ok": true, "id": start(change)? }))
        }
    }
}

fn status(id: u64) -> Option<serde_json::Value> {
    let work = WORK.lock();
    let state = |state: &str| serde_json::json!({ "ok": true, "id": id, "state": state });
    if let Some(report) = work.reports.iter().find(|report| report.id == id) {
        return Some(match &report.result {
            Ok(done) => {
                let places: Vec<String> = done.places.iter().map(Place::shown).collect();
                // With names in `asks` the change did nothing. A new one needs the answer in `clash`.
                // With a volume in `allow` it needs the op `allow` for this stick first.
                let state = if done.allow.is_some() { "allow" } else if done.asks.is_empty() { "done" } else { "asks" };
                serde_json::json!({
                    "ok": true, "id": id, "state": state, "message": done.message, "places": places, "asks": done.asks, "allow": done.allow,
                })
            }
            Err(why) => serde_json::json!({ "ok": true, "id": id, "state": "failed", "message": why }),
        });
    }
    if work.running.as_ref().is_some_and(|(running, ..)| *running == id) {
        let progress = PROGRESS.lock().clone();
        return Some(serde_json::json!({
            "ok": true, "id": id, "state": "runs", "done": progress.done, "item": progress.name,
            "bytes": progress.bytes, "all_bytes": progress.all,
        }));
    }
    work.waiting.iter().chain(&work.stopped).any(|(waiting, _)| *waiting == id).then(|| state("waits"))
}
