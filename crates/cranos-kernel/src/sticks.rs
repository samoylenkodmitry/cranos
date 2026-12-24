//! USB sticks for Files and programs. `cranos_runtime::sticks` has the rules, and
//! `cranos_runtime::stick` finds the volumes.
//!
//! Each open stick has a storage guest of its own. The guest gets only the blocks of its stick: no
//! network, no window and no other disk. So a broken file system on a foreign stick can stop only
//! this guest.
use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicU32, Ordering};
use core::task::{Context, Poll, Waker};

use cranos_runtime::session_end::Disks;
use cranos_runtime::stick::{self, Blocks, Found};
use cranos_runtime::sticks::{End, InUse, Row, StartDisk, Step, Sticks};
use cranos_runtime::storage_service::PartitionDesc;

use crate::storage_bridge::{self as bridge, LEASES};
use crate::sync::SpinMutex;
use crate::xhci;

/// The guest of a stick says in this time which volumes it opened.
const START_NS: u64 = 25_000_000_000;
const SLOW: &str = "The stick did not open in time. The computer can be busy. Open it again, or pull it out and plug it in again.";
/// A stick from the first time after the start can be the one that CranOS started from. A slow stick
/// needs some seconds before it answers.
const FIRST_NS: u64 = 60_000_000_000;
const NOT_SAFE: &str = "The stick did not confirm the last changes, so they can be missing on it. Copy them again.";
const UNREADABLE: &str = "CranOS cannot read this volume. It can be damaged. Check it on the computer that wrote it.";

type Job<T> = Pin<Box<dyn Future<Output = T> + Send>>;

/// CranOS looks for the volumes of a stick.
struct Look {
    number: usize,
    product: String,
    size: u64,
    work: Job<Option<Found>>,
}

struct Work {
    sticks: Sticks,
    /// The disks that have a look or had one. A number never comes back.
    known: Vec<usize>,
    looks: Vec<Look>,
    /// The disks from the start of CranOS. They are here after the first pass.
    quiet: Vec<usize>,
    started: bool,
    /// The rows of the last pass.
    shown: Vec<Row>,
}

static WORK: SpinMutex<Work> = SpinMutex::new(Work {
    sticks: Sticks::new(),
    known: Vec::new(),
    looks: Vec::new(),
    quiet: Vec::new(),
    started: false,
    shown: Vec::new(),
});
/// Counts the changes of the rows.
static REVISION: AtomicU32 = AtomicU32::new(0);
/// What a person started: an eject, or the start of a guest over the desktop API.
static JOBS: SpinMutex<Vec<Job<()>>> = SpinMutex::new(Vec::new());
/// The last eject of the sticks, see [`begin_last_eject`].
static LAST: SpinMutex<Option<Vec<Last>>> = SpinMutex::new(None);

struct Last {
    number: usize,
    title: String,
    /// `None`: the stick still saves.
    end: Option<Result<(), String>>,
}

/// Waits for the end of a request to a stick.
async fn answer(reply: xhci::Reply) -> Option<Vec<u8>> {
    loop {
        if let Some(outcome) = reply.take() {
            return outcome.ok();
        }
        cranos_runtime::checkpoint().await;
    }
}

/// The blocks of the stick with this number.
struct Disk(usize);

impl Blocks for Disk {
    fn read(&self, offset: u64, len: usize) -> impl Future<Output = Option<Vec<u8>>> {
        answer(xhci::read(self.0, offset, len))
    }
}

fn say(text: String) {
    crate::kprintln!("[sticks] {text}");
    crate::zygote_bridge::set_notice(text);
}

/// Runs in each pass of the main loop. Returns true when the rows changed.
pub fn poll() -> bool {
    let mut jobs = core::mem::take(&mut *JOBS.lock());
    jobs.retain_mut(|job| job.as_mut().poll(&mut Context::from_waker(Waker::noop())).is_pending());
    JOBS.lock().append(&mut jobs);
    look();
    let mut work = WORK.lock();
    let rows = work.sticks.rows();
    let changed = rows != work.shown;
    if changed {
        work.shown = rows;
        REVISION.fetch_add(1, Ordering::Relaxed);
    }
    changed
}

/// A window shows other rows when this number changes.
pub fn revision() -> u32 {
    REVISION.load(Ordering::Relaxed)
}

/// Returns true while CranOS looks at a new stick or does a job of a person.
pub fn is_busy() -> bool {
    !JOBS.lock().is_empty() || !WORK.lock().looks.is_empty()
}

/// Looks for new sticks and for sticks that are gone.
fn look() {
    let mut work = WORK.lock();
    let started = core::mem::replace(&mut work.started, true);
    if xhci::attached_count() == 0 && work.known.is_empty() && work.sticks.is_empty() {
        return;
    }
    if !started {
        work.sticks.set_start(crate::boot_slots::start_disk());
    }
    drop_gone(&mut work);
    for place in work.sticks.unwanted() {
        bridge::stick_service(place).disconnect();
    }
    for number in xhci::numbers() {
        if !work.known.contains(&number)
            && let Some(disk) = xhci::disk_info(number)
        {
            let size = disk.total_sectors.saturating_mul(disk.sector_size as u64);
            let look = Box::pin(async move {
                stick::look(&Disk(number), disk.sector_size, size, crate::boot_slots::hibernate_location()).await
            });
            work.known.push(number);
            work.looks.push(Look { number, product: disk.vendor_product, size, work: look });
            if !started {
                // Nobody waits for a message about a stick that was there before CranOS.
                work.quiet.push(number);
            }
        }
    }
    let mut done = Vec::new();
    work.looks.retain_mut(|look| {
        let Poll::Ready(found) = look.work.as_mut().poll(&mut Context::from_waker(Waker::noop())) else { return true };
        done.push((look.number, core::mem::take(&mut look.product), look.size, found));
        false
    });
    for (number, product, size, found) in done {
        let speaks = !work.quiet.contains(&number);
        add(&mut work.sticks, number, product.trim(), size, found, speaks);
    }
}

fn drop_gone(work: &mut Work) {
    let there = |number: usize| xhci::disk_info(number).is_some();
    work.known.retain(|number| there(*number));
    work.looks.retain(|look| there(look.number));
    let gone = work.sticks.keep(there);
    for stick in gone {
        LEASES.lock().remove_disk(crate::block::usb_disk(stick.number));
        crate::kprintln!("[sticks] usb disk {} is gone", stick.number);
        if let Some(loss) = stick.loss {
            say(loss);
        }
    }
}

fn add(sticks: &mut Sticks, number: usize, product: &str, size: u64, found: Option<Found>, speaks: bool) {
    let Some(found) = found else {
        say(format!("CranOS cannot read the USB stick {product}."));
        return;
    };
    if found.volumes.is_empty() && speaks {
        say(format!("The USB stick {product} has no volume that CranOS can open."));
    }
    let disk = crate::block::usb_disk(number);
    let sector_size = xhci::disk_info(number).map_or(512, |info| info.sector_size);
    let from_start = !speaks || crate::cpu::now_nanos() < FIRST_NS;
    let stick = sticks.add(number, size, found, from_start);
    let mut leases = LEASES.lock();
    for named in &stick.volumes {
        let volume = &named.volume;
        crate::kprintln!(
            "[sticks] {} is '{}' ({}, {} MiB) on usb disk {number}, partition {}",
            named.name, named.title, volume.fs.label(), volume.len >> 20, volume.part
        );
        let _ = leases.register_partition(PartitionDesc {
            vol_name: named.name.clone(),
            disk_idx: disk,
            part_num: volume.part,
            byte_start: volume.start,
            byte_len: volume.len,
            sector_size,
            fs_kind: volume.fs,
            is_esp: false,
            // The first change of a person opens the stick again, see [`open_for_changes`].
            writable_backing: false,
            volume_id: volume.id.clone(),
        });
    }
}

/// The volumes of the sticks for a person.
pub fn rows() -> Vec<Row> {
    WORK.lock().sticks.rows()
}

/// The names of the volumes that a guest has open.
pub fn open_volumes() -> Vec<String> {
    rows().into_iter().filter(|row| row.open && bridge::active_service_vol(&row.vol).is_some()).map(|row| row.vol).collect()
}

/// Reason why nobody can change files on this volume of a stick.
pub fn closed(vol: &str) -> Option<String> {
    WORK.lock().sticks.closed(vol)
}

/// Returns true when the person allowed changes although a system on another disk sleeps.
pub fn is_allowed(vol: &str) -> bool {
    WORK.lock().sticks.is_allowed(vol)
}

/// The person allows changes on this stick until it is pulled out.
pub fn allow(vol: &str) -> Result<(), String> {
    WORK.lock().sticks.allow(vol)
}

/// Asks the stick once whether its switch protects it. Returns the reason when it stays closed.
pub async fn check_protection(vol: &str) -> Result<(), String> {
    let number = {
        let work = WORK.lock();
        work.sticks.wants_protection(vol).then(|| work.sticks.find(vol).map(|stick| stick.number)).flatten()
    };
    if let Some(number) = number {
        // A stick that does not know this question has no switch. Its first write tells more.
        let protected = answer(xhci::ask_lock(number)).await.is_some_and(|locked| !locked.is_empty());
        WORK.lock().sticks.set_protected(vol, protected);
    }
    closed(vol).map_or(Ok(()), Err)
}

/// Returns the place of the storage guest that has this volume.
pub fn place(vol: &str) -> Option<usize> {
    WORK.lock().sticks.place(vol).ok()
}

/// Says why this volume has no storage guest. `None` means that it has one.
pub fn why_gone(vol: &str) -> Option<String> {
    WORK.lock().sticks.place(vol).err()
}

/// Opens the stick with this volume for a reader. The desktop goes on meanwhile.
pub async fn open(vol: &str) -> Result<(), String> {
    if bridge::active_service_vol(vol).is_some() {
        return Ok(());
    }
    reach(vol, false).await
}

/// Opens the stick with this volume for the first change of a person. The guest that only reads ends
/// first, so the stick has one user at each moment.
pub async fn open_for_changes(vol: &str) -> Result<(), String> {
    match bridge::active_service_vol(vol) {
        Some((_, true)) => return Ok(()),
        // The guest that only reads ends, so a program that reads from it would get an error.
        Some(_) => {
            let (title, vols) = names(vol)?;
            if let Some(program) = crate::file_ops::user_of(&vols, false) {
                return Err(format!("{program} uses files on {title}. Quit it first. Then CranOS can change files there."));
            }
        }
        None => {}
    }
    reach(vol, true).await?;
    if bridge::active_service_vol(vol).is_some_and(|(_, rw)| rw) {
        return Ok(());
    }
    Err("CranOS can only read this volume. It needs a check on the computer that wrote it.".into())
}

/// The name of the stick with this volume, and the names of all its volumes.
fn names(vol: &str) -> Result<(String, Vec<String>), String> {
    let work = WORK.lock();
    let stick = work.sticks.find(vol).ok_or("The USB stick is not there any more.")?;
    Ok((stick.title(), stick.volumes.iter().map(|named| named.name.clone()).collect()))
}

/// Lets the next guest of this stick write to the volumes that no rule closes.
fn set_writable(number: usize, changes: bool) {
    let work = WORK.lock();
    let Some(stick) = work.sticks.by_number(number) else { return };
    let mut leases = LEASES.lock();
    for named in &stick.volumes {
        leases.set_writable(&named.name, changes && work.sticks.closed(&named.name).is_none());
    }
    if changes {
        xhci::allow_changes(number);
    }
}

async fn reach(vol: &str, changes: bool) -> Result<(), String> {
    loop {
        let step = {
            let sticks = &mut WORK.lock().sticks;
            if changes { sticks.open_for_changes(vol)? } else { sticks.open(vol)? }
        };
        match step {
            Step::Start { place, number, changes } => {
                set_writable(number, changes);
                if let Err(why) = crate::tools::start_stick_service(place, number) {
                    ended(place, End::NotStarted(why.clone()));
                    return Err(why);
                }
                break;
            }
            Step::Wait { .. } => break,
            Step::End { place } => {
                let service = bridge::stick_service(place);
                let result = service.eject_later().await;
                if result.is_err() && !service.is_stopping() {
                    WORK.lock().sticks.keep_open(place);
                    return result;
                }
            }
            // The guest that only reads still ends.
            Step::Later => {}
        }
        cranos_runtime::checkpoint().await;
    }
    let deadline = crate::cpu::now_nanos().saturating_add(START_NS);
    loop {
        // The text says why the stick closed meanwhile.
        let place = WORK.lock().sticks.place(vol)?;
        let service = bridge::stick_service(place);
        service.pump();
        if service.is_ready() {
            if bridge::active_service_vol(vol).is_some() {
                return Ok(());
            }
            if !service.has_volumes() {
                WORK.lock().sticks.close(place, UNREADABLE);
            }
            return Err(UNREADABLE.into());
        }
        if crate::cpu::now_nanos() >= deadline {
            WORK.lock().sticks.close(place, SLOW);
            return Err(SLOW.into());
        }
        cranos_runtime::checkpoint().await;
    }
}

/// The storage guest at this place is gone.
pub fn ended(place: usize, end: End) {
    let text = WORK.lock().sticks.ended(place, end);
    if let Some(text) = text {
        say(text);
    }
}

/// Ejects the stick with this volume. A person can pull it out after the `Ok`.
pub async fn eject(vol: &str) -> Result<(), String> {
    let number = WORK.lock().sticks.find(vol).map(|stick| stick.number);
    let saved = save(vol).await;
    if let Some(number) = number.filter(|_| WORK.lock().sticks.is_ejected(vol)) {
        // A stick without a motor may refuse this.
        let _ = answer(xhci::stop(number)).await;
    }
    saved
}

/// Ends the guest of the stick with this volume. The stick has all changes after the `Ok`.
async fn save(vol: &str) -> Result<(), String> {
    let (number, place) = {
        let sticks = &mut WORK.lock().sticks;
        let place = sticks.eject(vol)?;
        (sticks.find(vol).map(|stick| stick.number), place)
    };
    let mut saved = Ok(());
    if let Some(place) = place {
        let service = bridge::stick_service(place);
        saved = service.eject_later().await;
        if saved.is_err() && !service.is_stopping() {
            WORK.lock().sticks.keep_open(place);
            return saved;
        }
        // The guest still closes its files. The driver has nothing to do after its end.
        while WORK.lock().sticks.place(vol).is_ok() {
            cranos_runtime::checkpoint().await;
        }
    }
    // A stick can keep changes in its own memory until the flush.
    if let Some(number) = number.filter(|number| xhci::may_change(*number))
        && answer(xhci::flush(number)).await.is_none()
    {
        saved = saved.and(Err(NOT_SAFE.into()));
    }
    saved
}

/// The sticks save before a restart. Each one works alone, so a stick without an answer does not hold
/// the others.
pub fn begin_last_eject() {
    let used = WORK.lock().sticks.in_use(xhci::may_change);
    *LAST.lock() = Some(used.iter().map(|stick| Last { number: stick.number, title: stick.title.clone(), end: None }).collect());
    for stick in used {
        JOBS.lock().push(Box::pin(async move {
            let result = save_last(&stick).await;
            let mut last = LAST.lock();
            match last.as_mut().and_then(|last| last.iter_mut().find(|last| last.number == stick.number)) {
                Some(last) => last.end = Some(result),
                None => WORK.lock().sticks.use_again(stick.number),
            }
        }));
    }
}

async fn save_last(stick: &InUse) -> Result<(), String> {
    let begin = crate::cpu::now_nanos();
    loop {
        // The person can eject this stick at the same moment, or its guest still starts.
        let place = {
            let work = WORK.lock();
            if work.sticks.is_ending(&stick.vol) { Err(()) } else { Ok(work.sticks.place(&stick.vol).ok()) }
        };
        match place {
            Ok(None) => break,
            Ok(Some(place)) => {
                let service = bridge::stick_service(place);
                if service.is_ready() {
                    break;
                }
                service.pump();
                if crate::cpu::now_nanos().saturating_sub(begin) >= START_NS {
                    WORK.lock().sticks.close(place, SLOW);
                }
            }
            Err(()) => {}
        }
        cranos_runtime::checkpoint().await;
    }
    let saved = save(&stick.vol).await;
    // A stick that only a reader used has nothing to lose.
    if stick.changes { saved.map_err(|why| format!("{}: {why}", stick.title)) } else { Ok(()) }
}

/// Tells how the last eject of the sticks goes.
pub fn poll_last_eject() -> Disks {
    let last = LAST.lock();
    let Some(last) = last.as_ref() else { return Disks::Clean };
    let saving: Vec<String> = last.iter().filter(|last| last.end.is_none()).map(|last| last.title.clone()).collect();
    if !saving.is_empty() {
        return Disks::SavingOn(saving);
    }
    let faults: Vec<&str> = last.iter().filter_map(|last| last.end.as_ref()?.as_ref().err()).map(String::as_str).collect();
    if faults.is_empty() { Disks::Clean } else { Disks::Failed(faults.join(" ")) }
}

/// Forgets the last eject, because the restart is cancelled. A person can open the sticks again.
pub fn forget_last_eject() {
    let last = LAST.lock().take().unwrap_or_default();
    for last in last.iter().filter(|last| last.end.is_some()) {
        WORK.lock().sticks.use_again(last.number);
    }
}

/// Saves the sticks before a restart that waits for no program. The restart comes after some
/// seconds in every case.
pub fn save_before_restart() {
    const LIMIT_NS: u64 = 10_000_000_000;
    // A fault can stop the computer in the middle of such a part. Nobody unlocks it then.
    if WORK.try_lock().is_none() || JOBS.try_lock().is_none() || LAST.try_lock().is_none() {
        return;
    }
    if WORK.lock().sticks.in_use(xhci::may_change).iter().all(|stick| !stick.changes) {
        return;
    }
    begin_last_eject();
    let begin = crate::cpu::now_nanos();
    while matches!(poll_last_eject(), Disks::SavingOn(_)) && crate::cpu::now_nanos().saturating_sub(begin) < LIMIT_NS {
        xhci::poll_transfers_only();
        poll();
        bridge::pump_left_rpcs();
        core::hint::spin_loop();
    }
}

/// Ejects the stick with this volume and tells the person when it is safe to pull it out.
pub fn start_eject(vol: &str) {
    let Ok((title, vols)) = names(vol) else { return };
    // Both could lose what they still write.
    if let Some(program) = crate::file_ops::user_of(&vols, true) {
        return say(format!("{program} can still change files on {title}. Quit it first, then eject the stick."));
    }
    if crate::file_ops::works_on(&vols) {
        return say(format!("Files still works on {title}. Wait for the end or stop the work, then eject the stick."));
    }
    let vol = String::from(vol);
    JOBS.lock().push(Box::pin(async move {
        say(match eject(&vol).await {
            Ok(()) => format!("You can pull out {title} now."),
            Err(why) => format!("{title}: {why}"),
        });
    }));
}

/// Opens a stick for the desktop API. [`status_json`] tells the result.
fn start_open(vol: &str) {
    let vol = String::from(vol);
    JOBS.lock().push(Box::pin(async move {
        if let Err(why) = open(&vol).await {
            crate::kprintln!("[sticks] {vol} did not open: {why}");
        }
    }));
}

/// Runs a request of the desktop API: `op` is `open`, `eject` or `allow`, `vol` is the name of a volume.
pub fn api(payload: &str) -> Result<(), String> {
    let json: serde_json::Value = serde_json::from_str(payload).map_err(|_| "The request is not JSON")?;
    let vol = json["vol"].as_str().filter(|vol| rows().iter().any(|row| row.vol == *vol)).ok_or("CranOS has no such stick")?;
    match json["op"].as_str() {
        Some("open") => start_open(vol),
        Some("eject") => start_eject(vol),
        Some("allow") => allow(vol)?,
        _ => return Err("op is open, eject or allow".into()),
    }
    Ok(())
}

/// The sticks for the desktop API.
pub fn status_json() -> String {
    let parts = bridge::partitions();
    let sticks: Vec<serde_json::Value> = rows()
        .into_iter()
        .map(|row| {
            let part = parts.iter().find(|part| part.vol == row.vol);
            let ready = bridge::active_service_vol(&row.vol);
            let why = if ready.is_some() { None } else { why_gone(&row.vol) };
            serde_json::json!({
                "vol": row.vol, "title": row.title, "fs": part.map(|part| part.fs.as_str()), "mib": part.map(|part| part.mib),
                "open": row.open, "ends": row.ends, "ready": ready.is_some(), "rw": ready.is_some_and(|(_, rw)| rw), "why": why, "closed": closed(&row.vol),
            })
        })
        .collect();
    serde_json::json!({ "sticks": sticks }).to_string()
}
