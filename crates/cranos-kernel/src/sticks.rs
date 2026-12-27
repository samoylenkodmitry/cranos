//! USB sticks for Files and programs. `cranos_runtime::sticks` has the rules, and
//! `cranos_runtime::stick` finds the volumes.
//!
//! Each open stick has a storage guest of its own. The guest gets only the blocks of its stick: no
//! network, no window and no other disk. So a broken file system on a foreign stick can stop only
//! this guest.
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use core::task::{Context, Poll, Waker};

use cranos_runtime::kernel_apps_bridge_hotpath::StickStatusEntry;
use cranos_runtime::kernel_boot_s3_search_hotpath::{
    StickNotice, SticksApiOp, parse_sticks_api_request, write_stick_notice_into,
};
use cranos_runtime::kernel_prep_bulk_worker_tls_hotpath::write_sticks_status_json_stream_into;
use cranos_runtime::stick::{Blocks, Volume, volumes};
use cranos_runtime::sticks::{End, Row, Step, Sticks};
use cranos_runtime::storage_service::PartitionDesc;

use crate::storage_bridge::{self as bridge, LEASES};
use crate::sync::SpinMutex;
use crate::xhci;

const START_NS: u64 = 25_000_000_000;
const SLOW: &str = "The stick did not open in time. The computer can be busy. Open it again, or pull it out and plug it in again.";
const UNREADABLE: &str =
    "CranOS cannot read this volume. It can be damaged. Check it on the computer that wrote it.";

type Job<T> = Pin<Box<dyn Future<Output = T> + Send>>;

struct Look {
    number: usize,
    product: String,
    work: Job<Option<Vec<Volume>>>,
}

struct Work {
    sticks: Sticks,
    known: Vec<usize>,
    looks: Vec<Look>,
    quiet: Vec<usize>,
    started: bool,
    shown: Vec<Row>,
    // Reused buffers for steady-state zero-alloc polling and departure sweeps.
    scratch_rows: Vec<Row>,
    scratch_gone: Vec<usize>,
    scratch_done: Vec<(usize, String, Option<Vec<Volume>>)>,
}

static WORK: SpinMutex<Work> = SpinMutex::new(Work {
    sticks: Sticks::new(),
    known: Vec::new(),
    looks: Vec::new(),
    quiet: Vec::new(),
    started: false,
    shown: Vec::new(),
    scratch_rows: Vec::new(),
    scratch_gone: Vec::new(),
    scratch_done: Vec::new(),
});
static REVISION: AtomicU32 = AtomicU32::new(0);
static HAS_JOBS: AtomicBool = AtomicBool::new(false);
static HAS_LOOKS: AtomicBool = AtomicBool::new(false);
static JOBS: SpinMutex<Vec<Job<()>>> = SpinMutex::new(Vec::new());

struct Disk(usize);

impl Blocks for Disk {
    fn read(&self, offset: u64, len: usize) -> impl Future<Output = Option<Vec<u8>>> {
        let reply = xhci::read(self.0, offset, len);
        async move {
            loop {
                if let Some(outcome) = reply.take() {
                    return outcome.ok();
                }
                cranos_runtime::checkpoint().await;
            }
        }
    }
}

fn say(text: String) {
    crate::kprintln!("[sticks] {text}");
    crate::zygote_bridge::set_notice(text);
}

/// Runs in each pass of the main loop. Returns true when the rows changed.
pub fn poll() -> bool {
    if HAS_JOBS.load(Ordering::Acquire) {
        let jobs = {
            let mut guard = JOBS.lock();
            if guard.is_empty() {
                HAS_JOBS.store(false, Ordering::Release);
                None
            } else {
                Some(core::mem::take(&mut *guard))
            }
        };
        if let Some(mut jobs) = jobs {
            jobs.retain_mut(|job| {
                job.as_mut()
                    .poll(&mut Context::from_waker(Waker::noop()))
                    .is_pending()
            });
            let mut guard = JOBS.lock();
            if !jobs.is_empty() {
                guard.append(&mut jobs);
            }
            HAS_JOBS.store(!guard.is_empty(), Ordering::Release);
        }
    }
    look();
    let mut work = WORK.lock();
    let Work {
        sticks,
        shown,
        scratch_rows,
        ..
    } = &mut *work;
    sticks.write_rows_into(scratch_rows);
    let changed = scratch_rows != shown;
    if changed {
        core::mem::swap(shown, scratch_rows);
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
    HAS_JOBS.load(Ordering::Acquire) || HAS_LOOKS.load(Ordering::Acquire)
}

fn look() {
    let mut work = WORK.lock();
    let started = core::mem::replace(&mut work.started, true);
    if xhci::attached_count() == 0 && work.known.is_empty() && work.sticks.is_empty() {
        return;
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
            let look =
                Box::pin(async move { volumes(&Disk(number), disk.sector_size, size).await });
            work.known.push(number);
            work.looks.push(Look {
                number,
                product: disk.vendor_product,
                work: look,
            });
            if !started {
                // Nobody waits for a message about a stick that was there before CranOS.
                work.quiet.push(number);
            }
        }
    }
    let Work {
        sticks,
        looks,
        quiet,
        scratch_done,
        ..
    } = &mut *work;
    scratch_done.clear();
    looks.retain_mut(|look| {
        let Poll::Ready(found) = look
            .work
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
        else {
            return true;
        };
        scratch_done.push((look.number, core::mem::take(&mut look.product), found));
        false
    });
    HAS_LOOKS.store(!looks.is_empty(), Ordering::Release);
    for (number, product, found) in scratch_done.drain(..) {
        let speaks = !quiet.contains(&number);
        add(sticks, number, product.trim(), found, speaks);
    }
}

fn drop_gone(work: &mut Work) {
    let there = |number: usize| xhci::disk_info(number).is_some();
    work.known.retain(|number| there(*number));
    work.looks.retain(|look| there(look.number));
    work.sticks.keep_into(there, &mut work.scratch_gone);
    for &number in &work.scratch_gone {
        LEASES.lock().remove_disk(crate::block::usb_disk(number));
        crate::kprintln!("[sticks] usb disk {number} is gone");
    }
}

fn add(
    sticks: &mut Sticks,
    number: usize,
    product: &str,
    found: Option<Vec<Volume>>,
    speaks: bool,
) {
    let Some(volumes) = found else {
        let mut msg = String::with_capacity(40 + product.len());
        write_stick_notice_into(&mut msg, StickNotice::Unreadable { product });
        say(msg);
        return;
    };
    if volumes.is_empty() && speaks {
        let mut msg = String::with_capacity(64 + product.len());
        write_stick_notice_into(&mut msg, StickNotice::NoVolume { product });
        say(msg);
    }
    let disk = crate::block::usb_disk(number);
    let sector_size = xhci::disk_info(number).map_or(512, |info| info.sector_size);
    let stick = sticks.add(number, volumes);
    let mut leases = LEASES.lock();
    for named in &stick.volumes {
        let volume = &named.volume;
        crate::kprintln!(
            "[sticks] {} is '{}' ({}, {} MiB) on usb disk {number}, partition {}",
            named.name,
            named.title,
            volume.fs.label(),
            volume.len >> 20,
            volume.part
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
            // The driver for USB disks only reads.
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
    let mut vols = {
        let mut work = WORK.lock();
        let Work {
            sticks,
            scratch_rows,
            ..
        } = &mut *work;
        sticks.write_rows_into(scratch_rows);
        let mut out = Vec::new();
        for row in scratch_rows.iter() {
            if row.open {
                out.push(row.vol.clone());
            }
        }
        out
    };
    vols.retain(|vol| bridge::active_service_vol(vol).is_some());
    vols
}

/// Reason why nobody can change files on this volume of a stick.
pub fn read_only(vol: &str) -> Option<String> {
    WORK.lock().sticks.find(vol)?.read_only(vol)
}

/// Returns the place of the storage guest that has this volume.
pub fn place(vol: &str) -> Option<usize> {
    WORK.lock().sticks.place(vol).ok()
}

/// Says why this volume has no storage guest. `None` means that it has one.
pub fn why_gone(vol: &str) -> Option<String> {
    WORK.lock().sticks.place(vol).err()
}

/// Opens the stick with this volume. The desktop goes on meanwhile.
pub async fn open(vol: &str) -> Result<(), String> {
    if bridge::active_service_vol(vol).is_some() {
        return Ok(());
    }
    let step = WORK.lock().sticks.open(vol)?;
    if let Step::Start { place, number } = step
        && let Err(why) = crate::tools::start_stick_service(place, number)
    {
        ended(place, End::NotStarted(why.clone()));
        return Err(why);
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
    let Some(place) = WORK.lock().sticks.eject(vol)? else {
        return Ok(());
    };
    let result = bridge::stick_service(place).eject_later().await;
    if result.is_err() && !bridge::stick_service(place).is_stopping() {
        WORK.lock().sticks.keep_open(place);
        return result;
    }
    // The guest still closes its files. The driver has nothing to do after its end.
    while WORK.lock().sticks.place(vol).is_ok() {
        cranos_runtime::checkpoint().await;
    }
    result
}

/// Ejects the stick with this volume and tells the person when it is safe to pull it out.
pub fn start_eject(vol: &str) {
    let Some(title) = WORK.lock().sticks.find(vol).map(|stick| stick.title()) else {
        return;
    };
    let vol = String::from(vol);
    let mut jobs = JOBS.lock();
    jobs.push(Box::pin(async move {
        let mut msg = String::with_capacity(32 + title.len());
        match eject(&vol).await {
            Ok(()) => write_stick_notice_into(&mut msg, StickNotice::EjectOk { title: &title }),
            Err(why) => write_stick_notice_into(
                &mut msg,
                StickNotice::EjectErr {
                    title: &title,
                    why: &why,
                },
            ),
        }
        say(msg);
    }));
    HAS_JOBS.store(true, Ordering::Release);
}

fn start_open(vol: &str) {
    let vol = String::from(vol);
    let mut jobs = JOBS.lock();
    jobs.push(Box::pin(async move {
        if let Err(why) = open(&vol).await {
            crate::kprintln!("[sticks] {vol} did not open: {why}");
        }
    }));
    HAS_JOBS.store(true, Ordering::Release);
}

/// Runs a request of the desktop API: `op` is `open` or `eject`, `vol` is the name of a volume.
pub fn api(payload: &str) -> Result<(), String> {
    let req = parse_sticks_api_request(payload, |vol| {
        let mut work = WORK.lock();
        let Work {
            sticks,
            scratch_rows,
            ..
        } = &mut *work;
        sticks.write_rows_into(scratch_rows);
        scratch_rows.iter().any(|row| row.vol == vol)
    })
    .map_err(String::from)?;
    match req.op {
        SticksApiOp::Open => start_open(req.vol.as_ref()),
        SticksApiOp::Eject => start_eject(req.vol.as_ref()),
    }
    Ok(())
}

/// The sticks for the desktop API.
pub fn status_json() -> String {
    let parts = bridge::partitions();
    let all_rows = rows();
    let mut meta: Vec<(bool, bool, Option<String>)> = Vec::with_capacity(all_rows.len());
    let mut needs_why = false;
    for row in &all_rows {
        let ready = bridge::active_service_vol(&row.vol);
        if ready.is_none() {
            needs_why = true;
        }
        meta.push((ready.is_some(), ready.is_some_and(|(_, rw)| rw), None));
    }
    if needs_why {
        let work = WORK.lock();
        for (idx, row) in all_rows.iter().enumerate() {
            if !meta[idx].0 {
                meta[idx].2 = work.sticks.place(&row.vol).err();
            }
        }
    }
    let mut out = String::with_capacity(16 + all_rows.len() * 192);
    write_sticks_status_json_stream_into(
        &mut out,
        all_rows.iter().enumerate().map(|(idx, row)| {
            let part = parts.iter().find(|part| part.vol == row.vol);
            let (ready, rw, ref why) = meta[idx];
            StickStatusEntry {
                vol: &row.vol,
                title: &row.title,
                fs: part.map(|part| part.fs.as_str()),
                mib: part.map(|part| part.mib),
                open: row.open,
                ends: row.ends,
                ready,
                rw,
                why: why.as_deref(),
            }
        }),
    );
    out
}
