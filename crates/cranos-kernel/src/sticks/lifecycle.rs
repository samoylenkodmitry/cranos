use alloc::boxed::Box;
use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_boot_s3_search_hotpath::{StickNotice, write_stick_notice_into};
use cranos_runtime::sticks::{End, Step};

use crate::storage_bridge as bridge;

use super::state::{HAS_JOBS, JOBS, WORK, say};

const START_NS: u64 = 25_000_000_000;
const SLOW: &str = "The stick did not open in time. The computer can be busy. Open it again, or pull it out and plug it in again.";
const UNREADABLE: &str =
    "CranOS cannot read this volume. It can be damaged. Check it on the computer that wrote it.";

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

// Ejects the stick with this volume. A person can pull it out after the `Ok`.
async fn eject(vol: &str) -> Result<(), String> {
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

pub(super) fn start_open(vol: &str) {
    let vol = String::from(vol);
    let mut jobs = JOBS.lock();
    jobs.push(Box::pin(async move {
        if let Err(why) = open(&vol).await {
            crate::kprintln!("[sticks] {vol} did not open: {why}");
        }
    }));
    HAS_JOBS.store(true, Ordering::Release);
}
