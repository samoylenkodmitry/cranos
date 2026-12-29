use super::state::{BOOT, HEALTH, INVALIDATED, active_slot_label, is_busy, poll};
use super::storage::{
    MAX_SLOT_META_WRITE_BYTES, banks_later, describe_later, metadata_later, path, read_image_later,
    replace_file_later,
};
use crate::{fat32, nvme};
use alloc::{string::String, vec::Vec};
use core::future::Future;
use core::pin::pin;
use core::sync::atomic::Ordering;
use core::task::{Context, Poll, Waker};
use cranos_boot_info::slots::*;
use cranos_runtime::kernel_zim_config_hotpath::{
    BootSlotsStatusView, write_boot_slot_armed_json, write_boot_slot_cleared_json,
    write_boot_slot_promoted_json, write_boot_slots_status_json, write_candidate_meta_into,
};

async fn publish_later(bytes: Vec<u8>, image: Image, generation: u64) -> Result<(), String> {
    let records = banks_later().await?;
    let order = newest_first(&records);
    let last = records[order[0]].map_or(0, |s| s.generation);
    if last.checked_add(1) != Some(generation) {
        return Err(String::from("stable generation changed since boot"));
    }
    let mut target = 0;
    for i in order {
        if let Some(old) = records[i] {
            let data = match fat32::read_complete_later(&path(BANKS[i].1)?, MAX_IMAGE).await {
                Ok(bytes) => bytes,
                Err(fat32::NOT_FOUND) => continue,
                Err(e) => return Err(String::from(e)),
            };
            if describe_later(&data).await.ok() == Some(old.image) {
                target = 1 - i;
                break;
            }
        }
    }
    let (record, payload) = BANKS[target];
    replace_file_later(payload, bytes, MAX_IMAGE).await?;
    // Only this last, small write makes the verified copy selectable.
    replace_file_later(
        record,
        Stable { generation, image }.encode().to_vec(),
        MAX_SLOT_META_WRITE_BYTES,
    )
    .await?;
    Ok(())
}

// B may be the sole committed kernel on a pre-upgrade installation. Preserve
// it before replacing it. Refuse a mismatched legacy image instead of blessing it.
async fn preserve_legacy_later() -> Result<(), String> {
    if let Some(raw) = metadata_later(TRIAL_META).await?
        && let Some(meta) = Candidate::decode(&raw)
        && meta.promoted
        && banks_later().await?.iter().all(Option::is_none)
    {
        let (bytes, old) = read_image_later(TRIAL_IMAGE).await?;
        if old != meta.image {
            return Err(String::from("legacy promoted B digest mismatch"));
        }
        publish_later(bytes, old, 1).await?;
    }
    Ok(())
}

async fn write_candidate_later(image: Image, tries: u8) -> Result<String, String> {
    let mut text = String::with_capacity(128);
    write_candidate_meta_into(&mut text, tries, image.size, &image.hash);
    INVALIDATED.store(true, Ordering::Release);
    replace_file_later(TRIAL_META, text.into_bytes(), MAX_SLOT_META_WRITE_BYTES).await
}

async fn arm_later(image: Image, tries: u32) -> Result<String, String> {
    let tries = tries.clamp(1, MAX_TRIES as u32) as u8;
    let note = write_candidate_later(image, tries).await?;
    let mut out = String::with_capacity(144 + note.len());
    write_boot_slot_armed_json(&mut out, tries, image.size, &image.hash, &note);
    Ok(out)
}

pub(crate) async fn stage_and_arm_slot_b_later(elf: Vec<u8>, tries: u32) -> Result<String, String> {
    let image = describe_later(&elf).await?;
    preserve_legacy_later().await?;
    INVALIDATED.store(true, Ordering::Release);
    replace_file_later(TRIAL_IMAGE, elf, MAX_IMAGE).await?;
    arm_later(image, tries).await
}

pub(crate) async fn existing_slot_b_sha256_later() -> Result<[u8; 32], String> {
    read_image_later(TRIAL_IMAGE).await.map(|(_, img)| img.hash)
}

pub(crate) async fn arm_slot_b_later(tries: u32) -> Result<String, String> {
    preserve_legacy_later().await?;
    let (_, image) = read_image_later(TRIAL_IMAGE).await?;
    arm_later(image, tries).await
}

pub(crate) async fn promote_slot_b_later() -> Result<String, String> {
    let update = BOOT
        .get()
        .and_then(|b| b.update)
        .ok_or("missing boot identity")?;
    let health = HEALTH.get().ok_or("no healthy booted trial")?;
    if INVALIDATED.load(Ordering::Acquire) {
        return Err(String::from("trial no longer active"));
    }
    let raw = metadata_later(TRIAL_META)
        .await?
        .ok_or("missing trial metadata")?;
    let (bytes, image) = read_image_later(TRIAL_IMAGE).await?;
    if INVALIDATED.load(Ordering::Acquire) {
        return Err(String::from("trial no longer active"));
    }
    if !update.can_promote(Some(health), &raw, image) {
        return Err(String::from(
            "candidate or trial metadata changed since boot",
        ));
    }
    publish_later(bytes, image, update.generation).await?;
    INVALIDATED.store(true, Ordering::Release);
    // Retire any leftover multi-try count in SLOTB.MET after the Stable commit is durable so a
    // later damaged Stable bank cannot resurrect an already-promoted Slot B as a surprise trial.
    if Candidate::decode(&raw).is_some_and(|m| m.tries > 0) {
        let _ = write_candidate_later(image, 0).await;
    }
    crate::hw_watchdog::on_trial_promoted();
    let mut out = String::with_capacity(144);
    write_boot_slot_promoted_json(&mut out, update.generation, image.size, &image.hash);
    Ok(out)
}

pub(crate) async fn clear_slot_b_later() -> Result<String, String> {
    let note = write_candidate_later(
        Image {
            size: 0,
            hash: [0; 32],
        },
        0,
    )
    .await?;
    let mut out = String::with_capacity(48 + note.len());
    write_boot_slot_cleared_json(&mut out, &note);
    Ok(out)
}

async fn read_status_files_later(dir: &str) -> (bool, Option<Candidate>, [Option<Stable>; 2]) {
    for _ in 0..3 {
        let rev = fat32::settled().await;
        let Ok(mut snap) = fat32::Snapshot::open(dir).await else {
            if rev == fat32::revision() {
                return (false, None, [None, None]);
            }
            continue;
        };
        let present = snap.has_file(TRIAL_IMAGE);
        let meta = snap
            .file(TRIAL_META, MAX_META)
            .await
            .ok()
            .as_deref()
            .and_then(Candidate::decode);
        let bank0 = snap
            .file(BANKS[0].0, MAX_META)
            .await
            .ok()
            .as_deref()
            .and_then(Stable::decode);
        let bank1 = snap
            .file(BANKS[1].0, MAX_META)
            .await
            .ok()
            .as_deref()
            .and_then(Stable::decode);
        if rev == fat32::revision() {
            return (present, meta, [bank0, bank1]);
        }
    }
    (false, None, [None, None])
}

pub(super) async fn status_json_later() -> String {
    let slot = active_slot_label();
    let boot = BOOT.get();
    let hw = crate::hw_watchdog::status();
    let wd = hw.active_timeout_secs;
    let u = boot.and_then(|b| b.update);
    let generation = u.map_or(0, |u| u.generation);
    let trial = u.is_some_and(|u| u.trial_boot == 1);
    let healthy = HEALTH.get().is_some() && !INVALIDATED.load(Ordering::Acquire);
    let (present, meta, records) = match path("") {
        Ok(dir) => read_status_files_later(&dir).await,
        Err(_) => (false, None, [None, None]),
    };
    let stable = records[newest_first(&records)[0]];
    let stable_generation = stable.map_or(0, |s| s.generation);
    let promoted = meta.is_some_and(|m| stable.map_or(m.promoted, |s| s.image == m.image));
    let tries = if promoted {
        0
    } else {
        meta.map_or(0, |m| m.tries)
    };
    let size = meta.map_or(0, |m| m.image.size);
    let rollback = trial && !promoted && !INVALIDATED.load(Ordering::Acquire);
    let mut out = String::with_capacity(640 + slot.len() + hw.kind.len());
    write_boot_slots_status_json(
        &mut out,
        &BootSlotsStatusView {
            active_slot: slot,
            watchdog_secs: u64::from(wd),
            explicit_watchdog_secs: u64::from(hw.explicit_timeout_secs),
            trial_watchdog_secs: u64::from(hw.trial_timeout_secs),
            slot_b_present: present,
            meta_present: meta.is_some(),
            tries,
            promoted,
            size,
            sha256: meta.as_ref().map(|m| &m.image.hash),
            rollback_armed: rollback,
            generation,
            trial_boot: trial,
            healthy_trial: healthy,
            active_kernel_sha256: u.as_ref().map(|u| &u.active_kernel_sha256),
            stable_generation,
            stable_sha256: stable.as_ref().map(|s| &s.image.hash),
            hw_watchdog: hw.kind,
            hw_watchdog_bdf: hw.bdf,
            hw_watchdog_armed: hw.armed,
            hw_watchdog_timeout_secs: u64::from(hw.hw_timeout_secs),
            hw_watchdog_fired_prev: hw.fired_prev,
            hw_watchdog_pets: hw.pets,
        },
    );
    out
}

fn poll_sync<T>(work: impl Future<Output = T>) -> T {
    while is_busy() {
        nvme::background::poll();
        fat32::poll();
        let _ = poll();
        core::hint::spin_loop();
    }
    let mut work = pin!(work);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        nvme::background::poll();
        fat32::poll();
        if let Poll::Ready(done) = work.as_mut().poll(&mut cx) {
            return done;
        }
        core::hint::spin_loop();
    }
}

pub fn stage_and_arm_slot_b(elf: &[u8], tries: u32) -> Result<String, String> {
    poll_sync(stage_and_arm_slot_b_later(elf.to_vec(), tries))
}

pub fn existing_slot_b_sha256() -> Result<[u8; 32], String> {
    poll_sync(existing_slot_b_sha256_later())
}

pub fn arm_slot_b(tries: u32) -> Result<String, String> {
    poll_sync(arm_slot_b_later(tries))
}

pub fn promote_slot_b() -> Result<String, String> {
    poll_sync(promote_slot_b_later())
}

pub fn clear_slot_b() -> Result<String, String> {
    poll_sync(clear_slot_b_later())
}

pub fn status_json() -> String {
    poll_sync(status_json_later())
}
