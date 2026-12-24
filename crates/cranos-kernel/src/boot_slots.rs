//! Candidate B is always disposable. Successful trials publish to the inactive
//! stable bank. The EFI image retains its independent embedded recovery kernel.

use crate::fat32;
use alloc::{format, string::String, vec::Vec};
use core::sync::atomic::{AtomicBool, Ordering};
use cranos_boot_info::slots::*;
use cranos_runtime::sticks::StartDisk;
use sha2::{Digest, Sha256};
use std::sync::OnceLock;

struct Boot {
    slot: u8,
    update: Option<BootUpdate>,
    esp_guid: [u8; 16],
    hibernate_location: Option<HibernateLocation>,
}

static BOOT: OnceLock<Boot> = OnceLock::new();
static HEALTH: OnceLock<BootUpdate> = OnceLock::new();
static INVALIDATED: AtomicBool = AtomicBool::new(false);

pub fn init(slot: u8, _watchdog: u32, extended: Option<&BootInfoV2>) {
    let _ = BOOT.set(Boot {
        slot,
        update: extended.map(|b| b.update),
        esp_guid: extended.map_or([0; 16], |b| b.esp_guid),
        hibernate_location: extended.map(|b| b.hibernate_location),
    });
}

/// Returns the text of the EFI variable that names the place of a sleeping Linux system.
pub fn hibernate_location() -> Option<&'static str> {
    BOOT.get()?.hibernate_location.as_ref()?.text()
}

pub fn active_slot_label() -> &'static str {
    match BOOT.get().map(|b| b.slot) {
        Some(CANDIDATE) => "B",
        Some(STABLE) => "Stable",
        Some(cranos_boot_info::CANDIDATE_GUEST_SLOT) => "GUEST",
        _ => "A",
    }
}

pub fn record_health() {
    if let Some(b) = BOOT.get()
        && b.slot == CANDIDATE
        && let Some(update) = b.update
        && update.trial_boot == 1
    {
        let _ = HEALTH.set(update);
    }
}

fn esp() -> Option<usize> {
    fat32::mounted_esp(BOOT.get()?.esp_guid)
}

pub fn mounted() -> bool {
    esp().is_some()
}

/// Looks for the disk that CranOS started from. The rules for sticks need it.
pub fn start_disk() -> StartDisk {
    let guid = BOOT.get().map_or([0; 16], |boot| boot.esp_guid);
    if guid == [0; 16] {
        return StartDisk::Unknown;
    }
    let is_inside = (0..crate::block::inside_count()).any(|disk| {
        crate::block::disk_info(disk).is_some_and(|info| {
            let size = info.total_sectors.saturating_mul(info.sector_size as u64);
            let read = |at, bytes: &mut [u8]| crate::block::read_bytes(disk, at, bytes).is_ok();
            cranos_runtime::stick::guids_now(read, info.sector_size, size).contains(&guid)
        })
    });
    if is_inside { StartDisk::Inside } else { StartDisk::Guid(guid) }
}

fn path(name: &str) -> Result<String, &'static str> {
    let index = esp().ok_or("boot ESP unavailable or ambiguous")?;
    Ok(format!("/esp{index}/EFI/cranos/{name}"))
}

fn hex(hash: &[u8; 32]) -> String {
    use core::fmt::Write;
    let mut result = String::with_capacity(64);
    for b in hash {
        let _ = write!(result, "{b:02x}");
    }
    result
}

fn describe(bytes: &[u8]) -> Result<Image, String> {
    if !(MIN_IMAGE..=MAX_IMAGE).contains(&bytes.len())
        || !bytes.starts_with(b"\x7fELF\x02\x01")
        || bytes[18..20] != 62u16.to_le_bytes()
    {
        return Err(String::from(
            "expected a 256 KiB to 128 MiB x86-64 kernel ELF",
        ));
    }
    Ok(Image {
        size: bytes.len(),
        hash: Sha256::digest(bytes).into(),
    })
}

fn read_image(name: &str) -> Result<(Vec<u8>, Image), String> {
    let data = fat32::read_complete(&path(name)?, MAX_IMAGE)?;
    let image = describe(&data)?;
    Ok((data, image))
}

fn metadata(name: &str) -> Result<Option<Vec<u8>>, String> {
    match fat32::read_complete(&path(name)?, MAX_META) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(fat32::NOT_FOUND) => Ok(None),
        Err(e) => Err(String::from(e)),
    }
}

fn banks() -> Result<[Option<Stable>; 2], String> {
    let read =
        |i: usize| Ok::<_, String>(metadata(BANKS[i].0)?.as_deref().and_then(Stable::decode));
    Ok([read(0)?, read(1)?])
}

/// Keep the highest verified bank intact even if a higher-numbered manifest
/// points at a damaged image. Unexpected read failures abort publication.
fn publish(bytes: &[u8], image: Image, generation: u64) -> Result<(), String> {
    let records = banks()?;
    let order = newest_first(&records);
    let last = records[order[0]].map_or(0, |s| s.generation);
    if last.checked_add(1) != Some(generation) {
        return Err(String::from("stable generation changed since boot"));
    }
    let mut target = 0;
    for i in order {
        if let Some(old) = records[i] {
            let data = match fat32::read_complete(&path(BANKS[i].1)?, MAX_IMAGE) {
                Ok(bytes) => bytes,
                Err(fat32::NOT_FOUND) => continue,
                Err(e) => return Err(String::from(e)),
            };
            if describe(&data).ok() == Some(old.image) {
                target = 1 - i;
                break;
            }
        }
    }
    let (record, payload) = BANKS[target];
    fat32::replace_verified(&path(payload)?, bytes, MAX_IMAGE)?;
    // Only this last, small write makes the verified copy selectable.
    fat32::write_file_safe(&path(record)?, &Stable { generation, image }.encode())?;
    Ok(())
}

// B may be the sole committed kernel on a pre-upgrade installation. Preserve
// it before replacing it. Refuse a mismatched legacy image instead of blessing it.
fn preserve_legacy() -> Result<(), String> {
    if let Some(raw) = metadata(TRIAL_META)?
        && let Some(meta) = Candidate::decode(&raw)
        && meta.promoted
        && banks()?.iter().all(Option::is_none)
    {
        let (bytes, old) = read_image(TRIAL_IMAGE)?;
        if old != meta.image {
            return Err(String::from("legacy promoted B digest mismatch"));
        }
        publish(&bytes, old, 1)?;
    }
    Ok(())
}

fn write_candidate(image: Image, tries: u8) -> Result<String, String> {
    let sha = hex(&image.hash);
    let text = format!(
        "tries={tries}/{tries}\npromoted=0\nsize={}\nsha256={sha}\n",
        image.size
    );
    INVALIDATED.store(true, Ordering::Release);
    fat32::write_file_safe(&path(TRIAL_META)?, text.as_bytes()).map_err(String::from)
}

pub fn stage_and_arm_slot_b(elf: &[u8], tries: u32) -> Result<String, String> {
    let image = describe(elf)?;
    preserve_legacy()?;
    INVALIDATED.store(true, Ordering::Release);
    fat32::replace_verified(&path(TRIAL_IMAGE)?, elf, MAX_IMAGE)?;
    arm(image, tries)
}

pub fn existing_slot_b_sha256() -> Result<[u8; 32], String> {
    read_image(TRIAL_IMAGE).map(|(_, img)| img.hash)
}

pub fn arm_slot_b(tries: u32) -> Result<String, String> {
    preserve_legacy()?;
    arm(read_image(TRIAL_IMAGE)?.1, tries)
}

fn arm(image: Image, tries: u32) -> Result<String, String> {
    let tries = tries.clamp(1, MAX_TRIES as u32) as u8;
    let note = write_candidate(image, tries)?;
    Ok(format!(
        "{{\"ok\":true,\"slot\":\"B\",\"tries\":{tries},\"promoted\":false,\"size\":{},\"sha256\":\"{}\",\"note\":\"{}\"}}\n",
        image.size,
        hex(&image.hash),
        note.replace('"', "'")
    ))
}

pub fn promote_slot_b() -> Result<String, String> {
    let update = BOOT
        .get()
        .and_then(|b| b.update)
        .ok_or("missing boot identity")?;
    let health = HEALTH.get().ok_or("no healthy booted trial")?;
    if INVALIDATED.load(Ordering::Acquire) {
        return Err(String::from("trial no longer active"));
    }
    let raw = metadata(TRIAL_META)?.ok_or("missing trial metadata")?;
    let (bytes, image) = read_image(TRIAL_IMAGE)?;
    if !update.can_promote(Some(health), &raw, image) {
        return Err(String::from(
            "candidate or trial metadata changed since boot",
        ));
    }
    publish(&bytes, image, update.generation)?;
    INVALIDATED.store(true, Ordering::Release);
    crate::hw_watchdog::on_trial_promoted();
    Ok(format!(
        "{{\"ok\":true,\"slot\":\"B\",\"promoted\":true,\"generation\":{},\"size\":{},\"sha256\":\"{}\"}}\n",
        update.generation,
        image.size,
        hex(&image.hash)
    ))
}

pub fn clear_slot_b() -> Result<String, String> {
    let note = write_candidate(
        Image {
            size: 0,
            hash: [0; 32],
        },
        0,
    )?;
    Ok(format!(
        "{{\"ok\":true,\"active_next\":\"A\",\"note\":\"{}\"}}\n",
        note.replace('"', "'")
    ))
}

pub fn status_json() -> String {
    let slot = active_slot_label();
    let boot = BOOT.get();
    let hw = crate::hw_watchdog::status();
    let wd = hw.active_timeout_secs;
    let u = boot.and_then(|b| b.update);
    let active = u.map(|u| hex(&u.active_kernel_sha256)).unwrap_or_default();
    let generation = u.map_or(0, |u| u.generation);
    let trial = u.is_some_and(|u| u.trial_boot == 1);
    let healthy = HEALTH.get().is_some() && !INVALIDATED.load(Ordering::Acquire);
    let present = path("")
        .and_then(|p| fat32::list_dir(&p))
        .is_ok_and(|items| {
            items
                .iter()
                .any(|(n, d, _)| !*d && n.eq_ignore_ascii_case(TRIAL_IMAGE))
        });
    let meta = metadata(TRIAL_META)
        .ok()
        .flatten()
        .as_deref()
        .and_then(Candidate::decode);
    let records = banks().unwrap_or_default();
    let stable = records[newest_first(&records)[0]];
    let stable_generation = stable.map_or(0, |s| s.generation);
    let stable_hash = stable.map(|s| hex(&s.image.hash)).unwrap_or_default();
    let promoted = meta.is_some_and(|m| stable.map_or(m.promoted, |s| s.image == m.image));
    let tries = if promoted {
        0
    } else {
        meta.map_or(0, |m| m.tries)
    };
    let size = meta.map_or(0, |m| m.image.size);
    let sha = meta.map(|m| hex(&m.image.hash)).unwrap_or_default();
    let rollback = trial && !promoted && !INVALIDATED.load(Ordering::Acquire);
    let hw_bdf = match hw.bdf {
        Some((b, d, f)) => format!("\"{b:02x}:{d:02x}.{f}\""),
        None => String::from("null"),
    };
    format!(
        concat!(
            "{{\"active_slot\":\"{}\",\"immutable_slot\":\"A\",\"watchdog_secs\":{},",
            "\"explicit_watchdog_secs\":{},\"trial_watchdog_secs\":{},",
            "\"slot_b_present\":{},\"meta_present\":{},\"tries\":{},\"promoted\":{},",
            "\"size\":{},\"sha256\":\"{}\",\"rollback_armed\":{},",
            "\"generation\":{},\"trial_boot\":{},\"healthy_trial\":{},\"active_kernel_sha256\":\"{}\",",
            "\"stable_generation\":{},\"stable_sha256\":\"{}\",",
            "\"hw_watchdog\":\"{}\",\"hw_watchdog_bdf\":{},\"hw_watchdog_armed\":{},",
            "\"hw_watchdog_timeout_secs\":{},\"hw_watchdog_fired_prev\":{},\"hw_watchdog_pets\":{}}}\n"
        ),
        slot,
        wd,
        hw.explicit_timeout_secs,
        hw.trial_timeout_secs,
        present,
        meta.is_some(),
        tries,
        promoted,
        size,
        sha,
        rollback,
        generation,
        trial,
        healthy,
        active,
        stable_generation,
        stable_hash,
        hw.kind,
        hw_bdf,
        hw.armed,
        hw.hw_timeout_secs,
        hw.fired_prev,
        hw.pets
    )
}
