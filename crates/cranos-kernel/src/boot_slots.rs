//! Candidate B is always disposable. Successful trials publish to the inactive
//! stable bank. The EFI image retains its independent embedded recovery kernel.
//!
//! All disk reads, SHA-256 checks, and copy-on-write kernel writes run cooperatively
//! via `fat32::read_complete_later`, `fat32::Snapshot`, and `fat32::replace_verified_later`
//! so system updates never stall the desktop core on slow storage.

use crate::net::HttpClient;
use crate::sync::SpinMutex;
use crate::{fat32, nvme, tools};
use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::sync::Arc;
use alloc::{string::String, vec::Vec};
use core::future::Future;
use core::pin::{Pin, pin};
use core::sync::atomic::{AtomicBool, Ordering};
use core::task::{Context, Poll, Waker};
use cranos_boot_info::slots::*;
use cranos_runtime::dev_loop::DevCaller;
use cranos_runtime::kernel_boot_s3_search_hotpath::{
    BootSlotDigestMismatchKind, format_prefixed_str, write_boot_slot_digest_mismatch_into,
    write_boot_slot_tool_display_into, write_boot_slot_unknown_action_into,
    write_boot_slot_write_note_into, write_esp_cranos_path_into,
};
use cranos_runtime::kernel_zim_config_hotpath::{
    BootSlotsStatusView, decrement_trial_meta_into, write_boot_slot_armed_json,
    write_boot_slot_cleared_json, write_boot_slot_promoted_json, write_boot_slot_tool_reply_json,
    write_boot_slots_status_json, write_candidate_meta_into, write_error_json_single_quoted,
};
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;
use sha2::{Digest, Sha256};
use std::sync::OnceLock;

const HASH_CHUNK: usize = 512 * 1024;
const TURN_NS: u64 = 50_000;
const MAX_SLOT_META_WRITE_BYTES: usize = 512 * 1024;

type SlotFuture = Pin<Box<dyn Future<Output = ()> + Send>>;

struct Boot {
    slot: u8,
    update: Option<BootUpdate>,
    esp_guid: [u8; 16],
    hibernate_location: Option<HibernateLocation>,
}

struct SlotWorker {
    current: Option<SlotFuture>,
    queue: VecDeque<SlotFuture>,
}

impl SlotWorker {
    const fn new() -> Self {
        Self {
            current: None,
            queue: VecDeque::new(),
        }
    }
}

/// Asynchronous `/boot/*` HTTP requests handled sequentially without blocking Core 0.
#[derive(Clone, Copy, Debug)]
pub enum HttpOp {
    Status,
    ArmB { tries: u32 },
    Promote,
    ClearB,
}

static BOOT: OnceLock<Boot> = OnceLock::new();
static HEALTH: OnceLock<BootUpdate> = OnceLock::new();
static INVALIDATED: AtomicBool = AtomicBool::new(false);
static WORKER: SpinMutex<SlotWorker> = SpinMutex::new(SlotWorker::new());
static ACTIVE: AtomicBool = AtomicBool::new(false);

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

/// True while a background slot status query, kernel staging, promotion, or clear is active.
pub fn is_busy() -> bool {
    ACTIVE.load(Ordering::Acquire)
}

pub(crate) fn enqueue_async(work: impl Future<Output = ()> + Send + 'static) {
    let mut w = WORKER.lock();
    w.queue.push_back(Box::pin(work));
    ACTIVE.store(true, Ordering::Release);
}

/// Advances the active asynchronous slot job without blocking Core 0. Returns true while work remains.
pub fn poll() -> bool {
    if !ACTIVE.load(Ordering::Acquire) {
        return false;
    }
    let mut fut = {
        let mut w = WORKER.lock();
        if w.current.is_none() {
            w.current = w.queue.pop_front();
        }
        match w.current.take() {
            Some(f) => f,
            None => {
                ACTIVE.store(false, Ordering::Release);
                return false;
            }
        }
    };
    ACTIVE.store(true, Ordering::Release);
    let ready = if fat32::is_saving() {
        fut.as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_ready()
    } else {
        nvme::poll_for(&mut fut, TURN_NS).is_ready()
    };
    let mut w = WORKER.lock();
    if !ready {
        w.current = Some(fut);
    }
    let still_busy = w.current.is_some() || !w.queue.is_empty();
    ACTIVE.store(still_busy, Ordering::Release);
    still_busy
}

fn answer_http_err(client: HttpClient, status: &str, err: &str) {
    let mut body = String::with_capacity(25 + err.len());
    write_error_json_single_quoted(&mut body, err);
    client.answer_status(status, &body);
}

/// Starts a `/boot/*` HTTP operation asynchronously and answers `client` when complete.
pub fn start_http(client: HttpClient, op: HttpOp) {
    enqueue_async(async move {
        match op {
            HttpOp::Status => {
                let body = status_json_later().await;
                client.answer(&body);
            }
            HttpOp::ArmB { tries } => match arm_slot_b_later(tries).await {
                Ok(body) => client.answer(&body),
                Err(err) => answer_http_err(client, "422 Unprocessable Entity", &err),
            },
            HttpOp::Promote => match promote_slot_b_later().await {
                Ok(body) => client.answer(&body),
                Err(err) => answer_http_err(client, "422 Unprocessable Entity", &err),
            },
            HttpOp::ClearB => match clear_slot_b_later().await {
                Ok(body) => client.answer(&body),
                Err(err) => answer_http_err(client, "500 Internal Server Error", &err),
            },
        }
    });
}

/// Starts a `POST /tool` `boot_slots` invocation asynchronously without blocking the desktop core.
pub fn start_tool_http(
    client: HttpClient,
    invocation: tools::PendingInvocation,
    resolved: String,
    payload: String,
    caller: DevCaller,
) {
    let action: Cow<'static, str> = match extract_json_str_cow(&payload, "action").as_deref() {
        None | Some("status") => Cow::Borrowed("status"),
        Some("last_crash") => Cow::Borrowed("last_crash"),
        Some("arm_last") => Cow::Borrowed("arm_last"),
        Some("promote") => Cow::Borrowed("promote"),
        Some("clear") => Cow::Borrowed("clear"),
        Some(other) => Cow::Owned(String::from(other)),
    };
    let policy_res = if matches!(caller, DevCaller::Llm) {
        crate::dev_loop::authorize_llm_boot_slot_action(&action)
    } else {
        Ok(())
    };
    let prepared = match policy_res {
        Err(err) => Err(err),
        Ok(()) => match action.as_ref() {
            "status" => Ok(ToolSlotOp::Status),
            "last_crash" => Ok(ToolSlotOp::LastCrash),
            "arm_last" => {
                let tries = tools::extract_json_usize(&payload, "tries").unwrap_or(1) as u32;
                tools::selected_output(&payload, true)
                    .map(|(_, bytes)| ToolSlotOp::ArmLast { bytes, tries })
            }
            "promote" => Ok(ToolSlotOp::Promote),
            "clear" => Ok(ToolSlotOp::Clear),
            other => {
                let mut msg = String::with_capacity(17 + other.len());
                write_boot_slot_unknown_action_into(&mut msg, other);
                Err(msg)
            }
        },
    };
    enqueue_async(async move {
        let res = match prepared {
            Err(err) => Err(err),
            Ok(ToolSlotOp::Status) => Ok(status_json_later().await),
            Ok(ToolSlotOp::LastCrash) => Ok(crate::crash_log::read_last()),
            Ok(ToolSlotOp::ArmLast { bytes, tries }) => {
                stage_and_arm_slot_b_later(bytes, tries).await
            }
            Ok(ToolSlotOp::Promote) => promote_slot_b_later().await,
            Ok(ToolSlotOp::Clear) => clear_slot_b_later().await,
        };
        let mut display = String::with_capacity(28 + action.len());
        let outcome = match res {
            Ok(body) => {
                write_boot_slot_tool_display_into(&mut display, &action, true);
                tools::ToolOutcome::plain(resolved, display, body)
            }
            Err(err) => {
                write_boot_slot_tool_display_into(&mut display, &action, false);
                tools::ToolOutcome::plain(resolved, display, format_prefixed_str("error: ", &err))
            }
        };
        let _ = tools::commit_outcome(invocation, &outcome);
        let mut body = String::with_capacity(
            48 + outcome.resolved_name.len()
                + outcome.display_line.len()
                + outcome.result_text.len(),
        );
        write_boot_slot_tool_reply_json(
            &mut body,
            &outcome.resolved_name,
            &outcome.display_line,
            &outcome.result_text,
        );
        client.answer(&body);
    });
}

enum ToolSlotOp {
    Status,
    LastCrash,
    ArmLast { bytes: Vec<u8>, tries: u32 },
    Promote,
    Clear,
}

fn path(name: &str) -> Result<String, &'static str> {
    let index = esp().ok_or("boot ESP unavailable or ambiguous")?;
    let mut out = String::with_capacity(20 + name.len());
    write_esp_cranos_path_into(&mut out, index, name);
    Ok(out)
}

async fn yield_once() {
    let mut yielded = false;
    core::future::poll_fn(|_| {
        if yielded {
            Poll::Ready(())
        } else {
            yielded = true;
            Poll::Pending
        }
    })
    .await;
}

async fn describe_later(bytes: &[u8]) -> Result<Image, String> {
    if !(MIN_IMAGE..=MAX_IMAGE).contains(&bytes.len())
        || !bytes.starts_with(b"\x7fELF\x02\x01")
        || bytes[18..20] != 62u16.to_le_bytes()
    {
        return Err(String::from(
            "expected a 256 KiB to 128 MiB x86-64 kernel ELF",
        ));
    }
    let mut hasher = Sha256::new();
    for (idx, chunk) in bytes.chunks(HASH_CHUNK).enumerate() {
        if idx > 0 {
            yield_once().await;
        }
        hasher.update(chunk);
    }
    Ok(Image {
        size: bytes.len(),
        hash: hasher.finalize().into(),
    })
}

async fn read_image_later(name: &str) -> Result<(Vec<u8>, Image), String> {
    let data = fat32::read_complete_later(&path(name)?, MAX_IMAGE).await?;
    let image = describe_later(&data).await?;
    Ok((data, image))
}

async fn metadata_later(name: &str) -> Result<Option<Vec<u8>>, String> {
    match fat32::read_complete_later(&path(name)?, MAX_META).await {
        Ok(bytes) => Ok(Some(bytes)),
        Err(fat32::NOT_FOUND) => Ok(None),
        Err(e) => Err(String::from(e)),
    }
}

async fn banks_later() -> Result<[Option<Stable>; 2], String> {
    let b0 = metadata_later(BANKS[0].0)
        .await?
        .as_deref()
        .and_then(Stable::decode);
    let b1 = metadata_later(BANKS[1].0)
        .await?
        .as_deref()
        .and_then(Stable::decode);
    Ok([b0, b1])
}

async fn replace_file_later(name: &str, data: Vec<u8>, limit: usize) -> Result<String, String> {
    let full = path(name)?;
    let len = data.len();
    let number = fat32::replace_verified_later(&full, Arc::new(data), limit)?;
    fat32::wait_result(number).await?;
    let mut note = String::with_capacity(64 + name.len());
    write_boot_slot_write_note_into(&mut note, len, name);
    Ok(note)
}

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

pub(crate) async fn status_json_later() -> String {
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

/// Requested kernel image source for warm kernel handoff (`POST /boot/warm-reboot`).
#[derive(Clone, Debug)]
pub enum WarmTarget {
    /// Mirrors `cranos-boot/src/slot_ab.rs`: armed Slot B trial -> legacy promoted B -> newest Stable bank.
    Auto,
    /// Staged Slot B candidate (`EFI/cranos/CRANOS_B.ELF` + `SLOTB.MET`).
    SlotB,
    /// Newest verified Stable bank (`STABLE0.ELF` or `STABLE1.ELF`).
    Stable,
    /// Explicit ESP/FAT32 file path verified against a caller-supplied SHA-256 digest.
    Path { path: String },
}

pub(crate) struct PendingTrialDebit {
    meta: Candidate,
    raw: Vec<u8>,
    generation: u64,
}

pub(crate) struct WarmBootSelection {
    pub target_label: &'static str,
    pub active_slot: u8,
    pub elf_bytes: Vec<u8>,
    pub expected_sha256: [u8; 32],
    pub update: BootUpdate,
    pub pending_trial_debit: Option<PendingTrialDebit>,
}

fn require_optional_digest(expected: Option<[u8; 32]>, actual: [u8; 32]) -> Result<(), String> {
    if let Some(want) = expected
        && want != actual
    {
        let mut msg = String::with_capacity(184);
        write_boot_slot_digest_mismatch_into(
            &mut msg,
            BootSlotDigestMismatchKind::SlotImage,
            &want,
            &actual,
        );
        return Err(msg);
    }
    Ok(())
}

pub(crate) async fn load_warm_handoff_target_later(
    target: WarmTarget,
    expected_sha256: Option<[u8; 32]>,
    consume_try: bool,
) -> Result<WarmBootSelection, String> {
    match target {
        WarmTarget::Path { path } => {
            let expected = expected_sha256.ok_or_else(|| {
                String::from("explicit path warm-reboot requires a 64-hex expected sha256 digest")
            })?;
            let data = fat32::read_complete_later(&path, MAX_IMAGE).await?;
            let image = describe_later(&data).await?;
            if image.hash != expected {
                let mut msg = String::with_capacity(180);
                write_boot_slot_digest_mismatch_into(
                    &mut msg,
                    BootSlotDigestMismatchKind::TargetElf,
                    &expected,
                    &image.hash,
                );
                return Err(msg);
            }
            let boot = BOOT.get();
            let active_slot = boot.map_or(RECOVERY, |b| b.slot);
            let generation = boot.and_then(|b| b.update).map_or(0, |u| u.generation);
            Ok(WarmBootSelection {
                target_label: "Path",
                active_slot,
                elf_bytes: data,
                expected_sha256: expected,
                update: BootUpdate::verified(generation, expected),
                pending_trial_debit: None,
            })
        }
        WarmTarget::SlotB => {
            let raw = metadata_later(TRIAL_META)
                .await?
                .ok_or_else(|| String::from("Slot B metadata (SLOTB.MET) not present on ESP"))?;
            let meta = Candidate::decode(&raw)
                .ok_or_else(|| String::from("Slot B metadata (SLOTB.MET) is malformed"))?;
            if meta.image.size == 0 {
                return Err(String::from("Slot B is cleared (no candidate staged)"));
            }
            require_optional_digest(expected_sha256, meta.image.hash)?;
            let (data, image) = read_image_later(TRIAL_IMAGE).await?;
            if image != meta.image {
                return Err(String::from(
                    "CRANOS_B.ELF size or SHA-256 does not match SLOTB.MET",
                ));
            }
            let records = banks_later().await?;
            let current = records[newest_first(&records)[0]];
            let next_gen = current
                .map_or(0, |s| s.generation)
                .checked_add(1)
                .ok_or_else(|| String::from("stable generation overflow"))?;
            let (update, pending_trial_debit) = if consume_try && !meta.promoted && meta.tries > 0 {
                (
                    BootUpdate::trial(next_gen, meta.image.hash, &raw),
                    Some(PendingTrialDebit {
                        meta,
                        raw,
                        generation: next_gen,
                    }),
                )
            } else {
                (BootUpdate::verified(0, meta.image.hash), None)
            };
            Ok(WarmBootSelection {
                target_label: "B",
                active_slot: CANDIDATE,
                elf_bytes: data,
                expected_sha256: meta.image.hash,
                update,
                pending_trial_debit,
            })
        }
        WarmTarget::Stable => {
            let records = banks_later().await?;
            for idx in newest_first(&records) {
                let Some(stable) = records[idx] else {
                    continue;
                };
                let (data, image) = match read_image_later(BANKS[idx].1).await {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                if image != stable.image {
                    continue;
                }
                require_optional_digest(expected_sha256, stable.image.hash)?;
                return Ok(WarmBootSelection {
                    target_label: "Stable",
                    active_slot: STABLE,
                    elf_bytes: data,
                    expected_sha256: stable.image.hash,
                    update: BootUpdate::verified(stable.generation, stable.image.hash),
                    pending_trial_debit: None,
                });
            }
            Err(String::from("no verified Stable kernel bank found on ESP"))
        }
        WarmTarget::Auto => {
            let records = banks_later().await?;
            let order = newest_first(&records);
            let current = records[order[0]];
            let candidate = match metadata_later(TRIAL_META).await? {
                Some(raw) => Candidate::decode(&raw).map(|meta| (meta, raw)),
                None => None,
            };

            // 1. Legacy promoted Slot B (pre-migration installation with no Stable banks).
            if let Some((meta, _)) = &candidate
                && meta.image.size > 0
                && meta.promoted
                && current.is_none()
            {
                require_optional_digest(expected_sha256, meta.image.hash)?;
                let (data, image) = read_image_later(TRIAL_IMAGE).await?;
                if image == meta.image {
                    return Ok(WarmBootSelection {
                        target_label: "B",
                        active_slot: CANDIDATE,
                        elf_bytes: data,
                        expected_sha256: meta.image.hash,
                        update: BootUpdate::verified(0, meta.image.hash),
                        pending_trial_debit: None,
                    });
                }
            }

            // 2. Armed Slot B trial (tries > 0 and not superseded by an intact newest Stable bank
            //    matching the same image, mirroring `cranos-boot/src/slot_ab.rs`).
            if let Some((meta, raw)) = candidate
                && meta.image.size > 0
                && meta.tries > 0
                && let Some(generation) = current.map_or(0, |s| s.generation).checked_add(1)
            {
                let superseded_by_intact_stable = match current {
                    Some(s) if s.image == meta.image => read_image_later(BANKS[order[0]].1)
                        .await
                        .is_ok_and(|(_, img)| img == s.image),
                    _ => false,
                };
                if !superseded_by_intact_stable {
                    require_optional_digest(expected_sha256, meta.image.hash)?;
                    let (data, image) = read_image_later(TRIAL_IMAGE).await?;
                    if image != meta.image {
                        return Err(String::from(
                            "CRANOS_B.ELF size or SHA-256 does not match SLOTB.MET",
                        ));
                    }
                    let (update, pending) = if consume_try {
                        (
                            BootUpdate::trial(generation, meta.image.hash, &raw),
                            Some(PendingTrialDebit {
                                meta,
                                raw,
                                generation,
                            }),
                        )
                    } else {
                        (BootUpdate::verified(generation, meta.image.hash), None)
                    };
                    return Ok(WarmBootSelection {
                        target_label: "B",
                        active_slot: CANDIDATE,
                        elf_bytes: data,
                        expected_sha256: meta.image.hash,
                        update,
                        pending_trial_debit: pending,
                    });
                }
            }

            // 3. Newest verified Stable bank.
            for idx in order {
                let Some(stable) = records[idx] else {
                    continue;
                };
                let (data, image) = match read_image_later(BANKS[idx].1).await {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                if image == stable.image {
                    require_optional_digest(expected_sha256, stable.image.hash)?;
                    return Ok(WarmBootSelection {
                        target_label: "Stable",
                        active_slot: STABLE,
                        elf_bytes: data,
                        expected_sha256: stable.image.hash,
                        update: BootUpdate::verified(stable.generation, stable.image.hash),
                        pending_trial_debit: None,
                    });
                }
            }

            Err(String::from(
                "no verified Slot B or Stable kernel ELF staged on ESP (stage Slot B or pass path + sha256; cold POST /reboot remains available)",
            ))
        }
    }
}

pub(crate) async fn commit_trial_debit_later(
    debit: PendingTrialDebit,
) -> Result<BootUpdate, String> {
    let next_tries = debit
        .meta
        .tries
        .checked_sub(1)
        .ok_or_else(|| String::from("Slot B has no remaining trial attempts"))?;
    let text = core::str::from_utf8(&debit.raw)
        .map_err(|_| String::from("SLOTB.MET is not valid UTF-8"))?;
    let mut rebuilt = String::with_capacity(text.len());
    decrement_trial_meta_into(text, next_tries, &mut rebuilt).map_err(String::from)?;
    let updated = rebuilt.into_bytes();
    if Candidate::decode(&updated).is_none() {
        return Err(String::from("decremented SLOTB.MET failed validation"));
    }
    let update = BootUpdate::trial(debit.generation, debit.meta.image.hash, &updated);
    replace_file_later(TRIAL_META, updated, MAX_SLOT_META_WRITE_BYTES).await?;
    Ok(update)
}
