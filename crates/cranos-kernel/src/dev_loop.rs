//! Track F Stage 5 structured autonomous LLM development loop (`#173`).
//!
//! Exposes the 11 structured operations (`hardware.inspect`, `source.search`, `source.patch`,
//! `build.submit`, `build.status`, `test.run`, `driver.trial`, `driver.install`, `kernel.trial`,
//! `kernel.promote`, `rollback`) backed by kernel-issued SHA-256 hash-chained durable two-bank ESP
//! receipts (`CRNDEV01`) and a user-authorized [`AutonomyPolicy`] that the LLM can never mutate.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use cranos_boot_info::digest::sha256;
use cranos_runtime::builder::{BuildBackend, NativeBuildSpec, NativeLayout};
use cranos_runtime::dev_loop::{
    AutonomyPolicyPatch, DevCaller, DevLedger, DevOp, DevPersistError, DevStoreIo,
    MAX_DEV_STORE_BYTES, NewReceipt, SourceSnapshotStore, commit_ledger_to, hex_decode_32,
    restore_ledger_from,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    KernelGuestStderrView, write_dev_build_detail_into, write_dev_cancel_ok_json_into,
    write_dev_err_receipt_unpersisted_into, write_dev_field_err_into,
    write_dev_field_range_err_into, write_dev_policy_503_err_into,
    write_dev_policy_denial_err_into, write_dev_side_effect_receipt_err_into,
    write_dev_store_unavailable_into, write_dev_test_detail_into, write_dev_test_submit_json_into,
    write_driver_trial_rev_detail_into, write_esp_cranos_path_into,
    write_kernel_guest_stderr_into, write_kernel_trial_detail_into, write_rollback_detail_into,
};
use cranos_runtime::openai_sse::{push_json_escape_loose, push_u64_dec};
use cranos_runtime::tool_json_hotpath::{
    extract_json_str_cow, extract_json_u64, push_hex_u8, push_hex_u16,
    write_autonomy_policy_json_into, write_dev_receipt_json_into, write_hex32_lower_into,
};
use cranos_runtime::tools_script_mload_hotpath::{
    DevBuildStatusView, DevTestStatusView, write_dev_build_running_json_into,
    write_dev_build_status_json_into, write_dev_build_submit_json_into,
    write_dev_cancel_idle_json_into, write_dev_error_json_into, write_dev_policy_ok_json_into,
    write_dev_subject_u64_into, write_dev_test_running_json_into, write_dev_test_status_json_into,
    write_dev_test_unknown_json_into, write_hardware_inspect_detail_into,
    write_source_patch_detail_into, write_source_search_detail_into,
};
use cranos_runtime::worker::Workspace;

use crate::boot_slots;
use crate::build_job::Slot;
use crate::build_service::{self, LinuxGuestConfig, WorkspaceRequest};
use crate::cpu;
use crate::driver_host;
use crate::fat32;
use crate::kprintln;
use crate::pci;
use crate::process;
use crate::sync::SpinMutex;
use crate::worker::{self, HeadlessProcess, WorkerConfig};
use crate::xhci;
use crate::zim;

const MAX_TRACKED_JOBS: usize = 16;
const MAX_VERIFIED_TRIAL_RECEIPTS: usize = 16;

struct Fat32DevStoreIo;

impl DevStoreIo for Fat32DevStoreIo {
    fn read_bank(&self, path: &str) -> Result<Option<Vec<u8>>, String> {
        match fat32::read_complete(path, MAX_DEV_STORE_BYTES) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(fat32::NOT_FOUND) => Ok(None),
            Err(err) => Err(String::from(err)),
        }
    }

    fn write_bank(&self, path: &str, data: &[u8]) -> Result<(), String> {
        fat32::write_file_safe(path, data)
            .map(|_| ())
            .map_err(String::from)
    }
}

#[derive(Clone, Debug)]
struct DevBuildReport {
    build_id: u64,
    snapshot_id: u64,
    source_sha256: [u8; 32],
    backend: BuildBackend,
    caller: DevCaller,
    parent_receipt_id: Option<u64>,
    ok: bool,
    artifact_name: Option<String>,
    artifact_sha256: Option<[u8; 32]>,
    receipt_id: Option<u64>,
    receipt_error: Option<String>,
    metrics: String,
    log: String,
    error: Option<String>,
}

#[derive(Clone, Debug)]
struct DevTestReport {
    test_id: u64,
    kind: &'static str,
    artifact_sha256: [u8; 32],
    caller: DevCaller,
    parent_receipt_id: Option<u64>,
    ok: bool,
    exit_code: i32,
    fault_vector: Option<u64>,
    receipt_id: Option<u64>,
    receipt_error: Option<String>,
    stdout: String,
    stderr: String,
    error: Option<String>,
}

#[derive(Clone, Debug)]
struct PendingDriverTrialLink {
    job_id: u64,
    name: String,
    revision: u32,
    caller: DevCaller,
    source_sha256: Option<[u8; 32]>,
    parent_receipt_id: Option<u64>,
    commit_failed_once: bool,
}

type TrialIdentityKey = (String, u32, [u8; 32], Option<[u8; 32]>);

struct DevLoopState {
    ledger: DevLedger,
    active_bank: Option<usize>,
    store_unavailable: Option<String>,
    snapshots: SourceSnapshotStore,
    builds: BTreeMap<u64, DevBuildReport>,
    tests: BTreeMap<u64, DevTestReport>,
    pending_build: Option<(u64, u64, [u8; 32], BuildBackend)>,
    pending_test: Option<(u64, [u8; 32])>,
    pending_driver_trial: Option<PendingDriverTrialLink>,
    verified_trial_receipts: BTreeMap<TrialIdentityKey, u64>,
    verified_kernel_guest_receipts: BTreeMap<[u8; 32], u64>,
    last_build_id: Option<u64>,
    last_test_id: Option<u64>,
}

impl DevLoopState {
    const fn new() -> Self {
        Self {
            ledger: DevLedger::new(),
            active_bank: None,
            store_unavailable: None,
            snapshots: SourceSnapshotStore::new(),
            builds: BTreeMap::new(),
            tests: BTreeMap::new(),
            pending_build: None,
            pending_test: None,
            pending_driver_trial: None,
            verified_trial_receipts: BTreeMap::new(),
            verified_kernel_guest_receipts: BTreeMap::new(),
            last_build_id: None,
            last_test_id: None,
        }
    }
}

static DEV_STATE: SpinMutex<DevLoopState> = SpinMutex::new(DevLoopState::new());
static DEV_PERSIST_LOCK: Mutex<()> = Mutex::new(());
static DEV_BUILD_SLOT: Mutex<Slot<DevBuildReport>> = Mutex::new(Slot::new());
static DEV_TEST_SLOT: Mutex<Slot<DevTestReport>> = Mutex::new(Slot::new());
static NEXT_TEST_ID: AtomicU64 = AtomicU64::new(1);

fn build_slot() -> std::sync::MutexGuard<'static, Slot<DevBuildReport>> {
    DEV_BUILD_SLOT.lock().unwrap_or_else(|e| e.into_inner())
}

fn test_slot() -> std::sync::MutexGuard<'static, Slot<DevTestReport>> {
    DEV_TEST_SLOT.lock().unwrap_or_else(|e| e.into_inner())
}

fn persist_lock() -> std::sync::MutexGuard<'static, ()> {
    DEV_PERSIST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn dev_store_err(reason: &str) -> (u16, String) {
    let mut msg = String::new();
    write_dev_store_unavailable_into(&mut msg, reason);
    (503, msg)
}

fn ensure_store_available() -> Result<(), (u16, String)> {
    let st = DEV_STATE.lock();
    if let Some(reason) = st.store_unavailable.as_deref() {
        return Err(dev_store_err(reason));
    }
    Ok(())
}

/// Stages a new receipt on an off-lock clone of `DevLedger`, durably commits and reconciles it
/// against ESP two-bank storage, and ONLY publishes the committed ledger into `DEV_STATE` once
/// verified durable. Never hands out an uncommitted receipt ID or exposes an unverified mutation.
fn commit_new_receipt(input: NewReceipt<'_>) -> Result<u64, (u16, String)> {
    let _persist = persist_lock();
    let (mut staged, prev_gen, active_bank) = {
        let st = DEV_STATE.lock();
        if let Some(reason) = st.store_unavailable.as_deref() {
            return Err(dev_store_err(reason));
        }
        (st.ledger.clone(), st.ledger.generation(), st.active_bank)
    };
    let receipt_id = staged.record_receipt_id(input);
    let io = Fat32DevStoreIo;
    match commit_ledger_to(&io, &staged, prev_gen, active_bank) {
        Ok((new_bank, new_gen)) => {
            staged.set_generation(new_gen);
            let mut st = DEV_STATE.lock();
            st.ledger = staged;
            st.active_bank = Some(new_bank);
            Ok(receipt_id)
        }
        Err(DevPersistError::AbortedClean(err)) => {
            kprintln!("[dev] Receipt commit aborted cleanly (id={receipt_id}): {err}");
            Err((500, err))
        }
        Err(DevPersistError::Ambiguous(err)) => {
            kprintln!("[dev] Receipt commit AMBIGUOUS — marking store unavailable: {err}");
            let ret = dev_store_err(&err);
            DEV_STATE.lock().store_unavailable = Some(err);
            Err(ret)
        }
    }
}

/// Strict optional positive integer parser: rejects `null`, `0`, negatives, floats, strings, etc.
fn opt_u64_id(
    obj: &serde_json::Map<String, serde_json::Value>,
    field: &str,
) -> Result<Option<u64>, (u16, String)> {
    match obj.get(field) {
        None => Ok(None),
        Some(v) => match v.as_u64() {
            Some(n) if n >= 1 => Ok(Some(n)),
            _ => {
                let mut msg = String::new();
                write_dev_field_err_into(&mut msg, field, "must be a positive integer");
                Err((400, msg))
            }
        },
    }
}

/// Strict optional non-empty string parser: rejects non-strings or blank strings when present.
fn opt_str<'a>(
    obj: &'a serde_json::Map<String, serde_json::Value>,
    field: &str,
) -> Result<Option<&'a str>, (u16, String)> {
    match obj.get(field) {
        None => Ok(None),
        Some(v) => match v.as_str() {
            Some(s) if !s.trim().is_empty() => Ok(Some(s)),
            _ => {
                let mut msg = String::new();
                write_dev_field_err_into(&mut msg, field, "must be a non-empty string");
                Err((400, msg))
            }
        },
    }
}

/// Strict optional 64-hex SHA-256 parser: rejects non-strings or malformed hex when present.
fn opt_hash32(
    obj: &serde_json::Map<String, serde_json::Value>,
    field: &str,
) -> Result<Option<[u8; 32]>, (u16, String)> {
    match obj.get(field) {
        None => Ok(None),
        Some(v) => match v.as_str() {
            Some(s) => hex_decode_32(s).map(Some).map_err(|e| {
                let mut msg = String::new();
                write_dev_field_err_into(&mut msg, field, "");
                msg.pop();
                msg.push_str(": ");
                msg.push_str(e);
                (400, msg)
            }),
            None => {
                let mut msg = String::new();
                write_dev_field_err_into(
                    &mut msg,
                    field,
                    "must be a 64-character hex SHA-256 string",
                );
                Err((400, msg))
            }
        },
    }
}

/// Strict optional boolean parser.
fn opt_bool(
    obj: &serde_json::Map<String, serde_json::Value>,
    field: &str,
) -> Result<Option<bool>, (u16, String)> {
    match obj.get(field) {
        None => Ok(None),
        Some(v) => v.as_bool().map(Some).ok_or_else(|| {
            let mut msg = String::new();
            write_dev_field_err_into(&mut msg, field, "must be a boolean");
            (400, msg)
        }),
    }
}

/// Strict optional bounded `u64` parser.
fn opt_u64_range(
    obj: &serde_json::Map<String, serde_json::Value>,
    field: &str,
    min: u64,
    max: u64,
) -> Result<Option<u64>, (u16, String)> {
    match obj.get(field) {
        None => Ok(None),
        Some(v) => match v.as_u64() {
            Some(n) if (min..=max).contains(&n) => Ok(Some(n)),
            _ => {
                let mut msg = String::new();
                write_dev_field_range_err_into(&mut msg, field, min, max);
                Err((400, msg))
            }
        },
    }
}

fn trim_map<T>(map: &mut BTreeMap<u64, T>) {
    while map.len() > MAX_TRACKED_JOBS {
        if let Some(&oldest) = map.keys().next() {
            map.remove(&oldest);
        } else {
            break;
        }
    }
}

/// Restores the crash-safe two-bank development receipt ledger and user-authorized autonomy policy
/// from ESP (`/esp/CRANDEV0.DAT` / `/esp/CRANDEV1.DAT`) at boot.
pub fn restore() {
    let io = Fat32DevStoreIo;
    let restored = restore_ledger_from(&io);
    for warn in &restored.warnings {
        kprintln!("[dev] Store warning: {warn}");
    }
    if let Some(bank) = restored.active_bank {
        kprintln!(
            "[dev] Restored dev ledger from bank {bank} gen={} receipts={} policy_rev={}",
            restored.ledger.generation(),
            restored.ledger.receipts().len(),
            restored.ledger.policy().revision
        );
    }
    let suspend = restored.should_suspend_store();
    let mut st = DEV_STATE.lock();
    st.ledger = restored.ledger;
    st.active_bank = restored.active_bank;
    if suspend {
        st.store_unavailable = Some(restored.warnings.join("; "));
        kprintln!(
            "[dev] Store suspended fail-closed at boot (unreadable={} corrupt={}): {}",
            restored.unreadable_banks,
            restored.corrupt_banks,
            st.store_unavailable.as_deref().unwrap_or("")
        );
    }
}

/// Attempts to durably commit the receipt for a completed `driver.trial` job.
/// Retains `pending_driver_trial` on commit failure so subsequent explicit operations retry rather
/// than silently dropping the job's receipt linkage, while avoiding per-frame I/O hammering in
/// background `poll()` when `force_retry` is `false`.
fn flush_pending_driver_trial(force_retry: bool) -> Result<(), (u16, String)> {
    let pending_trial = DEV_STATE.lock().pending_driver_trial.clone();
    let Some(link) = pending_trial else {
        return Ok(());
    };
    if link.commit_failed_once && !force_retry {
        return Ok(());
    }
    let Some((passed, elf_sha256, detail)) = driver_host::completed_trial_summary(link.job_id) else {
        return Ok(());
    };
    let mut rev_detail = String::new();
    write_driver_trial_rev_detail_into(&mut rev_detail, link.revision, &detail);
    match commit_new_receipt(NewReceipt {
        timestamp_ns: cpu::now_nanos(),
        op: DevOp::DriverTrial,
        caller: link.caller,
        ok: passed,
        policy_denied: false,
        subject: &link.name,
        input_sha256: link.source_sha256,
        artifact_sha256: Some(elf_sha256),
        parent_receipt_id: link.parent_receipt_id,
        detail: &rev_detail,
    }) {
        Ok(receipt_id) => {
            let mut st = DEV_STATE.lock();
            if st
                .pending_driver_trial
                .as_ref()
                .is_some_and(|p| p.job_id == link.job_id)
            {
                st.pending_driver_trial = None;
            }
            let key = (link.name, link.revision, elf_sha256, link.source_sha256);
            if passed {
                st.verified_trial_receipts.insert(key, receipt_id);
                while st.verified_trial_receipts.len() > MAX_VERIFIED_TRIAL_RECEIPTS {
                    let Some(oldest_key) = st
                        .verified_trial_receipts
                        .iter()
                        .min_by_key(|(_, rec_id)| **rec_id)
                        .map(|(k, _)| k.clone())
                    else {
                        break;
                    };
                    st.verified_trial_receipts.remove(&oldest_key);
                }
            } else {
                st.verified_trial_receipts.remove(&key);
            }
            Ok(())
        }
        Err((code, err)) => {
            {
                let mut st = DEV_STATE.lock();
                if let Some(p) = st.pending_driver_trial.as_mut()
                    && p.job_id == link.job_id
                {
                    p.commit_failed_once = true;
                }
            }
            kprintln!(
                "[dev] DriverTrial receipt commit failed for job {} (retaining for retry): {err}",
                link.job_id
            );
            Err((code, err))
        }
    }
}

/// Advances pending async `build.submit`, `test.run`, and `driver.trial` receipt tracking without
/// holding `DEV_STATE` across future polls or ESP I/O.
pub fn poll() -> bool {
    let mut busy = false;

    // 1. Poll async native/guest build slot.
    let finished_build = {
        let mut slot = build_slot();
        if slot.busy() {
            slot.tick(cpu::now_nanos);
            if slot.busy() {
                busy = true;
                None
            } else {
                let running_id = DEV_STATE.lock().pending_build.map(|p| p.0);
                running_id.and_then(|id| slot.lookup(id).and_then(|r| r.result()).cloned())
            }
        } else {
            None
        }
    };
    if let Some(mut rep) = finished_build {
        let mut detail = String::new();
        let art_or_err = if rep.ok {
            rep.artifact_name.as_deref().unwrap_or("-")
        } else {
            rep.error.as_deref().unwrap_or("unknown error")
        };
        write_dev_build_detail_into(
            &mut detail,
            rep.build_id,
            rep.ok,
            rep.backend.as_str(),
            art_or_err,
        );
        let mut subject = String::with_capacity(28);
        write_dev_subject_u64_into(&mut subject, "build:", rep.build_id);
        match commit_new_receipt(NewReceipt {
            timestamp_ns: cpu::now_nanos(),
            op: DevOp::BuildSubmit,
            caller: rep.caller,
            ok: rep.ok,
            policy_denied: false,
            subject: &subject,
            input_sha256: Some(rep.source_sha256),
            artifact_sha256: rep.artifact_sha256,
            parent_receipt_id: rep.parent_receipt_id,
            detail: &detail,
        }) {
            Ok(id) => {
                rep.receipt_id = Some(id);
                rep.receipt_error = None;
            }
            Err((_, err)) => {
                rep.receipt_id = None;
                rep.receipt_error = Some(err);
            }
        }
        let mut st = DEV_STATE.lock();
        st.pending_build = None;
        st.builds.insert(rep.build_id, rep);
        trim_map(&mut st.builds);
    }

    // 2. Poll async isolated headless test worker slot.
    let finished_test = {
        let mut slot = test_slot();
        if slot.busy() {
            slot.tick(cpu::now_nanos);
            if slot.busy() {
                busy = true;
                None
            } else {
                let running_id = DEV_STATE.lock().pending_test.map(|p| p.0);
                running_id.and_then(|id| slot.lookup(id).and_then(|r| r.result()).cloned())
            }
        } else {
            None
        }
    };
    if let Some(mut rep) = finished_test {
        let mut detail = String::new();
        write_dev_test_detail_into(
            &mut detail,
            rep.test_id,
            rep.ok,
            rep.exit_code,
            rep.fault_vector,
            rep.error.as_deref().unwrap_or(""),
        );
        let mut subject = String::with_capacity(28);
        write_dev_subject_u64_into(&mut subject, "test:", rep.test_id);
        match commit_new_receipt(NewReceipt {
            timestamp_ns: cpu::now_nanos(),
            op: DevOp::TestRun,
            caller: rep.caller,
            ok: rep.ok,
            policy_denied: false,
            subject: &subject,
            input_sha256: Some(rep.artifact_sha256),
            artifact_sha256: Some(rep.artifact_sha256),
            parent_receipt_id: rep.parent_receipt_id,
            detail: &detail,
        }) {
            Ok(id) => {
                rep.receipt_id = Some(id);
                rep.receipt_error = None;
            }
            Err((_, err)) => {
                rep.receipt_id = None;
                rep.receipt_error = Some(err);
            }
        }
        let mut st = DEV_STATE.lock();
        st.pending_test = None;
        if rep.kind == "kernel_guest"
            && rep.ok
            && let Some(rid) = rep.receipt_id
        {
            st.verified_kernel_guest_receipts
                .insert(rep.artifact_sha256, rid);
            while st.verified_kernel_guest_receipts.len() > MAX_VERIFIED_TRIAL_RECEIPTS {
                let Some(oldest_key) = st
                    .verified_kernel_guest_receipts
                    .iter()
                    .min_by_key(|(_, rec_id)| **rec_id)
                    .map(|(k, _)| *k)
                else {
                    break;
                };
                st.verified_kernel_guest_receipts.remove(&oldest_key);
            }
        }
        st.tests.insert(rep.test_id, rep);
        trim_map(&mut st.tests);
    }

    // 3. Record chained kernel receipt as soon as a tracked `driver.trial` finishes.
    let _ = flush_pending_driver_trial(false);

    busy
}

/// Formats status, chain validity, policy, and active job state as JSON (`GET /dev/status`).
pub fn status_json() -> String {
    let _ = flush_pending_driver_trial(true);
    let build_busy = build_slot().busy();
    let test_busy = test_slot().busy();
    let st = DEV_STATE.lock();
    let chain_valid = st.ledger.verify_chain().is_ok();
    let head = st.ledger.chain_head_hash();
    let mut out = String::with_capacity(640);
    out.push_str("{\"ok\":true,\"store_available\":");
    out.push_str(if st.store_unavailable.is_none() { "true" } else { "false" });
    out.push_str(",\"store_error\":");
    match st.store_unavailable.as_deref() {
        Some(err) => {
            out.push('"');
            push_json_escape_loose(&mut out, err);
            out.push('"');
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"chain_valid\":");
    out.push_str(if chain_valid { "true" } else { "false" });
    out.push_str(",\"chain_head_hash\":\"");
    write_hex32_lower_into(&mut out, &head);
    out.push_str("\",\"chain_anchor_id\":");
    push_u64_dec(&mut out, st.ledger.chain_anchor_id());
    out.push_str(",\"generation\":");
    push_u64_dec(&mut out, st.ledger.generation());
    out.push_str(",\"active_bank\":");
    match st.active_bank {
        Some(b) => push_u64_dec(&mut out, b as u64),
        None => out.push_str("null"),
    }
    out.push_str(",\"receipts_count\":");
    push_u64_dec(&mut out, st.ledger.receipts().len() as u64);
    out.push_str(",\"snapshots_count\":");
    push_u64_dec(&mut out, st.snapshots.len() as u64);
    out.push_str(",\"build_busy\":");
    out.push_str(if build_busy { "true" } else { "false" });
    out.push_str(",\"test_busy\":");
    out.push_str(if test_busy { "true" } else { "false" });
    out.push_str(",\"allocated_bytes\":");
    push_u64_dec(&mut out, process::allocated() as u64);
    out.push_str(",\"policy\":");
    write_autonomy_policy_json_into(&mut out, st.ledger.policy());
    out.push_str("}\n");
    out
}

/// Formats the full hash-chained receipt ledger (`GET /dev/receipts`).
pub fn receipts_json() -> String {
    let _ = flush_pending_driver_trial(true);
    let st = DEV_STATE.lock();
    let chain_valid = st.ledger.verify_chain().is_ok();
    let head = st.ledger.chain_head_hash();
    let anchor = st.ledger.chain_anchor_hash();
    let receipts = st.ledger.receipts();
    let mut out = String::with_capacity(256 + receipts.len() * 512);
    out.push_str("{\"ok\":true,\"chain_valid\":");
    out.push_str(if chain_valid { "true" } else { "false" });
    out.push_str(",\"chain_anchor_id\":");
    push_u64_dec(&mut out, st.ledger.chain_anchor_id());
    out.push_str(",\"chain_anchor_hash\":\"");
    write_hex32_lower_into(&mut out, &anchor);
    out.push_str("\",\"chain_head_hash\":\"");
    write_hex32_lower_into(&mut out, &head);
    out.push_str("\",\"generation\":");
    push_u64_dec(&mut out, st.ledger.generation());
    out.push_str(",\"receipts\":[");
    for (i, r) in receipts.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_dev_receipt_json_into(&mut out, r);
    }
    out.push_str("]}\n");
    out
}

/// Updates the user-authorized autonomy policy (`POST /dev/policy`, strictly `DevCaller::User`).
pub fn set_policy_user_json(body: &str) -> Result<String, (u16, String)> {
    let parsed: serde_json::Value =
        serde_json::from_str(body).map_err(|_| (400, String::from("invalid policy JSON")))?;
    let Some(obj) = parsed.as_object() else {
        return Err((400, String::from("policy payload must be a JSON object")));
    };
    let mut patch = AutonomyPolicyPatch::default();
    for (k, v) in obj {
        let b = v
            .as_bool()
            .ok_or_else(|| (400, format!("policy field '{k}' must be a boolean")))?;
        match k.as_str() {
            "allow_llm_build_and_test" => patch.allow_llm_build_and_test = Some(b),
            "allow_llm_driver_trial" => patch.allow_llm_driver_trial = Some(b),
            "allow_llm_driver_install" => patch.allow_llm_driver_install = Some(b),
            "allow_llm_pci_driver_install" => patch.allow_llm_pci_driver_install = Some(b),
            "allow_llm_kernel_trial" => patch.allow_llm_kernel_trial = Some(b),
            "allow_llm_kernel_promote" => patch.allow_llm_kernel_promote = Some(b),
            "allow_llm_rollback" => patch.allow_llm_rollback = Some(b),
            _ => return Err((400, format!("unknown autonomy policy field '{k}'"))),
        }
    }
    // Stage policy update strictly off-lock on a cloned DevLedger so an unverified policy is
    // never visible in RAM before commit + reconciliation succeeds.
    let _persist = persist_lock();
    let (mut staged, prev_gen, active_bank) = {
        let st = DEV_STATE.lock();
        if let Some(reason) = st.store_unavailable.as_deref() {
            return Err(dev_store_err(reason));
        }
        (st.ledger.clone(), st.ledger.generation(), st.active_bank)
    };
    let updated = staged
        .set_policy(DevCaller::User, patch)
        .map_err(|e| (403, String::from(e)))?;
    let io = Fat32DevStoreIo;
    match commit_ledger_to(&io, &staged, prev_gen, active_bank) {
        Ok((new_bank, new_gen)) => {
            staged.set_generation(new_gen);
            let mut st = DEV_STATE.lock();
            st.ledger = staged;
            st.active_bank = Some(new_bank);
            let mut out = String::with_capacity(264);
            write_dev_policy_ok_json_into(&mut out, updated);
            Ok(out)
        }
        Err(DevPersistError::AbortedClean(err)) => {
            Err((500, format!("failed to persist autonomy policy: {err}")))
        }
        Err(DevPersistError::Ambiguous(err)) => {
            DEV_STATE.lock().store_unavailable = Some(err.clone());
            Err((
                503,
                format!("autonomy policy commit ambiguous; dev store unavailable: {err}"),
            ))
        }
    }
}

/// Cancels an in-flight `build.submit` or `test.run` job (`POST /dev/cancel`), releasing 100% of
/// worker pages before returning and recording a chained receipt.
pub fn cancel_json(body: &str) -> Result<String, (u16, String)> {
    let parsed: serde_json::Value =
        serde_json::from_str(body).map_err(|_| (400, String::from("invalid cancel JSON")))?;
    let Some(obj) = parsed.as_object() else {
        return Err((400, String::from("cancel payload must be a JSON object")));
    };
    let kind = opt_str(obj, "kind")?
        .ok_or_else(|| (400, String::from("cancel requires 'kind' ('build' or 'test')")))?;
    let req_id = opt_u64_id(obj, "id")?;
    match kind {
        "build" => {
            let (id, snap_id, src_sha, backend) = {
                let mut slot = build_slot();
                let Some(running_id) = slot.running_id() else {
                    let mut out = String::with_capacity(80);
                    write_dev_cancel_idle_json_into(&mut out, "build", process::allocated());
                    return Ok(out);
                };
                if req_id.is_some_and(|want| want != running_id) {
                    return Err((404, format!("build {running_id} does not match requested id")));
                }
                let info = DEV_STATE.lock().pending_build;
                let (sid, sha, bk) =
                    info.map_or((0, [0; 32], BuildBackend::NativeProcess), |(_, s, h, b)| {
                        (s, h, b)
                    });
                let cancelled = slot.cancel(running_id, || DevBuildReport {
                    build_id: running_id,
                    snapshot_id: sid,
                    source_sha256: sha,
                    backend: bk,
                    caller: DevCaller::User,
                    parent_receipt_id: None,
                    ok: false,
                    artifact_name: None,
                    artifact_sha256: None,
                    receipt_id: None,
                    receipt_error: None,
                    metrics: String::new(),
                    log: String::new(),
                    error: Some(String::from("build cancelled")),
                });
                if !cancelled {
                    let mut out = String::with_capacity(80);
                    write_dev_cancel_idle_json_into(&mut out, "build", process::allocated());
                    return Ok(out);
                }
                (running_id, sid, sha, bk)
            };
            let mut subj = String::with_capacity(28);
            write_dev_subject_u64_into(&mut subj, "build:", id);
            let mut detail = String::with_capacity(32);
            detail.push_str("build ");
            push_u64_dec(&mut detail, id);
            detail.push_str(" cancelled");
            let commit_res = commit_new_receipt(NewReceipt {
                timestamp_ns: cpu::now_nanos(),
                op: DevOp::BuildSubmit,
                caller: DevCaller::User,
                ok: false,
                policy_denied: false,
                subject: &subj,
                input_sha256: Some(src_sha),
                artifact_sha256: None,
                parent_receipt_id: None,
                detail: &detail,
            });
            let (receipt_id, receipt_error) = match &commit_res {
                Ok(rid) => (Some(*rid), None),
                Err((_, e)) => (None, Some(e.clone())),
            };
            let mut st = DEV_STATE.lock();
            st.pending_build = None;
            st.builds.insert(
                id,
                DevBuildReport {
                    build_id: id,
                    snapshot_id: snap_id,
                    source_sha256: src_sha,
                    backend,
                    caller: DevCaller::User,
                    parent_receipt_id: None,
                    ok: false,
                    artifact_name: None,
                    artifact_sha256: None,
                    receipt_id,
                    receipt_error,
                    metrics: String::new(),
                    log: String::new(),
                    error: Some(String::from("build cancelled")),
                },
            );
            trim_map(&mut st.builds);
            drop(st);
            match commit_res {
                Ok(receipt_id) => {
                    let mut out = String::new();
                    write_dev_cancel_ok_json_into(
                        &mut out,
                        "build",
                        id,
                        receipt_id,
                        process::allocated(),
                    );
                    Ok(out)
                }
                Err((code, err)) => {
                    let mut msg = String::new();
                    write_dev_side_effect_receipt_err_into(&mut msg, &detail, &err);
                    Err((code, msg))
                }
            }
        }
        "test" => {
            let (id, art_sha) = {
                let mut slot = test_slot();
                let Some(running_id) = slot.running_id() else {
                    let mut out = String::with_capacity(80);
                    write_dev_cancel_idle_json_into(&mut out, "test", process::allocated());
                    return Ok(out);
                };
                if req_id.is_some_and(|want| want != running_id) {
                    return Err((404, format!("test {running_id} does not match requested id")));
                }
                let sha = DEV_STATE.lock().pending_test.map_or([0; 32], |(_, h)| h);
                let cancelled = slot.cancel(running_id, || DevTestReport {
                    test_id: running_id,
                    kind: "worker",
                    artifact_sha256: sha,
                    caller: DevCaller::User,
                    parent_receipt_id: None,
                    ok: false,
                    exit_code: -1,
                    fault_vector: None,
                    receipt_id: None,
                    receipt_error: None,
                    stdout: String::new(),
                    stderr: String::new(),
                    error: Some(String::from("test cancelled")),
                });
                if !cancelled {
                    let mut out = String::with_capacity(80);
                    write_dev_cancel_idle_json_into(&mut out, "test", process::allocated());
                    return Ok(out);
                }
                (running_id, sha)
            };
            let mut subj = String::with_capacity(28);
            write_dev_subject_u64_into(&mut subj, "test:", id);
            let mut detail = String::with_capacity(32);
            detail.push_str("test ");
            push_u64_dec(&mut detail, id);
            detail.push_str(" cancelled");
            let commit_res = commit_new_receipt(NewReceipt {
                timestamp_ns: cpu::now_nanos(),
                op: DevOp::TestRun,
                caller: DevCaller::User,
                ok: false,
                policy_denied: false,
                subject: &subj,
                input_sha256: Some(art_sha),
                artifact_sha256: Some(art_sha),
                parent_receipt_id: None,
                detail: &detail,
            });
            let (receipt_id, receipt_error) = match &commit_res {
                Ok(rid) => (Some(*rid), None),
                Err((_, e)) => (None, Some(e.clone())),
            };
            let mut st = DEV_STATE.lock();
            st.pending_test = None;
            st.tests.insert(
                id,
                DevTestReport {
                    test_id: id,
                    kind: "worker",
                    artifact_sha256: art_sha,
                    caller: DevCaller::User,
                    parent_receipt_id: None,
                    ok: false,
                    exit_code: -1,
                    fault_vector: None,
                    receipt_id,
                    receipt_error,
                    stdout: String::new(),
                    stderr: String::new(),
                    error: Some(String::from("test cancelled")),
                },
            );
            trim_map(&mut st.tests);
            drop(st);
            match commit_res {
                Ok(receipt_id) => {
                    let mut out = String::new();
                    write_dev_cancel_ok_json_into(
                        &mut out,
                        "test",
                        id,
                        receipt_id,
                        process::allocated(),
                    );
                    Ok(out)
                }
                Err((code, err)) => {
                    let mut msg = String::new();
                    write_dev_side_effect_receipt_err_into(&mut msg, &detail, &err);
                    Err((code, msg))
                }
            }
        }
        other => Err((
            400,
            format!("unsupported cancel kind '{other}' (expected 'build' or 'test')"),
        )),
    }
}

/// Enforces `AutonomyPolicy` on the legacy `driver` LLM tool so the model cannot bypass policy.
pub(crate) fn authorize_llm_driver_action(
    action: &str,
    name: Option<&str>,
) -> Result<(), String> {
    let subject = name.unwrap_or("driver");
    match action {
        "trial" => check_policy_or_record_denial(
            DevCaller::Llm,
            DevOp::DriverTrial,
            false,
            subject,
            None,
            None,
        )
        .map_err(|(_, e)| e),
        "install" => {
            let (is_pci, elf_sha, src_sha) = name
                .and_then(driver_host::pending_trial_info)
                .map_or((false, None, None), |(_, elf, src, pci)| {
                    (pci, Some(elf), src)
                });
            check_policy_or_record_denial(
                DevCaller::Llm,
                DevOp::DriverInstall,
                is_pci,
                subject,
                src_sha,
                elf_sha,
            )
            .map_err(|(_, e)| e)
        }
        "uninstall" => {
            let is_pci = name.is_some_and(driver_host::installed_driver_is_pci);
            check_policy_or_record_denial(
                DevCaller::Llm,
                DevOp::DriverInstall,
                is_pci,
                subject,
                None,
                None,
            )
            .map_err(|(_, e)| e)
        }
        "rollback" => check_policy_or_record_denial(
            DevCaller::Llm,
            DevOp::Rollback,
            false,
            subject,
            None,
            None,
        )
        .map_err(|(_, e)| e),
        _ => Ok(()),
    }
}

/// Enforces `AutonomyPolicy` on the legacy `boot_slots` LLM tool so the model cannot bypass policy.
pub(crate) fn authorize_llm_boot_slot_action(action: &str) -> Result<(), String> {
    match action {
        "arm_last" => check_policy_or_record_denial(
            DevCaller::Llm,
            DevOp::KernelTrial,
            false,
            "kernel:slot_b",
            None,
            None,
        )
        .map_err(|(_, e)| e),
        "promote" => check_policy_or_record_denial(
            DevCaller::Llm,
            DevOp::KernelPromote,
            false,
            "kernel:stable",
            None,
            None,
        )
        .map_err(|(_, e)| e),
        "clear" => check_policy_or_record_denial(
            DevCaller::Llm,
            DevOp::Rollback,
            false,
            "kernel:recovery",
            None,
            None,
        )
        .map_err(|(_, e)| e),
        _ => Ok(()),
    }
}

/// Returns status for a `test.run` job (`GET /dev/test?id=N`).
pub fn test_status_json(id: u64) -> String {
    let running = test_slot().running_id() == Some(id);
    if running {
        let mut out = String::with_capacity(80);
        write_dev_test_running_json_into(&mut out, id, process::allocated());
        return out;
    }
    let st = DEV_STATE.lock();
    let Some(rep) = st.tests.get(&id) else {
        let mut out = String::with_capacity(64);
        write_dev_test_unknown_json_into(&mut out, id);
        return out;
    };
    let mut out = String::with_capacity(
        320 + rep.stdout.len()
            + rep.stderr.len()
            + rep.error.as_deref().map_or(0, str::len)
            + rep.receipt_error.as_deref().map_or(0, str::len),
    );
    write_dev_test_status_json_into(
        &mut out,
        &DevTestStatusView {
            ok: rep.ok,
            test_id: rep.test_id,
            kind: rep.kind,
            exit_code: rep.exit_code,
            fault_vector: rep.fault_vector,
            artifact_sha256: &rep.artifact_sha256,
            receipt_id: rep.receipt_id,
            receipt_error: rep.receipt_error.as_deref(),
            stdout: &rep.stdout,
            stderr: &rep.stderr,
            error: rep.error.as_deref(),
            allocated_bytes: process::allocated(),
        },
    );
    out
}

fn check_policy_or_record_denial(
    caller: DevCaller,
    op: DevOp,
    is_pci_driver: bool,
    subject: &str,
    input_sha256: Option<[u8; 32]>,
    artifact_sha256: Option<[u8; 32]>,
) -> Result<(), (u16, String)> {
    let policy = {
        let st = DEV_STATE.lock();
        if let Some(reason) = st.store_unavailable.as_deref() {
            return Err(dev_store_err(reason));
        }
        st.ledger.policy()
    };
    if let Err(reason) = policy.authorize(caller, op, is_pci_driver) {
        return match commit_new_receipt(NewReceipt {
            timestamp_ns: cpu::now_nanos(),
            op,
            caller,
            ok: false,
            policy_denied: true,
            subject,
            input_sha256,
            artifact_sha256,
            parent_receipt_id: None,
            detail: reason,
        }) {
            Ok(receipt_id) => {
                let mut msg = String::new();
                write_dev_policy_denial_err_into(&mut msg, reason, Some(receipt_id), None);
                Err((403, msg))
            }
            Err((503, err)) => {
                let mut msg = String::new();
                write_dev_policy_503_err_into(&mut msg, reason, &err);
                Err((503, msg))
            }
            Err((_, err)) => {
                let mut msg = String::new();
                write_dev_policy_denial_err_into(&mut msg, reason, None, Some(&err));
                Err((403, msg))
            }
        };
    }
    Ok(())
}

/// Returns true when a `/dev/op` or `/dev/llm_op` payload requests a kernel slot operation
/// that performs large ESP I/O and should run asynchronously via [`start_kernel_op_http`].
pub fn is_async_kernel_op(body: &str) -> bool {
    let Ok(parsed) = serde_json::from_str::<serde_json::Value>(body) else {
        return false;
    };
    let Some(obj) = parsed.as_object() else {
        return false;
    };
    match obj.get("op").and_then(|v| v.as_str()).and_then(DevOp::from_name) {
        Some(DevOp::KernelTrial | DevOp::KernelPromote) => true,
        Some(DevOp::Rollback) => obj.get("target").and_then(|v| v.as_str()) == Some("kernel"),
        _ => false,
    }
}

/// Runs `kernel.trial`, `kernel.promote`, or `rollback(target="kernel")` asynchronously on the
/// `boot_slots` worker queue so kernel ELF reads/writes never stall the desktop core.
pub fn start_kernel_op_http(client: crate::net::HttpClient, caller: DevCaller, body: String) {
    boot_slots::enqueue_async(async move {
        let reply = exec_kernel_op_later(caller, &body).await;
        match reply {
            Ok(json) => client.answer(&json),
            Err((code, err)) => {
                let mut json = String::with_capacity(32 + err.len());
                write_dev_error_json_into(&mut json, &err);
                client.answer_status(crate::net::dev_http_status(code), &json);
            }
        }
    });
}

async fn exec_kernel_op_later(caller: DevCaller, body: &str) -> Result<String, (u16, String)> {
    let parsed: serde_json::Value =
        serde_json::from_str(body).map_err(|_| (400, String::from("invalid dev op JSON")))?;
    let Some(obj) = parsed.as_object() else {
        return Err((400, String::from("dev op payload must be a JSON object")));
    };
    let op_str = obj
        .get("op")
        .and_then(|v| v.as_str())
        .ok_or_else(|| (400, String::from("missing string field 'op'")))?;
    match DevOp::from_name(op_str) {
        Some(DevOp::KernelTrial) => handle_kernel_trial_later(caller, obj).await,
        Some(DevOp::KernelPromote) => handle_kernel_promote_later(caller).await,
        Some(DevOp::Rollback) => handle_rollback_kernel_later(caller).await,
        _ => exec_op_json(caller, body),
    }
}

/// Dispatches any of the 11 structured autonomous development API operations under the given
/// caller trust domain (`DevCaller::User` or `DevCaller::Llm`).
pub fn exec_op_json(caller: DevCaller, body: &str) -> Result<String, (u16, String)> {
    let parsed: serde_json::Value =
        serde_json::from_str(body).map_err(|_| (400, String::from("invalid dev op JSON")))?;
    let Some(obj) = parsed.as_object() else {
        return Err((400, String::from("dev op payload must be a JSON object")));
    };
    let op_str = obj
        .get("op")
        .and_then(|v| v.as_str())
        .ok_or_else(|| (400, String::from("missing string field 'op'")))?;
    let Some(op) = DevOp::from_name(op_str) else {
        return Err((
            400,
            format!("unsupported dev op '{op_str}' (expected one of the 11 structured dev ops)"),
        ));
    };

    match op {
        DevOp::HardwareInspect => handle_hardware_inspect(caller),
        DevOp::SourceSearch => handle_source_search(caller, obj),
        DevOp::SourcePatch => handle_source_patch(caller, obj),
        DevOp::BuildSubmit => handle_build_submit(caller, obj),
        DevOp::BuildStatus => handle_build_status(obj),
        DevOp::TestRun => handle_test_run(caller, obj),
        DevOp::DriverTrial => handle_driver_trial(caller, obj),
        DevOp::DriverInstall => handle_driver_install(caller, obj),
        DevOp::KernelTrial => handle_kernel_trial(caller, obj),
        DevOp::KernelPromote => handle_kernel_promote(caller),
        DevOp::Rollback => handle_rollback(caller, obj),
    }
}

fn handle_hardware_inspect(caller: DevCaller) -> Result<String, (u16, String)> {
    let pci_list = pci::devices();
    let usb_list = xhci::list_devices();
    let generic_list = xhci::generic_usb_devices();
    let iommu_hw = driver_host::iommu_hw_present();
    let iommu_iso = driver_host::iommu_pci_isolatable();
    let active_slot = boot_slots::active_slot_label();
    let mut detail = String::with_capacity(80 + active_slot.len());
    write_hardware_inspect_detail_into(
        &mut detail,
        pci_list.len(),
        usb_list.len(),
        generic_list.len(),
        iommu_iso,
        active_slot,
    );
    let receipt_id = commit_new_receipt(NewReceipt {
        timestamp_ns: cpu::now_nanos(),
        op: DevOp::HardwareInspect,
        caller,
        ok: true,
        policy_denied: false,
        subject: "hardware",
        input_sha256: None,
        artifact_sha256: None,
        parent_receipt_id: None,
        detail: &detail,
    })?;
    let mut out = String::with_capacity(
        256 + pci_list.len() * 112 + usb_list.len() * 88 + generic_list.len() * 96,
    );
    out.push_str("{\"ok\":true,\"op\":\"hardware.inspect\",\"receipt_id\":");
    push_u64_dec(&mut out, receipt_id);
    out.push_str(",\"receipt_persisted\":true,\"iommu_hw_present\":");
    out.push_str(if iommu_hw { "true" } else { "false" });
    out.push_str(",\"iommu_pci_isolatable\":");
    out.push_str(if iommu_iso { "true" } else { "false" });
    out.push_str(",\"active_boot_slot\":\"");
    out.push_str(active_slot);
    out.push_str("\",\"pci\":[");
    for (i, d) in pci_list.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"bdf\":\"");
        push_hex_u8(&mut out, d.bus);
        out.push(':');
        push_hex_u8(&mut out, d.dev);
        out.push('.');
        push_u64_dec(&mut out, u64::from(d.func));
        out.push_str("\",\"id\":\"");
        push_hex_u16(&mut out, d.vendor);
        out.push(':');
        push_hex_u16(&mut out, d.device);
        out.push_str("\",\"class\":\"");
        push_hex_u8(&mut out, d.class);
        out.push(':');
        push_hex_u8(&mut out, d.subclass);
        out.push(':');
        push_hex_u8(&mut out, d.prog_if);
        out.push_str("\",\"name\":\"");
        push_json_escape_loose(&mut out, d.class_name());
        out.push_str("\"}");
    }
    out.push_str("],\"usb\":[");
    for (i, u) in usb_list.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"id\":\"");
        push_hex_u16(&mut out, u.vendor);
        out.push(':');
        push_hex_u16(&mut out, u.product);
        out.push_str("\",\"port\":");
        push_u64_dec(&mut out, u64::from(u.port));
        out.push_str(",\"speed\":");
        push_u64_dec(&mut out, u64::from(u.speed));
        out.push_str(",\"class\":\"");
        push_hex_u8(&mut out, u.dev_class);
        out.push(':');
        push_hex_u8(&mut out, u.dev_subclass);
        out.push(':');
        push_hex_u8(&mut out, u.dev_proto);
        out.push_str("\"}");
    }
    out.push_str("],\"mediated_usb\":[");
    for (i, g) in generic_list.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"instance_id\":");
        push_u64_dec(&mut out, g.instance_id);
        out.push_str(",\"id\":\"");
        push_hex_u16(&mut out, g.vendor_id);
        out.push(':');
        push_hex_u16(&mut out, g.product_id);
        out.push_str("\",\"iface\":");
        push_u64_dec(&mut out, u64::from(g.interface));
        out.push_str(",\"class\":\"");
        push_hex_u8(&mut out, g.class);
        out.push(':');
        push_hex_u8(&mut out, g.subclass);
        out.push(':');
        push_hex_u8(&mut out, g.protocol);
        out.push_str("\"}");
    }
    out.push_str("]}\n");
    Ok(out)
}

fn handle_source_search(
    caller: DevCaller,
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<String, (u16, String)> {
    ensure_store_available()?;
    let query = opt_str(obj, "query")?
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| (400, String::from("source.search requires non-empty 'query'")))?;
    let snapshot_id = opt_u64_id(obj, "snapshot_id")?;
    let limit = opt_u64_range(obj, "limit", 1, 25)?.map_or(10usize, |n| n as usize);

    let snap_hits = DEV_STATE.lock().snapshots.search(query, snapshot_id, limit);
    let zim_hits = if zim::archive_count() > 0 {
        zim::search(query, None, None, limit)
            .map(|(hits, _, _)| hits)
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let mut detail = String::with_capacity(48 + query.len());
    write_source_search_detail_into(&mut detail, query, snap_hits.len(), zim_hits.len());
    let receipt_id = commit_new_receipt(NewReceipt {
        timestamp_ns: cpu::now_nanos(),
        op: DevOp::SourceSearch,
        caller,
        ok: true,
        policy_denied: false,
        subject: query,
        input_sha256: None,
        artifact_sha256: None,
        parent_receipt_id: None,
        detail: &detail,
    })?;
    let mut out =
        String::with_capacity(192 + query.len() + snap_hits.len() * 140 + zim_hits.len() * 120);
    out.push_str("{\"ok\":true,\"op\":\"source.search\",\"receipt_id\":");
    push_u64_dec(&mut out, receipt_id);
    out.push_str(",\"receipt_persisted\":true,\"query\":\"");
    push_json_escape_loose(&mut out, query);
    out.push_str("\",\"snapshot_hits\":[");
    for (i, h) in snap_hits.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"snapshot_id\":");
        push_u64_dec(&mut out, h.snapshot_id);
        out.push_str(",\"path\":\"");
        push_json_escape_loose(&mut out, &h.path);
        out.push_str("\",\"line\":");
        push_u64_dec(&mut out, h.line as u64);
        out.push_str(",\"excerpt\":\"");
        push_json_escape_loose(&mut out, &h.excerpt);
        out.push_str("\"}");
    }
    out.push_str("],\"doc_hits\":[");
    for (i, h) in zim_hits.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"archive\":\"");
        push_json_escape_loose(&mut out, &h.archive);
        out.push_str("\",\"title\":\"");
        push_json_escape_loose(&mut out, &h.title);
        out.push_str("\",\"path\":\"");
        push_json_escape_loose(&mut out, &h.path);
        out.push_str("\"}");
    }
    out.push_str("]}\n");
    Ok(out)
}

fn handle_source_patch(
    caller: DevCaller,
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<String, (u16, String)> {
    check_policy_or_record_denial(caller, DevOp::SourcePatch, false, "source.patch", None, None)?;
    let parent_id = opt_u64_id(obj, "parent_id")?;
    let Some(files_obj) = obj.get("files").and_then(|v| v.as_object()) else {
        return Err((
            400,
            String::from("source.patch requires object field 'files' mapping paths to UTF-8 strings or null"),
        ));
    };
    let mut patches = Vec::with_capacity(files_obj.len());
    for (path, val) in files_obj {
        if val.is_null() {
            patches.push((path.clone(), None));
        } else if let Some(text) = val.as_str() {
            patches.push((path.clone(), Some(text.as_bytes().to_vec())));
        } else {
            return Err((
                400,
                format!("source.patch file '{path}' value must be a string or null"),
            ));
        }
    }
    // Stage snapshot off-lock on a clone and publish it ONLY after durable receipt commit succeeds.
    let mut staged_snapshots = DEV_STATE.lock().snapshots.clone();
    let snap = staged_snapshots
        .create_snapshot(parent_id, &patches)
        .map_err(|e| (422, e))?;
    let mut detail = String::with_capacity(40);
    write_source_patch_detail_into(&mut detail, snap.id, snap.files.len());
    let mut subject = String::with_capacity(24);
    write_dev_subject_u64_into(&mut subject, "snap:", snap.id);
    let receipt_id = commit_new_receipt(NewReceipt {
        timestamp_ns: cpu::now_nanos(),
        op: DevOp::SourcePatch,
        caller,
        ok: true,
        policy_denied: false,
        subject: &subject,
        input_sha256: None,
        artifact_sha256: Some(snap.sha256),
        parent_receipt_id: None,
        detail: &detail,
    })?;
    DEV_STATE.lock().snapshots = staged_snapshots;
    let mut out = String::with_capacity(224 + snap.files.len() * 32);
    out.push_str("{\"ok\":true,\"op\":\"source.patch\",\"receipt_id\":");
    push_u64_dec(&mut out, receipt_id);
    out.push_str(",\"receipt_persisted\":true,\"snapshot_id\":");
    push_u64_dec(&mut out, snap.id);
    out.push_str(",\"parent_id\":");
    match snap.parent_id {
        Some(p) => push_u64_dec(&mut out, p),
        None => out.push_str("null"),
    }
    out.push_str(",\"source_sha256\":\"");
    write_hex32_lower_into(&mut out, &snap.sha256);
    out.push_str("\",\"files\":[");
    for (i, k) in snap.files.keys().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        push_json_escape_loose(&mut out, k);
        out.push('"');
    }
    out.push_str("]}\n");
    Ok(out)
}

fn handle_build_submit(
    caller: DevCaller,
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<String, (u16, String)> {
    let snapshot_id = opt_u64_id(obj, "snapshot_id")?;
    let expected_sha = opt_hash32(obj, "source_sha256")?;
    let (snap_id, src_sha, files_owned) = {
        let st = DEV_STATE.lock();
        let found = match (snapshot_id, expected_sha) {
            (Some(id), _) => st.snapshots.get(id),
            (None, Some(h)) => st.snapshots.get_by_sha256(h),
            (None, None) => st.snapshots.latest(),
        };
        let snap = found.ok_or_else(|| (404, String::from("no matching immutable source snapshot found")))?;
        if let Some(exp) = expected_sha
            && snap.sha256 != exp
        {
            return Err((
                422,
                String::from("declared source_sha256 does not match immutable snapshot digest"),
            ));
        }
        let files_owned: Vec<(String, Vec<u8>)> = snap
            .files
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        (snap.id, snap.sha256, files_owned)
    };
    let mut subject = String::with_capacity(24);
    write_dev_subject_u64_into(&mut subject, "snap:", snap_id);
    check_policy_or_record_denial(
        caller,
        DevOp::BuildSubmit,
        false,
        &subject,
        Some(src_sha),
        None,
    )?;

    let backend = match opt_str(obj, "backend")? {
        None | Some("native_process") => BuildBackend::NativeProcess,
        Some("linux_guest") => BuildBackend::LinuxGuest,
        Some(other) => {
            return Err((
                400,
                format!("unsupported build backend '{other}' (expected 'native_process' or 'linux_guest')"),
            ));
        }
    };
    let layout = match opt_str(obj, "layout")? {
        None | Some("standalone") => NativeLayout::Standalone,
        Some("sandbox") => NativeLayout::Sandbox,
        Some("kernel") => NativeLayout::Kernel,
        Some(other) => {
            return Err((
                400,
                format!("unsupported build layout '{other}' (expected 'standalone', 'sandbox', or 'kernel')"),
            ));
        }
    };
    let compiler_build = opt_u64_id(obj, "compiler_build")?;
    let linker_build = opt_u64_id(obj, "linker_build")?;
    let native_spec = NativeBuildSpec {
        layout,
        exec: false,
        frozen: None,
        compiler_build,
        linker_build,
    };
    let kernel_output = opt_str(obj, "kernel_output")?.map(String::from);
    let kernel_output = if backend == BuildBackend::NativeProcess {
        native_spec
            .resolve_kernel_output(kernel_output)
            .map_err(|msg| (400, msg))?
    } else {
        kernel_output
    };
    let parent_receipt_id = DEV_STATE
        .lock()
        .ledger
        .receipts()
        .iter()
        .rev()
        .find(|r| r.op == DevOp::SourcePatch && r.ok && r.artifact_sha256 == Some(src_sha))
        .map(|r| r.id);

    // Allocate build_id strictly INSIDE `Slot::start` so a rejected 409 duplicate submit never
    // calls `begin_build()` or invalidates a live build's active generation.
    let build_id = {
        let mut slot = build_slot();
        if slot.busy() {
            return Err((409, String::from("a dev build.submit job is already running")));
        }
        let receipt = slot
            .start(|| {
                let build_id = build_service::begin_build();
                (build_id, async move {
                    let refs: Vec<(&str, &[u8])> = files_owned
                        .iter()
                        .map(|(k, v)| (k.as_str(), v.as_slice()))
                        .collect();
                    let req = WorkspaceRequest {
                        backend,
                        files: &refs,
                        surface: None,
                        linux: LinuxGuestConfig::default(),
                        native: native_spec,
                    };
                    match build_service::run_workspace(req).await {
                        Ok(exec) => {
                            let is_kernel = kernel_output.is_some();
                            let publish_res = build_service::publish_build(
                                build_id,
                                exec.backend,
                                exec.out_files,
                                kernel_output.clone(),
                            );
                            let (ok, art_name, art_sha, error) = match publish_res {
                                Err(err) => (false, None, None, Some(String::from(err))),
                                Ok(()) => match build_service::build_output(
                                    Some(build_id),
                                    kernel_output.as_deref(),
                                    is_kernel,
                                ) {
                                    Ok((name, bytes)) if bytes.starts_with(b"\x7fELF") => {
                                        (true, Some(name), Some(sha256(&bytes)), None)
                                    }
                                    Ok(_) => (
                                        false,
                                        None,
                                        None,
                                        Some(String::from("build produced no published ELF artifact")),
                                    ),
                                    Err(err) => (
                                        false,
                                        None,
                                        None,
                                        Some(format!("build produced no published ELF artifact: {err}")),
                                    ),
                                },
                            };
                            DevBuildReport {
                                build_id,
                                snapshot_id: snap_id,
                                source_sha256: src_sha,
                                backend: exec.backend,
                                caller,
                                parent_receipt_id,
                                ok,
                                artifact_name: art_name,
                                artifact_sha256: art_sha,
                                receipt_id: None,
                                receipt_error: None,
                                metrics: exec.metrics,
                                log: exec.fallback_log,
                                error,
                            }
                        }
                        Err(err) => DevBuildReport {
                            build_id,
                            snapshot_id: snap_id,
                            source_sha256: src_sha,
                            backend,
                            caller,
                            parent_receipt_id,
                            ok: false,
                            artifact_name: None,
                            artifact_sha256: None,
                            receipt_id: None,
                            receipt_error: None,
                            metrics: String::new(),
                            log: String::new(),
                            error: Some(err),
                        },
                    }
                })
            })
            .map_err(|e| (409, String::from(e)))?;
        receipt.id
    };

    {
        let mut st = DEV_STATE.lock();
        st.pending_build = Some((build_id, snap_id, src_sha, backend));
        st.last_build_id = Some(build_id);
    }

    let mut out = String::with_capacity(192);
    write_dev_build_submit_json_into(&mut out, build_id, snap_id, &src_sha, backend.as_str());
    Ok(out)
}

fn handle_build_status(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<String, (u16, String)> {
    let req_id = if obj.contains_key("build_id") {
        opt_u64_id(obj, "build_id")?
    } else {
        opt_u64_id(obj, "id")?
    };
    let id = match req_id {
        Some(v) => v,
        None => DEV_STATE
            .lock()
            .last_build_id
            .ok_or_else(|| (404, String::from("no build.submit job recorded")))?,
    };
    if build_slot().running_id() == Some(id) {
        let info = DEV_STATE.lock().pending_build;
        let (snap_id, sha_opt, backend) = match info {
            Some((_, sid, sha, b)) => (sid, Some(sha), b.as_str()),
            None => (0, None, "native_process"),
        };
        let mut out = String::with_capacity(224);
        write_dev_build_running_json_into(
            &mut out,
            id,
            snap_id,
            sha_opt.as_ref(),
            backend,
            process::allocated(),
        );
        return Ok(out);
    }
    let st = DEV_STATE.lock();
    let Some(rep) = st.builds.get(&id) else {
        return Err((404, format!("unknown build_id {id}")));
    };
    let mut out = String::with_capacity(
        420 + rep.metrics.len()
            + rep.log.len()
            + rep.artifact_name.as_deref().map_or(0, str::len)
            + rep.error.as_deref().map_or(0, str::len)
            + rep.receipt_error.as_deref().map_or(0, str::len),
    );
    write_dev_build_status_json_into(
        &mut out,
        &DevBuildStatusView {
            ok: rep.ok,
            build_id: rep.build_id,
            snapshot_id: rep.snapshot_id,
            source_sha256: &rep.source_sha256,
            backend: rep.backend.as_str(),
            artifact_name: rep.artifact_name.as_deref(),
            artifact_sha256: rep.artifact_sha256.as_ref(),
            receipt_id: rep.receipt_id,
            receipt_error: rep.receipt_error.as_deref(),
            metrics: &rep.metrics,
            log: &rep.log,
            error: rep.error.as_deref(),
            allocated_bytes: process::allocated(),
        },
    );
    Ok(out)
}

fn handle_test_run(
    caller: DevCaller,
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<String, (u16, String)> {
    // Allow polling an existing test run by strict positive `test_id` without re-launching.
    if let Some(tid) = opt_u64_id(obj, "test_id")? {
        return Ok(test_status_json(tid));
    }
    check_policy_or_record_denial(caller, DevOp::TestRun, false, "test.run", None, None)?;

    let kind = match opt_str(obj, "kind")?.unwrap_or("worker") {
        "worker" => "worker",
        "kernel_guest" => "kernel_guest",
        other => {
            return Err((
                400,
                format!("unsupported test.run kind '{other}' (expected 'worker' or 'kernel_guest')"),
            ));
        }
    };
    let is_kernel_guest = kind == "kernel_guest";
    if is_kernel_guest && !crate::svm::is_supported() {
        return Err((
            501,
            String::from("disposable candidate-kernel test guest requires AMD SVM"),
        ));
    }

    let build_id = opt_u64_id(obj, "build_id")?;
    let artifact = opt_str(obj, "artifact")?;
    let esp_file = opt_str(obj, "elf")?;
    let expected_sha = opt_hash32(obj, "artifact_sha256")?;
    let max_elf_bytes = if is_kernel_guest {
        cranos_boot_info::slots::MAX_IMAGE
    } else {
        16 * 1024 * 1024
    };
    let (elf, parent_receipt_id) = match (build_id, esp_file) {
        (Some(_), Some(_)) => {
            return Err((
                400,
                String::from("test.run cannot specify both 'build_id' and 'elf'"),
            ));
        }
        (Some(bid), None) => {
            let (_name, bytes) =
                build_service::build_output(Some(bid), artifact, is_kernel_guest)
                    .map_err(|e| (422, e))?;
            let actual_sha = sha256(&bytes);
            let parent = DEV_STATE
                .lock()
                .builds
                .get(&bid)
                .filter(|rep| rep.ok && rep.artifact_sha256 == Some(actual_sha))
                .and_then(|rep| rep.receipt_id);
            (bytes, parent)
        }
        (None, Some(esp_name)) => {
            if !cranos_runtime::service::valid_filename(esp_name) {
                return Err((400, format!("invalid ESP test ELF name '{esp_name}'")));
            }
            let mut path = String::new();
            write_esp_cranos_path_into(&mut path, esp_name);
            let bytes = fat32::read_complete(&path, max_elf_bytes)
                .map_err(|e| (422, String::from(e)))?;
            (bytes, None)
        }
        (None, None) => {
            return Err((400, String::from("test.run requires 'build_id' or 'elf'")));
        }
    };
    let actual_sha = sha256(&elf);
    if let Some(exp) = expected_sha
        && actual_sha != exp
    {
        return Err((
            422,
            String::from("declared artifact_sha256 does not match test ELF digest"),
        ));
    }
    let timeout_ms = opt_u64_range(obj, "timeout_ms", 100, 30_000)?.unwrap_or(5_000);
    let max_exits = opt_u64_range(obj, "max_exits", 64, 500_000)?.unwrap_or(200_000) as u32;
    if is_kernel_guest {
        cranos_runtime::kernel_guest::plan_candidate_kernel(&elf)
            .map_err(|e| (422, String::from(e)))?;
    }
    let args: Vec<String> = match obj.get("args") {
        Some(serde_json::Value::Array(arr)) => {
            let mut parsed = Vec::with_capacity(arr.len());
            for v in arr {
                let s = v
                    .as_str()
                    .ok_or_else(|| (400, String::from("test.run 'args' entries must be strings")))?;
                parsed.push(String::from(s));
            }
            parsed
        }
        None => alloc::vec![String::from("test")],
        Some(_) => return Err((400, String::from("test.run 'args' must be an array"))),
    };

    let test_id = {
        let mut slot = test_slot();
        if slot.busy() {
            return Err((409, String::from("a dev test.run worker is already running")));
        }
        let receipt = slot
            .start(|| {
                let test_id = NEXT_TEST_ID.fetch_add(1, Ordering::Relaxed);
                (test_id, async move {
                    if is_kernel_guest {
                        return match crate::svm::run_candidate_kernel_guest(
                            &elf, timeout_ms, max_exits,
                        )
                        .await
                        {
                            Ok(rep) => {
                                let mut stderr = String::new();
                                write_kernel_guest_stderr_into(
                                    &mut stderr,
                                    &KernelGuestStderrView {
                                        marker_seen: rep.marker_seen,
                                        mem_mib: rep.mem_mib,
                                        total_exits: u64::from(rep.total_exits),
                                        elapsed_ms: rep.elapsed_ms,
                                        guest_rax: rep.guest_rax,
                                        guest_rip: rep.guest_rip,
                                        arena_reclaimed: rep.arena_reclaimed,
                                    },
                                );
                                DevTestReport {
                                    test_id,
                                    kind: "kernel_guest",
                                    artifact_sha256: actual_sha,
                                    caller,
                                    parent_receipt_id,
                                    ok: rep.passed,
                                    exit_code: rep.exit_code as i32,
                                    fault_vector: (!rep.passed
                                        && (rep.exit_code
                                            == cranos_runtime::kernel_guest::VMEXIT_EXCP_DF
                                            || rep.exit_code
                                                == cranos_runtime::kernel_guest::VMEXIT_SHUTDOWN))
                                        .then_some(rep.exit_code),
                                    receipt_id: None,
                                    receipt_error: None,
                                    stdout: rep.serial,
                                    stderr,
                                    error: rep.failure_reason,
                                }
                            }
                            Err(err) => DevTestReport {
                                test_id,
                                kind: "kernel_guest",
                                artifact_sha256: actual_sha,
                                caller,
                                parent_receipt_id,
                                ok: false,
                                exit_code: -1,
                                fault_vector: None,
                                receipt_id: None,
                                receipt_error: None,
                                stdout: String::new(),
                                stderr: String::new(),
                                error: Some(err),
                            },
                        };
                    }
                    let cfg = WorkerConfig {
                        args,
                        ..WorkerConfig::default()
                    };
                    match HeadlessProcess::load(&elf, cfg) {
                        Ok(proc) => match worker::run_loaded_worker(proc, Workspace::default()).await {
                            Ok((out, _ws)) => {
                                let ok = out.exit_code == 0 && out.fault_vector.is_none();
                                DevTestReport {
                                    test_id,
                                    kind: "worker",
                                    artifact_sha256: actual_sha,
                                    caller,
                                    parent_receipt_id,
                                    ok,
                                    exit_code: out.exit_code,
                                    fault_vector: out.fault_vector,
                                    receipt_id: None,
                                    receipt_error: None,
                                    stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
                                    stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
                                    error: (!ok).then(|| {
                                        format!(
                                            "worker exited code={} fault={:?}",
                                            out.exit_code, out.fault_vector
                                        )
                                    }),
                                }
                            }
                            Err(err) => DevTestReport {
                                test_id,
                                kind: "worker",
                                artifact_sha256: actual_sha,
                                caller,
                                parent_receipt_id,
                                ok: false,
                                exit_code: -1,
                                fault_vector: None,
                                receipt_id: None,
                                receipt_error: None,
                                stdout: String::new(),
                                stderr: String::new(),
                                error: Some(err),
                            },
                        },
                        Err(err) => DevTestReport {
                            test_id,
                            kind: "worker",
                            artifact_sha256: actual_sha,
                            caller,
                            parent_receipt_id,
                            ok: false,
                            exit_code: -1,
                            fault_vector: None,
                            receipt_id: None,
                            receipt_error: None,
                            stdout: String::new(),
                            stderr: String::new(),
                            error: Some(err),
                        },
                    }
                })
            })
            .map_err(|e| (409, String::from(e)))?;
        receipt.id
    };

    {
        let mut st = DEV_STATE.lock();
        st.pending_test = Some((test_id, actual_sha));
        st.last_test_id = Some(test_id);
    }

    let mut out = String::new();
    write_dev_test_submit_json_into(&mut out, kind, test_id, &actual_sha);
    Ok(out)
}

fn handle_driver_trial(
    caller: DevCaller,
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<String, (u16, String)> {
    let name = opt_str(obj, "name")?.unwrap_or("driver");
    let revision = opt_u64_range(obj, "revision", 1, u64::from(u32::MAX))?
        .map_or(1u32, |n| n as u32);
    let build_id = opt_u64_id(obj, "build_id")?;
    let artifact = opt_str(obj, "artifact")?;
    let esp_elf = opt_str(obj, "elf")?;
    let declared_src = opt_hash32(obj, "source_sha256")?;
    check_policy_or_record_denial(
        caller,
        DevOp::DriverTrial,
        false,
        name,
        declared_src,
        None,
    )?;
    flush_pending_driver_trial(true)?;

    // Derive authoritative source digest and build parent receipt strictly from the exact
    // `build_id` report + actual ELF artifact digest. An unrelated ESP binary must never acquire
    // the source lineage of a different build.
    let (authoritative_src, parent_receipt_id) = match (build_id, esp_elf) {
        (Some(_), Some(_)) => {
            return Err((
                400,
                String::from("driver.trial cannot specify both 'build_id' and 'elf'"),
            ));
        }
        (None, None) => {
            return Err((
                400,
                String::from("driver.trial requires 'build_id' or 'elf'"),
            ));
        }
        (Some(bid), None) => {
            let (_art_name, bytes) = build_service::build_output(Some(bid), artifact, false)
                .map_err(|e| (422, e))?;
            let actual_elf_sha = sha256(&bytes);
            let maybe_rep = DEV_STATE.lock().builds.get(&bid).cloned();
            match maybe_rep {
                Some(rep) => {
                    if !rep.ok || rep.artifact_sha256 != Some(actual_elf_sha) {
                        return Err((
                            422,
                            String::from("build artifact digest does not match authoritative build report"),
                        ));
                    }
                    let Some(build_rec_id) = rep.receipt_id else {
                        return Err((
                            422,
                            String::from("build receipt was not durably committed; refusing unverified lineage"),
                        ));
                    };
                    if let Some(decl) = declared_src
                        && decl != rep.source_sha256
                    {
                        return Err((
                            422,
                            String::from("declared source_sha256 does not match authoritative build source digest"),
                        ));
                    }
                    (Some(rep.source_sha256), Some(build_rec_id))
                }
                None => {
                    if declared_src.is_some() {
                        return Err((
                            422,
                            String::from("cannot attach unverified source_sha256 without an authoritative dev build report"),
                        ));
                    }
                    (None, None)
                }
            }
        }
        (None, Some(_)) => {
            if declared_src.is_some() {
                return Err((
                    422,
                    String::from("cannot attach source_sha256 to an external ESP binary without matching build_id"),
                ));
            }
            (None, None)
        }
    };

    let mut body_bytes = Vec::with_capacity(256);
    body_bytes.push(b'{');
    let mut first = true;
    for (k, v) in obj {
        if k == "source_sha256" {
            continue;
        }
        if !first {
            body_bytes.push(b',');
        }
        first = false;
        serde_json::to_writer(&mut body_bytes, k)
            .map_err(|_| (400, String::from("encode error")))?;
        body_bytes.push(b':');
        serde_json::to_writer(&mut body_bytes, v)
            .map_err(|_| (400, String::from("encode error")))?;
    }
    if let Some(src) = authoritative_src {
        if !first {
            body_bytes.push(b',');
        }
        body_bytes.extend_from_slice(b"\"source_sha256\":\"");
        let mut hex_buf = String::with_capacity(64);
        write_hex32_lower_into(&mut hex_buf, &src);
        body_bytes.extend_from_slice(hex_buf.as_bytes());
        body_bytes.push(b'"');
    }
    body_bytes.push(b'}');
    let body = String::from_utf8(body_bytes).map_err(|_| (400, String::from("encode error")))?;
    let resp = match driver_host::trial_json(&body) {
        Ok(resp) => resp,
        Err(err) => {
            return match commit_new_receipt(NewReceipt {
                timestamp_ns: cpu::now_nanos(),
                op: DevOp::DriverTrial,
                caller,
                ok: false,
                policy_denied: false,
                subject: name,
                input_sha256: authoritative_src,
                artifact_sha256: None,
                parent_receipt_id,
                detail: &err,
            }) {
                Ok(_) => Err((422, err)),
                Err((503, pe)) => Err((503, pe)),
                Err((_, pe)) => {
                    let mut msg = String::new();
                    write_dev_err_receipt_unpersisted_into(&mut msg, &err, &pe);
                    Err((422, msg))
                }
            };
        }
    };
    if let Some(job_id) = extract_json_u64(&resp, "id") {
        let mut st = DEV_STATE.lock();
        // Starting a new trial supersedes any prior verified trial receipt for this driver name.
        st.verified_trial_receipts.retain(|(k_name, _, _, _), _| k_name != name);
        st.pending_driver_trial = Some(PendingDriverTrialLink {
            job_id,
            name: String::from(name),
            revision,
            caller,
            source_sha256: authoritative_src,
            parent_receipt_id,
            commit_failed_once: false,
        });
    }
    Ok(resp)
}

fn handle_driver_install(
    caller: DevCaller,
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<String, (u16, String)> {
    let flush_res = flush_pending_driver_trial(true);
    let name = opt_str(obj, "name")?
        .ok_or_else(|| (400, String::from("driver.install requires string field 'name'")))?;
    let _rev_check = opt_u64_id(obj, "revision")?;
    let _src_check = opt_hash32(obj, "source_sha256")?;
    let _elf_check = opt_hash32(obj, "elf_sha256")?;

    // Query kernel-authoritative pending trial state so the caller cannot lie about PCI device
    // class or forge a passing trial receipt.
    let pending_info = driver_host::pending_trial_info(name);
    let (is_pci, elf_sha, src_sha) = match pending_info {
        Some((_rev, elf_sha, src_sha, is_pci)) => (is_pci, Some(elf_sha), src_sha),
        None => (false, None, None),
    };
    check_policy_or_record_denial(
        caller,
        DevOp::DriverInstall,
        is_pci,
        name,
        src_sha,
        elf_sha,
    )?;
    // Fail closed if the completed trial receipt still could not be durably committed.
    flush_res?;

    // Tie the install receipt strictly to the exact durable passing trial identity (including
    // revision and digests) rather than scanning older revisions by digest alone.
    let parent_receipt_id = if let Some((pending_rev, sha, src, _)) = pending_info {
        let key = (String::from(name), pending_rev, sha, src);
        let Some(trial_rec_id) = DEV_STATE.lock().verified_trial_receipts.get(&key).copied() else {
            return Err((
                422,
                format!(
                    "driver '{name}' rev {pending_rev} has no durable passing driver.trial receipt"
                ),
            ));
        };
        Some(trial_rec_id)
    } else {
        None
    };
    let body = serde_json::to_string(obj).map_err(|_| (400, String::from("encode error")))?;
    match driver_host::install_json(&body) {
        Ok(resp) => {
            if let Some((pending_rev, sha, src, _)) = pending_info {
                DEV_STATE
                    .lock()
                    .verified_trial_receipts
                    .remove(&(String::from(name), pending_rev, sha, src));
            }
            match commit_new_receipt(NewReceipt {
                timestamp_ns: cpu::now_nanos(),
                op: DevOp::DriverInstall,
                caller,
                ok: true,
                policy_denied: false,
                subject: name,
                input_sha256: src_sha,
                artifact_sha256: elf_sha,
                parent_receipt_id,
                detail: "driver installed persistently from verified trial",
            }) {
                Ok(receipt_id) => Ok(inject_receipt_id(&resp, receipt_id)),
                Err((code, err)) => Err((
                    code,
                    format!("side_effect_applied=true (driver '{name}' installed); durable receipt commit failed: {err}"),
                )),
            }
        }
        Err(err) => match commit_new_receipt(NewReceipt {
            timestamp_ns: cpu::now_nanos(),
            op: DevOp::DriverInstall,
            caller,
            ok: false,
            policy_denied: false,
            subject: name,
            input_sha256: src_sha,
            artifact_sha256: elf_sha,
            parent_receipt_id,
            detail: &err,
        }) {
            Ok(_) => Err((422, err)),
            Err((503, pe)) => Err((503, pe)),
            Err((_, pe)) => {
                let mut msg = String::new();
                write_dev_err_receipt_unpersisted_into(&mut msg, &err, &pe);
                Err((422, msg))
            }
        },
    }
}

fn finish_kernel_trial_receipt(
    caller: DevCaller,
    tries: u32,
    res: Result<(String, Option<[u8; 32]>, Option<u64>), String>,
) -> Result<String, (u16, String)> {
    match res {
        Ok((resp, digest, verified_guest)) => {
            let mut detail = String::new();
            write_kernel_trial_detail_into(&mut detail, tries, verified_guest.is_some());
            match commit_new_receipt(NewReceipt {
                timestamp_ns: cpu::now_nanos(),
                op: DevOp::KernelTrial,
                caller,
                ok: true,
                policy_denied: false,
                subject: "kernel:slot_b",
                input_sha256: digest,
                artifact_sha256: digest,
                parent_receipt_id: verified_guest,
                detail: &detail,
            }) {
                Ok(receipt_id) => Ok(inject_receipt_id(&resp, receipt_id)),
                Err((code, err)) => {
                    let mut msg = String::new();
                    write_dev_side_effect_receipt_err_into(&mut msg, "kernel slot_b armed", &err);
                    Err((code, msg))
                }
            }
        }
        Err(err) => match commit_new_receipt(NewReceipt {
            timestamp_ns: cpu::now_nanos(),
            op: DevOp::KernelTrial,
            caller,
            ok: false,
            policy_denied: false,
            subject: "kernel:slot_b",
            input_sha256: None,
            artifact_sha256: None,
            parent_receipt_id: None,
            detail: &err,
        }) {
            Ok(_) => Err((422, err)),
            Err((503, pe)) => Err((503, pe)),
            Err((_, pe)) => {
                let mut msg = String::new();
                write_dev_err_receipt_unpersisted_into(&mut msg, &err, &pe);
                Err((422, msg))
            }
        },
    }
}

struct ParsedKernelTrial {
    tries: u32,
    build_id: Option<u64>,
    artifact: Option<String>,
    require_guest_test: bool,
}

fn parse_kernel_trial(
    caller: DevCaller,
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<ParsedKernelTrial, (u16, String)> {
    check_policy_or_record_denial(caller, DevOp::KernelTrial, false, "kernel:slot_b", None, None)?;
    let tries = opt_u64_range(obj, "tries", 1, 5)?.map_or(2u32, |n| n as u32);
    let build_id = opt_u64_id(obj, "build_id")?;
    let artifact = opt_str(obj, "artifact")?.map(String::from);
    let arm_existing = opt_bool(obj, "arm_existing")?.unwrap_or(false);
    let require_guest_test = opt_bool(obj, "require_guest_test")?.unwrap_or(false);
    match (build_id, arm_existing) {
        (Some(_), true) => Err((
            400,
            String::from("kernel.trial cannot specify both 'build_id' and 'arm_existing': true"),
        )),
        (None, false) => Err((
            400,
            String::from("kernel.trial requires 'build_id' + 'artifact' (or 'arm_existing': true)"),
        )),
        _ => Ok(ParsedKernelTrial {
            tries,
            build_id,
            artifact,
            require_guest_test,
        }),
    }
}

fn check_guest_verified(digest: [u8; 32], require_guest_test: bool) -> Result<Option<u64>, String> {
    let verified_guest = DEV_STATE
        .lock()
        .verified_kernel_guest_receipts
        .get(&digest)
        .copied();
    if require_guest_test && verified_guest.is_none() {
        Err(String::from(
            "kernel.trial requires a passing kernel_guest test.run receipt for this candidate SHA-256",
        ))
    } else {
        Ok(verified_guest)
    }
}

async fn handle_kernel_trial_later(
    caller: DevCaller,
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<String, (u16, String)> {
    let req = parse_kernel_trial(caller, obj)?;
    let res = if let Some(bid) = req.build_id {
        let (_name, bytes) = build_service::build_output(Some(bid), req.artifact.as_deref(), true)
            .map_err(|e| (422, e))?;
        let digest = sha256(&bytes);
        match check_guest_verified(digest, req.require_guest_test) {
            Err(err) => Err(err),
            Ok(verified) => boot_slots::stage_and_arm_slot_b_later(bytes, req.tries)
                .await
                .map(|resp| (resp, Some(digest), verified)),
        }
    } else {
        match boot_slots::existing_slot_b_sha256_later().await {
            Err(err) => Err(err),
            Ok(digest) => match check_guest_verified(digest, req.require_guest_test) {
                Err(err) => Err(err),
                Ok(verified) => boot_slots::arm_slot_b_later(req.tries)
                    .await
                    .map(|resp| (resp, Some(digest), verified)),
            },
        }
    };
    finish_kernel_trial_receipt(caller, req.tries, res)
}

fn handle_kernel_trial(
    caller: DevCaller,
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<String, (u16, String)> {
    let req = parse_kernel_trial(caller, obj)?;
    let res = if let Some(bid) = req.build_id {
        let (_name, bytes) = build_service::build_output(Some(bid), req.artifact.as_deref(), true)
            .map_err(|e| (422, e))?;
        let digest = sha256(&bytes);
        check_guest_verified(digest, req.require_guest_test).and_then(|verified| {
            boot_slots::stage_and_arm_slot_b(&bytes, req.tries)
                .map(|resp| (resp, Some(digest), verified))
        })
    } else {
        boot_slots::existing_slot_b_sha256().and_then(|digest| {
            check_guest_verified(digest, req.require_guest_test).and_then(|verified| {
                boot_slots::arm_slot_b(req.tries).map(|resp| (resp, Some(digest), verified))
            })
        })
    };
    finish_kernel_trial_receipt(caller, req.tries, res)
}

fn finish_kernel_promote_receipt(
    caller: DevCaller,
    res: Result<String, String>,
) -> Result<String, (u16, String)> {
    match res {
        Ok(resp) => {
            let digest = extract_json_str_cow(&resp, "sha256")
                .and_then(|s| hex_decode_32(&s).ok());
            match commit_new_receipt(NewReceipt {
                timestamp_ns: cpu::now_nanos(),
                op: DevOp::KernelPromote,
                caller,
                ok: true,
                policy_denied: false,
                subject: "kernel:stable",
                input_sha256: digest,
                artifact_sha256: digest,
                parent_receipt_id: None,
                detail: "promoted verified healthy trial kernel to Stable",
            }) {
                Ok(receipt_id) => Ok(inject_receipt_id(&resp, receipt_id)),
                Err((code, err)) => {
                    let mut msg = String::new();
                    write_dev_side_effect_receipt_err_into(
                        &mut msg,
                        "kernel promoted to Stable",
                        &err,
                    );
                    Err((code, msg))
                }
            }
        }
        Err(err) => match commit_new_receipt(NewReceipt {
            timestamp_ns: cpu::now_nanos(),
            op: DevOp::KernelPromote,
            caller,
            ok: false,
            policy_denied: false,
            subject: "kernel:stable",
            input_sha256: None,
            artifact_sha256: None,
            parent_receipt_id: None,
            detail: &err,
        }) {
            Ok(_) => Err((422, err)),
            Err((503, pe)) => Err((503, pe)),
            Err((_, pe)) => {
                let mut msg = String::new();
                write_dev_err_receipt_unpersisted_into(&mut msg, &err, &pe);
                Err((422, msg))
            }
        },
    }
}

async fn handle_kernel_promote_later(caller: DevCaller) -> Result<String, (u16, String)> {
    check_policy_or_record_denial(
        caller,
        DevOp::KernelPromote,
        false,
        "kernel:stable",
        None,
        None,
    )?;
    let res = boot_slots::promote_slot_b_later().await;
    finish_kernel_promote_receipt(caller, res)
}

fn handle_kernel_promote(caller: DevCaller) -> Result<String, (u16, String)> {
    check_policy_or_record_denial(
        caller,
        DevOp::KernelPromote,
        false,
        "kernel:stable",
        None,
        None,
    )?;
    finish_kernel_promote_receipt(caller, boot_slots::promote_slot_b())
}

async fn handle_rollback_kernel_later(caller: DevCaller) -> Result<String, (u16, String)> {
    check_policy_or_record_denial(caller, DevOp::Rollback, false, "kernel:recovery", None, None)?;
    let res = boot_slots::clear_slot_b_later().await;
    finish_rollback_receipt(caller, "kernel", "kernel:recovery", res)
}

fn finish_rollback_receipt(
    caller: DevCaller,
    target: &str,
    subject: &str,
    res: Result<String, String>,
) -> Result<String, (u16, String)> {
    match res {
        Ok(resp) => {
            let mut detail = String::new();
            write_rollback_detail_into(&mut detail, target);
            match commit_new_receipt(NewReceipt {
                timestamp_ns: cpu::now_nanos(),
                op: DevOp::Rollback,
                caller,
                ok: true,
                policy_denied: false,
                subject,
                input_sha256: None,
                artifact_sha256: None,
                parent_receipt_id: None,
                detail: &detail,
            }) {
                Ok(receipt_id) => Ok(inject_receipt_id(&resp, receipt_id)),
                Err((code, err)) => {
                    let mut msg = String::new();
                    write_dev_side_effect_receipt_err_into(&mut msg, &detail, &err);
                    Err((code, msg))
                }
            }
        }
        Err(err) => match commit_new_receipt(NewReceipt {
            timestamp_ns: cpu::now_nanos(),
            op: DevOp::Rollback,
            caller,
            ok: false,
            policy_denied: false,
            subject,
            input_sha256: None,
            artifact_sha256: None,
            parent_receipt_id: None,
            detail: &err,
        }) {
            Ok(_) => Err((422, err)),
            Err((503, pe)) => Err((503, pe)),
            Err((_, pe)) => {
                let mut msg = String::new();
                write_dev_err_receipt_unpersisted_into(&mut msg, &err, &pe);
                Err((422, msg))
            }
        },
    }
}

fn handle_rollback(
    caller: DevCaller,
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<String, (u16, String)> {
    let target = opt_str(obj, "target")?.unwrap_or("driver");
    let subject = match target {
        "driver" => opt_str(obj, "name")?
            .ok_or_else(|| (400, String::from("driver rollback requires string field 'name'")))?,
        "kernel" => "kernel:recovery",
        other => {
            return Err((
                400,
                format!("unsupported rollback target '{other}' (expected 'driver' or 'kernel')"),
            ));
        }
    };
    check_policy_or_record_denial(caller, DevOp::Rollback, false, subject, None, None)?;
    let res = match target {
        "driver" => {
            let body = serde_json::to_string(obj).map_err(|_| (400, String::from("encode error")))?;
            driver_host::rollback_json(&body)
        }
        "kernel" => boot_slots::clear_slot_b(),
        _ => unreachable!(),
    };
    finish_rollback_receipt(caller, target, subject, res)
}

fn inject_receipt_id(resp: &str, receipt_id: u64) -> String {
    let trimmed = resp.trim();
    if let Some(prefix) = trimmed.strip_suffix('}') {
        let mut out = String::with_capacity(prefix.len() + 64);
        out.push_str(prefix);
        out.push_str(",\"receipt_id\":");
        push_u64_dec(&mut out, receipt_id);
        out.push_str(",\"receipt_persisted\":true}\n");
        out
    } else {
        let mut out = String::with_capacity(trimmed.len() + 1);
        out.push_str(trimmed);
        out.push('\n');
        out
    }
}
