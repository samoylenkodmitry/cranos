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
use cranos_runtime::builder::{BuildBackend, NativeBuildSpec};
use cranos_runtime::dev_loop::{
    AutonomyPolicy, AutonomyPolicyPatch, DevCaller, DevLedger, DevOp, DevReceipt, DevStoreIo,
    MAX_DEV_STORE_BYTES, NewReceipt, SourceSnapshotStore, hex_decode_32, hex_encode_32,
    persist_ledger_to, restore_ledger_from,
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
use crate::tools::json_escape;
use crate::worker::{self, HeadlessProcess, WorkerConfig};
use crate::xhci;
use crate::zim;

const MAX_TRACKED_JOBS: usize = 16;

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
    metrics: String,
    log: String,
    error: Option<String>,
}

#[derive(Clone, Debug)]
struct DevTestReport {
    test_id: u64,
    artifact_sha256: [u8; 32],
    caller: DevCaller,
    parent_receipt_id: Option<u64>,
    ok: bool,
    exit_code: i32,
    fault_vector: Option<u64>,
    receipt_id: Option<u64>,
    stdout: String,
    stderr: String,
    error: Option<String>,
}

#[derive(Clone, Debug)]
struct PendingDriverTrialLink {
    job_id: u64,
    name: String,
    caller: DevCaller,
    source_sha256: Option<[u8; 32]>,
    parent_receipt_id: Option<u64>,
}

struct DevLoopState {
    ledger: DevLedger,
    active_bank: Option<usize>,
    snapshots: SourceSnapshotStore,
    builds: BTreeMap<u64, DevBuildReport>,
    tests: BTreeMap<u64, DevTestReport>,
    pending_build: Option<(u64, u64, [u8; 32], BuildBackend)>,
    pending_test: Option<(u64, [u8; 32])>,
    pending_driver_trial: Option<PendingDriverTrialLink>,
    last_build_id: Option<u64>,
    last_test_id: Option<u64>,
}

impl DevLoopState {
    const fn new() -> Self {
        Self {
            ledger: DevLedger::new(),
            active_bank: None,
            snapshots: SourceSnapshotStore::new(),
            builds: BTreeMap::new(),
            tests: BTreeMap::new(),
            pending_build: None,
            pending_test: None,
            pending_driver_trial: None,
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

fn record_and_persist_receipt(input: NewReceipt<'_>) -> DevReceipt {
    let _persist = persist_lock();
    let (receipt, mut staged, mut bank) = {
        let mut st = DEV_STATE.lock();
        let r = st.ledger.record_receipt(input);
        (r, st.ledger.clone(), st.active_bank)
    };
    let io = Fat32DevStoreIo;
    match persist_ledger_to(&io, &mut staged, &mut bank) {
        Ok(new_bank) => {
            let mut st = DEV_STATE.lock();
            st.ledger.set_generation(staged.generation());
            st.active_bank = Some(new_bank);
        }
        Err(err) => {
            kprintln!("[dev] Receipt persist warning (id={}): {err}", receipt.id);
        }
    }
    receipt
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
    let mut st = DEV_STATE.lock();
    st.ledger = restored.ledger;
    st.active_bank = restored.active_bank;
}

fn flush_pending_driver_trial() {
    let pending_trial = DEV_STATE.lock().pending_driver_trial.clone();
    if let Some(link) = pending_trial
        && let Some((passed, elf_sha256, detail)) = driver_host::completed_trial_summary(link.job_id)
    {
        let _ = record_and_persist_receipt(NewReceipt {
            timestamp_ns: cpu::now_nanos(),
            op: DevOp::DriverTrial,
            caller: link.caller,
            ok: passed,
            policy_denied: false,
            subject: &link.name,
            input_sha256: link.source_sha256,
            artifact_sha256: Some(elf_sha256),
            parent_receipt_id: link.parent_receipt_id,
            detail: &detail,
        });
        let mut st = DEV_STATE.lock();
        if st
            .pending_driver_trial
            .as_ref()
            .is_some_and(|p| p.job_id == link.job_id)
        {
            st.pending_driver_trial = None;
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
        let detail = if rep.ok {
            format!(
                "build {} ({}) ok artifact={}",
                rep.build_id,
                rep.backend.as_str(),
                rep.artifact_name.as_deref().unwrap_or("-")
            )
        } else {
            format!(
                "build {} failed: {}",
                rep.build_id,
                rep.error.as_deref().unwrap_or("unknown error")
            )
        };
        let r = record_and_persist_receipt(NewReceipt {
            timestamp_ns: cpu::now_nanos(),
            op: DevOp::BuildSubmit,
            caller: rep.caller,
            ok: rep.ok,
            policy_denied: false,
            subject: &format!("build:{}", rep.build_id),
            input_sha256: Some(rep.source_sha256),
            artifact_sha256: rep.artifact_sha256,
            parent_receipt_id: rep.parent_receipt_id,
            detail: &detail,
        });
        rep.receipt_id = Some(r.id);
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
        let detail = if rep.ok {
            format!("test {} passed exit=0", rep.test_id)
        } else {
            format!(
                "test {} failed exit={} fault={:?} {}",
                rep.test_id,
                rep.exit_code,
                rep.fault_vector,
                rep.error.as_deref().unwrap_or("")
            )
        };
        let r = record_and_persist_receipt(NewReceipt {
            timestamp_ns: cpu::now_nanos(),
            op: DevOp::TestRun,
            caller: rep.caller,
            ok: rep.ok,
            policy_denied: false,
            subject: &format!("test:{}", rep.test_id),
            input_sha256: Some(rep.artifact_sha256),
            artifact_sha256: Some(rep.artifact_sha256),
            parent_receipt_id: rep.parent_receipt_id,
            detail: &detail,
        });
        rep.receipt_id = Some(r.id);
        let mut st = DEV_STATE.lock();
        st.pending_test = None;
        st.tests.insert(rep.test_id, rep);
        trim_map(&mut st.tests);
    }

    // 3. Record chained kernel receipt as soon as a tracked `driver.trial` finishes.
    flush_pending_driver_trial();

    busy
}

fn format_policy_json(p: AutonomyPolicy) -> String {
    format!(
        "{{\"allow_llm_build_and_test\":{},\"allow_llm_driver_trial\":{},\"allow_llm_driver_install\":{},\"allow_llm_pci_driver_install\":{},\"allow_llm_kernel_trial\":{},\"allow_llm_kernel_promote\":{},\"allow_llm_rollback\":{},\"revision\":{}}}",
        p.allow_llm_build_and_test,
        p.allow_llm_driver_trial,
        p.allow_llm_driver_install,
        p.allow_llm_pci_driver_install,
        p.allow_llm_kernel_trial,
        p.allow_llm_kernel_promote,
        p.allow_llm_rollback,
        p.revision
    )
}

fn format_opt_hash(h: Option<[u8; 32]>) -> String {
    match h {
        Some(dig) => format!("\"{}\"", hex_encode_32(&dig)),
        None => String::from("null"),
    }
}

fn format_receipt_json(r: &DevReceipt) -> String {
    let parent = r
        .parent_receipt_id
        .map_or_else(|| String::from("null"), |v| format!("{v}"));
    format!(
        "{{\"id\":{},\"timestamp_ns\":{},\"op\":\"{}\",\"caller\":\"{}\",\"ok\":{},\"policy_denied\":{},\"subject\":\"{}\",\"input_sha256\":{},\"artifact_sha256\":{},\"parent_receipt_id\":{},\"detail\":\"{}\",\"prev_hash\":\"{}\",\"entry_hash\":\"{}\"}}",
        r.id,
        r.timestamp_ns,
        r.op.as_str(),
        r.caller.as_str(),
        r.ok,
        r.policy_denied,
        json_escape(&r.subject),
        format_opt_hash(r.input_sha256),
        format_opt_hash(r.artifact_sha256),
        parent,
        json_escape(&r.detail),
        hex_encode_32(&r.prev_hash),
        hex_encode_32(&r.entry_hash)
    )
}

/// Formats status, chain validity, policy, and active job state as JSON (`GET /dev/status`).
pub fn status_json() -> String {
    flush_pending_driver_trial();
    let build_busy = build_slot().busy();
    let test_busy = test_slot().busy();
    let st = DEV_STATE.lock();
    let chain_valid = st.ledger.verify_chain().is_ok();
    let head_hex = hex_encode_32(&st.ledger.chain_head_hash());
    let bank_json = st
        .active_bank
        .map_or_else(|| String::from("null"), |b| format!("{b}"));
    format!(
        "{{\"ok\":true,\"chain_valid\":{},\"chain_head_hash\":\"{}\",\"chain_anchor_id\":{},\"generation\":{},\"active_bank\":{},\"receipts_count\":{},\"snapshots_count\":{},\"build_busy\":{},\"test_busy\":{},\"allocated_bytes\":{},\"policy\":{}}}\n",
        chain_valid,
        head_hex,
        st.ledger.chain_anchor_id(),
        st.ledger.generation(),
        bank_json,
        st.ledger.receipts().len(),
        st.snapshots.len(),
        build_busy,
        test_busy,
        process::allocated(),
        format_policy_json(st.ledger.policy())
    )
}

/// Formats the full hash-chained receipt ledger (`GET /dev/receipts`).
pub fn receipts_json() -> String {
    flush_pending_driver_trial();
    let st = DEV_STATE.lock();
    let chain_valid = st.ledger.verify_chain().is_ok();
    let head_hex = hex_encode_32(&st.ledger.chain_head_hash());
    let anchor_hex = hex_encode_32(&st.ledger.chain_anchor_hash());
    let items: Vec<String> = st
        .ledger
        .receipts()
        .iter()
        .map(format_receipt_json)
        .collect();
    format!(
        "{{\"ok\":true,\"chain_valid\":{},\"chain_anchor_id\":{},\"chain_anchor_hash\":\"{}\",\"chain_head_hash\":\"{}\",\"generation\":{},\"receipts\":[{}]}}\n",
        chain_valid,
        st.ledger.chain_anchor_id(),
        anchor_hex,
        head_hex,
        st.ledger.generation(),
        items.join(",")
    )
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
    let _persist = persist_lock();
    let (prev_policy, updated, mut staged, mut bank) = {
        let mut st = DEV_STATE.lock();
        let prev = st.ledger.policy();
        let upd = st
            .ledger
            .set_policy(DevCaller::User, patch)
            .map_err(|e| (403, String::from(e)))?;
        (prev, upd, st.ledger.clone(), st.active_bank)
    };
    let io = Fat32DevStoreIo;
    match persist_ledger_to(&io, &mut staged, &mut bank) {
        Ok(new_bank) => {
            let mut st = DEV_STATE.lock();
            st.ledger.set_generation(staged.generation());
            st.active_bank = Some(new_bank);
            Ok(format!(
                "{{\"ok\":true,\"policy\":{}}}\n",
                format_policy_json(updated)
            ))
        }
        Err(err) => {
            DEV_STATE.lock().ledger.restore_policy(prev_policy);
            Err((500, format!("failed to persist autonomy policy: {err}")))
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
    let kind = obj
        .get("kind")
        .and_then(|v| v.as_str())
        .ok_or_else(|| (400, String::from("cancel requires 'kind' ('build' or 'test')")))?;
    let req_id = obj.get("id").and_then(|v| v.as_u64());
    match kind {
        "build" => {
            let (id, snap_id, src_sha, backend) = {
                let mut slot = build_slot();
                let Some(running_id) = slot.running_id() else {
                    return Ok(format!(
                        "{{\"ok\":true,\"kind\":\"build\",\"cancelled\":false,\"allocated_bytes\":{}}}\n",
                        process::allocated()
                    ));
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
                    metrics: String::new(),
                    log: String::new(),
                    error: Some(String::from("build cancelled")),
                });
                if !cancelled {
                    return Ok(format!(
                        "{{\"ok\":true,\"kind\":\"build\",\"cancelled\":false,\"allocated_bytes\":{}}}\n",
                        process::allocated()
                    ));
                }
                (running_id, sid, sha, bk)
            };
            let receipt = record_and_persist_receipt(NewReceipt {
                timestamp_ns: cpu::now_nanos(),
                op: DevOp::BuildSubmit,
                caller: DevCaller::User,
                ok: false,
                policy_denied: false,
                subject: &format!("build:{id}"),
                input_sha256: Some(src_sha),
                artifact_sha256: None,
                parent_receipt_id: None,
                detail: &format!("build {id} cancelled"),
            });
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
                    receipt_id: Some(receipt.id),
                    metrics: String::new(),
                    log: String::new(),
                    error: Some(String::from("build cancelled")),
                },
            );
            trim_map(&mut st.builds);
            Ok(format!(
                "{{\"ok\":true,\"kind\":\"build\",\"id\":{},\"cancelled\":true,\"receipt_id\":{},\"allocated_bytes\":{}}}\n",
                id,
                receipt.id,
                process::allocated()
            ))
        }
        "test" => {
            let (id, art_sha) = {
                let mut slot = test_slot();
                let Some(running_id) = slot.running_id() else {
                    return Ok(format!(
                        "{{\"ok\":true,\"kind\":\"test\",\"cancelled\":false,\"allocated_bytes\":{}}}\n",
                        process::allocated()
                    ));
                };
                if req_id.is_some_and(|want| want != running_id) {
                    return Err((404, format!("test {running_id} does not match requested id")));
                }
                let sha = DEV_STATE.lock().pending_test.map_or([0; 32], |(_, h)| h);
                let cancelled = slot.cancel(running_id, || DevTestReport {
                    test_id: running_id,
                    artifact_sha256: sha,
                    caller: DevCaller::User,
                    parent_receipt_id: None,
                    ok: false,
                    exit_code: -1,
                    fault_vector: None,
                    receipt_id: None,
                    stdout: String::new(),
                    stderr: String::new(),
                    error: Some(String::from("test cancelled")),
                });
                if !cancelled {
                    return Ok(format!(
                        "{{\"ok\":true,\"kind\":\"test\",\"cancelled\":false,\"allocated_bytes\":{}}}\n",
                        process::allocated()
                    ));
                }
                (running_id, sha)
            };
            let receipt = record_and_persist_receipt(NewReceipt {
                timestamp_ns: cpu::now_nanos(),
                op: DevOp::TestRun,
                caller: DevCaller::User,
                ok: false,
                policy_denied: false,
                subject: &format!("test:{id}"),
                input_sha256: Some(art_sha),
                artifact_sha256: Some(art_sha),
                parent_receipt_id: None,
                detail: &format!("test {id} cancelled"),
            });
            let mut st = DEV_STATE.lock();
            st.pending_test = None;
            st.tests.insert(
                id,
                DevTestReport {
                    test_id: id,
                    artifact_sha256: art_sha,
                    caller: DevCaller::User,
                    parent_receipt_id: None,
                    ok: false,
                    exit_code: -1,
                    fault_vector: None,
                    receipt_id: Some(receipt.id),
                    stdout: String::new(),
                    stderr: String::new(),
                    error: Some(String::from("test cancelled")),
                },
            );
            trim_map(&mut st.tests);
            Ok(format!(
                "{{\"ok\":true,\"kind\":\"test\",\"id\":{},\"cancelled\":true,\"receipt_id\":{},\"allocated_bytes\":{}}}\n",
                id,
                receipt.id,
                process::allocated()
            ))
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
        return format!(
            "{{\"ok\":true,\"id\":{},\"running\":true,\"allocated_bytes\":{}}}\n",
            id,
            process::allocated()
        );
    }
    let st = DEV_STATE.lock();
    let Some(rep) = st.tests.get(&id) else {
        return format!("{{\"ok\":false,\"id\":{},\"error\":\"unknown test id\"}}\n", id);
    };
    let receipt_json = rep
        .receipt_id
        .map_or_else(|| String::from("null"), |v| format!("{v}"));
    let fault_json = rep
        .fault_vector
        .map_or_else(|| String::from("null"), |v| format!("{v}"));
    let err_json = rep
        .error
        .as_deref()
        .map_or_else(|| String::from("null"), |e| format!("\"{}\"", json_escape(e)));
    format!(
        "{{\"ok\":{},\"id\":{},\"running\":false,\"exit_code\":{},\"fault_vector\":{},\"artifact_sha256\":\"{}\",\"receipt_id\":{},\"stdout\":\"{}\",\"stderr\":\"{}\",\"error\":{},\"allocated_bytes\":{}}}\n",
        rep.ok,
        rep.test_id,
        rep.exit_code,
        fault_json,
        hex_encode_32(&rep.artifact_sha256),
        receipt_json,
        json_escape(&rep.stdout),
        json_escape(&rep.stderr),
        err_json,
        process::allocated()
    )
}

fn check_policy_or_record_denial(
    caller: DevCaller,
    op: DevOp,
    is_pci_driver: bool,
    subject: &str,
    input_sha256: Option<[u8; 32]>,
    artifact_sha256: Option<[u8; 32]>,
) -> Result<(), (u16, String)> {
    let policy = DEV_STATE.lock().ledger.policy();
    if let Err(reason) = policy.authorize(caller, op, is_pci_driver) {
        let receipt = record_and_persist_receipt(NewReceipt {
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
        });
        return Err((
            403,
            format!("{reason} (receipt_id={})", receipt.id),
        ));
    }
    Ok(())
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
    let pci_devs: Vec<String> = pci::devices()
        .iter()
        .map(|d| {
            format!(
                "{{\"bdf\":\"{:02x}:{:02x}.{}\",\"id\":\"{:04x}:{:04x}\",\"class\":\"{:02x}:{:02x}:{:02x}\",\"name\":\"{}\"}}",
                d.bus,
                d.dev,
                d.func,
                d.vendor,
                d.device,
                d.class,
                d.subclass,
                d.prog_if,
                json_escape(d.class_name())
            )
        })
        .collect();
    let usb_devs: Vec<String> = xhci::list_devices()
        .iter()
        .map(|u| {
            format!(
                "{{\"id\":\"{:04x}:{:04x}\",\"port\":{},\"speed\":{},\"class\":\"{:02x}:{:02x}:{:02x}\"}}",
                u.vendor, u.product, u.port, u.speed, u.dev_class, u.dev_subclass, u.dev_proto
            )
        })
        .collect();
    let generic_usb: Vec<String> = xhci::generic_usb_devices()
        .iter()
        .map(|g| {
            format!(
                "{{\"instance_id\":{},\"id\":\"{:04x}:{:04x}\",\"iface\":{},\"class\":\"{:02x}:{:02x}:{:02x}\"}}",
                g.instance_id, g.vendor_id, g.product_id, g.interface, g.class, g.subclass, g.protocol
            )
        })
        .collect();
    let iommu_hw = driver_host::iommu_hw_present();
    let iommu_iso = driver_host::iommu_pci_isolatable();
    let active_slot = boot_slots::active_slot_label();
    let detail = format!(
        "pci={} usb={} generic_usb={} iommu_iso={} slot={}",
        pci_devs.len(),
        usb_devs.len(),
        generic_usb.len(),
        iommu_iso,
        active_slot
    );
    let receipt = record_and_persist_receipt(NewReceipt {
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
    });
    Ok(format!(
        "{{\"ok\":true,\"op\":\"hardware.inspect\",\"receipt_id\":{},\"iommu_hw_present\":{},\"iommu_pci_isolatable\":{},\"active_boot_slot\":\"{}\",\"pci\":[{}],\"usb\":[{}],\"mediated_usb\":[{}]}}\n",
        receipt.id,
        iommu_hw,
        iommu_iso,
        active_slot,
        pci_devs.join(","),
        usb_devs.join(","),
        generic_usb.join(",")
    ))
}

fn handle_source_search(
    caller: DevCaller,
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<String, (u16, String)> {
    let query = obj
        .get("query")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| (400, String::from("source.search requires non-empty 'query'")))?;
    let snapshot_id = obj.get("snapshot_id").and_then(|v| v.as_u64());
    let limit = obj
        .get("limit")
        .and_then(|v| v.as_u64())
        .map_or(10, |n| (n as usize).clamp(1, 25));

    let snap_hits = DEV_STATE.lock().snapshots.search(query, snapshot_id, limit);
    let snap_json: Vec<String> = snap_hits
        .iter()
        .map(|h| {
            format!(
                "{{\"snapshot_id\":{},\"path\":\"{}\",\"line\":{},\"excerpt\":\"{}\"}}",
                h.snapshot_id,
                json_escape(&h.path),
                h.line,
                json_escape(&h.excerpt)
            )
        })
        .collect();
    let zim_hits = if zim::archive_count() > 0 {
        zim::search(query, None, None, limit)
            .map(|(hits, _, _)| hits)
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let zim_json: Vec<String> = zim_hits
        .iter()
        .map(|h| {
            format!(
                "{{\"archive\":\"{}\",\"title\":\"{}\",\"path\":\"{}\"}}",
                json_escape(&h.archive),
                json_escape(&h.title),
                json_escape(&h.path)
            )
        })
        .collect();
    let detail = format!(
        "query='{}' snap_hits={} zim_hits={}",
        query,
        snap_hits.len(),
        zim_hits.len()
    );
    let receipt = record_and_persist_receipt(NewReceipt {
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
    });
    Ok(format!(
        "{{\"ok\":true,\"op\":\"source.search\",\"receipt_id\":{},\"query\":\"{}\",\"snapshot_hits\":[{}],\"doc_hits\":[{}]}}\n",
        receipt.id,
        json_escape(query),
        snap_json.join(","),
        zim_json.join(",")
    ))
}

fn handle_source_patch(
    caller: DevCaller,
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<String, (u16, String)> {
    check_policy_or_record_denial(caller, DevOp::SourcePatch, false, "source.patch", None, None)?;
    let parent_id = obj.get("parent_id").and_then(|v| v.as_u64());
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
    let snap = DEV_STATE
        .lock()
        .snapshots
        .create_snapshot(parent_id, &patches)
        .map_err(|e| (422, e))?;
    let sha_hex = hex_encode_32(&snap.sha256);
    let file_names: Vec<String> = snap
        .files
        .keys()
        .map(|k| format!("\"{}\"", json_escape(k)))
        .collect();
    let detail = format!("snapshot={} files={}", snap.id, snap.files.len());
    let receipt = record_and_persist_receipt(NewReceipt {
        timestamp_ns: cpu::now_nanos(),
        op: DevOp::SourcePatch,
        caller,
        ok: true,
        policy_denied: false,
        subject: &format!("snap:{}", snap.id),
        input_sha256: None,
        artifact_sha256: Some(snap.sha256),
        parent_receipt_id: None,
        detail: &detail,
    });
    let parent_json = snap
        .parent_id
        .map_or_else(|| String::from("null"), |p| format!("{p}"));
    Ok(format!(
        "{{\"ok\":true,\"op\":\"source.patch\",\"receipt_id\":{},\"snapshot_id\":{},\"parent_id\":{},\"source_sha256\":\"{}\",\"files\":[{}]}}\n",
        receipt.id,
        snap.id,
        parent_json,
        sha_hex,
        file_names.join(",")
    ))
}

fn handle_build_submit(
    caller: DevCaller,
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<String, (u16, String)> {
    let snapshot_id = obj.get("snapshot_id").and_then(|v| v.as_u64());
    let expected_sha = obj
        .get("source_sha256")
        .and_then(|v| v.as_str())
        .map(|s| hex_decode_32(s).map_err(|e| (400, String::from(e))))
        .transpose()?;
    let snap = {
        let st = DEV_STATE.lock();
        let found = match (snapshot_id, expected_sha) {
            (Some(id), _) => st.snapshots.get(id).cloned(),
            (None, Some(h)) => st.snapshots.get_by_sha256(h).cloned(),
            (None, None) => st.snapshots.latest().cloned(),
        };
        found.ok_or_else(|| (404, String::from("no matching immutable source snapshot found")))?
    };
    if let Some(exp) = expected_sha
        && snap.sha256 != exp
    {
        return Err((
            422,
            String::from("declared source_sha256 does not match immutable snapshot digest"),
        ));
    }
    check_policy_or_record_denial(
        caller,
        DevOp::BuildSubmit,
        false,
        &format!("snap:{}", snap.id),
        Some(snap.sha256),
        None,
    )?;

    let backend = match obj.get("backend").and_then(|v| v.as_str()) {
        None | Some("native_process") => BuildBackend::NativeProcess,
        Some("linux_guest") => BuildBackend::LinuxGuest,
        Some(other) => {
            return Err((
                400,
                format!("unsupported build backend '{other}' (expected 'native_process' or 'linux_guest')"),
            ));
        }
    };
    let kernel_output = obj
        .get("kernel_output")
        .and_then(|v| v.as_str())
        .map(String::from);
    let parent_receipt_id = DEV_STATE
        .lock()
        .ledger
        .receipts()
        .iter()
        .rev()
        .find(|r| r.op == DevOp::SourcePatch && r.artifact_sha256 == Some(snap.sha256))
        .map(|r| r.id);

    let files_owned: Vec<(String, Vec<u8>)> = snap
        .files
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let build_id = build_service::begin_build();
    let snap_id = snap.id;
    let src_sha = snap.sha256;

    {
        let mut slot = build_slot();
        if slot.busy() {
            return Err((409, String::from("a dev build.submit job is already running")));
        }
        slot.start(|| {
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
                    native: NativeBuildSpec::default(),
                };
                match build_service::run_workspace(req).await {
                    Ok(exec) => {
                        let (art_name, art_sha) = exec
                            .out_files
                            .iter()
                            .find(|(n, bytes)| !n.starts_with('.') && bytes.starts_with(b"\x7fELF"))
                            .or_else(|| exec.out_files.iter().find(|(n, _)| !n.starts_with('.')))
                            .map(|(n, bytes)| (Some(n.clone()), Some(sha256(bytes))))
                            .unwrap_or((None, None));
                        let publish_err = build_service::publish_build(
                            build_id,
                            exec.backend,
                            exec.out_files,
                            kernel_output,
                        )
                        .err();
                        let ok = publish_err.is_none() && art_sha.is_some();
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
                            metrics: exec.metrics,
                            log: exec.fallback_log,
                            error: publish_err.map(String::from).or_else(|| {
                                (!ok).then(|| String::from("build produced no ELF artifact"))
                            }),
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
                        metrics: String::new(),
                        log: String::new(),
                        error: Some(err),
                    },
                }
            })
        })
        .map_err(|e| (409, String::from(e)))?;
    }

    {
        let mut st = DEV_STATE.lock();
        st.pending_build = Some((build_id, snap_id, src_sha, backend));
        st.last_build_id = Some(build_id);
    }

    Ok(format!(
        "{{\"ok\":true,\"op\":\"build.submit\",\"build_id\":{},\"snapshot_id\":{},\"source_sha256\":\"{}\",\"backend\":\"{}\",\"running\":true}}\n",
        build_id,
        snap_id,
        hex_encode_32(&src_sha),
        backend.as_str()
    ))
}

fn handle_build_status(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<String, (u16, String)> {
    let req_id = obj
        .get("build_id")
        .or_else(|| obj.get("id"))
        .and_then(|v| v.as_u64());
    let id = match req_id {
        Some(v) => v,
        None => DEV_STATE
            .lock()
            .last_build_id
            .ok_or_else(|| (404, String::from("no build.submit job recorded")))?,
    };
    if build_slot().running_id() == Some(id) {
        let info = DEV_STATE.lock().pending_build;
        let (snap_id, src_hex, backend) = match info {
            Some((_, sid, sha, b)) => (sid, hex_encode_32(&sha), b.as_str()),
            None => (0, String::new(), "native_process"),
        };
        return Ok(format!(
            "{{\"ok\":true,\"op\":\"build.status\",\"build_id\":{},\"snapshot_id\":{},\"source_sha256\":\"{}\",\"backend\":\"{}\",\"running\":true,\"allocated_bytes\":{}}}\n",
            id,
            snap_id,
            src_hex,
            backend,
            process::allocated()
        ));
    }
    let st = DEV_STATE.lock();
    let Some(rep) = st.builds.get(&id) else {
        return Err((404, format!("unknown build_id {id}")));
    };
    let art_name = rep
        .artifact_name
        .as_deref()
        .map_or_else(|| String::from("null"), |n| format!("\"{}\"", json_escape(n)));
    let err_json = rep
        .error
        .as_deref()
        .map_or_else(|| String::from("null"), |e| format!("\"{}\"", json_escape(e)));
    let rec_json = rep
        .receipt_id
        .map_or_else(|| String::from("null"), |v| format!("{v}"));
    Ok(format!(
        "{{\"ok\":{},\"op\":\"build.status\",\"build_id\":{},\"snapshot_id\":{},\"source_sha256\":\"{}\",\"backend\":\"{}\",\"running\":false,\"artifact_name\":{},\"artifact_sha256\":{},\"receipt_id\":{},\"metrics\":\"{}\",\"log\":\"{}\",\"error\":{},\"allocated_bytes\":{}}}\n",
        rep.ok,
        rep.build_id,
        rep.snapshot_id,
        hex_encode_32(&rep.source_sha256),
        rep.backend.as_str(),
        art_name,
        format_opt_hash(rep.artifact_sha256),
        rec_json,
        json_escape(&rep.metrics),
        json_escape(&rep.log),
        err_json,
        process::allocated()
    ))
}

fn handle_test_run(
    caller: DevCaller,
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<String, (u16, String)> {
    // Allow polling an existing test run by `test_id` without re-launching.
    if let Some(tid) = obj.get("test_id").and_then(|v| v.as_u64()) {
        return Ok(test_status_json(tid));
    }
    check_policy_or_record_denial(caller, DevOp::TestRun, false, "test.run", None, None)?;

    let build_id = obj.get("build_id").and_then(|v| v.as_u64());
    let artifact = obj.get("artifact").and_then(|v| v.as_str());
    let expected_sha = obj
        .get("artifact_sha256")
        .and_then(|v| v.as_str())
        .map(|s| hex_decode_32(s).map_err(|e| (400, String::from(e))))
        .transpose()?;
    let elf = if let Some(bid) = build_id {
        let (_name, bytes) = build_service::build_output(Some(bid), artifact, false)
            .map_err(|e| (422, e))?;
        bytes
    } else if let Some(esp_file) = obj.get("elf").and_then(|v| v.as_str()) {
        if !cranos_runtime::service::valid_filename(esp_file) {
            return Err((400, format!("invalid ESP test ELF name '{esp_file}'")));
        }
        fat32::read_complete(&format!("/esp/EFI/cranos/{esp_file}"), 16 * 1024 * 1024)
            .map_err(|e| (422, String::from(e)))?
    } else {
        return Err((400, String::from("test.run requires 'build_id' or 'elf'")));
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
    let args: Vec<String> = match obj.get("args") {
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .map(|v| {
                v.as_str()
                    .map(String::from)
                    .ok_or_else(|| (400, String::from("test.run 'args' entries must be strings")))
            })
            .collect::<Result<Vec<_>, _>>()?,
        None => alloc::vec![String::from("test")],
        Some(_) => return Err((400, String::from("test.run 'args' must be an array"))),
    };

    let parent_receipt_id = DEV_STATE
        .lock()
        .ledger
        .receipts()
        .iter()
        .rev()
        .find(|r| r.op == DevOp::BuildSubmit && r.artifact_sha256 == Some(actual_sha))
        .map(|r| r.id);
    let test_id = NEXT_TEST_ID.fetch_add(1, Ordering::Relaxed);

    {
        let mut slot = test_slot();
        if slot.busy() {
            return Err((409, String::from("a dev test.run worker is already running")));
        }
        slot.start(|| {
            (test_id, async move {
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
                                artifact_sha256: actual_sha,
                                caller,
                                parent_receipt_id,
                                ok,
                                exit_code: out.exit_code,
                                fault_vector: out.fault_vector,
                                receipt_id: None,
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
                            artifact_sha256: actual_sha,
                            caller,
                            parent_receipt_id,
                            ok: false,
                            exit_code: -1,
                            fault_vector: None,
                            receipt_id: None,
                            stdout: String::new(),
                            stderr: String::new(),
                            error: Some(err),
                        },
                    },
                    Err(err) => DevTestReport {
                        test_id,
                        artifact_sha256: actual_sha,
                        caller,
                        parent_receipt_id,
                        ok: false,
                        exit_code: -1,
                        fault_vector: None,
                        receipt_id: None,
                        stdout: String::new(),
                        stderr: String::new(),
                        error: Some(err),
                    },
                }
            })
        })
        .map_err(|e| (409, String::from(e)))?;
    }

    {
        let mut st = DEV_STATE.lock();
        st.pending_test = Some((test_id, actual_sha));
        st.last_test_id = Some(test_id);
    }

    Ok(format!(
        "{{\"ok\":true,\"op\":\"test.run\",\"test_id\":{},\"artifact_sha256\":\"{}\",\"running\":true}}\n",
        test_id,
        hex_encode_32(&actual_sha)
    ))
}

fn handle_driver_trial(
    caller: DevCaller,
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<String, (u16, String)> {
    flush_pending_driver_trial();
    let name = obj
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or("driver");
    let source_sha256 = obj
        .get("source_sha256")
        .and_then(|v| v.as_str())
        .map(|s| hex_decode_32(s).map_err(|e| (400, String::from(e))))
        .transpose()?;
    check_policy_or_record_denial(
        caller,
        DevOp::DriverTrial,
        false,
        name,
        source_sha256,
        None,
    )?;

    let body = serde_json::to_string(obj).map_err(|_| (400, String::from("encode error")))?;
    let resp = match driver_host::trial_json(&body) {
        Ok(resp) => resp,
        Err(err) => {
            let _ = record_and_persist_receipt(NewReceipt {
                timestamp_ns: cpu::now_nanos(),
                op: DevOp::DriverTrial,
                caller,
                ok: false,
                policy_denied: false,
                subject: name,
                input_sha256: source_sha256,
                artifact_sha256: None,
                parent_receipt_id: None,
                detail: &err,
            });
            return Err((422, err));
        }
    };
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(&resp)
        && let Some(job_id) = val.get("id").and_then(|v| v.as_u64())
    {
        let parent_receipt_id = source_sha256.and_then(|src| {
            DEV_STATE
                .lock()
                .ledger
                .receipts()
                .iter()
                .rev()
                .find(|r| r.op == DevOp::BuildSubmit && r.input_sha256 == Some(src) && r.ok)
                .map(|r| r.id)
        });
        DEV_STATE.lock().pending_driver_trial = Some(PendingDriverTrialLink {
            job_id,
            name: String::from(name),
            caller,
            source_sha256,
            parent_receipt_id,
        });
    }
    Ok(resp)
}

fn handle_driver_install(
    caller: DevCaller,
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<String, (u16, String)> {
    flush_pending_driver_trial();
    let name = obj
        .get("name")
        .and_then(|v| v.as_str())
        .ok_or_else(|| (400, String::from("driver.install requires string field 'name'")))?;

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

    let parent_receipt_id = elf_sha.and_then(|sha| {
        DEV_STATE
            .lock()
            .ledger
            .latest_passing_driver_trial(name, sha)
    });
    let body = serde_json::to_string(obj).map_err(|_| (400, String::from("encode error")))?;
    match driver_host::install_json(&body) {
        Ok(resp) => {
            let receipt = record_and_persist_receipt(NewReceipt {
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
            });
            Ok(inject_receipt_id(&resp, receipt.id))
        }
        Err(err) => {
            let _ = record_and_persist_receipt(NewReceipt {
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
            });
            Err((422, err))
        }
    }
}

fn handle_kernel_trial(
    caller: DevCaller,
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<String, (u16, String)> {
    check_policy_or_record_denial(caller, DevOp::KernelTrial, false, "kernel:slot_b", None, None)?;
    let tries = match obj.get("tries") {
        None => 2u32,
        Some(v) => match v.as_u64() {
            Some(n) if (1..=5).contains(&n) => n as u32,
            _ => {
                return Err((
                    400,
                    String::from("kernel.trial 'tries' must be an integer in 1..=5"),
                ));
            }
        },
    };
    let build_id = obj.get("build_id").and_then(|v| v.as_u64());
    let artifact = obj.get("artifact").and_then(|v| v.as_str());
    let res = if let Some(bid) = build_id {
        let (_name, bytes) = build_service::build_output(Some(bid), artifact, true)
            .map_err(|e| (422, e))?;
        let digest = sha256(&bytes);
        boot_slots::stage_and_arm_slot_b(&bytes, tries).map(|resp| (resp, Some(digest)))
    } else if obj.get("arm_existing").and_then(|v| v.as_bool()) == Some(true) {
        boot_slots::arm_slot_b(tries).map(|resp| {
            let digest = serde_json::from_str::<serde_json::Value>(&resp)
                .ok()
                .and_then(|v| v.get("sha256").and_then(|s| s.as_str()).map(String::from))
                .and_then(|s| hex_decode_32(&s).ok());
            (resp, digest)
        })
    } else {
        return Err((
            400,
            String::from("kernel.trial requires 'build_id' + 'artifact' (or 'arm_existing': true)"),
        ));
    };
    match res {
        Ok((resp, digest)) => {
            let receipt = record_and_persist_receipt(NewReceipt {
                timestamp_ns: cpu::now_nanos(),
                op: DevOp::KernelTrial,
                caller,
                ok: true,
                policy_denied: false,
                subject: "kernel:slot_b",
                input_sha256: None,
                artifact_sha256: digest,
                parent_receipt_id: None,
                detail: &format!("staged candidate kernel tries={tries}"),
            });
            Ok(inject_receipt_id(&resp, receipt.id))
        }
        Err(err) => {
            let _ = record_and_persist_receipt(NewReceipt {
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
            });
            Err((422, err))
        }
    }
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
    match boot_slots::promote_slot_b() {
        Ok(resp) => {
            let digest = serde_json::from_str::<serde_json::Value>(&resp)
                .ok()
                .and_then(|v| v.get("sha256").and_then(|s| s.as_str()).map(String::from))
                .and_then(|s| hex_decode_32(&s).ok());
            let receipt = record_and_persist_receipt(NewReceipt {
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
            });
            Ok(inject_receipt_id(&resp, receipt.id))
        }
        Err(err) => {
            let _ = record_and_persist_receipt(NewReceipt {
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
            });
            Err((422, err))
        }
    }
}

fn handle_rollback(
    caller: DevCaller,
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<String, (u16, String)> {
    let target = obj
        .get("target")
        .and_then(|v| v.as_str())
        .unwrap_or("driver");
    let subject = match target {
        "driver" => obj
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("driver"),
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
    match res {
        Ok(resp) => {
            let receipt = record_and_persist_receipt(NewReceipt {
                timestamp_ns: cpu::now_nanos(),
                op: DevOp::Rollback,
                caller,
                ok: true,
                policy_denied: false,
                subject,
                input_sha256: None,
                artifact_sha256: None,
                parent_receipt_id: None,
                detail: &format!("rollback target={target} completed"),
            });
            Ok(inject_receipt_id(&resp, receipt.id))
        }
        Err(err) => {
            let _ = record_and_persist_receipt(NewReceipt {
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
            });
            Err((422, err))
        }
    }
}

fn inject_receipt_id(resp: &str, receipt_id: u64) -> String {
    let trimmed = resp.trim();
    if let Some(prefix) = trimmed.strip_suffix('}') {
        format!("{prefix},\"receipt_id\":{receipt_id}}}\n")
    } else {
        format!("{trimmed}\n")
    }
}
