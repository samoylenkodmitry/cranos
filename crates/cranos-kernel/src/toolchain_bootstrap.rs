//! Track F Stage 6 (`#173`): kernel ESP persistence and HTTP control plane for self-hosting
//! native compiler bootstrap verification (A -> B -> C equivalence + differential reference check)
//! and 3-generation transactional toolchain rollback (`Recovery` / `Stable` / `Candidate`).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use std::sync::Mutex;

use cranos_runtime::dev_loop::{hex_decode_32, hex_encode_32};
use cranos_runtime::toolchain_bootstrap::{
    BOOTSTRAP_STORE_BANKS, BootstrapChain, BootstrapError, BootstrapPersistError, BootstrapReceipt,
    BootstrapStage, BootstrapStoreIo, DifferentialCase, DifferentialCorpus,
    MAX_BOOTSTRAP_STORE_BYTES, StageProvenance, ToolchainBootstrapStore, ToolchainRecord,
    commit_store_to, restore_store_from,
};
use serde_json::{Map, Value, json};

use crate::cpu;
use crate::fat32;
use crate::kprintln;
use crate::sync::SpinMutex;

struct Fat32BootstrapStoreIo;

impl BootstrapStoreIo for Fat32BootstrapStoreIo {
    fn read_bank(&self, path: &str) -> Result<Option<Vec<u8>>, String> {
        match fat32::read_complete(path, MAX_BOOTSTRAP_STORE_BYTES) {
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

struct BootstrapKernelState {
    store: ToolchainBootstrapStore,
    active_bank: Option<usize>,
    store_unavailable: Option<String>,
}

impl BootstrapKernelState {
    const fn new() -> Self {
        Self {
            store: ToolchainBootstrapStore::new(),
            active_bank: None,
            store_unavailable: None,
        }
    }
}

static BOOTSTRAP_STATE: SpinMutex<BootstrapKernelState> =
    SpinMutex::new(BootstrapKernelState::new());
static BOOTSTRAP_PERSIST_LOCK: Mutex<()> = Mutex::new(());

fn persist_lock() -> std::sync::MutexGuard<'static, ()> {
    BOOTSTRAP_PERSIST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

fn snapshot_for_commit() -> Result<(ToolchainBootstrapStore, u64, Option<usize>), (u16, String)> {
    let st = BOOTSTRAP_STATE.lock();
    if let Some(reason) = &st.store_unavailable {
        return Err(err_json(
            503,
            "store_unavailable",
            format!("bootstrap ledger store unavailable: {reason}"),
        ));
    }
    Ok((
        st.store.clone(),
        st.store.ledger_generation(),
        st.active_bank,
    ))
}

fn err_json(code: u16, error_code: &str, message: impl AsRef<str>) -> (u16, String) {
    let body = json!({
        "ok": false,
        "error_code": error_code,
        "error": message.as_ref(),
    })
    .to_string();
    (code, format!("{body}\n"))
}

fn bootstrap_err_http(err: &BootstrapError) -> (u16, String) {
    let code = match err {
        BootstrapError::InvalidField { .. }
        | BootstrapError::InvalidDifferentialCorpus { .. }
        | BootstrapError::DuplicateDifferentialCase { .. } => 400,
        BootstrapError::RecoveryImmutable
        | BootstrapError::RecoveryNotInitialized
        | BootstrapError::NoCandidateStaged
        | BootstrapError::CandidateNotVerified
        | BootstrapError::PromotionHashMismatch { .. }
        | BootstrapError::MissingVerificationReceipt { .. } => 409,
        BootstrapError::StageOrderMismatch { .. }
        | BootstrapError::BrokenParentLinkage { .. }
        | BootstrapError::InputClosureMismatch { .. }
        | BootstrapError::CompilerEquivalenceMismatch { .. }
        | BootstrapError::ArtifactEquivalenceMismatch { .. }
        | BootstrapError::KernelEquivalenceMismatch { .. }
        | BootstrapError::ReferenceCompilerMismatch { .. }
        | BootstrapError::DifferentialMismatch { .. } => 422,
        BootstrapError::GenerationOverflow | BootstrapError::CorruptLedger(_) => 500,
    };
    err_json(code, err.code(), format!("{err}"))
}

fn commit_staged(
    staged: &mut ToolchainBootstrapStore,
    prev_gen: u64,
    active_bank: Option<usize>,
) -> Result<(usize, u64), (u16, String)> {
    let io = Fat32BootstrapStoreIo;
    match commit_store_to(&io, staged, prev_gen, active_bank) {
        Ok((new_bank, new_gen)) => {
            staged.set_ledger_generation(new_gen);
            let mut st = BOOTSTRAP_STATE.lock();
            st.store = staged.clone();
            st.active_bank = Some(new_bank);
            Ok((new_bank, new_gen))
        }
        Err(BootstrapPersistError::AbortedClean(err)) => {
            kprintln!("[bootstrap] Ledger commit aborted cleanly: {err}");
            Err(err_json(500, "persist_aborted", err))
        }
        Err(BootstrapPersistError::Ambiguous(err)) => {
            kprintln!("[bootstrap] Ledger commit AMBIGUOUS — suspending store fail-closed: {err}");
            BOOTSTRAP_STATE.lock().store_unavailable = Some(err.clone());
            Err(err_json(
                503,
                "store_unavailable",
                format!("bootstrap ledger store unavailable: {err}"),
            ))
        }
    }
}

fn opt_hex_32(h: Option<[u8; 32]>) -> Value {
    match h {
        Some(bytes) => Value::String(hex_encode_32(&bytes)),
        None => Value::Null,
    }
}

fn record_json(rec: &ToolchainRecord) -> Value {
    json!({
        "generation": rec.generation,
        "provenance_hash": hex_encode_32(&rec.provenance_hash),
        "compiler_sha256": hex_encode_32(&rec.compiler_sha256),
        "linker_sha256": hex_encode_32(&rec.linker_sha256),
        "sysroot_manifest_sha256": hex_encode_32(&rec.sysroot_manifest_sha256),
        "source_closure_sha256": hex_encode_32(&rec.source_closure_sha256),
        "built_artifact_sha256": hex_encode_32(&rec.built_artifact_sha256),
        "built_kernel_sha256": opt_hex_32(rec.built_kernel_sha256),
        "differential_corpus_sha256": opt_hex_32(rec.differential_corpus_sha256),
        "target_triple": rec.target_triple,
        "deterministic_flags": rec.deterministic_flags,
        "verified_equivalence": rec.verified_equivalence,
        "verified_differential": rec.verified_differential,
    })
}

fn receipt_json(rcpt: &BootstrapReceipt) -> Value {
    json!({
        "id": rcpt.id,
        "timestamp_ns": rcpt.timestamp_ns,
        "action": rcpt.action.as_str(),
        "resulting_slot": rcpt.resulting_slot.as_str(),
        "ok": rcpt.ok,
        "provenance_hash": opt_hex_32(rcpt.provenance_hash),
        "compiler_sha256": opt_hex_32(rcpt.compiler_sha256),
        "detail": rcpt.detail,
        "prev_hash": hex_encode_32(&rcpt.prev_hash),
        "entry_hash": hex_encode_32(&rcpt.entry_hash),
    })
}

fn parse_object(body: &str, allow_empty: bool) -> Result<Map<String, Value>, (u16, String)> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        if allow_empty {
            return Ok(Map::new());
        }
        return Err(err_json(400, "invalid_json", "request body is empty"));
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(Value::Object(map)) => Ok(map),
        Ok(_) => Err(err_json(
            400,
            "invalid_json",
            "request body must be a JSON object",
        )),
        Err(err) => Err(err_json(
            400,
            "invalid_json",
            format!("invalid JSON body: {err}"),
        )),
    }
}

fn req_hash32(obj: &Map<String, Value>, field: &str) -> Result<[u8; 32], (u16, String)> {
    match obj.get(field).and_then(Value::as_str) {
        Some(raw) => hex_decode_32(raw)
            .map_err(|e| err_json(400, "invalid_field", format!("field '{field}': {e}"))),
        None => Err(err_json(
            400,
            "invalid_field",
            format!("field '{field}' must be a 64-character hex SHA-256 string"),
        )),
    }
}

fn opt_hash32(obj: &Map<String, Value>, field: &str) -> Result<Option<[u8; 32]>, (u16, String)> {
    match obj.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(raw)) => hex_decode_32(raw)
            .map(Some)
            .map_err(|e| err_json(400, "invalid_field", format!("field '{field}': {e}"))),
        Some(_) => Err(err_json(
            400,
            "invalid_field",
            format!("field '{field}' must be a 64-character hex SHA-256 string or null"),
        )),
    }
}

fn req_string(
    obj: &Map<String, Value>,
    field: &str,
    allow_empty: bool,
) -> Result<String, (u16, String)> {
    match obj.get(field).and_then(Value::as_str) {
        Some(s) if allow_empty || !s.trim().is_empty() => Ok(String::from(s)),
        _ => Err(err_json(
            400,
            "invalid_field",
            format!("field '{field}' must be a valid string"),
        )),
    }
}

fn req_i32(obj: &Map<String, Value>, field: &str) -> Result<i32, (u16, String)> {
    obj.get(field)
        .and_then(Value::as_i64)
        .and_then(|v| i32::try_from(v).ok())
        .ok_or_else(|| {
            err_json(
                400,
                "invalid_field",
                format!("field '{field}' must be a 32-bit integer"),
            )
        })
}

fn parse_stage(
    val: &Value,
    default_stage: BootstrapStage,
) -> Result<StageProvenance, (u16, String)> {
    let obj = val
        .as_object()
        .ok_or_else(|| err_json(400, "invalid_field", "stage record must be a JSON object"))?;
    let stage = match obj.get("stage") {
        None => default_stage,
        Some(Value::String(s)) => match s.as_str() {
            "stage_a" => BootstrapStage::StageA,
            "stage_b" => BootstrapStage::StageB,
            "stage_c" => BootstrapStage::StageC,
            other => {
                return Err(err_json(
                    400,
                    "invalid_field",
                    format!("unknown stage '{other}'"),
                ));
            }
        },
        Some(_) => {
            return Err(err_json(
                400,
                "invalid_field",
                "field 'stage' must be 'stage_a', 'stage_b', or 'stage_c'",
            ));
        }
    };
    Ok(StageProvenance {
        stage,
        compiler_sha256: req_hash32(obj, "compiler_sha256")?,
        parent_compiler_sha256: opt_hash32(obj, "parent_compiler_sha256")?,
        linker_sha256: req_hash32(obj, "linker_sha256")?,
        sysroot_manifest_sha256: req_hash32(obj, "sysroot_manifest_sha256")?,
        source_closure_sha256: req_hash32(obj, "source_closure_sha256")?,
        target_triple: req_string(obj, "target_triple", false)?,
        deterministic_flags: match obj.get("deterministic_flags") {
            None => String::new(),
            Some(_) => req_string(obj, "deterministic_flags", true)?,
        },
        built_artifact_sha256: req_hash32(obj, "built_artifact_sha256")?,
        built_kernel_sha256: opt_hash32(obj, "built_kernel_sha256")?,
    })
}

fn parse_differential(val: &Value) -> Result<DifferentialCorpus, (u16, String)> {
    let obj = val.as_object().ok_or_else(|| {
        err_json(
            400,
            "invalid_field",
            "field 'differential' must be a JSON object",
        )
    })?;
    let reference_rustc_sha256 = req_hash32(obj, "reference_rustc_sha256")?;
    let raw_cases = obj.get("cases").and_then(Value::as_array).ok_or_else(|| {
        err_json(
            400,
            "invalid_field",
            "field 'differential.cases' must be an array",
        )
    })?;
    let mut cases = Vec::with_capacity(raw_cases.len());
    for item in raw_cases {
        let cobj = item.as_object().ok_or_else(|| {
            err_json(
                400,
                "invalid_field",
                "each differential case must be a JSON object",
            )
        })?;
        let case_ref = match cobj.get("reference_rustc_sha256") {
            None => reference_rustc_sha256,
            Some(_) => req_hash32(cobj, "reference_rustc_sha256")?,
        };
        cases.push(DifferentialCase {
            name: req_string(cobj, "name", false)?,
            reference_rustc_sha256: case_ref,
            reference_output_sha256: req_hash32(cobj, "reference_output_sha256")?,
            candidate_output_sha256: req_hash32(cobj, "candidate_output_sha256")?,
            reference_exit_code: req_i32(cobj, "reference_exit_code")?,
            candidate_exit_code: req_i32(cobj, "candidate_exit_code")?,
        });
    }
    Ok(DifferentialCorpus {
        reference_rustc_sha256,
        cases,
    })
}

/// Restores the crash-safe two-bank compiler bootstrap ledger from ESP
/// (`/esp/CRANBST0.DAT` / `/esp/CRANBST1.DAT`) at boot.
pub fn restore() {
    let io = Fat32BootstrapStoreIo;
    let restored = restore_store_from(&io);
    for warn in &restored.warnings {
        kprintln!("[bootstrap] Store warning: {warn}");
    }
    if let Some(bank) = restored.active_bank {
        kprintln!(
            "[bootstrap] Restored toolchain ledger from bank {bank} ledger_gen={} tc_gen={} active={} receipts={}",
            restored.store.ledger_generation(),
            restored.store.toolchain_generation(),
            restored.store.active_slot().as_str(),
            restored.store.receipts().len(),
        );
    }
    let suspend = restored.should_suspend_store();
    let mut st = BOOTSTRAP_STATE.lock();
    st.store = restored.store;
    st.active_bank = restored.active_bank;
    if suspend {
        st.store_unavailable = Some(restored.warnings.join("; "));
        kprintln!(
            "[bootstrap] Store suspended fail-closed at boot (unreadable={} corrupt={}): {}",
            restored.unreadable_banks,
            restored.corrupt_banks,
            st.store_unavailable.as_deref().unwrap_or("")
        );
    }
}

/// Returns the structured JSON status of the 3-generation compiler bootstrap store
/// (`GET /build/bootstrap/status`).
pub fn status_json() -> String {
    let (store, active_bank, store_unavailable) = {
        let st = BOOTSTRAP_STATE.lock();
        (
            st.store.clone(),
            st.active_bank,
            st.store_unavailable.clone(),
        )
    };
    let receipts: Vec<Value> = store.receipts().iter().map(receipt_json).collect();
    let body = json!({
        "ok": true,
        "store_available": store_unavailable.is_none(),
        "store_error": store_unavailable,
        "active_bank": active_bank,
        "banks": BOOTSTRAP_STORE_BANKS,
        "ledger_generation": store.ledger_generation(),
        "toolchain_generation": store.toolchain_generation(),
        "active_slot": store.active_slot().as_str(),
        "active": store.active_record().map(record_json),
        "recovery": store.recovery().map(record_json),
        "stable": store.stable().map(record_json),
        "previous_stable": store.previous_stable().map(record_json),
        "candidate": store.candidate().map(record_json),
        "receipt_count": receipts.len(),
        "receipts": receipts,
    })
    .to_string();
    format!("{body}\n")
}

/// Verifies an A -> B -> C compiler bootstrap chain and differential corpus (or initializes
/// the immutable factory `Recovery` seed), durably staging `Candidate` only on 100% pass
/// (`POST /build/bootstrap/verify`).
pub fn verify_json(body: &str) -> Result<String, (u16, String)> {
    let obj = parse_object(body, false)?;
    let now = cpu::now_nanos();
    let recovery_seed = match obj.get("recovery") {
        Some(v) => Some(parse_stage(v, BootstrapStage::StageA)?),
        None => None,
    };
    let has_chain = obj.contains_key("stage_a")
        || obj.contains_key("stage_b")
        || obj.contains_key("stage_c")
        || obj.contains_key("differential");

    if !has_chain {
        let Some(seed) = recovery_seed else {
            return Err(err_json(
                400,
                "invalid_request",
                "provide either 'recovery' seed or full ('stage_a', 'stage_b', 'stage_c', 'differential') chain",
            ));
        };
        let rec = ToolchainRecord::from_recovery_seed(&seed).map_err(|e| bootstrap_err_http(&e))?;
        let _persist = persist_lock();
        let (mut staged, prev_gen, active_bank) = snapshot_for_commit()?;
        let receipt = staged
            .initialize_recovery(rec, now)
            .map_err(|e| bootstrap_err_http(&e))?
            .clone();
        let (bank, ledger_gen) = commit_staged(&mut staged, prev_gen, active_bank)?;
        let out = json!({
            "ok": true,
            "action": "initialize_recovery",
            "active_slot": staged.active_slot().as_str(),
            "recovery": staged.recovery().map(record_json),
            "receipt_id": receipt.id,
            "bank": bank,
            "ledger_generation": ledger_gen,
        })
        .to_string();
        return Ok(format!("{out}\n"));
    }

    let stage_a = parse_stage(
        obj.get("stage_a")
            .ok_or_else(|| err_json(400, "invalid_field", "missing 'stage_a' object"))?,
        BootstrapStage::StageA,
    )?;
    let stage_b = parse_stage(
        obj.get("stage_b")
            .ok_or_else(|| err_json(400, "invalid_field", "missing 'stage_b' object"))?,
        BootstrapStage::StageB,
    )?;
    let stage_c = parse_stage(
        obj.get("stage_c")
            .ok_or_else(|| err_json(400, "invalid_field", "missing 'stage_c' object"))?,
        BootstrapStage::StageC,
    )?;
    let differential = parse_differential(
        obj.get("differential")
            .ok_or_else(|| err_json(400, "invalid_field", "missing 'differential' object"))?,
    )?;
    let chain = BootstrapChain {
        stage_a,
        stage_b,
        stage_c,
        differential,
    };

    let _persist = persist_lock();
    let (base_store, prev_gen, active_bank) = snapshot_for_commit()?;

    let mut staged = base_store.clone();
    if let Some(seed) = recovery_seed {
        let rec = ToolchainRecord::from_recovery_seed(&seed).map_err(|e| bootstrap_err_http(&e))?;
        staged
            .initialize_recovery(rec, now)
            .map_err(|e| bootstrap_err_http(&e))?;
    }

    match staged.verify_and_stage_candidate(&chain, now) {
        Ok((verdict, receipt)) => {
            let receipt_id = receipt.id;
            let (bank, ledger_gen) = commit_staged(&mut staged, prev_gen, active_bank)?;
            let out = json!({
                "ok": true,
                "verified_equivalence": true,
                "verified_differential": true,
                "candidate_provenance_hash": hex_encode_32(&verdict.candidate_provenance_hash),
                "stage_a_hash": hex_encode_32(&verdict.stage_a_hash),
                "stage_b_hash": hex_encode_32(&verdict.stage_b_hash),
                "stage_c_hash": hex_encode_32(&verdict.stage_c_hash),
                "compiler_sha256": hex_encode_32(&verdict.compiler_sha256),
                "built_artifact_sha256": hex_encode_32(&verdict.built_artifact_sha256),
                "built_kernel_sha256": opt_hex_32(verdict.built_kernel_sha256),
                "differential_corpus_sha256": hex_encode_32(&verdict.differential_corpus_sha256),
                "differential_case_count": verdict.differential_case_count,
                "active_slot": staged.active_slot().as_str(),
                "candidate": staged.candidate().map(record_json),
                "receipt_id": receipt_id,
                "bank": bank,
                "ledger_generation": ledger_gen,
            })
            .to_string();
            Ok(format!("{out}\n"))
        }
        Err(err) => {
            if base_store.recovery().is_some() {
                let mut audit = base_store;
                audit.record_failed_verification(
                    Some(chain.chain_provenance_hash()),
                    Some(chain.stage_c.compiler_sha256),
                    &err,
                    now,
                );
                let _ = commit_staged(&mut audit, prev_gen, active_bank);
            }
            Err(bootstrap_err_http(&err))
        }
    }
}

/// Promotes the staged verified `Candidate` to `Stable` only when bound to the exact
/// `provenance_hash` and backed by a durable readback-verified two-bank ESP commit
/// (`POST /build/bootstrap/promote`).
pub fn promote_json(body: &str) -> Result<String, (u16, String)> {
    let obj = parse_object(body, false)?;
    let expected_hash = req_hash32(&obj, "provenance_hash")?;
    let now = cpu::now_nanos();

    let _persist = persist_lock();
    let (mut staged, prev_gen, active_bank) = snapshot_for_commit()?;
    let (promoted, receipt) = staged
        .promote_candidate(expected_hash, now)
        .map_err(|e| bootstrap_err_http(&e))?;
    let promoted_val = record_json(promoted);
    let receipt_id = receipt.id;
    let (bank, ledger_gen) = commit_staged(&mut staged, prev_gen, active_bank)?;

    let out = json!({
        "ok": true,
        "active_slot": staged.active_slot().as_str(),
        "toolchain_generation": staged.toolchain_generation(),
        "promoted": promoted_val,
        "previous_stable": staged.previous_stable().map(record_json),
        "receipt_id": receipt_id,
        "bank": bank,
        "ledger_generation": ledger_gen,
    })
    .to_string();
    Ok(format!("{out}\n"))
}

/// Performs atomic rollback (`Candidate -> Stable -> Recovery`) or explicit `Stable` invalidation
/// to immutable `Recovery` (`POST /build/bootstrap/rollback`).
pub fn rollback_json(body: &str) -> Result<String, (u16, String)> {
    let obj = parse_object(body, true)?;
    let target = match obj.get("target") {
        None => "auto",
        Some(Value::String(s)) if matches!(s.as_str(), "auto" | "recovery") => s.as_str(),
        _ => {
            return Err(err_json(
                400,
                "invalid_field",
                "field 'target' must be 'auto' or 'recovery'",
            ));
        }
    };
    let reason = match obj.get("reason") {
        None => "operator requested rollback",
        Some(Value::String(s)) => s.as_str(),
        _ => {
            return Err(err_json(
                400,
                "invalid_field",
                "field 'reason' must be a string",
            ));
        }
    };
    let now = cpu::now_nanos();

    let _persist = persist_lock();
    let (mut staged, prev_gen, active_bank) = snapshot_for_commit()?;
    let (new_slot, receipt) = if target == "recovery" {
        staged.invalidate_stable(reason, now)
    } else {
        staged.rollback(reason, now)
    }
    .map_err(|e| bootstrap_err_http(&e))?;
    let receipt_id = receipt.id;
    let (bank, ledger_gen) = commit_staged(&mut staged, prev_gen, active_bank)?;

    let out = json!({
        "ok": true,
        "active_slot": new_slot.as_str(),
        "active": staged.active_record().map(record_json),
        "stable": staged.stable().map(record_json),
        "candidate": staged.candidate().map(record_json),
        "receipt_id": receipt_id,
        "bank": bank,
        "ledger_generation": ledger_gen,
    })
    .to_string();
    Ok(format!("{out}\n"))
}
