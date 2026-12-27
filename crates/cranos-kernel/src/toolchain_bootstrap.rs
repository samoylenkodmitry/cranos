//! Track F Stage 6 (`#173`): kernel ESP persistence and HTTP control plane for self-hosting
//! native compiler bootstrap verification (A -> B -> C equivalence + differential reference check)
//! and 3-generation transactional toolchain rollback (`Recovery` / `Stable` / `Candidate`).

use alloc::string::String;
use alloc::vec::Vec;
use std::sync::Mutex;

use cranos_runtime::kernel_boot_s3_search_hotpath::{
    BootstrapParseErr, format_bootstrap_store_unavailable, parse_bootstrap_promote_request,
    parse_bootstrap_rollback_request, parse_bootstrap_verify_request,
};
use cranos_runtime::kernel_services_hotpath::{
    write_bootstrap_error_json, write_bootstrap_init_recovery_json, write_bootstrap_promote_json,
    write_bootstrap_rollback_json, write_bootstrap_status_json, write_bootstrap_verify_json,
};
use cranos_runtime::toolchain_bootstrap::{
    BootstrapError, BootstrapPersistError, BootstrapStoreIo, MAX_BOOTSTRAP_STORE_BYTES,
    ToolchainBootstrapStore, ToolchainRecord, commit_store_to, restore_store_from,
};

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
            format_bootstrap_store_unavailable(reason),
        ));
    }
    Ok((
        st.store.clone(),
        st.store.ledger_generation(),
        st.active_bank,
    ))
}

fn parse_err_http(err: BootstrapParseErr) -> (u16, String) {
    err_json(400, err.code, err.message)
}

fn err_json(code: u16, error_code: &str, message: impl AsRef<str>) -> (u16, String) {
    let msg = message.as_ref();
    let mut out = String::with_capacity(48 + error_code.len() + msg.len());
    write_bootstrap_error_json(error_code, msg, &mut out);
    (code, out)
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
    let mut msg = String::with_capacity(96);
    err.append_display_into(&mut msg);
    err_json(code, err.code(), msg)
}

fn commit_staged<R>(
    mut staged: ToolchainBootstrapStore,
    prev_gen: u64,
    active_bank: Option<usize>,
    on_committed: impl FnOnce(&ToolchainBootstrapStore, usize, u64) -> R,
) -> Result<R, (u16, String)> {
    let io = Fat32BootstrapStoreIo;
    match commit_store_to(&io, &staged, prev_gen, active_bank) {
        Ok((new_bank, new_gen)) => {
            staged.set_ledger_generation(new_gen);
            let res = on_committed(&staged, new_bank, new_gen);
            let mut st = BOOTSTRAP_STATE.lock();
            st.store = staged;
            st.active_bank = Some(new_bank);
            Ok(res)
        }
        Err(BootstrapPersistError::AbortedClean(err)) => {
            kprintln!("[bootstrap] Ledger commit aborted cleanly: {err}");
            Err(err_json(500, "persist_aborted", err))
        }
        Err(BootstrapPersistError::Ambiguous(err)) => {
            kprintln!("[bootstrap] Ledger commit AMBIGUOUS — suspending store fail-closed: {err}");
            let msg = format_bootstrap_store_unavailable(&err);
            BOOTSTRAP_STATE.lock().store_unavailable = Some(err);
            Err(err_json(503, "store_unavailable", msg))
        }
    }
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
    let st = BOOTSTRAP_STATE.lock();
    let mut out = String::with_capacity(2048 + st.store.receipts().len() * 448);
    write_bootstrap_status_json(
        &st.store,
        st.active_bank,
        st.store_unavailable.as_deref(),
        &mut out,
    );
    out
}

/// Verifies an A -> B -> C compiler bootstrap chain and differential corpus (or initializes
/// the immutable factory `Recovery` seed), durably staging `Candidate` only on 100% pass
/// (`POST /build/bootstrap/verify`).
pub fn verify_json(body: &str) -> Result<String, (u16, String)> {
    let parsed = parse_bootstrap_verify_request(body).map_err(parse_err_http)?;
    let now = cpu::now_nanos();
    let Some(chain) = parsed.chain else {
        let seed = parsed.recovery.ok_or_else(|| {
            err_json(
                400,
                "invalid_request",
                "provide either 'recovery' seed or full ('stage_a', 'stage_b', 'stage_c', 'differential') chain",
            )
        })?;
        let rec = ToolchainRecord::from_recovery_seed(&seed).map_err(|e| bootstrap_err_http(&e))?;
        let _persist = persist_lock();
        let (mut staged, prev_gen, active_bank) = snapshot_for_commit()?;
        let receipt_id = staged
            .initialize_recovery(rec, now)
            .map_err(|e| bootstrap_err_http(&e))?
            .id;
        return commit_staged(staged, prev_gen, active_bank, |store, bank, ledger_gen| {
            let mut out = String::with_capacity(1024);
            write_bootstrap_init_recovery_json(store, receipt_id, bank, ledger_gen, &mut out);
            out
        });
    };
    let recovery_seed = parsed.recovery;

    let _persist = persist_lock();
    let (mut staged, prev_gen, active_bank) = snapshot_for_commit()?;
    let had_recovery = staged.recovery().is_some();

    if let Some(seed) = recovery_seed {
        let rec = ToolchainRecord::from_recovery_seed(&seed).map_err(|e| bootstrap_err_http(&e))?;
        staged
            .initialize_recovery(rec, now)
            .map_err(|e| bootstrap_err_http(&e))?;
    }

    match staged.verify_and_stage_candidate(&chain, now) {
        Ok((verdict, receipt)) => {
            let receipt_id = receipt.id;
            commit_staged(staged, prev_gen, active_bank, |store, bank, ledger_gen| {
                let mut out = String::with_capacity(2048);
                write_bootstrap_verify_json(
                    store, &verdict, receipt_id, bank, ledger_gen, &mut out,
                );
                out
            })
        }
        Err(err) => {
            if had_recovery {
                let mut audit = BOOTSTRAP_STATE.lock().store.clone();
                audit.record_failed_verification(
                    Some(chain.chain_provenance_hash()),
                    Some(chain.stage_c.compiler_sha256),
                    &err,
                    now,
                );
                let _ = commit_staged(audit, prev_gen, active_bank, |_, _, _| ());
            }
            Err(bootstrap_err_http(&err))
        }
    }
}

/// Promotes the staged verified `Candidate` to `Stable` only when bound to the exact
/// `provenance_hash` and backed by a durable readback-verified two-bank ESP commit
/// (`POST /build/bootstrap/promote`).
pub fn promote_json(body: &str) -> Result<String, (u16, String)> {
    let expected_hash = parse_bootstrap_promote_request(body).map_err(parse_err_http)?;
    let now = cpu::now_nanos();

    let _persist = persist_lock();
    let (mut staged, prev_gen, active_bank) = snapshot_for_commit()?;
    let (_, receipt) = staged
        .promote_candidate(expected_hash, now)
        .map_err(|e| bootstrap_err_http(&e))?;
    let receipt_id = receipt.id;
    commit_staged(staged, prev_gen, active_bank, |store, bank, ledger_gen| {
        let Some(promoted) = store.stable() else {
            return Err(err_json(
                500,
                "internal_error",
                "promoted stable record missing",
            ));
        };
        let mut out = String::with_capacity(2048);
        write_bootstrap_promote_json(store, promoted, receipt_id, bank, ledger_gen, &mut out);
        Ok(out)
    })?
}

/// Performs atomic rollback (`Candidate -> Stable -> Recovery`) or explicit `Stable` invalidation
/// to immutable `Recovery` (`POST /build/bootstrap/rollback`).
pub fn rollback_json(body: &str) -> Result<String, (u16, String)> {
    let (target, reason) = parse_bootstrap_rollback_request(body).map_err(parse_err_http)?;
    let now = cpu::now_nanos();

    let _persist = persist_lock();
    let (mut staged, prev_gen, active_bank) = snapshot_for_commit()?;
    let (new_slot, receipt) = if target == "recovery" {
        staged.invalidate_stable(&reason, now)
    } else {
        staged.rollback(&reason, now)
    }
    .map_err(|e| bootstrap_err_http(&e))?;
    let receipt_id = receipt.id;
    commit_staged(staged, prev_gen, active_bank, |store, bank, ledger_gen| {
        let mut out = String::with_capacity(2048);
        write_bootstrap_rollback_json(store, new_slot, receipt_id, bank, ledger_gen, &mut out);
        out
    })
}
