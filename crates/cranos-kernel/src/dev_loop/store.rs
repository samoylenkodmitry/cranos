use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::dev_loop::{
    DevPersistError, NewReceipt, commit_ledger_to, hex_decode_32, restore_ledger_from,
};
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::{
    JsonError, JsonObject, parse_json_object, write_dev_field_colon_err_into,
};
use cranos_runtime::kernel_driver_build_intents_hotpath::inject_receipt_id_in_place;
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    write_dev_field_err_into, write_dev_field_range_err_into, write_dev_store_unavailable_into,
};

use crate::kprintln;

use super::state::*;

pub(super) fn dev_store_err(reason: &str) -> (u16, String) {
    let mut msg = String::new();
    write_dev_store_unavailable_into(&mut msg, reason);
    (503, msg)
}

pub(super) fn ensure_store_available() -> Result<(), (u16, String)> {
    let st = DEV_STATE.lock();
    if let Some(reason) = st.store_unavailable.as_deref() {
        return Err(dev_store_err(reason));
    }
    Ok(())
}

pub(super) fn commit_new_receipt(input: NewReceipt<'_>) -> Result<u64, (u16, String)> {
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

pub(super) fn parse_dev_op_object(body: &str) -> Result<JsonObject<'_>, (u16, String)> {
    parse_json_object(body).map_err(|err| match err {
        JsonError::InvalidJson => (400, String::from("invalid dev op JSON")),
        JsonError::NotAnObject => (400, String::from("dev op payload must be a JSON object")),
    })
}

// Strict optional positive integer parser: rejects `null`, `0`, negatives, floats, strings, etc.
pub(super) fn opt_u64_id(obj: &JsonObject<'_>, field: &str) -> Result<Option<u64>, (u16, String)> {
    match obj.get_u64(field) {
        None => Ok(None),
        Some(Ok(n)) if n >= 1 => Ok(Some(n)),
        Some(_) => {
            let mut msg = String::new();
            write_dev_field_err_into(&mut msg, field, "must be a positive integer");
            Err((400, msg))
        }
    }
}

// Strict optional non-empty string parser: rejects non-strings or blank strings when present.
pub(super) fn opt_str<'a>(
    obj: &JsonObject<'a>,
    field: &str,
) -> Result<Option<Cow<'a, str>>, (u16, String)> {
    match obj.get_str(field) {
        None => Ok(None),
        Some(Ok(s)) if !s.trim().is_empty() => Ok(Some(s)),
        Some(_) => {
            let mut msg = String::new();
            write_dev_field_err_into(&mut msg, field, "must be a non-empty string");
            Err((400, msg))
        }
    }
}

// Strict optional 64-hex SHA-256 parser: rejects non-strings or malformed hex when present.
pub(super) fn opt_hash32(
    obj: &JsonObject<'_>,
    field: &str,
) -> Result<Option<[u8; 32]>, (u16, String)> {
    match obj.get_str(field) {
        None => Ok(None),
        Some(Ok(s)) => hex_decode_32(&s).map(Some).map_err(|e| {
            let mut msg = String::new();
            write_dev_field_colon_err_into(&mut msg, field, e);
            (400, msg)
        }),
        Some(Err(())) => {
            let mut msg = String::new();
            write_dev_field_err_into(&mut msg, field, "must be a 64-character hex SHA-256 string");
            Err((400, msg))
        }
    }
}

// Strict optional boolean parser.
pub(super) fn opt_bool(obj: &JsonObject<'_>, field: &str) -> Result<Option<bool>, (u16, String)> {
    match obj.get_bool(field) {
        None => Ok(None),
        Some(Ok(v)) => Ok(Some(v)),
        Some(Err(())) => {
            let mut msg = String::new();
            write_dev_field_err_into(&mut msg, field, "must be a boolean");
            Err((400, msg))
        }
    }
}

// Strict optional bounded `u64` parser.
pub(super) fn opt_u64_range(
    obj: &JsonObject<'_>,
    field: &str,
    min: u64,
    max: u64,
) -> Result<Option<u64>, (u16, String)> {
    match obj.get_u64(field) {
        None => Ok(None),
        Some(Ok(n)) if (min..=max).contains(&n) => Ok(Some(n)),
        Some(_) => {
            let mut msg = String::new();
            write_dev_field_range_err_into(&mut msg, field, min, max);
            Err((400, msg))
        }
    }
}

pub(super) fn upsert_bounded_job<T>(jobs: &mut Vec<(u64, T)>, id: u64, val: T) {
    if jobs.last().is_some_and(|(last_id, _)| id > *last_id) {
        if jobs.len() >= MAX_TRACKED_JOBS {
            let excess = jobs.len() - MAX_TRACKED_JOBS + 1;
            jobs.drain(0..excess);
        }
        jobs.push((id, val));
        return;
    }
    match jobs.binary_search_by_key(&id, |(k, _)| *k) {
        Ok(idx) => jobs[idx].1 = val,
        Err(pos) => {
            jobs.insert(pos, (id, val));
            if jobs.len() > MAX_TRACKED_JOBS {
                let excess = jobs.len() - MAX_TRACKED_JOBS;
                jobs.drain(0..excess);
            }
        }
    }
}

pub(super) fn get_job<T>(jobs: &[(u64, T)], id: u64) -> Option<&T> {
    let idx = jobs.binary_search_by_key(&id, |(k, _)| *k).ok()?;
    Some(&jobs[idx].1)
}

pub(super) fn upsert_bounded_receipt<K: Eq>(entries: &mut Vec<(K, u64)>, key: K, receipt_id: u64) {
    if let Some((_, existing)) = entries.iter_mut().find(|(k, _)| *k == key) {
        *existing = receipt_id;
        return;
    }
    if entries.len() >= MAX_VERIFIED_TRIAL_RECEIPTS
        && let Some((min_idx, _)) = entries.iter().enumerate().min_by_key(|(_, (_, rid))| *rid)
    {
        entries.swap_remove(min_idx);
    }
    entries.push((key, receipt_id));
}

pub(super) fn remove_trial_receipt(
    entries: &mut Vec<(TrialIdentityKey, u64)>,
    name: &str,
    rev: u32,
    sha: [u8; 32],
    src: Option<[u8; 32]>,
) {
    if let Some(pos) = entries
        .iter()
        .position(|((k_name, k_rev, k_sha, k_src), _)| {
            k_name == name && *k_rev == rev && *k_sha == sha && *k_src == src
        })
    {
        entries.swap_remove(pos);
    }
}

pub(super) fn find_trial_receipt(
    entries: &[(TrialIdentityKey, u64)],
    name: &str,
    rev: u32,
    sha: [u8; 32],
    src: Option<[u8; 32]>,
) -> Option<u64> {
    entries
        .iter()
        .find(|((k_name, k_rev, k_sha, k_src), _)| {
            k_name == name && *k_rev == rev && *k_sha == sha && *k_src == src
        })
        .map(|(_, rid)| *rid)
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

pub(super) fn inject_receipt_id_owned(mut resp: String, receipt_id: u64) -> String {
    inject_receipt_id_in_place(&mut resp, receipt_id);
    resp
}
