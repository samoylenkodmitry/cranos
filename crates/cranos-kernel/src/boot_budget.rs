//! Kernel boot-budget evaluation, persistent 16-boot rolling history, and HTTP handlers
//! for `GET /boot/budget` and `POST /boot/budget/compare`.

use alloc::format;
use alloc::string::String;
use cranos_runtime::boot_budget::{
    BootBudgetProfile, BootHistoryEntry, BootHistoryRing, RegressionThresholds,
    compare_boot_traces, evaluate_boot_budget, hash_kernel_tag, parse_trace_json,
};
use serde_json::Value;

use crate::sync::SpinMutex;
use crate::{boot_slots, boot_trace, fat32, kprintln, power};

const ESP_HISTORY_PATH: &str = "/esp/CRNBTR01.DAT";
const MAX_HISTORY_BYTES: usize = 4096;
const KERNEL_TAG: &str = concat!(env!("CARGO_PKG_VERSION"), ":", env!("CRANOS_BUILD_TIME"));

struct HistoryState {
    restored: bool,
    current_seq: Option<u64>,
    ring: BootHistoryRing,
}

impl HistoryState {
    const fn new() -> Self {
        Self {
            restored: false,
            current_seq: None,
            ring: BootHistoryRing::new(),
        }
    }
}

static HISTORY: SpinMutex<HistoryState> = SpinMutex::new(HistoryState::new());

/// Selects the default cold-boot budget profile for the active environment.
pub fn default_profile() -> BootBudgetProfile {
    if power::snapshot().is_hypervisor {
        BootBudgetProfile::QemuKvmCi
    } else {
        BootBudgetProfile::BareMetalDailyDriver
    }
}

fn kernel_tag_hash() -> u64 {
    hash_kernel_tag(KERNEL_TAG)
}

fn ensure_history_restored() {
    let already_restored = HISTORY.lock().restored;
    if already_restored {
        return;
    }
    let disk_bytes = if boot_slots::mounted() {
        match fat32::read_complete(ESP_HISTORY_PATH, MAX_HISTORY_BYTES) {
            Ok(bytes) => Some(bytes),
            Err(_) => None,
        }
    } else {
        None
    };

    let mut recovery_note: Option<&'static str> = None;
    {
        let mut st = HISTORY.lock();
        if !st.restored {
            if let Some(bytes) = disk_bytes {
                let (ring, err) = BootHistoryRing::decode_recover(&bytes);
                recovery_note = err;
                st.ring = ring;
            }
            st.restored = true;
        }
    }
    if let Some(err) = recovery_note {
        kprintln!(
            "[boot_budget] Ignoring corrupt {} ({}); reset rolling history ring fail-closed",
            ESP_HISTORY_PATH,
            err
        );
    }
}

/// Evaluates the live `boot_trace` snapshot against `BootBudgetProfile` and returns JSON
/// containing per-stage verdict, waterfall summary, and rolling 16-boot statistics.
pub fn budget_json(profile_override: Option<&str>, persist: bool) -> Result<String, String> {
    let profile = match profile_override {
        Some(raw) if !raw.trim().is_empty() => {
            BootBudgetProfile::parse(raw).map_err(String::from)?
        }
        _ => default_profile(),
    };

    ensure_history_restored();

    let live_json = boot_trace::trace_json();
    let trace = parse_trace_json(&live_json)
        .map_err(|e| format!("failed to parse live /boot/trace snapshot: {e}"))?;
    let verdict = evaluate_boot_budget(&trace, profile);

    let (json_no_persist, encoded_for_persist) = {
        let mut st = HISTORY.lock();
        let seq = match st.current_seq {
            Some(seq) => seq,
            None => {
                let next = st.ring.next_boot_seq();
                st.current_seq = Some(next);
                next
            }
        };
        let entry = BootHistoryEntry::from_verdict(seq, kernel_tag_hash(), &trace, &verdict);
        st.ring.upsert_latest(entry);
        let encoded = persist.then(|| st.ring.encode());
        let rendered = if encoded.is_none() {
            Some(verdict.to_json_with_history(&st.ring))
        } else {
            None
        };
        (rendered, encoded)
    };

    if let Some(rendered) = json_no_persist {
        return Ok(rendered);
    }

    let persist_result = match encoded_for_persist.expect("persist requested") {
        Ok(bytes) => {
            if boot_slots::mounted() {
                match fat32::write_file_safe(ESP_HISTORY_PATH, &bytes) {
                    Ok(note) => (true, note),
                    Err(err) => (false, String::from(err)),
                }
            } else {
                (false, String::from("ESP volume not mounted"))
            }
        }
        Err(err) => (false, String::from(err)),
    };

    let st = HISTORY.lock();
    Ok(verdict.to_json_with_history_and_persist(
        &st.ring,
        Some((persist_result.0, persist_result.1.as_str())),
    ))
}

fn opt_obj_u64(obj: &serde_json::Map<String, Value>, key: &str) -> Result<Option<u64>, String> {
    let Some(val) = obj.get(key) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    val.as_u64()
        .ok_or_else(|| format!("'{key}' must be an unsigned integer"))
        .map(Some)
}

/// Evaluates a baseline-vs-candidate boot comparison request from JSON.
pub fn compare_json(
    body: &str,
    profile_override: Option<&str>,
    pct_override: Option<&str>,
    us_override: Option<&str>,
) -> Result<String, String> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Err(String::from(
            "empty body; expected baseline /boot/trace JSON or {\"baseline\": ...}",
        ));
    }
    let root: Value =
        serde_json::from_str(trimmed).map_err(|e| format!("invalid JSON request: {e}"))?;
    let obj = root
        .as_object()
        .ok_or_else(|| String::from("JSON body must be an object"))?;

    let defaults = RegressionThresholds::default();
    let max_regression_pct = if let Some(raw) = pct_override {
        raw.trim()
            .parse::<u32>()
            .map_err(|_| String::from("max_regression_pct query param must be a u32"))?
    } else if let Some(v) = opt_obj_u64(obj, "max_regression_pct")? {
        u32::try_from(v).map_err(|_| String::from("max_regression_pct exceeds u32 range"))?
    } else {
        defaults.max_regression_pct
    };
    let max_regression_us = if let Some(raw) = us_override {
        raw.trim()
            .parse::<u64>()
            .map_err(|_| String::from("max_regression_us query param must be a u64"))?
    } else if let Some(v) = opt_obj_u64(obj, "max_regression_us")? {
        v
    } else {
        defaults.max_regression_us
    };

    let body_profile = obj
        .get("profile")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty());
    let profile = match profile_override.or(body_profile) {
        Some(raw) => BootBudgetProfile::parse(raw).map_err(String::from)?,
        None => default_profile(),
    };

    let baseline = if let Some(base_val) = obj.get("baseline") {
        let base_str = serde_json::to_string(base_val)
            .map_err(|e| format!("failed to serialize baseline trace: {e}"))?;
        parse_trace_json(&base_str).map_err(|e| format!("invalid baseline trace: {e}"))?
    } else {
        parse_trace_json(trimmed).map_err(|e| format!("invalid baseline trace: {e}"))?
    };

    let candidate_json = if let Some(cand_val) = obj.get("candidate") {
        serde_json::to_string(cand_val)
            .map_err(|e| format!("failed to serialize candidate trace: {e}"))?
    } else {
        boot_trace::trace_json()
    };
    let candidate =
        parse_trace_json(&candidate_json).map_err(|e| format!("invalid candidate trace: {e}"))?;

    let thresholds = RegressionThresholds::new(max_regression_pct, max_regression_us);
    let comparison = compare_boot_traces(&baseline, &candidate, thresholds);
    let verdict = evaluate_boot_budget(&candidate, profile);

    let comp_json = comparison.to_json();
    let verdict_json = verdict.to_json();
    let prefix = comp_json
        .trim_end()
        .strip_suffix('}')
        .ok_or_else(|| String::from("malformed comparison JSON"))?;
    Ok(format!(
        "{prefix},\"candidate_verdict\":{}}}\n",
        verdict_json.trim_end()
    ))
}
