//! Kernel ACPI S3 device-policy manager and HTTP handlers for `GET /power/sleep/policy`,
//! `POST /power/sleep/policy`, and `POST /power/sleep/selftest`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;
use cranos_runtime::s3_device_policy::{
    S3HistoryRing, S3TargetProfile, SuspendDag, WakePolicy, WakeSource, run_selftest,
};
use serde_json::Value;

use crate::sync::SpinMutex;
use crate::{boot_slots, fat32, kprintln, power};

const ESP_WAKE_POLICY_PATH: &str = "/esp/CRNS3P01.DAT";
const ESP_HISTORY_PATH: &str = "/esp/CRNS3H01.DAT";
const MAX_POLICY_BYTES: usize = 256;
const MAX_HISTORY_BYTES: usize = 4096;

struct S3DevicePolicyState {
    restored: bool,
    dag: Option<SuspendDag>,
    wake_policy: WakePolicy,
    history: S3HistoryRing,
}

impl S3DevicePolicyState {
    const fn new() -> Self {
        Self {
            restored: false,
            dag: None,
            wake_policy: WakePolicy::safe_default(),
            history: S3HistoryRing::new(),
        }
    }
}

static STATE: SpinMutex<S3DevicePolicyState> = SpinMutex::new(S3DevicePolicyState::new());

/// Selects the default S3 resume target profile (`QemuKvmTarget` on hypervisors, else `BareMetalTarget`).
pub fn default_target_profile() -> S3TargetProfile {
    if power::snapshot().is_hypervisor {
        S3TargetProfile::QemuKvmTarget
    } else {
        S3TargetProfile::BareMetalTarget
    }
}

fn ensure_initialized() {
    let already_restored = STATE.lock().restored;
    if already_restored {
        return;
    }

    let (policy_bytes, history_bytes) = if boot_slots::mounted() {
        (
            fat32::read_complete(ESP_WAKE_POLICY_PATH, MAX_POLICY_BYTES).ok(),
            fat32::read_complete(ESP_HISTORY_PATH, MAX_HISTORY_BYTES).ok(),
        )
    } else {
        (None, None)
    };

    let mut policy_err = None;
    let mut history_err = None;
    {
        let mut st = STATE.lock();
        if !st.restored {
            if st.dag.is_none() {
                st.dag = Some(SuspendDag::cranos_default());
            }
            if let Some(bytes) = policy_bytes {
                let (decoded, err) = WakePolicy::decode_or_default(&bytes);
                policy_err = err;
                st.wake_policy = decoded;
            }
            if let Some(bytes) = history_bytes {
                let (ring, err) = S3HistoryRing::decode_recover(&bytes);
                history_err = err;
                st.history = ring;
            }
            st.restored = true;
        }
    }

    if let Some(err) = policy_err {
        kprintln!(
            "[s3_policy] Ignoring corrupt {} ({}); using safe default WakePolicy",
            ESP_WAKE_POLICY_PATH,
            err
        );
    }
    if let Some(err) = history_err {
        kprintln!(
            "[s3_policy] Ignoring corrupt {} ({}); reset S3HistoryRing fail-closed",
            ESP_HISTORY_PATH,
            err
        );
    }
}

fn render_policy_json(
    target: S3TargetProfile,
    dag: &SuspendDag,
    wake_policy: WakePolicy,
    history: &S3HistoryRing,
    persist_status: Option<(bool, &str)>,
) -> String {
    let budget = target.budget();
    let suspend_order = dag.suspend_order().unwrap_or_default();
    let resume_order = dag.resume_order().unwrap_or_default();

    let mut out = String::with_capacity(2048);
    let _ = write!(
        out,
        "{{\"ok\":true,\"target\":\"{}\",\"budgets\":{{\"firmware_wake_us\":{},\"platform_iommu_us\":{},\"i8042_restore_us\":{},\"nvme_ready_us\":{},\"display_cover_us\":{},\"input_ready_us\":{},\"total_resume_us\":{}}},\"dag\":{{\"node_count\":{},\"edge_count\":{},\"suspend_order\":[",
        target.as_str(),
        budget.firmware_wake_us,
        budget.platform_iommu_us,
        budget.i8042_restore_us,
        budget.nvme_ready_us,
        budget.display_cover_us,
        budget.input_ready_us,
        budget.total_resume_us,
        dag.nodes().len(),
        dag.edges().len(),
    );
    for (idx, id) in suspend_order.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "\"{}\"", id.label());
    }
    out.push_str("],\"resume_order\":[");
    for (idx, id) in resume_order.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "\"{}\"", id.label());
    }
    out.push_str("],\"nodes\":[");
    for (idx, n) in dag.nodes().iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"id\":\"{}\",\"class\":\"{}\",\"target_sleep_state\":\"{}\",\"power_state\":\"{}\",\"suspend_priority\":{}}}",
            n.id.label(),
            n.class.as_str(),
            n.target_sleep_state.as_str(),
            n.power_state.as_str(),
            n.suspend_priority
        );
    }
    let _ = write!(
        out,
        "]}},\"wake_policy\":{},\"history\":{}",
        wake_policy.to_json(),
        history.to_json()
    );
    if let Some((ok, note)) = persist_status {
        let escaped = serde_json::to_string(note).unwrap_or_else(|_| String::from("\"\""));
        let _ = write!(out, ",\"persisted\":{ok},\"persist_note\":{escaped}");
    }
    out.push_str("}\n");
    out
}

/// Returns the live S3 device DAG, wake-source allowlist, `< 1 s` resume budgets, and history ring JSON.
pub fn policy_json(target_override: Option<&str>) -> Result<String, String> {
    let target = match target_override {
        Some(raw) if !raw.trim().is_empty() => S3TargetProfile::parse(raw).map_err(String::from)?,
        _ => default_target_profile(),
    };
    ensure_initialized();
    let st = STATE.lock();
    let dag = st.dag.as_ref().expect("DAG initialized");
    Ok(render_policy_json(
        target,
        dag,
        st.wake_policy,
        &st.history,
        None,
    ))
}

fn apply_source_list(
    policy: &mut WakePolicy,
    val: &Value,
    field_name: &str,
    enable: bool,
) -> Result<(), String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("'{field_name}' must be an array of wake source names"))?;
    for item in arr {
        let name = item
            .as_str()
            .ok_or_else(|| format!("entries in '{field_name}' must be strings"))?;
        let src = WakeSource::parse(name).map_err(|_| format!("unknown wake source '{name}'"))?;
        policy.set_enabled(src, enable);
    }
    Ok(())
}

/// Validates and applies a JSON update to the S3 `WakePolicy` allowlist (with optional ESP persistence).
pub fn update_policy_json(body: &str, target_override: Option<&str>) -> Result<String, String> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Err(String::from(
            "empty body; expected JSON object updating S3 wake policy",
        ));
    }
    let root: Value =
        serde_json::from_str(trimmed).map_err(|e| format!("invalid JSON request: {e}"))?;
    let obj = root
        .as_object()
        .ok_or_else(|| String::from("JSON body must be an object"))?;

    let mut target = match target_override {
        Some(raw) if !raw.trim().is_empty() => S3TargetProfile::parse(raw).map_err(String::from)?,
        _ => default_target_profile(),
    };
    let mut persist = false;
    let mut reset_default = false;
    let mut enable_list: Option<&Value> = None;
    let mut disable_list: Option<&Value> = None;
    let mut explicit_sources: Vec<(WakeSource, bool)> = Vec::new();

    for (key, val) in obj {
        match key.as_str() {
            "target" => {
                if target_override.is_none() {
                    let s = val
                        .as_str()
                        .ok_or_else(|| String::from("'target' must be a string"))?;
                    target = S3TargetProfile::parse(s).map_err(String::from)?;
                }
            }
            "persist" => {
                persist = val
                    .as_bool()
                    .ok_or_else(|| String::from("'persist' must be a boolean"))?;
            }
            "reset_default" => {
                reset_default = val
                    .as_bool()
                    .ok_or_else(|| String::from("'reset_default' must be a boolean"))?;
            }
            "enable" => enable_list = Some(val),
            "disable" => disable_list = Some(val),
            other => {
                let src = WakeSource::parse(other)
                    .map_err(|_| format!("unknown S3 wake policy field '{other}'"))?;
                let flag = val
                    .as_bool()
                    .ok_or_else(|| format!("'{other}' must be a boolean"))?;
                explicit_sources.push((src, flag));
            }
        }
    }

    ensure_initialized();
    let encoded_policy = {
        let mut st = STATE.lock();
        let mut next = if reset_default {
            WakePolicy::safe_default()
        } else {
            st.wake_policy
        };
        if let Some(arr) = enable_list {
            apply_source_list(&mut next, arr, "enable", true)?;
        }
        if let Some(arr) = disable_list {
            apply_source_list(&mut next, arr, "disable", false)?;
        }
        for (src, flag) in explicit_sources {
            next.set_enabled(src, flag);
        }
        st.wake_policy = next;
        persist.then(|| next.encode())
    };

    let persist_status = encoded_policy.map(|bytes| {
        if boot_slots::mounted() {
            match fat32::write_file_safe(ESP_WAKE_POLICY_PATH, &bytes) {
                Ok(note) => (true, note),
                Err(err) => (false, String::from(err)),
            }
        } else {
            (false, String::from("ESP volume not mounted"))
        }
    });

    let st = STATE.lock();
    let dag = st.dag.as_ref().expect("DAG initialized");
    Ok(render_policy_json(
        target,
        dag,
        st.wake_policy,
        &st.history,
        persist_status.as_ref().map(|(ok, s)| (*ok, s.as_str())),
    ))
}

/// Runs the in-kernel S3 device policy, rollback, wake-allowlist, and budget gate selftest.
pub fn selftest_json() -> (bool, String) {
    let report = run_selftest();
    (report.passed, report.to_json())
}
