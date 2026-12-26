//! Kernel ACPI S3 device-policy manager and HTTP handlers for `GET /power/sleep/policy`,
//! `POST /power/sleep/policy`, and `POST /power/sleep/selftest`.

use alloc::string::{String, ToString};
use cranos_runtime::compose_shell_files_hotpath::{
    S3PolicyJsonScratch, write_prefixed_str_into, write_quoted_field_error_into,
    write_s3_policy_json_into,
};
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
    json_scratch: S3PolicyJsonScratch,
}

impl S3DevicePolicyState {
    const fn new() -> Self {
        Self {
            restored: false,
            dag: None,
            wake_policy: WakePolicy::safe_default(),
            history: S3HistoryRing::new(),
            json_scratch: S3PolicyJsonScratch::new(),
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
    scratch: &mut S3PolicyJsonScratch,
) -> String {
    let mut out = String::with_capacity(2048);
    write_s3_policy_json_into(
        target,
        dag,
        wake_policy,
        history,
        persist_status,
        scratch,
        &mut out,
    );
    out
}

/// Returns the live S3 device DAG, wake-source allowlist, `< 1 s` resume budgets, and history ring JSON.
pub fn policy_json(target_override: Option<&str>) -> Result<String, String> {
    let target = match target_override {
        Some(raw) if !raw.trim().is_empty() => S3TargetProfile::parse(raw).map_err(String::from)?,
        _ => default_target_profile(),
    };
    ensure_initialized();
    let mut st = STATE.lock();
    let S3DevicePolicyState {
        dag,
        wake_policy,
        history,
        json_scratch,
        ..
    } = &mut *st;
    let dag = dag.as_ref().expect("DAG initialized");
    Ok(render_policy_json(
        target,
        dag,
        *wake_policy,
        history,
        None,
        json_scratch,
    ))
}

fn quoted_field_err(prefix: &str, field: &str, suffix: &str) -> String {
    let mut out = String::new();
    write_quoted_field_error_into(prefix, field, suffix, &mut out);
    out
}

fn apply_source_list(
    policy: &mut WakePolicy,
    val: &Value,
    field_name: &str,
    enable: bool,
) -> Result<(), String> {
    let arr = val.as_array().ok_or_else(|| {
        quoted_field_err("'", field_name, "' must be an array of wake source names")
    })?;
    for item in arr {
        let name = item
            .as_str()
            .ok_or_else(|| quoted_field_err("entries in '", field_name, "' must be strings"))?;
        let src = WakeSource::parse(name)
            .map_err(|_| quoted_field_err("unknown wake source '", name, "'"))?;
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
    let root: Value = serde_json::from_str(trimmed).map_err(|e| {
        let mut msg = String::new();
        write_prefixed_str_into("invalid JSON request: ", &e.to_string(), &mut msg);
        msg
    })?;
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
    let mut explicit_sources: [Option<bool>; 8] = [None; 8];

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
                    .map_err(|_| quoted_field_err("unknown S3 wake policy field '", other, "'"))?;
                let flag = val
                    .as_bool()
                    .ok_or_else(|| quoted_field_err("'", other, "' must be a boolean"))?;
                explicit_sources[src as usize] = Some(flag);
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
        for (idx, flag) in explicit_sources.into_iter().enumerate() {
            if let Some(flag) = flag {
                next.set_enabled(WakeSource::ALL[idx], flag);
            }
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

    let mut st = STATE.lock();
    let S3DevicePolicyState {
        dag,
        wake_policy,
        history,
        json_scratch,
        ..
    } = &mut *st;
    let dag = dag.as_ref().expect("DAG initialized");
    Ok(render_policy_json(
        target,
        dag,
        *wake_policy,
        history,
        persist_status.as_ref().map(|(ok, s)| (*ok, s.as_str())),
        json_scratch,
    ))
}

/// Runs the in-kernel S3 device policy, rollback, wake-allowlist, and budget gate selftest.
pub fn selftest_json() -> (bool, String) {
    let report = run_selftest();
    let mut out = String::with_capacity(1024);
    report.write_json_into(&mut out);
    (report.passed, out)
}
