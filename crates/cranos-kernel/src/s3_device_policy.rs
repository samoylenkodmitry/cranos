//! Kernel ACPI S3 device-policy manager and HTTP handlers for `GET /power/sleep/policy`,
//! `POST /power/sleep/policy`, and `POST /power/sleep/selftest`.

use alloc::string::String;
use core::sync::atomic::{AtomicBool, Ordering};
use cranos_runtime::compose_shell_files_hotpath::{S3PolicyJsonScratch, write_s3_policy_json_into};
use cranos_runtime::kernel_iommu_s3_handoff_hotpath::parse_s3_update_json;
use cranos_runtime::s3_device_policy::{
    S3HistoryRing, S3TargetProfile, SuspendDag, WakePolicy, run_selftest,
};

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
static RESTORED: AtomicBool = AtomicBool::new(false);

/// Selects the default S3 resume target profile (`QemuKvmTarget` on hypervisors, else `BareMetalTarget`).
pub fn default_target_profile() -> S3TargetProfile {
    if power::snapshot().is_hypervisor {
        S3TargetProfile::QemuKvmTarget
    } else {
        S3TargetProfile::BareMetalTarget
    }
}

fn ensure_initialized() {
    if RESTORED.load(Ordering::Acquire) {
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
            RESTORED.store(true, Ordering::Release);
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
    let mut out = String::with_capacity(4096);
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

enum PersistNote {
    Owned(String),
    Static(&'static str),
}

impl PersistNote {
    fn as_str(&self) -> &str {
        match self {
            Self::Owned(s) => s.as_str(),
            Self::Static(s) => s,
        }
    }
}

/// Validates and applies a JSON update to the S3 `WakePolicy` allowlist (with optional ESP persistence).
pub fn update_policy_json(body: &str, target_override: Option<&str>) -> Result<String, String> {
    let override_target = match target_override {
        Some(raw) if !raw.trim().is_empty() => {
            Some(S3TargetProfile::parse(raw).map_err(String::from)?)
        }
        _ => None,
    };
    let spec = parse_s3_update_json(body, target_override)?;
    let target = override_target
        .or(spec.target)
        .unwrap_or_else(default_target_profile);

    ensure_initialized();
    let encoded_policy = {
        let mut st = STATE.lock();
        let next = spec.apply(st.wake_policy);
        st.wake_policy = next;
        spec.persist.then(|| next.encode())
    };

    let persist_status = encoded_policy.map(|bytes| {
        if boot_slots::mounted() {
            match fat32::write_file_safe(ESP_WAKE_POLICY_PATH, &bytes) {
                Ok(note) => (true, PersistNote::Owned(note)),
                Err(err) => (false, PersistNote::Static(err)),
            }
        } else {
            (false, PersistNote::Static("ESP volume not mounted"))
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
