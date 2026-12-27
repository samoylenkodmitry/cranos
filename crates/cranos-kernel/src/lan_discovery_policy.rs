//! Kernel LAN discovery policy state and HTTP handlers for `GET /net/discovery/policy` and
//! `POST /net/discovery/selftest`.

use alloc::string::String;
use core::sync::atomic::{AtomicBool, Ordering};
use cranos_runtime::lan_discovery_policy::{
    DiscoveryPolicy, LanDiscoveryConfig, LanDiscoveryEngine, run_selftest,
};

use crate::sync::SpinMutex;
use crate::{boot_slots, fat32, kprintln};

const ESP_LAN_DISCOVERY_PATH: &str = "/esp/CRNLAN01.DAT";
const MAX_POLICY_BYTES: usize = 4096;

struct LanDiscoveryKernelState {
    restored: bool,
    engine: LanDiscoveryEngine,
}

impl LanDiscoveryKernelState {
    const fn new() -> Self {
        Self {
            restored: false,
            engine: LanDiscoveryEngine::new(DiscoveryPolicy {
                discovery_enabled: true,
                airgap_enabled: false,
                default_ttl_sec: 120,
                suppress_sensitive_on_lock_screen: true,
                allow_paired_vr_on_lock_screen: true,
                allow_untrusted_wifi_ingest: false,
                broadcast_services: cranos_runtime::lan_discovery_policy::ServiceMask::HOME_DEFAULT,
                usb_isolated_opt_in_services:
                    cranos_runtime::lan_discovery_policy::ServiceMask::EMPTY,
            }),
        }
    }
}

static STATE: SpinMutex<LanDiscoveryKernelState> = SpinMutex::new(LanDiscoveryKernelState::new());
static RESTORED: AtomicBool = AtomicBool::new(false);

fn ensure_initialized() {
    if RESTORED.load(Ordering::Acquire) {
        return;
    }

    let raw_bytes = if boot_slots::mounted() {
        fat32::read_complete(ESP_LAN_DISCOVERY_PATH, MAX_POLICY_BYTES).ok()
    } else {
        None
    };

    let mut decode_err = None;
    let mut apply_err = None;
    {
        let mut st = STATE.lock();
        if !st.restored {
            if let Some(bytes) = raw_bytes {
                let (cfg, err) = LanDiscoveryConfig::decode_or_default(&bytes);
                decode_err = err;
                match LanDiscoveryEngine::from_config(&cfg) {
                    Ok(engine) => st.engine = engine,
                    Err(err) => {
                        apply_err = Some(err);
                        st.engine = LanDiscoveryEngine::default();
                    }
                }
            }
            st.restored = true;
            RESTORED.store(true, Ordering::Release);
        }
    }

    if let Some(err) = decode_err {
        kprintln!(
            "[lan_discovery] Ignoring corrupt {} ({}); using safe default LanDiscoveryConfig",
            ESP_LAN_DISCOVERY_PATH,
            err
        );
    }
    if let Some(err) = apply_err {
        kprintln!(
            "[lan_discovery] Failed applying {} ({}); using default LanDiscoveryEngine",
            ESP_LAN_DISCOVERY_PATH,
            err
        );
    }
}

/// Returns live LAN discovery policy, pinned-peer count, and flood telemetry JSON for
/// `GET /net/discovery/policy`.
pub fn policy_json() -> String {
    ensure_initialized();
    let st = STATE.lock();
    st.engine.status_json()
}

/// Runs the built-in LAN discovery & MITM fingerprint-pinning selftest for
/// `POST /net/discovery/selftest`.
pub fn selftest_json() -> (bool, String) {
    run_selftest()
}
