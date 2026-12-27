//! Kernel time synchronization policy state and HTTP handlers for `GET /time/sync/policy`
//! and `POST /time/sync/selftest`.

use alloc::string::String;
use core::sync::atomic::{AtomicBool, Ordering};
use cranos_runtime::time_sync_policy::{
    GuestClockMode, RtcHoldover, TimeSyncArbiter, TimeSyncConfig, TimeSyncPolicy, run_selftest,
    status_json,
};

use crate::sync::SpinMutex;
use crate::{boot_slots, fat32, kprintln, local_time};

const ESP_TIME_SYNC_PATH: &str = "/esp/CRNTIM01.DAT";
const MAX_CONFIG_BYTES: usize = 256;

struct TimeSyncKernelState {
    restored: bool,
    arbiter: TimeSyncArbiter,
    holdover: RtcHoldover,
    default_guest_mode: GuestClockMode,
}

impl TimeSyncKernelState {
    const fn new() -> Self {
        Self {
            restored: false,
            arbiter: TimeSyncArbiter::new(TimeSyncPolicy {
                build_time_floor_sec: local_time::BUILT,
                max_sane_unix_sec: 4_102_444_800,
                slew_threshold_ms: 500,
                large_step_threshold_ms: 60_000,
                max_rtt_ms: 2_000,
                max_sample_age_ms: 600_000,
                min_quorum_for_large_step: 2,
                allow_backward_step_on_quorum: false,
                allow_single_peer_override: false,
                airgap_block_ntp: false,
            }),
            holdover: RtcHoldover::new(0),
            default_guest_mode: GuestClockMode::FollowHostSmoothSlew {
                max_catchup_rate_ppm: 50_000,
                max_single_step_ms: 250,
            },
        }
    }
}

static STATE: SpinMutex<TimeSyncKernelState> = SpinMutex::new(TimeSyncKernelState::new());
static INITIALIZED: AtomicBool = AtomicBool::new(false);

fn ensure_initialized() {
    if INITIALIZED.load(Ordering::Acquire) {
        return;
    }

    let raw_bytes = if boot_slots::mounted() {
        fat32::read_complete(ESP_TIME_SYNC_PATH, MAX_CONFIG_BYTES).ok()
    } else {
        None
    };

    let mut decode_err = None;
    {
        let mut st = STATE.lock();
        if !st.restored {
            if let Some(bytes) = raw_bytes {
                let (mut cfg, err) = TimeSyncConfig::decode_or_default(&bytes);
                decode_err = err;
                // Never allow a persisted config to weaken the compiled kernel build floor.
                if cfg.policy.build_time_floor_sec < local_time::BUILT {
                    cfg.policy.build_time_floor_sec = local_time::BUILT;
                }
                st.arbiter.set_policy(cfg.policy);
                st.holdover = RtcHoldover::new(cfg.rtc_drift_ppm);
                st.default_guest_mode = cfg.default_guest_mode;
            }
            st.restored = true;
            INITIALIZED.store(true, Ordering::Release);
        }
    }

    if let Some(err) = decode_err {
        kprintln!(
            "[time_sync_policy] Ignoring corrupt {} ({}); using safe default TimeSyncConfig",
            ESP_TIME_SYNC_PATH,
            err
        );
    }
}

/// Returns serialized anti-rollback, SNTP quorum, RTC drift, and guest clock policy JSON for
/// `GET /time/sync/policy`.
pub fn policy_json() -> String {
    ensure_initialized();
    let st = STATE.lock();
    status_json(&st.arbiter, &st.holdover, st.default_guest_mode)
}

/// Executes the built-in time synchronization selftest for `POST /time/sync/selftest`.
pub fn selftest_json() -> (bool, String) {
    run_selftest()
}
