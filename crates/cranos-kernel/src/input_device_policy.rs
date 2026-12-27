//! Kernel input device policy state and HTTP handlers for `GET /input/policy/status`
//! and `POST /input/policy/selftest`.

use alloc::string::String;
use core::sync::atomic::{AtomicBool, Ordering};
use cranos_runtime::input_device_policy::{InputPolicyConfig, InputPolicyEngine, run_selftest};

use crate::sync::SpinMutex;
use crate::{boot_slots, fat32, kprintln};

const ESP_INPUT_POLICY_PATH: &str = "/esp/CRNINP01.DAT";
const MAX_POLICY_BYTES: usize = 2048;

struct InputDevicePolicyState {
    restored: bool,
    engine: InputPolicyEngine,
}

impl InputDevicePolicyState {
    const fn new() -> Self {
        Self {
            restored: false,
            engine: InputPolicyEngine::new(),
        }
    }
}

static STATE: SpinMutex<InputDevicePolicyState> = SpinMutex::new(InputDevicePolicyState::new());
static RESTORED: AtomicBool = AtomicBool::new(false);

fn ensure_initialized() {
    if RESTORED.load(Ordering::Acquire) {
        return;
    }

    let raw_bytes = if boot_slots::mounted() {
        fat32::read_complete(ESP_INPUT_POLICY_PATH, MAX_POLICY_BYTES).ok()
    } else {
        None
    };

    let mut decode_err = None;
    let mut build_err = None;
    {
        let mut st = STATE.lock();
        if !st.restored {
            if let Some(bytes) = raw_bytes {
                let (cfg, err) = InputPolicyConfig::decode_or_default(&bytes);
                decode_err = err;
                match InputPolicyEngine::from_config(&cfg) {
                    Ok(engine) => st.engine = engine,
                    Err(err) => {
                        build_err = Some(err);
                        st.engine = InputPolicyEngine::new();
                    }
                }
            }
            st.restored = true;
            RESTORED.store(true, Ordering::Release);
        }
    }

    if let Some(err) = decode_err {
        kprintln!(
            "[input_policy] Ignoring corrupt {} ({}); using safe default InputPolicyConfig",
            ESP_INPUT_POLICY_PATH,
            err
        );
    }
    if let Some(err) = build_err {
        kprintln!(
            "[input_policy] Failed applying {} ({}); using default InputPolicyEngine",
            ESP_INPUT_POLICY_PATH,
            err
        );
    }
}

/// Returns the serialized live status JSON for `GET /input/policy/status`.
pub fn status_json() -> String {
    ensure_initialized();
    let st = STATE.lock();
    st.engine.status_json()
}

/// Executes the built-in input policy selftest for `POST /input/policy/selftest`.
pub fn selftest_json() -> (bool, String) {
    run_selftest()
}
