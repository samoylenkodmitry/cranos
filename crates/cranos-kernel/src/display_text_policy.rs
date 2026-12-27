//! Kernel display text & accessibility policy state and HTTP handlers for
//! `GET /desktop/text/policy` and `POST /desktop/text/selftest`.

use alloc::string::String;
use core::sync::atomic::{AtomicBool, Ordering};
use cranos_runtime::display_text_policy::{
    DisplayTextPolicyConfig, DisplayTextPolicyEngine, run_selftest,
};

use crate::sync::SpinMutex;
use crate::{boot_slots, fat32, kprintln};

const ESP_TEXT_POLICY_PATH: &str = "/esp/CRNTXT01.DAT";
const MAX_POLICY_BYTES: usize = 2048;

struct DisplayTextKernelState {
    restored: bool,
    engine: DisplayTextPolicyEngine,
}

impl DisplayTextKernelState {
    const fn new() -> Self {
        Self {
            restored: false,
            engine: DisplayTextPolicyEngine::new(),
        }
    }
}

static STATE: SpinMutex<DisplayTextKernelState> = SpinMutex::new(DisplayTextKernelState::new());
static RESTORED: AtomicBool = AtomicBool::new(false);

fn ensure_initialized() {
    if RESTORED.load(Ordering::Acquire) {
        return;
    }

    let raw_bytes = if boot_slots::mounted() {
        fat32::read_complete(ESP_TEXT_POLICY_PATH, MAX_POLICY_BYTES).ok()
    } else {
        None
    };

    let mut decode_err = None;
    let mut apply_err = None;
    {
        let mut st = STATE.lock();
        if !st.restored {
            if let Some(bytes) = raw_bytes {
                let (cfg, err) = DisplayTextPolicyConfig::decode_or_default(&bytes);
                decode_err = err;
                match DisplayTextPolicyEngine::from_config(&cfg) {
                    Ok(engine) => st.engine = engine,
                    Err(err) => {
                        apply_err = Some(err);
                        st.engine = DisplayTextPolicyEngine::new();
                    }
                }
            }
            st.restored = true;
            RESTORED.store(true, Ordering::Release);
        }
    }

    if let Some(err) = decode_err {
        kprintln!(
            "[text_policy] Ignoring corrupt {} ({}); using safe default DisplayTextPolicyConfig",
            ESP_TEXT_POLICY_PATH,
            err
        );
    }
    if let Some(err) = apply_err {
        kprintln!(
            "[text_policy] Failed applying {} ({}); using default DisplayTextPolicyEngine",
            ESP_TEXT_POLICY_PATH,
            err
        );
    }
}

/// Returns live font-fallback, mixed-DPI subpixel, and accessibility state JSON for
/// `GET /desktop/text/policy`.
pub fn policy_json() -> String {
    ensure_initialized();
    let st = STATE.lock();
    st.engine.status_json()
}

/// Runs the in-kernel display text & accessibility selftest for `POST /desktop/text/selftest`.
pub fn selftest_json() -> (bool, String) {
    run_selftest()
}
