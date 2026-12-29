use core::sync::atomic::Ordering;

use cranos_boot_info::watchdog::PromotionWatchdogAction;
use cranos_runtime::kernel_wregs_gsp_nvbg_vrb_hotpath::should_rearm_watchdog_after_s3;

use super::state::{HW_ARMED, STATE};
use crate::{kprintln, net};

/// Pauses an unlocked hardware watchdog before entering ACPI S3 sleep so it does not trigger a
/// spurious reset while the CPU is suspended.
pub fn suspend_for_s3() {
    let mut st = STATE.lock();
    st.suspended_armed = st.armed;
    if st.armed
        && let Some(ref mut dev) = st.dev
    {
        if dev.disarm().is_ok() {
            st.armed = false;
            HW_ARMED.store(false, Ordering::Release);
        } else {
            dev.pet(false);
        }
    }
}

/// Re-arms and pets the hardware watchdog after ACPI S3 resume if it was armed before sleep.
pub fn resume_after_s3() {
    let mut st = STATE.lock();
    let secs = st.policy.effective_secs();
    let should_arm = should_rearm_watchdog_after_s3(st.suspended_armed, st.armed, secs);
    st.suspended_armed = false;
    if should_arm && let Some(ref mut dev) = st.dev {
        let actual = dev.arm(secs).unwrap_or(secs);
        dev.pet(true);
        st.armed = true;
        HW_ARMED.store(true, Ordering::Release);
        st.hw_timeout_secs = actual;
    }
}

/// Arms, pets, or disarms the hardware watchdog immediately before jumping into a warm-handed-off
/// kernel so a trial boot receives the same safety deadline as a cold `cranos-boot` handoff.
pub fn prepare_for_warm_handoff(effective_secs: u32) {
    let mut st = STATE.lock();
    let armed = st.armed;
    let Some(ref mut dev) = st.dev else {
        return;
    };
    if effective_secs > 0 {
        match dev.arm(effective_secs) {
            Ok(actual) => {
                dev.pet(false);
                st.armed = true;
                HW_ARMED.store(true, Ordering::Release);
                st.hw_timeout_secs = actual;
            }
            Err(_) if armed => {
                dev.pet(false);
            }
            Err(_) => {}
        }
    } else if armed {
        if dev.disarm().is_ok() {
            st.armed = false;
            HW_ARMED.store(false, Ordering::Release);
            st.hw_timeout_secs = 0;
        } else {
            dev.pet(false);
        }
    }
}

/// Ends only the Slot B trial deadline after promotion, preserving any explicit ESP watchdog.
pub fn on_trial_promoted() {
    let mut st = STATE.lock();
    let action = st.policy.on_trial_promoted();
    match action {
        PromotionWatchdogAction::Disarm => {
            if st.armed
                && let Some(ref mut dev) = st.dev
            {
                let kind = dev.kind();
                match dev.disarm() {
                    Ok(()) => {
                        st.armed = false;
                        HW_ARMED.store(false, Ordering::Release);
                        st.hw_timeout_secs = 0;
                        drop(st);
                        net::set_watchdog_left_s(0);
                        kprintln!(
                            "[watchdog] Trial promoted: hardware {} and trial timer disarmed",
                            kind
                        );
                        return;
                    }
                    Err(err) => {
                        drop(st);
                        net::set_watchdog_left_s(0);
                        kprintln!(
                            "[watchdog] Trial promoted: hardware {} disarm failed ({:?}); keeping fed",
                            kind,
                            err
                        );
                        return;
                    }
                }
            }
            drop(st);
            net::set_watchdog_left_s(0);
            kprintln!("[watchdog] Trial promoted: trial timer disarmed");
        }
        PromotionWatchdogAction::RearmExplicit(explicit_secs) => {
            if let Some(ref mut dev) = st.dev {
                let kind = dev.kind();
                match dev.arm(explicit_secs) {
                    Ok(actual) => {
                        st.armed = true;
                        HW_ARMED.store(true, Ordering::Release);
                        st.hw_timeout_secs = actual;
                        drop(st);
                        net::set_watchdog_left_s(explicit_secs);
                        kprintln!(
                            "[watchdog] Trial promoted: preserved explicit {}s unattended watchdog (hardware {} re-armed)",
                            explicit_secs,
                            kind
                        );
                        return;
                    }
                    Err(err) => {
                        drop(st);
                        net::set_watchdog_left_s(explicit_secs);
                        kprintln!(
                            "[watchdog] Trial promoted: explicit {}s watchdog active ({} re-arm failed: {:?})",
                            explicit_secs,
                            kind,
                            err
                        );
                        return;
                    }
                }
            }
            drop(st);
            net::set_watchdog_left_s(explicit_secs);
            kprintln!(
                "[watchdog] Trial promoted: preserved explicit {}s unattended watchdog",
                explicit_secs
            );
        }
        PromotionWatchdogAction::KeepArmed(explicit_secs) => {
            if st.armed
                && let Some(ref mut dev) = st.dev
            {
                dev.pet(false);
                st.pets = st.pets.saturating_add(1);
                st.hw_timeout_secs = explicit_secs;
            }
            drop(st);
            net::set_watchdog_left_s(explicit_secs);
            kprintln!(
                "[watchdog] Trial promoted: explicit {}s unattended watchdog remains armed",
                explicit_secs
            );
        }
    }
}
