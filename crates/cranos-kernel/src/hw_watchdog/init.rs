use core::sync::atomic::Ordering;

use cranos_boot_info::watchdog::WatchdogPolicy;

use super::backend::{HardwareWatchdog, discover_device};
use super::state::{HW_ARMED, STATE};
use crate::kprintln;

pub fn init(explicit_secs: u32, trial_secs: u32, trial_active: bool) {
    let policy = WatchdogPolicy::new(explicit_secs, trial_secs, trial_active);
    let effective_secs = policy.effective_secs();
    {
        let mut st = STATE.lock();
        st.policy = policy;
    }

    let Some(mut dev) = discover_device() else {
        return;
    };

    let probe = match dev.probe() {
        Ok(p) => p,
        Err(err) => {
            kprintln!("[watchdog] Hardware {} probe failed: {:?}", dev.kind(), err);
            return;
        }
    };

    let fired_prev = probe.fired_prev;
    let (armed, hw_timeout_secs) = if effective_secs > 0 {
        if probe.armed && probe.reboot_enabled {
            // Already armed by cranos-boot: pet once and clear the sticky previous-reset latch.
            dev.pet(true);
            let actual = match &dev {
                HardwareWatchdog::I6300Esb(_) => effective_secs,
                HardwareWatchdog::AcpiWdat(table) => table.countdown_for_secs(effective_secs).1,
            };
            (true, actual)
        } else {
            match dev.arm(effective_secs) {
                Ok(actual) => {
                    dev.pet(true);
                    (true, actual)
                }
                Err(err) => {
                    kprintln!(
                        "[watchdog] Hardware {} arm ({}s) failed: {:?}",
                        dev.kind(),
                        effective_secs,
                        err
                    );
                    (false, 0)
                }
            }
        }
    } else {
        if fired_prev {
            dev.clear_fired_flag();
        }
        if probe.armed {
            // No watchdog timeout requested on this boot: disarm if unlocked; if firmware locked it
            // nowayout, keep tracking armed=true so the main loop feeds it instead of rebooting.
            match dev.disarm() {
                Ok(()) => (false, 0),
                Err(_) => {
                    dev.pet(false);
                    (true, 0)
                }
            }
        } else {
            (false, 0)
        }
    };

    let kind = dev.kind();
    let trial_display = if policy.trial_active {
        policy.trial_secs
    } else {
        0
    };
    match &dev {
        HardwareWatchdog::I6300Esb(esb) => {
            kprintln!(
                "[watchdog] Hardware {} @ {:02x}:{:02x}.{} BAR0={:#x} armed={} timeout={}s (explicit={}s trial={}s) fired_prev={}",
                kind,
                esb.bus,
                esb.dev,
                esb.func,
                esb.mmio_base,
                armed,
                hw_timeout_secs,
                policy.explicit_secs,
                trial_display,
                fired_prev
            );
        }
        HardwareWatchdog::AcpiWdat(table) => {
            kprintln!(
                "[watchdog] Hardware {} period={}ms range={}..={} entries={} stopped_in_sleep={} armed={} timeout={}s (explicit={}s trial={}s) fired_prev={}",
                kind,
                table.timer_period_ms,
                table.min_count,
                table.max_count,
                table.entries().len(),
                table.stopped_in_sleep(),
                armed,
                hw_timeout_secs,
                policy.explicit_secs,
                trial_display,
                fired_prev
            );
        }
    }

    let mut st = STATE.lock();
    st.dev = Some(dev);
    st.armed = armed;
    HW_ARMED.store(armed, Ordering::Release);
    st.fired_prev = fired_prev;
    st.hw_timeout_secs = hw_timeout_secs;
    st.pets = 0;
}
