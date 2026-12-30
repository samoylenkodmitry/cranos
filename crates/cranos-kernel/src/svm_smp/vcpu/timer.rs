use cranos_runtime::vlapic::VirtualLapic;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ApHostTimer {
    Periodic1ms,
    Oneshot {
        deadline_tsc: Option<u64>,
        horizon_ms: u32,
        expired_possible: bool,
    },
}

const HALTED_SLEEP_MS: u32 = 100;

#[derive(Clone, Copy)]
pub(in super::super) struct ApTimerFlags {
    pub(in super::super) need_1ms_poll: bool,
    pub(in super::super) halted: bool,
    pub(in super::super) pooled_preempt_cap: bool,
}

pub(in super::super) fn sync_ap_host_timer(
    vlapic: &VirtualLapic,
    now_tsc: u64,
    tsc_hz: u64,
    host_ticks_per_ms: u32,
    flags: ApTimerFlags,
    host_timer: &mut ApHostTimer,
) {
    let ApTimerFlags {
        need_1ms_poll,
        halted,
        pooled_preempt_cap,
    } = flags;
    let max_horizon_ms = if need_1ms_poll {
        1
    } else if halted {
        HALTED_SLEEP_MS
    } else if pooled_preempt_cap {
        2
    } else {
        4
    };
    let cap_ms = if need_1ms_poll {
        1
    } else if halted {
        HALTED_SLEEP_MS
    } else if pooled_preempt_cap {
        2
    } else {
        16
    };
    if let Some(deadline) = vlapic.next_timer_deadline()
        && let Some(rem) = vlapic.remaining_timer_cycles(now_tsc)
        && let Some(ticks) =
            cranos_runtime::vlapic::oneshot_host_lapic_ticks(rem, tsc_hz, host_ticks_per_ms, cap_ms)
    {
        let desired = ApHostTimer::Oneshot {
            deadline_tsc: Some(deadline),
            horizon_ms: cap_ms,
            expired_possible: false,
        };
        if *host_timer != desired {
            crate::smp::arm_ap_oneshot_timer_ticks(ticks);
            *host_timer = desired;
        }
        return;
    }
    if !need_1ms_poll && host_ticks_per_ms > 0 {
        let desired = ApHostTimer::Oneshot {
            deadline_tsc: None,
            horizon_ms: max_horizon_ms,
            expired_possible: false,
        };
        if *host_timer != desired {
            crate::smp::arm_ap_oneshot_timer_ticks(
                host_ticks_per_ms.saturating_mul(max_horizon_ms).max(1),
            );
            *host_timer = desired;
        }
        return;
    }
    if *host_timer != ApHostTimer::Periodic1ms {
        crate::smp::restore_ap_periodic_timer();
        *host_timer = ApHostTimer::Periodic1ms;
    }
}
