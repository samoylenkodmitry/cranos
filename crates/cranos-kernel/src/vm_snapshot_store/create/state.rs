use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::kernel_policy_endpoints_hotpath::write_snapshot_unmounted_status_json_into;
use cranos_runtime::snapshot_store_init::{
    CreateActivity, STORE_VOL, StoreInitPhase, validate_existing_store,
};

use crate::sync::SpinMutex;

static PHASE: SpinMutex<StoreInitPhase> = SpinMutex::new(StoreInitPhase::Idle);
static ACTIVITY: SpinMutex<CreateActivity> = SpinMutex::new(CreateActivity::IdleOrEnding);
static ATTEMPTED: AtomicBool = AtomicBool::new(false);
static ATTEMPTED_GEN: AtomicU64 = AtomicU64::new(0);
static NOTIFIED: AtomicBool = AtomicBool::new(false);
static UI_CHANGED: AtomicBool = AtomicBool::new(false);
static LAST_UI_MIB: AtomicU64 = AtomicU64::new(u64::MAX);

pub(in super::super) fn reset() {
    super::driver::abandon();
    *PHASE.lock() = StoreInitPhase::Idle;
    *ACTIVITY.lock() = CreateActivity::IdleOrEnding;
    ATTEMPTED.store(false, Ordering::Release);
    ATTEMPTED_GEN.store(0, Ordering::Release);
    NOTIFIED.store(false, Ordering::Release);
    UI_CHANGED.store(true, Ordering::Release);
    LAST_UI_MIB.store(u64::MAX, Ordering::Release);
    super::super::grow::reset();
}

/// Returns true once whenever visible creation state or progress changed for Diagnostics/Storage.
pub fn take_ui_changed() -> bool {
    UI_CHANGED.swap(false, Ordering::AcqRel)
}

pub(super) fn set_phase(next: StoreInitPhase) {
    let should_notify = {
        let mut cur = PHASE.lock();
        let notify = match (&*cur, &next) {
            (
                StoreInitPhase::Creating {
                    paused: prev_paused,
                    ..
                },
                StoreInitPhase::Creating {
                    done_bytes,
                    total_bytes,
                    paused,
                },
            ) => {
                let mib = done_bytes >> 20;
                let prev_mib = LAST_UI_MIB.load(Ordering::Acquire);
                let step_hit = prev_mib == u64::MAX
                    || mib.saturating_sub(prev_mib) >= 16
                    || *done_bytes >= *total_bytes;
                if step_hit || prev_paused != paused {
                    LAST_UI_MIB.store(mib, Ordering::Release);
                    true
                } else {
                    false
                }
            }
            (a, b) => {
                if let StoreInitPhase::Creating { done_bytes, .. } = b {
                    LAST_UI_MIB.store(done_bytes >> 20, Ordering::Release);
                } else {
                    LAST_UI_MIB.store(u64::MAX, Ordering::Release);
                }
                a != b
            }
        };
        *cur = next;
        notify
    };
    if should_notify {
        UI_CHANGED.store(true, Ordering::Release);
    }
}

pub(super) fn set_activity(activity: CreateActivity) {
    *ACTIVITY.lock() = activity;
}

pub(super) fn set_attempted_gen(generation: u64) {
    ATTEMPTED_GEN.store(generation, Ordering::Release);
}

pub(super) fn claim_attempt(current_gen: u64) -> bool {
    if ATTEMPTED.load(Ordering::Acquire) {
        let prev_gen = ATTEMPTED_GEN.load(Ordering::Acquire);
        if current_gen == 0 || current_gen == prev_gen {
            return false;
        }
        // A newer storage-service session mounted `vol0`; allow one fresh attempt.
        ATTEMPTED.store(false, Ordering::Release);
    }
    ATTEMPTED.store(true, Ordering::Release);
    ATTEMPTED_GEN.store(current_gen, Ordering::Release);
    true
}

/// Returns the current lifecycle phase of `/cranos/snapshots.img` initialization.
#[allow(dead_code)] // Read by kernel Settings UI; host tests read status_json.
pub fn phase() -> StoreInitPhase {
    PHASE.lock().clone()
}

pub(in super::super) fn progress_mib() -> Option<(u64, u64)> {
    match &*PHASE.lock() {
        StoreInitPhase::Creating {
            done_bytes,
            total_bytes,
            ..
        } => Some((done_bytes >> 20, total_bytes >> 20)),
        _ => None,
    }
}

pub(in super::super) fn unavailable_reason() -> Option<String> {
    match &*PHASE.lock() {
        StoreInitPhase::Unavailable { message } => Some(message.clone()),
        _ => None,
    }
}

pub(in super::super) fn note_ready(capacity_bytes: u64) {
    set_phase(StoreInitPhase::Ready { capacity_bytes });
    *ACTIVITY.lock() = CreateActivity::IdleOrEnding;
    ATTEMPTED.store(false, Ordering::Release);
    NOTIFIED.store(false, Ordering::Release);
}

pub(in super::super) fn note_too_small(size_bytes: u64) {
    if let Err(err) = validate_existing_store(false, false, size_bytes) {
        note_unavailable(err.user_message(), true);
    }
}

pub(in super::super) fn note_unavailable(message: String, notify_user: bool) {
    let changed = match &*PHASE.lock() {
        StoreInitPhase::Unavailable { message: prev } => prev != &message,
        _ => true,
    };
    if changed {
        crate::kprintln!("[vm-snapshot-store] {message}");
    }
    let post_toast = notify_user && (changed || !NOTIFIED.swap(true, Ordering::AcqRel));
    let toast_msg = post_toast.then(|| message.clone());
    set_phase(StoreInitPhase::Unavailable { message });
    *ACTIVITY.lock() = CreateActivity::IdleOrEnding;
    ATTEMPTED.store(true, Ordering::Release);
    if let Some((generation, _)) = crate::storage_bridge::active_service_vol(STORE_VOL) {
        ATTEMPTED_GEN.store(generation, Ordering::Release);
    }
    if let Some(toast) = toast_msg {
        NOTIFIED.store(true, Ordering::Release);
        crate::zygote_bridge::set_notice(toast);
    }
}

pub(in super::super) fn unmounted_status_json() -> String {
    let activity_snap = *ACTIVITY.lock();
    let phase = PHASE.lock();
    let activity = if matches!(&*phase, StoreInitPhase::Creating { .. }) {
        activity_snap
    } else {
        CreateActivity::IdleOrEnding
    };
    let mut out = String::with_capacity(128);
    write_snapshot_unmounted_status_json_into(&mut out, &phase, activity);
    out
}
