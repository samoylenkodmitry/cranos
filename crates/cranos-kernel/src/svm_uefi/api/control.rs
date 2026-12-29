use super::super::boot::boot_uefi_vm_http;
use super::super::stored;
use super::super::windows_base;
use super::config::{Role, UefiVmLaunchConfig};
use super::consts::{
    NEXT_TEMP_DISK_OVERLAY_ID, TEMP_DISK_TRACKER, UEFI_ACPI_POWER_BUTTON_READY,
    UEFI_ACTIVE_BACKING, UEFI_AGENT_MODE, UEFI_GIVES_MEMORY, UEFI_GRACEFUL_SHUTDOWN_REQ,
    UEFI_HOST_WAKES, UEFI_IN_POOL, UEFI_NOBODY_WAITS, UEFI_PENDING_TOAST_ERR, UEFI_ROLE,
    UEFI_RUNNING, UEFI_STOP_REQ, UEFI_STORE_REQ, UEFI_WAKES,
};
use super::status_state::UEFI_STATUS;
use crate::kprintln;
use crate::own_core;
use crate::svm::require_svm_caps;
use crate::svm_smp;
use crate::sync::SpinMutex;
use alloc::boxed::Box;
use alloc::string::String;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::Ordering;
use core::task::{Context, Poll, Waker};
use cranos_runtime::surface::Binding;
use cranos_runtime::vcpu_sched::UEFI_SLOT;
use cranos_runtime::win_lifecycle::{
    TempDiskContainer, TempDiskOverlayId, TempDiskUsage, TempDiskWarning,
    classify_uefi_disk_spec_with_mode,
};

static UEFI_BG_TASK: SpinMutex<Option<Pin<Box<dyn Future<Output = ()> + Send>>>> =
    SpinMutex::new(None);

/// Ends a preparation of Windows that nobody waits for. Returns false when none runs. CranOS prepares it
/// again later.
pub fn gives_memory() -> bool {
    let runs = UEFI_NOBODY_WAITS.load(Ordering::Acquire)
        && crate::win_agent_host::pending_launches().is_empty();
    if runs {
        UEFI_GIVES_MEMORY.store(true, Ordering::Release);
        wake();
    }
    runs
}

/// Monotonic revision bumped whenever the temporary disk banner, Apps usage readout, or fatal
/// notice changes.
pub fn temp_disk_revision() -> u64 {
    TEMP_DISK_TRACKER.lock().revision()
}

/// Returns the active non-modal temporary disk warning banner, if any.
pub fn active_temp_disk_warning() -> Option<TempDiskWarning> {
    TEMP_DISK_TRACKER.lock().active_warning()
}

/// Returns the live temporary disk container identity and usage for the persistent Apps readout.
pub fn active_temp_disk_usage() -> Option<(TempDiskContainer, TempDiskUsage)> {
    TEMP_DISK_TRACKER.lock().active_usage()
}

/// Dismisses the active temporary disk warning for `overlay_id` until a fresh overlay opens.
pub fn dismiss_temp_disk_warning(overlay_id: TempDiskOverlayId) -> bool {
    TEMP_DISK_TRACKER.lock().dismiss(overlay_id)
}

/// Returns and clears any pending host-authored fatal temporary-disk / low-memory stop notice.
pub fn take_temp_disk_fatal_notice() -> Option<String> {
    TEMP_DISK_TRACKER.lock().take_fatal_notice()
}

/// Returns and clears any unacknowledged background UEFI/Windows VM error so the desktop UI
/// surfaces it cleanly as a toast instead of failing silently.
pub fn take_error_toast() -> Option<String> {
    UEFI_PENDING_TOAST_ERR.lock().take()
}

/// Returns the most recent UEFI/Windows VM error message, if any.
pub fn last_error() -> String {
    UEFI_STATUS.lock().last_error.clone()
}

/// The stored Windows goes to the disk again when the disk does not have it any more.
pub fn save_stored_again() {
    stored::disk::save_again();
}

/// Returns `true` while a UEFI / Windows 11 guest VM is actively executing.
pub fn is_running() -> bool {
    UEFI_RUNNING.load(Ordering::Acquire) || UEFI_BG_TASK.lock().is_some()
}

/// The desktop core runs the guest, so it must not sleep.
pub fn is_on_desktop_core() -> bool {
    is_running() && UEFI_IN_POOL.load(Ordering::Acquire) == 0
}

/// CranOS starts a Windows for its copy. It shows nothing and takes no program.
pub fn is_preparing() -> bool {
    is_running() && *UEFI_ROLE.lock() == Role::Preparation
}

/// Returns `true` while the running (or spawning) UEFI / Windows 11 VM has the VM-private
/// multi-window agent endpoint enabled.
pub fn is_agent_mode_enabled() -> bool {
    is_running() && UEFI_AGENT_MODE.load(Ordering::Acquire)
}

/// Spawns a UEFI / Windows 11 guest VM into the background desktop loop so the CranOS compositor
/// presents its Bochs VBE GOP window (and any v2 Windows agent app windows) live at 60 Hz while
/// staying responsive to HTTP and input.
pub fn spawn_background(cfg: UefiVmLaunchConfig) -> Result<String, String> {
    let _caps = require_svm_caps()?;
    if is_running() {
        return Err(String::from(
            "A UEFI / Windows VM is already running (POST /vm/uefi/stop first).",
        ));
    }
    crate::session_end::may_start()?;
    let backing = cfg.backing_override.clone().unwrap_or_else(|| {
        classify_uefi_disk_spec_with_mode(cfg.disk_spec.as_deref(), cfg.agent_mode)
    });
    *UEFI_ACTIVE_BACKING.lock() = Some(backing);
    UEFI_AGENT_MODE.store(cfg.agent_mode, Ordering::Release);
    *UEFI_ROLE.lock() = cfg.role;
    let fut = Box::pin(async move {
        let min_overlay_id = TempDiskOverlayId(NEXT_TEMP_DISK_OVERLAY_ID.load(Ordering::Relaxed));
        let role = cfg.role;
        let result = boot_uefi_vm_http(cfg).await;
        // The desktop names the programs that wait for this guest.
        let speaks = !matches!(role, Role::Preparation | Role::Programs);
        windows_base::ended(role, result.as_ref().map(|_| ()).map_err(String::clone));
        if let Err(err) = result {
            *UEFI_ACTIVE_BACKING.lock() = None;
            UEFI_AGENT_MODE.store(false, Ordering::Release);
            let mut st = UEFI_STATUS.lock();
            st.running = false;
            st.last_error = err.clone();
            drop(st);
            if speaks && !TEMP_DISK_TRACKER.lock().had_fatal_since(min_overlay_id) {
                let mut toast = UEFI_PENDING_TOAST_ERR.lock();
                if toast.is_none() {
                    *toast = Some(cranos_runtime::user_message::windows_vm_failure(&err));
                }
            }
            kprintln!("[uefi] background VM error: {err}");
        }
    });
    cranos_runtime::guest_start::queue(&mut *UEFI_STATUS.lock(), &mut *UEFI_BG_TASK.lock(), fut);
    Ok(String::from(
        "{\"ok\":true,\"started\":true,\"background\":true,\"status\":\"/vm/uefi/status\"}\n",
    ))
}

/// Does the work of the desktop core for the guest. Without a pool it also runs the guest for a step of 4 ms.
pub fn poll() {
    own_core::serve_calls();
    let mut task = UEFI_BG_TASK.lock().take();
    if let Some(mut fut) = task.take() {
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        if matches!(fut.as_mut().poll(&mut cx), Poll::Pending) {
            *UEFI_BG_TASK.lock() = Some(fut);
        }
    }
}

/// An event for the guest waits. The guest finds it at its next look, so the event must be there before this
/// call. Outside of the pool the guest looks at each turn of the desktop.
pub fn wake() {
    if UEFI_IN_POOL.load(Ordering::Acquire) != 0 {
        UEFI_HOST_WAKES.fetch_add(1, Ordering::AcqRel);
        UEFI_WAKES[0].fetch_add(1, Ordering::AcqRel);
        svm_smp::wake_sleeper(UEFI_SLOT, 0);
    }
}

/// [`wake`] for an event of one guest.
pub fn wake_for(id: Binding) {
    if UEFI_IN_POOL.load(Ordering::Acquire) == id.instance {
        wake();
    }
}

/// Stores the running guest at its next halt, see [`stored`]. The guest ends there.
pub fn request_store() -> bool {
    let running = UEFI_RUNNING.load(Ordering::Acquire);
    UEFI_STORE_REQ.store(running, Ordering::Release);
    wake();
    running
}

/// Requests clean forced termination of any running UEFI / Windows 11 guest VM.
pub fn request_stop() -> bool {
    if UEFI_RUNNING.load(Ordering::Acquire) {
        UEFI_STOP_REQ.store(true, Ordering::Release);
        wake();
        true
    } else {
        false
    }
}

/// Returns true when the running UEFI / Windows guest has enabled ACPI power-button SCI.
pub fn accepts_graceful_shutdown() -> bool {
    UEFI_RUNNING.load(Ordering::Acquire) && UEFI_ACPI_POWER_BUTTON_READY.load(Ordering::Acquire)
}

/// Signals an ACPI power-button event (`PWRBTN_STS` + SCI IRQ 9) so Windows shuts down
/// gracefully without discarding unsaved buffers.
pub fn request_graceful_shutdown() -> bool {
    if UEFI_RUNNING.load(Ordering::Acquire) {
        UEFI_GRACEFUL_SHUTDOWN_REQ.store(true, Ordering::Release);
        wake();
        true
    } else {
        false
    }
}
