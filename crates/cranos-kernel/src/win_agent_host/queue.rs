use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_naga_net_input_pal_hotpath::derive_win_app_label;
use cranos_runtime::surface::Binding;
use cranos_runtime::win_lifecycle::{RunId, WindowsLaunchInbox};

use crate::live_window;
use crate::sync::SpinMutex;

#[derive(Default)]
pub(super) struct WinAgentCommandQueue {
    pub(super) active_binding: Option<Binding>,
    pub(super) recovery_desktop_active: bool,
    pub(super) recovery_desktop_req: Option<bool>,
    pub(super) recovery_ui_rev: u64,
    pub(super) launches: WindowsLaunchInbox,
    // The time of the first request in `launches`.
    pub(super) asked_ns: u64,
    // The running guest opens the programs of `launches`. Without such a guest they wait for the next one.
    pub(super) serves: bool,
    // The programs of the person that did not open, with the reason.
    pub(super) not_opened: Option<String>,
}

pub(super) static QUEUE: SpinMutex<WinAgentCommandQueue> = SpinMutex::new(WinAgentCommandQueue {
    active_binding: None,
    recovery_desktop_active: false,
    recovery_desktop_req: None,
    recovery_ui_rev: 0,
    launches: WindowsLaunchInbox::new(),
    asked_ns: 0,
    serves: false,
    not_opened: None,
});

/// Queues a per-application launch into the active Windows 11 VM's multi-window agent.
/// Rejects empty commands and refuses enqueueing into a desktop-only VM (`agent_mode == false`)
/// unless `allow_before_boot` is set by the atomic cold-start launcher.
pub fn enqueue_app_launch(
    label: String,
    exe_path: String,
    args: Vec<String>,
    working_dir: String,
    allow_before_boot: bool,
) -> Result<u64, String> {
    if exe_path.trim().is_empty() {
        return Err(String::from("exe_path must not be empty"));
    }
    if !allow_before_boot {
        if !crate::svm_uefi::is_running() {
            return Err(String::from("No Windows 11 VM is currently running."));
        }
        if !crate::svm_uefi::is_agent_mode_enabled() {
            return Err(String::from(
                "Active Windows 11 VM is desktop-only (multi-window agent mode is disabled).",
            ));
        }
    }
    let display_label = if label.trim().is_empty() {
        String::from(derive_win_app_label(&label, &exe_path))
    } else {
        label
    };
    let run_id = {
        let mut q = QUEUE.lock();
        if q.launches.pending().next().is_none() {
            q.asked_ns = crate::cpu::now_nanos();
        }
        q.launches
            .enqueue(display_label, exe_path, args, working_dir)
    };
    crate::smp::wake_bsp();
    crate::svm_uefi::wake();
    Ok(run_id.0)
}

pub fn pending_launch_revision() -> u64 {
    QUEUE.lock().launches.revision()
}

pub fn pending_launches() -> Vec<(RunId, String)> {
    let q = QUEUE.lock();
    let iter = q.launches.pending();
    let mut out = Vec::with_capacity(iter.size_hint().0);
    for (run, label) in iter {
        out.push((run, String::from(label)));
    }
    out
}

/// The time of the click on the first program that did not start yet.
pub fn asked_ns() -> Option<u64> {
    let q = QUEUE.lock();
    q.launches.pending().next().map(|_| q.asked_ns)
}

/// A person opened a program that did not start yet.
pub fn is_waited_for() -> bool {
    QUEUE.lock().launches.pending().next().is_some()
}

pub fn cancel_launch(run: RunId) -> bool {
    let cancelled = QUEUE.lock().launches.cancel(run);
    crate::svm_uefi::wake();
    cancelled
}

pub fn take_launch_failure_notice() -> Option<String> {
    let mut q = QUEUE.lock();
    q.not_opened
        .take()
        .or_else(|| q.launches.take_failure_notice())
}

/// No guest comes for the waiting programs. The desktop names the first one and the reason.
pub fn drop_waiting(why: &str) {
    let mut q = QUEUE.lock();
    let queue = &mut *q;
    if let Some((_, label)) = queue.launches.pending().next() {
        queue.not_opened = Some(cranos_runtime::user_message::app_launch_failure(label, why));
    }
    queue.launches.clear();
}

/// A program waits or has a window in the running guest.
pub fn has_work() -> bool {
    let (binding, waits) = {
        let q = QUEUE.lock();
        (
            q.active_binding,
            q.launches.is_busy() || q.recovery_desktop_active,
        )
    };
    waits || binding.is_some_and(live_window::has_v2_windows)
}

/// Requests opening (`open = true`) or leaving (`open = false`) the explicit Recovery Desktop
/// view while keeping the Windows VM, open windows, and unsaved state alive.
pub fn set_recovery_desktop(open: bool) -> Result<(), String> {
    if !crate::svm_uefi::is_running() {
        return Err(String::from("No Windows 11 VM is currently running."));
    }
    let mut q = QUEUE.lock();
    q.recovery_desktop_req = Some(open);
    if q.recovery_desktop_active != open {
        q.recovery_desktop_active = open;
        q.recovery_ui_rev = q.recovery_ui_rev.wrapping_add(1).max(1);
    }
    drop(q);
    crate::smp::wake_bsp();
    crate::svm_uefi::wake();
    Ok(())
}

/// Returns the active Windows VM [`Binding`] whose floating v2 windows are currently hidden
/// behind the explicit Recovery Desktop GOP view, or `None` when Recovery Desktop is inactive.
pub fn recovery_desktop_binding() -> Option<Binding> {
    let q = QUEUE.lock();
    if q.recovery_desktop_active {
        q.active_binding
    } else {
        None
    }
}

/// Returns `true` when the user has explicitly opened the direct GOP Recovery Desktop so the
/// compositor displays the full VM framebuffer instead of that Windows guest's v2 windows.
pub fn recovery_desktop_active() -> bool {
    recovery_desktop_binding().is_some()
}

/// Monotonic revision bumped whenever Recovery Desktop visibility toggles or resets on VM exit.
pub fn recovery_ui_rev() -> u64 {
    QUEUE.lock().recovery_ui_rev
}

/// Resolves the friendly application label for a Windows v2 window's `(binding, launch_id)`.
pub fn app_label_for_launch(binding: Binding, launch_id: u32) -> Option<String> {
    if launch_id == 0 {
        return None;
    }
    let q = QUEUE.lock();
    if q.active_binding != Some(binding) {
        return None;
    }
    q.launches.label_for_window(launch_id).map(String::from)
}

/// Collects deduplicated host-authored application labels for active windows and pending launches
/// bound strictly to `binding` (never falling back to raw guest window titles or paths).
pub fn app_labels_for_binding(binding: Binding, active_launch_ids: &[u32]) -> Vec<String> {
    let q = QUEUE.lock();
    if q.active_binding != Some(binding) {
        return Vec::new();
    }
    let mut labels = Vec::with_capacity(active_launch_ids.len());
    for &launch_id in active_launch_ids {
        if launch_id != 0
            && let Some(lbl) = q.launches.label_for_window(launch_id)
            && !labels.iter().any(|existing| existing == lbl)
        {
            labels.push(String::from(lbl));
        }
    }
    for (_, lbl) in q.launches.pending() {
        if !labels.iter().any(|existing| existing == lbl) {
            labels.push(String::from(lbl));
        }
    }
    labels
}

pub(super) fn clear_global_state_for_binding(binding: Option<Binding>) {
    let mut q = QUEUE.lock();
    if let Some(b) = binding
        && q.active_binding.is_some()
        && q.active_binding != Some(b)
    {
        return;
    }
    let was_recovery = q.recovery_desktop_active;
    q.active_binding = None;
    q.recovery_desktop_active = false;
    q.recovery_desktop_req = None;
    if was_recovery {
        q.recovery_ui_rev = q.recovery_ui_rev.wrapping_add(1).max(1);
    }
    if core::mem::take(&mut q.serves) {
        q.launches.guest_ended();
    }
}

/// Clears global queue & Recovery Desktop state when the UEFI / Windows VM exits.
pub fn clear_global_state() {
    clear_global_state_for_binding(None);
}
