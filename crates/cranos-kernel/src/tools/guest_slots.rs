// Guest VM job slots, storage/GPU service VMs, polling, cancellation, and error mapping.

use alloc::string::String;
use cranos_runtime::kernel_tools_devloop_zim_hotpath::format_vm_exec_cancelled;
use cranos_runtime::sticks::{self, End};

use crate::cpu;
use crate::mem;
use crate::svm::StorageGuest;

pub(super) type BuildSlot = crate::build_job::Slot<(String, String)>;
// Interactive application slots leave space for a compiler and GPU service.
// Compiler IDs and application instance IDs have independent namespaces.
pub const APP_SLOTS: usize = cranos_runtime::guest_memory::SLOTS - 2 - sticks::OPEN;
pub(super) struct GuestJobs {
    pub(super) build: BuildSlot,
    pub(super) apps: [crate::build_job::Slot<()>; APP_SLOTS],
    picker: cranos_runtime::guest::TurnPicker,
}
static GUESTS: std::sync::Mutex<GuestJobs> = std::sync::Mutex::new(GuestJobs {
    build: BuildSlot::new(),
    apps: [const { crate::build_job::Slot::new() }; APP_SLOTS],
    picker: cranos_runtime::guest::TurnPicker::new(),
});
// Independent lock (ordered strictly below GUESTS) so an app future can spawn the on-demand
// GPU-service micro-VM during its poll slice without deadlocking `GUESTS`.
static GPU_SERVICE_SLOT: std::sync::Mutex<crate::build_job::Slot<()>> =
    std::sync::Mutex::new(crate::build_job::Slot::new());
static STORAGE_SERVICE_SLOTS: [std::sync::Mutex<crate::build_job::Slot<()>>; 1 + sticks::OPEN] =
    [const { std::sync::Mutex::new(crate::build_job::Slot::new()) }; 1 + sticks::OPEN];

pub(super) fn guests() -> std::sync::MutexGuard<'static, GuestJobs> {
    GUESTS.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn free_slot(
    jobs: &mut GuestJobs,
) -> Result<&mut crate::build_job::Slot<()>, &'static str> {
    crate::session_end::may_start()?;
    empty_slot(jobs)
}

pub(super) fn empty_slot(
    jobs: &mut GuestJobs,
) -> Result<&mut crate::build_job::Slot<()>, &'static str> {
    jobs.apps
        .iter_mut()
        .find(|s| !s.busy())
        .ok_or(cranos_runtime::guest_room::TOO_MANY)
}

/// So many programs can start now.
pub fn free_places() -> usize {
    guests().apps.iter().filter(|slot| !slot.busy()).count()
}

/// Returns true while the compiler works for the desktop.
pub fn is_building() -> bool {
    guests().build.busy()
}

pub fn stop_build() {
    let mut guests = guests();
    if let Some(id) = guests.build.running_id() {
        guests.build.cancel(id, || cancelled(id));
    }
}

/// Ends the guests that prepare an image in the background. They hold nothing for the person.
pub fn stop_background_guests() {
    let mut shown = [0u64; APP_SLOTS];
    let mut shown_len = 0usize;
    for g in crate::live_window::running() {
        if shown_len < shown.len() {
            shown[shown_len] = g.id.instance;
            shown_len += 1;
        }
    }
    let shown = &shown[..shown_len];
    for slot in &mut guests().apps {
        // [`crate::prepare`] ends its guest in order.
        if let Some(id) = slot
            .running_id()
            .filter(|id| !shown.contains(id) && !crate::live_window::is_hidden_instance(*id))
        {
            slot.cancel(id, || ());
        }
    }
}

fn gpu_service_slot() -> std::sync::MutexGuard<'static, crate::build_job::Slot<()>> {
    GPU_SERVICE_SLOT.lock().unwrap_or_else(|e| e.into_inner())
}

fn storage_service_slot(
    index: usize,
) -> std::sync::MutexGuard<'static, crate::build_job::Slot<()>> {
    STORAGE_SERVICE_SLOTS[index]
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Returns `true` while the isolated `storage-service` VM job slot is active.
pub fn is_storage_service_running() -> bool {
    storage_service_slot(0).busy()
}

/// Spawns the single isolated multi-FS `storage-service` micro-VM on the shared AP pool.
pub fn start_storage_service_vm() -> Result<(), String> {
    if storage_service_slot(0).busy() {
        return Ok(());
    }
    start_storage_guest(0, async {
        if let Err(err) = crate::svm::run_storage_service_vm(StorageGuest::Computer).await {
            crate::kprintln!("[storage-service] failed: {err}");
        }
    })
}

/// Starts the service at this place for the USB disk with this number. `crate::sticks::ended` gets
/// the end of the service.
pub fn start_stick_service(place: usize, number: usize) -> Result<(), String> {
    start_storage_guest(1 + place, async move {
        let result =
            crate::svm::run_storage_service_vm(StorageGuest::Stick { place, number }).await;
        if let Err(why) = &result {
            crate::kprintln!("[storage-service] no service for usb disk {number}: {why}");
        }
        let not_started = |why: String| {
            End::NotStarted(cranos_runtime::user_message::stick_not_opened(&why).into())
        };
        crate::sticks::ended(place, result.map_or_else(not_started, |()| End::Ran));
    })
}

fn start_storage_guest(
    index: usize,
    work: impl Future<Output = ()> + Send + 'static,
) -> Result<(), String> {
    crate::session_end::may_use_disks()?;
    let mut slot = storage_service_slot(index);
    let id = cranos_runtime::lifecycle::allocate_id();
    slot.start(|| (id, work)).map(|_| ()).map_err(String::from)
}

/// Advances the GPU-service micro-VM by one scheduler step when a host RPC waits on BSP.
pub fn tick_gpu_service_once() {
    if !crate::gpu_bridge::is_service_dedicated_ap() || crate::svm::gpu_service_ap_needs_bsp_tick()
    {
        let mut gpu = gpu_service_slot();
        if gpu.busy() {
            gpu.tick(cpu::now_nanos);
        }
    }
}

static GPU_SERVICE_SLOT_BUSY: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Returns `true` while the GPU-service VM task slot is still running or finishing FLR teardown.
#[inline]
pub fn is_gpu_service_slot_busy() -> bool {
    GPU_SERVICE_SLOT_BUSY.load(core::sync::atomic::Ordering::Acquire)
}

/// Spawns the single on-demand Linux GPU-service micro-VM in the reserved 4th arena slot.
pub fn start_gpu_service_vm(instance_id: u64) -> Result<(), String> {
    struct SlotBusyGuard;
    impl Drop for SlotBusyGuard {
        fn drop(&mut self) {
            GPU_SERVICE_SLOT_BUSY.store(false, core::sync::atomic::Ordering::Release);
        }
    }

    let mut slot = gpu_service_slot();
    if slot.busy() || GPU_SERVICE_SLOT_BUSY.load(core::sync::atomic::Ordering::Acquire) {
        return Err(String::from(
            "GPU-service VM slot is still finishing teardown",
        ));
    }
    GPU_SERVICE_SLOT_BUSY.store(true, core::sync::atomic::Ordering::Release);
    let id = cranos_runtime::lifecycle::allocate_id();
    let res = slot
        .start(|| {
            (id, async move {
                let _busy_guard = SlotBusyGuard;
                let res = crate::svm::run_gpu_service_vm(instance_id).await;
                crate::gpu_bridge::notify_service_vm_exited_for(instance_id, res.err());
            })
        })
        .map(|_| ())
        .map_err(String::from);
    if res.is_err() {
        GPU_SERVICE_SLOT_BUSY.store(false, core::sync::atomic::Ordering::Release);
    }
    res
}

// Poll one runnable job per desktop pass. An idle X11 client cannot suppress
// a compiler or another app. Every guest restores the host before yielding.
pub fn poll_guest() -> bool {
    use cranos_runtime::guest::{SlotState, Turn};

    crate::gpu_bridge::poll_waiting_fences();
    let dedicated_ap = crate::gpu_bridge::is_service_dedicated_ap();
    let mut serviced_ap_bsp = false;
    if dedicated_ap || crate::gpu_bridge::is_direct_gpu_active() {
        crate::gpu_bridge::drain_pending_fb_updates();
    }
    if dedicated_ap {
        if crate::svm::gpu_service_ap_needs_bsp_tick() {
            let mut gpu = gpu_service_slot();
            if gpu.busy() {
                gpu.tick(cpu::now_nanos);
                serviced_ap_bsp = true;
            }
        } else if !crate::gpu_bridge::is_service_ready() {
            serviced_ap_bsp = true;
        }
    }
    for (index, service) in crate::storage_bridge::services().iter().enumerate() {
        let mut storage = storage_service_slot(index);
        if storage.busy() && service.needs_poll() {
            storage.tick(cpu::now_nanos);
            serviced_ap_bsp = true;
        }
    }
    let (pending_smp, pending_count) = crate::svm_smp::smp_app_pending_instances();
    if pending_count > 0 {
        let mut jobs = guests();
        for &smp_id in &pending_smp[..pending_count] {
            for slot in jobs.apps.iter_mut() {
                if slot.running_id() == Some(smp_id) {
                    slot.tick(cpu::now_nanos);
                    serviced_ap_bsp = true;
                    break;
                }
            }
        }
    }
    let slot_ids = {
        let jobs = guests();
        let mut ids = [None; APP_SLOTS + 1];
        for (i, slot) in jobs.apps.iter().enumerate() {
            ids[i] = slot.running_id();
        }
        ids[APP_SLOTS] = jobs.build.running_id();
        ids
    };
    let mut slot_states = [SlotState::Idle; APP_SLOTS + 1];
    for (i, id) in slot_ids.into_iter().enumerate() {
        let Some(id) = id else { continue };
        let app = i < APP_SLOTS;
        if crate::live_window::sleeping(id, app) {
            continue;
        }
        slot_states[i] = if app && crate::gpu_bridge::guest_has_ready_reply_for_instance(id) {
            SlotState::GpuReplyReady
        } else {
            SlotState::Runnable
        };
    }
    let gpu_busy = gpu_service_slot().busy() && !dedicated_ap;
    let service_needs_poll = gpu_busy && crate::gpu_bridge::service_needs_poll();
    let service_has_urgent_tx = gpu_busy && crate::gpu_bridge::has_urgent_service_work();
    let turn = guests().picker.pick(
        gpu_busy,
        service_needs_poll,
        service_has_urgent_tx,
        &slot_states,
    );
    match turn {
        Some(Turn::GpuService) => {
            let mut gpu = gpu_service_slot();
            if gpu.busy() {
                gpu.tick(cpu::now_nanos);
                return true;
            }
            serviced_ap_bsp
        }
        Some(Turn::Guest(i)) => {
            let mut jobs = guests();
            if i < APP_SLOTS {
                let slot = &mut jobs.apps[i];
                slot.tick(cpu::now_nanos);
                // Only cancel a suspended guest. The regular slot drop releases
                // its NPT before the lease confirms any outstanding revocations.
                if let Some(id) = slot.running_id()
                    && let Some(hit) = crate::gpu_bridge::pending_cancel_probe(id)
                    && slot.cancel(id, || ())
                {
                    crate::gpu_bridge::record_probe_cancel(hit);
                }
            } else {
                jobs.build.tick(cpu::now_nanos);
            }
            true
        }
        None => serviced_ap_bsp,
    }
}

pub fn cancel_build(id: u64) {
    guests().build.cancel(id, || cancelled(id));
}

pub fn close_guest(id: u64, application: bool) {
    if application {
        for slot in &mut guests().apps {
            if slot.cancel(id, || ()) {
                break;
            }
        }
    } else {
        cancel_build(id);
    }
}

pub(super) fn cancelled(id: u64) -> (String, String) {
    format_vm_exec_cancelled(id, mem::vm_arena_used_bytes())
}

/// The text for the person when `answer` of [`start_guest`] is an error.
pub fn start_error(entry: Option<usize>, answer: &str) -> Option<String> {
    let reason = answer.strip_prefix("error:")?;
    let cat = entry.map(|_| crate::live_window::catalog());
    let label = entry
        .and_then(|index| cat.as_deref()?.get(index))
        .map_or("", |e| e.label.as_str());
    let text = cranos_runtime::user_message::did_not_start(label, reason);
    crate::kprintln!("[guest-app] {text}");
    Some(text)
}
