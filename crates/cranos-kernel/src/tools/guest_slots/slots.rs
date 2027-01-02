use alloc::string::String;
use cranos_runtime::sticks;

pub(super) type BuildSlot = crate::build_job::Slot<(String, String)>;

// Interactive application slots leave space for a compiler and GPU service.
// Compiler IDs and application instance IDs have independent namespaces.
pub const APP_SLOTS: usize = cranos_runtime::guest_memory::SLOTS - 2 - sticks::OPEN;

pub(in super::super) struct GuestJobs {
    pub(in super::super) build: BuildSlot,
    pub(in super::super) apps: [crate::build_job::Slot<()>; APP_SLOTS],
    pub(super) picker: cranos_runtime::guest::TurnPicker,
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

pub(in super::super) fn guests() -> std::sync::MutexGuard<'static, GuestJobs> {
    GUESTS.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn gpu_service_slot() -> std::sync::MutexGuard<'static, crate::build_job::Slot<()>> {
    GPU_SERVICE_SLOT.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn storage_service_slot(
    index: usize,
) -> std::sync::MutexGuard<'static, crate::build_job::Slot<()>> {
    STORAGE_SERVICE_SLOTS[index]
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

pub(in super::super) fn free_slot(
    jobs: &mut GuestJobs,
) -> Result<&mut crate::build_job::Slot<()>, &'static str> {
    crate::session_end::may_start()?;
    empty_slot(jobs)
}

pub(in super::super) fn empty_slot(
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
