//! Kernel native unsaved-work tracking for Code Studio and Native Captures (#415 point 68 Phase 1).

use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::{
    WorkStateStatusView, write_work_state_status_json_into,
};
use cranos_runtime::work_state::{DocumentWork, SaveOutcome, SaveToken, WorkState};

use crate::sync::SpinMutex;

static NEXT_INSTANCE_ID: AtomicU64 = AtomicU64::new(2);
/// Code Studio starts on an unmodified bundled template (`Saved`).
static EDITOR_WORK: SpinMutex<DocumentWork> = SpinMutex::new(DocumentWork::new_clean(1));
/// True once a user buffer has been saved to volatile `/ram` (lost on restart even after opening
/// another file or clean template).
static VOLATILE_RAM_SAVED: AtomicBool = AtomicBool::new(false);

fn alloc_instance_id() -> u64 {
    NEXT_INSTANCE_ID.fetch_add(1, Ordering::Relaxed)
}

/// Resets active Code Studio buffer tracking for an unmodified bundled template (`Saved` unless
/// a volatile `/ram` file already exists in this session).
pub fn editor_open_clean() {
    *EDITOR_WORK.lock() = DocumentWork::new_clean(alloc_instance_id());
}

/// Resets active Code Studio buffer tracking for a new or unsaved buffer (`Unsaved`, non-sticky
/// until saved to `/ram`).
pub fn editor_open_unsaved() {
    *EDITOR_WORK.lock() = DocumentWork::new_unsaved(alloc_instance_id());
}

/// Resets active Code Studio buffer tracking for an opened volatile `/ram` file (`Unsaved` and
/// records that a volatile `/ram` file exists in this session even if a clean template is opened
/// later).
pub fn editor_open_ram() {
    *EDITOR_WORK.lock() = DocumentWork::new_unsaved(alloc_instance_id());
    VOLATILE_RAM_SAVED.store(true, Ordering::Release);
}

/// Marks that a volatile `/ram` file was written during this session (e.g. via `POST /ram/reload`).
pub fn mark_volatile_ram() {
    VOLATILE_RAM_SAVED.store(true, Ordering::Release);
}

/// Records an edit in Code Studio, bumping its revision and marking it `Unsaved`.
pub fn editor_edit() {
    EDITOR_WORK.lock().edit();
}

/// Begins a save operation for the active Code Studio revision.
pub fn editor_begin_save() -> SaveToken {
    EDITOR_WORK.lock().begin_save()
}

/// Finishes a save operation for Code Studio (`SaveOutcome::Volatile` for `/ram` never proves
/// `Saved` and marks volatile RAM state sticky for the session).
pub fn editor_finish_save(token: SaveToken, outcome: SaveOutcome) {
    if EDITOR_WORK.lock().finish_save(token, outcome) && outcome == SaveOutcome::Volatile {
        VOLATILE_RAM_SAVED.store(true, Ordering::Release);
    }
}

/// Formats JSON telemetry for `GET /desktop/work_state`.
pub fn status_json() -> String {
    let (doc_state, editor_rev, durable_rev, volatile_rev) = {
        let doc = EDITOR_WORK.lock();
        (doc.state(), doc.revision(), doc.durable_revision(), doc.volatile_revision())
    };
    let volatile_ram = VOLATILE_RAM_SAVED.load(Ordering::Acquire);
    let editor_state = if volatile_ram { doc_state.join(WorkState::Unsaved) } else { doc_state };
    let captures_state = crate::vr_captures::work_state();
    let native = WorkState::combine([editor_state, captures_state]);
    let mut out = String::with_capacity(192);
    write_work_state_status_json_into(
        &mut out,
        &WorkStateStatusView {
            editor_state: editor_state.as_str(),
            editor_rev,
            durable_rev,
            volatile_rev,
            volatile_ram,
            captures_state: captures_state.as_str(),
            native_state: native.as_str(),
        },
    );
    out
}
