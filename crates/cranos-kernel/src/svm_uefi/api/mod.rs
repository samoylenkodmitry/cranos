mod config;
mod consts;
mod control;
mod runtime;
mod status_json;
mod status_state;

pub use config::{
    GuestNetwork, Role, UefiVmLaunchConfig, active_backing_mode, resolve_default_firmware_path,
    resolve_managed_image_backing,
};
pub use control::{
    accepts_graceful_shutdown, active_temp_disk_usage, active_temp_disk_warning,
    dismiss_temp_disk_warning, gives_memory, is_agent_mode_enabled, is_on_desktop_core,
    is_preparing, is_running, last_error, poll, request_graceful_shutdown, request_stop,
    request_store, save_stored_again, spawn_background, take_error_toast,
    take_temp_disk_fatal_notice, temp_disk_revision, wake, wake_for,
};
pub use status_json::status_json;

pub(super) use config::managed_image_rev_tag;
pub(super) use consts::{
    BASE_MISC1_INTERCEPTS, BOCHS_FB_FRAMES, DEBUG_SNAPSHOT_INTERVAL_NS, DEFAULT_FIRMWARE_PATH,
    FB_PRESENT_INTERVAL_NS, HV_CALL_NOTIFY_LONG_SPIN_WAIT, HV_STATUS_INVALID_HYPERCALL_CODE,
    INJECT_NMI, INTERCEPT_VINTR, LAPIC_BASE, LAPIC_END, LONGEST_REST_NS, LOOK_AGAIN_NS,
    MAX_DEBUG_LOG_BYTES, MAX_OVMF_BYTES, MOST_HYPERCALLS, MOST_UNSEEN_LINES, NET_RX_BURST_MAX,
    NET_RX_POLL_INTERVAL_NS, NEXT_TEMP_DISK_OVERLAY_ID, NO_COPY, OTHERS_NEED_MEMORY,
    PERIPH_POLL_INTERVAL_NS, SLICE_BUDGET_NS, SLICE_MAX_EXITS, TEMP_DISK_TRACKER,
    TempDiskOverlayGuard, UEFI_ACPI_POWER_BUTTON_READY, UEFI_ACTIVE_BACKING, UEFI_AGENT_MODE,
    UEFI_CLOCK_READ_NS, UEFI_CLOCK_READS, UEFI_GIVES_MEMORY, UEFI_GRACEFUL_SHUTDOWN_REQ,
    UEFI_HOST_WAKES, UEFI_IN_POOL, UEFI_NOBODY_WAITS, UEFI_PENDING_TOAST_ERR, UEFI_ROLE,
    UEFI_RUNNING, UEFI_STOP_REQ, UEFI_STORE_REQ, UEFI_WAKES, VMEXIT_SHUTDOWN, VMEXIT_VINTR,
    X2APIC_MSR_ICR,
};
pub(super) use cranos_runtime::guest_memory_wait::ROOM_FOR_DEVICES;
pub(super) use runtime::{
    Boot, Guest, MmioCounts, PrebuiltMemory, PrebuiltStats, RunningFlagGuard, Slice,
    SparseVmFramesGuard, SvmEferGuard, UefiExecBox, waits_for_memory,
};
pub(super) use status_json::cow_reject_view;
pub(super) use status_state::{UEFI_STATUS, UefiStatus};
