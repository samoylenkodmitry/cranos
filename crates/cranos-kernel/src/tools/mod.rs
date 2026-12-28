// Native bare-metal tool calling, guest container slots, and disposable builder dispatch.

mod apps;
mod build;
mod calc;
mod dispatch;
mod files;
mod guest;
mod guest_slots;
mod hardware;
mod schema;

pub use dispatch::{
    BuildReceipt, PendingInvocation, commit_outcome, drain_completions, execute_tool,
    is_build_complete, plan_model_continuation, take_completed_build, try_begin_invocation,
};
pub(crate) use dispatch::{terminal_command, terminal_result};
pub(crate) use guest::template_size;
pub use guest::{
    prepare_guest, prepare_linux_base, start_builder_guest, start_custom_guest_entry_for_profile,
    start_guest, start_guest_with_file, start_guest_with_file_and_mounts,
    start_guest_with_file_for_profile, start_guest_with_grant, start_guest_with_link,
    start_zygote_group_vm, wake_guest, warm_base_container,
};
pub use guest_slots::{
    APP_SLOTS, cancel_build, close_guest, free_places, is_building, is_gpu_service_slot_busy,
    is_storage_service_running, poll_guest, start_error, start_gpu_service_vm, start_stick_service,
    start_storage_service_vm, stop_background_guests, stop_build, tick_gpu_service_once,
};
pub use schema::{
    ToolContext, ToolOutcome, build_core_tools_declare_json, build_tools_declare_json,
};
pub(crate) use schema::{
    extract_json_bool, extract_json_str, extract_json_u64, extract_json_usize, selected_output,
};
