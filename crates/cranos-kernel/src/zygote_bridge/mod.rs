//! Kernel host coordinator for opt-in Shared Container Hosts (`+share=<group>`) backed by
//! the Android-Zygote-style warm Linux runtime (`cranos_zygote`).

mod commands;
mod hypercall;
mod lifecycle;
mod query;
mod state;

pub use commands::{
    end_launch, end_programs, enqueue_first_spawn, enqueue_kill, enqueue_shutdown,
    enqueue_spawn_entry_on_binding, enqueue_spawn_raw, request_shutdown,
};
pub(crate) use hypercall::{handle_event, handle_hello, handle_recv};
pub(crate) use lifecycle::{
    cancel_before_ready, continue_from, has_own_programs, is_zygote_host, member,
    register_group_vm, reveal, saved, set_group_pooled_slot, start_again, wake_with,
};
pub use query::{
    app_label_for_launch, entry_of_launch, find_home_host, find_ready_group,
    find_ready_group_matching, is_member_running, launches_of, process_of, programs_of,
    status_json,
};
pub(crate) use state::{HC_ZYGOTE_EVENT, HC_ZYGOTE_HELLO, HC_ZYGOTE_RECV, set_notice};
pub use state::{take_change, take_notice};
