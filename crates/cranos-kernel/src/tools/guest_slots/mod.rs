mod lifecycle;
mod poll;
mod services;
mod slots;

pub(super) use lifecycle::cancelled;
pub use lifecycle::{cancel_build, close_guest, start_error, stop_background_guests, stop_build};
pub use poll::poll_guest;
pub use services::{
    is_gpu_service_slot_busy, is_storage_service_running, start_gpu_service_vm,
    start_stick_service, start_storage_service_vm, tick_gpu_service_once,
};
pub use slots::{APP_SLOTS, free_places, is_building};
pub(super) use slots::{empty_slot, free_slot, guests};
