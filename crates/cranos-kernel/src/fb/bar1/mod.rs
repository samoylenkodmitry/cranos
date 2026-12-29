mod blit;
mod diag;
mod lifecycle;
mod probe;
mod state;

pub(super) use blit::copy_packed_rows_to_bar1;
pub(crate) use diag::bar1_console_diag;
pub(crate) use lifecycle::{
    on_service_bar1_changed, restore_host_bar1_and_redraw, suspend_bar1_for_teardown,
    suspend_bar1_for_teardown_generation,
};
pub(crate) use probe::{
    begin_service_bar1_probe, cancel_disjoint_bar1_probe, record_advertised_screen_info,
    try_verify_service_bar1_console,
};
pub(super) use state::bar1_vram_shift_bytes;
pub(crate) use state::{
    active_service_bar1_generation, bar1_writes_allowed, console_geometry,
    is_bar1_teardown_suspended, service_owns_physical_display,
};
