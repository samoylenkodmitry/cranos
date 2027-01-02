mod clevo;
mod control;
mod io;

pub use clevo::restore_auto_fans;
pub(super) use clevo::{clevo_write_fan_duties, read_clevo_ec_gpu_temp_c};
pub(super) use control::{FanStep, update_clevo_fans};
pub(super) use io::EC_CMD_PORT;
pub use io::controller_event;
