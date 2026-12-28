//! Bare-metal power, thermal, dual-sensor Clevo EC fan, and CMOS RTC management for CranOS.
//!
//! - AMD Zen (Family 0x17/0x19/0x1A): dynamic hardware P-states (`MSR 0xC001_0062`),
//!   Core Performance Boost gating (`MSR 0xC001_0015` bit 25), and live SMN `Tctl`
//!   temperature polling via PCI `00:00.0` (`0x0005_9800`).
//! - Clevo NH5xAx laptops (PCI subsystem vendor `0x1558`): ports `clevo-thermald` /
//!   `QUIET-90-84` policy directly to bare metal via ACPI EC (`0x62`/`0x66`):
//!   - Quiet CPU curve up to configurable target (default 95 C) with 96 C firm clamp
//!     and 98 C emergency 100% override.
//!   - Live EC GPU temperature readback (`FDAT=0x00, FCMD=0xC0`) driving the exact
//!     GPU fan curve (60..90 C, 89 C firm clamp, 90 C immediate 100% override) so the
//!     display-driving RTX 2070 stays quiet at idle and never reaches its 98 C shutoff.
//!   - Guaranteed rollback to EC auto duty (`0x69`) on reboot, panic, or CPU exception.

mod ec_fan;
mod init;
mod sensors_pstate;
mod state;
mod tick;

pub use cranos_runtime::power_policy::PowerProfile;
pub use ec_fan::{controller_event, restore_auto_fans};
pub use init::init;
pub use sensors_pstate::{apply_current_core_policy, has_amd_pstates, sync_current_core_policy};
pub(crate) use state::{card_c, model_pace, set_model_pace};
pub use state::{
    cycle_profile, format_header_pill, is_gpu_cooling, is_too_warm, profile,
    set_manual_fan_override, set_profile, set_temp_target, snapshot, thermal_cooldown_ms,
    thermal_tier,
};
pub use tick::{
    note_guest_activity, note_start, pre_spin_for_gpu_workload, pre_spin_for_workload, tick,
};
