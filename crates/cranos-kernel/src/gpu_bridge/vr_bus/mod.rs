// Opt-in `0xD000_6000` `"CVRB"` VR session bus pumping, event drain, and peer synchronization.

mod events;
mod peer_sync;
mod pump;
mod scratch;

pub use pump::pump_vr_bus;
pub(super) use scratch::DRM_SCANOUT_SG_SCRATCH;
