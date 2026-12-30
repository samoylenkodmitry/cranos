mod acquire;
mod guard;
mod lease;
mod register;

pub use acquire::acquire_venus_client;
pub(in crate::gpu_bridge) use guard::AcquireGuard;
pub use lease::VenusClientLease;
