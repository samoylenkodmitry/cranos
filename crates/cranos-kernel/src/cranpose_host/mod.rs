//! Bare-metal CranOS window compositor over Cranpose's `AppShell`, `WindowHost`, and
//! `cranos_ui_host::CranosHal`.

mod controls;
mod cpu_host;
mod gpu_layers;
mod hal_adapter;
mod keys;
mod managed;
mod router;
mod sync;

pub use cpu_host::CranposeHost;
pub use cranos_ui_host::geometry::{ScreenControl, WHEEL_PX_PER_NOTCH};
pub use cranpose_foundation::PointerButton;
pub use cranpose_ui::{KeyEventType, Modifiers};
pub use keys::keycode_to_cranpose_key;
#[cfg(feature = "wgpu-custom")]
pub use router::WindowRouter;
