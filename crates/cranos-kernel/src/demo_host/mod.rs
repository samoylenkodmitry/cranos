//! Bare-metal host integration for Cranpose `desktop-demo` (`apps/desktop-demo`)
//! running over `PixelsRenderer` + `TURING_DMA_COPY_A` (`0xC5B5`) presentation,
//! pure-Rust TLS 1.3 `HttpClient` (`web.rs`), and Intel HDA `AudioOutputBackend` (`hda.rs`).
//!
//! Activated when `cranos-kernel` is built with `--features desktop-demo`.

mod backends;
mod session;
#[cfg(feature = "wgpu-custom")]
mod wgpu_probe;

pub use backends::{poll_audio, stop_audio};
pub use session::DemoSession;
#[cfg(feature = "wgpu-custom")]
pub use wgpu_probe::{render_wgpu_demo_bmp, run_wgpu_demo_probe};
