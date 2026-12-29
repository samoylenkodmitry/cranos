//! Direct bare-metal GPU host pairing Cranpose's `AppShell<WgpuRenderer>` with
//! `WindowRouter` and CranOS's `wgpu::custom` backend, matching `desktop`,
//! `ios`, and `web` `WgpuRenderer` initialization directly.
//!
//! Multi-window composition retains each window (and the primary desktop when secondary
//! windows are active) in its own offscreen `wgpu::Texture` and tracks per-slot dirty
//! rectangles through `QuadDamageCompositor`:
//! - Every damaged frame composites back-to-front through one ordinary `wgpu::RenderPass`
//!   issuing hardware-scissored textured-quad draws (`BlendState::REPLACE` for opaque layers,
//!   `BlendState::PREMULTIPLIED_ALPHA_BLENDING` for translucent layers) with zero CPU
//!   pixel-blending loops and zero redundant renders or draws for culled/clean regions.
//! - When no Turing GPU is attached (QEMU / headless software framebuffer), the same
//!   `wgpu::RenderPass` textured-quad seam executes cleanly into the target shadow buffer
//!   with bit-exact premultiplied-alpha parity while retaining per-surface redraw and damage skips.

mod composite;
mod host;
mod pipelines;
mod render;
mod targets;

pub use host::CranposeWgpuHost;
