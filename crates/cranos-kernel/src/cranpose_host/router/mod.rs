//! Renderer-agnostic declarative window manager and pointer/keyboard router over `AppShell<R>`.

mod drag;
mod input;
mod pointer;
mod state;
mod z_order;

pub use state::WindowRouter;
