mod build_script;
mod compile;
mod dispatch;
mod link;
mod prepare;

pub use dispatch::run_workspace;
#[cfg(feature = "wgpu-custom")]
pub use dispatch::run_workspace_sync;
