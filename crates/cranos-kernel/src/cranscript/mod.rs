//! CranScript: in-kernel bare-metal systems scripting engine, `/ram` virtual filesystem,
//! and self-registered dynamic tool registry for CranOS.
//!
//! Gives the bare-metal LLM a real, expressive C/Rust-style language with direct fault-trapped
//! Ring-0 hardware bindings (PCIe, MMIO, GPU BAR0/1, MSR, I/O ports, x86_64 JIT) and live GOP
//! framebuffer drawing so it can write, run, debug, and register its own OS programs live.
//!
//! Hosted UI views and generated actions execute directly through
//! `cranos_runtime::cranscript` with explicit `HostedEffectProvider`s and never enter
//! this bare-metal systems provider.

mod hw_builtins;
mod media_builtins;
mod ram_fs;
mod runner;
mod storage_builtins;
mod tools;

pub use ram_fs::{
    ram_append, ram_commit_batch, ram_delete, ram_files_rev, ram_hot_reload, ram_list,
    ram_preflight_batch, ram_read, ram_remove, ram_scripts, ram_snapshot, ram_write,
};
pub use runner::{ScriptRunError, ScriptRunResult, run_script};
pub use tools::{
    CustomTool, HW_PRIMITIVES_DOCS, custom_tools, custom_tools_rev, find_custom_tool,
    register_custom_tool, remove_custom_tool, restore_state,
};
