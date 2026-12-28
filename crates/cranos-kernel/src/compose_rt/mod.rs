//! Live Jetpack-Compose-style Cranpose UI runtime executed directly inside Cranpose's
//! `Composer`, `SlotTable`, `Modifier`, `Brush`, `DrawScope`, and `GraphicsLayer` pipeline.
//!
//! Scripts live in `/ram/apps/<name>.cp.cs` (automatically included in CranOS workspace
//! persistence) and expose stateful reactive composition with `remember`, `mutable_state`,
//! `derived_state`, `launched_effect`, `spring`, `tween`, `animate_float`, `animate_color`,
//! `animatable`, chainable `Modifier` builders, gradients, custom `Canvas` drawing, and
//! interactive controls.

mod evaluator;
mod host_builtins;
mod host_core;
mod leaf_api;
mod registry;
mod store;
mod ui;

pub use leaf_api::{
    compile_and_promote_leaf, leaf_eval_json, leaf_promote_json, leaf_register_json,
    leaf_rollback_json, leaf_status_json, prepare_leaf_compile, render_app_shader_json,
};
pub use registry::{
    ToolCall, active_app_name, dispatch, entries, handle_tool, has_active_animations, surface_of,
    take_needs_recompose, view_revision, window_state,
};
pub use ui::{ComposeAppsView, ComposeWindows};
