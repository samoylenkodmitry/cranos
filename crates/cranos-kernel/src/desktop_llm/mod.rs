mod api_stream;
#[cfg(feature = "desktop-demo")]
mod demo;
mod gpu;
mod prompt;
mod session;

pub(crate) use api_stream::{
    ActiveApiStream, apply_tool_completions, finish_active_api, finish_tool_http,
};
#[cfg(feature = "desktop-demo")]
pub(crate) use demo::{close_demo_session, open_demo_session};
#[cfg(feature = "desktop-demo")]
pub(crate) use gpu::init_gpu_and_update_ui;
pub(crate) use gpu::{
    effective_gpu_status, effective_gpu_status_str, ensure_gpu_compute_for_llm, model_has_gpu,
    start_boot_gpu_by_policy,
};
pub(crate) use prompt::start_prompt;
pub(crate) use session::{
    activate_session, apply_session_summary, set_str_in_place, show_chat, unload_active_model_async,
};
