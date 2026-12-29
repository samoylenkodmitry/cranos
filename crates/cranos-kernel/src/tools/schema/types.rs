use alloc::string::String;
use cranos_llm::LoopCdMode;

use super::super::dispatch::BuildReceipt;

pub struct ToolContext<'a> {
    pub model_name: &'a str,
    pub model_size_mib: u64,
    pub kv_pos: usize,
    pub max_seq_len: usize,
    pub is_looped: bool,
    pub loopcd_label: &'static str,
    pub prefill_cores: usize,
    pub decode_cores: usize,
    pub caller: cranos_runtime::dev_loop::DevCaller,
}

pub struct ToolOutcome {
    pub wait_for_build: Option<BuildReceipt>,
    pub resolved_name: String,
    pub display_line: String,
    pub result_text: String,
    pub power_changed: bool,
    pub loopcd_changed: Option<LoopCdMode>,
    pub prefill_cores_changed: Option<usize>,
    pub decode_cores_changed: Option<usize>,
    pub accent_rgb_changed: Option<(u8, u8, u8)>,
    pub max_tokens_changed: Option<usize>,
    pub canvas_dirty: bool,
    pub interactive_canvas: bool,
    pub open_demo: Option<(Option<String>, bool)>,
    pub open_compose_app: bool,
}

impl ToolOutcome {
    pub(crate) fn plain(resolved: String, display_line: String, result_text: String) -> Self {
        Self {
            wait_for_build: None,
            resolved_name: resolved,
            display_line,
            result_text,
            power_changed: false,
            loopcd_changed: None,
            prefill_cores_changed: None,
            decode_cores_changed: None,
            accent_rgb_changed: None,
            max_tokens_changed: None,
            canvas_dirty: false,
            interactive_canvas: false,
            open_demo: None,
            open_compose_app: false,
        }
    }
}
