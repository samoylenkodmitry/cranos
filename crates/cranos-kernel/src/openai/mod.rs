//! OpenAI-compatible Chat Completions wire parser, JSON value reader, tool-call extractor,
//! and SSE chunk formatter for bare-metal CranOS (`POST /v1/chat/completions`).

mod format;
mod json;
mod request;
mod tool_calls;
mod types;

pub use format::{
    format_completion_json, format_sse_content_chunk, format_sse_done, format_sse_role_chunk,
    format_sse_tool_call_chunk,
};
pub use json::{JsonVal, parse_json};
pub use request::parse_chat_request;
pub use tool_calls::{extract_inline_tool_calls, parse_single_tool_call_body};
pub use types::{EmittedToolCall, OpenAiChatRequest, ToolMode, UsageStats};
