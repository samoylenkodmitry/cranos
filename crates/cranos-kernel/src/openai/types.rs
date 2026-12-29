use alloc::string::String;
use alloc::vec::Vec;
use cranos_llm::ChatMessage;
use cranos_runtime::openai_sse::SseUsage;

/// How the request wants tool calling handled.
#[derive(Clone, Debug)]
pub enum ToolMode {
    None,
    /// Built-in CranOS hardware/search tools (`"tools": true`).
    Builtin,
    /// Client-supplied OpenAI function declarations (`"tools": [...]`).
    External {
        tools_json: String,
        forced_name: Option<String>,
    },
}

/// Parsed OpenAI `/v1/chat/completions` request.
#[derive(Clone, Debug)]
pub struct OpenAiChatRequest {
    pub messages: Vec<ChatMessage>,
    pub tool_mode: ToolMode,
    pub stream: bool,
    pub include_usage: bool,
    pub return_token_ids: bool,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub greedy: Option<bool>,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    pub clear: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
}

/// Extracted assistant function call in OpenAI wire format.
#[derive(Clone, Debug)]
pub struct EmittedToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

/// Usage metadata for OpenAI Chat Completions responses and SSE streams.
#[derive(Clone, Copy, Default)]
pub struct UsageStats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
}

impl UsageStats {
    #[inline]
    pub(super) const fn to_sse(self) -> SseUsage {
        SseUsage {
            prompt_tokens: self.prompt_tokens,
            cached_tokens: self.cached_tokens,
            completion_tokens: self.completion_tokens,
        }
    }
}
