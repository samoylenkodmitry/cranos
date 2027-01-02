pub(in crate::llm_session) enum InflightCpuKind {
    Prefill {
        slice_end: usize,
        total: usize,
        kv_base: usize,
        is_tool: bool,
    },
    DecodeSingle {
        tok: u32,
        tool_ready: bool,
    },
    DecodeSpecVerify {
        base_pos: usize,
    },
}

pub(in crate::llm_session) enum InflightGpuKind {
    Prefill {
        slice_end: usize,
        total: usize,
        kv_base: usize,
        is_tool: bool,
        pos0: usize,
        slice_len: usize,
        greedy_only: bool,
        is_final_slice: bool,
    },
    DecodeSingle {
        tok: u32,
        pos: usize,
        tool_ready: bool,
        greedy_only: bool,
    },
    DraftTokens {
        anchor_tok: u32,
    },
    DecodeSpecVerify {
        base_pos: usize,
        greedy_only: bool,
    },
    CommitSpec {
        base_pos: usize,
        draft_len: usize,
        accepted: usize,
        final_next: u32,
        hit_stop: bool,
        hit_tool: bool,
        greedy_only: bool,
        greedy_out: [u32; 8],
    },
}

pub(in crate::llm_session) enum CpuTeamReady {
    Ready,
    Pending,
    FallbackBsp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::llm_session) enum InklingStreamMode {
    Text,
    Header,
    Thinking,
    ToolJson,
    XmlTool,
    QwenTool,
}
