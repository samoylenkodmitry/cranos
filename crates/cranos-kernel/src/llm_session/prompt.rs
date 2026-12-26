//! The desktop and HTTP chat share this prefill queue. The queue can rebuild
//! the cache on another device without running the decoder or any tools.
use alloc::vec::Vec;
use cranos_llm::{InferenceState, LogitsMode};

#[derive(Default)]
pub(super) struct Prompt {
    pub tokens: Vec<u32>,
    pub cursor: usize,
    resume_token: Option<u32>,
    rebuilding: bool,
}

impl Prompt {
    pub fn new(tokens: Vec<u32>) -> Self {
        Self {
            tokens,
            ..Self::default()
        }
    }

    /// The desktop thread can run one synchronous token per pass. Only a
    /// successful forward commits the slice, so a retry sees the same token.
    pub fn desktop_slice(&self) -> (&[u32], LogitsMode) {
        let end = (self.cursor + 1).min(self.tokens.len());
        let mode = if end == self.tokens.len() {
            LogitsMode::Last
        } else {
            LogitsMode::None
        };
        (&self.tokens[self.cursor..end], mode)
    }

    /// The old cache contains the committed prompt prefix plus every token
    /// already processed by the model. A sampled token still awaits decoding.
    /// Another handoff during replay must preserve that same sample.
    pub fn rebuild(
        &mut self,
        state: &mut InferenceState,
        committed: &mut Vec<u32>,
        next: Option<u32>,
    ) {
        state.reset();
        if let Some(token) = next {
            self.resume_token = Some(token);
        } else {
            committed.extend_from_slice(&self.tokens[self.cursor..]);
        }
        core::mem::swap(&mut self.tokens, committed);
        committed.clear();
        self.cursor = 0;
        self.rebuilding = true;
    }

    pub fn finish(&mut self) -> Option<u32> {
        self.rebuilding = false;
        self.resume_token.take()
    }

    /// A partial rebuild cannot supply a prefix to the next turn.
    pub fn cancel(&mut self, committed: &mut Vec<u32>) {
        if self.rebuilding {
            committed.clear();
            *self = Self::default();
        }
    }
}
