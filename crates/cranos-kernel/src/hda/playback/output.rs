use core::sync::atomic::Ordering;

use super::super::lifecycle::{is_ready, poll, stop};
use super::super::regs::{ASYNC_STOP_NS, NEXT_OUTPUT, OWNER, PCM_BUF_BYTES};
use super::super::stream;
use super::pcm::clip;

pub enum OutputError {
    Busy,
    Unavailable,
    Invalid,
    Timeout,
}

pub struct Output(u64);

impl Output {
    pub fn new() -> Self {
        Self(NEXT_OUTPUT.fetch_add(1, Ordering::Relaxed))
    }

    pub fn stream(&self, pcm: &[u8]) -> Result<(), OutputError> {
        stream::submit(self.0, pcm)
    }

    pub fn release(&self) -> Result<(), OutputError> {
        stream::release(self.0);
        if self.0 != 0 && OWNER.load(Ordering::Acquire) == self.0 {
            stop();
            if OWNER.load(Ordering::Acquire) == self.0 {
                return Err(OutputError::Timeout);
            }
        }
        Ok(())
    }

    /// Interleaved signed 16-bit stereo at 48 kHz. Keep at least as much
    /// silence as sound to cover a delayed timer poll.
    pub fn play(&self, pcm: &[u8]) -> Result<(), OutputError> {
        const FRAME_BYTES: usize = 4;
        if !is_ready() || self.0 == 0 {
            return Err(OutputError::Unavailable);
        }
        if pcm.is_empty() || !pcm.len().is_multiple_of(FRAME_BYTES) || pcm.len() > PCM_BUF_BYTES / 2
        {
            return Err(OutputError::Invalid);
        }
        poll();
        if stream::RUNNING.load(Ordering::Acquire)
            || (ASYNC_STOP_NS.load(Ordering::Acquire) != 0
                && OWNER.load(Ordering::Acquire) != self.0)
        {
            return Err(OutputError::Busy);
        }
        clip(pcm, self.0)
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        let _ = self.release();
    }
}
