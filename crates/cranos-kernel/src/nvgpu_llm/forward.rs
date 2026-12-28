//! One dense graph serves every token. The GPU owns its patches and output
//! until the compute fence completes, even if the caller abandons the reply.
use core::task::Poll;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    Skip,
    Greedy,
    Logits,
}

#[derive(Default)]
pub(super) struct Forward(Option<ForwardState>);

enum ForwardState {
    Dma(DmaFence),
    Compute(Fence),
}

struct DmaFence {
    copy_sem: u32,
    target: u32,
    deadline_ns: u64,
    started_ns: u64,
    output: Output,
    cancelled: bool,
}

struct Fence {
    target: u32,
    deadline_ns: u64,
    started_ns: u64,
    output: Output,
}

impl Forward {
    pub fn pending(&self) -> bool {
        self.0.is_some()
    }

    #[allow(dead_code)]
    pub fn submit<E>(
        &mut self,
        target: u32,
        started_ns: u64,
        now_ns: u64,
        output: Output,
        launch: impl FnOnce(u64) -> Result<(), E>,
    ) -> Result<(), E> {
        debug_assert!(!self.pending());
        let deadline_ns = now_ns.saturating_add(4_000_000_000);
        launch(deadline_ns)?;
        self.0 = Some(ForwardState::Compute(Fence {
            target,
            deadline_ns,
            started_ns,
            output,
        }));
        Ok(())
    }

    #[allow(dead_code)]
    pub fn submit_dma(
        &mut self,
        copy_sem: u32,
        target: u32,
        started_ns: u64,
        now_ns: u64,
        output: Output,
    ) {
        debug_assert!(!self.pending());
        self.0 = Some(ForwardState::Dma(DmaFence {
            copy_sem,
            target,
            deadline_ns: now_ns.saturating_add(4_000_000_000),
            started_ns,
            output,
            cancelled: false,
        }));
    }

    /// Discard the result, keeping the fence until the hardware stops writing.
    pub fn cancel(&mut self) {
        match &mut self.0 {
            Some(ForwardState::Dma(dma)) => {
                dma.output = Output::Skip;
                dma.cancelled = true;
            }
            Some(ForwardState::Compute(fence)) => {
                fence.output = Output::Skip;
            }
            None => {}
        }
    }

    /// A pending poll never spins or reads the output. The caller handles a
    /// broken queue before it can submit another token.
    #[allow(dead_code)]
    pub fn poll<T, E>(
        &mut self,
        check: impl FnOnce(u32, u64) -> Result<bool, E>,
        read: impl FnOnce(Output) -> Result<T, E>,
    ) -> Result<Poll<(u64, Option<T>)>, E> {
        let Some(ForwardState::Compute(fence)) = self.0.as_ref() else {
            panic!("dense token not submitted");
        };
        // An error leaves ownership with the failed queue until teardown.
        if !check(fence.target, fence.deadline_ns)? {
            return Ok(Poll::Pending);
        }
        let Some(ForwardState::Compute(fence)) = self.0.take() else {
            unreachable!();
        };
        let result = match fence.output {
            Output::Skip => None,
            output => Some(read(output)?),
        };
        Ok(Poll::Ready((fence.started_ns, result)))
    }

    // Advances an async-patch-DMA dense token into compute and then reads its
    // output once the compute fence retires. Never blocks waiting on hardware.
    #[allow(dead_code)]
    pub fn poll_with_dma<T, E>(
        &mut self,
        now_ns: u64,
        check_dma: impl FnOnce(u32, u64) -> Result<bool, E>,
        launch: impl FnOnce(u32, u64) -> Result<(), E>,
        check_compute: impl FnOnce(u32, u64) -> Result<bool, E>,
        read: impl FnOnce(Output) -> Result<T, E>,
    ) -> Result<Poll<(u64, Option<T>)>, E> {
        match self.0.as_ref() {
            Some(ForwardState::Dma(dma)) => {
                if !check_dma(dma.copy_sem, dma.deadline_ns)? {
                    return Ok(Poll::Pending);
                }
                let Some(ForwardState::Dma(dma)) = self.0.take() else {
                    unreachable!();
                };
                if dma.cancelled {
                    return Ok(Poll::Ready((dma.started_ns, None)));
                }
                let deadline_ns = now_ns.saturating_add(4_000_000_000);
                launch(dma.target, deadline_ns)?;
                self.0 = Some(ForwardState::Compute(Fence {
                    target: dma.target,
                    deadline_ns,
                    started_ns: dma.started_ns,
                    output: dma.output,
                }));
                Ok(Poll::Pending)
            }
            Some(ForwardState::Compute(fence)) => {
                if !check_compute(fence.target, fence.deadline_ns)? {
                    return Ok(Poll::Pending);
                }
                let Some(ForwardState::Compute(fence)) = self.0.take() else {
                    unreachable!();
                };
                let result = match fence.output {
                    Output::Skip => None,
                    output => Some(read(output)?),
                };
                Ok(Poll::Ready((fence.started_ns, result)))
            }
            None => panic!("dense token not submitted"),
        }
    }
}
