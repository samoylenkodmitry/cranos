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
pub(super) struct Forward(Option<Fence>);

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
        self.0 = Some(Fence {
            target,
            deadline_ns,
            started_ns,
            output,
        });
        Ok(())
    }

    /// Discard the result, keeping the fence until the hardware stops writing.
    pub fn cancel(&mut self) {
        if let Some(fence) = &mut self.0 {
            fence.output = Output::Skip;
        }
    }

    /// A pending poll never spins or reads the output. The caller handles a
    /// broken queue before it can submit another token.
    pub fn poll<T, E>(
        &mut self,
        check: impl FnOnce(u32, u64) -> Result<bool, E>,
        read: impl FnOnce(Output) -> Result<T, E>,
    ) -> Result<Poll<(u64, Option<T>)>, E> {
        let fence = self.0.as_ref().expect("dense token not submitted");
        // An error leaves ownership with the failed queue until teardown.
        if !check(fence.target, fence.deadline_ns)? {
            return Ok(Poll::Pending);
        }
        let fence = self.0.take().unwrap();
        let result = match fence.output {
            Output::Skip => None,
            output => Some(read(output)?),
        };
        Ok(Poll::Ready((fence.started_ns, result)))
    }
}
