//! Desktop dispatches may finish ahead of an earlier dense model dispatch.
//! The native compute channel has a zeroed 4 KiB semaphore page. Reserve a
//! separate 16-byte release slot and sequence for the one outstanding model token.
pub(super) struct ModelFence {
    pub gpu_va: u64,
    pub cpu_pa: u64,
    sequence: u32,
    deadline: Option<u64>,
}

impl ModelFence {
    pub fn new(gpu_base: u64, cpu_base: u64) -> Self {
        Self {
            gpu_va: gpu_base + 16,
            cpu_pa: cpu_base + 16,
            sequence: 0,
            deadline: None,
        }
    }

    pub fn next(&self) -> (u64, u32) {
        (self.gpu_va, self.sequence.wrapping_add(1))
    }

    pub fn arm(&mut self, target: u32, deadline: u64) -> bool {
        if self.deadline.is_some() || target != self.next().1 {
            return false;
        }
        self.sequence = target;
        self.deadline = Some(deadline);
        true
    }

    pub fn pending(&self) -> Option<(u32, u64)> {
        self.deadline.map(|deadline| (self.sequence, deadline))
    }

    pub fn complete(&mut self, target: u32, read: impl FnOnce(u64) -> u32) -> bool {
        if self.sequence != target || read(self.cpu_pa) != target {
            return false;
        }
        self.deadline = None;
        true
    }
}
