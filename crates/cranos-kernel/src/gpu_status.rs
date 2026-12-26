//! Desktop view of GPU ownership. A service reservation precedes its first client.
extern crate alloc;
use alloc::string::String;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuStatus {
    Idle,
    Native,
    Starting,
    Venus(usize),
    Stopping,
    Failed,
    Quarantined,
}

impl GpuStatus {
    pub fn service(
        alive: bool,
        failed: bool,
        stopping: bool,
        ready_clients: Option<usize>,
    ) -> Self {
        if failed || !alive {
            Self::Failed
        } else if stopping {
            Self::Stopping
        } else {
            ready_clients.map_or(Self::Starting, Self::Venus)
        }
    }

    pub fn label(self) -> String {
        match self {
            Self::Idle => "GPU idle".into(),
            Self::Native => "GPU native".into(),
            Self::Starting => "GPU starting".into(),
            Self::Venus(0) => "Venus ready".into(),
            Self::Venus(1) => "Venus 1 guest".into(),
            Self::Venus(n) => alloc::format!("Venus {n} guests"),
            Self::Stopping => "GPU releasing".into(),
            Self::Failed => "GPU service failed".into(),
            Self::Quarantined => "GPU quarantined".into(),
        }
    }
}

#[cfg(test)]
#[path = "tests/gpu_status_tests.rs"]
mod tests;
