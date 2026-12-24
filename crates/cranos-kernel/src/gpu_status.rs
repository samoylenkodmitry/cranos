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

    /// Who has the graphics card, in the words of Settings.
    pub fn user(self) -> String {
        match self {
            Self::Idle => "Nobody".into(),
            Self::Native => "CranOS".into(),
            Self::Starting => "The graphics service starts".into(),
            Self::Venus(0) => "The graphics service".into(),
            Self::Venus(1) => "1 Linux program".into(),
            Self::Venus(n) => alloc::format!("{n} Linux programs"),
            Self::Stopping => "The graphics service ends".into(),
            Self::Failed => "The graphics service failed".into(),
            Self::Quarantined => "Nobody can use it until the next power on".into(),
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
mod tests {
    use super::GpuStatus as Gpu;

    #[test]
    fn distinguish_handshake_from_registered_guests() {
        assert_eq!(Gpu::service(true, false, false, None), Gpu::Starting);
        for (n, text) in [
            (0, "Venus ready"),
            (1, "Venus 1 guest"),
            (3, "Venus 3 guests"),
        ] {
            assert_eq!(Gpu::service(true, false, false, Some(n)).label(), text);
        }
    }

    #[test]
    fn cancellation_and_exit_override_a_cached_handshake() {
        assert_eq!(Gpu::service(true, false, true, Some(0)), Gpu::Stopping);
        assert_eq!(Gpu::service(false, false, false, Some(2)), Gpu::Failed);
        assert_eq!(Gpu::service(true, true, true, Some(1)), Gpu::Failed);
    }
}
