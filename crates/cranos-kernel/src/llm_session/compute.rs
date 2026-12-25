//! Each model owns one cache. An upload gets a fresh cache, even if the
//! previous device disappeared and came back between two inference steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Compute {
    Gpu,
    CpuOnly,
    Unavailable,
    Released,
    Unsupported,
    UploadFailed,
}

impl Compute {
    pub fn cpu_reason(self) -> Option<&'static str> {
        match self {
            Self::Gpu => None,
            Self::CpuOnly => Some("configured_cpu_backend"),
            Self::Unavailable => Some("gpu_compute_unavailable"),
            Self::Released => Some("gpu_unloaded"),
            Self::Unsupported => Some("unsupported_model"),
            Self::UploadFailed => Some("gpu_upload_failed"),
        }
    }

    /// Returns true if the committed prefix needs to be rebuilt. A failed
    /// upload from CPU keeps its valid cache and avoids a retry on each step.
    pub fn reconcile(
        &mut self,
        active: bool,
        available: impl FnOnce() -> bool,
        upload: impl FnOnce() -> Self,
    ) -> bool {
        let lost = *self == Self::Gpu && !active;
        if lost {
            *self = Self::Released;
        }
        if matches!(self, Self::Released | Self::Unavailable) && available() {
            *self = upload();
            return lost || *self == Self::Gpu;
        }
        lost
    }
}
