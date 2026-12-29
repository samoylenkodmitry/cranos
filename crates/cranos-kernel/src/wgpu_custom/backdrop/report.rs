/// Structured live results of the `wgpu::custom` trusted-WGSL scoped backdrop isolation checks.
#[derive(Clone, Copy, Debug)]
pub struct WgpuBackdropIsolationReport {
    pub trusted_wgsl_passes_accepted: bool,
    pub uniform_bytes_measured: usize,
    pub storage_write_rejected: bool,
    pub atomics_rejected: bool,
    pub compute_rejected: bool,
    pub oversized_uniform_rejected: bool,
    pub scoped_passes_executed: u64,
    pub readback_denied: bool,
    pub laundering_copy_denied: bool,
    pub compute_exfil_denied: bool,
    pub query_denied: bool,
    pub cross_surface_denied: bool,
    pub leaked_handles: usize,
}

impl WgpuBackdropIsolationReport {
    /// Returns `true` when every trusted-WGSL and `wgpu::custom` backdrop isolation invariant passed.
    pub const fn all_ok(&self) -> bool {
        self.trusted_wgsl_passes_accepted
            && self.uniform_bytes_measured > 0
            && self.uniform_bytes_measured <= cranos_runtime::backdrop_effect::MAX_UNIFORM_BYTES
            && self.storage_write_rejected
            && self.atomics_rejected
            && self.compute_rejected
            && self.oversized_uniform_rejected
            && self.scoped_passes_executed == 2
            && self.readback_denied
            && self.laundering_copy_denied
            && self.compute_exfil_denied
            && self.query_denied
            && self.cross_surface_denied
            && self.leaked_handles == 0
    }
}
