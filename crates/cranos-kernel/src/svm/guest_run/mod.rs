//! AMD SVM 64-bit guest lifecycle, RAM scrubbing, VMCB setup, single/SMP execution, and candidate
//! kernel verification.

mod candidate;
mod lifecycle;
mod mmio_setup;
mod ram_setup;
mod scrub;
mod single_vcpu;
mod smp_exec;
mod teardown;
mod vmcb_init;

#[expect(
    unused_imports,
    reason = "public report type returned by run_candidate_kernel_guest"
)]
pub use candidate::CandidateKernelGuestReport;
pub use candidate::{run_candidate_kernel_guest, run_guest_64};
pub(super) use lifecycle::{
    RunGuestExtras, run_guest_64_ex, run_guest_sliced, run_guest_sliced_ex,
};
