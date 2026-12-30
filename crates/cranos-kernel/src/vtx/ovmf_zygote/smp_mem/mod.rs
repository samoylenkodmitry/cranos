mod coord;
mod cpuid;
mod guest_mem;
mod icr;

pub(super) use coord::OvmfSmpCoord;
pub(super) use cpuid::filter_ovmf_smp_cpuid;
pub(super) use guest_mem::FrameBackedGuestMem;
pub(super) use icr::route_icr_action_smp;
