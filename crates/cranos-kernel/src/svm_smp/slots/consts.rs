use crate::svm::V_INTR_MASKING;

pub(in super::super) const VMEXIT_VINTR: u64 = 0x64;
pub(in super::super) const INTERCEPT_VINTR: u32 = 1 << 4;
pub(in super::super) const LAPIC_BASE: u64 = 0xFEE0_0000;
pub(in super::super) const LAPIC_END: u64 = LAPIC_BASE + 0x1000;
pub(in super::super) const V_IRQ_ARM: u32 = V_INTR_MASKING | (1 << 8) | (0xF << 16) | (1 << 20);
pub(in super::super) const BASE_MISC1_INTERCEPTS: u32 =
    (1 << 0) | (1 << 1) | (1 << 18) | (1 << 24) | (1 << 27) | (1 << 28) | (1 << 31);
pub(in super::super) const HALT_POLL_START_US: u64 = 4;
pub(in super::super) const HALT_POLL_MAX_US: u64 = 30;
pub(in super::super) const SERVICE_WAIT_US: u64 = 16;

#[derive(Clone, Copy)]
pub(in super::super) struct VcpuDmaPages {
    pub(in super::super) vmcb_pa: u64,
    pub(in super::super) hsave_pa: u64,
    pub(in super::super) host_vmcb_pa: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SmpSlot {
    App(usize),
    GpuService,
}
